from __future__ import annotations

import json
import threading
import time
import re
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .arducam_camarray import ArducamCamArrayProvider
from .calibration import CalibrationCaptureSkipped, CalibrationSession, CalibrationStore
from .calibration_compute import CalibrationComputeProgress
from .calibration_library import CalibrationLibrary, retain_active_world
from .camera_recorder import CameraSetRecorder
from .checkerboard import CheckerboardSpec
from .fiducial import ArucoGridSpec, aruco_spec_from_mapping
from .fiducial_tracking import ArucoGridPoseEstimator
from .active_marker_model import ActiveMarkerModel
from .active_marker_tracking import ActiveMarkerPoseEstimator, LedIdentityProfile
from .single_blob import BrightPointEstimator
from .profiling import StageProfiler
from .pose_ipc import LatestPosePublisher
from .recorder import TrajectoryRecorder
from .system_telemetry import SystemTelemetryRecorder
from .tracking import CheckerboardPoseEstimator, PoseFusion, TrackingPose, tracking_pose_from_transform
from .world import WorldFrame


class MocapRuntime:
    modes = {"viewer", "calibration", "world", "tracking"}

    def __init__(self, config: dict, project_root: Path):
        self.config = config
        # Four camera workers already run in parallel. A small shared OpenCV
        # thread budget avoids nested oversubscription on the six-core Jetson.
        cv2.setNumThreads(max(1, int(config["tracking"].get("opencv_threads", 2))))
        self.project_root = project_root
        self.mode = "viewer"
        board = config["checkerboard"]
        default_checkerboard_spec = CheckerboardSpec(
            int(board["columns_inner_corners"]),
            int(board["rows_inner_corners"]),
            float(board["square_spacing"]),
            str(board["spacing_unit"]),
        )
        setup = config.get("setup_targets", {})
        target_state_path = Path(setup.get("state_file", "config/setup_target_state.yaml"))
        if not target_state_path.is_absolute():
            target_state_path = project_root / target_state_path
        self.setup_target_state_path = target_state_path
        try:
            target_state = yaml.safe_load(target_state_path.read_text(encoding="utf-8")) or {}
        except (FileNotFoundError, OSError, yaml.YAMLError):
            target_state = {}
        saved_profiles = target_state.get("aruco_profiles", {}) if isinstance(target_state, dict) else {}
        self.aruco_profiles = {
            str(profile_id): aruco_spec_from_mapping(str(profile_id), value)
            for profile_id, value in {**setup.get("aruco_profiles", {}), **saved_profiles}.items()
        }
        if "profile_1" not in self.aruco_profiles:
            self.aruco_profiles["profile_1"] = aruco_spec_from_mapping("profile_1", {})
        scopes = target_state.get("scopes", {}) if isinstance(target_state, dict) else {}

        def checkerboard_from_scope(scope: str) -> CheckerboardSpec:
            value = scopes.get(scope, {}).get("checkerboard", {}) if isinstance(scopes.get(scope, {}), dict) else {}
            return CheckerboardSpec(
                int(value.get("columns_inner_corners", default_checkerboard_spec.columns_inner_corners)),
                int(value.get("rows_inner_corners", default_checkerboard_spec.rows_inner_corners)),
                float(value.get("square_spacing", default_checkerboard_spec.square_spacing)),
                str(value.get("spacing_unit", default_checkerboard_spec.spacing_unit)),
            )

        self.checkerboard_specs = {scope: checkerboard_from_scope(scope) for scope in ("calibration", "world", "tracking")}
        self.checkerboard_spec = self.checkerboard_specs["calibration"]
        self.calibration_target = str(scopes.get("calibration", {}).get("target", setup.get("calibration_default", "checkerboard")))
        self.world_target = str(scopes.get("world", {}).get("target", setup.get("world_default", "checkerboard")))
        self.tracking_target = str(scopes.get("tracking", {}).get("target", config.get("tracking", {}).get("target", "checkerboard")))
        self.calibration_profile_id = str(scopes.get("calibration", {}).get("profile_id", "profile_1"))
        self.world_profile_id = str(scopes.get("world", {}).get("profile_id", "profile_1"))
        self.tracking_profile_id = str(scopes.get("tracking", {}).get("profile_id", "profile_1"))
        self.scope_aruco_specs = {}
        for scope, profile_id in (("calibration", self.calibration_profile_id), ("world", self.world_profile_id), ("tracking", self.tracking_profile_id)):
            saved = scopes.get(scope, {}).get("aruco") if isinstance(scopes.get(scope, {}), dict) else None
            self.scope_aruco_specs[scope] = aruco_spec_from_mapping(profile_id, saved) if isinstance(saved, dict) else self.aruco_profiles.get(profile_id, self.aruco_profiles["profile_1"])
        self.spec = self._board_spec(self.calibration_target, self.calibration_profile_id, "calibration")
        self.camera_order = list(config["camera"]["camera_order"])
        self.provider = ArducamCamArrayProvider(config["camera"])
        calibration_path = Path(config["camera"]["calibration_file"])
        if not calibration_path.is_absolute():
            calibration_path = project_root / calibration_path
        self.store = CalibrationStore(calibration_path)
        world_candidate_manifest = Path(config["tracking"].get("world_candidate_manifest", "config/world_origin_candidates.yaml"))
        if not world_candidate_manifest.is_absolute():
            world_candidate_manifest = project_root / world_candidate_manifest
        self.world_candidate_store = CalibrationStore(world_candidate_manifest)
        world_candidate_directory = Path(config["tracking"].get("world_candidate_directory", "world_origin_candidates"))
        if not world_candidate_directory.is_absolute():
            world_candidate_directory = project_root / world_candidate_directory
        self.world_candidate_directory = world_candidate_directory
        candidate_directory = Path(config.get("calibration_validation", {}).get("candidate_directory", "calibration_candidates"))
        if not candidate_directory.is_absolute():
            candidate_directory = project_root / candidate_directory
        self.candidate_directory = candidate_directory
        sample_root = self._calibration_sample_root(self.spec)
        if not sample_root.is_absolute():
            sample_root = project_root / sample_root
        self.calibration_session = CalibrationSession(
            self.camera_order,
            self.spec,
            int(board.get("min_samples", 12)),
            sample_root,
            float(board.get("auto_capture_min_corner_motion_px", 12.0)),
        )
        self.pose_estimator = CheckerboardPoseEstimator(
            self.checkerboard_spec,
            camera_count=len(self.camera_order),
            detection_max_width=int(config["tracking"].get("detection_max_width", 640)),
            config=config["tracking"],
        )
        self._pose_estimator_generation = 0
        recording_directory = Path(config["tracking"].get("recording_directory", "recordings"))
        if not recording_directory.is_absolute():
            recording_directory = project_root / recording_directory
        self.recorder = TrajectoryRecorder(
            recording_directory,
            queue_size=int(config["tracking"].get("logging_queue_size", 512)),
            flush_interval_seconds=float(config["tracking"].get("logging_flush_interval_seconds", 1.0)),
        )
        video_config = config.get("camera_recording", {})
        video_directory = Path(video_config.get("directory", "camera_recordings"))
        if not video_directory.is_absolute():
            video_directory = project_root / video_directory
        self.camera_recorder = CameraSetRecorder(
            video_directory,
            self.camera_order,
            fps=float(video_config.get("fps", 15.0)),
            codec=str(video_config.get("codec", "MJPG")),
            queue_size=int(video_config.get("queue_size", 6)),
            minimum_free_gb=float(video_config.get("minimum_free_gb", 5.0)),
        )
        camera_profiles_path = Path(config.get("camera_profiles_file", "config/camera_profiles.yaml"))
        if not camera_profiles_path.is_absolute():
            camera_profiles_path = project_root / camera_profiles_path
        self.camera_profiles_path = camera_profiles_path
        try:
            saved_camera_profiles_document = yaml.safe_load(camera_profiles_path.read_text(encoding="utf-8")) or {}
        except (FileNotFoundError, OSError, yaml.YAMLError):
            saved_camera_profiles_document = {}
        saved_camera_profiles = saved_camera_profiles_document.get("camera_profiles", {})
        if not isinstance(saved_camera_profiles, dict):
            saved_camera_profiles = {}
        self.camera_profiles = {
            str(profile_id): dict(profile)
            for profile_id, profile in {**config.get("camera_profiles", {}), **saved_camera_profiles}.items()
            if isinstance(profile, dict)
        }
        self._camera_profile_lock = threading.Lock()
        configured_controls = dict(config.get("camera", {}).get("v4l2_controls") or {})
        self.active_camera_profile: str | None = next((
            profile_id for profile_id, profile in self.camera_profiles.items()
            if dict(profile.get("controls") or {}) == configured_controls
        ), None)
        self.calibration: dict | None = None
        self.calibration_candidate: dict | None = None
        self._candidate_file: str | None = None
        self.capture_error: str | None = None
        self._thread: threading.Thread | None = None
        self._recording_thread: threading.Thread | None = None
        self._solver_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="calibration-solver")
        self._world_candidate_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="world-candidate-writer")
        self._world_candidate_save_future: Future | None = None
        self._world_candidate_lock = threading.Lock()
        self._solver_future: Future | None = None
        self._solver_lock = threading.Lock()
        self._calculation_active = threading.Event()
        self._processing_paused = threading.Event()
        self._calculation_job = CalibrationComputeProgress(project_root)
        self._stop_event = threading.Event()
        self._shutdown_lock = threading.Lock()
        self._closed = False
        self._lock = threading.Lock()
        self._last_processed_cycle = 0
        self._mode_generation = 0
        self._latest_pose: TrackingPose | None = None
        self._latest_rig_transform: np.ndarray | None = None
        self._latest_rig_cycle_id = 0
        self._latest_rig_visible_cameras = 0
        self._latest_pose_completed_monotonic: float | None = None
        self._camera_pose_status: dict[str, dict] = {}
        self._camera_diagnostic_events: deque[dict] = deque(maxlen=12000)
        self._camera_diagnostic_dropped = 0
        self._profiler = StageProfiler(
            max_samples=int(config.get("profiling", {}).get("sample_count", 1000)),
            warmup_samples=int(config.get("profiling", {}).get("warmup_frames", 50)),
        )
        telemetry_config = config.get("profiling", {})
        self._system_telemetry = SystemTelemetryRecorder(int(telemetry_config.get("system_interval_ms", 1000)))
        pose_ipc = config.get("crazyflie", {}).get("pose_ipc", {})
        self._pose_publisher = LatestPosePublisher(
            str(pose_ipc.get("host", "127.0.0.1")),
            int(pose_ipc.get("port", 8091)),
        ) if bool(pose_ipc.get("enabled", True)) else None
        self._world_candidates: deque[np.ndarray] = deque(
            maxlen=int(config["tracking"].get("world_init_samples", 15))
        )
        self._world_origin_candidates: list[dict] = []
        self._world_candidate_session_id = datetime.now().strftime("session_%Y%m%d_%H%M%S")
        self._world_candidate_error: str | None = None
        self._last_world_candidate_capture_s = 0.0
        self._last_pose_detection_s = 0.0
        self._pose_processing = {
            "state": "idle",
            "pipeline": "bounded 640/960 classic scan + checker-texture ROI SB acquisition -> current-frame LK validation -> full-resolution LK/PnP -> weighted pose fusion",
            "tracking_method": "planar checkerboard per-camera solvePnP pose fusion (not marker-ray triangulation)",
            "target_fps": float(config["tracking"].get("pose_detection_fps", 5.0)),
            "process_every_capture": bool(config["tracking"].get("process_every_capture", True)),
            "processed_sets": 0,
            "valid_sets": 0,
            "skipped_capture_sets": 0,
            "counter_last_cycle_id": 0,
            "last_cycle_id": 0,
            "last_duration_ms": None,
            "last_visible_cameras": 0,
            "last_completed_age_s": None,
            "fresh": False,
            "processing_error_count": 0,
            "last_processing_error": None,
            "world_init_samples": 0,
            "world_init_required": int(config["tracking"].get("world_init_samples", 15)),
            "world_candidate_count": 0,
        }
        self._last_calibration_detection_s = 0.0
        self._last_auto_capture_attempt_s = 0.0
        self._calibration_log_lock = threading.Lock()
        self._calibration_events: deque[dict] = deque(maxlen=int(config.get("web", {}).get("calibration_log_limit", 60)))
        self._calibration_transitions: dict[str, str] = {}
        self._active_calibration_file: str | None = None
        self._calibration_process = {
            "state": "idle",
            "message": "Calibration 시작 대기",
            "started_at": None,
            "completed_at": None,
            "failed_at": None,
            "last_error": None,
            "intrinsic": {"state": "not_started", "completed_cameras": [], "rms_reprojection_error_px": {}},
            "extrinsic": {"state": "not_started", "completed_pairs": [], "stereo_rms_px": {}},
            "result_saved": False,
            "saved_file": None,
            "candidate_file": None,
            "quality": None,
        }
        self._auto_capture_status = {
            "enabled": bool(board.get("auto_capture", True)),
            "state": "waiting_for_4_of_4",
            "message": "네 카메라 모두에서 체커보드 검출 대기 중",
            "last_attempt_cycle_id": 0,
        }
        self._calibration_collection = {
            "live_checks": 0,
            "all_four_candidates": 0,
            "accepted_samples": 0,
            "duplicate_rejections": 0,
            "refine_rejections": 0,
            "last_live_detection_ms": None,
            "last_capture_ms": None,
            "restored_samples": self.calibration_session.restored_sample_count,
            "restore_errors": list(self.calibration_session.restore_errors),
            "pipeline": "640px candidate detection -> full-resolution cornerSubPix refinement -> atomic image/metadata save",
        }
        if self.calibration_session.restored_sample_count:
            self._append_calibration_event(
                "restore",
                f"저장된 calibration sample {self.calibration_session.restored_sample_count}개 복원",
            )
        max_points = int(config["tracking"].get("max_trajectory_points", 20000))
        self._trajectory: deque[dict] = deque(maxlen=max_points)
        self._tracking_times: deque[float] = deque(maxlen=120)
        self._valid_tracking_times: deque[float] = deque(maxlen=120)
        try:
            candidate = self.store.load()
            if candidate.get("calibrated"):
                self.calibration = candidate
                self._active_calibration_file = str(self.store.path)
                self._set_loaded_calibration_process(candidate)
                self._append_calibration_event("load", f"현재 calibration 파일 적용: {self.store.path}")
        except (FileNotFoundError, ValueError):
            pass
        self._load_world_origin_candidates()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    def _board_spec(self, target: str, profile_id: str = "profile_1", scope: str = "calibration") -> CheckerboardSpec | ArucoGridSpec:
        if target == "checkerboard":
            specs = getattr(self, "checkerboard_specs", None)
            return specs.get(scope, self.checkerboard_spec) if specs else self.checkerboard_spec
        if target != "aruco":
            raise ValueError("board target must be checkerboard or aruco")
        scoped = getattr(self, "scope_aruco_specs", {}).get(scope)
        if scoped is not None and scoped.profile_id == profile_id:
            return scoped
        try:
            return self.aruco_profiles[profile_id]
        except KeyError as exc:
            raise ValueError(f"unknown ArUco profile: {profile_id}") from exc

    @staticmethod
    def _target_signature(spec: CheckerboardSpec | ArucoGridSpec) -> dict:
        return CalibrationSession._spec_signature(spec)

    def _current_world_target_signature(self) -> dict:
        """Return the selected World target, including for legacy test/runtime shells."""
        if hasattr(self, "world_target"):
            if self.world_target in {"active_marker","single_blob"}:
                return {"type":self.world_target,"origin_mode":"led_center_and_body_axes" if self.world_target=="active_marker" else "led_position_retained_axes"}
            return self._target_signature(
                self._board_spec(self.world_target, getattr(self, "world_profile_id", "profile_1"), "world")
            )
        return self._target_signature(self.spec)

    @staticmethod
    def _checkerboard_spec_mapping(spec: CheckerboardSpec) -> dict:
        return {
            "columns_inner_corners": spec.columns_inner_corners,
            "rows_inner_corners": spec.rows_inner_corners,
            "square_spacing": spec.square_spacing,
            "spacing_unit": spec.spacing_unit,
        }

    def _persist_setup_target_state(self) -> None:
        """Persist page-local target choices without mutating the shipped defaults."""
        document = {"version": 1, "scopes": {}, "aruco_profiles": {}}
        for profile_id, spec in self.aruco_profiles.items():
            document["aruco_profiles"][profile_id] = spec.signature()
        for scope in ("calibration", "world", "tracking"):
            target = getattr(self, f"{scope}_target")
            profile_id = getattr(self, f"{scope}_profile_id", "profile_1")
            document["scopes"][scope] = {
                "target": target,
                "profile_id": profile_id,
                "checkerboard": self._checkerboard_spec_mapping(self.checkerboard_specs[scope]),
                "aruco": self._board_spec("aruco", profile_id, scope).signature(),
            }
        self.setup_target_state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.setup_target_state_path.with_suffix(self.setup_target_state_path.suffix + ".tmp")
        temporary.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
        temporary.replace(self.setup_target_state_path)

    def _calibration_sample_root(self, spec: CheckerboardSpec | ArucoGridSpec) -> Path:
        root = Path(self.config["checkerboard"].get("sample_directory", "calibration_samples"))
        if not root.is_absolute():
            root = self.project_root / root
        return root if isinstance(spec, CheckerboardSpec) else root / f"aruco_{spec.profile_id}"

    def _active_marker_estimator(self, profile_override=None) -> ActiveMarkerPoseEstimator:
        cf = self.config.get("crazyflie", {})
        marker_path = Path(cf.get("active_marker_config", "config/active_marker.yaml"))
        if not marker_path.is_absolute():
            marker_path = self.project_root / marker_path
        model = ActiveMarkerModel.load_verified(marker_path)
        document = yaml.safe_load(marker_path.read_text(encoding="utf-8")) or {}
        association = document.get("association", {})
        profile_id = str(profile_override or cf.get("active_marker", {}).get("identity_profile") or association.get("active_identity_profile", "front_brightest"))
        profile = association.get("profiles", {}).get(profile_id)
        if not isinstance(profile, dict):
            raise ValueError(f"Active Marker identity profile not found: {profile_id}")
        raw_signature = profile.get("signature", "brightest")
        # YAML 1.1 parsers interpret an unquoted `off` as boolean false.
        # Accept existing field files while new files store it explicitly.
        signature = "off" if raw_signature is False else str(raw_signature)
        identity = LedIdentityProfile(
            profile_id=profile_id,
            distinct_marker=str(profile.get("distinct_marker", "front")),
            signature=signature,
            min_intensity_delta=float(profile.get("min_intensity_delta", 12.0)),
            max_prediction_error_px=float(association.get("max_prediction_error_px", 45.0)),
            hardware_validated=bool(profile.get("hardware_validated", False)),
        )
        quality = document.get("quality", {})
        detection = {**document.get("detection", {}), **cf.get("active_marker", {}).get("detection", {})}
        for key in (
            "required_camera_observations",
            "bootstrap_required_camera_observations",
            "max_consensus_translation_m",
            "max_consensus_rotation_deg",
            "max_joint_reprojection_error_px",
            "max_joint_bootstrap_seeds",
            "max_joint_translation_jump_m",
            "max_joint_rotation_jump_deg",
        ):
            if key in quality:
                detection[key] = quality[key]
        return ActiveMarkerPoseEstimator(model, identity, len(self.camera_order), detection)

    def _make_pose_estimator(self, target: str, scope: str = "tracking"):
        if target == "checkerboard":
            return CheckerboardPoseEstimator(
                self._board_spec("checkerboard", scope=scope),
                camera_count=len(self.camera_order),
                detection_max_width=int(self.config["tracking"].get("detection_max_width", 640)),
                config=self.config["tracking"],
            )
        if target == "aruco":
            return ArucoGridPoseEstimator(
                self._board_spec("aruco", getattr(self, f"{scope}_profile_id", "profile_1"), scope),
                camera_count=len(self.camera_order),
                detection_max_width=int(self.config["tracking"].get("aruco_detection_max_width", 1280)),
                config=self.config["tracking"],
            )
        if target == "active_marker":
            return self._active_marker_estimator("front_off") if scope=="world" else self._active_marker_estimator()
        if target in {"single_blob", "two_led"}:
            return BrightPointEstimator(self.config.get("point_tracking", {}),
                                        point_count=2 if target == "two_led" else 1)
        raise ValueError(f"unsupported pose target: {target}")

    def _replace_pose_estimator(self, target: str, scope: str = "tracking") -> None:
        previous = getattr(self, "pose_estimator", None)
        replacement = self._make_pose_estimator(target, scope)
        self.pose_estimator = replacement
        self._pose_estimator_generation = getattr(self, "_pose_estimator_generation", 0) + 1
        if previous is not None:
            previous.close()

    def _append_calibration_event(
        self,
        event_type: str,
        message: str,
        *,
        level: str = "info",
        transition_key: str | None = None,
        transition_value: str | None = None,
    ) -> None:
        """Append only important transitions; keep a small bounded history."""
        with self._calibration_log_lock:
            if transition_key is not None:
                value = transition_value if transition_value is not None else message
                if self._calibration_transitions.get(transition_key) == value:
                    return
                self._calibration_transitions[transition_key] = value
            stamp = self._now_iso()
            self._calibration_events.append(
                {
                    "timestamp": stamp,
                    "time": stamp[11:19],
                    "type": event_type,
                    "level": level,
                    "message": message,
                }
            )

    def _set_loaded_calibration_process(self, calibration: dict) -> None:
        camera_rms = {
            camera_id: item.get("rms_reprojection_error_px")
            for camera_id, item in calibration.get("cameras", {}).items()
        }
        pair_rms = {
            pair_id: item.get("stereo_rms_px")
            for pair_id, item in calibration.get("pairwise_extrinsics", {}).items()
        }
        self._calibration_process.update(
            state="completed",
            message="저장된 calibration 결과 적용 중",
            completed_at=calibration.get("calibration_date"),
            last_error=None,
            intrinsic={
                "state": "completed",
                "completed_cameras": list(camera_rms),
                "rms_reprojection_error_px": camera_rms,
            },
            extrinsic={
                "state": "completed" if pair_rms else "not_started",
                "completed_pairs": list(pair_rms),
                "stereo_rms_px": pair_rms,
            },
            result_saved=True,
            saved_file=str(self.store.path),
        )

    def _record_detection_transitions(self, observations: dict) -> None:
        expected_corners = len(self.spec.object_points_centered_m())
        for camera_id in self.camera_order:
            observation = observations.get(camera_id)
            found = bool(observation and observation.found)
            corner_count = int(len(observation.corners_px)) if found and observation.corners_px is not None else 0
            if found:
                message = f"{camera_id.upper()}: BOARD DETECTED ({corner_count}/{expected_corners} corners)"
                value = "detected"
            else:
                reason = observation.reason if observation is not None else "no_observation"
                message = f"{camera_id.upper()}: BOARD NOT FOUND ({reason})"
                value = "not_found"
            self._append_calibration_event(
                "board_status",
                message,
                transition_key=f"board:{camera_id}",
                transition_value=value,
            )

    def _set_auto_capture_status(self, state: str, message: str, **extra) -> None:
        self._auto_capture_status.update(state=state, message=message, **extra)
        if state in {"waiting_for_4_of_4", "waiting_for_overlap", "saved"}:
            with self._calibration_log_lock:
                self._calibration_transitions["auto_capture"] = (
                    f"saved:{extra.get('last_saved_sample', {}).get('sample_id')}" if state == "saved" else state
                )
            return
        if state == "checking":
            return
        level = "error" if state == "precise_check_failed" else "info"
        self._append_calibration_event(
            "sample_status",
            message,
            level=level,
            transition_key="auto_capture",
            transition_value=f"{state}:{message}",
        )

    def _calibration_progress_event(self, event: dict) -> None:
        job=getattr(self,'_calculation_job',None)
        if job is not None: job.emit(event)
        stage = event.get("stage")
        if stage == "intrinsic_started":
            camera_id = event["camera_id"]
            self._calibration_process["state"] = "solving_intrinsic"
            self._calibration_process["message"] = f"{camera_id.upper()} intrinsic calibration 진행 중"
            self._calibration_process["intrinsic"]["state"] = "in_progress"
            self._append_calibration_event("calibration", self._calibration_process["message"])
        elif stage == "intrinsic_completed":
            camera_id, rms = event["camera_id"], float(event["rms_reprojection_error_px"])
            intrinsic = self._calibration_process["intrinsic"]
            intrinsic["completed_cameras"].append(camera_id)
            intrinsic["rms_reprojection_error_px"][camera_id] = rms
            self._append_calibration_event("intrinsic", f"{camera_id.upper()} intrinsic 완료 · reprojection error {rms:.4f} px")
        elif stage == "intrinsic_all_completed":
            self._calibration_process["intrinsic"]["state"] = "completed"
            self._calibration_process["state"] = "solving_extrinsic"
            self._calibration_process["message"] = "Extrinsic/stereo calibration 진행 중"
            self._calibration_process["extrinsic"]["state"] = "in_progress"
            self._append_calibration_event("intrinsic", "Intrinsic calibration 완료")
        elif stage == "extrinsic_completed":
            pair_id, rms = event["pair_id"], float(event["stereo_rms_px"])
            extrinsic = self._calibration_process["extrinsic"]
            extrinsic["completed_pairs"].append(pair_id)
            extrinsic["stereo_rms_px"][pair_id] = rms
            self._append_calibration_event("extrinsic", f"{pair_id} stereo 완료 · RMS {rms:.4f} px")
        elif stage == "extrinsic_all_completed":
            self._calibration_process["extrinsic"]["state"] = "completed"
            self._append_calibration_event("extrinsic", "Extrinsic/stereo calibration 완료")
        elif stage == 'joint_refinement_started':
            self._calibration_process['message']='전체 카메라·보드 재투영 오차 최적화 중'
            self._append_calibration_event('optimization',self._calibration_process['message'])
        elif stage == 'joint_refinement_progress':
            self._calibration_process['message']=f"전체 최적화 · 잔차 평가 {event['residual_calls']}회 (수치 미분 포함)"
            self._append_calibration_event('optimization',self._calibration_process['message'])
        elif stage in {'board_poses_preparing','board_poses_prepared','extrinsic_started','extrinsic_processed'}:
            self._calibration_process['message'] = (
                f"{event['pair_id']} 연결 검사" if 'pair_id' in event else '보드 자세 계산·재사용 준비')
            self._append_calibration_event('calculation',self._calibration_process['message'])
        elif stage == 'joint_refinement_completed':
            self._append_calibration_event('optimization',f"전체 최적화 RMS {event['rms_before_px']:.3f} → {event['rms_after_px']:.3f}px")

    def start(self) -> None:
        try:
            self.provider.start()
            self.capture_error = None
        except Exception as exc:
            self.capture_error = str(exc)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._processing_loop, name="mocap-processing", daemon=True)
        self._recording_thread = threading.Thread(target=self._recording_loop, name="camera-recording-pump", daemon=True)
        self._thread.start()
        self._recording_thread.start()

    def stop(self) -> None:
        with self._shutdown_lock:
            if self._closed:
                return
            self._stop_event.set()
            if self._thread:
                self._thread.join()
            if self._recording_thread:
                self._recording_thread.join()
            # Stop producers first; drain and finalize recordings before disposal.
            if self.camera_recorder.recording:
                self.stop_camera_recording()
            else:
                self._system_telemetry.stop()
            self.recorder.stop()
            self.provider.stop()
            self._solver_executor.shutdown(wait=True, cancel_futures=True)
            self._world_candidate_executor.shutdown(wait=True, cancel_futures=False)
            self.calibration_session.close()
            self.pose_estimator.close()
            self._system_telemetry.stop()
            if self._pose_publisher is not None:
                self._pose_publisher.close()
            self._closed = True

    def start_camera_recording(
        self,
        fps: float | None = None,
        experiment_name: str | None = None,
        description: str | None = None,
        camera_profile: str | None = None,
    ) -> dict:
        frames = self.provider.get_latest_frame_set()
        if len(frames) != len(self.camera_order):
            raise RuntimeError("four synchronized camera frames are not ready")
        camera_status = self.provider.get_status()
        experiment = {
            "name": (experiment_name or "").strip() or None,
            "description": (description or "").strip() or None,
            "camera_profile": camera_profile or self.active_camera_profile,
            "mode": self.mode,
            "tracking_target": self.tracking_target,
            "active_marker_identity": self.config.get("crazyflie", {}).get("active_marker", {}).get("identity_profile"),
            "camera_controls": camera_status.get("v4l2_controls", {}),
            "analysis": "pending",
            "next_step": "run tools/analyze_led_sequence.py on this session after recording stops",
        }
        self._profiler.reset()
        reset_estimator_profile = getattr(self.pose_estimator, "reset_profiling", None)
        if callable(reset_estimator_profile):
            reset_estimator_profile()
        with self._lock:
            self._camera_diagnostic_events.clear()
            self._camera_diagnostic_dropped = 0
        session = self.camera_recorder.start(frames, fps=fps, experiment=experiment)
        self._system_telemetry.start(session)
        return self.camera_recorder.status()

    def stop_camera_recording(self) -> dict:
        session = self.camera_recorder.stop()
        telemetry = self._system_telemetry.stop()
        if session is not None:
            with self._lock:
                diagnostics = list(self._camera_diagnostic_events)
                dropped = self._camera_diagnostic_dropped
            diagnostics_path = session / "camera_diagnostics.jsonl"
            with diagnostics_path.open("w", encoding="utf-8") as handle:
                handle.write(json.dumps({"record_type": "metadata", "events": len(diagnostics),
                                         "dropped": dropped}) + "\n")
                for item in diagnostics:
                    handle.write(json.dumps({"record_type": "frame", **item}, allow_nan=False) + "\n")
            estimator_export = getattr(self.pose_estimator, "profiling_export", None)
            payload = {
                "created_at": datetime.now().astimezone().isoformat(),
                "runtime": self._profiler.export(),
                "active_marker": estimator_export() if callable(estimator_export) else None,
                "telemetry": telemetry,
            }
            temporary = session / "profiler.json.tmp"
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(session / "profiler.json")
        return self.camera_recorder.status()

    def _recording_loop(self) -> None:
        """Feed the bounded video queue independently of pose compute rate."""
        last_cycle = 0
        while not self._stop_event.is_set():
            if self._calculation_active.is_set():
                self._stop_event.wait(.05)
                continue
            if not self.camera_recorder.recording:
                time.sleep(0.02)
                continue
            frames = self.provider.get_latest_frame_set()
            if len(frames) != len(self.camera_order):
                time.sleep(0.005)
                continue
            cycle = int(frames[self.camera_order[0]].capture_cycle_id)
            if cycle == last_cycle:
                time.sleep(0.002)
                continue
            last_cycle = cycle
            self.camera_recorder.append(frames)

    def retry_camera(self) -> None:
        self.provider.stop()
        self.provider.start()
        self.capture_error = None

    def set_camera_exposure(self, exposure: int) -> dict:
        return self.set_camera_controls(exposure=exposure)

    def set_camera_controls(
        self,
        *,
        exposure: int | None = None,
        analogue_gain: int | None = None,
        frame_rate: int | None = None,
    ) -> dict:
        controls = {}
        if exposure is not None:
            controls["exposure"] = int(exposure)
        if analogue_gain is not None:
            controls["analogue_gain"] = int(analogue_gain)
        if frame_rate is not None:
            controls["frame_rate"] = int(frame_rate)
        if not controls:
            raise ValueError("at least one camera control is required")
        result = self.provider.set_v4l2_controls(controls)
        if result.get("applied") and result.get("verified", True):
            configured = dict(self.config["camera"].get("v4l2_controls") or {})
            configured.update(controls)
            self.config["camera"]["v4l2_controls"] = configured
            path = Path(self.config["camera"].get("controls_file", "config/camera_controls.yaml"))
            if not path.is_absolute():
                path = self.project_root / path
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(yaml.safe_dump({"v4l2_controls": configured}, sort_keys=False), encoding="utf-8")
            temporary.replace(path)
            result["persisted_file"] = str(path)
        return result

    def camera_profiles_status(self) -> dict:
        return {
            "active": self.active_camera_profile,
            "profiles": self.camera_profiles,
            "persisted_file": str(self.camera_profiles_path),
        }

    def save_camera_profile(
        self,
        profile_id: str | None,
        *,
        label: str,
        purpose: str,
        exposure: int,
        analogue_gain: int,
        frame_rate: int,
        apply: bool = True,
    ) -> dict:
        if profile_id is None:
            base = re.sub(r"[^a-z0-9]+", "_", str(label).lower()).strip("_")[:32]
            if not base:
                base = datetime.now().strftime("profile_%Y%m%d_%H%M%S")
            profile_id = base
            suffix = 2
            while profile_id in self.camera_profiles:
                profile_id = f"{base[:35]}_{suffix}"
                suffix += 1
        profile = {
            "label": str(label).strip() or profile_id,
            "purpose": str(purpose).strip(),
            "status": "user_saved",
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "controls": {
                "frame_rate": int(frame_rate),
                "exposure": int(exposure),
                "analogue_gain": int(analogue_gain),
            },
        }
        with self._camera_profile_lock:
            self.camera_profiles[profile_id] = profile
            self.camera_profiles_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.camera_profiles_path.with_suffix(self.camera_profiles_path.suffix + ".tmp")
            temporary.write_text(
                yaml.safe_dump({"camera_profiles": self.camera_profiles}, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            temporary.replace(self.camera_profiles_path)
        result = {
            "saved": True,
            "profile_id": profile_id,
            "profile": profile,
            "profile_persisted_file": str(self.camera_profiles_path),
        }
        if apply:
            result.update(self.apply_camera_profile(profile_id))
        return result

    def apply_camera_profile(self, profile_id: str) -> dict:
        profile = self.camera_profiles.get(profile_id)
        if profile is None:
            raise ValueError(f"unknown camera profile: {profile_id}")
        controls = dict(profile.get("controls") or {})
        result = self.set_camera_controls(
            exposure=controls.get("exposure"),
            analogue_gain=controls.get("analogue_gain"),
            frame_rate=controls.get("frame_rate"),
        )
        if result.get("applied") and result.get("verified", True):
            self.active_camera_profile = profile_id
        return {**result, "profile_id": profile_id, "profile": profile}

    def _checkerboard_signature(self) -> dict:
        return {
            "columns_inner_corners": self.checkerboard_spec.columns_inner_corners,
            "rows_inner_corners": self.checkerboard_spec.rows_inner_corners,
            "square_spacing": self.checkerboard_spec.square_spacing,
            "spacing_unit": self.checkerboard_spec.spacing_unit,
        }

    def _load_world_origin_candidates(self) -> None:
        loaded_candidates: list[dict] = []
        self._world_candidate_error = None
        store = getattr(self, "world_candidate_store", None)
        if store is None:
            return
        try:
            manifest = store.load()
            self._world_candidate_session_id = str(manifest.get("session_id") or self._world_candidate_session_id)
            active_date = None if self.calibration is None else self.calibration.get("calibration_date")
            expected_target = self._current_world_target_signature()
            for candidate in manifest.get("candidates", []):
                transform = np.asarray(candidate.get("T_rig_from_world"), dtype=np.float64)
                if transform.shape != (4, 4) or not np.isfinite(transform).all():
                    raise ValueError(f"{candidate.get('candidate_id', 'candidate')} transform is invalid")
                if candidate.get("source_calibration_date") != active_date:
                    raise ValueError("candidate set was created from a different calibration")
                saved_target = candidate.get("target")
                if saved_target is None and candidate.get("checkerboard"):
                    saved_target = {"type": "checkerboard", **candidate["checkerboard"]}
                if saved_target != expected_target:
                    raise ValueError("candidate set was created with a different world target profile")
                loaded_candidates.append(candidate)
            lock = getattr(self, "_world_candidate_lock", None)
            if lock is None:
                self._world_origin_candidates = loaded_candidates
            else:
                with lock:
                    self._world_origin_candidates = loaded_candidates
        except FileNotFoundError:
            self._world_origin_candidates = []
            return
        except (TypeError, ValueError) as exc:
            self._world_origin_candidates = []
            self._world_candidate_error = str(exc)

    def _persist_world_origin_candidates(self) -> None:
        store = getattr(self, "world_candidate_store", None)
        if store is None:
            return
        lock = getattr(self, "_world_candidate_lock", None)
        if lock is None:
            candidates = list(self._world_origin_candidates)
            session_id = self._world_candidate_session_id
        else:
            with lock:
                candidates = list(self._world_origin_candidates)
                session_id = self._world_candidate_session_id
        store.save(
            {
                "version": 2,
                "session_id": session_id,
                "updated_at": self._now_iso(),
                "target_candidate_count": int(self.config["tracking"].get("world_candidate_count", 3)),
                "candidates": candidates,
            }
        )

    def _world_candidate_quality(self, stable_transform: np.ndarray, candidates: list[np.ndarray]) -> dict:
        translation_errors = [
            float(np.linalg.norm(item[:3, 3] - stable_transform[:3, 3])) for item in candidates
        ]
        rotation_errors = [
            float(np.degrees(Rotation.from_matrix(item[:3, :3] @ stable_transform[:3, :3].T).magnitude()))
            for item in candidates
        ]
        translation_limit = float(self.config["tracking"].get("world_translation_outlier_m", 0.05))
        rotation_limit = float(self.config["tracking"].get("world_rotation_outlier_deg", 8.0))
        inliers = [
            index
            for index, (translation_error, rotation_error) in enumerate(zip(translation_errors, rotation_errors))
            if translation_error <= translation_limit and rotation_error <= rotation_limit
        ]
        ratio = len(inliers) / max(1, len(candidates))
        return {
            "accepted": ratio >= float(self.config["tracking"].get("world_min_inlier_ratio", 0.75)),
            "inlier_count": len(inliers),
            "sample_count": len(candidates),
            "inlier_ratio": round(ratio, 4),
            "translation_mean_mm": round(float(np.mean(translation_errors)) * 1000.0, 3),
            "translation_p95_mm": round(float(np.percentile(translation_errors, 95)) * 1000.0, 3),
            "translation_max_mm": round(float(np.max(translation_errors)) * 1000.0, 3),
            "rotation_mean_deg": round(float(np.mean(rotation_errors)), 4),
            "rotation_p95_deg": round(float(np.percentile(rotation_errors, 95)), 4),
            "rotation_max_deg": round(float(np.max(rotation_errors)), 4),
            "translation_limit_mm": round(translation_limit * 1000.0, 3),
            "rotation_limit_deg": rotation_limit,
        }

    def _world_candidate_save_in_progress(self) -> bool:
        future = getattr(self, "_world_candidate_save_future", None)
        # Keep candidate collection paused until the completion callback has
        # persisted the manifest and published the candidate.  Future.done()
        # becomes true before its callbacks finish, so checking done() here
        # leaves a small window where a second candidate can reuse the same
        # candidate number and race the manifest write.
        return future is not None

    def _save_world_candidate_files(self, candidate: dict, frame_copies: dict[str, np.ndarray]) -> dict:
        result = dict(candidate)
        candidate_directory = self.world_candidate_directory / result["session_id"] / result["candidate_id"]
        candidate_directory.mkdir(parents=True, exist_ok=False)
        images: dict[str, str] = {}
        for camera_id in self.camera_order:
            frame = frame_copies.get(camera_id)
            if frame is None:
                raise RuntimeError(f"missing {camera_id} frame for world-origin candidate")
            image_path = candidate_directory / f"{camera_id}.png"
            if not cv2.imwrite(str(image_path), frame):
                raise RuntimeError(f"failed to save {camera_id} image for world-origin candidate")
            images[camera_id] = str(image_path)
        result.update(
            state="candidate_ready",
            image_directory=str(candidate_directory),
            images=images,
            saved_at=self._now_iso(),
            writer_thread=threading.current_thread().name,
        )
        CalibrationStore(candidate_directory / "metadata.yaml").save(result)
        return result

    def _finish_world_candidate_save(self, future: Future) -> None:
        try:
            candidate = future.result()
            lock = getattr(self, "_world_candidate_lock", None)
            if lock is None:
                next_candidates = [*self._world_origin_candidates, candidate]
                session_id = self._world_candidate_session_id
            else:
                with lock:
                    next_candidates = [*self._world_origin_candidates, candidate]
                    session_id = self._world_candidate_session_id
            self.world_candidate_store.save(
                {
                    "version": 2,
                    "session_id": session_id,
                    "updated_at": self._now_iso(),
                    "target_candidate_count": int(self.config["tracking"].get("world_candidate_count", 3)),
                    "candidates": next_candidates,
                }
            )
            if lock is None:
                self._world_origin_candidates = next_candidates
            else:
                with lock:
                    self._world_origin_candidates = next_candidates
            count = len(next_candidates)
            self._world_candidate_error = None
            target_count = int(self.config["tracking"].get("world_candidate_count", 3))
            with self._lock:
                self._pose_processing.update(
                    state="world_candidates_ready" if count >= target_count else "world_candidate_saved",
                    world_init_samples=0,
                    world_candidate_count=count,
                    world_candidate_quality=candidate.get("quality"),
                    world_candidate_save_in_progress=False,
                    fresh=False,
                )
        except Exception as exc:
            self._world_candidate_error = str(exc)
            with self._lock:
                self._pose_processing.update(
                    state="world_candidate_save_failed",
                    world_candidate_save_in_progress=False,
                    fresh=False,
                )
        finally:
            self._world_candidate_save_future = None

    def _create_world_origin_candidate(self, *, require_fresh: bool, frames: dict | None = None) -> dict | None:
        if not self.calibration:
            raise RuntimeError("load or solve calibration first")
        if self._world_candidate_save_in_progress():
            return None
        target_count = int(self.config["tracking"].get("world_candidate_count", 3))
        if len(self._world_origin_candidates) >= target_count:
            return None
        required_samples = int(self.config["tracking"].get("world_init_samples", 15))
        candidates = list(self._world_candidates)
        if len(candidates) < required_samples:
            return None
        if require_fresh:
            completed = self._latest_pose_completed_monotonic
            maximum_age = float(self.config["tracking"].get("origin_max_pose_age_seconds", 1.0))
            age = None if completed is None else time.monotonic() - completed
            if age is None or age > maximum_age:
                raise RuntimeError(f"world target pose is stale: cycle {self._latest_rig_cycle_id}, age {age or 0.0:.2f}s")
            minimum_visible = int(self.config["tracking"].get("required_camera_observations", 2))
            if self._latest_rig_visible_cameras < minimum_visible:
                raise RuntimeError(
                    f"world target requires {minimum_visible} cameras; currently visible {self._latest_rig_visible_cameras}"
                )
        stable_transform = PoseFusion.robust_average(
            candidates,
            translation_outlier_m=float(self.config["tracking"].get("world_translation_outlier_m", 0.05)),
            rotation_outlier_deg=float(self.config["tracking"].get("world_rotation_outlier_deg", 8.0)),
        )
        if stable_transform is None:
            return None
        quality = self._world_candidate_quality(stable_transform, candidates)
        if not quality["accepted"]:
            with self._lock:
                self._pose_processing.update(state="world_stabilizing", world_candidate_quality=quality)
            return None
        roll, pitch, yaw = Rotation.from_matrix(stable_transform[:3, :3]).as_euler("xyz", degrees=True)
        candidate_number = len(self._world_origin_candidates) + 1
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        candidate_id = f"candidate_{candidate_number:02d}_{stamp}"
        candidate = {
            "version": 1,
            "state": "saving" if frames is not None else "candidate_ready",
            "candidate_id": candidate_id,
            "candidate_number": candidate_number,
            "session_id": self._world_candidate_session_id,
            "created_at": self._now_iso(),
            "source_calibration_file": self._active_calibration_file,
            "source_calibration_date": self.calibration.get("calibration_date"),
            "target": self._current_world_target_signature(),
            "sample_count": len(candidates),
            "required_samples": required_samples,
            "last_cycle_id": int(self._latest_rig_cycle_id),
            "visible_cameras": int(self._latest_rig_visible_cameras),
            "pose_in_rig": {
                "x_m": float(stable_transform[0, 3]),
                "y_m": float(stable_transform[1, 3]),
                "z_m": float(stable_transform[2, 3]),
                "roll_deg": float(roll),
                "pitch_deg": float(pitch),
                "yaw_deg": float(yaw),
            },
            "quality": quality,
            "image_directory": None,
            "images": {},
            "T_rig_from_world": stable_transform.tolist(),
        }
        self._world_candidates.clear()
        self._last_world_candidate_capture_s = time.monotonic()
        executor = getattr(self, "_world_candidate_executor", None)
        if frames is not None and executor is not None:
            frame_copies = {
                camera_id: frames[camera_id].frame.copy()
                for camera_id in self.camera_order
                if camera_id in frames
            }
            future = executor.submit(self._save_world_candidate_files, candidate, frame_copies)
            self._world_candidate_save_future = future
            with self._lock:
                self._pose_processing.update(
                    state="world_candidate_saving",
                    world_init_samples=0,
                    world_candidate_count=len(self._world_origin_candidates),
                    world_candidate_quality=quality,
                    world_candidate_save_in_progress=True,
                    fresh=False,
                )
            # Register only after the public state says "saving".  If the
            # worker finishes extremely quickly, add_done_callback may invoke
            # the callback synchronously in this thread.
            future.add_done_callback(self._finish_world_candidate_save)
            return candidate
        if frames is not None:
            candidate = self._save_world_candidate_files(candidate, {
                camera_id: frames[camera_id].frame.copy() for camera_id in self.camera_order if camera_id in frames
            })
        self._world_origin_candidates.append(candidate)
        self._persist_world_origin_candidates()
        self._world_candidate_error = None
        collection_complete = len(self._world_origin_candidates) >= target_count
        with self._lock:
            self._pose_processing.update(
                state="world_candidates_ready" if collection_complete else "world_candidate_saved",
                world_init_samples=0,
                world_candidate_count=len(self._world_origin_candidates),
                world_candidate_quality=quality,
                world_candidate_save_in_progress=False,
                fresh=False,
            )
        return candidate

    def world_origin_status(self) -> dict:
        active = bool(self.calibration and WorldFrame.is_set(self.calibration))
        lock = getattr(self, "_world_candidate_lock", None)
        if lock is None:
            candidates = list(getattr(self, "_world_origin_candidates", []))
        else:
            with lock:
                candidates = list(getattr(self, "_world_origin_candidates", []))
        target_count = int(self.config["tracking"].get("world_candidate_count", 3))
        collection_complete = len(candidates) >= target_count
        save_in_progress = self._world_candidate_save_in_progress()
        state = "set" if active else "saving" if save_in_progress else "candidates_ready" if collection_complete else "collecting" if getattr(self, "mode", "viewer") == "world" else "not_set"
        public_candidates = []
        for candidate in candidates:
            item = dict(candidate)
            item["image_urls"] = {
                camera_id: f"/api/world/candidates/{candidate['candidate_id']}/image/{camera_id}"
                for camera_id in candidate.get("images", {})
            }
            public_candidates.append(item)
        return {
            "state": state,
            "is_set": active,
            "candidate_ready": bool(candidates) and not active,
            "collection_complete": collection_complete,
            "candidate_count": len(candidates),
            "target_candidate_count": target_count,
            "save_in_progress": save_in_progress,
            "session_id": getattr(self, "_world_candidate_session_id", None),
            "candidate_manifest": None if getattr(self, "world_candidate_store", None) is None else str(self.world_candidate_store.path),
            "candidates": public_candidates,
            "candidate_error": getattr(self, "_world_candidate_error", None),
            "active_file": self._active_calibration_file if active else None,
            "active_candidate_id": None if not active else self.calibration.get("world", {}).get("source_candidate_id"),
            "execution": {
                "capture_thread": "arducam-capture",
                "world_detection_thread": "mocap-processing",
                "per_camera_detector_workers": len(self.camera_order),
                "lost_fast_detection_max_width": int(
                    self.config["tracking"].get("lost_fast_detection_max_width", 384)
                ),
                "lost_full_scan_interval": int(self.config["tracking"].get("lost_full_scan_interval", 5)),
                "image_writer_thread": "world-candidate-writer",
                "candidate_detection_active": getattr(self, "mode", "viewer") == "world" and not active and not collection_complete,
                "image_save_in_progress": save_in_progress,
                "capture_queue_depth": 1,
            },
        }

    def world_candidate_image_path(self, candidate_id: str, camera_id: str) -> Path:
        if camera_id not in self.camera_order:
            raise FileNotFoundError(camera_id)
        candidate = next((item for item in self._world_origin_candidates if item.get("candidate_id") == candidate_id), None)
        if candidate is None:
            raise FileNotFoundError(candidate_id)
        image_value = candidate.get("images", {}).get(camera_id)
        if not image_value:
            raise FileNotFoundError(f"{candidate_id}/{camera_id}")
        path = Path(image_value).resolve()
        root = self.world_candidate_directory.resolve()
        if root not in path.parents or not path.is_file():
            raise FileNotFoundError(path)
        return path

    def set_mode(self, mode: str) -> None:
        if mode not in self.modes:
            raise ValueError(f"mode must be one of {sorted(self.modes)}")
        if mode == "world":
            self._replace_pose_estimator(self.world_target, "world")
        elif mode == "tracking":
            self._replace_pose_estimator(self.tracking_target, "tracking")
        with self._lock:
            previous_mode = self.mode
            self.mode = mode
            if previous_mode != mode:
                self._mode_generation = getattr(self, "_mode_generation", 0) + 1
            if mode in {"world", "tracking"} and previous_mode != mode:
                self.pose_estimator.reset()
                self._latest_pose = None
                self._latest_rig_transform = None
                self._latest_rig_cycle_id = 0
                self._latest_rig_visible_cameras = 0
                self._latest_pose_completed_monotonic = None
                self._camera_pose_status = {}
                self._pose_processing.update(
                    state="waiting_for_target",
                    last_cycle_id=0,
                    last_duration_ms=None,
                    last_visible_cameras=0,
                    last_completed_age_s=None,
                    fresh=False,
                )
                self._last_pose_detection_s = 0.0
                if mode == "tracking":
                    # Do not include time spent in another mode in the live FPS
                    # average. It previously made a healthy pipeline appear as
                    # 0-2 FPS after returning to Tracking.
                    self._tracking_times.clear()
                    self._valid_tracking_times.clear()
                    self._pose_processing.update(processed_sets=0, valid_sets=0, skipped_capture_sets=0, counter_last_cycle_id=0)
                if mode == "world":
                    if self.calibration and WorldFrame.is_set(self.calibration):
                        self._pose_processing.update(state="world_origin_saved")
                    elif len(self._world_origin_candidates) >= int(self.config["tracking"].get("world_candidate_count", 3)):
                        self._pose_processing.update(
                            state="world_candidates_ready",
                            world_candidate_count=len(self._world_origin_candidates),
                            world_init_samples=0,
                            fresh=False,
                        )
                    else:
                        self._world_candidates.clear()
        if mode == "calibration":
            if previous_mode != mode:
                self.calibration_session.clear_live_observations()
            active_session = (self.calibration or {}).get('source_session',{}).get('session_id')
            collecting_new_session = self._calibration_process["state"]=="completed" and active_session!=self.calibration_session.status().get('session_id')
            if self._calibration_process["state"] in {"idle", "failed"} or collecting_new_session:
                self._calibration_process.update(state="collecting", message="Calibration sample 수집 진행 중", last_error=None)
            label = "ArUco 보드" if self.calibration_target == "aruco" else "체커보드"
            self._set_auto_capture_status("waiting_for_overlap", f"2대 이상에서 {label} 검출 대기 중")
            self._append_calibration_event("calibration", "Calibration sample 수집 시작", transition_key="mode", transition_value="calibration")

    def update_checkerboard(self, columns: int, rows: int, spacing: float, unit: str) -> None:
        if columns < 3 or rows < 3 or spacing <= 0:
            raise ValueError("checkerboard requires >=3 inner corners and positive spacing")
        requested_spec = CheckerboardSpec(columns, rows, spacing, unit)
        self.checkerboard_spec = requested_spec
        self.checkerboard_specs["calibration"] = requested_spec
        if self.calibration_target != "checkerboard":
            self.calibration_target = "checkerboard"
        changed = self.calibration_session.update_spec(requested_spec)
        self.spec = requested_spec
        if self.mode == "calibration":
            self._replace_pose_estimator("checkerboard", "calibration")
        if changed:
            self._world_origin_candidates = []
            self._world_candidate_session_id = datetime.now().strftime("session_%Y%m%d_%H%M%S")
            self._world_candidates.clear()
            self._persist_world_origin_candidates()
            self._calibration_process.update(state="collecting", message="Checkerboard 설정 변경 · sample 다시 수집", last_error=None)
            self._calibration_collection.update(restored_samples=0, restore_errors=[])
            message = f"Checkerboard 설정 변경: {columns}x{rows} inner corners, {spacing} {unit} · 새 sample session 시작"
        else:
            message = f"Checkerboard 설정 동일: {columns}x{rows}, {spacing} {unit} · 기존 sample 유지"
        self._append_calibration_event("settings", message)
        self._persist_setup_target_state()

    def setup_targets_status(self) -> dict:
        return {
            "calibration": {
                "target": self.calibration_target,
                "profile_id": self.calibration_profile_id if self.calibration_target == "aruco" else None,
                "signature": self._target_signature(self.spec),
            },
            "world": {
                "target": self.world_target,
                "profile_id": self.world_profile_id if self.world_target == "aruco" else None,
                "signature": self._current_world_target_signature(),
            },
            "tracking": {
                "target": self.tracking_target,
                "profile_id": self.tracking_profile_id if self.tracking_target == "aruco" else None,
                "signature": self._target_signature(self._board_spec(self.tracking_target, self.tracking_profile_id, "tracking")) if self.tracking_target in {"checkerboard", "aruco"} else {"type": self.tracking_target},
            },
            "aruco_profiles": {
                profile_id: spec.signature() for profile_id, spec in self.aruco_profiles.items()
            },
        }

    def configure_setup_target(
        self,
        scope: str,
        target: str,
        profile_id: str = "profile_1",
        profile: dict | None = None,
    ) -> dict:
        if scope not in {"calibration", "world", "tracking"}:
            raise ValueError("scope must be calibration, world, or tracking")
        if target not in {"checkerboard", "aruco"} and not (scope=="world" and target in {"active_marker","single_blob"}):
            raise ValueError("unsupported target for this setup scope")
        current_target = getattr(self, f"{scope}_target")
        current_profile_id = getattr(self, f"{scope}_profile_id", "profile_1")
        previous_signature = self._target_signature(self._board_spec(current_target, current_profile_id, scope)) if current_target in {"checkerboard", "aruco"} else {"type": current_target}
        if target == "aruco" and profile is not None:
            scoped_spec = aruco_spec_from_mapping(profile_id, profile)
            self.aruco_profiles[profile_id] = scoped_spec
            self.scope_aruco_specs[scope] = scoped_spec
        elif target == "aruco":
            self.scope_aruco_specs[scope] = self.aruco_profiles[profile_id]
        elif profile is not None:
            self.checkerboard_specs[scope] = CheckerboardSpec(
                int(profile["columns_inner_corners"]), int(profile["rows_inner_corners"]),
                float(profile["square_spacing"]), str(profile["spacing_unit"]),
            )
            if scope == "calibration":
                self.checkerboard_spec = self.checkerboard_specs[scope]
        spec = self._board_spec(target, profile_id, scope) if target in {"checkerboard","aruco"} else None
        new_signature = self._target_signature(spec) if spec is not None else {"type":target}
        if scope == "world":
            if self.calibration and WorldFrame.is_set(self.calibration):
                raise RuntimeError("release the active world origin before changing its target")
            if target=="single_blob":
                from .led_world_origin import retained_rotation
                retained_rotation(self.calibration or {})
            changed = target != self.world_target or profile_id != self.world_profile_id or previous_signature != new_signature
            self.world_target = target
            self.world_profile_id = profile_id
            if changed:
                self._world_origin_candidates = []
                self._world_candidate_session_id = datetime.now().strftime("session_%Y%m%d_%H%M%S")
                self._world_candidates.clear()
                self._persist_world_origin_candidates()
                if self.mode == "world":
                    self._replace_pose_estimator(target, "world")
            self._persist_setup_target_state()
            return self.setup_targets_status()

        if scope == "tracking":
            changed = target != self.tracking_target or profile_id != self.tracking_profile_id or previous_signature != new_signature
            self.tracking_target = target
            self.tracking_profile_id = profile_id
            if changed:
                self._trajectory.clear()
                if self.mode == "tracking":
                    self._replace_pose_estimator(target, "tracking")
                with self._lock:
                    self._latest_pose = None
                    self._latest_rig_transform = None
                    self._camera_pose_status = {}
                    self._pose_processing.update(state="waiting_for_target", fresh=False)
            self._persist_setup_target_state()
            return self.setup_targets_status()

        if self._calibration_process["state"] in {"solving_intrinsic", "solving_extrinsic"}:
            raise RuntimeError("cannot change calibration target while solving")
        changed = target != self.calibration_target or self._target_signature(spec) != self._target_signature(self.spec)
        self.calibration_target = target
        self.calibration_profile_id = profile_id
        self.spec = spec
        if changed:
            self.calibration_session.close()
            board = self.config["checkerboard"]
            self.calibration_session = CalibrationSession(
                self.camera_order,
                spec,
                int(board.get("min_samples", 12)),
                self._calibration_sample_root(spec),
                float(board.get("auto_capture_min_corner_motion_px", 12.0)),
            )
            self.calibration_candidate = None
            self._candidate_file = None
            self._calibration_process.update(
                state="collecting",
                message=f"{target} profile selected · collect new samples",
                last_error=None,
                result_saved=False,
                candidate_file=None,
                quality=None,
            )
            self._calibration_collection.update(
                restored_samples=self.calibration_session.restored_sample_count,
                restore_errors=list(self.calibration_session.restore_errors),
            )
            self._append_calibration_event("settings", f"Calibration target: {target} / {profile_id}")
        self._persist_setup_target_state()
        return self.setup_targets_status()

    def set_tracking_target(self, target: str) -> dict:
        normalized = target.replace("-", "_")
        if normalized not in {"checkerboard", "aruco", "active_marker", "single_blob", "two_led"}:
            raise ValueError("unsupported tracking target")
        if normalized == "active_marker" and not self.config.get("crazyflie", {}).get("active_marker", {}).get("live_enabled", False):
            raise RuntimeError("Active Marker live tracking is disabled by configuration")
        if normalized != self.tracking_target:
            self.tracking_target = normalized
            self.config["tracking"]["target"] = normalized
            self._trajectory.clear()
            if self.mode == "tracking":
                self._replace_pose_estimator(normalized, "tracking")
            with self._lock:
                self._latest_pose = None
                self._latest_rig_transform = None
                self._camera_pose_status = {}
                self._pose_processing.update(state="waiting_for_target", fresh=False)
        self._persist_setup_target_state()
        return self.setup_targets_status()["tracking"]

    def set_active_marker_identity_profile(self, profile_id: str) -> dict:
        """Select the camera-side LED identity rule without touching motors."""
        cf = self.config.setdefault("crazyflie", {})
        marker_path = Path(cf.get("active_marker_config", "config/active_marker.yaml"))
        if not marker_path.is_absolute():
            marker_path = self.project_root / marker_path
        document = yaml.safe_load(marker_path.read_text(encoding="utf-8")) or {}
        profiles = document.get("association", {}).get("profiles", {})
        if profile_id not in profiles:
            raise ValueError(f"Active Marker identity profile not found: {profile_id}")
        cf.setdefault("active_marker", {})["identity_profile"] = profile_id
        if self.mode == "tracking" and self.tracking_target == "active_marker":
            self._replace_pose_estimator("active_marker", "tracking")
            with self._lock:
                self._trajectory.clear()
                self._latest_pose = None
                self._latest_rig_transform = None
                self._camera_pose_status = {}
                self._pose_processing.update(state="waiting_for_target", fresh=False)
        return {
            "profile": profile_id,
            "available_profiles": sorted(profiles),
            "acquisition": self.pose_estimator.acquisition_status()
            if self.tracking_target == "active_marker" and self.mode == "tracking"
            else None,
        }

    def _processing_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._calculation_active.is_set():
                self._processing_paused.set()
                self._stop_event.wait(.05)
                continue
            self._processing_paused.clear()
            frames = self.provider.get_latest_frame_set()
            current_mode = self.mode
            # Tracking may use the remaining calibrated views. Calibration and
            # world-origin collection still require the complete camera set.
            frames = {key: frame for key, frame in frames.items()
                      if key in self.camera_order and frame.camera_id == key}
            if not frames or (current_mode != "tracking" and len(frames) != len(self.camera_order)):
                time.sleep(0.02)
                continue
            # Never triangulate a missing view using another capture's pixels.
            stamps = [frame.timestamp_monotonic_s for frame in frames.values()]
            if (len({frame.capture_cycle_id for frame in frames.values()}) != 1
                    or not all(np.isfinite(stamp) for stamp in stamps)
                    or max(stamps) - min(stamps) > 0.01):
                time.sleep(0.005)
                continue
            cycle = next(iter(frames.values())).capture_cycle_id
            if cycle == self._last_processed_cycle:
                time.sleep(0.005)
                continue
            self._last_processed_cycle = cycle
            mode_generation = getattr(self, "_mode_generation", 0)
            if current_mode == "calibration" and self._calibration_process["state"] not in {"solving_intrinsic", "solving_extrinsic"}:
                detection_fps = max(0.1, float(self.config["checkerboard"].get("live_detection_fps", 2.0)))
                now = time.monotonic()
                if now - self._last_calibration_detection_s >= 1.0 / detection_fps:
                    detection_started = time.perf_counter()
                    detection_width = int(self.config["tracking"].get("aruco_detection_max_width", 1280)) if self.calibration_target == "aruco" else 640
                    observations = self.calibration_session.inspect(frames, precise=False, max_width=detection_width)
                    self._last_calibration_detection_s = now
                    self._calibration_collection["live_checks"] += 1
                    self._calibration_collection["last_live_detection_ms"] = round(
                        (time.perf_counter() - detection_started) * 1000.0, 1
                    )
                    self._record_detection_transitions(observations)
                    detected_count = sum(bool(observations.get(camera_id) and observations[camera_id].found) for camera_id in self.camera_order)
                    auto_enabled = bool(self.config["checkerboard"].get("auto_capture", True))
                    auto_interval = max(0.2, float(self.config["checkerboard"].get("auto_capture_interval_seconds", 1.5)))
                    if detected_count < 2:
                        target_label = "ArUco 보드" if self.calibration_target == "aruco" else "체커보드"
                        self._set_auto_capture_status("waiting_for_overlap", f"2대 이상에서 {target_label} 검출 대기 · 현재 {detected_count}대")
                    elif auto_enabled and now - self._last_auto_capture_attempt_s >= auto_interval:
                        self._calibration_collection["overlap_candidates"] = self._calibration_collection.get("overlap_candidates",0)+1
                        self._calibration_collection["all_four_candidates"] += int(detected_count==len(self.camera_order))
                        self._last_auto_capture_attempt_s = now
                        self._set_auto_capture_status("checking", "전체 해상도 코너 정밀화 및 저장 중", last_attempt_cycle_id=cycle)
                        capture_started = time.perf_counter()
                        try:
                            saved = self.calibration_session.capture(
                                frames,
                                require_all=False,
                                source="auto",
                                reject_similar=True,
                                precomputed_observations=observations,
                            )
                            self._calibration_collection["accepted_samples"] += 1
                            message = f"Calibration sample {saved['sample_id']} accepted · {saved['image_directory']}"
                            self._set_auto_capture_status("saved", message, last_saved_sample=saved)
                            self._append_calibration_event("sample_accepted", message)
                        except CalibrationCaptureSkipped as exc:
                            self._calibration_collection["duplicate_rejections"] += 1
                            self._set_auto_capture_status("waiting_for_pose_change", f"Calibration sample rejected · {exc}")
                        except RuntimeError as exc:
                            self._calibration_collection["refine_rejections"] += 1
                            self._set_auto_capture_status("precise_check_failed", f"Calibration sample rejected · {exc}")
                        finally:
                            self._calibration_collection["last_capture_ms"] = round(
                                (time.perf_counter() - capture_started) * 1000.0, 1
                            )
            elif current_mode in {"world", "tracking"} and self.calibration and self.calibration.get("calibrated"):
                if current_mode == "world" and WorldFrame.is_set(self.calibration):
                    with self._lock:
                        self._pose_processing.update(
                            state="world_origin_saved",
                            world_init_samples=len(self._world_candidates),
                            fresh=False,
                        )
                    continue
                target_candidate_count = int(self.config["tracking"].get("world_candidate_count", 3))
                if current_mode == "world" and self._world_candidate_save_in_progress():
                    with self._lock:
                        self._pose_processing.update(
                            state="world_candidate_saving",
                            world_candidate_save_in_progress=True,
                            fresh=False,
                        )
                    continue
                if current_mode == "world" and len(self._world_origin_candidates) >= target_candidate_count:
                    with self._lock:
                        self._pose_processing.update(
                            state="world_candidates_ready",
                            world_init_samples=0,
                            world_candidate_count=len(self._world_origin_candidates),
                            fresh=False,
                        )
                    continue
                now = time.monotonic()
                detection_fps = max(0.1, float(self.config["tracking"].get("pose_detection_fps", 5.0)))
                every_capture = current_mode == "tracking" and self.config["tracking"].get("process_every_capture", True)
                if not every_capture and now - self._last_pose_detection_s < 1.0 / detection_fps:
                    continue
                self._last_pose_detection_s = now
                total_started = time.perf_counter()
                processing_started = time.perf_counter()
                estimator = self.pose_estimator
                estimator_generation = getattr(self, "_pose_estimator_generation", 0)
                minimum_visible = max(2, int(self.config["tracking"].get("required_camera_observations", 2)))
                try:
                    if len(frames) >= minimum_visible:
                        estimates, observations = estimator.estimate_all(frames, self.calibration)
                    else:
                        # One camera cannot establish a fresh multi-view pose.
                        # Publish invalidity through the normal CSV/IPC path;
                        # do not let a one-view PnP update the marker history.
                        estimates, observations = [], {
                            key: {"reason": "insufficient_camera_frames"} for key in frames
                        }
                except Exception as exc:
                    # A target/profile swap or one malformed OpenCV frame must
                    # not permanently kill the sole mocap-processing thread.
                    # Publish no stale pose and retry on the next fresh frame.
                    with self._lock:
                        self._latest_pose = None
                        self._latest_rig_transform = None
                        self._latest_pose_completed_monotonic = None
                        self._camera_pose_status = {}
                        self._pose_processing.update(
                            state="processing_error",
                            fresh=False,
                            processing_error_count=int(
                                self._pose_processing.get("processing_error_count", 0)
                            ) + 1,
                            last_processing_error=f"{type(exc).__name__}: {exc}",
                        )
                    time.sleep(0.01)
                    continue
                # A completed calculation from the previous mode must not
                # publish into a newly entered Tracking session.
                if (current_mode != self.mode
                        or mode_generation != getattr(self, "_mode_generation", 0)
                        or estimator_generation != getattr(self, "_pose_estimator_generation", 0)):
                    continue
                pose_estimation_wall_ms = (time.perf_counter() - processing_started) * 1000.0
                if current_mode == "world":
                    self._profiler.add_ms("T_world_detect", pose_estimation_wall_ms)
                for estimate in estimates:
                    self._profiler.add_ms("T_gray", estimate.gray_ms or 0.0)
                    self._profiler.add_ms("T_preprocess", estimate.gray_ms or 0.0)
                    self._profiler.add_ms("T_checkerboard_detect", estimate.detection_ms or 0.0)
                    self._profiler.add_ms("T_corner_refine", estimate.corner_refine_ms or 0.0)
                    self._profiler.add_ms("T_optical_flow", estimate.optical_flow_ms or 0.0)
                    self._profiler.add_ms("T_pnp", estimate.pnp_ms or 0.0)
                fusion_started = time.perf_counter()
                fused_rig = PoseFusion.fuse(estimates)
                self._profiler.add_ms("T_multicam_fusion", (time.perf_counter() - fusion_started) * 1000.0)
                timestamp = next(iter(frames.values())).timestamp_unix_s
                visible = sum(1 for item in estimates if item.valid)
                fusion_diagnostics = PoseFusion.diagnostics(estimates, minimum_visible, fused_transform=fused_rig)
                camera_diagnostics = {
                    camera_id: {
                        **(observations.get(camera_id) or {}),
                        "pose_valid": bool(next((item.valid for item in estimates if item.camera_id == camera_id), False)),
                        "pose_reason": next((item.reason for item in estimates if item.camera_id == camera_id), None),
                    }
                    for camera_id in frames
                } if (current_mode == "tracking"
                      and self.tracking_target in {"active_marker", "single_blob", "two_led"}
                      and isinstance(observations, dict)) else {}
                if fused_rig is not None and visible >= minimum_visible:
                    if current_mode == "world":
                        world_transform=fused_rig.copy()
                        if self.world_target=="single_blob":
                            from .led_world_origin import origin_from_point
                            try:world_transform=origin_from_point(self.calibration,world_transform)
                            except RuntimeError as exc:
                                self._world_candidates.clear()
                                self._world_candidate_error=str(exc)
                                continue
                        if visible >= minimum_visible:
                            self._world_candidates.append(world_transform)
                            required_samples = int(self.config["tracking"].get("world_init_samples", 15))
                            capture_interval = float(self.config["tracking"].get("world_candidate_capture_interval_seconds", 0.5))
                            if (
                                len(self._world_candidates) >= required_samples
                                and time.monotonic() - self._last_world_candidate_capture_s >= capture_interval
                            ):
                                self._create_world_origin_candidate(require_fresh=False, frames=frames)
                        else:
                            self._world_candidates.clear()
                    transform = fused_rig
                    frame_name = "rig"
                    if WorldFrame.is_set(self.calibration):
                        transform_started = time.perf_counter()
                        transform = WorldFrame.target_in_world(self.calibration, fused_rig)
                        self._profiler.add_ms("T_world_transform", (time.perf_counter() - transform_started) * 1000.0)
                        frame_name = "world"
                    pose = tracking_pose_from_transform(transform, timestamp, cycle, visible, frame_name)
                    if getattr(estimator, "orientation_valid", True) is False:
                        pose.orientation_valid = False
                        pose.roll = pose.pitch = pose.yaw = float("nan")
                    if current_mode == "tracking":
                        trajectory_started = time.perf_counter()
                        self._trajectory.append(pose.to_dict())
                        self._valid_tracking_times.append(time.monotonic())
                        self._profiler.add_ms("T_trajectory", (time.perf_counter() - trajectory_started) * 1000.0)
                else:
                    if current_mode == "world":
                        self._world_candidates.clear()
                    pose = TrackingPose(timestamp, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), visible, False, cycle, "none")
                pose.capture_monotonic_s = next(iter(frames.values())).timestamp_monotonic_s
                if current_mode == "tracking" and self._pose_publisher is not None:
                    if pose.valid and transform is not None:
                        position_m = np.asarray(transform[:3, 3], dtype=np.float64)
                        quaternion_xyzw = Rotation.from_matrix(transform[:3, :3]).as_quat()
                    else:
                        position_m = np.zeros(3, dtype=np.float64)
                        quaternion_xyzw = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
                    self._pose_publisher.publish(
                        capture_monotonic_s=next(iter(frames.values())).timestamp_monotonic_s,
                        position_m=position_m,
                        quaternion_xyzw=quaternion_xyzw,
                        # Pointer position is available to the UI/recorder, not
                        # an identified aircraft body pose for flight consumers.
                        valid=pose.valid and pose.orientation_valid,
                        visible_cameras=visible,
                        quality={
                            "frame_name": pose.frame_name,
                            "tracking_target": self.tracking_target,
                            "position_valid": pose.valid,
                            "orientation_valid": pose.orientation_valid,
                            "minimum_visible_cameras": minimum_visible,
                            "fusion": fusion_diagnostics,
                            "camera_diagnostics": camera_diagnostics,
                        },
                    )
                if current_mode == "tracking" and self.camera_recorder.recording:
                    diagnostic_event = {
                        "frame_id": int(cycle),
                        "capture_monotonic_s": float(next(iter(frames.values())).timestamp_monotonic_s),
                        "capture_unix_s": float(timestamp),
                        "pose_valid": bool(pose.valid),
                        "visible_cameras": int(visible),
                        "camera_diagnostics": camera_diagnostics,
                        "fusion": fusion_diagnostics,
                    }
                    with self._lock:
                        if len(self._camera_diagnostic_events) == self._camera_diagnostic_events.maxlen:
                            self._camera_diagnostic_dropped += 1
                        self._camera_diagnostic_events.append(diagnostic_event)
                completed = time.monotonic()
                if current_mode == "tracking":
                    logging_started = time.perf_counter()
                    self.recorder.append(pose)
                    self._profiler.add_ms("T_logging", (time.perf_counter() - logging_started) * 1000.0)
                    self._tracking_times.append(completed)
                total_ms = (time.perf_counter() - total_started) * 1000.0
                self._profiler.add_ms("T_vision_total", total_ms)
                self._profiler.add_ms("T_total", total_ms)
                self._profiler.add_ms("T_end_to_end_latency", max(0.0, completed - next(iter(frames.values())).timestamp_monotonic_s) * 1000.0)
                with self._lock:
                    if current_mode == "tracking":
                        previous_cycle = self._pose_processing.get("counter_last_cycle_id", 0)
                        skipped = max(0, cycle - previous_cycle - 1) if previous_cycle else 0
                        self._pose_processing["processed_sets"] = self._pose_processing.get("processed_sets", 0) + 1
                        self._pose_processing["valid_sets"] = self._pose_processing.get("valid_sets", 0) + int(pose.valid)
                        self._pose_processing["skipped_capture_sets"] = self._pose_processing.get("skipped_capture_sets", 0) + skipped
                        self._pose_processing["counter_last_cycle_id"] = cycle
                    self._latest_pose = pose
                    self._latest_rig_transform = fused_rig if visible >= minimum_visible else None
                    self._latest_rig_cycle_id = cycle
                    self._latest_rig_visible_cameras = visible
                    self._latest_pose_completed_monotonic = completed
                    self._camera_pose_status = {item.camera_id: item.status_dict() for item in estimates}
                    candidate_collection_complete = bool(
                        current_mode == "world" and len(self._world_origin_candidates) >= target_candidate_count
                    )
                    self._pose_processing.update(
                        state="world_candidates_ready" if candidate_collection_complete else "pose_valid" if pose.valid else "board_not_found",
                        last_cycle_id=cycle,
                        last_duration_ms=round((time.perf_counter() - processing_started) * 1000.0, 1),
                        last_visible_cameras=visible,
                        input_camera_count=len(frames),
                        missing_camera_ids=[key for key in self.camera_order if key not in frames],
                        last_completed_age_s=0.0,
                        fresh=not candidate_collection_complete,
                        world_init_samples=len(self._world_candidates),
                        world_candidate_count=len(self._world_origin_candidates),
                        fusion=fusion_diagnostics,
                    )

    def preview_frame(self, camera_id: str, view: str | None = None, *, native: bool = False) -> np.ndarray | None:
        calculating=getattr(self,'_calculation_active',None)
        if calculating is not None and calculating.is_set():
            return None
        packet = self.provider.get_latest_frame(camera_id)
        if packet is None:
            return None
        if native:
            # Read-only consumer: resize/JPEG create their own output. Avoid
            # copying/expanding the full-resolution mono image for preview.
            return packet.frame
        # Every mode receives clean sensor pixels. Existing detection/calibration
        # results are exposed as lightweight JSON status below the video.
        frame = packet.frame.copy()
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        return frame

    def capture_calibration_sample(self) -> dict:
        if self._calculation_active.is_set():
            raise RuntimeError('보정 계산 중에는 샘플을 추가하지 않습니다')
        try:
            saved = self.calibration_session.capture(
                self.provider.get_latest_frame_set(), require_all=False, source="manual", reject_similar=False
            )
            self._append_calibration_event("sample_accepted", f"Calibration sample {saved['sample_id']} accepted · {saved['image_directory']}")
            return saved
        except RuntimeError as exc:
            self._append_calibration_event("sample_rejected", f"Calibration sample rejected · {exc}", level="warning")
            raise

    def start_new_calibration_session(self) -> dict:
        if self._calibration_process["state"] in {"solving_intrinsic", "solving_extrinsic"}:
            raise RuntimeError("cannot start a new session while calibration is calculating")
        result = self.calibration_session.start_new_session()
        self.calibration_candidate = None
        self._candidate_file = None
        self._calibration_process.update(
            state="collecting",
            message="새 calibration session 수집 중",
            started_at=self._now_iso(),
            completed_at=None,
            failed_at=None,
            last_error=None,
            intrinsic={"state": "not_started", "completed_cameras": [], "rms_reprojection_error_px": {}},
            extrinsic={"state": "not_started", "completed_pairs": [], "stereo_rms_px": {}},
            result_saved=False,
            saved_file=None,
            candidate_file=None,
            quality=None,
        )
        self._calibration_collection.update(
            live_checks=0,
            all_four_candidates=0,
            accepted_samples=0,
            duplicate_rejections=0,
            refine_rejections=0,
            last_live_detection_ms=None,
            last_capture_ms=None,
            restored_samples=0,
            restore_errors=[],
        )
        self._set_auto_capture_status("waiting_for_overlap", "새 세션 · 두 대 이상에서 보드 검출 대기 중")
        self._append_calibration_event("session", f"새 calibration session 시작: {result['session_id']}")
        return self.calibration_session.status()

    def _assess_calibration_quality(self, result: dict, session_status: dict) -> dict:
        settings = self.config.get("calibration_validation", {})
        intrinsic_warn = float(settings.get("intrinsic_rms_warn_px", 1.0))
        intrinsic_fail = float(settings.get("intrinsic_rms_fail_px", 3.0))
        stereo_warn = float(settings.get("stereo_rms_warn_px", 1.5))
        stereo_fail = float(settings.get("stereo_rms_fail_px", 4.0))
        baseline_warn = float(settings.get("baseline_relative_warn", 0.25))
        baseline_fail = float(settings.get("baseline_relative_fail", 0.60))
        camera_rms = {
            camera_id: float(item["rms_reprojection_error_px"])
            for camera_id, item in result.get("cameras", {}).items()
        }
        stereo_rms = {
            pair_id: float(item["stereo_rms_px"])
            for pair_id, item in result.get("pairwise_extrinsics", {}).items()
        }
        references = settings.get("reference_baselines_m", {})
        measured = result.get('camera_layout',{}).get('measured_baselines_m',{})
        references = {**references,**measured}
        baseline_checks = {}
        warnings, failures = [], []
        model_failures=[]
        if result.get('camera_count') is not None:
            if len(result.get('cameras',{})) != int(result['camera_count']):
                model_failures.append('declared camera count does not match solved cameras')
            for camera_id,item in result.get('cameras',{}).items():
                k=np.asarray(item.get('K',[]),dtype=float)
                t=np.asarray(item.get('T_cam_from_rig',[]),dtype=float)
                distortion=np.asarray(item.get('distortion',[]),dtype=float)
                if (k.shape!=(3,3) or not np.isfinite(k).all() or k[0,0]<=0 or k[1,1]<=0
                        or not np.allclose(k[2],[0,0,1],atol=1e-8) or not np.isfinite(distortion).all()):
                    model_failures.append(f'{camera_id} invalid intrinsic/distortion model')
                if (t.shape!=(4,4) or not np.isfinite(t).all()
                        or not np.allclose(t[3],[0,0,0,1],atol=1e-8)
                        or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-5)
                        or not np.isclose(np.linalg.det(t[:3,:3]),1.,atol=1e-5)):
                    model_failures.append(f'{camera_id} invalid rigid camera transform')
        failures.extend(model_failures)
        readiness=session_status.get('readiness')
        if readiness is not None and not readiness.get('ready'):
            failures.append('camera sample/connectivity requirements not satisfied')
        optimization=result.get('optimization')
        if optimization:
            if not optimization.get('accepted'):
                failures.append('joint camera/board refinement was rejected')
            for camera_id,value in optimization.get('camera_rms_px',{}).items():
                if not np.isfinite(value) or value>stereo_fail:failures.append(f'{camera_id} joint RMS {value:.3f}px')
                elif value>stereo_warn:warnings.append(f'{camera_id} joint RMS {value:.3f}px')
            if not optimization.get('converged'):warnings.append('joint refinement reached its iteration limit; inspect residuals')
            for camera_id,metrics in optimization.get('camera_residuals_px',{}).items():
                p95=metrics.get('p95_px')
                if p95 is None or not np.isfinite(p95):failures.append(f'{camera_id} residual distribution invalid')
                elif p95>stereo_fail:warnings.append(f'{camera_id} joint point p95 {p95:.3f}px exceeds {stereo_fail:.1f}px; inspect individual views')
        for camera_id, value in camera_rms.items():
            if not np.isfinite(value) or value > intrinsic_fail:
                failures.append(f"{camera_id} intrinsic RMS {value:.3f}px")
            elif value > intrinsic_warn:
                warnings.append(f"{camera_id} intrinsic RMS {value:.3f}px")
        for pair_id, value in stereo_rms.items():
            if not np.isfinite(value) or value > stereo_fail:
                failures.append(f"{pair_id} stereo RMS {value:.3f}px")
            elif value > stereo_warn:
                warnings.append(f"{pair_id} stereo RMS {value:.3f}px")
            if pair_id in references:
                estimated = float(result["pairwise_extrinsics"][pair_id]["baseline_m"])
                reference = float(references[pair_id])
                relative_error = abs(estimated - reference) / reference if reference > 0 else float("inf")
                baseline_checks[pair_id] = {
                    "estimated_m": estimated,
                    "reference_m": reference,
                    "relative_error": relative_error,
                    "reference_only": pair_id not in measured,
                    "source":"current_layout_measurement" if pair_id in measured else "historical_reference",
                }
                if relative_error > baseline_fail and pair_id in measured:
                    failures.append(f"{pair_id} baseline reference error {relative_error * 100:.1f}%")
                elif relative_error > baseline_warn:
                    warnings.append(f"{pair_id} baseline reference error {relative_error * 100:.1f}%")
        coverage = session_status.get("coverage", {})
        if not coverage.get("all_cameras_ready", False):
            warnings.append(f"sample coverage advisory {coverage.get('overall_score', 0):.1f}/100")
        grade = "FAIL" if failures else "WARN" if warnings else "PASS"
        def rms_state(values,warn,fail):
            return 'fail' if any(not np.isfinite(v) or v>fail for v in values) else 'warn' if any(v>warn for v in values) else 'pass' if values else 'unknown'
        checks=[
            {'key':'observations','label':'카메라별 관측 수·전체 연결','state':('pass' if readiness.get('ready') else 'fail') if readiness is not None else 'unknown'},
            {'key':'camera_models','label':'카메라 모델·좌표 변환 유효성','state':('fail' if model_failures else 'pass') if result.get('camera_count') is not None else 'unknown'},
            {'key':'intrinsic','label':f'내부 보정 RMS · 권고 {intrinsic_warn:g}px / 차단 {intrinsic_fail:g}px','state':rms_state(list(camera_rms.values()),intrinsic_warn,intrinsic_fail)},
            {'key':'extrinsic','label':f'연결 RMS · 권고 {stereo_warn:g}px / 차단 {stereo_fail:g}px','state':rms_state(list(stereo_rms.values()),stereo_warn,stereo_fail)},
            {'key':'refinement','label':'전체 최적화 채택·수렴','state':('fail' if not optimization.get('accepted') else 'pass' if optimization.get('converged') else 'warn') if optimization else 'unknown'},
            {'key':'residual_tail','label':'점 재투영 오차 95백분위 (권고)',
             'state':('warn' if any(m.get('p95_px',float('inf'))>stereo_fail for m in optimization['camera_residuals_px'].values()) else 'pass') if optimization and optimization.get('camera_residuals_px') else 'unknown'},
            {'key':'coverage','label':'화면 위치·거리·기울기 다양성 (권고)','state':'pass' if coverage.get('all_cameras_ready') else 'warn'},
        ]
        return {
            "grade": grade,
            "apply_allowed": not failures,
            "warnings": warnings,
            "failures": failures,
            "camera_rms_px": camera_rms,
            "stereo_rms_px": stereo_rms,
            "baseline_reference_checks": baseline_checks,
            "coverage": coverage,
            "checks":checks,
            "residual_distribution":(optimization or {}).get('camera_residuals_px',{}),
            "thresholds": {
                "intrinsic_rms_warn_px": intrinsic_warn,
                "intrinsic_rms_fail_px": intrinsic_fail,
                "stereo_rms_warn_px": stereo_warn,
                "stereo_rms_fail_px": stereo_fail,
                "baseline_relative_warn": baseline_warn,
                "baseline_relative_fail": baseline_fail,
            },
        }

    def solve_calibration(self) -> dict:
        started = self._now_iso()
        self._calibration_process.update(
            state="solving_intrinsic",
            message="Intrinsic calibration 시작",
            started_at=started,
            completed_at=None,
            failed_at=None,
            last_error=None,
            intrinsic={"state": "in_progress", "completed_cameras": [], "rms_reprojection_error_px": {}},
            extrinsic={"state": "not_started", "completed_pairs": [], "stereo_rms_px": {}},
            result_saved=False,
            saved_file=None,
            quality=None,
        )
        self._append_calibration_event("calibration", "Calibration 계산 시작")
        try:
            metadata = dict(self.config.get("layout_metadata", {}))
            result = self.calibration_session.solve(metadata, progress_callback=self._calibration_progress_event)
            session_status = self.calibration_session.status()
            self._calibration_progress_event({'stage':'quality_started'})
            quality = self._assess_calibration_quality(result, session_status)
            self._calibration_progress_event({'stage':'quality_completed','quality_grade':quality['grade']})
            result["quality"] = quality
            result["source_session"] = {
                "session_id": session_status.get("session_id"),
                "sample_count": session_status.get("total_sample_sets"),
                "directory": session_status.get("sample_session_directory"),
            }
            stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
            candidate_path = self.candidate_directory / f"calibration_candidate_{stamp}.yaml"
            CalibrationStore(candidate_path).save(result)
            self.calibration_candidate = result
            self._candidate_file = str(candidate_path)
            self._calibration_process.update(
                state="candidate_ready",
                message=f"Calibration 후보 계산 완료 · 품질 {quality['grade']} · 적용 검토 대기",
                completed_at=self._now_iso(),
                result_saved=True,
                saved_file=str(candidate_path),
                candidate_file=str(candidate_path),
                quality=quality,
            )
            self._append_calibration_event("quality", f"Calibration 후보 품질: {quality['grade']}")
            self._append_calibration_event("save", f"Calibration 후보 저장: {candidate_path}")
            self._calibration_progress_event({'stage':'candidate_saved','candidate_file':str(candidate_path)})
            self._append_calibration_event("calibration", "Calibration 후보 계산 완료 · 적용 대기")
            return {"candidate_file": str(candidate_path), "quality": quality}
        except Exception as exc:
            self._calibration_process.update(
                state="failed",
                message="Calibration 실패",
                failed_at=self._now_iso(),
                last_error=str(exc),
            )
            self._append_calibration_event("failure", f"Calibration 실패: {exc}", level="error")
            raise

    def start_calibration_solve(self) -> dict:
        for name in ('camera_recorder','recorder'):
            if getattr(getattr(self,name,None),'recording',False):
                raise RuntimeError('녹화를 저장·종료한 뒤 보정 계산을 시작하세요')
        status = self.calibration_session.status()
        readiness = status.get("readiness")
        if readiness and not readiness["ready"]:
            raise RuntimeError(f"보정 자료 부족: 카메라별 {readiness['missing_camera_samples']}; 연결 그룹 {readiness['components']}")
        missing = {
            camera_id: count
            for camera_id, count in status["sample_counts"].items()
            if count < self.calibration_session.min_samples
        }
        if missing:
            summary = ", ".join(f"{camera_id} {count}/{self.calibration_session.min_samples}" for camera_id, count in missing.items())
            raise RuntimeError(f"calibration samples are not ready: {summary}")
        with self._solver_lock:
            if self._solver_future is not None and not self._solver_future.done():
                raise RuntimeError("calibration calculation is already running")
            if not hasattr(self,'_calculation_job'):
                self._calculation_job=CalibrationComputeProgress(getattr(self,'project_root',None))
                self._calculation_active=threading.Event()
                self._processing_paused=threading.Event()
            self._calculation_job.begin(list(status['sample_counts']),status.get('session_id'))
            self._calibration_process.update(state="solving_intrinsic", message="카메라 작업 일시 중지 준비 중", last_error=None,quality=None)
            self._calculation_active.set()
            self._append_calibration_event("calibration", "Calibration 백그라운드 작업 예약")
            try:
                self._solver_future = self._solver_executor.submit(self._run_calibration_exclusive)
            except Exception as exc:
                self._calculation_active.clear()
                self._calculation_job.finish(str(exc))
                self._calibration_process.update(state='failed',last_error=str(exc))
                raise RuntimeError('계산 작업 예약 실패: '+str(exc)) from exc
            self._solver_future.add_done_callback(lambda future: future.exception())
        return {
            "accepted": True,
            "state": "solving_intrinsic",
            "sample_sets": status["total_sample_sets"],
            "message": "calibration calculation is running in the background",
            "compute":self._calculation_job.snapshot(),
        }

    def _run_calibration_exclusive(self):
        """Drain current processing, release capture, solve, restore in finally.

        Requires explicit solve request and stored-ready observations. Produces
        a candidate and resource/progress evidence, never an applied calibration.
        No aircraft connection, arm or flight result is required or produced.
        """
        resume = bool(getattr(self,'_thread',None) and self._thread.is_alive())
        provider=getattr(self,'provider',None)
        error=None
        suspend_attempted=False
        try:
            if resume and not self._processing_paused.wait(timeout=5.):
                raise RuntimeError('현재 영상 처리 종료를 기다리다 시간 초과 · 계산 미시작')
            if provider is not None:
                suspend_attempted=True
                provider.stop()
            self._calculation_job.resources.update(camera_paused=provider is not None,preview_paused=True)
            self._calibration_progress_event({'stage':'resources_paused','message':'카메라·검출·미리보기 일시 중지 · 저장 관측으로 계산'})
            return self.solve_calibration()
        except Exception as exc:
            error=str(exc)
            self._calibration_process.update(state='failed',message='보정 계산 실패',last_error=error)
            raise
        finally:
            try:
                stop=getattr(self,'_stop_event',None)
                if suspend_attempted and resume and not (stop and stop.is_set()):
                    self._calculation_job.emit({'stage':'restoring_resources','message':'카메라 입력 재개 중'})
                    provider.start()
                    self.capture_error=None
                self._calculation_job.resources.update(camera_paused=False,preview_paused=False)
            except Exception as exc:
                self.capture_error=str(exc)
                self._calculation_job.resources['resume_error']=str(exc)
                error=(error+'; ' if error else '')+'카메라 재개 실패: '+str(exc)
                self._append_calibration_event('failure',error,level='error')
            finally:
                self._calculation_active.clear()
                self._processing_paused.clear()
                self._calculation_job.finish(error)

    def calibration_compute_status(self):
        job=getattr(self,'_calculation_job',None)
        return {'compute':job.snapshot() if job is not None else {'busy':False,'state':'idle'},
                'calibration_process':dict(self._calibration_process)}

    def _activate_calibration(self, candidate=None):
        """Switch applied geometry between frames and drop measurements in the old frame."""
        with self._solver_lock:
            if self._calculation_active.is_set():
                raise RuntimeError("보정 계산이 끝난 뒤 적용할 수 있습니다.")
            self._calculation_active.set()
            try:
                if self._thread and self._thread.is_alive() and not self._processing_paused.wait(5):
                    raise RuntimeError("현재 영상 처리가 끝나지 않아 보정을 적용하지 못했습니다.")
                if self._world_candidate_save_in_progress():
                    raise RuntimeError("월드 원점 후보 저장 중입니다. 저장이 끝나면 적용하세요.")
                if candidate is None:
                    calibration = self.store.load()
                    if not calibration.get("calibrated"):
                        raise RuntimeError("calibration YAML is not solved")
                else:
                    calibration = candidate
                with self._lock:
                    if candidate is not None:
                        self.store.save(candidate)
                    self.calibration = calibration
                    self._active_calibration_file = str(self.store.path)
                    self.pose_estimator.reset()
                    self._world_candidates.clear()
                    self._trajectory.clear()
                    self._tracking_times.clear()
                    self._valid_tracking_times.clear()
                    self._latest_pose = self._latest_rig_transform = None
                    self._latest_pose_completed_monotonic = None
                    self._latest_rig_cycle_id = self._latest_rig_visible_cameras = 0
                    self._camera_pose_status = {}
                    self._camera_views_cache = None
                    self._last_pose_detection_s = 0.0
                    self._pose_processing.update(state="waiting_for_target", fresh=False,
                        processed_sets=0, valid_sets=0, skipped_capture_sets=0, counter_last_cycle_id=0,
                        last_visible_cameras=0, last_cycle_id=0, world_init_samples=0)
                self._load_world_origin_candidates()
                return calibration
            finally:
                self._processing_paused.clear()
                self._calculation_active.clear()

    def apply_calibration_candidate(self) -> dict:
        if not self.calibration_candidate:
            raise RuntimeError("no calculated calibration candidate exists")
        quality = self.calibration_candidate.get("quality", {})
        if not quality.get("apply_allowed", False):
            reasons = "; ".join(quality.get("failures", [])) or "quality gate failed"
            raise RuntimeError(f"calibration candidate cannot be applied: {reasons}")
        self._activate_calibration(self.calibration_candidate)
        self._calibration_process.update(
            state="completed",
            message=f"Calibration 후보 적용 완료 · 품질 {quality.get('grade', 'UNKNOWN')}",
            result_saved=True,
            saved_file=str(self.store.path),
        )
        self._append_calibration_event("apply", f"Calibration 후보 적용: {self.store.path} · 품질 {quality.get('grade', 'UNKNOWN')}")
        return self.calibration_summary()

    def save_calibration(self) -> None:
        if not self.calibration:
            raise RuntimeError("no solved calibration exists")
        self.store.save(self.calibration)
        self._calibration_process.update(result_saved=True, saved_file=str(self.store.path))
        self._append_calibration_event("save", f"Calibration 결과 저장 완료: {self.store.path}")

    def load_calibration(self) -> dict:
        candidate = self._activate_calibration()
        self._set_loaded_calibration_process(candidate)
        self._append_calibration_event("load", f"현재 calibration 파일 적용: {self.store.path}")
        return self.calibration_summary()

    def saved_calibrations(self) -> dict:
        """Requires saved files; produces metadata only; requires no later readiness."""
        return CalibrationLibrary(self.store.path, self.candidate_directory, self.camera_order).listing()

    def load_saved_calibration(self, identifier: str) -> dict:
        """Requires saved, validated camera data; produces active calibration.

        Must not require a device connection, a world pose, or flight readiness.
        The caller explicitly selects a listed ID; arbitrary paths are rejected.
        """
        library = CalibrationLibrary(self.store.path, self.candidate_directory, self.camera_order)
        path, candidate = library.read(identifier)
        if identifier == "active":
            return self.load_calibration()
        if candidate.get("quality", {}).get("apply_allowed") is not True:
            raise RuntimeError("saved calibration has not passed its quality gate")
        if self._solver_future is not None and not self._solver_future.done():
            raise RuntimeError("calibration calculation is still running")
        library.preserve_active()
        self.calibration_candidate, self._candidate_file = candidate, str(path)
        return self.apply_calibration_candidate()

    def retain_current_world_candidate(self) -> dict:
        """Requires applied world and idle writer; produces one retained candidate.

        Must not require new tracking/estimator/flight evidence or alter the frame.
        """
        if self._world_candidate_save_in_progress():
            raise RuntimeError("world candidate images are still being saved")
        result = retain_active_world(self.world_candidate_store.path,
                                     self.world_candidate_directory, self.calibration or {})
        self._load_world_origin_candidates()
        return {**result, "world_origin": self.world_origin_status()}

    def calibration_summary(self) -> dict:
        if not self.calibration:
            return {
                "loaded": False,
                "active": False,
                "world_set": False,
                "saved": False,
                "file": str(self.store.path),
                "active_file": None,
                "intrinsic_complete": False,
                "extrinsic_complete": False,
                "cameras": {},
                "pairwise_extrinsics": {},
                "candidate_ready": self.calibration_candidate is not None,
                "candidate_file": self._candidate_file,
                "candidate_quality": None if self.calibration_candidate is None else self.calibration_candidate.get("quality"),
                "target": self._target_signature(self.spec),
            }
        cameras = self.calibration.get("cameras", {})
        pairs = self.calibration.get("pairwise_extrinsics", {})
        return {
            "loaded": bool(self.calibration.get("calibrated")),
            "active": bool(self.calibration.get("calibrated")) and self._active_calibration_file is not None,
            "world_set": WorldFrame.is_set(self.calibration),
            "saved": bool(self._calibration_process.get("result_saved")),
            "file": str(self.store.path),
            "active_file": self._active_calibration_file,
            "intrinsic_complete": len(cameras) == len(self.camera_order) and all(item.get("K") is not None for item in cameras.values()),
            "extrinsic_complete": bool(pairs) and all(item.get("T_cam_from_rig") is not None for item in cameras.values()),
            "cameras": {
                camera_id: {"rms_reprojection_error_px": item.get("rms_reprojection_error_px")}
                for camera_id, item in cameras.items()
            },
            "pairwise_extrinsics": pairs,
            "candidate_ready": self.calibration_candidate is not None,
            "candidate_file": self._candidate_file,
            "candidate_quality": None if self.calibration_candidate is None else self.calibration_candidate.get("quality"),
            "target": self.calibration.get("calibration_target") or ({"type": "checkerboard", **self.calibration.get("checkerboard", {})}),
        }

    def set_world_origin(self, candidate_id: str) -> dict:
        if not self.calibration:
            raise RuntimeError("load or solve calibration first")
        if WorldFrame.is_set(self.calibration):
            raise RuntimeError("world origin is already set; use reorigin before applying another candidate")
        lock = getattr(self, "_world_candidate_lock", None)
        if lock is None:
            candidate = next((item for item in self._world_origin_candidates if item.get("candidate_id") == candidate_id), None)
        else:
            with lock:
                candidate = next((item for item in self._world_origin_candidates if item.get("candidate_id") == candidate_id), None)
        if candidate is None:
            raise RuntimeError(f"world origin candidate not found: {candidate_id}")
        transform = np.asarray(candidate["T_rig_from_world"], dtype=np.float64)
        WorldFrame.set_from_target_in_rig(self.calibration, transform, candidate.get("target"))
        self.calibration["world"]["source_candidate_id"] = candidate_id
        self.store.save(self.calibration)
        def update_candidate_states() -> None:
            for index, item in enumerate(self._world_origin_candidates):
                updated = dict(item)
                if item.get("candidate_id") == candidate_id:
                    updated.update(state="applied", applied_at=self._now_iso(), active_calibration_file=str(self.store.path))
                elif item.get("state") == "applied":
                    updated["state"] = "candidate_ready"
                    updated.pop("applied_at", None)
                    updated.pop("active_calibration_file", None)
                self._world_origin_candidates[index] = updated
        if lock is None:
            update_candidate_states()
        else:
            with lock:
                update_candidate_states()
        self._persist_world_origin_candidates()
        self._world_candidates.clear()
        with self._lock:
            self._pose_processing.update(state="world_origin_saved", fresh=False)
        return {**self.calibration_summary(), "world_origin": self.world_origin_status()}

    def reject_world_origin_candidate(self) -> dict:
        if self.calibration and WorldFrame.is_set(self.calibration):
            raise RuntimeError("active world origin must be released before starting a new candidate session")
        if self._world_candidate_save_in_progress():
            raise RuntimeError("candidate images are still being saved; retry after the save completes")
        new_session_id = datetime.now().strftime("session_%Y%m%d_%H%M%S")
        lock = getattr(self, "_world_candidate_lock", None)
        if lock is None:
            self._world_origin_candidates = []
            self._world_candidate_session_id = new_session_id
        else:
            with lock:
                self._world_origin_candidates = []
                self._world_candidate_session_id = new_session_id
        self._world_candidate_error = None
        self._persist_world_origin_candidates()
        self._world_candidates.clear()
        self.pose_estimator.reset()
        with self._lock:
            self._latest_pose = None
            self._latest_rig_transform = None
            self._latest_rig_cycle_id = 0
            self._latest_rig_visible_cameras = 0
            self._latest_pose_completed_monotonic = None
            self._camera_pose_status = {}
            self._pose_processing.update(
                state="waiting_for_board",
                last_cycle_id=0,
                last_visible_cameras=0,
                world_init_samples=0,
                world_candidate_count=0,
                world_candidate_quality=None,
                fresh=False,
            )
        self._last_pose_detection_s = 0.0
        return self.world_origin_status()

    def reset_world_origin(self) -> dict:
        if not self.calibration:
            raise RuntimeError("load or solve calibration first")
        if WorldFrame.is_set(self.calibration):
            from .led_world_origin import retained_rotation
            self.calibration["world"]["orientation_reference_rotation"]=retained_rotation(self.calibration).tolist()
        self.calibration.setdefault("world", {}).update(is_set=False, T_rig_from_world=None)
        self.calibration["world"].pop("source_candidate_id", None)
        for item in self.calibration.get("cameras", {}).values():
            item.pop("T_world_from_cam", None)
        self.store.save(self.calibration)
        self._world_candidates.clear()
        self.pose_estimator.reset()
        with self._lock:
            self._latest_pose = None
            self._latest_rig_transform = None
            self._latest_rig_cycle_id = 0
            self._latest_rig_visible_cameras = 0
            self._latest_pose_completed_monotonic = None
            self._camera_pose_status = {}
            self._pose_processing.update(
                state="waiting_for_board",
                last_cycle_id=0,
                last_visible_cameras=0,
                world_init_samples=0,
                world_candidate_count=len(self._world_origin_candidates),
                world_candidate_quality=None,
                fresh=False,
            )
        self._last_pose_detection_s = 0.0
        return self.calibration_summary()

    def clear_trajectory(self) -> None:
        with self._lock:
            self._trajectory.clear()

    def record_profile_ms(self, stage: str, elapsed_ms: float) -> None:
        self._profiler.add_ms(stage, elapsed_ms)

    def reset_profiling(self) -> dict:
        self._profiler.reset()
        provider_profiler = getattr(self.provider, "_profiler", None)
        if provider_profiler is not None:
            provider_profiler.reset()
        return {
            "reset": True,
            "warmup_frames": int(self.config.get("profiling", {}).get("warmup_frames", 50)),
            "sample_count": int(self.config.get("profiling", {}).get("sample_count", 1000)),
        }

    def _camera_views(self) -> list[dict]:
        calibration = getattr(self, "calibration", None)
        if not calibration or not WorldFrame.is_set(calibration):
            self._camera_views_cache = None
            return []
        transform = calibration["world"]["T_rig_from_world"]
        cached = getattr(self, "_camera_views_cache", None)
        if cached is not None and cached[0] is calibration and cached[1] is transform:
            return cached[2]
        views = WorldFrame.camera_views(calibration)
        self._camera_views_cache = (calibration, transform, views)
        return views

    def tracking_status(self) -> dict:
        with self._lock:
            pose = None if self._latest_pose is None else self._latest_pose.to_dict()
            camera_poses = dict(self._camera_pose_status)
            trajectory_total_points = len(self._trajectory)
            preview_points = max(100, int(self.config["tracking"].get("trajectory_preview_points", 1500)))
            trajectory = list(self._trajectory)[-preview_points:]
            times = list(self._tracking_times)
            valid_times = list(self._valid_tracking_times)
            pose_processing = dict(self._pose_processing)
            completed = self._latest_pose_completed_monotonic
        capture = None if pose is None else pose.get("capture_monotonic_s")
        pose_processing["capture_age_s"] = None if capture is None else max(0., time.monotonic()-capture)
        age = None if completed is None else max(0.0, time.monotonic() - completed)
        maximum_age = float(self.config["tracking"].get("origin_max_pose_age_seconds", 1.0))
        pose_processing["last_completed_age_s"] = None if age is None else round(age, 3)
        pose_processing["fresh"] = age is not None and age <= maximum_age
        fps_window_seconds = float(self.config["tracking"].get("fps_window_seconds", 3.0))
        now = time.monotonic()
        def recent_fps(values: list[float]) -> float:
            recent = [value for value in values if now - value <= fps_window_seconds]
            if len(recent) <= 1 or recent[-1] <= recent[0]:
                return 0.0
            return (len(recent) - 1) / (recent[-1] - recent[0])
        processing_fps = recent_fps(times)
        recent_times = [value for value in times if now - value <= fps_window_seconds]
        recent_valid = [value for value in valid_times if now - value <= fps_window_seconds]
        # Same denominator as processing FPS; a short valid burst must not
        # masquerade as continuous high-rate coordinate output.
        valid_pose_fps = processing_fps * min(1.0, len(recent_valid) / len(recent_times)) if recent_times else 0.0
        return {
            "pose": pose,
            "camera_poses": camera_poses,
            "trajectory": trajectory,
            "trajectory_total_points": trajectory_total_points,
            "trajectory_preview_limit": preview_points,
            "camera_views": self._camera_views(),
            "processing_fps": processing_fps,
            "valid_pose_fps": valid_pose_fps,
            "tracking_fps": processing_fps,
            "target": getattr(self, "tracking_target", self.config["tracking"].get("target", "checkerboard")),
            "pose_processing": pose_processing,
        }

    def status(self) -> dict:
        camera = self.provider.get_status()
        calibration_session = self.calibration_session.status()
        calibration_summary = self.calibration_summary()
        camera_items = camera.get("cameras", {})
        connected_count = sum(1 for item in camera_items.values() if item.get("connected"))
        same_cycle = bool(camera.get("sync", {}).get("same_capture_cycle"))
        read_failures = int(camera.get("capture_read_failures", 0))
        health_warnings = []
        if connected_count != len(self.camera_order):
            health_warnings.append(f"camera online {connected_count}/{len(self.camera_order)}")
        if not same_cycle:
            health_warnings.append("camera frame cycle mismatch")
        if read_failures:
            health_warnings.append(f"capture read failures {read_failures}")
        if not calibration_summary.get("active"):
            health_warnings.append("active calibration missing")
        elif not calibration_summary.get("world_set"):
            health_warnings.append("world origin not set")
        tracking_status = self.tracking_status()
        pose_processing = tracking_status.get("pose_processing", {})
        pose_processing["acquisition"] = self.pose_estimator.acquisition_status()
        current_cycle = max((int(item.get("capture_cycle_id", 0)) for item in camera_items.values()), default=0)
        pose_cycle = int(pose_processing.get("last_cycle_id", 0))
        pose_processing["current_camera_cycle_id"] = current_cycle
        pose_processing["frame_lag"] = max(0, current_cycle - pose_cycle) if pose_cycle else None
        mocap_health = {
            "level": "ERROR" if self.capture_error or connected_count != len(self.camera_order) or not same_cycle else "WARN" if health_warnings else "READY",
            "camera_online": connected_count,
            "camera_expected": len(self.camera_order),
            "same_capture_cycle": same_cycle,
            "capture_read_failures": read_failures,
            "active_calibration": calibration_summary.get("active", False),
            "world_origin_set": calibration_summary.get("world_set", False),
            "tracking_ready": connected_count == len(self.camera_order) and same_cycle and calibration_summary.get("active", False) and calibration_summary.get("world_set", False),
            "warnings": health_warnings,
        }
        viewer_preview_fps = float(self.config["camera"].get("preview_fps", 15))
        calibration_preview_fps = float(self.config["checkerboard"].get("preview_fps", 5))
        return {
            "jetson": "online",
            "mode": self.mode,
            "capture_error": self.capture_error,
            "camera": camera,
            "preview": {
                "target_fps": viewer_preview_fps,
                "calibration_target_fps": calibration_preview_fps,
                "active_target_fps": calibration_preview_fps if self.mode == "calibration" else viewer_preview_fps,
                "width_px": int(self.config["camera"].get("preview_width", 640)),
            },
            "calibration": calibration_summary,
            "setup_targets": self.setup_targets_status(),
            "world_origin": self.world_origin_status(),
            "calibration_session": calibration_session,
            "checkerboard": {
                "columns_inner_corners": self.checkerboard_spec.columns_inner_corners,
                "rows_inner_corners": self.checkerboard_spec.rows_inner_corners,
                "square_spacing": self.checkerboard_spec.square_spacing,
                "spacing_unit": self.checkerboard_spec.spacing_unit,
                "expected_squares": [
                    self.checkerboard_spec.columns_inner_corners + 1,
                    self.checkerboard_spec.rows_inner_corners + 1,
                ],
                "live_detection_fps": float(self.config["checkerboard"].get("live_detection_fps", 2)),
                "auto_capture": bool(self.config["checkerboard"].get("auto_capture", True)),
                "auto_capture_interval_seconds": float(self.config["checkerboard"].get("auto_capture_interval_seconds", 1.5)),
            },
            "active_marker": {
                "profile": self.config.get("crazyflie", {}).get("active_marker", {}).get("identity_profile", "front_brightest"),
                "available_profiles": ["front_brightest", "front_dimmest", "front_off"],
                "geometry_source": "Bitcraze Active marker deck datasheet Rev 2",
                "coordinates_m": {
                    "front": [0.035, 0.0, 0.0],
                    "right": [0.0, -0.035, 0.0],
                    "back": [-0.035, 0.0, 0.0],
                    "left": [0.0, 0.035, 0.0],
                },
                "identity_condition_hardware_validated": False,
                "live_selectable": bool(self.config.get("crazyflie", {}).get("active_marker", {}).get("live_enabled", False)),
            },
            "auto_capture": dict(self._auto_capture_status),
            "calibration_collection": dict(self._calibration_collection),
            "mocap_health": mocap_health,
            "profiling": {
                "runtime_stages": self._profiler.summary(),
                "capture_stages": camera.get("profiling", {}),
                "active_marker": (
                    self.pose_estimator.profiling_status()
                    if callable(getattr(self.pose_estimator, "profiling_status", None))
                    else None
                ),
                "warmup_frames": int(self.config.get("profiling", {}).get("warmup_frames", 50)),
                "target_samples": int(self.config.get("profiling", {}).get("sample_count", 1000)),
                "jetson_resource_metrics": "collect with tools/jetson_profile.sh when hardware is online",
                "preview_branch": "measured independently as T_display",
            },
            "calibration_process": {
                **self._calibration_process,
                "compute": self._calculation_job.snapshot(),
                "events": list(self._calibration_events),
                "event_limit": self._calibration_events.maxlen,
            },
            "tracking": tracking_status,
            "recording": self.recorder.status(),
            "camera_recording": self.camera_recorder.status(),
            "camera_profiles": self.camera_profiles_status(),
            "pose_ipc": None if self._pose_publisher is None else self._pose_publisher.status(),
            "system_telemetry": self._system_telemetry.status(),
            "actuation_enabled": False,
        }
