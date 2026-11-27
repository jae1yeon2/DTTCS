from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations, permutations

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation

from .active_marker import ActiveMarkerTracker
from .active_marker_model import ActiveMarkerModel
from .calibration import camera_parameters, invert_transform, make_transform
from .detection import IRBlob, IRBlobDetector
from .geometry import CameraCalibration
from .profiling import StageProfiler
from .pose_refinement import FixedPoseReprojection
from .tracking import CameraPoseEstimate, PoseFusion


@dataclass(frozen=True)
class LedIdentityProfile:
    profile_id: str = "active-marker-rev2-front-bright"
    distinct_marker: str = "front"
    signature: str = "brightest"
    min_intensity_delta: float = 12.0
    max_prediction_error_px: float = 45.0
    hardware_validated: bool = False

    def __post_init__(self) -> None:
        if self.distinct_marker not in {"front", "right", "back", "left"}:
            raise ValueError("distinct_marker must be front/right/back/left")
        if self.signature not in {"brightest", "dimmest", "off", "geometry"}:
            raise ValueError("signature must be brightest, dimmest, off, or geometry")


@dataclass(frozen=True)
class _PoseCandidate:
    camera_id: str
    T_rig_from_body: np.ndarray
    reprojection_error_px: float
    area_px: float
    matched_count: int
    blob_count: int


class ActiveMarkerPoseEstimator:
    """Four-LED rigid-body tracker with signature bootstrap and geometric reacquisition.

    A single configured LED supplies the 90-degree identity cue at cold start.
    After bootstrap, identities are assigned by projected rigid geometry. Brightness
    is never used as a coordinate measurement or as the primary steady-state match.
    """

    def __init__(
        self,
        model: ActiveMarkerModel,
        identity: LedIdentityProfile,
        camera_count: int = 4,
        config: dict | None = None,
        detector: IRBlobDetector | None = None,
    ):
        self.model = model
        self.identity = identity
        self.config = dict(config or {})
        self.detector = detector or IRBlobDetector(
            threshold=int(self.config.get("threshold", 230)),
            min_area_px=int(self.config.get("min_area_px", 3)),
            max_area_px=int(self.config.get("max_area_px", 600)),
            relative_threshold=int(self.config.get("relative_threshold", 32)),
            relative_min_intensity=int(self.config.get("relative_min_intensity", 96)),
        )
        self.max_reprojection_error_px = float(self.config.get("max_reprojection_error_px", 4.0))
        self.minimum_cameras = max(1, int(self.config.get("required_camera_observations", 2)))
        self.bootstrap_minimum_cameras = max(
            self.minimum_cameras,
            int(self.config.get("bootstrap_required_camera_observations", self.minimum_cameras)),
        )
        self.max_consensus_translation_m = float(self.config.get("max_consensus_translation_m", 0.05))
        self.max_consensus_rotation_deg = float(self.config.get("max_consensus_rotation_deg", 10.0))
        self.max_bootstrap_blobs = max(4, int(self.config.get("max_bootstrap_blobs", 8)))
        # front_off needs exactly three deck points.  A large full-frame blob
        # pool makes the cold-start search combinatorial (C(n, 3) * 3!) and a
        # single bad frame can stall the only pose-processing thread for
        # minutes.  Five candidates still admit the three emitters plus the
        # body reflection and one distractor, while bounding the search to 60
        # mappings per camera.
        self.max_off_bootstrap_blobs = max(
            3,
            min(self.max_bootstrap_blobs, int(self.config.get("max_off_bootstrap_blobs", 4))),
        )
        self.max_off_bootstrap_mappings = max(
            6,
            int(self.config.get("max_off_bootstrap_mappings", 60)),
        )
        self.max_geometry_bootstrap_blobs = max(
            4,
            min(self.max_bootstrap_blobs, int(self.config.get("max_geometry_bootstrap_blobs", 6))),
        )
        self.max_joint_reprojection_error_px = float(self.config.get("max_joint_reprojection_error_px", 10.0))
        self.max_joint_bootstrap_seeds = max(1, int(self.config.get("max_joint_bootstrap_seeds", 3)))
        self.steady_state_max_nfev = max(4, int(self.config.get("steady_state_max_nfev", 24)))
        self.bootstrap_max_nfev = max(self.steady_state_max_nfev, int(self.config.get("bootstrap_max_nfev", 32)))
        self.max_world_tilt_deg = float(self.config.get("max_world_tilt_deg", 45.0))
        self.max_joint_translation_jump_m = float(self.config.get("max_joint_translation_jump_m", 0.15))
        self.max_joint_rotation_jump_deg = float(self.config.get("max_joint_rotation_jump_deg", 45.0))
        self.bootstrap_retry_interval_frames = max(
            1, int(self.config.get("bootstrap_retry_interval_frames", 5))
        )
        self.detection_workers = max(1, min(int(camera_count), int(self.config.get("detection_workers", 1))))
        self.steady_roi_enabled = bool(self.config.get("steady_roi_enabled", False))
        self.steady_fixed_association = bool(self.config.get("steady_fixed_association", True))
        self.steady_triangulation_enabled = bool(self.config.get("steady_triangulation_enabled", True))
        self.steady_roi_margin_px = max(16, int(self.config.get("steady_roi_margin_px", 80)))
        self.motion_prediction_enabled = bool(self.config.get("motion_prediction_enabled", True))
        self.motion_prediction_gain = float(np.clip(self.config.get("motion_prediction_gain", 0.75), 0.0, 1.5))
        self.motion_prediction_max_horizon_s = max(
            0.0, float(self.config.get("motion_prediction_max_horizon_s", 0.05))
        )
        self.motion_prediction_max_translation_m = max(
            0.0, float(self.config.get("motion_prediction_max_translation_m", 0.05))
        )
        self.motion_prediction_max_rotation_deg = max(
            0.0, float(self.config.get("motion_prediction_max_rotation_deg", 30.0))
        )
        self._detect_pool = ThreadPoolExecutor(
            max_workers=self.detection_workers,
            thread_name_prefix="active-marker-detect",
        ) if self.detection_workers > 1 else None
        self._profiler = StageProfiler(
            max_samples=int(self.config.get("profiler_samples", 1000)),
            warmup_samples=int(self.config.get("profiler_warmup", 20)),
        )
        self._solver_history: deque[dict] = deque(maxlen=int(self.config.get("profiler_samples", 1000)))
        self._frame_counters: dict[str, float] = {}
        self._last_counters: dict[str, float] = {}
        self._last_path = "uninitialized"
        self.previous_T_rig_from_body: np.ndarray | None = None
        self._older_T_rig_from_body: np.ndarray | None = None
        self._previous_pose_timestamp_s: float | None = None
        self._older_pose_timestamp_s: float | None = None
        self._current_prediction: np.ndarray | None = None
        self._current_frame_timestamp_s: float | None = None
        self.lost_frames = 0
        self.camera_count = int(camera_count)
        visible_names = tuple(name for name in self.model.names if name != self.identity.distinct_marker)
        visible_indices = [self.model.names.index(name) for name in visible_names]
        visible_model = ActiveMarkerModel(
            visible_names,
            self.model.points_body_m[visible_indices],
            f"{self.model.coordinate_source}; {self.identity.distinct_marker} excluded",
        )
        self._steady_tracker = ActiveMarkerTracker(
            visible_model,
            min_markers=3,
            max_reprojection_error_px=float(self.config.get("steady_triangulation_reprojection_error_px", 10.0)),
            max_pose_rms_error_m=float(self.config.get("steady_rigid_fit_error_m", 0.015)),
        )

    def reset(self) -> None:
        self.previous_T_rig_from_body = None
        self._older_T_rig_from_body = None
        self._previous_pose_timestamp_s = None
        self._older_pose_timestamp_s = None
        self._current_prediction = None
        self._current_frame_timestamp_s = None
        self.lost_frames = 0

    def _accept_transform(self, transform: np.ndarray, timestamp_s: float | None) -> None:
        """Store an accepted pose while retaining one velocity sample.

        Requires: a gate-checked pose. Produces: two timestamped accepted poses.
        Must not: advance velocity history for duplicate/out-of-order frames.
        """
        accepted = np.asarray(transform, dtype=np.float64).copy()
        if (
            timestamp_s is not None
            and self._previous_pose_timestamp_s is not None
            and timestamp_s > self._previous_pose_timestamp_s
            and self.previous_T_rig_from_body is not None
        ):
            self._older_T_rig_from_body = self.previous_T_rig_from_body.copy()
            self._older_pose_timestamp_s = self._previous_pose_timestamp_s
        self.previous_T_rig_from_body = accepted
        if timestamp_s is not None and (
            self._previous_pose_timestamp_s is None or timestamp_s > self._previous_pose_timestamp_s
        ):
            self._previous_pose_timestamp_s = float(timestamp_s)

    def _predict_transform(self, timestamp_s: float | None) -> np.ndarray | None:
        """Bounded constant-velocity extrapolation from the last two accepted poses."""
        previous = self.previous_T_rig_from_body
        if previous is None:
            return None
        if (
            not self.motion_prediction_enabled
            or timestamp_s is None
            or self._older_T_rig_from_body is None
            or self._previous_pose_timestamp_s is None
            or self._older_pose_timestamp_s is None
        ):
            return previous
        history_dt = self._previous_pose_timestamp_s - self._older_pose_timestamp_s
        horizon = min(
            self.motion_prediction_max_horizon_s,
            max(0.0, float(timestamp_s) - self._previous_pose_timestamp_s),
        )
        if history_dt <= 1e-6 or horizon <= 0.0:
            return previous
        scale = self.motion_prediction_gain * min(2.0, horizon / history_dt)
        older = self._older_T_rig_from_body
        translation_step = scale * (previous[:3, 3] - older[:3, 3])
        translation_norm = float(np.linalg.norm(translation_step))
        if translation_norm > self.motion_prediction_max_translation_m > 0.0:
            translation_step *= self.motion_prediction_max_translation_m / translation_norm

        rotation_delta = Rotation.from_matrix(previous[:3, :3] @ older[:3, :3].T).as_rotvec() * scale
        rotation_magnitude = float(np.linalg.norm(rotation_delta))
        rotation_limit = float(np.radians(self.motion_prediction_max_rotation_deg))
        if rotation_magnitude > rotation_limit > 0.0:
            rotation_delta *= rotation_limit / rotation_magnitude
        predicted = np.eye(4, dtype=np.float64)
        predicted[:3, :3] = Rotation.from_rotvec(rotation_delta).as_matrix() @ previous[:3, :3]
        predicted[:3, 3] = previous[:3, 3] + translation_step
        self._frame_counters["motion_prediction_horizon_ms"] = horizon * 1000.0
        self._frame_counters["motion_prediction_translation_mm"] = float(np.linalg.norm(translation_step)) * 1000.0
        self._frame_counters["motion_prediction_rotation_deg"] = float(np.degrees(np.linalg.norm(rotation_delta)))
        return predicted

    def close(self) -> None:
        if self._detect_pool is not None:
            # Profile/target changes can happen while estimate_all() owns
            # submitted camera tasks. Let that one frame finish; cancelling
            # queued tasks raises CancelledError and kills the runtime's sole
            # mocap-processing thread.
            self._detect_pool.shutdown(wait=True, cancel_futures=False)
            self._detect_pool = None

    def profiling_status(self) -> dict:
        history = list(self._solver_history)
        numeric = {}
        for field in ("nfev", "njev", "cost", "optimality", "seeds_attempted"):
            values = [float(item[field]) for item in history if item.get(field) is not None]
            if values:
                array = np.asarray(values, dtype=np.float64)
                numeric[field] = {
                    "count": len(values),
                    "median": round(float(np.median(array)), 4),
                    "p95": round(float(np.percentile(array, 95)), 4),
                    "p99": round(float(np.percentile(array, 99)), 4),
                }
        return {
            "path": self._last_path,
            "detection_workers": self.detection_workers,
            "steady_roi_enabled": self.steady_roi_enabled,
            "steady_fixed_association": self.steady_fixed_association,
            "steady_triangulation_enabled": self.steady_triangulation_enabled,
            "steady_roi_margin_px": self.steady_roi_margin_px,
            "motion_prediction_enabled": self.motion_prediction_enabled,
            "motion_prediction_gain": self.motion_prediction_gain,
            "motion_prediction_max_horizon_s": self.motion_prediction_max_horizon_s,
            "stages": self._profiler.summary(),
            "solver": numeric,
            "last_solver": history[-1] if history else None,
            "last_counters": dict(self._last_counters),
        }

    def profiling_export(self) -> dict:
        result = self.profiling_status()
        result["raw"] = self._profiler.export()
        result["solver_samples"] = list(self._solver_history)
        return result

    def reset_profiling(self) -> None:
        self._profiler.reset()
        self._solver_history.clear()

    def _record_solver(self, result, *, path: str, elapsed_ms: float, seeds_attempted: int) -> None:
        def finite_or_none(value):
            number = float(value)
            return number if np.isfinite(number) else None

        sample = {
            "path": path,
            "elapsed_ms": round(float(elapsed_ms), 6),
            "nfev": int(getattr(result, "nfev", 0)),
            "njev": None if getattr(result, "njev", None) is None else int(result.njev),
            "cost": finite_or_none(getattr(result, "cost", float("nan"))),
            "optimality": finite_or_none(getattr(result, "optimality", float("nan"))),
            "status": int(getattr(result, "status", 0)),
            "success": bool(getattr(result, "success", False)),
            "seeds_attempted": int(seeds_attempted),
        }
        self._solver_history.append(sample)
        self._profiler.add_ms("least_squares_total", elapsed_ms)

    def acquisition_status(self) -> dict:
        return {
            "enabled": True,
            "target": "active_marker_led",
            "method": "distinct LED bootstrap -> projected rigid geometry association",
            "profile_id": self.identity.profile_id,
            "distinct_marker": self.identity.distinct_marker,
            "signature": self.identity.signature,
            "hardware_validated": self.identity.hardware_validated,
            "locked": self.previous_T_rig_from_body is not None,
            "steady_path": "projected association -> multi-camera triangulation -> weighted Kabsch",
            "recovery_path": "bounded full-frame blobs -> multi-seed PnP -> joint hypothesis",
            "detection_workers": self.detection_workers,
            "steady_roi_enabled": self.steady_roi_enabled,
            "steady_triangulation_enabled": self.steady_triangulation_enabled,
            "steady_roi_margin_px": self.steady_roi_margin_px,
            "motion_prediction_enabled": self.motion_prediction_enabled,
            "motion_prediction_gain": self.motion_prediction_gain,
            "bootstrap_retry_interval_frames": self.bootstrap_retry_interval_frames,
        }

    def _solve_mapping(
        self,
        camera_id: str,
        calibration: dict,
        names: tuple[str, ...],
        blobs: tuple[IRBlob, ...],
    ) -> list[_PoseCandidate]:
        indices = [self.model.names.index(name) for name in names]
        objects = self.model.points_body_m[indices].astype(np.float32)
        pixels = np.asarray([[blob.x_px, blob.y_px] for blob in blobs], dtype=np.float32)
        if len(objects) < 3:
            return []
        K, distortion, T_cam_from_rig = camera_parameters(calibration, camera_id)
        flags = cv2.SOLVEPNP_IPPE if len(objects) >= 4 else getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE)
        solutions: list[tuple[np.ndarray, np.ndarray]] = []
        try:
            result = cv2.solvePnPGeneric(objects, pixels, K, distortion, flags=flags)
            if result[0]:
                solutions.extend(zip(result[1], result[2]))
        except cv2.error:
            pass
        if not solutions and len(objects) >= 4:
            try:
                ok, rvec, tvec = cv2.solvePnP(objects, pixels, K, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok:
                    solutions.append((rvec, tvec))
            except cv2.error:
                pass
        candidates = []
        for rvec, tvec in solutions:
            if not np.isfinite(tvec).all() or float(np.asarray(tvec).reshape(3)[2]) <= 0:
                continue
            projected, _ = cv2.projectPoints(objects, rvec, tvec, K, distortion)
            residual = projected.reshape(-1, 2) - pixels
            error = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
            if error > self.max_reprojection_error_px:
                continue
            rotation, _ = cv2.Rodrigues(rvec)
            transform = invert_transform(T_cam_from_rig) @ make_transform(rotation, tvec)
            candidates.append(
                _PoseCandidate(
                    camera_id,
                    transform,
                    error,
                    float(sum(blob.area_px for blob in blobs)),
                    len(blobs),
                    len(blobs),
                )
            )
        return sorted(candidates, key=lambda item: item.reprojection_error_px)[:8]

    def _bootstrap_camera(self, camera_id: str, blobs: list[IRBlob], calibration: dict) -> tuple[list[_PoseCandidate], str]:
        distinct = self.identity.distinct_marker
        expected_count = 3 if self.identity.signature == "off" else 4
        if len(blobs) < expected_count:
            return [], f"need {expected_count} LED blobs; found {len(blobs)}"
        # Body status LEDs and specular reflections can be visible together
        # with the deck LEDs. Keep a bounded candidate pool and let rigid
        # geometry plus multi-camera consistency reject those distractors.
        pool = tuple(sorted(blobs, key=lambda item: (-item.intensity, -item.area_px))[: self.max_bootstrap_blobs])
        if self.identity.signature == "off":
            names = tuple(name for name in self.model.names if name != distinct)
            candidates = []
            mapping_count = 0
            # Real recordings show the deck emitters as substantially larger
            # components than the central body reflection.  Area-first ranking
            # keeps all three emitters in a four-item pool even when the small
            # reflection is momentarily brighter.
            off_pool = tuple(sorted(
                blobs, key=lambda item: (-item.area_px, -item.intensity)
            )[: self.max_off_bootstrap_blobs])
            for selected in combinations(off_pool, expected_count):
                # right/back/left form an isosceles triangle whose longest
                # image edge is the right-left base.  Only its two directions
                # are ambiguous; testing all 3! label permutations triples the
                # PnP work without adding a physically different hypothesis.
                points = np.asarray([[blob.x_px, blob.y_px] for blob in selected], dtype=np.float64)
                pairs = ((0, 1), (0, 2), (1, 2))
                base_a, base_b = max(
                    pairs,
                    key=lambda pair: float(np.linalg.norm(points[pair[0]] - points[pair[1]])),
                )
                apex = next(index for index in range(3) if index not in {base_a, base_b})
                orders = (
                    (selected[base_a], selected[apex], selected[base_b]),
                    (selected[base_b], selected[apex], selected[base_a]),
                )
                for order in orders:
                    candidates.extend(self._solve_mapping(camera_id, calibration, names, order))
                    mapping_count += 1
                    if mapping_count >= self.max_off_bootstrap_mappings:
                        break
                if mapping_count >= self.max_off_bootstrap_mappings:
                    break
            self._frame_counters["off_bootstrap_mappings"] = (
                self._frame_counters.get("off_bootstrap_mappings", 0.0) + mapping_count
            )
            candidates.sort(key=lambda item: item.reprojection_error_px)
            return candidates[:64], f"off-signature bootstrap · {len(blobs)} blobs"
        if self.identity.signature == "geometry":
            # Qualisys mode does not encode a unique LED by brightness.  Use
            # all four rigid-body points and let cross-camera pose consensus
            # resolve the square's correspondence/yaw ambiguity.  Keeping the
            # pool bounded is important on Jetson: four blobs require only 24
            # mappings, while six blobs cap the search at 360 mappings.
            geometry_pool = pool[: self.max_geometry_bootstrap_blobs]
            candidates = []
            for selected in combinations(geometry_pool, 4):
                for order in permutations(selected):
                    candidates.extend(self._solve_mapping(camera_id, calibration, self.model.names, order))
            candidates.sort(key=lambda item: (item.reprojection_error_px, self._observation_cost(item)))
            return candidates[:96], f"four-LED geometry bootstrap · {len(blobs)} blobs"
        selected = pool[:expected_count]
        intensities = np.asarray([blob.intensity for blob in selected], dtype=np.float64)
        anchor_index = int(np.argmax(intensities) if self.identity.signature == "brightest" else np.argmin(intensities))
        others = [index for index in range(len(selected)) if index != anchor_index]
        comparison = np.delete(intensities, anchor_index)
        delta = (
            intensities[anchor_index] - float(np.max(comparison))
            if self.identity.signature == "brightest"
            else float(np.min(comparison)) - intensities[anchor_index]
        )
        if delta < self.identity.min_intensity_delta:
            return [], f"distinct LED contrast {delta:.1f} below {self.identity.min_intensity_delta:.1f}"
        remaining_names = tuple(name for name in self.model.names if name != distinct)
        candidates = []
        for blob_order in permutations([selected[index] for index in others]):
            candidates.extend(
                self._solve_mapping(
                    camera_id,
                    calibration,
                    (distinct, *remaining_names),
                    (selected[anchor_index], *blob_order),
                )
            )
        return candidates, f"{self.identity.signature}-signature bootstrap"

    @staticmethod
    def _pose_distance(left: _PoseCandidate, right: _PoseCandidate) -> float:
        translation = float(np.linalg.norm(left.T_rig_from_body[:3, 3] - right.T_rig_from_body[:3, 3]))
        rotation = float(Rotation.from_matrix(left.T_rig_from_body[:3, :3] @ right.T_rig_from_body[:3, :3].T).magnitude())
        return translation + 0.05 * rotation + 0.002 * (left.reprojection_error_px + right.reprojection_error_px)

    @staticmethod
    def _observation_cost(item: _PoseCandidate) -> float:
        # Real deck emitters occupy substantially more sensor area than the
        # small airframe status LED seen near the body centre. This is a soft
        # preference only; rigid geometry still decides across cameras.
        return 0.002 * item.reprojection_error_px + 0.05 / np.sqrt(max(item.area_px, 1.0))

    def _pose_errors(self, reference: _PoseCandidate, item: _PoseCandidate) -> tuple[float, float]:
        translation = float(np.linalg.norm(reference.T_rig_from_body[:3, 3] - item.T_rig_from_body[:3, 3]))
        rotation = float(
            np.degrees(
                Rotation.from_matrix(
                    reference.T_rig_from_body[:3, :3] @ item.T_rig_from_body[:3, :3].T
                ).magnitude()
            )
        )
        return translation, rotation

    def _select_consistent(
        self,
        candidates: dict[str, list[_PoseCandidate]],
        minimum_cameras: int | None = None,
    ) -> list[_PoseCandidate]:
        usable = [(camera_id, items) for camera_id, items in candidates.items() if items]
        required = self.minimum_cameras if minimum_cameras is None else max(1, int(minimum_cameras))
        if len(usable) < required:
            return []
        # The previous implementation anchored every decision to cam0 and
        # always returned one pose per usable camera.  Three coplanar points
        # have multiple valid SQPnP solutions, so mutually incompatible poses
        # (hundreds of millimetres apart) were averaged and reported VALID.
        # Search references from every camera, admit only metric/angle inliers,
        # and prefer the largest cross-camera consensus.
        best: tuple[tuple[float, ...], list[_PoseCandidate]] | None = None
        for _, reference_items in usable:
            for reference in reference_items:
                selected = []
                normalized_errors = []
                for _, items in usable:
                    compatible = []
                    for item in items:
                        translation, rotation = self._pose_errors(reference, item)
                        if (
                            translation <= self.max_consensus_translation_m
                            and rotation <= self.max_consensus_rotation_deg
                        ):
                            normalized = (
                                translation / max(self.max_consensus_translation_m, 1e-9)
                                + rotation / max(self.max_consensus_rotation_deg, 1e-9)
                            )
                            compatible.append((normalized + self._observation_cost(item), normalized, item))
                    if compatible:
                        _, normalized, choice = min(compatible, key=lambda entry: entry[0])
                        selected.append(choice)
                        normalized_errors.append(normalized)
                if len(selected) < required:
                    continue
                score = (
                    -float(len(selected)),
                    float(max(normalized_errors, default=0.0)),
                    float(sum(normalized_errors)),
                    float(sum(self._observation_cost(item) for item in selected)),
                )
                if best is None or score < best[0]:
                    best = score, selected
        if best is None:
            return []

        # Re-centre once and enforce the same hard bounds around the consensus,
        # preventing a star-shaped set at opposite sides of the reference gate.
        provisional = PoseFusion.robust_average(
            [item.T_rig_from_body for item in best[1]],
            translation_outlier_m=self.max_consensus_translation_m,
            rotation_outlier_deg=self.max_consensus_rotation_deg,
        )
        if provisional is None:
            return []
        reference = _PoseCandidate("consensus", provisional, 0.0, 1.0, 4, 4)
        inliers = [
            item
            for item in best[1]
            if (lambda errors: errors[0] <= self.max_consensus_translation_m and errors[1] <= self.max_consensus_rotation_deg)(
                self._pose_errors(reference, item)
            )
        ]
        return inliers if len(inliers) >= required else []

    def _tracked_camera(self, camera_id: str, blobs: list[IRBlob], calibration: dict) -> list[_PoseCandidate]:
        transform = self._current_prediction if self._current_prediction is not None else self.previous_T_rig_from_body
        if transform is None or not blobs:
            return []
        K, distortion, T_cam_from_rig = camera_parameters(calibration, camera_id)
        T_cam_from_body = T_cam_from_rig @ transform
        rvec, _ = cv2.Rodrigues(T_cam_from_body[:3, :3])
        predicted, _ = cv2.projectPoints(self.model.points_body_m, rvec, T_cam_from_body[:3, 3], K, distortion)
        predictions = predicted.reshape(-1, 2)
        pixels = np.asarray([[blob.x_px, blob.y_px] for blob in blobs], dtype=np.float64)
        distances = np.linalg.norm(predictions[:, None, :] - pixels[None, :, :], axis=2)
        dummy = np.full((len(self.model.names), len(self.model.names)), self.identity.max_prediction_error_px)
        rows, columns = linear_sum_assignment(np.hstack((distances, dummy)))
        mapping = [
            (self.model.names[row], blobs[column])
            for row, column in zip(rows, columns)
            if column < len(blobs) and distances[row, column] <= self.identity.max_prediction_error_px
        ]
        if len(mapping) < 3:
            return []
        return self._solve_mapping(
            camera_id,
            calibration,
            tuple(name for name, _ in mapping),
            tuple(blob for _, blob in mapping),
        )

    def _detect_camera(self, camera_id: str, frame: np.ndarray, calibration: dict) -> tuple[list[IRBlob], str, float]:
        started = time.perf_counter()
        mode = "full"
        blobs: list[IRBlob] = []
        if self.steady_roi_enabled and self.previous_T_rig_from_body is not None:
            try:
                K, distortion, T_cam_from_rig = camera_parameters(calibration, camera_id)
                reference = self._current_prediction if self._current_prediction is not None else self.previous_T_rig_from_body
                T_cam_from_body = T_cam_from_rig @ reference
                rvec, _ = cv2.Rodrigues(T_cam_from_body[:3, :3])
                projected, _ = cv2.projectPoints(
                    self.model.points_body_m,
                    rvec,
                    T_cam_from_body[:3, 3],
                    K,
                    distortion,
                )
                height, width = frame.shape[:2]
                margin = self.steady_roi_margin_px
                points = projected.reshape(-1, 2)
                finite = points[np.isfinite(points).all(axis=1)]
                if len(finite):
                    x0 = max(0, int(np.floor(np.min(finite[:, 0]))) - margin)
                    y0 = max(0, int(np.floor(np.min(finite[:, 1]))) - margin)
                    x1 = min(width, int(np.ceil(np.max(finite[:, 0]))) + margin + 1)
                    y1 = min(height, int(np.ceil(np.max(finite[:, 1]))) + margin + 1)
                    if x1 > x0 and y1 > y0:
                        for blob in self.detector.detect(frame[y0:y1, x0:x1]):
                            blobs.append(IRBlob(blob.x_px + x0, blob.y_px + y0, blob.area_px, blob.intensity))
                expected = 3 if self.identity.signature == "off" else 4
                if len(blobs) >= expected:
                    mode = "steady_roi"
                else:
                    blobs = self.detector.detect(frame)
                    mode = "roi_fallback_full"
            except (KeyError, ValueError, cv2.error):
                blobs = self.detector.detect(frame)
                mode = "roi_error_full"
        else:
            blobs = self.detector.detect(frame)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return blobs, mode, elapsed_ms

    def _detect_all(self, frames: dict, calibration: dict) -> tuple[dict[str, list[IRBlob]], dict[str, str]]:
        items = list(frames.items())
        if self._detect_pool is None:
            values = [self._detect_camera(camera_id, packet.frame, calibration) for camera_id, packet in items]
        else:
            futures = [
                self._detect_pool.submit(self._detect_camera, camera_id, packet.frame, calibration)
                for camera_id, packet in items
            ]
            values = [future.result() for future in futures]
        blobs_by_camera = {}
        modes = {}
        for (camera_id, _), (blobs, mode, elapsed_ms) in zip(items, values):
            blobs_by_camera[camera_id] = blobs
            modes[camera_id] = mode
            self._profiler.add_ms(f"detect_{camera_id}", elapsed_ms)
        return blobs_by_camera, modes

    def _fixed_associations(
        self,
        transform: np.ndarray,
        names: tuple[str, ...],
        blobs_by_camera: dict[str, list[IRBlob]],
        calibration: dict,
    ) -> dict[str, np.ndarray]:
        indices = [self.model.names.index(name) for name in names]
        objects = self.model.points_body_m[indices].astype(np.float64)
        observations = {}
        for camera_id, blobs in blobs_by_camera.items():
            if len(blobs) < len(names):
                continue
            K, distortion, T_cam_from_rig = camera_parameters(calibration, camera_id)
            T_cam_from_body = T_cam_from_rig @ transform
            rvec, _ = cv2.Rodrigues(T_cam_from_body[:3, :3])
            projected, _ = cv2.projectPoints(objects, rvec, T_cam_from_body[:3, 3], K, distortion)
            projected = projected.reshape(-1, 2)
            measured = np.asarray([[blob.x_px, blob.y_px] for blob in blobs], dtype=np.float64)
            distances = np.linalg.norm(projected[:, None, :] - measured[None, :, :], axis=2)
            started = time.perf_counter()
            rows, columns = linear_sum_assignment(distances)
            self._profiler.add_ms("steady_assignment", (time.perf_counter() - started) * 1000.0)
            if len(rows) != len(names) or np.any(distances[rows, columns] > self.identity.max_prediction_error_px):
                continue
            ordered = np.empty((len(names), 2), dtype=np.float64)
            ordered[rows] = measured[columns]
            observations[camera_id] = ordered
        return observations

    def _triangulated_steady_pose(
        self,
        names: tuple[str, ...],
        observations: dict[str, np.ndarray],
        calibration: dict,
    ) -> np.ndarray | None:
        """Closed-form multi-camera steady update after projected association.

        Requires: a previous pose and fixed name-to-pixel associations in at
        least two calibrated cameras. Produces: one rig-frame rigid-body pose.
        Must not require: cold-start identity search or nonlinear bundle solve.
        """
        if not self.steady_triangulation_enabled or len(observations) < 2:
            return None
        cameras = {}
        for camera_id in observations:
            K, distortion, T_cam_from_rig = camera_parameters(calibration, camera_id)
            cameras[camera_id] = CameraCalibration(camera_id, K, distortion, T_cam_from_rig)
        matched = {name: {} for name in names}
        for camera_id, ordered_pixels in observations.items():
            for marker_name, pixel in zip(names, ordered_pixels):
                matched[marker_name][camera_id] = pixel
        started = time.perf_counter()
        result = self._steady_tracker.track_matched_pixels(matched, cameras)
        self._profiler.add_ms("steady_triangulation_kabsch", (time.perf_counter() - started) * 1000.0)
        self._frame_counters["steady_triangulated_markers"] = float(result.diagnostics.triangulated_marker_count)
        self._frame_counters["steady_associated_observations"] = float(result.diagnostics.associated_observation_count)
        return result.T_world_from_body

    def _fixed_joint_residuals(
        self,
        parameters: np.ndarray,
        names: tuple[str, ...],
        observations: dict[str, np.ndarray],
        calibration: dict,
    ) -> np.ndarray:
        started = time.perf_counter()
        transform = make_transform(Rotation.from_rotvec(parameters[:3]).as_matrix(), parameters[3:])
        indices = [self.model.names.index(name) for name in names]
        objects = self.model.points_body_m[indices].astype(np.float64)
        residuals = []
        for camera_id, observed in observations.items():
            K, distortion, T_cam_from_rig = camera_parameters(calibration, camera_id)
            T_cam_from_body = T_cam_from_rig @ transform
            camera_points = T_cam_from_body[:3, :3] @ objects.T + T_cam_from_body[:3, 3:4]
            if np.any(camera_points[2] <= 0.05):
                residuals.extend([500.0] * (2 * len(names)))
                continue
            rvec, _ = cv2.Rodrigues(T_cam_from_body[:3, :3])
            projected, _ = cv2.projectPoints(objects, rvec, T_cam_from_body[:3, 3], K, distortion)
            residuals.extend((projected.reshape(-1, 2) - observed).reshape(-1).tolist())
        self._frame_counters["fixed_residual_calls"] = self._frame_counters.get("fixed_residual_calls", 0.0) + 1.0
        self._frame_counters["fixed_residual_ms"] = self._frame_counters.get("fixed_residual_ms", 0.0) + (time.perf_counter() - started) * 1000.0
        return np.asarray(residuals, dtype=np.float64)

    def _solve_fixed_joint(self, parameters, names, observations, calibration, *, max_nfev):
        """Refine one fixed association without changing gates or solver settings."""
        indices = [self.model.names.index(name) for name in names]
        problem = FixedPoseReprojection(self.model.points_body_m[indices], observations, calibration)
        try:
            return least_squares(problem.fun, parameters, jac=problem.jac,
                                 loss="huber", f_scale=4.0, max_nfev=max_nfev)
        finally:
            for name, value in (("fixed_residual_calls", problem.fun_calls),
                                ("fixed_residual_ms", problem.elapsed_ms),
                                ("fixed_analytic_jacobian_calls", problem.jac_calls),
                                ("fixed_projection_evaluations", problem.evaluations)):
                self._frame_counters[name] = self._frame_counters.get(name, 0.0) + value

    def _joint_residuals(
        self,
        parameters: np.ndarray,
        names: tuple[str, ...],
        blobs_by_camera: dict[str, list[IRBlob]],
        calibration: dict,
    ) -> np.ndarray:
        residual_started = time.perf_counter()
        transform = make_transform(Rotation.from_rotvec(parameters[:3]).as_matrix(), parameters[3:])
        indices = [self.model.names.index(name) for name in names]
        objects = self.model.points_body_m[indices].astype(np.float64)
        residuals = []
        for camera_id, blobs in blobs_by_camera.items():
            if len(blobs) < len(names):
                continue
            K, distortion, T_cam_from_rig = camera_parameters(calibration, camera_id)
            T_cam_from_body = T_cam_from_rig @ transform
            camera_points = T_cam_from_body[:3, :3] @ objects.T + T_cam_from_body[:3, 3:4]
            if np.any(camera_points[2] <= 0.05):
                residuals.extend([500.0] * (2 * len(names)))
                continue
            rvec, _ = cv2.Rodrigues(T_cam_from_body[:3, :3])
            projected, _ = cv2.projectPoints(objects, rvec, T_cam_from_body[:3, 3], K, distortion)
            projected = projected.reshape(-1, 2)
            observed = np.asarray([[blob.x_px, blob.y_px] for blob in blobs], dtype=np.float64)
            distances = np.linalg.norm(projected[:, None, :] - observed[None, :, :], axis=2)
            assignment_started = time.perf_counter()
            rows, columns = linear_sum_assignment(distances)
            self._frame_counters["hungarian_ms"] = self._frame_counters.get("hungarian_ms", 0.0) + (time.perf_counter() - assignment_started) * 1000.0
            self._frame_counters["hungarian_calls"] = self._frame_counters.get("hungarian_calls", 0.0) + 1.0
            residuals.extend((projected[rows] - observed[columns]).reshape(-1).tolist())
        self._frame_counters["joint_residual_calls"] = self._frame_counters.get("joint_residual_calls", 0.0) + 1.0
        self._frame_counters["joint_residual_ms"] = self._frame_counters.get("joint_residual_ms", 0.0) + (time.perf_counter() - residual_started) * 1000.0
        return np.asarray(residuals, dtype=np.float64)

    def _joint_camera_errors(
        self,
        transform: np.ndarray,
        names: tuple[str, ...],
        blobs_by_camera: dict[str, list[IRBlob]],
        calibration: dict,
    ) -> dict[str, float]:
        parameters = np.r_[Rotation.from_matrix(transform[:3, :3]).as_rotvec(), transform[:3, 3]]
        result = {}
        for camera_id, blobs in blobs_by_camera.items():
            values = self._joint_residuals(parameters, names, {camera_id: blobs}, calibration)
            if len(values):
                result[camera_id] = float(np.sqrt(np.mean(values * values)))
        return result

    def _fixed_camera_errors(
        self,
        transform: np.ndarray,
        names: tuple[str, ...],
        observations: dict[str, np.ndarray],
        calibration: dict,
    ) -> dict[str, float]:
        parameters = np.r_[Rotation.from_matrix(transform[:3, :3]).as_rotvec(), transform[:3, 3]]
        result = {}
        for camera_id, observed in observations.items():
            values = self._fixed_joint_residuals(parameters, names, {camera_id: observed}, calibration)
            if len(values):
                result[camera_id] = float(np.sqrt(np.mean(values * values)))
        return result

    def _joint_transform_passes_gates(
        self,
        transform: np.ndarray,
        errors: dict[str, float],
        required: int,
        calibration: dict,
        previous: np.ndarray | None,
    ) -> bool:
        def reject(reason: str) -> bool:
            key = f"gate_reject_{reason}"
            self._frame_counters[key] = self._frame_counters.get(key, 0.0) + 1.0
            return False

        if len(errors) < required:
            return reject("camera_count")
        aggregate = float(np.sqrt(np.mean(np.square(list(errors.values())))))
        if aggregate > self.max_joint_reprojection_error_px:
            return reject("reprojection")
        if len(errors) >= 3:
            facing = []
            for camera_id in errors:
                _, _, T_cam_from_rig = camera_parameters(calibration, camera_id)
                facing.append(float((T_cam_from_rig[:3, :3] @ transform[:3, :3])[2, 2]))
            if float(np.median(facing)) >= -0.2:
                return reject("facing")
        world_transform = calibration.get("world", {}).get("T_rig_from_world")
        if world_transform is not None:
            world_up_rig = np.asarray(world_transform, dtype=np.float64)[:3, 2]
            alignment = float(np.dot(world_up_rig, transform[:3, 2]))
            if alignment < float(np.cos(np.radians(self.max_world_tilt_deg))):
                return reject("world_tilt")
        if previous is not None:
            translation_jump = float(np.linalg.norm(transform[:3, 3] - previous[:3, 3]))
            rotation_jump = float(
                np.degrees(Rotation.from_matrix(transform[:3, :3] @ previous[:3, :3].T).magnitude())
            )
            if translation_jump > self.max_joint_translation_jump_m or rotation_jump > self.max_joint_rotation_jump_deg:
                return reject("pose_jump")
        return True

    def _joint_pose_from_off_signature(
        self,
        blobs_by_camera: dict[str, list[IRBlob]],
        calibration: dict,
    ) -> tuple[np.ndarray, dict[str, float], str] | None:
        names = tuple(name for name in self.model.names if name != self.identity.distinct_marker)
        rank_key = (
            (lambda item: (-item.area_px, -item.intensity))
            if self.identity.signature == "off"
            else (lambda item: (-item.intensity, -item.area_px))
        )
        bounded = {
            camera_id: sorted(blobs, key=rank_key)[: self.max_bootstrap_blobs]
            for camera_id, blobs in blobs_by_camera.items()
            if len(blobs) >= len(names)
        }
        required = self.bootstrap_minimum_cameras if self.previous_T_rig_from_body is None else self.minimum_cameras
        # At cold start with just two views, world up disambiguates the planar
        # deck normal. Confirm the pose using triangulation of all three LEDs.
        stereo_bootstrap = (
            self.identity.signature == "off"
            and self.previous_T_rig_from_body is None
            and self.minimum_cameras == len(bounded) == 2
            and calibration.get("world", {}).get("T_rig_from_world") is not None
        )
        if stereo_bootstrap:
            required = self.minimum_cameras
        if len(bounded) < required:
            return None

        # Steady state is a continuous optimization problem. Resolve the
        # discrete LED correspondence once from the previous pose, then keep
        # it fixed throughout least_squares. This both removes repeated
        # Hungarian calls from the residual and restores a smooth objective.
        previous = self.previous_T_rig_from_body
        if previous is not None and self.steady_fixed_association:
            association_reference = self._current_prediction if self._current_prediction is not None else previous
            association_started = time.perf_counter()
            observations = self._fixed_associations(association_reference, names, bounded, calibration)
            self._profiler.add_ms("steady_association_total", (time.perf_counter() - association_started) * 1000.0)
            if len(observations) >= required:
                triangulated = self._triangulated_steady_pose(names, observations, calibration)
                if triangulated is not None:
                    errors = self._fixed_camera_errors(triangulated, names, observations, calibration)
                    if self._joint_transform_passes_gates(triangulated, errors, required, calibration, previous):
                        self._last_path = "steady_triangulation_kabsch"
                        return triangulated, errors, self._last_path
                parameters = np.r_[
                    Rotation.from_matrix(association_reference[:3, :3]).as_rotvec(),
                    association_reference[:3, 3],
                ]
                solve_started = time.perf_counter()
                try:
                    solved = self._solve_fixed_joint(
                        parameters, names, observations, calibration,
                        max_nfev=self.steady_state_max_nfev,
                    )
                    solve_ms = (time.perf_counter() - solve_started) * 1000.0
                    self._record_solver(solved, path="steady_fixed_association_refine", elapsed_ms=solve_ms, seeds_attempted=1)
                    transform = make_transform(Rotation.from_rotvec(solved.x[:3]).as_matrix(), solved.x[3:])
                    errors = self._fixed_camera_errors(transform, names, observations, calibration)
                    if self._joint_transform_passes_gates(transform, errors, required, calibration, previous):
                        self._last_path = "steady_fixed_association_refine"
                        return transform, errors, self._last_path
                    recovered = self._refine_without_outlier_camera(
                        transform, names, observations, errors, required,
                        calibration, previous,
                    )
                    if recovered is not None:
                        self._last_path = recovered[2]
                        return recovered[0], recovered[1], self._last_path
                except (ValueError, cv2.error):
                    self._profiler.add_ms("least_squares_failed", (time.perf_counter() - solve_started) * 1000.0)

            recovered = self._retry_previous_rotation(
                association_reference, names, bounded, calibration, previous, required)
            if recovered is not None:
                self._last_path = recovered[2]
                return recovered

        # Back off only combinatorial reacquisition. A single bad frame while
        # locked first gets the bounded projected-association path; otherwise
        # one failed fit blocks the pose thread long enough to skip camera sets.
        # The projected-association/triangulation path above still runs on
        # every frame, including frames between bootstrap retries.
        if (
            self.lost_frames % self.bootstrap_retry_interval_frames != 0
            or (previous is not None and self.lost_frames == 0)
        ):
            self._frame_counters["bootstrap_backoff_frames"] = 1.0
            return None

        bootstrap_candidates: dict[str, list[_PoseCandidate]] = {}
        for camera_id, blobs in bounded.items():
            camera_candidates, _ = self._bootstrap_camera(camera_id, blobs, calibration)
            bootstrap_candidates[camera_id] = camera_candidates

        def unique_seeds(values: list[np.ndarray]) -> list[np.ndarray]:
            selected = []
            keys = set()
            for transform in values:
                key = tuple(np.round(np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_rotvec()], 3))
                if key not in keys:
                    keys.add(key)
                    selected.append(transform)
                if len(selected) >= self.max_joint_bootstrap_seeds:
                    break
            return selected

        # Do not send every single-camera planar PnP hypothesis into nonlinear
        # least_squares.  A three-point pose can differ substantially between
        # cameras even when it is the correct basin, so an early 3-D angle gate
        # is too strict.  Rank a bounded pool by how well it immediately
        # reprojects into the other camera images, then refine only the best few.
        ranked = []
        seed_pool = []
        for items in bootstrap_candidates.values():
            seed_pool.extend(item.T_rig_from_body for item in items[:8])
        seen = set()
        for seed in seed_pool:
            key = tuple(np.round(np.r_[seed[:3, 3], Rotation.from_matrix(seed[:3, :3]).as_rotvec()], 3))
            if key in seen:
                continue
            seen.add(key)
            errors = self._joint_camera_errors(seed, names, bounded, calibration)
            ordered_errors = sorted(float(value) for value in errors.values())
            if len(ordered_errors) < required:
                continue
            required_errors = ordered_errors[:required]
            score = float(np.sqrt(np.mean(np.square(required_errors))))
            ranked.append((score, seed))
        ranked.sort(key=lambda item: item[0])
        bootstrap_seeds = unique_seeds([seed for _, seed in ranked])
        self._frame_counters["bootstrap_candidate_poses"] = float(
            sum(len(items) for items in bootstrap_candidates.values())
        )
        self._frame_counters["bootstrap_ranked_seeds"] = float(len(ranked))
        self._frame_counters["bootstrap_refine_seeds"] = float(len(bootstrap_seeds))

        best = None
        previous = self.previous_T_rig_from_body
        seed_attempt = 0
        for seed in bootstrap_seeds:
            seed_attempt += 1
            # Freeze correspondence once from the ranked multi-camera seed.
            # Re-running Hungarian assignment inside every optimizer residual
            # is discontinuous and was the dominant recovery cost.
            observations = self._fixed_associations(seed, names, bounded, calibration)
            if len(observations) < required:
                continue
            if stereo_bootstrap:
                transform = self._triangulated_steady_pose(names, observations, calibration)
                if transform is None:
                    continue
                errors = self._fixed_camera_errors(transform, names, observations, calibration)
                if any(not np.isfinite(error) or error > self.max_reprojection_error_px
                       for error in errors.values()):
                    continue
                if not self._joint_transform_passes_gates(transform, errors, required, calibration, previous):
                    continue
                aggregate = float(np.sqrt(np.mean(np.square(list(errors.values())))))
                candidate = (aggregate, transform, errors, "joint signature stereo bootstrap")
                if best is None or candidate[0] < best[0]:
                    best = candidate
                continue
            parameters = np.r_[Rotation.from_matrix(seed[:3, :3]).as_rotvec(), seed[:3, 3]]
            solve_started = time.perf_counter()
            try:
                solved = self._solve_fixed_joint(
                    parameters, names, observations, calibration,
                    max_nfev=self.bootstrap_max_nfev,
                )
            except (ValueError, cv2.error):
                continue
            self._record_solver(
                solved,
                path="joint signature bootstrap fixed association",
                elapsed_ms=(time.perf_counter() - solve_started) * 1000.0,
                seeds_attempted=seed_attempt,
            )
            transform = make_transform(Rotation.from_rotvec(solved.x[:3]).as_matrix(), solved.x[3:])
            errors = self._fixed_camera_errors(transform, names, observations, calibration)
            if not self._joint_transform_passes_gates(transform, errors, required, calibration, previous):
                continue
            aggregate = float(np.sqrt(np.mean(np.square(list(errors.values())))))
            candidate = (aggregate, transform, errors, "joint signature bootstrap fixed association")
            if best is None or candidate[0] < best[0]:
                best = candidate
        if best is None:
            return None
        self._last_path = best[3]
        return best[1], best[2], best[3]

    def _retry_previous_rotation(self, predicted, names, blobs_by_camera,
                                 calibration, previous, required):
        """One alternative association after a failed extrapolated rotation.

        Requires a previously accepted pose and CURRENT detected pixels.
        Produces a new fit passing the existing multi-camera/tilt/jump gates.
        Must not require or manufacture a future pose, cached pixels or relaxed
        thresholds. The successful normal path never pays for this retry.
        """
        if (predicted is None or previous is None
                or np.allclose(predicted[:3,:3], previous[:3,:3], atol=1e-10)):
            return None
        reference = predicted.copy()
        reference[:3,:3] = previous[:3,:3]
        observations = self._fixed_associations(reference, names, blobs_by_camera, calibration)
        if len(observations) < max(3, required):
            return None
        self._frame_counters['steady_rotation_seed_retries'] = 1.0

        def checked(transform, path):
            errors = self._fixed_camera_errors(transform, names, observations, calibration)
            if not self._joint_transform_passes_gates(transform, errors, max(3, required), calibration, previous):
                return None
            self._frame_counters['steady_rotation_seed_recovered'] = 1.0
            return transform, errors, path

        transform = self._triangulated_steady_pose(names, observations, calibration)
        if transform is not None:
            accepted = checked(transform, 'steady_rotation_seed_triangulation')
            if accepted is not None:
                return accepted
        parameters = np.r_[Rotation.from_matrix(reference[:3,:3]).as_rotvec(), reference[:3,3]]
        started = time.perf_counter()
        try:
            solved = self._solve_fixed_joint(parameters, names, observations, calibration,
                                             max_nfev=self.steady_state_max_nfev)
            self._record_solver(solved, path='steady_rotation_seed_refine',
                                elapsed_ms=(time.perf_counter()-started)*1000, seeds_attempted=1)
            transform = make_transform(Rotation.from_rotvec(solved.x[:3]).as_matrix(), solved.x[3:])
            return checked(transform, 'steady_rotation_seed_refine')
        except (ValueError, cv2.error):
            return None

    def _refine_without_outlier_camera(
        self, transform: np.ndarray, names: tuple[str, ...],
        observations: dict[str, np.ndarray], errors: dict[str, float],
        required: int, calibration: dict, previous: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float], str] | None:
        """One bounded refit of an established track after a camera outlier.

        Requires: current detected pixels and a rejected four-camera fit with
        a prior accepted identity. Produces: a newly solved pose supported by
        at least three cameras passing the existing gates. Must not require:
        wider error/jump limits, cached pixels or a new identity bootstrap.
        """
        # SQ4_20260930_223945 frame 13286: errors 2.16/3.17/2.51/19.57 px.
        # A bad association in one view rejected all four, although three
        # views still observed the deck. Retry once, never trim down to two.
        if len(observations) < max(4, required + 1) or set(errors) != set(observations):
            return None
        values = np.asarray(list(errors.values()), dtype=float)
        if (not np.isfinite(values).all()
                or np.sqrt(np.mean(values * values)) <= self.max_joint_reprojection_error_px):
            return None
        worst = max(errors, key=errors.get)
        retained = {key: value for key, value in observations.items() if key != worst}
        self._frame_counters["steady_camera_outlier_retries"] = 1.0
        self._frame_counters["steady_rejected_camera_error_px"] = float(errors[worst])

        def checked(candidate, mode):
            retained_errors = self._fixed_camera_errors(candidate, names, retained, calibration)
            if (any(not np.isfinite(error) or error > self.max_joint_reprojection_error_px
                    for error in retained_errors.values())
                    or not self._joint_transform_passes_gates(
                        candidate, retained_errors, max(3, required), calibration, previous)):
                return None
            self._frame_counters["steady_camera_outlier_recovered"] = 1.0
            return candidate, retained_errors, mode

        # Reuse the existing closed-form solver first. Correct correspondences
        # in the other three views usually need no second nonlinear fit.
        triangulated = self._triangulated_steady_pose(names, retained, calibration)
        if triangulated is not None:
            accepted = checked(triangulated, "steady_camera_outlier_triangulation")
            if accepted is not None:
                return accepted
        parameters = np.r_[Rotation.from_matrix(transform[:3, :3]).as_rotvec(), transform[:3, 3]]
        started = time.perf_counter()
        solved = self._solve_fixed_joint(
            parameters, names, retained, calibration,
            max_nfev=self.steady_state_max_nfev,
        )
        self._record_solver(solved, path="steady_camera_outlier_refine",
                            elapsed_ms=(time.perf_counter() - started) * 1000.0,
                            seeds_attempted=1)
        candidate = make_transform(Rotation.from_rotvec(solved.x[:3]).as_matrix(), solved.x[3:])
        return checked(candidate, "steady_camera_outlier_refine")

    def _estimate_joint_off_signature(
        self,
        blobs_by_camera: dict[str, list[IRBlob]],
        calibration: dict,
    ) -> tuple[list[CameraPoseEstimate], dict[str, dict]]:
        result = self._joint_pose_from_off_signature(blobs_by_camera, calibration)
        estimates = []
        diagnostics = {}
        if result is not None:
            transform, camera_errors, mode = result
            for camera_id, blobs in blobs_by_camera.items():
                error = camera_errors.get(camera_id)
                if error is None:
                    omitted_reason = ("camera excluded from joint pose" if len(blobs) >= 3
                                      else "insufficient LED blobs for joint pose")
                    estimates.append(
                        CameraPoseEstimate(
                            camera_id,
                            False,
                            reason=omitted_reason,
                            tracker_state="RECOVERY" if self.previous_T_rig_from_body is not None else "TARGET_DETECT",
                            detected_points=len(blobs),
                            search_mode="led-multiview-bundle",
                        )
                    )
                else:
                    area = float(sum(blob.area_px for blob in blobs))
                    estimates.append(
                        CameraPoseEstimate(
                            camera_id=camera_id,
                            valid=True,
                            T_rig_from_target=transform.copy(),
                            reprojection_error_px=error,
                            board_area_px=area,
                            weight=max(area, 1.0) / max((error + 0.1) ** 2, 0.01),
                            tracker_state="TRACKING",
                            tracking_ratio=0.75,
                            tracked_points=3,
                            detected_points=len(blobs),
                            search_mode="led-multiview-bundle",
                        )
                    )
                diagnostics[camera_id] = {
                    "found": error is not None,
                    "blob_count": len(blobs),
                    "reason": (f"off-signature bootstrap · {mode}" if error is not None
                               else omitted_reason),
                    "identity_profile": self.identity.profile_id,
                    "signature": self.identity.signature,
                    "joint_reprojection_error_px": error,
                }
            self._accept_transform(transform, self._current_frame_timestamp_s)
            self.lost_frames = 0
            return estimates, diagnostics

        self.lost_frames += 1
        if self.lost_frames > int(self.config.get("cold_start_after_lost_frames", 30)):
            self.previous_T_rig_from_body = None
            self._older_T_rig_from_body = None
            self._previous_pose_timestamp_s = None
            self._older_pose_timestamp_s = None
        for camera_id, blobs in blobs_by_camera.items():
            estimates.append(
                CameraPoseEstimate(
                    camera_id,
                    False,
                    reason="joint multi-camera pose not resolved",
                    tracker_state="RECOVERY" if self.previous_T_rig_from_body is not None else "TARGET_DETECT",
                    detected_points=len(blobs),
                    search_mode="led-multiview-bundle",
                )
            )
            diagnostics[camera_id] = {
                "found": False,
                "blob_count": len(blobs),
                "reason": "joint multi-camera pose not resolved",
                "identity_profile": self.identity.profile_id,
                "signature": self.identity.signature,
            }
        return estimates, diagnostics

    @staticmethod
    def _estimate(candidate: _PoseCandidate, search_mode: str = "led-projected-geometry") -> CameraPoseEstimate:
        weight = max(candidate.area_px, 1.0) / max((candidate.reprojection_error_px + 0.10) ** 2, 0.01)
        return CameraPoseEstimate(
            camera_id=candidate.camera_id,
            valid=True,
            T_rig_from_target=candidate.T_rig_from_body,
            reprojection_error_px=candidate.reprojection_error_px,
            board_area_px=candidate.area_px,
            weight=weight,
            tracker_state="TRACKING",
            tracking_ratio=candidate.matched_count / 4.0,
            tracked_points=candidate.matched_count,
            detected_points=candidate.blob_count,
            search_mode=search_mode,
        )

    def estimate_all(self, frames: dict, calibration: dict) -> tuple[list[CameraPoseEstimate], dict[str, dict]]:
        total_started = time.perf_counter()
        self._frame_counters = {}
        first_packet = next(iter(frames.values()), None)
        timestamp_s = None if first_packet is None else getattr(first_packet, "timestamp_monotonic_s", None)
        if timestamp_s is None and first_packet is not None:
            timestamp_s = getattr(first_packet, "timestamp_unix_s", None)
        self._current_frame_timestamp_s = None if timestamp_s is None else float(timestamp_s)
        self._current_prediction = self._predict_transform(self._current_frame_timestamp_s)
        detection_started = time.perf_counter()
        blobs_by_camera, detection_modes = self._detect_all(frames, calibration)
        self._profiler.add_ms("detection_all_wall", (time.perf_counter() - detection_started) * 1000.0)
        def with_blob_evidence(diagnostics: dict[str, dict]) -> dict[str, dict]:
            for camera_id, blobs in blobs_by_camera.items():
                details = diagnostics.setdefault(camera_id, {})
                details["blob_count"] = len(blobs)
                details["blobs_truncated"] = max(0, len(blobs) - 12)
                details["blobs_px"] = [
                    {"x": float(blob.x_px), "y": float(blob.y_px),
                     "area": float(blob.area_px), "intensity": float(blob.intensity)}
                    for blob in blobs[:12]
                ]
            return diagnostics
        # Three-point planar PnP is inherently ambiguous.  In the real four-
        # camera front-off mode, fit one body pose jointly to all image points
        # instead of averaging independent camera solutions.  Retain the
        # one-camera path only for diagnostics/unit use where bundle geometry
        # is unavailable.
        if self.identity.signature == "off" and len(blobs_by_camera) >= 2:
            association_started = time.perf_counter()
            estimates, diagnostics = self._estimate_joint_off_signature(blobs_by_camera, calibration)
            self._profiler.add_ms("association_pose_total", (time.perf_counter() - association_started) * 1000.0)
            for camera_id, mode in detection_modes.items():
                diagnostics.setdefault(camera_id, {})["detection_search"] = mode
            self._last_counters = dict(self._frame_counters)
            for key, value in self._frame_counters.items():
                if key.endswith("_ms"):
                    self._profiler.add_ms(key, value)
            self._profiler.add_ms("active_marker_total", (time.perf_counter() - total_started) * 1000.0)
            return estimates, with_blob_evidence(diagnostics)
        candidates: dict[str, list[_PoseCandidate]] = {}
        reasons: dict[str, str] = {}
        search_modes: dict[str, str] = {}
        for camera_id, blobs in blobs_by_camera.items():
            try:
                if self.previous_T_rig_from_body is None:
                    candidates[camera_id], reasons[camera_id] = self._bootstrap_camera(camera_id, blobs, calibration)
                    search_modes[camera_id] = "led-signature-bootstrap"
                else:
                    candidates[camera_id] = self._tracked_camera(camera_id, blobs, calibration)
                    reasons[camera_id] = "projected geometry"
                    search_modes[camera_id] = "led-projected-geometry"
            except (KeyError, ValueError, cv2.error) as exc:
                candidates[camera_id], reasons[camera_id] = [], str(exc)
        selected = self._select_consistent(
            candidates,
            self.bootstrap_minimum_cameras if self.previous_T_rig_from_body is None else self.minimum_cameras,
        )
        # A bad three-point solution or abrupt hand motion can place every LED
        # outside the projected association radius. Retry the verified
        # signature bootstrap immediately instead of holding a stale pose for
        # cold_start_after_lost_frames. The same multi-camera consistency gate
        # still decides whether the reacquired candidates are accepted.
        if self.previous_T_rig_from_body is not None and not selected:
            reacquire_candidates: dict[str, list[_PoseCandidate]] = {}
            for camera_id, blobs in blobs_by_camera.items():
                try:
                    reacquire_candidates[camera_id], bootstrap_reason = self._bootstrap_camera(
                        camera_id, blobs, calibration
                    )
                    reasons[camera_id] = f"reacquire: {bootstrap_reason}"
                    search_modes[camera_id] = "led-signature-reacquire"
                except (KeyError, ValueError, cv2.error) as exc:
                    reacquire_candidates[camera_id], reasons[camera_id] = [], f"reacquire: {exc}"
            candidates = reacquire_candidates
            selected = self._select_consistent(candidates, self.bootstrap_minimum_cameras)
        selected_by_camera = {item.camera_id: item for item in selected}
        estimates = []
        diagnostics = {}
        for camera_id, blobs in blobs_by_camera.items():
            candidate = selected_by_camera.get(camera_id)
            if candidate is None:
                estimates.append(
                    CameraPoseEstimate(
                        camera_id,
                        False,
                        reason=reasons.get(camera_id, "LED identity not resolved"),
                        tracker_state="TARGET_DETECT" if self.previous_T_rig_from_body is None else "RECOVERY",
                        detected_points=len(blobs),
                        search_mode=search_modes.get(
                            camera_id,
                            "led-signature-bootstrap" if self.previous_T_rig_from_body is None else "led-projected-geometry",
                        ),
                    )
                )
            else:
                estimates.append(self._estimate(candidate, search_modes.get(camera_id, "led-projected-geometry")))
            diagnostics[camera_id] = {
                "found": candidate is not None,
                "blob_count": len(blobs),
                "reason": reasons.get(camera_id),
                "identity_profile": self.identity.profile_id,
                "signature": self.identity.signature,
            }
        fused = PoseFusion.fuse(estimates)
        if fused is not None and len(selected) >= self.minimum_cameras:
            self._accept_transform(fused, self._current_frame_timestamp_s)
            self.lost_frames = 0
        else:
            self.lost_frames += 1
            if self.lost_frames > int(self.config.get("cold_start_after_lost_frames", 30)):
                self.previous_T_rig_from_body = None
                self._older_T_rig_from_body = None
                self._previous_pose_timestamp_s = None
                self._older_pose_timestamp_s = None
        for camera_id, mode in detection_modes.items():
            diagnostics.setdefault(camera_id, {})["detection_search"] = mode
        self._last_counters = dict(self._frame_counters)
        for key, value in self._frame_counters.items():
            if key.endswith("_ms"):
                self._profiler.add_ms(key, value)
        self._profiler.add_ms("active_marker_total", (time.perf_counter() - total_started) * 1000.0)
        return estimates, with_blob_evidence(diagnostics)
