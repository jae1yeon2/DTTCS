from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .calibration import camera_parameters, invert_transform, make_transform
from .checkerboard import CheckerboardDetector, CheckerboardObservation, CheckerboardSpec
from .acquisition import BoardAcquisition


@dataclass
class CameraPoseEstimate:
    camera_id: str
    valid: bool
    T_rig_from_target: np.ndarray | None = None
    reprojection_error_px: float | None = None
    board_area_px: float = 0.0
    weight: float = 0.0
    reason: str | None = None
    detection_ms: float | None = None
    corner_refine_ms: float | None = None
    gray_ms: float | None = None
    optical_flow_ms: float | None = None
    pnp_ms: float | None = None
    tracker_state: str = "TARGET_DETECT"
    tracking_ratio: float = 0.0
    tracked_points: int = 0
    detected_points: int = 0
    recovery_stage: str | None = None
    detection_width_px: int | None = None
    search_mode: str | None = None
    acquisition_age_ms: float | None = None

    def status_dict(self) -> dict:
        result = asdict(self)
        result["T_rig_from_target"] = None if self.T_rig_from_target is None else self.T_rig_from_target.tolist()
        return result


@dataclass
class TrackingPose:
    timestamp_unix_s: float
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    visible_cameras: int
    valid: bool
    frame_id: int
    frame_name: str
    orientation_valid: bool = True
    capture_monotonic_s: float | None = None

    def to_dict(self) -> dict:
        result = asdict(self)
        for key in ("x", "y", "z", "roll", "pitch", "yaw"):
            if not np.isfinite(result[key]):
                result[key] = None
        return result


class CameraTrackingState(str, Enum):
    TARGET_DETECT = "TARGET_DETECT"
    TRACKING = "TRACKING"
    RECOVERY = "RECOVERY"
    LOST = "LOST"


@dataclass
class CameraTrackMemory:
    state: CameraTrackingState = CameraTrackingState.TARGET_DETECT
    previous_gray: np.ndarray | None = None
    previous_points: np.ndarray | None = None
    point_indices: np.ndarray | None = None
    previous_rvec: np.ndarray | None = None
    previous_tvec: np.ndarray | None = None
    last_bbox: tuple[int, int, int, int] | None = None
    frames_since_detection: int = 0
    lost_frames: int = 0
    lost_detection_attempts: int = 0


class CheckerboardPoseEstimator:
    def __init__(
        self,
        spec: CheckerboardSpec,
        camera_count: int = 4,
        detection_max_width: int = 640,
        config: dict | None = None,
    ):
        self.spec = spec
        self.detection_max_width = int(detection_max_width)
        self.config = dict(config or {})
        self.object_points = self.spec.object_points_centered_m()
        self.lk_win_size = int(self.config.get("lk_win_size", 15))
        self.lk_max_level = int(self.config.get("lk_max_level", 3))
        self.lk_max_error = float(self.config.get("lk_max_error", 30.0))
        self.lk_fb_max_error_px = float(self.config.get("lk_fb_max_error_px", 1.5))
        self.min_tracking_ratio = float(self.config.get("min_tracking_ratio", 0.65))
        self.min_tracking_points = int(self.config.get("min_tracking_points", 8))
        self.max_reprojection_error_px = float(self.config.get("max_reprojection_error_px", 3.0))
        self.max_translation_jump_m = float(self.config.get("max_translation_jump_m", 0.50))
        self.max_rotation_jump_deg = float(self.config.get("max_rotation_jump_deg", 60.0))
        self.roi_scales = tuple(float(value) for value in self.config.get("recovery_roi_scales", [1.5, 2.5]))
        self.lost_redetect_interval_frames = max(1, int(self.config.get("lost_redetect_interval_frames", 5)))
        self.lost_fast_detection_max_width = max(
            160,
            min(self.detection_max_width, int(self.config.get("lost_fast_detection_max_width", 384))),
        )
        self.lost_full_scan_interval = max(1, int(self.config.get("lost_full_scan_interval", 5)))
        self.lost_sb_scan_interval = max(1, int(self.config.get("lost_sb_scan_interval", 2)))
        self.redetect_interval_frames = max(0, int(self.config.get("redetect_interval_frames", 60)))
        self.pnp_method = str(self.config.get("pnp_method", "iterative_guess"))
        self._pool = ThreadPoolExecutor(max_workers=max(1, min(int(camera_count), 4)), thread_name_prefix="pose-detect")
        self._memories: dict[str, CameraTrackMemory] = {}
        self._parameter_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._acquisition = BoardAcquisition(
            self.spec,
            retry_s=float(self.config.get("acquisition_retry_seconds", .15)),
            stationary_retry_s=float(self.config.get("acquisition_stationary_retry_seconds", 2.0)),
            scene_change_threshold=float(self.config.get("acquisition_scene_change_threshold", 1.2)),
            history_frames=int(self.config.get("acquisition_catchup_history_frames", 128)),
            history_width=int(self.config.get("acquisition_catchup_width", 640)),
        ) if self.config.get("async_acquisition", False) else None
        self._acquisition_max_age = float(self.config.get("acquisition_max_age_seconds", .75))

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self._acquisition:
            self._acquisition.close()

    def reset(self, camera_id: str | None = None) -> None:
        if self._acquisition:
            self._acquisition.reset(camera_id)
        if camera_id is None:
            self._memories.clear()
        else:
            self._memories.pop(camera_id, None)

    def clear_parameter_cache(self) -> None:
        self._parameter_cache.clear()

    def acquisition_status(self) -> dict:
        return {} if self._acquisition is None else self._acquisition.status()

    @staticmethod
    def _gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame.astype(np.uint8, copy=False)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _expanded_bbox(points: np.ndarray, width: int, height: int, scale: float = 1.0) -> tuple[int, int, int, int]:
        points = points.reshape(-1, 2)
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        center = (minimum + maximum) * 0.5
        size = np.maximum(maximum - minimum, 12.0) * float(scale)
        x0, y0 = np.floor(center - size * 0.5).astype(int)
        x1, y1 = np.ceil(center + size * 0.5).astype(int)
        return max(0, x0), max(0, y0), min(width, x1 + 1), min(height, y1 + 1)

    def _detect_candidate(
        self,
        gray: np.ndarray,
        memory: CameraTrackMemory,
        max_width: int | None = None,
        precise: bool = False,
        include_full_frame: bool = True,
    ) -> tuple[CheckerboardObservation, str, float, float]:
        detector = CheckerboardDetector(self.spec)
        stages: list[tuple[str, tuple[int, int, int, int] | None]] = []
        if memory.last_bbox is not None:
            x0, y0, x1, y1 = memory.last_bbox
            seed = np.asarray([[x0, y0], [x1, y1]], dtype=np.float32)
            for scale in self.roi_scales:
                stages.append((f"roi_{scale:g}x", self._expanded_bbox(seed, gray.shape[1], gray.shape[0], scale)))
        if include_full_frame:
            stages.append(("full_frame", None))
        detection_ms = 0.0
        refinement_ms = 0.0
        last = CheckerboardObservation(False, None, 0.0, (gray.shape[1], gray.shape[0]), "board_not_found")
        for stage, bbox in stages:
            x0, y0, x1, y1 = bbox or (0, 0, gray.shape[1], gray.shape[0])
            crop = gray[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            started = time.perf_counter()
            try:
                candidate = detector.detect(
                    crop,
                    precise=precise,
                    max_width=self.detection_max_width if max_width is None else max_width,
                )
            except cv2.error:
                candidate = CheckerboardObservation(False, None, 0.0, (gray.shape[1], gray.shape[0]), "detector_error")
            detection_ms += (time.perf_counter() - started) * 1000.0
            if not candidate.found or candidate.corners_px is None:
                last = candidate
                continue
            translated = candidate.corners_px + np.asarray([x0, y0], dtype=np.float32)
            candidate = CheckerboardObservation(
                True,
                translated,
                candidate.area_px,
                (gray.shape[1], gray.shape[0]),
                "detected_candidate",
                candidate.contrast_span,
                candidate.saturated_fraction,
            )
            started = time.perf_counter()
            try:
                refined = detector.refine_from_observation(gray, candidate)
            except cv2.error:
                refined = CheckerboardObservation(False, None, 0.0, candidate.image_size, "corner_refinement_failed")
            refinement_ms += (time.perf_counter() - started) * 1000.0
            return refined, stage, detection_ms, refinement_ms
        return last, stages[-1][0] if stages else "no_roi", detection_ms, refinement_ms

    def _track_points(
        self,
        gray: np.ndarray,
        memory: CameraTrackMemory,
    ) -> tuple[CheckerboardObservation | None, np.ndarray | None, float, float]:
        if memory.previous_gray is None or memory.previous_points is None or memory.point_indices is None:
            return None, None, 0.0, 0.0
        previous = memory.previous_points.reshape(-1, 1, 2).astype(np.float32, copy=False)
        started = time.perf_counter()
        current, status_forward, error_forward = cv2.calcOpticalFlowPyrLK(
            memory.previous_gray,
            gray,
            previous,
            None,
            winSize=(self.lk_win_size, self.lk_win_size),
            maxLevel=self.lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        )
        if current is None or status_forward is None:
            return None, None, (time.perf_counter() - started) * 1000.0, 0.0
        backward, status_backward, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            memory.previous_gray,
            current,
            None,
            winSize=(self.lk_win_size, self.lk_win_size),
            maxLevel=self.lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        )
        optical_flow_ms = (time.perf_counter() - started) * 1000.0
        if backward is None or status_backward is None:
            return None, None, optical_flow_ms, 0.0
        current_flat = current.reshape(-1, 2)
        backward_flat = backward.reshape(-1, 2)
        valid = status_forward.reshape(-1).astype(bool) & status_backward.reshape(-1).astype(bool)
        if error_forward is not None:
            valid &= error_forward.reshape(-1) <= self.lk_max_error
        valid &= np.linalg.norm(previous.reshape(-1, 2) - backward_flat, axis=1) <= self.lk_fb_max_error_px
        valid_indices = np.flatnonzero(valid)
        if len(valid_indices) >= 4:
            _, homography_mask = cv2.findHomography(
                previous.reshape(-1, 2)[valid_indices],
                current_flat[valid_indices],
                cv2.RANSAC,
                self.lk_fb_max_error_px * 2.0,
            )
            if homography_mask is not None:
                homography_valid = np.zeros_like(valid)
                homography_valid[valid_indices[homography_mask.reshape(-1).astype(bool)]] = True
                valid = homography_valid
        tracking_ratio = float(np.count_nonzero(valid) / max(1, len(valid)))
        if np.count_nonzero(valid) < self.min_tracking_points or tracking_ratio < self.min_tracking_ratio:
            return None, None, optical_flow_ms, tracking_ratio
        points = current_flat[valid].astype(np.float32)
        indices = memory.point_indices[valid]
        hull = cv2.convexHull(points)
        observation = CheckerboardObservation(
            True,
            points,
            float(cv2.contourArea(hull)),
            (gray.shape[1], gray.shape[0]),
            "lk_tracking",
        )
        return observation, indices, optical_flow_ms, tracking_ratio

    def _refresh_board(self, gray: np.ndarray, memory: CameraTrackMemory):
        points = memory.previous_points
        if points is None or len(points) < 4:
            return self._detect_candidate(gray,CameraTrackMemory(),max_width=self.lost_fast_detection_max_width,precise=False)
        points = points.reshape(-1,2)
        distances = np.linalg.norm(points[:,None]-points[None,:],axis=2)
        np.fill_diagonal(distances,np.inf)
        # Inner 8x3 corners span only two cells vertically; proportional ROI
        # scaling used to chop off the outer squares. Add a CELL-sized margin.
        pad = max(12,float(np.median(distances.min(axis=1)))*2)
        x0,y0 = np.maximum(0,np.floor(points.min(axis=0)-pad)).astype(int)
        x1,y1 = np.minimum([gray.shape[1],gray.shape[0]],np.ceil(points.max(axis=0)+pad+1)).astype(int)
        observation,_,detection_ms,refinement_ms = self._detect_candidate(gray[y0:y1,x0:x1],CameraTrackMemory(),max_width=640,precise=False)
        if observation.found:
            observation = CheckerboardObservation(True,observation.corners_px+[x0,y0],observation.area_px,(gray.shape[1],gray.shape[0]),observation.reason,observation.contrast_span,observation.saturated_fraction)
        return observation,'known-board-roi',detection_ms,refinement_ms

    def _parameters(self, calibration: dict, camera_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (id(calibration), camera_id)
        if key not in self._parameter_cache:
            self._parameter_cache[key] = camera_parameters(calibration, camera_id)
        return self._parameter_cache[key]

    def _solve_pose(
        self,
        camera_id: str,
        observation: CheckerboardObservation,
        indices: np.ndarray,
        calibration: dict,
        memory: CameraTrackMemory,
        validate_jump: bool,
    ) -> tuple[bool, np.ndarray | None, float | None, np.ndarray | None, np.ndarray | None, float, str | None]:
        K, distortion, T_cam_from_rig = self._parameters(calibration, camera_id)
        object_points = self.object_points[indices]
        pnp_started = time.perf_counter()
        if self.pnp_method == "ippe":
            ok, rvec, tvec = cv2.solvePnP(object_points, observation.corners_px, K, distortion, flags=cv2.SOLVEPNP_IPPE)
        elif self.pnp_method == "iterative_guess" and memory.previous_rvec is not None and memory.previous_tvec is not None:
            ok, rvec, tvec = cv2.solvePnP(
                object_points,
                observation.corners_px,
                K,
                distortion,
                memory.previous_rvec.copy(),
                memory.previous_tvec.copy(),
                True,
                cv2.SOLVEPNP_ITERATIVE,
            )
        else:
            ok, rvec, tvec = cv2.solvePnP(object_points, observation.corners_px, K, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
        pnp_ms = (time.perf_counter() - pnp_started) * 1000.0
        if not ok:
            return False, None, None, None, None, pnp_ms, "solvePnP_failed"
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, distortion)
        residual = projected.reshape(-1, 2) - observation.corners_px.reshape(-1, 2)
        error = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
        if error > self.max_reprojection_error_px:
            return False, None, error, rvec, tvec, pnp_ms, "reprojection_error"
        if validate_jump and memory.previous_rvec is not None and memory.previous_tvec is not None:
            translation_jump = float(np.linalg.norm(tvec.reshape(3) - memory.previous_tvec.reshape(3)))
            previous_rotation, _ = cv2.Rodrigues(memory.previous_rvec)
            current_rotation, _ = cv2.Rodrigues(rvec)
            rotation_jump = float(np.degrees(Rotation.from_matrix(current_rotation @ previous_rotation.T).magnitude()))
            if translation_jump > self.max_translation_jump_m or rotation_jump > self.max_rotation_jump_deg:
                return False, None, error, rvec, tvec, pnp_ms, "pose_jump"
        rotation, _ = cv2.Rodrigues(rvec)
        T_cam_from_target = make_transform(rotation, tvec)
        T_rig_from_target = invert_transform(T_cam_from_rig) @ T_cam_from_target
        return True, T_rig_from_target, error, rvec, tvec, pnp_ms, None

    def estimate_camera(self, camera_id: str, frame: np.ndarray, calibration: dict) -> tuple[CameraPoseEstimate, CheckerboardObservation]:
        gray_started = time.perf_counter()
        gray = self._gray(frame)
        gray_ms = (time.perf_counter() - gray_started) * 1000.0
        memory = self._memories.setdefault(camera_id, CameraTrackMemory())
        observation = None
        indices = None
        detection_ms = 0.0
        refinement_ms = 0.0
        optical_flow_ms = 0.0
        tracking_ratio = 0.0
        recovery_stage = None
        detection_width_px = None
        search_mode = None
        acquisition_age_ms = None

        periodic_redetect = self.redetect_interval_frames and memory.frames_since_detection >= self.redetect_interval_frames
        if memory.state == CameraTrackingState.TRACKING:
            try:
                observation, indices, optical_flow_ms, tracking_ratio = self._track_points(gray, memory)
            except cv2.error:
                observation, indices, tracking_ratio = None, None, 0.0
            if observation is None:
                memory.state = CameraTrackingState.RECOVERY

        if periodic_redetect and observation is not None:
            # Keep a good LK result while refreshing corner identities. The
            # old path discarded it and tried multiple cropped/full 640px
            # searches, causing ~150ms spikes even on an already locked board.
            refreshed, stage, detection_ms, refinement_ms = self._refresh_board(gray,memory)
            memory.frames_since_detection = 0
            detection_width_px = self.lost_fast_detection_max_width
            if refreshed.found and refreshed.corners_px is not None:
                observation = refreshed
                indices = np.arange(len(self.object_points), dtype=np.int32)
                recovery_stage = stage
                tracking_ratio = 1.0
                search_mode = "refresh-fast"
            else:
                search_mode = "lk-refresh-miss"

        should_detect = memory.state in {CameraTrackingState.TARGET_DETECT, CameraTrackingState.RECOVERY}
        if memory.state == CameraTrackingState.LOST:
            memory.lost_frames += 1
            should_detect = memory.lost_frames % self.lost_redetect_interval_frames == 0
        if should_detect and self._acquisition:
            memory.state = CameraTrackingState.LOST
            search_mode = "background-acquisition"
            try:
                recovery_bbox = None
                if memory.last_bbox is not None and memory.lost_frames <= 12:
                    x0, y0, x1, y1 = memory.last_bbox
                    seed = np.asarray([[x0, y0], [x1, y1]], dtype=np.float32)
                    recovery_bbox = self._expanded_bbox(seed, gray.shape[1], gray.shape[0], 2.5)
                acquired = self._acquisition.poll(camera_id,gray,recovery_bbox)
            except Exception:
                acquired = None
                observation = CheckerboardObservation(False,None,0,(gray.shape[1],gray.shape[0]),"acquisition_error")
            if acquired is not None:
                acquisition_age_ms = (time.monotonic()-acquired.submitted_s)*1000
                # Background results identify seed corners only. Never fuse
                # poses from different capture cycles or replay an old pose.
                if acquired.observation.found and acquisition_age_ms <= self._acquisition_max_age*1000:
                    seed = CameraTrackMemory(
                        previous_gray=acquired.gray,
                        previous_points=acquired.observation.corners_px,
                        point_indices=(
                            acquired.point_indices
                            if acquired.point_indices is not None
                            else np.arange(len(self.object_points), dtype=np.int32)
                        ),
                    )
                    try:
                        observation, indices, optical_flow_ms, tracking_ratio = self._track_points(gray, seed)
                    except cv2.error:
                        observation = None
                    if observation is not None:
                        memory.state = CameraTrackingState.TRACKING
                        memory.frames_since_detection = 0
                        memory.lost_frames = 0
                        memory.previous_rvec = None
                        memory.previous_tvec = None
                        recovery_stage = acquired.stage
                        search_mode = 'acquired-current-lk'
                    else:
                        # Do not run whole-frame SB synchronously here. Real
                        # difficult full-frame scenes measured up to 1.08 s and made
                        # the live latest-frame queue discard hundreds of sets.
                        # The next background job receives the latest frame;
                        # current-frame local ROI recovery remains available
                        # after an established track.
                        observation = CheckerboardObservation(False,None,0,(gray.shape[1],gray.shape[0]),"acquisition_motion_retry")
                else:
                    reason = 'acquisition_expired' if acquired.observation.found else acquired.observation.reason
                    observation = CheckerboardObservation(False,None,0,(gray.shape[1],gray.shape[0]),reason)
            if observation is None:
                observation = CheckerboardObservation(False,None,0,(gray.shape[1],gray.shape[0]),"acquiring_board")
        elif should_detect:
            # A no-board full-frame search is OpenCV's expensive path on Jetson.
            # Use a smaller acquisition scan most of the time, while retaining a
            # periodic 640px fallback for small/distant boards.  TRACKING and
            # bbox-based RECOVERY continue to use the configured full width.
            if memory.state in {CameraTrackingState.TARGET_DETECT, CameraTrackingState.LOST}:
                memory.lost_detection_attempts += 1
                full_scan = memory.lost_detection_attempts % self.lost_full_scan_interval == 0
                detection_width_px = self.detection_max_width if full_scan else self.lost_fast_detection_max_width
                # The classic detector is fastest, but the SB fallback is much
                # more tolerant of the steep perspective seen near the left and
                # right edges of the volume.  Keep SB on the bounded 384 px path
                # and run it periodically; never attach it to the expensive
                # 640 px no-board fallback.
                robust_scan = (
                    not full_scan
                    and memory.lost_detection_attempts % self.lost_sb_scan_interval == 0
                )
                search_mode = "fast+sb" if robust_scan else "full-classic" if full_scan else "fast-classic"
            else:
                detection_width_px = self.detection_max_width
                robust_scan = False
                search_mode = "roi-classic"
            observation, recovery_stage, detection_ms, refinement_ms = self._detect_candidate(
                gray,
                memory,
                max_width=detection_width_px,
                precise=robust_scan,
            )
            if observation.found and observation.corners_px is not None:
                indices = np.arange(len(self.object_points), dtype=np.int32)
                memory.state = CameraTrackingState.TRACKING
                memory.frames_since_detection = 0
                memory.lost_frames = 0
                memory.lost_detection_attempts = 0
                tracking_ratio = 1.0
            else:
                memory.state = CameraTrackingState.LOST
        if observation is None:
            observation = CheckerboardObservation(False, None, 0.0, (gray.shape[1], gray.shape[0]), "redetect_throttled")
        if not observation.found or observation.corners_px is None or indices is None:
            memory.previous_gray = None
            estimate = CameraPoseEstimate(
                camera_id,
                False,
                reason=observation.reason,
                detection_ms=detection_ms,
                corner_refine_ms=refinement_ms,
                gray_ms=gray_ms,
                optical_flow_ms=optical_flow_ms,
                tracker_state=memory.state.value,
                tracking_ratio=tracking_ratio,
                recovery_stage=recovery_stage,
                detection_width_px=detection_width_px,
                search_mode=search_mode,
                acquisition_age_ms=acquisition_age_ms,
            )
            return estimate, observation
        try:
            ok, transform, error, rvec, tvec, pnp_ms, failure = self._solve_pose(
                camera_id, observation, indices, calibration, memory, observation.reason == "lk_tracking"
            )
        except (KeyError, ValueError, cv2.error) as exc:
            ok, transform, error, rvec, tvec, pnp_ms, failure = False, None, None, None, None, 0.0, str(exc)
        if not ok:
            memory.state = CameraTrackingState.RECOVERY
            return CameraPoseEstimate(
                camera_id,
                False,
                reason=failure,
                detection_ms=detection_ms,
                corner_refine_ms=refinement_ms,
                gray_ms=gray_ms,
                optical_flow_ms=optical_flow_ms,
                pnp_ms=pnp_ms,
                tracker_state=memory.state.value,
                tracking_ratio=tracking_ratio,
                tracked_points=len(observation.corners_px),
                recovery_stage=recovery_stage,
                detection_width_px=detection_width_px,
                search_mode=search_mode,
            ), observation
        memory.previous_gray = gray
        memory.previous_points = observation.corners_px.astype(np.float32, copy=False)
        memory.point_indices = indices
        memory.previous_rvec = rvec
        memory.previous_tvec = tvec
        memory.last_bbox = self._expanded_bbox(memory.previous_points, gray.shape[1], gray.shape[0])
        memory.frames_since_detection += 1
        weight = max(observation.area_px, 1.0) / max((error + 0.10) ** 2, 0.01)
        estimate = CameraPoseEstimate(
            camera_id=camera_id,
            valid=True,
            T_rig_from_target=transform,
            reprojection_error_px=error,
            board_area_px=observation.area_px,
            weight=weight,
            detection_ms=detection_ms,
            corner_refine_ms=refinement_ms,
            gray_ms=gray_ms,
            optical_flow_ms=optical_flow_ms,
            pnp_ms=pnp_ms,
            tracker_state=memory.state.value,
            tracking_ratio=tracking_ratio,
            tracked_points=len(observation.corners_px),
            detected_points=len(self.object_points) if recovery_stage else 0,
            recovery_stage=recovery_stage,
            detection_width_px=detection_width_px,
            search_mode=search_mode or "lk",
            acquisition_age_ms=acquisition_age_ms,
        )
        return estimate, observation

    def estimate_all(self, frames: dict, calibration: dict) -> tuple[list[CameraPoseEstimate], dict[str, CheckerboardObservation]]:
        camera_ids = list(frames)
        futures = {
            camera_id: self._pool.submit(self.estimate_camera, camera_id, frames[camera_id].frame, calibration)
            for camera_id in camera_ids
        }
        estimates, observations = [], {}
        for camera_id in camera_ids:
            estimate, observation = futures[camera_id].result()
            estimates.append(estimate)
            observations[camera_id] = observation
        return estimates, observations


class PoseFusion:
    @staticmethod
    def _average_rotation(rotations: list[np.ndarray], weights: np.ndarray | None = None) -> np.ndarray:
        quaternions = np.stack([Rotation.from_matrix(item).as_quat() for item in rotations])
        reference = quaternions[0]
        for index in range(len(quaternions)):
            if np.dot(reference, quaternions[index]) < 0:
                quaternions[index] *= -1
        if weights is None:
            weights = np.full(len(quaternions), 1.0 / len(quaternions), dtype=np.float64)
        accumulator = sum(weight * np.outer(quaternion, quaternion) for weight, quaternion in zip(weights, quaternions))
        _, vectors = np.linalg.eigh(accumulator)
        return Rotation.from_quat(vectors[:, -1]).as_matrix()

    @staticmethod
    def fuse(estimates: list[CameraPoseEstimate]) -> Optional[np.ndarray]:
        valid = [item for item in estimates if item.valid and item.T_rig_from_target is not None]
        if not valid:
            return None
        weights = np.asarray([item.weight for item in valid], dtype=np.float64)
        weights /= np.sum(weights)
        translations = np.stack([item.T_rig_from_target[:3, 3] for item in valid])
        translation = np.sum(translations * weights[:, None], axis=0)
        rotation = PoseFusion._average_rotation([item.T_rig_from_target[:3, :3] for item in valid], weights)
        return make_transform(rotation, translation)

    @staticmethod
    def diagnostics(estimates: list[CameraPoseEstimate], minimum_required: int = 2, fused_transform: Optional[np.ndarray] = None) -> dict:
        """Describe multi-camera fusion quality without adding image processing."""
        valid = [item for item in estimates if item.valid and item.T_rig_from_target is not None]
        ids = [item.camera_id for item in valid]
        count = len(valid)
        if count >= 4:
            mode, quality = "FULL_4_CAMERA", "good"
        elif count == 3:
            mode, quality = "ROBUST_3_CAMERA", "good"
        elif count == 2:
            mode, quality = "DEGRADED_2_CAMERA", "degraded"
        else:
            mode, quality = "INSUFFICIENT", "lost"
        result = {
            "mode": mode,
            "quality": quality,
            "active_camera_ids": ids,
            "visible_cameras": count,
            "minimum_required": int(minimum_required),
            "translation_spread_mm": None,
            "rotation_spread_deg": None,
        }
        fused = fused_transform if fused_transform is not None else PoseFusion.fuse(valid)
        if fused is None:
            return result
        translation_spread = max(
            float(np.linalg.norm(item.T_rig_from_target[:3, 3] - fused[:3, 3]))
            for item in valid
        )
        rotation_spread = max(
            float(np.degrees(Rotation.from_matrix(item.T_rig_from_target[:3, :3] @ fused[:3, :3].T).magnitude()))
            for item in valid
        )
        result["translation_spread_mm"] = round(translation_spread * 1000.0, 2)
        result["rotation_spread_deg"] = round(rotation_spread, 2)
        return result

    @staticmethod
    def robust_average(
        transforms: list[np.ndarray],
        translation_outlier_m: float = 0.05,
        rotation_outlier_deg: float = 8.0,
    ) -> Optional[np.ndarray]:
        if not transforms:
            return None
        translations = np.stack([item[:3, 3] for item in transforms])
        median_translation = np.median(translations, axis=0)
        rotations = [item[:3, :3] for item in transforms]
        rotation_costs = [
            sum(float(Rotation.from_matrix(left @ right.T).magnitude()) for right in rotations)
            for left in rotations
        ]
        initial_rotation = rotations[int(np.argmin(rotation_costs))]
        keep = []
        for index, transform in enumerate(transforms):
            translation_error = float(np.linalg.norm(transform[:3, 3] - median_translation))
            rotation_error = float(np.degrees(Rotation.from_matrix(transform[:3, :3] @ initial_rotation.T).magnitude()))
            if translation_error <= translation_outlier_m and rotation_error <= rotation_outlier_deg:
                keep.append(index)
        if not keep:
            return None
        translation = np.mean(translations[keep], axis=0)
        rotation = PoseFusion._average_rotation([rotations[index] for index in keep])
        return make_transform(rotation, translation)


def tracking_pose_from_transform(
    transform: np.ndarray,
    timestamp_unix_s: float,
    frame_id: int,
    visible_cameras: int,
    frame_name: str,
) -> TrackingPose:
    roll, pitch, yaw = Rotation.from_matrix(transform[:3, :3]).as_euler("xyz", degrees=True)
    x, y, z = transform[:3, 3]
    return TrackingPose(
        timestamp_unix_s=float(timestamp_unix_s),
        x=float(x),
        y=float(y),
        z=float(z),
        roll=float(roll),
        pitch=float(pitch),
        yaw=float(yaw),
        visible_cameras=int(visible_cameras),
        valid=True,
        frame_id=int(frame_id),
        frame_name=frame_name,
    )
