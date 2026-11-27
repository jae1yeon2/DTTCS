from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .calibration import camera_parameters, invert_transform, make_transform
from .checkerboard import CheckerboardObservation
from .fiducial import ArucoGridDetector, ArucoGridSpec
from .tracking import CameraPoseEstimate


class ArucoGridPoseEstimator:
    """Per-camera ArUco GridBoard pose with the same fusion contract as checkerboard tracking."""

    def __init__(
        self,
        spec: ArucoGridSpec,
        camera_count: int = 4,
        detection_max_width: int = 640,
        config: dict | None = None,
    ):
        self.spec = spec
        self.detection_max_width = int(detection_max_width)
        self.config = dict(config or {})
        self.max_reprojection_error_px = float(self.config.get("max_reprojection_error_px", 3.0))
        self._pool = ThreadPoolExecutor(max_workers=max(1, min(camera_count, 4)), thread_name_prefix="aruco-pose")

    def reset(self) -> None:
        return

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def acquisition_status(self) -> dict:
        return {
            "enabled": False,
            "target": "aruco_grid",
            "method": "direct marker detection + solvePnP",
            "profile_id": self.spec.profile_id,
        }

    def estimate_camera(
        self,
        camera_id: str,
        frame: np.ndarray,
        calibration: dict,
    ) -> tuple[CameraPoseEstimate, CheckerboardObservation]:
        started = time.perf_counter()
        observation = ArucoGridDetector(self.spec).detect(frame, precise=True, max_width=self.detection_max_width)
        detection_ms = (time.perf_counter() - started) * 1000.0
        if not observation.found or observation.corners_px is None or observation.object_points_m is None:
            return CameraPoseEstimate(
                camera_id,
                False,
                reason=observation.reason,
                detection_ms=detection_ms,
                tracker_state="TARGET_DETECT",
                detected_points=0 if observation.corners_px is None else len(observation.corners_px),
                detection_width_px=self.detection_max_width,
                search_mode="aruco-direct",
            ), observation
        try:
            K, distortion, T_cam_from_rig = camera_parameters(calibration, camera_id)
            pnp_started = time.perf_counter()
            ok, rvec, tvec = cv2.solvePnP(
                observation.object_points_m.astype(np.float32),
                observation.corners_px.astype(np.float32),
                K,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            pnp_ms = (time.perf_counter() - pnp_started) * 1000.0
            if not ok or float(tvec[2]) <= 0:
                raise ValueError("ArUco solvePnP failed or target is behind camera")
            projected, _ = cv2.projectPoints(observation.object_points_m, rvec, tvec, K, distortion)
            residual = projected.reshape(-1, 2) - observation.corners_px.reshape(-1, 2)
            error = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
            if error > self.max_reprojection_error_px:
                raise ValueError(f"ArUco reprojection error {error:.3f}px")
            rotation, _ = cv2.Rodrigues(rvec)
            T_rig_from_target = invert_transform(T_cam_from_rig) @ make_transform(rotation, tvec)
            weight = max(observation.area_px, 1.0) / max((error + 0.10) ** 2, 0.01)
            return CameraPoseEstimate(
                camera_id=camera_id,
                valid=True,
                T_rig_from_target=T_rig_from_target,
                reprojection_error_px=error,
                board_area_px=observation.area_px,
                weight=weight,
                detection_ms=detection_ms,
                pnp_ms=pnp_ms,
                tracker_state="TRACKING",
                tracking_ratio=len(observation.marker_ids) / self.spec.marker_count,
                tracked_points=len(observation.corners_px),
                detected_points=len(observation.corners_px),
                detection_width_px=self.detection_max_width,
                search_mode="aruco-direct",
            ), observation
        except (KeyError, ValueError, cv2.error) as exc:
            return CameraPoseEstimate(
                camera_id,
                False,
                reason=str(exc),
                detection_ms=detection_ms,
                tracker_state="RECOVERY",
                detected_points=len(observation.corners_px),
                detection_width_px=self.detection_max_width,
                search_mode="aruco-direct",
            ), observation

    def estimate_all(self, frames: dict, calibration: dict) -> tuple[list[CameraPoseEstimate], dict[str, CheckerboardObservation]]:
        futures = {
            camera_id: self._pool.submit(self.estimate_camera, camera_id, packet.frame, calibration)
            for camera_id, packet in frames.items()
        }
        estimates, observations = [], {}
        for camera_id in frames:
            estimate, observation = futures[camera_id].result()
            estimates.append(estimate)
            observations[camera_id] = observation
        return estimates, observations
