from __future__ import annotations

import numpy as np

from .geometry import CameraCalibration, project_point, triangulate_dlt


def synthetic_rig() -> list[CameraCalibration]:
    intrinsic = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 400.0], [0.0, 0.0, 1.0]])
    distortion = np.zeros(5)
    cameras: list[CameraCalibration] = []
    for index, center in enumerate(([-0.8, -0.8, 0.0], [0.8, -0.8, 0.0], [-0.8, 0.8, 0.0], [0.8, 0.8, 0.0])):
        camera_from_world = np.eye(4)
        camera_from_world[:3, 3] = -np.asarray(center, dtype=float)
        cameras.append(CameraCalibration(f"cam{index}", intrinsic, distortion, camera_from_world))
    return cameras


def run_triangulation_demo() -> dict[str, float]:
    target = np.array([0.15, -0.20, 3.0])
    cameras = synthetic_rig()
    observations = [(camera, project_point(camera, target)) for camera in cameras]
    estimate = triangulate_dlt(observations)
    return {"position_error_m": float(np.linalg.norm(estimate - target)), "camera_count": float(len(cameras))}
