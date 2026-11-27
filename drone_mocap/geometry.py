from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraCalibration:
    name: str
    intrinsic: np.ndarray
    distortion: np.ndarray
    camera_from_world: np.ndarray

    def normalized_pixel(self, pixel_xy: Sequence[float]) -> np.ndarray:
        point = np.asarray(pixel_xy, dtype=np.float64).reshape(1, 1, 2)
        return cv2.undistortPoints(point, self.intrinsic, self.distortion).reshape(2)


@dataclass(frozen=True)
class TriangulationResult:
    world_xyz: np.ndarray
    reprojection_rms_px: float
    max_reprojection_error_px: float
    camera_count: int
    positive_depth: bool


def triangulate_dlt(observations: Iterable[tuple[CameraCalibration, Sequence[float]]]) -> np.ndarray:
    """Triangulate one identified marker from >=2 calibrated camera observations."""
    rows: list[np.ndarray] = []
    used = 0
    for camera, pixel_xy in observations:
        xy = camera.normalized_pixel(pixel_xy)
        projection = np.asarray(camera.camera_from_world, dtype=np.float64)[:3, :]
        rows.extend((xy[0] * projection[2] - projection[0], xy[1] * projection[2] - projection[1]))
        used += 1
    if used < 2:
        raise ValueError("at least two matched camera observations are required")
    _, _, vh = np.linalg.svd(np.stack(rows))
    homogeneous = vh[-1]
    if abs(homogeneous[3]) < 1e-12:
        raise ValueError("degenerate camera geometry")
    return homogeneous[:3] / homogeneous[3]


def triangulate_checked(
    observations: Iterable[tuple[CameraCalibration, Sequence[float]]],
    *,
    max_reprojection_error_px: float | None = None,
) -> TriangulationResult:
    """DLT triangulation with explicit cheirality and reprojection diagnostics."""
    items = list(observations)
    point = triangulate_dlt(items)
    errors: list[float] = []
    positive_depth = True
    homogeneous = np.append(point, 1.0)
    for camera, pixel_xy in items:
        depth = float((camera.camera_from_world[:3, :] @ homogeneous)[2])
        positive_depth = positive_depth and depth > 0
        if depth <= 0:
            errors.append(float("inf"))
            continue
        errors.append(float(np.linalg.norm(project_point(camera, point) - np.asarray(pixel_xy, dtype=np.float64))))
    rms = float(np.sqrt(np.mean(np.square(errors))))
    maximum = float(np.max(errors))
    if not positive_depth:
        raise ValueError("triangulated point lies behind at least one camera")
    if max_reprojection_error_px is not None and maximum > max_reprojection_error_px:
        raise ValueError(f"reprojection error {maximum:.3f}px exceeds {max_reprojection_error_px:.3f}px")
    return TriangulationResult(point, rms, maximum, len(items), positive_depth)


def project_point(camera: CameraCalibration, world_xyz: Sequence[float]) -> np.ndarray:
    world = np.append(np.asarray(world_xyz, dtype=np.float64), 1.0)
    camera_xyz = camera.camera_from_world[:3, :] @ world
    if camera_xyz[2] <= 0:
        raise ValueError("point lies behind camera")
    rotation_vector, _ = cv2.Rodrigues(np.asarray(camera.camera_from_world[:3, :3], dtype=np.float64))
    projected, _ = cv2.projectPoints(
        np.asarray(world_xyz, dtype=np.float64).reshape(1, 3),
        rotation_vector,
        np.asarray(camera.camera_from_world[:3, 3], dtype=np.float64),
        np.asarray(camera.intrinsic, dtype=np.float64),
        np.asarray(camera.distortion, dtype=np.float64),
    )
    return projected.reshape(2)


def triangulate_many_checked(
    matched_pixels: dict, cameras: dict, *, max_reprojection_error_px: float,
) -> dict[str, TriangulationResult]:
    """Same per-marker DLT/gates, with lens correction and projection per camera.

    Requires: this frame's identified pixels and calibration. Produces: checked
    points only. Must not require: history, a pose prediction, or flight state.
    No cross-frame cache: calibration edits and missing views take effect now.
    """
    by_camera = {}
    rows = {name: [] for name in matched_pixels}
    for camera_name, camera in cameras.items():
        names = [name for name, pixels in matched_pixels.items() if camera_name in pixels]
        if not names:
            continue
        pixels = np.asarray([matched_pixels[name][camera_name] for name in names], dtype=np.float64)
        normalized = cv2.undistortPoints(pixels.reshape(-1, 1, 2), camera.intrinsic,
                                        camera.distortion).reshape(-1, 2)
        projection = np.asarray(camera.camera_from_world, dtype=np.float64)[:3, :]
        for name, xy in zip(names, normalized):
            rows[name].extend((xy[0] * projection[2] - projection[0],
                               xy[1] * projection[2] - projection[1]))
        by_camera[camera_name] = (names, pixels)
    points = {}
    for name, matrix_rows in rows.items():
        if len(matrix_rows) < 4 or not np.isfinite(matrix_rows).all():
            continue
        _, _, vh = np.linalg.svd(np.stack(matrix_rows))
        homogeneous = vh[-1]
        if abs(homogeneous[3]) >= 1e-12:
            points[name] = homogeneous[:3] / homogeneous[3]
    errors = {name: [] for name in points}
    for camera_name, (names, pixels) in by_camera.items():
        selected = [(name, pixel) for name, pixel in zip(names, pixels) if name in points]
        if not selected:
            continue
        camera = cameras[camera_name]
        world = np.asarray([points[name] for name, _ in selected])
        transform = camera.camera_from_world
        depths = (world @ transform[:3, :3].T + transform[:3, 3])[:, 2]
        rotation_vector, _ = cv2.Rodrigues(np.asarray(transform[:3, :3], dtype=np.float64))
        projected, _ = cv2.projectPoints(world, rotation_vector, transform[:3, 3],
                                          camera.intrinsic, camera.distortion)
        distances = np.linalg.norm(projected.reshape(-1, 2) - np.asarray([p for _, p in selected]), axis=1)
        for (name, _), depth, distance in zip(selected, depths, distances):
            errors[name].append(float(distance) if depth > 0 else float('inf'))
    results = {}
    for name, values in errors.items():
        maximum = float(np.max(values))
        if not np.isfinite(maximum) or maximum > max_reprojection_error_px:
            continue
        results[name] = TriangulationResult(points[name], float(np.sqrt(np.mean(np.square(values)))),
                                            maximum, len(values), True)
    return results
