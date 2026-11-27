"""Calibrated bright-point triangulation for position pointers.

Requires synchronized images and camera intrinsics/extrinsics. Produces a
position measurement; one point or a pair does not determine 3D attitude.
No aircraft connection, world-origin update or output readiness is required.
"""

from __future__ import annotations

from itertools import combinations, product
import time
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np

from .calibration import camera_parameters
from .detection import IRBlobDetector
from .geometry import CameraCalibration, project_point, triangulate_checked
from .tracking import CameraPoseEstimate


class BrightPointEstimator:
    orientation_valid = False

    def __init__(self, config: dict | None = None, *, point_count: int = 1):
        self.config = dict(config or {})
        if point_count not in (1, 2):
            raise ValueError("point_count must be one or two")
        self.point_count = point_count
        detector_config = {"max_area_px": 4096, **self.config}
        self.detector = IRBlobDetector(
            **{
                key: detector_config[key]
                for key in (
                    "threshold",
                    "min_area_px",
                    "max_area_px",
                    "relative_threshold",
                    "relative_min_intensity",
                    "local_window",
                    "max_aspect_ratio",
                )
                if key in detector_config
            }
        )
        self.max_error = float(self.config.get("max_reprojection_error_px", 4.0))
        self.max_candidates = min(8, max(1, int(self.config.get("max_candidates", 5))))
        self.min_cameras = max(
            2, int(self.config.get("required_camera_observations", 2))
        )
        self._calibration = None
        self._cameras = {}
        self._previous = None
        self._previous_time = None
        self.last_result = {}
        self._pool = ThreadPoolExecutor(
            max_workers=min(4, max(1, int(self.config.get("detection_workers", 2)))),
            thread_name_prefix="bright-point",
        )
        self._pool_lock = threading.Lock()

    def close(self):
        with self._pool_lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=False)

    def reset(self, camera_id=None):
        self._previous = self._previous_time = None
        self.last_result = {}

    def clear_parameter_cache(self):
        self._calibration = None
        self._cameras = {}
        self.reset()

    def acquisition_status(self):
        return {}

    def _camera_map(self, calibration):
        if calibration is not self._calibration:
            cameras = {}
            for name, item in calibration.get("cameras", {}).items():
                if item.get("T_cam_from_rig") is None:
                    continue
                k, distortion, transform = camera_parameters(calibration, name)
                cameras[name] = CameraCalibration(name, k, distortion, transform)
            self._calibration, self._cameras = calibration, cameras
            self.reset()
        return self._cameras

    @staticmethod
    def _parallax_ok(cameras, selected, xyz):
        rays = []
        for name in selected:
            transform = cameras[name].camera_from_world
            center = -transform[:3, :3].T @ transform[:3, 3]
            ray = xyz - center
            norm = np.linalg.norm(ray)
            if norm < 1e-9:
                return False
            rays.append(ray / norm)
        return any(
            np.linalg.norm(np.cross(a, b)) > np.sin(np.deg2rad(0.5))
            for a, b in combinations(rays, 2)
        )

    def triangulate_blobs(self, blobs, calibration, *, captured_at=None):
        cameras = self._camera_map(calibration)
        blobs = {
            name: values[: self.max_candidates]
            for name, values in blobs.items()
            if name in cameras and values
        }
        candidates = {}
        for left, right in combinations(blobs, 2):
            for a, b in product(range(len(blobs[left])), range(len(blobs[right]))):
                seed = {left: a, right: b}
                try:
                    xyz = triangulate_checked(
                        [
                            (
                                cameras[name],
                                (blobs[name][index].x_px, blobs[name][index].y_px),
                            )
                            for name, index in seed.items()
                        ],
                        max_reprojection_error_px=self.max_error,
                    ).world_xyz
                    selected = {}
                    for name, values in blobs.items():
                        try:
                            pixel = project_point(cameras[name], xyz)
                        except ValueError:
                            continue
                        errors = [
                            np.linalg.norm(pixel - (value.x_px, value.y_px))
                            for value in values
                        ]
                        index = int(np.argmin(errors))
                        if errors[index] <= self.max_error:
                            selected[name] = index
                    if len(selected) < self.min_cameras:
                        continue
                    key = tuple(sorted(selected.items()))
                    if key in candidates:
                        continue
                    result = triangulate_checked(
                        [
                            (
                                cameras[name],
                                (blobs[name][index].x_px, blobs[name][index].y_px),
                            )
                            for name, index in selected.items()
                        ],
                        max_reprojection_error_px=self.max_error,
                    )
                    if not self._parallax_ok(cameras, selected, result.world_xyz):
                        continue
                    signal = sum(
                        blobs[name][index].area_px * blobs[name][index].intensity
                        for name, index in selected.items()
                    ) / len(selected)
                    candidates[key] = {
                        "xyz": result.world_xyz,
                        "selected": selected,
                        "rms": result.reprojection_rms_px,
                        "signal": signal,
                    }
                except (ValueError, np.linalg.LinAlgError):
                    continue
        ranked = sorted(
            candidates.values(), key=lambda c: (-len(c["selected"]), c["rms"])
        )
        # Multiple seeds for one spatial point must not count as competing objects.
        unique = []
        for candidate in ranked:
            if all(
                np.linalg.norm(candidate["xyz"] - old["xyz"]) > 0.005 for old in unique
            ):
                unique.append(candidate)
        if not unique:
            return {
                "valid": False,
                "reason": "no_multicamera_point",
                "orientation_valid": False,
            }
        best_count = len(unique[0]["selected"])
        viable = [c for c in unique if len(c["selected"]) == best_count]
        fresh_history = (
            self._previous is not None
            and captured_at is not None
            and self._previous_time is not None
            and 0 < captured_at - self._previous_time <= 0.25
        )
        if self.point_count == 1:
            if fresh_history:
                viable.sort(key=lambda c: np.linalg.norm(c["xyz"] - self._previous))
            else:
                viable.sort(key=lambda c: -c["signal"])
                # Different camera subsets of the same image blob are not two
                # separate targets. Ambiguity concerns disjoint image evidence.
                rivals = [
                    c
                    for c in viable[1:]
                    if not any(
                        c["selected"].get(name) == index
                        for name, index in viable[0]["selected"].items()
                    )
                ]
                if rivals and viable[0]["signal"] < 1.8 * max(
                    c["signal"] for c in rivals
                ):
                    return {
                        "valid": False,
                        "reason": "ambiguous_bright_points",
                        "orientation_valid": False,
                    }
            chosen = [viable[0]]
        else:
            pairs = []
            for a, b in combinations(unique, 2):
                shared = set(a["selected"]) & set(b["selected"])
                if (
                    len(shared) >= self.min_cameras
                    and all(
                        a["selected"][name] != b["selected"][name] for name in shared
                    )
                    and 0.015 <= np.linalg.norm(a["xyz"] - b["xyz"]) <= 0.15
                ):
                    pairs.append((a, b))
            if not pairs:
                return {
                    "valid": False,
                    "reason": "two_distinct_leds_not_resolved",
                    "orientation_valid": False,
                }
            pairs.sort(
                key=lambda pair: (
                    -len(set(pair[0]["selected"]) & set(pair[1]["selected"])),
                    sum(c["rms"] for c in pair),
                )
            )
            chosen = list(pairs[0])
        xyz = np.mean([c["xyz"] for c in chosen], axis=0)
        if fresh_history:
            distance = float(np.linalg.norm(xyz - self._previous))
            if distance > 0.04 + 3.0 * (captured_at - self._previous_time):
                return {
                    "valid": False,
                    "reason": "point_jump",
                    "orientation_valid": False,
                }
        self._previous, self._previous_time = xyz.copy(), captured_at
        selected_ids = sorted(set.intersection(*(set(c["selected"]) for c in chosen)))
        return {
            "valid": True,
            "reason": None,
            "position_rig_m": xyz.tolist(),
            "orientation_valid": False,
            "point_count": self.point_count,
            "camera_ids": selected_ids,
            "visible_cameras": len(selected_ids),
            "reprojection_rms_px": max(c["rms"] for c in chosen),
            "points_rig_m": [c["xyz"].tolist() for c in chosen],
        }

    def estimate_all(self, frames, calibration):
        started = time.perf_counter()
        with self._pool_lock:
            if self._pool is None:
                raise RuntimeError("point tracker is closed")
            jobs = {
                name: self._pool.submit(self.detector.detect, packet.frame)
                for name, packet in frames.items()
            }
        blobs = {name: job.result() for name, job in jobs.items()}
        cycles = {packet.capture_cycle_id for packet in frames.values()}
        timestamps = [packet.timestamp_monotonic_s for packet in frames.values()]
        if len(cycles) != 1 or (
            timestamps and max(timestamps) - min(timestamps) > 0.01
        ):
            result = {
                "valid": False,
                "reason": "unsynchronized_frames",
                "orientation_valid": False,
            }
        else:
            result = self.triangulate_blobs(
                blobs, calibration, captured_at=max(timestamps, default=0)
            )
        self.last_result = result
        used = set(result.get("camera_ids", []))
        estimates, observations = [], {}
        for name in frames:
            valid = result["valid"] and name in used
            transform = np.eye(4) if valid else None
            if valid:
                transform[:3, 3] = result["position_rig_m"]
            estimates.append(
                CameraPoseEstimate(
                    camera_id=name,
                    valid=valid,
                    T_rig_from_target=transform,
                    reprojection_error_px=result.get("reprojection_rms_px"),
                    weight=1.0 if valid else 0.0,
                    reason=None if valid else result.get("reason", "point_not_matched"),
                    tracker_state="POINT_TRACKING" if valid else "LOST",
                    detected_points=len(blobs[name]),
                    tracked_points=self.point_count if valid else 0,
                    detection_ms=(time.perf_counter() - started)
                    * 1000
                    / max(1, len(frames)),
                )
            )
            observations[name] = {
                "blobs": [vars(blob) for blob in blobs[name]],
                "blob_count": len(blobs[name]),
                "orientation_valid": False,
                "position_only": True,
                "reason": result.get("reason"),
            }
        return estimates, observations
