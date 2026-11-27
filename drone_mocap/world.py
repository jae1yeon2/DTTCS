from __future__ import annotations

import cv2
import numpy as np

from .calibration import invert_transform


class WorldFrame:
    """Explicit transform convention for the checkerboard-defined world frame."""

    @staticmethod
    def is_set(calibration: dict) -> bool:
        return bool(calibration.get("world", {}).get("is_set")) and calibration["world"].get("T_rig_from_world") is not None

    @staticmethod
    def set_from_target_in_rig(
        calibration: dict,
        T_rig_from_target: np.ndarray,
        target_signature: dict | None = None,
    ) -> dict:
        calibration.setdefault("world", {})
        calibration["world"].update(
            {
                "is_set": True,
                "convention": "selected board center at capture; X/Y follow board; +Z follows board pose",
                "target": target_signature or {"type": "checkerboard"},
                "T_rig_from_world": np.asarray(T_rig_from_target).tolist(),
            }
        )
        kind=(target_signature or {}).get('type')
        if kind in {'active_marker','single_blob'}:
            calibration['world']['convention']='origin at LED center; axes from stationary marker body' if kind=='active_marker' else 'origin at tracked LED; previous world axes retained'
        T_world_from_rig = invert_transform(np.asarray(T_rig_from_target, dtype=np.float64))
        for item in calibration["cameras"].values():
            if item.get("T_cam_from_rig") is None:
                item["T_world_from_cam"] = None
                continue
            T_cam_from_rig = np.asarray(item["T_cam_from_rig"], dtype=np.float64)
            T_rig_from_cam = invert_transform(T_cam_from_rig)
            item["T_world_from_cam"] = (T_world_from_rig @ T_rig_from_cam).tolist()
        return calibration

    @staticmethod
    def target_in_world(calibration: dict, T_rig_from_target: np.ndarray) -> np.ndarray:
        if not WorldFrame.is_set(calibration):
            raise RuntimeError("world origin is not set")
        T_rig_from_world = np.asarray(calibration["world"]["T_rig_from_world"], dtype=np.float64)
        return invert_transform(T_rig_from_world) @ T_rig_from_target

    @staticmethod
    def camera_views(calibration: dict) -> list[dict]:
        """Return display frusta in meters from the same world frame as tracking."""
        if not WorldFrame.is_set(calibration):
            return []
        width, height = calibration.get("image_width", 0), calibration.get("image_height", 0)
        if not width or not height:
            return []
        corners = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                           dtype=np.float64).reshape(-1, 1, 2)
        world_from_rig = invert_transform(np.asarray(calibration["world"]["T_rig_from_world"]))
        views = []
        for camera_id, camera in calibration.get("cameras", {}).items():
            try:
                cam_from_rig = np.asarray(camera["T_cam_from_rig"], dtype=np.float64)
                world_from_cam = world_from_rig @ invert_transform(cam_from_rig)
                rays_xy = cv2.undistortPoints(corners, np.asarray(camera["K"], dtype=np.float64),
                                             np.asarray(camera["distortion"], dtype=np.float64)).reshape(4, 2)
                rays = np.column_stack([rays_xy, np.ones(4)])
                center = world_from_cam[:3, 3]
                # End each wireframe at roughly the distance to the world origin.
                depth = max(0.25, float(np.dot(-center, world_from_cam[:3, 2])))
                far = depth * rays @ world_from_cam[:3, :3].T + center
                aim = center + depth * world_from_cam[:3, 2]
                if not np.isfinite(np.concatenate((center, far.ravel(), aim))).all():
                    continue
            except (KeyError, TypeError, ValueError, IndexError, cv2.error):
                continue
            views.append({"id": camera_id, "center_m": center.tolist(),
                          "image_plane_m": far.tolist(), "axis_end_m": aim.tolist()})
        return views
