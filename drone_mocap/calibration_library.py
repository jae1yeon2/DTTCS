"""Saved calibration selection and reversible world-candidate housekeeping.

Requires: configured stores and already saved files. Produces: metadata or an
explicit operator-requested selection. Must not require: cameras or aircraft.
No directory scan belongs to the per-frame processing/status path.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import hashlib
import shutil
import uuid

import numpy as np
import yaml

from .calibration import CalibrationStore


class CalibrationLibrary:
    def __init__(self, active: Path, candidates: Path, camera_order: list[str]):
        self.active, self.candidates = Path(active), Path(candidates)
        self.camera_order = camera_order
        self.saved = self.active.parent / "saved_calibrations"

    def paths(self) -> dict[str, Path]:
        paths = {"active": self.active}
        for prefix, directory in (("candidate", self.candidates), ("saved", self.saved)):
            for path in sorted(directory.glob("*.yaml"), reverse=True):
                if path.is_file() and not path.is_symlink():
                    paths[f"{prefix}:{path.name}"] = path
        return paths

    def read(self, identifier: str) -> tuple[Path, dict]:
        path = self.paths().get(identifier)
        if path is None:
            raise ValueError("saved calibration was not found; refresh the list")
        data = CalibrationStore(path).load()
        if not data.get("calibrated"):
            raise ValueError("calibration is not solved")
        cameras = data.get("cameras", {})
        if not isinstance(cameras, dict) or set(cameras) != set(self.camera_order):
            raise ValueError("saved calibration camera IDs do not match this array")
        for camera in cameras.values():
            if not isinstance(camera, dict):
                raise ValueError("saved camera calibration must be a mapping")
            for field, shape in (("K", (3, 3)), ("T_cam_from_rig", (4, 4))):
                value = np.asarray(camera.get(field), dtype=float)
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"saved calibration {field} is incomplete")
            distortion = np.asarray(camera.get("distortion"), dtype=float)
            if distortion.size not in {4, 5, 8, 12, 14} or not np.isfinite(distortion).all():
                raise ValueError("saved calibration distortion is incomplete")
        if not isinstance(data.get("quality", {}), dict):
            raise ValueError("saved calibration quality must be a mapping")
        world = data.get("world", {})
        if not isinstance(world, dict):
            raise ValueError("saved world calibration must be a mapping")
        if world.get("is_set"):
            transform = np.asarray(world.get("T_rig_from_world"), dtype=float)
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                raise ValueError("saved world transform is incomplete")
        return path, data

    def listing(self) -> dict:
        entries = []
        for identifier, path in self.paths().items():
            if not path.is_file():
                continue
            item = dict(id=identifier, filename=path.name, active=identifier == "active")
            try:
                _, data = self.read(identifier)
                quality = data.get("quality", {})
                item.update(calibration_date=data.get("calibration_date"),
                            world_set=bool(data.get("world", {}).get("is_set")),
                            camera_count=len(data["cameras"]), grade=quality.get("grade", "—"),
                            load_allowed=identifier == "active" or quality.get("apply_allowed") is True,
                            modified_at=datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat())
                if not item["load_allowed"]:
                    item["error"] = "저장된 품질 검증을 통과하지 않은 파일입니다."
            except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
                item.update(load_allowed=False, error=str(exc))
            entries.append(item)
        return {"entries": entries, "active_id": "active"}

    def preserve_active(self) -> None:
        """Keep the previous active world/calibration before explicit replacement."""
        if self.active.is_file():
            raw = self.active.read_bytes()
            self.saved.mkdir(parents=True, exist_ok=True)
            target = self.saved / f"calibration_{hashlib.sha256(raw).hexdigest()[:16]}.yaml"
            if not target.exists():
                target.write_bytes(raw)


def retain_active_world(manifest_path: Path, image_root: Path, calibration: dict) -> dict:
    """Read -> validate -> archive -> persist. Never changes the active transform.

    Requires: active world ID matches the manifest and its saved transform.
    Produces: one selectable candidate and a reversible archive of other files.
    Must not require: a new camera sample or resetting the world coordinate frame.
    """
    world = calibration.get("world", {})
    active_id = world.get("source_candidate_id")
    if not world.get("is_set") or not active_id:
        raise RuntimeError("an applied world candidate is required before cleanup")
    manifest = CalibrationStore(manifest_path).load()
    matches = [c for c in manifest.get("candidates", []) if c.get("candidate_id") == active_id]
    if len(matches) != 1:
        raise RuntimeError("active world candidate is missing or ambiguous")
    active = matches[0]
    if not np.allclose(active["T_rig_from_world"], world["T_rig_from_world"], atol=1e-10, rtol=0):
        raise RuntimeError("active world transform does not match its saved candidate")
    root = image_root.resolve()
    keep = Path(active["image_directory"]).resolve()
    if not keep.is_relative_to(root) or keep == root or not keep.is_dir():
        raise RuntimeError("active world images are not inside the configured image directory")
    # Only known direct descendants are moved; never follow symlinks outside root.
    targets = []
    for child in root.iterdir():
        if child.is_symlink() or not child.resolve().is_relative_to(root):
            raise RuntimeError("unexpected world image symlink; cleanup was not started")
        if keep.is_relative_to(child.resolve()):
            targets.extend(p for p in child.iterdir() if p.resolve() != keep)
        else:
            targets.append(child)
    for path in targets:
        if path.is_symlink() or not path.resolve().is_relative_to(root) or keep.is_relative_to(path.resolve()):
            raise RuntimeError("world cleanup target is outside the intended directory")
    archive = root.parent / "world_origin_archive" / (
        datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
    archive.mkdir(parents=True)
    shutil.copy2(manifest_path, archive / "manifest_before.yaml")
    moved = []
    try:
        for path in targets:
            destination = archive / "images" / path.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(destination))
            moved.append((path, destination))
        CalibrationStore(manifest_path).save({**manifest, "candidates": [active]})
    except Exception:
        for source, destination in reversed(moved):
            source.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(destination), str(source))
        raise
    return {"kept_candidate_id": active_id, "candidate_count": 1,
            "removed_candidate_count": len(manifest.get("candidates", [])) - 1,
            "archived_paths": len(moved), "archive": str(archive)}
