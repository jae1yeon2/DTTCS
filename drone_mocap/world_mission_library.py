"""Saved mission data only: no process, authorization or device operations."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .world_missions import plan_nodes, xyz

LIBRARY_SCHEMA = "drone-mocap.saved-world-mission.v1"
MAX_POINTS = 20


def point_number(point):
    match = re.fullmatch(r"P([1-9][0-9]*)", str(point.get("id", "")))
    if not match:
        raise ValueError("point id must be P followed by its capture number")
    return int(match.group(1))


def validate_saved(document, calibration_sha256):
    """Pure read/validate, before any active draft is replaced."""
    if document.get("schema") != LIBRARY_SCHEMA:
        raise ValueError("unsupported saved mission")
    if document.get("calibration_sha256") != calibration_sha256:
        raise ValueError("saved route uses a different calibration/world origin")
    points = document.get("points", [])
    if not isinstance(points, list) or len(points) > MAX_POINTS:
        raise ValueError("at most 20 saved coordinates are supported")
    ids = []
    for point in points:
        point_number(point)
        xyz(point.get("world_xyz_m"))
        if point.get("calibration_sha256") != calibration_sha256:
            raise ValueError("saved point calibration does not match")
        ids.append(point["id"])
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate saved coordinate ids")
    plan_nodes(document["request"], points)
    return document


def library_paths(root):
    root = Path(root)
    paths = {}
    for prefix, folder in [("example", root / "local/mission_library"), ("saved", root / "artifacts/world_missions/library")]:
        for path in sorted(folder.glob("*.json")):
            paths[f"{prefix}:{path.stem}"] = path
    return paths


def list_saved(root):
    items = []
    for key, path in library_paths(root).items():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            if doc.get("schema") != LIBRARY_SCHEMA:
                continue
            items.append({"id": key, "name": doc["name"], "mode": doc["request"]["mode"], "point_count": len(doc["points"]), "provenance": doc.get("provenance"), "calibration_sha256": doc.get("calibration_sha256")})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return items
