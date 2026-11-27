from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


class ActiveMarkerConfigError(ValueError):
    """Raised when the physical Active Marker model is not flight-usable."""


@dataclass(frozen=True)
class ActiveMarkerModel:
    names: tuple[str, ...]
    points_body_m: np.ndarray
    coordinate_source: str

    @classmethod
    def load_verified(cls, path: str | Path) -> "ActiveMarkerModel":
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        marker = document.get("marker", {})
        if not marker.get("coordinates_verified"):
            raise ActiveMarkerConfigError("active-marker optical-center coordinates are not verified")
        source = marker.get("coordinate_source")
        if not source:
            raise ActiveMarkerConfigError("coordinate_source is required")
        leds = marker.get("leds", {})
        names = ("front", "right", "back", "left")
        if any(leds.get(name) is None for name in names):
            raise ActiveMarkerConfigError("all four LED optical centers are required")
        points = np.asarray([leds[name] for name in names], dtype=np.float64)
        if points.shape != (4, 3) or not np.isfinite(points).all():
            raise ActiveMarkerConfigError("LED coordinates must be four finite XYZ points in metres")
        centered = points - points.mean(axis=0)
        if np.linalg.matrix_rank(centered) < 2:
            raise ActiveMarkerConfigError("at least three LED points must be non-collinear")
        return cls(names, points, str(source))
