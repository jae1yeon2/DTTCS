from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class CamArrayLayout:
    """B0267 full-splice layout: one 5120x800 frame containing four views."""

    sensor_width: int = 1280
    sensor_height: int = 800
    camera_count: int = 4

    @property
    def aggregate_width(self) -> int:
        return self.sensor_width * self.camera_count

    def split(self, aggregate: np.ndarray) -> Tuple[np.ndarray, ...]:
        if aggregate.ndim not in (2, 3):
            raise ValueError(f"expected mono/color image, got shape {aggregate.shape}")
        height, width = aggregate.shape[:2]
        if (height, width) != (self.sensor_height, self.aggregate_width):
            raise ValueError(
                f"expected {self.aggregate_width}x{self.sensor_height} aggregate frame, "
                f"got {width}x{height}"
            )
        # NumPy slices are zero-copy views. The capture provider replaces the
        # complete aggregate object per cycle, so any consumer holding a view
        # also keeps that cycle's backing buffer alive safely.
        return tuple(
            aggregate[:, index * self.sensor_width : (index + 1) * self.sensor_width]
            for index in range(self.camera_count)
        )
