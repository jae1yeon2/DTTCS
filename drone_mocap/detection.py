from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass(frozen=True)
class IRBlob:
    x_px: float
    y_px: float
    area_px: float
    intensity: float


class IRBlobDetector:
    """Deterministic bright-blob detector for active IR markers.

    Identity association is deliberately not inferred here. The final system
    must provide temporal marker codes or a validated rigid-constellation
    association stage before triangulation/control is allowed.
    """

    def __init__(
        self,
        threshold: int = 230,
        min_area_px: int = 3,
        max_area_px: int = 600,
        relative_threshold: int = 32,
        relative_min_intensity: int = 96,
        local_window: int = 5,
        max_aspect_ratio: float = 3.0,
    ):
        self.threshold = threshold
        self.min_area_px = min_area_px
        self.max_area_px = max_area_px
        self.relative_threshold = max(0, int(relative_threshold))
        self.relative_min_intensity = max(0, int(relative_min_intensity))
        self.local_window = max(3, int(local_window) | 1)
        self.max_aspect_ratio = float(max_aspect_ratio)

    def detect(self, frame: np.ndarray) -> List[IRBlob]:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        absolute_mask = gray >= self.threshold
        if self.relative_threshold:
            local_minimum = cv2.erode(
                gray,
                cv2.getStructuringElement(cv2.MORPH_RECT, (self.local_window, self.local_window)),
            )
            local_contrast = cv2.subtract(gray, local_minimum)
            relative_mask = (local_contrast >= self.relative_threshold) & (gray >= self.relative_min_intensity)
            mask = np.where(absolute_mask | relative_mask, 255, 0).astype(np.uint8)
        else:
            local_minimum = np.zeros_like(gray)
            mask = np.where(absolute_mask, 255, 0).astype(np.uint8)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs: List[IRBlob] = []
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if not self.min_area_px <= area <= self.max_area_px:
                continue
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            if max(width, height) / max(1, min(width, height)) > self.max_aspect_ratio:
                continue
            x0 = int(stats[label, cv2.CC_STAT_LEFT])
            y0 = int(stats[label, cv2.CC_STAT_TOP])
            component = labels[y0:y0 + height, x0:x0 + width] == label
            signal = cv2.subtract(
                gray[y0:y0 + height, x0:x0 + width],
                local_minimum[y0:y0 + height, x0:x0 + width],
            ).astype(np.float64)
            weights = np.where(component, np.maximum(signal, 1.0), 0.0)
            total = float(weights.sum())
            if total > 0:
                yy, xx = np.indices(weights.shape)
                x = x0 + float((xx * weights).sum() / total)
                y = y0 + float((yy * weights).sum() / total)
            else:
                x, y = centroids[label]
            peak = float(gray[y0:y0 + height, x0:x0 + width][component].max())
            blobs.append(IRBlob(float(x), float(y), float(area), peak))
        return sorted(blobs, key=lambda blob: (-blob.intensity, -blob.area_px, blob.x_px, blob.y_px))
