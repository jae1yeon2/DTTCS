from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class PositionVelocityController:
    kp: np.ndarray
    kd: np.ndarray
    max_speed_mps: float

    @classmethod
    def from_values(cls, kp: Sequence[float], kd: Sequence[float], max_speed_mps: float) -> "PositionVelocityController":
        return cls(np.asarray(kp, dtype=float), np.asarray(kd, dtype=float), max_speed_mps)

    def step(self, target_xyz: Sequence[float], position_xyz: Sequence[float], velocity_xyz: Sequence[float]) -> np.ndarray:
        error = np.asarray(target_xyz, dtype=float) - np.asarray(position_xyz, dtype=float)
        command = self.kp * error - self.kd * np.asarray(velocity_xyz, dtype=float)
        speed = float(np.linalg.norm(command))
        if speed > self.max_speed_mps:
            command *= self.max_speed_mps / speed
        return command
