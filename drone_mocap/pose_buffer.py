from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoseSample:
    timestamp_s: float
    position_m: np.ndarray
    quaternion_xyzw: np.ndarray
    valid: bool = True

    def __post_init__(self) -> None:
        position = np.asarray(self.position_m, dtype=np.float64)
        quaternion = np.asarray(self.quaternion_xyzw, dtype=np.float64)
        if position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(position).all() or not np.isfinite(quaternion).all():
            raise ValueError("pose position/quaternion must be finite 3D/4D vectors")
        norm = float(np.linalg.norm(quaternion))
        if norm < 1e-9:
            raise ValueError("pose quaternion must be nonzero")
        object.__setattr__(self, "position_m", position)
        object.__setattr__(self, "quaternion_xyzw", quaternion / norm)


class PoseBuffer:
    """Thread-safe timestamped pose ring buffer for mocap/radio decoupling."""

    def __init__(self, capacity: int = 256):
        if capacity < 2:
            raise ValueError("capacity must be at least two")
        self._samples: deque[PoseSample] = deque(maxlen=int(capacity))
        self._lock = threading.Lock()

    def append(self, sample: PoseSample) -> None:
        with self._lock:
            if self._samples and sample.timestamp_s <= self._samples[-1].timestamp_s:
                raise ValueError("pose timestamps must be strictly increasing")
            self._samples.append(sample)

    def latest(self, now_s: float, max_age_s: float) -> PoseSample | None:
        with self._lock:
            if not self._samples:
                return None
            sample = self._samples[-1]
        if not sample.valid or now_s - sample.timestamp_s > max_age_s or now_s < sample.timestamp_s:
            return None
        return sample

    def snapshot(self) -> tuple[PoseSample, ...]:
        with self._lock:
            return tuple(self._samples)


class PoseRateLimiter:
    def __init__(self, rate_hz: float):
        if rate_hz <= 0:
            raise ValueError("rate_hz must be positive")
        self.period_s = 1.0 / float(rate_hz)
        self.last_sent_s: float | None = None

    def admit(self, timestamp_s: float) -> bool:
        if self.last_sent_s is not None and timestamp_s - self.last_sent_s < self.period_s:
            return False
        self.last_sent_s = float(timestamp_s)
        return True
