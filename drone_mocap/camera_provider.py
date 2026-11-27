from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class FramePacket:
    camera_id: str
    frame: np.ndarray
    frame_id: int
    capture_cycle_id: int
    timestamp_monotonic_s: float
    timestamp_unix_s: float


@dataclass
class CameraStatus:
    camera_id: str
    connected: bool = False
    frame_id: int = 0
    capture_cycle_id: int = 0
    timestamp_unix_s: float = 0.0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    dropped_frames: int = 0
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


class CameraProvider(ABC):
    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def get_latest_frame(self, camera_id: str) -> Optional[FramePacket]: ...

    @abstractmethod
    def get_latest_frame_set(self) -> dict[str, FramePacket]: ...

    @abstractmethod
    def get_status(self) -> dict: ...

    @abstractmethod
    def get_camera_count(self) -> int: ...
