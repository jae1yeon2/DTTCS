from __future__ import annotations

import json
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LatestPose:
    sequence: int
    capture_monotonic_s: float
    publish_monotonic_s: float
    position_m: np.ndarray
    quaternion_xyzw: np.ndarray
    valid: bool
    visible_cameras: int
    quality: dict

    def age_s(self, now_s: float | None = None) -> float:
        return max(0.0, (time.monotonic() if now_s is None else float(now_s)) - self.capture_monotonic_s)

    def to_dict(self, now_s: float | None = None) -> dict:
        return {
            "sequence": self.sequence,
            "capture_monotonic_s": self.capture_monotonic_s,
            "publish_monotonic_s": self.publish_monotonic_s,
            "age_s": self.age_s(now_s),
            "position_m": self.position_m.tolist(),
            "quaternion_xyzw": self.quaternion_xyzw.tolist(),
            "valid": self.valid,
            "visible_cameras": self.visible_cameras,
            "quality": dict(self.quality),
        }


class LatestPosePublisher:
    """Non-blocking loopback datagrams; stale poses are never queued by us."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8091):
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("pose IPC must remain loopback-only")
        self.address = (host, int(port))
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setblocking(False)
        self.sequence = 0
        self.sent = 0
        self.dropped = 0

    def publish(
        self,
        *,
        capture_monotonic_s: float,
        position_m,
        quaternion_xyzw,
        valid: bool,
        visible_cameras: int,
        quality: dict | None = None,
    ) -> None:
        self.sequence += 1
        payload = json.dumps(
            {
                "schema": 1,
                "sequence": self.sequence,
                "capture_monotonic_s": float(capture_monotonic_s),
                "publish_monotonic_s": time.monotonic(),
                "position_m": [float(value) for value in position_m],
                "quaternion_xyzw": [float(value) for value in quaternion_xyzw],
                "valid": bool(valid),
                "visible_cameras": int(visible_cameras),
                "quality": dict(quality or {}),
            },
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        try:
            self._socket.sendto(payload, self.address)
            self.sent += 1
        except (BlockingIOError, OSError):
            self.dropped += 1

    def close(self) -> None:
        self._socket.close()

    def status(self) -> dict:
        return {"address": f"{self.address[0]}:{self.address[1]}", "sent": self.sent, "dropped": self.dropped}


class LatestPoseReceiver:
    """Drain UDP bursts and expose only the newest validly decoded sample."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8091):
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("pose IPC must remain loopback-only")
        self.address = (host, int(port))
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8192)
        self._socket.bind(self.address)
        self._socket.settimeout(0.2)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: LatestPose | None = None
        self._latest_valid: LatestPose | None = None
        self.received = 0
        self.decode_errors = 0
        self.sequence_gaps = 0
        self._history: deque[tuple[float, bool]] = deque(maxlen=512)
        # Safety-only capture history. Localization still consumes latest(),
        # never a queued or replayed position. A slow monitor must not erase
        # intermediate valid camera captures needed for a bounded derivative.
        self._valid_motion_history: deque[tuple[float, np.ndarray]] = deque(maxlen=64)
        self._thread = threading.Thread(target=self._loop, name="latest-pose-ipc", daemon=True)
        self._thread.start()

    @staticmethod
    def _decode(raw: bytes) -> LatestPose:
        value = json.loads(raw.decode("utf-8"))
        if value.get("schema") != 1:
            raise ValueError("unsupported pose IPC schema")
        position = np.asarray(value["position_m"], dtype=np.float64)
        quaternion = np.asarray(value["quaternion_xyzw"], dtype=np.float64)
        if position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(position).all() or not np.isfinite(quaternion).all():
            raise ValueError("non-finite or malformed pose")
        norm = float(np.linalg.norm(quaternion))
        if norm < 1e-9:
            raise ValueError("zero quaternion")
        return LatestPose(
            int(value["sequence"]),
            float(value["capture_monotonic_s"]),
            float(value["publish_monotonic_s"]),
            position,
            quaternion / norm,
            bool(value["valid"]),
            int(value["visible_cameras"]),
            dict(value.get("quality") or {}),
        )

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                raw, _ = self._socket.recvfrom(8192)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                sample = self._decode(raw)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                self.decode_errors += 1
                continue
            with self._lock:
                if self._latest is not None and sample.sequence > self._latest.sequence + 1:
                    self.sequence_gaps += sample.sequence - self._latest.sequence - 1
                if self._latest is None or sample.sequence > self._latest.sequence:
                    self._latest = sample
                    if sample.valid and sample.visible_cameras >= 2:
                        self._latest_valid = sample
                        if (not self._valid_motion_history
                                or sample.capture_monotonic_s > self._valid_motion_history[-1][0]):
                            self._valid_motion_history.append(
                                (sample.capture_monotonic_s, sample.position_m.copy()))
                    self.received += 1
                    self._history.append((time.monotonic(), sample.valid))

    def latest(self) -> LatestPose | None:
        with self._lock:
            return self._latest

    def latest_valid(self) -> LatestPose | None:
        """Last distinct valid capture, retaining its original timestamp.

        Only the explicitly bounded in-flight monitor may use this for a
        transient invalid-frame decision; localization never retransmits it.
        """
        with self._lock:
            return self._latest_valid

    def motion_reference(self, captured_at_s: float, *, min_gap_s: float,
                         max_gap_s: float) -> tuple[float, np.ndarray] | None:
        """Return one older real capture for a bounded safety derivative.

        This is not a replacement current pose and must never be transmitted
        as localization or assigned a new capture timestamp.
        """
        if not 0 < min_gap_s <= max_gap_s:
            raise ValueError("invalid motion reference window")
        with self._lock:
            for captured, position in reversed(self._valid_motion_history):
                age = captured_at_s - captured
                if age < min_gap_s:
                    continue
                if age > max_gap_s:
                    break
                return captured, position.copy()
        return None

    def status(self) -> dict:
        sample = self.latest()
        now = time.monotonic()
        with self._lock:
            recent = [(timestamp, valid) for timestamp, valid in self._history if now - timestamp <= 3.0]
        rate_hz = 0.0
        if len(recent) > 1 and recent[-1][0] > recent[0][0]:
            rate_hz = (len(recent) - 1) / (recent[-1][0] - recent[0][0])
        valid_ratio = sum(valid for _, valid in recent) / len(recent) if recent else 0.0
        return {
            "address": f"{self.address[0]}:{self.address[1]}",
            "received": self.received,
            "decode_errors": self.decode_errors,
            "sequence_gaps": self.sequence_gaps,
            "recent_rate_hz": round(rate_hz, 3),
            "recent_valid_ratio": round(valid_ratio, 4),
            "latest": None if sample is None else sample.to_dict(),
        }

    def close(self) -> None:
        self._stop.set()
        self._socket.close()
        self._thread.join(timeout=1.0)
