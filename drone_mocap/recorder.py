from __future__ import annotations

import csv
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from threading import Lock

from .tracking import TrackingPose


class TrajectoryRecorder:
    header = ["timestamp", "x", "y", "z", "roll", "pitch", "yaw", "visible_cameras", "valid",
              "orientation_valid", "frame_id", "frame_name", "capture_monotonic_s"]

    def __init__(self, directory: Path, queue_size: int = 512, flush_interval_seconds: float = 1.0):
        self.directory = directory
        self._lock = Lock()
        self._handle = None
        self._writer = None
        self.path: Path | None = None
        self.started_at: datetime | None = None
        self.points = 0
        self.dropped = 0
        self._queue: queue.Queue[TrackingPose] = queue.Queue(maxsize=max(1, int(queue_size)))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._flush_interval_seconds = max(0.1, float(flush_interval_seconds))

    @property
    def recording(self) -> bool:
        return self._handle is not None

    def start(self, session_id: str | None = None) -> Path:
        with self._lock:
            if self._handle is not None:
                return self.path
            self.directory.mkdir(parents=True, exist_ok=True)
            self.started_at = datetime.now().astimezone()
            safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", (session_id or "").strip()).strip("-_")[:80]
            filename = f"trajectory_{safe_id}.csv" if safe_id else self.started_at.strftime("trajectory_%Y%m%d_%H%M%S.csv")
            self.path = self.directory / filename
            if self.path.exists():
                self.path = self.directory / f"{self.path.stem}_{self.started_at.strftime('%H%M%S')}.csv"
            self._handle = self.path.open("w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._handle)
            self._writer.writerow(self.header)
            self._handle.flush()
            self.points = 0
            self.dropped = 0
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._writer_loop, name="trajectory-writer", daemon=True)
            self._thread.start()
            return self.path

    def append(self, pose: TrackingPose) -> None:
        with self._lock:
            active = self._writer is not None
        if not active:
            return
        try:
            self._queue.put_nowait(pose)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            self.dropped += 1
            try:
                self._queue.put_nowait(pose)
            except queue.Full:
                return

    def _writer_loop(self) -> None:
        last_flush = time.monotonic()
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                pose = self._queue.get(timeout=0.1)
            except queue.Empty:
                pose = None
            if pose is not None:
                with self._lock:
                    if self._writer is not None:
                        self._writer.writerow(
                            [pose.timestamp_unix_s, pose.x, pose.y, pose.z,
                             pose.roll if pose.orientation_valid else None,
                             pose.pitch if pose.orientation_valid else None,
                             pose.yaw if pose.orientation_valid else None,
                             pose.visible_cameras, int(pose.valid), int(pose.orientation_valid),
                             pose.frame_id, pose.frame_name, pose.capture_monotonic_s]
                        )
                        self.points += 1
                self._queue.task_done()
            now = time.monotonic()
            if now - last_flush >= self._flush_interval_seconds:
                with self._lock:
                    if self._handle is not None:
                        self._handle.flush()
                last_flush = now

    def stop(self) -> Path | None:
        self._stop_event.set()
        if self._thread:
            self._thread.join()
        with self._lock:
            path = self.path
            if self._handle is not None:
                self._handle.flush()
                self._handle.close()
            self._handle = None
            self._writer = None
            self._thread = None
            return path

    def status(self) -> dict:
        elapsed = 0.0
        if self.recording and self.started_at:
            elapsed = (datetime.now().astimezone() - self.started_at).total_seconds()
        return {
            "recording": self.recording,
            "elapsed_s": elapsed,
            "points": self.points,
            "queue_depth": self._queue.qsize(),
            "dropped": self.dropped,
            "file": None if self.path is None else str(self.path),
        }
