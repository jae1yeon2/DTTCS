from __future__ import annotations

import csv
import json
import queue
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class CameraSetRecorder:
    """Write synchronized four-camera sets without blocking capture/vision."""

    def __init__(
        self,
        directory: Path,
        camera_order: list[str],
        *,
        fps: float = 15.0,
        codec: str = "MJPG",
        queue_size: int = 6,
        minimum_free_gb: float = 5.0,
    ):
        self.directory = directory
        self.camera_order = list(camera_order)
        self.default_fps = float(fps)
        self.codec = str(codec)[:4].ljust(4)
        self.queue_size = max(1, int(queue_size))
        self.minimum_free_bytes = max(0, int(float(minimum_free_gb) * (1024 ** 3)))
        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple[int, float, dict[str, np.ndarray]]] = queue.Queue(maxsize=self.queue_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._writers: dict[str, cv2.VideoWriter] = {}
        self._encode_pool: ThreadPoolExecutor | None = None
        self._timestamps_handle = None
        self._timestamps_writer = None
        self.session_directory: Path | None = None
        self.files: dict[str, Path] = {}
        self.target_fps = self.default_fps
        self.started_at: datetime | None = None
        self.stopped_at: datetime | None = None
        self.written_sets = 0
        self.dropped_queue_sets = 0
        self.skipped_rate_sets = 0
        self.last_cycle_id = 0
        self.error: str | None = None
        self._last_enqueued_timestamp = 0.0
        self.experiment: dict = {}

    def _storage_status(self) -> dict:
        self.directory.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(self.directory)
        return {
            "total_bytes": int(usage.total),
            "used_bytes": int(usage.used),
            "free_bytes": int(usage.free),
            "minimum_free_bytes": self.minimum_free_bytes,
            "guard_ok": usage.free >= self.minimum_free_bytes,
        }

    @property
    def recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self, frame_set: dict, fps: float | None = None, *, experiment: dict | None = None) -> Path:
        with self._lock:
            if self.recording and self.session_directory is not None:
                return self.session_directory
            missing = [camera_id for camera_id in self.camera_order if camera_id not in frame_set]
            if missing:
                raise RuntimeError(f"camera frame missing: {', '.join(missing)}")
            storage = self._storage_status()
            if not storage["guard_ok"]:
                required_gb = self.minimum_free_bytes / (1024 ** 3)
                available_gb = storage["free_bytes"] / (1024 ** 3)
                raise RuntimeError(
                    f"recording storage guard: {available_gb:.2f} GiB free, {required_gb:.2f} GiB required"
                )
            self.target_fps = max(1.0, float(self.default_fps if fps is None else fps))
            self.experiment = dict(experiment or {})
            self.started_at = datetime.now().astimezone()
            self.stopped_at = None
            self.session_directory = self.directory / self.started_at.strftime("camera_%Y%m%d_%H%M%S_%f")
            self.session_directory.mkdir(parents=True, exist_ok=False)
            self.files = {}
            self._writers = {}
            self.written_sets = self.dropped_queue_sets = self.skipped_rate_sets = 0
            self.last_cycle_id = 0
            self.error = None
            self._last_enqueued_timestamp = 0.0
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    break
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            try:
                for camera_id in self.camera_order:
                    frame = frame_set[camera_id].frame
                    height, width = frame.shape[:2]
                    path = self.session_directory / f"{camera_id}.avi"
                    writer = cv2.VideoWriter(str(path), fourcc, self.target_fps, (width, height), frame.ndim == 3)
                    if not writer.isOpened():
                        raise RuntimeError(f"cannot open video writer: {path}")
                    self.files[camera_id] = path
                    self._writers[camera_id] = writer
                timestamps_path = self.session_directory / "timestamps.csv"
                self._timestamps_handle = timestamps_path.open("w", newline="", encoding="utf-8")
                self._timestamps_writer = csv.writer(self._timestamps_handle)
                self._timestamps_writer.writerow(["record_index", "capture_cycle_id", "timestamp_unix_s"])
            except Exception:
                self._release_files()
                raise
            self._stop.clear()
            self._encode_pool = ThreadPoolExecutor(max_workers=len(self.camera_order), thread_name_prefix="camera-encode")
            self._thread = threading.Thread(target=self._writer_loop, name="camera-video-writer", daemon=True)
            self._thread.start()
            self._write_manifest(final=False)
            return self.session_directory

    def append(self, frame_set: dict) -> None:
        if not self.recording or len(frame_set) != len(self.camera_order):
            return
        packet = frame_set[self.camera_order[0]]
        timestamp = float(packet.timestamp_unix_s)
        if self._last_enqueued_timestamp and timestamp - self._last_enqueued_timestamp < (1.0 / self.target_fps) * 0.96:
            self.skipped_rate_sets += 1
            return
        frames = {camera_id: np.ascontiguousarray(frame_set[camera_id].frame.copy()) for camera_id in self.camera_order}
        item = (int(packet.capture_cycle_id), timestamp, frames)
        try:
            self._queue.put_nowait(item)
            self._last_enqueued_timestamp = timestamp
        except queue.Full:
            self.dropped_queue_sets += 1

    def _writer_loop(self) -> None:
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    cycle_id, timestamp, frames = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    # Four independent MJPG encoders run concurrently. The old
                    # serial loop encoded 4 x 1280x800 and saturated at ~20 FPS
                    # when the user requested 45 FPS.
                    futures = [
                        self._encode_pool.submit(self._writers[camera_id].write, frames[camera_id])
                        for camera_id in self.camera_order
                    ]
                    for future in futures:
                        future.result()
                    self.written_sets += 1
                    self.last_cycle_id = cycle_id
                    self._timestamps_writer.writerow([self.written_sets, cycle_id, f"{timestamp:.9f}"])
                    if self.written_sets % 30 == 0:
                        self._timestamps_handle.flush()
                finally:
                    self._queue.task_done()
        except Exception as exc:
            self.error = str(exc)
            self._stop.set()

    def stop(self) -> Path | None:
        thread = self._thread
        # Runtime shutdown calls stop() defensively. Once an explicit web stop
        # has finalized the session, a second call must not rewrite stopped_at
        # or the manifest with the later service-shutdown timestamp.
        if thread is None:
            return self.session_directory
        self._stop.set()
        if thread:
            thread.join()
        with self._lock:
            self.stopped_at = datetime.now().astimezone()
            if self._encode_pool is not None:
                self._encode_pool.shutdown(wait=True, cancel_futures=False)
            self._encode_pool = None
            self._release_files()
            self._thread = None
            self._write_manifest(final=True)
            return self.session_directory

    def _release_files(self) -> None:
        for writer in self._writers.values():
            writer.release()
        self._writers = {}
        if self._timestamps_handle is not None:
            self._timestamps_handle.flush()
            self._timestamps_handle.close()
        self._timestamps_handle = None
        self._timestamps_writer = None

    def _write_manifest(self, *, final: bool) -> None:
        if self.session_directory is None:
            return
        manifest = {
            "state": "stopped" if final else "recording",
            "started_at": None if self.started_at is None else self.started_at.isoformat(),
            "stopped_at": None if self.stopped_at is None else self.stopped_at.isoformat(),
            "target_fps": self.target_fps,
            "codec": self.codec,
            "camera_order": self.camera_order,
            "written_synchronized_sets": self.written_sets,
            "written_frames_total": self.written_sets * len(self.camera_order),
            "dropped_queue_sets": self.dropped_queue_sets,
            "skipped_rate_sets": self.skipped_rate_sets,
            "last_capture_cycle_id": self.last_cycle_id,
            "files": {camera_id: str(path) for camera_id, path in self.files.items()},
            "timestamps_file": str(self.session_directory / "timestamps.csv"),
            "error": self.error,
            "experiment": dict(self.experiment),
            "storage": self._storage_status(),
        }
        temporary = self.session_directory / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.session_directory / "manifest.json")

    def status(self) -> dict:
        elapsed = 0.0
        if self.started_at:
            endpoint = datetime.now().astimezone() if self.recording else self.stopped_at or self.started_at
            elapsed = max(0.0, (endpoint - self.started_at).total_seconds())
        return {
            "recording": self.recording,
            "elapsed_s": round(elapsed, 2),
            "target_fps": self.target_fps,
            "actual_fps": round(self.written_sets / elapsed, 2) if elapsed > 0 else 0.0,
            "written_synchronized_sets": self.written_sets,
            "written_frames_total": self.written_sets * len(self.camera_order),
            "queue_depth": self._queue.qsize(),
            "queue_capacity": self.queue_size,
            "encoding_workers": len(self.camera_order),
            "dropped_queue_sets": self.dropped_queue_sets,
            "skipped_rate_sets": self.skipped_rate_sets,
            "session_directory": None if self.session_directory is None else str(self.session_directory),
            "files": {camera_id: str(path) for camera_id, path in self.files.items()},
            "timestamps_file": None if self.session_directory is None else str(self.session_directory / "timestamps.csv"),
            "manifest_file": None if self.session_directory is None else str(self.session_directory / "manifest.json"),
            "error": self.error,
            "experiment": dict(self.experiment),
            "storage": self._storage_status(),
        }
