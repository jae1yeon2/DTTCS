from __future__ import annotations

import csv
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable


SESSION_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")


class FlightExperimentRecorder:
    """Low-overhead, in-process logger for one physical flight experiment.

    Camera video and full-rate mocap coordinates are recorded by the camera
    worker.  This logger adds the slower Crazyflie telemetry, desired command,
    safety-gate state and operator events using the same session id.  It never
    sends a setpoint or changes an LED parameter.
    """

    header = [
        "timestamp_iso", "monotonic_s", "elapsed_s", "phase", "command",
        "desired_x_m", "desired_y_m", "desired_z_m", "desired_yaw_deg",
        "mocap_valid", "mocap_age_s", "mocap_x_m", "mocap_y_m", "mocap_z_m",
        "mocap_qx", "mocap_qy", "mocap_qz", "mocap_qw", "visible_cameras",
        "pose_rate_hz", "pose_valid_ratio", "cf_vbat_v", "cf_power_state",
        "cf_x_m", "cf_y_m", "cf_z_m", "cf_roll_deg", "cf_pitch_deg", "cf_yaw_deg",
        "link_connected", "link_transport", "link_latency_ms",
        "external_pose_gate", "takeoff_gate", "trajectory_gate",
    ]

    def __init__(self, directory: Path, snapshot: Callable[[float], dict]):
        self.directory = Path(directory)
        self._snapshot = snapshot
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._telemetry_handle = None
        self._telemetry_writer = None
        self._events_handle = None
        self.session_id: str | None = None
        self.session_directory: Path | None = None
        self.started_at: datetime | None = None
        self.stopped_at: datetime | None = None
        self.started_monotonic: float | None = None
        self.rate_hz = 10.0
        self.phase = "preflight"
        self.command = "none"
        self.metadata: dict = {}
        self.samples = 0
        self.snapshot_errors = 0
        self.last_error: str | None = None

    @property
    def recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    @staticmethod
    def normalize_session_id(value: str | None) -> str:
        cleaned = SESSION_ID_RE.sub("-", (value or "").strip()).strip("-_")
        return cleaned[:80] or datetime.now().astimezone().strftime("flight_%Y%m%d_%H%M%S")

    def start(self, session_id: str | None = None, *, rate_hz: float = 10.0, metadata: dict | None = None) -> dict:
        with self._lock:
            if self.recording:
                return self.status()
            self.directory.mkdir(parents=True, exist_ok=True)
            self.session_id = self.normalize_session_id(session_id)
            target = self.directory / self.session_id
            if target.exists():
                target = self.directory / f"{self.session_id}-{datetime.now().strftime('%H%M%S')}"
            target.mkdir(parents=True, exist_ok=False)
            self.session_directory = target
            self.started_at = datetime.now().astimezone()
            self.stopped_at = None
            self.started_monotonic = time.monotonic()
            self.rate_hz = min(50.0, max(1.0, float(rate_hz)))
            self.phase = "preflight"
            self.command = "none"
            self.metadata = dict(metadata or {})
            self.samples = 0
            self.snapshot_errors = 0
            self.last_error = None
            self._telemetry_handle = (target / "flight_telemetry.csv").open("w", newline="", encoding="utf-8")
            self._telemetry_writer = csv.DictWriter(self._telemetry_handle, fieldnames=self.header, extrasaction="ignore")
            self._telemetry_writer.writeheader()
            self._events_handle = (target / "events.jsonl").open("w", encoding="utf-8")
            self._stop.clear()
            self._write_manifest(final=False)
            self._write_event_unlocked("recording_started", {"rate_hz": self.rate_hz})
            self._thread = threading.Thread(target=self._loop, name="flight-experiment-recorder", daemon=True)
            self._thread.start()
            return self.status()

    def set_phase(self, phase: str, command: str | None = None) -> dict:
        with self._lock:
            self.phase = str(phase or "unknown")[:40]
            if command is not None:
                self.command = str(command)[:80]
            self._write_event_unlocked("phase_changed", {"phase": self.phase, "command": self.command})
            return self.status()

    def mark_event(self, name: str, details: dict | None = None) -> dict:
        with self._lock:
            self._write_event_unlocked(str(name or "operator_note")[:80], details or {})
            return self.status()

    def _write_event_unlocked(self, name: str, details: dict) -> None:
        if self._events_handle is None:
            return
        now = time.monotonic()
        item = {
            "timestamp_iso": datetime.now().astimezone().isoformat(),
            "monotonic_s": now,
            "elapsed_s": None if self.started_monotonic is None else now - self.started_monotonic,
            "event": name,
            "phase": self.phase,
            "command": self.command,
            "details": dict(details),
        }
        self._events_handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._events_handle.flush()

    def _loop(self) -> None:
        period = 1.0 / self.rate_hz
        deadline = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now < deadline:
                self._stop.wait(deadline - now)
                continue
            try:
                row = dict(self._snapshot(now) or {})
                with self._lock:
                    if self._telemetry_writer is None:
                        break
                    row.update({
                        "timestamp_iso": datetime.now().astimezone().isoformat(),
                        "monotonic_s": f"{now:.9f}",
                        "elapsed_s": f"{now - (self.started_monotonic or now):.6f}",
                        "phase": self.phase,
                        "command": self.command,
                    })
                    self._telemetry_writer.writerow(row)
                    self.samples += 1
                    if self.samples % max(1, round(self.rate_hz)) == 0:
                        self._telemetry_handle.flush()
            except Exception as exc:
                with self._lock:
                    self.snapshot_errors += 1
                    self.last_error = f"{type(exc).__name__}: {exc}"
            deadline += period
            if deadline < time.monotonic() - period:
                deadline = time.monotonic() + period

    def stop(self) -> dict:
        thread = self._thread
        if thread is None:
            return self.status()
        self._stop.set()
        thread.join(timeout=5.0)
        with self._lock:
            self._write_event_unlocked("recording_stopped", {})
            self.stopped_at = datetime.now().astimezone()
            if self._telemetry_handle is not None:
                self._telemetry_handle.flush()
                self._telemetry_handle.close()
            if self._events_handle is not None:
                self._events_handle.flush()
                self._events_handle.close()
            self._telemetry_handle = None
            self._telemetry_writer = None
            self._events_handle = None
            self._thread = None
            self._write_manifest(final=True)
            return self.status()

    def _write_manifest(self, *, final: bool) -> None:
        if self.session_directory is None:
            return
        manifest = {
            "schema": 1,
            "state": "stopped" if final else "recording",
            "session_id": self.session_id,
            "started_at": None if self.started_at is None else self.started_at.isoformat(),
            "stopped_at": None if self.stopped_at is None else self.stopped_at.isoformat(),
            "sample_rate_hz": self.rate_hz,
            "samples": self.samples,
            "snapshot_errors": self.snapshot_errors,
            "last_error": self.last_error,
            "metadata": self.metadata,
            "files": {
                "telemetry": str(self.session_directory / "flight_telemetry.csv"),
                "events": str(self.session_directory / "events.jsonl"),
            },
        }
        temp = self.session_directory / "manifest.json.tmp"
        temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.session_directory / "manifest.json")

    def status(self) -> dict:
        now = datetime.now().astimezone()
        elapsed = 0.0
        if self.started_at is not None:
            elapsed = max(0.0, ((now if self.recording else self.stopped_at or self.started_at) - self.started_at).total_seconds())
        return {
            "recording": self.recording,
            "session_id": self.session_id,
            "session_directory": None if self.session_directory is None else str(self.session_directory),
            "elapsed_s": round(elapsed, 3),
            "sample_rate_hz": self.rate_hz,
            "samples": self.samples,
            "snapshot_errors": self.snapshot_errors,
            "last_error": self.last_error,
            "phase": self.phase,
            "command": self.command,
        }
