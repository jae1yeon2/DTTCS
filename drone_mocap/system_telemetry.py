from __future__ import annotations

import csv
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path


class SystemTelemetryRecorder:
    """Best-effort tegrastats sampler isolated from the tracking hot path."""

    header = (
        "timestamp_iso",
        "monotonic_s",
        "ram_used_mb",
        "ram_total_mb",
        "cpu_average_percent",
        "gpu_percent",
        "emc_percent",
        "maximum_temperature_c",
        "input_power_mw",
        "raw",
    )

    def __init__(self, interval_ms: int = 1000):
        self.interval_ms = max(100, int(interval_ms))
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._handle = None
        self._writer = None
        self.path: Path | None = None
        self.samples = 0
        self.error: str | None = None

    @staticmethod
    def parse(line: str) -> dict:
        def pair(pattern: str):
            match = re.search(pattern, line)
            return (float(match.group(1)), float(match.group(2))) if match else (None, None)

        ram_used, ram_total = pair(r"\bRAM\s+(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)MB")
        cpu_match = re.search(r"\bCPU\s+\[([^]]+)\]", line)
        cpu_values = [float(value) for value in re.findall(r"(\d+(?:\.\d+)?)%", cpu_match.group(1))] if cpu_match else []
        gpu_match = re.search(r"\bGR3D_FREQ\s+(\d+(?:\.\d+)?)%", line)
        emc_match = re.search(r"\bEMC_FREQ\s+(\d+(?:\.\d+)?)%", line)
        temperatures = [float(value) for value in re.findall(r"@[+-]?(\d+(?:\.\d+)?)C", line)]
        power_match = re.search(r"\bVDD_IN\s+(\d+(?:\.\d+)?)mW", line)
        return {
            "ram_used_mb": ram_used,
            "ram_total_mb": ram_total,
            "cpu_average_percent": sum(cpu_values) / len(cpu_values) if cpu_values else None,
            "gpu_percent": float(gpu_match.group(1)) if gpu_match else None,
            "emc_percent": float(emc_match.group(1)) if emc_match else None,
            "maximum_temperature_c": max(temperatures) if temperatures else None,
            "input_power_mw": float(power_match.group(1)) if power_match else None,
        }

    def start(self, directory: Path) -> dict:
        self.stop()
        binary = shutil.which("tegrastats")
        if binary is None:
            self.error = "tegrastats is unavailable"
            return self.status()
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "system_telemetry.csv"
        self._handle = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.header)
        self._writer.writeheader()
        self.samples = 0
        self.error = None
        try:
            self._process = subprocess.Popen(
                [binary, "--interval", str(self.interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            self.error = str(exc)
            self._handle.close()
            self._handle = self._writer = None
            return self.status()
        self._thread = threading.Thread(target=self._read_loop, name="tegrastats-recorder", daemon=True)
        self._thread.start()
        return self.status()

    def _read_loop(self) -> None:
        try:
            assert self._process is not None and self._process.stdout is not None
            for raw in self._process.stdout:
                parsed = self.parse(raw)
                self._writer.writerow(
                    {
                        "timestamp_iso": datetime.now().astimezone().isoformat(),
                        "monotonic_s": f"{time.monotonic():.9f}",
                        **parsed,
                        "raw": raw.strip(),
                    }
                )
                self.samples += 1
                self._handle.flush()
        except Exception as exc:  # telemetry failure must never stop tracking
            self.error = str(exc)

    def stop(self) -> dict:
        process, thread = self._process, self._thread
        self._process = None
        self._thread = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.kill()
        if thread is not None:
            thread.join(timeout=3.0)
        if self._handle is not None:
            self._handle.flush()
            self._handle.close()
        self._handle = self._writer = None
        return self.status()

    def status(self) -> dict:
        return {
            "running": self._process is not None and self._process.poll() is None,
            "path": None if self.path is None else str(self.path),
            "samples": self.samples,
            "error": self.error,
        }
