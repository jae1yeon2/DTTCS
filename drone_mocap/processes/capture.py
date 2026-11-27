"""Capture process lifecycle extracted without changing transitions or timeouts."""
from __future__ import annotations

import asyncio
import os
import secrets
import sys
import time
from pathlib import Path

import httpx

from ..paths import PROJECT_ROOT
from .endpoints import CAMERA_WORKER_URL as WORKER_URL


class CaptureController:
    def __init__(self, project_root: Path = PROJECT_ROOT, *, process_factory=None,
                 autostart_device: Path | None = None):
        self.root = project_root
        self.process_factory = process_factory or asyncio.create_subprocess_exec
        self.process = None
        self.state = "stopped"
        self.error: str | None = None
        self.token = ""
        self.generation = 0
        self.stop_requested = False
        self.poweroff_requested = False
        self.last_recordings: dict = {}
        self.operation: asyncio.Task | None = None
        self.power_task: asyncio.Task | None = None
        self.lock = asyncio.Lock()
        self.client: httpx.AsyncClient | None = None
        self.autostart_device = autostart_device

    def status(self) -> dict:
        if self.process is not None and self.process.returncode is not None and self.state == "running":
            self.error = f"Camera process exited ({self.process.returncode}); start it again explicitly."
            self.state = "error"
            self.process = None
        alive = self.process is not None and self.process.returncode is None
        return {
            "state": self.state, "error": self.error,
            "running": self.state == "running" and alive,
            "worker_pid": self.process.pid if alive else None,
            "generation": self.generation,
            "poweroff_requested": self.poweroff_requested,
            "ssh_kept_running": not self.poweroff_requested,
            "autostart": self.autostart_device is not None,
            "last_recordings": self.last_recordings,
        }

    async def start_on_boot(self, timeout: float = 15.0) -> None:
        """Wait briefly for device enumeration, then request the normal camera start."""
        if self.autostart_device is None:
            return
        deadline = time.monotonic() + timeout
        while True:
            if self.stop_requested or self.poweroff_requested or self.operation is not None:
                return
            if self.autostart_device.is_char_device():
                await self.start(on_boot=True)
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.5, remaining))

    async def start(self, *, on_boot: bool = False) -> dict:
        async with self.lock:
            self.status()
            if on_boot and (self.stop_requested or self.poweroff_requested or self.operation is not None):
                return self.status()
            if self.poweroff_requested:
                raise RuntimeError("Jetson shutdown has already been requested.")
            if self.operation and not self.operation.done():
                return self.status()
            if self.process is not None and self.process.returncode is None:
                if self.state == "error":
                    raise RuntimeError("The previous process has not stopped; retry system stop first.")
                return self.status()
            self.error = None
            self.stop_requested = False
            self.state = "starting"
            self.operation = asyncio.create_task(self._start())
            return self.status()

    async def _start(self) -> None:
        try:
            self.token = secrets.token_urlsafe(32)
            self.generation += 1
            environment = dict(os.environ, DRONE_MOCAP_CONTROL_TOKEN=self.token)
            log_path = self.root / "artifacts" / "on-demand-worker.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("ab") as log:
                self.process = await self.process_factory(
                    sys.executable, "-m", "uvicorn", "drone_mocap.service:app",
                    "--host", "127.0.0.1", "--port", "8081", "--no-access-log",
                    "--timeout-graceful-shutdown", "3",
                    cwd=str(self.root), env=environment,
                    stdout=log, stderr=asyncio.subprocess.STDOUT,
                )
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                if self.stop_requested:
                    await self._stop_process(startup=True)
                    self.state = "stopped"
                    return
                if self.process.returncode is not None:
                    raise RuntimeError(f"Camera process exited during startup ({self.process.returncode}).")
                try:
                    response = await self.client.get(
                        WORKER_URL + "/api/internal/health",
                        headers={"X-Mocap-Control": self.token}, timeout=2,
                    )
                    if response.status_code == 200:
                        health = response.json()
                        if health.get("capture_error"):
                            raise RuntimeError(health["capture_error"])
                        if health.get("ready"):
                            if self.stop_requested:
                                await self._stop_process(startup=True)
                                self.state = "stopped"
                                return
                            self.state = "running"
                            return
                except httpx.TransportError:
                    pass
                await asyncio.sleep(0.2)
            raise RuntimeError("Camera startup timed out; check the camera cable and worker log.")
        except Exception as exc:
            self.error = str(exc)
            try:
                await self._stop_process(startup=True)
            except Exception as cleanup_error:
                self.error += f"; cleanup: {cleanup_error}"
            self.state = "error"

    async def stop(self) -> dict:
        async with self.lock:
            self.status()
            self.stop_requested = True
            if self.operation and not self.operation.done():
                self.state = "stopping"
                return self.status()
            if self.process is None or self.process.returncode is not None:
                self.process = None
                self.state = "stopped"
                self.error = None
                return self.status()
            self.state = "stopping"
            self.error = None
            self.operation = asyncio.create_task(self._stop())
            return self.status()

    async def _stop(self) -> None:
        try:
            await self._stop_process()
            self.state = "stopped"
        except Exception as exc:
            # Never claim stopped or start another worker while cleanup is uncertain.
            self.error = f"Safe stop did not complete: {exc}. Retry system stop."
            self.state = "error"

    async def _stop_process(self, *, startup: bool = False) -> None:
        process = self.process
        if process is None:
            return
        if process.returncode is not None:
            await process.wait()
            self.process = None
            return
        if not startup:
            response = await self.client.post(
                WORKER_URL + "/api/internal/stop",
                headers={"X-Mocap-Control": self.token}, timeout=120,
            )
            response.raise_for_status()
            report = response.json()
            if not report.get("stopped"):
                raise RuntimeError("The worker has not confirmed saved recordings and camera release.")
            self.last_recordings = report.get("recordings", {})
        # Normal stop reaches this only after all writers/workers have drained.
        # Startup termination is safe: public APIs have not admitted recording work.
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), timeout=20)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
        self.process = None

    async def shutdown(self) -> dict:
        async with self.lock:
            if self.poweroff_requested:
                return self.status()
            self.poweroff_requested = True
        await self.stop()
        self.power_task = asyncio.create_task(self._poweroff_after_stop())
        return self.status()

    async def _poweroff_after_stop(self) -> None:
        if self.operation:
            await self.operation
        if self.process is not None and self.process.returncode is None:
            self.poweroff_requested = False
            self.error = "Shutdown cancelled: camera cleanup did not complete. Retry system stop."
            return
        self.state = "shutting_down"
        await asyncio.sleep(1.5)
        try:
            process = await asyncio.create_subprocess_exec(
                "/usr/bin/sudo", "-n", "/usr/bin/systemctl", "poweroff",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(process.communicate(), timeout=15)
            if process.returncode:
                raise RuntimeError(stderr.decode(errors="replace").strip() or "Poweroff command failed.")
        except Exception as exc:
            self.error = str(exc)
            self.state = "error"
            self.poweroff_requested = False

    async def close(self) -> None:
        await self.stop()
        if self.operation:
            await self.operation
