"""Isolated Crazyflie process supervisor; no device connection at import."""
from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import httpx


from .endpoints import CRAZYFLIE_WORKER_URL as WORKER_URL


class CrazyflieWorkerController:
    """Camera-free process supervisor for the isolated cflib environment."""

    def __init__(self, project_root: Path, *, process_factory=None):
        self.root = project_root
        self.process_factory = process_factory or asyncio.create_subprocess_exec
        self.process = None
        self.lock = asyncio.Lock()
        self.error: str | None = None

    def status(self) -> dict:
        alive = self.process is not None and self.process.returncode is None
        if self.process is not None and not alive:
            self.error = f"Crazyflie worker exited ({self.process.returncode})"
            self.process = None
        return {"running": alive, "pid": self.process.pid if alive else None, "error": self.error, "autostart": False}

    def _python(self) -> Path:
        if os.name == "nt":
            candidate = self.root / ".venv-crazyflie" / "Scripts" / "python.exe"
        else:
            candidate = self.root / ".venv-crazyflie" / "bin" / "python"
        return candidate if candidate.exists() else Path(sys.executable)

    async def ensure_started(self, client: httpx.AsyncClient) -> None:
        async with self.lock:
            if self.status()["running"]:
                return
            log_path = self.root / "artifacts" / "crazyflie-worker.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("ab") as log:
                self.process = await self.process_factory(
                    str(self._python()), "-m", "drone_mocap.crazyflie_worker",
                    "--host", "127.0.0.1", "--port", "8082",
                    cwd=str(self.root), stdout=log, stderr=asyncio.subprocess.STDOUT,
                )
            deadline = time.monotonic() + 12.0
            while time.monotonic() < deadline:
                if self.process.returncode is not None:
                    raise RuntimeError(f"Crazyflie worker exited during startup ({self.process.returncode})")
                try:
                    response = await client.get(WORKER_URL + "/api/internal/health", timeout=1.0)
                    if response.status_code == 200:
                        self.error = None
                        return
                except httpx.TransportError:
                    pass
                await asyncio.sleep(0.1)
            process = self.process
            if process is not None and process.returncode is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(process.wait(), timeout=5)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
            self.process = None
            raise RuntimeError("Crazyflie worker startup timed out")

    async def close(self) -> None:
        async with self.lock:
            process = self.process
            if process is None:
                return
            if process.returncode is None:
                # SIGTERM bypasses the worker's Python finally block. Release
                # the GATT connection explicitly before stopping its process.
                try:
                    async with httpx.AsyncClient(trust_env=False, timeout=8.0) as client:
                        response = await client.post(WORKER_URL + "/api/disconnect", json={})
                        response.raise_for_status()
                except (httpx.HTTPError, asyncio.TimeoutError) as exc:
                    self.error = f"Graceful Crazyflie disconnect failed: {exc}"
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(process.wait(), timeout=5)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
            self.process = None
