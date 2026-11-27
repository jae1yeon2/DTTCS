"""Process and radio handoff shared by motor-free preparation and operator start."""
from __future__ import annotations

import asyncio
import os
import signal
import subprocess
from pathlib import Path

from fastapi import HTTPException

from ..ble_handoff import ble_connection_present, release_ble_address


class MissionProcess:
    def __init__(self, root: Path, crazyflie):
        self.root = root.resolve()
        self.crazyflie = crazyflie
        self.lock = asyncio.Lock()
        self.process = None
        self.session_id: str | None = None
        self.output: Path | None = None
        self.returncode: int | None = None
        self.profile: str | None = None

    def _host_supports_flight(self) -> bool:
        return os.name == "posix"

    async def _release_ble_for_cli(self, python: Path, address: str) -> None:
        """Prove the web-to-CLI handoff before consuming the one-use token."""
        try:
            # A single BlueZ property transition can precede actual HCI
            # release. Require both views to stay disconnected for 2 s.
            await asyncio.to_thread(release_ble_address, address)
            # A disconnected cached BlueZ entry is not proof that the drone is
            # advertising. Bleak scans in the same environment used by CLI.
            probe = await asyncio.create_subprocess_exec(
                str(python), "tools/ble_handoff_probe.py", address,
                cwd=str(self.root), stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                output, _ = await asyncio.wait_for(probe.communicate(), timeout=12)
            except asyncio.TimeoutError:
                probe.kill()
                await probe.wait()
                raise RuntimeError("Crazyflie BLE advertisement scan timed out")
            if probe.returncode != 0:
                raise RuntimeError(output.decode("utf-8", errors="replace").strip() or
                                   "Crazyflie is not advertising over BLE")
            if await asyncio.to_thread(ble_connection_present, address):
                raise RuntimeError("Crazyflie reconnected during the BLE handoff scan")
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            raise HTTPException(503, f"비행 전 BLE 인계 확인 실패: {exc}") from exc

    async def _release_transport_for_cli(self, python: Path, uri: str) -> None:
        # Caller has awaited worker.close(). Radio USB is then released by
        # cflib; the new sole owner verifies ACK/TOCs before any flight output.
        if uri.startswith('ble://'):
            await self._release_ble_for_cli(python, uri.removeprefix("ble://"))

    async def _watch(self, process) -> None:
        self.returncode = await process.wait()

    async def abort(self) -> dict:
        async with self.lock:
            if self.process is None or self.process.returncode is not None:
                raise HTTPException(409, "실행 중인 단발 실험이 없습니다.")
            self.process.send_signal(signal.SIGINT)
            return {"requested": True, "message": "CLI 중단 요청 전송; LAND/STOP 결과와 현장 기체 상태를 확인하세요."}
