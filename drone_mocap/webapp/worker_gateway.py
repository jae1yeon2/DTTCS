"""Worker HTTP calls shared by recording and proxy routes.

Requires: controllers supplied by the composition root.
Produces: existing worker responses; never opens a device itself.
Must not require: tracking, estimator or flight readiness to query a worker.
"""
from __future__ import annotations

import asyncio
import time

import httpx

from ..processes.endpoints import CAMERA_WORKER_URL as WORKER_URL, CRAZYFLIE_WORKER_URL


class WorkerGateway:
    def __init__(self, control, crazyflie):
        self.control = control
        self.crazyflie = crazyflie

    async def worker_json(self, method: str, url: str, payload: dict | None = None, *, timeout: float = 30.0) -> dict:
        response = await self.control.client.request(method, url, json=payload, timeout=timeout)
        if response.is_error:
            try:
                detail = response.json().get("detail")
            except Exception:
                detail = response.text
            raise RuntimeError(detail or f"worker returned HTTP {response.status_code}")
        return response.json()

    async def wait_for_camera(self) -> None:
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            current = self.control.status()
            if current["running"]:
                return
            if current["state"] == "error":
                raise RuntimeError(current.get("error") or "camera worker failed to start")
            await asyncio.sleep(0.1)
        raise RuntimeError("camera worker did not become ready in 45 seconds")

    async def synchronize_confirmed_active_marker_profile(self) -> str | None:
        """Copy device-confirmed LED identity into the camera worker.

        Requires: both workers already running and a Crazyflie profile that
        completed parameter readback. Produces: matching camera-side identity
        metadata. Must not require: starting BLE, connecting, or motor output.
        """
        if not self.crazyflie.status()["running"]:
            return None
        try:
            response = await self.control.client.get(CRAZYFLIE_WORKER_URL + "/api/status", timeout=5)
            response.raise_for_status()
            profile = response.json().get("active_marker_profile")
        except (httpx.HTTPError, ValueError) as exc:
            raise RuntimeError(f"cannot verify Active Marker profile before recording: {exc}") from exc
        if not profile:
            return None
        if profile in {"front_only", "back_only", "left_only", "right_only"}:
            # A single emitter is a position pointer, never a 6DoF identity.
            await self.worker_json("POST", WORKER_URL + "/api/tracking/target",
                                   {"target": "single_blob"})
            return str(profile)
        if profile not in {"front_off", "front_brightest", "front_dimmest"}:
            return None
        camera = await self.worker_json(
            "POST", WORKER_URL + "/api/tracking/active-marker/profile", {"profile": profile}
        )
        if camera.get("profile") != profile:
            raise RuntimeError(
                f"camera Active Marker profile mismatch: device={profile}, camera={camera.get('profile')}"
            )
        return str(profile)
