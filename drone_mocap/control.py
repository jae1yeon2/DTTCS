"""Always-on, camera-free composition root. Public import/uvicorn path is stable."""
from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from . import __version__
from .paths import PROJECT_ROOT
from .processes.capture import CaptureController
from .crazyflie_control import CrazyflieWorkerController, WORKER_URL as CRAZYFLIE_WORKER_URL
from .processes.endpoints import CAMERA_WORKER_URL as WORKER_URL
from .webapp.schemas import PoweroffRequest, FlightSessionRequest, FlightSessionEventRequest
from .webapp.worker_gateway import WorkerGateway
from .webapp.routes import system, sessions, proxy
from .webapp.mission_process import MissionProcess
from .webapp.world_missions import WorldMissionService, create_router as create_world_missions_router


def create_app(
    controller: CaptureController | None = None,
    crazyflie_controller: CrazyflieWorkerController | None = None,
) -> FastAPI:
    boot_device = os.environ.get("DRONE_MOCAP_BOOT_CAMERA_DEVICE")
    control = controller or CaptureController(autostart_device=Path(boot_device) if boot_device else None)
    crazyflie = crazyflie_controller or CrazyflieWorkerController(control.root)

    @asynccontextmanager
    async def lifespan(_):
        async with (control.client or httpx.AsyncClient(trust_env=False, timeout=15,
                                     limits=httpx.Limits(max_connections=32))) as client:
            control.client = client
            boot_capture = asyncio.create_task(control.start_on_boot())
            try:
                yield
            finally:
                boot_capture.cancel()
                with suppress(asyncio.CancelledError):
                    await boot_capture
                await crazyflie.close()
                await control.close()

    app = FastAPI(title="DTTCS", version=__version__, lifespan=lifespan)
    app.state.control = control
    app.state.crazyflie = crazyflie
    flight_session: dict = {"recording": False, "session_id": None, "last": None, "error": None}
    static_root = control.root / "web"
    app.mount("/static", StaticFiles(directory=static_root), name="static")

    gateway = WorkerGateway(control, crazyflie)
    # Specific routes must precede the catch-all proxy. State is per app, not global.
    app.include_router(system.create_router(control, static_root))
    app.include_router(sessions.create_router(control, crazyflie, gateway, flight_session))
    runner = MissionProcess(control.root, crazyflie)
    mission = WorldMissionService(control.root, gateway, runner)
    app.include_router(create_world_missions_router(control.root, gateway, runner, service=mission))
    app.include_router(proxy.create_router(control, crazyflie, gateway, flight_session, mission=mission))
    return app


app = create_app()
