"""Synchronized recording orchestration (not permission to fly).

Requires: per-app controllers and recording state.
Produces: the existing camera, trajectory and telemetry recording lifecycle.
Must not require: takeoff approval or flight readiness to record.
"""
import asyncio
from datetime import datetime

from fastapi import APIRouter, HTTPException

from ...processes.endpoints import CAMERA_WORKER_URL as WORKER_URL, CRAZYFLIE_WORKER_URL
from ..schemas import FlightSessionRequest, FlightSessionEventRequest


def create_router(control, crazyflie, gateway, flight_session):
    router = APIRouter()
    flight_session_lock = asyncio.Lock()
    worker_json = gateway.worker_json
    wait_for_camera = gateway.wait_for_camera

    @router.get("/api/flight/session/status")
    async def flight_session_status():
        return dict(flight_session)

    @router.post("/api/flight/session/start")
    async def flight_session_start(request: FlightSessionRequest):
        async with flight_session_lock:
            if flight_session["recording"]:
                return dict(flight_session)
            label = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in (request.name or "")).strip("-_")
            session_id = f"{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')}-{label or 'first-flight'}"[:80]
            started: list[str] = []
            try:
                await control.start()
                await wait_for_camera()
                await crazyflie.ensure_started(control.client)
                await worker_json("POST", WORKER_URL + "/api/mode", {"mode": "tracking"})
                await worker_json("POST", WORKER_URL + "/api/tracking/target", {"target": "active_marker"})
                await worker_json("POST", WORKER_URL + "/api/tracking/active-marker/profile", {"profile": "front_off"})
                await worker_json("POST", WORKER_URL + "/api/camera/profile", {"profile_id": "led_tracking"}, timeout=60)
                flight_log = await worker_json(
                    "POST", CRAZYFLIE_WORKER_URL + "/api/experiment/start",
                    {"session_id": session_id, "rate_hz": request.telemetry_hz,
                     "metadata": {"description": request.description, "protocol": "first_flight_68s"}},
                )
                started.append("flight")
                trajectory = await worker_json("POST", WORKER_URL + "/api/recording/start", {"session_id": session_id})
                started.append("trajectory")
                camera = await worker_json(
                    "POST", WORKER_URL + "/api/camera-recording/start",
                    {"fps": request.camera_fps, "experiment_name": session_id,
                     "description": request.description or "Synchronized first-flight validation",
                     "camera_profile": "led_tracking"}, timeout=60,
                )
                started.append("camera")
                flight_session.update({
                    "recording": True, "session_id": session_id, "error": None,
                    "started_at": datetime.now().astimezone().isoformat(),
                    "files": {"flight": flight_log, "trajectory": trajectory, "camera": camera},
                })
                return dict(flight_session)
            except Exception as exc:
                if "camera" in started:
                    try: await worker_json("POST", WORKER_URL + "/api/camera-recording/stop")
                    except Exception: pass
                if "trajectory" in started:
                    try: await worker_json("POST", WORKER_URL + "/api/recording/stop")
                    except Exception: pass
                if "flight" in started:
                    try: await worker_json("POST", CRAZYFLIE_WORKER_URL + "/api/experiment/stop")
                    except Exception: pass
                flight_session.update({"recording": False, "session_id": session_id, "error": str(exc)})
                raise HTTPException(409, f"synchronized recording did not start: {exc}") from exc

    @router.post("/api/flight/session/event")
    async def flight_session_event(request: FlightSessionEventRequest):
        if not flight_session["recording"]:
            raise HTTPException(409, "no synchronized flight recording is active")
        try:
            return await worker_json("POST", CRAZYFLIE_WORKER_URL + "/api/experiment/event",
                                     {"name": request.name, "details": request.details})
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/flight/session/stop")
    async def flight_session_stop():
        async with flight_session_lock:
            if not flight_session["recording"]:
                return dict(flight_session)
            results, errors = {}, []
            for name, url in (
                ("flight", CRAZYFLIE_WORKER_URL + "/api/experiment/stop"),
                ("trajectory", WORKER_URL + "/api/recording/stop"),
                ("camera", WORKER_URL + "/api/camera-recording/stop"),
            ):
                try:
                    results[name] = await worker_json("POST", url, timeout=120)
                except Exception as exc:
                    errors.append(f"{name}: {exc}")
            completed = {**flight_session, "recording": bool(errors),
                         "stopped_at": datetime.now().astimezone().isoformat(),
                         "results": results, "errors": errors}
            flight_session.update({"recording": bool(errors), "last": completed,
                                   "files": results, "error": "; ".join(errors) or None})
            if errors:
                raise HTTPException(409, "some recordings did not finalize: " + "; ".join(errors))
            return dict(flight_session)

    return router
