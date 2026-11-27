"""Public page and camera lifecycle endpoints; no new readiness logic."""
import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from ...processes.endpoints import CAMERA_WORKER_URL as WORKER_URL
from ..schemas import PoweroffRequest
from ..setup_status import saved_setup_status


def create_router(control, static_root):
    router = APIRouter()

    @router.get("/")
    async def index():
        return FileResponse(static_root / "index.html", headers={"Cache-Control": "no-cache"})

    @router.get("/api/system/status")
    async def system_status():
        return control.status()

    @router.post("/api/system/start", status_code=202)
    async def start():
        try:
            return await control.start()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/system/stop", status_code=202)
    async def stop():
        return await control.stop()

    @router.post("/api/system/poweroff", status_code=202)
    async def poweroff(request: PoweroffRequest):
        await control.shutdown()
        return {"accepted": True, "system": control.status()}

    @router.get("/api/status")
    async def status():
        system = control.status()
        if not system["running"]:
            saved=saved_setup_status(control.root)
            return {"jetson": "online", "mode": "standby", "system": system,
                    "calibration": {"loaded":False,"runtime_loaded":False,
                        "active":saved['calibration_applied'],"saved":saved['calibration_applied'],
                        "world_set":saved['world_origin_applied'],"file":saved['file'],"source":saved['source']},
                    "world_origin": {"is_set":saved['world_origin_applied'],
                        "active_candidate_id":saved.get('world_candidate_id'),"source":saved['source']}}
        try:
            response = await control.client.get(WORKER_URL + "/api/status", timeout=5)
            response.raise_for_status()
            return JSONResponse({**response.json(), "system": control.status()})
        except httpx.HTTPError as exc:
            return JSONResponse({"jetson": "online", "system": control.status(),
                                 "detail": f"Camera status unavailable: {exc}"}, status_code=503)

    return router
