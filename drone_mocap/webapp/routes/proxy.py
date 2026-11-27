"""Last-match worker proxies; preserve allowlist, streaming and query strings."""
import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ...processes.endpoints import CAMERA_WORKER_URL as WORKER_URL, CRAZYFLIE_WORKER_URL
from ..battery_display import mission_link_display


def create_router(control, crazyflie, gateway, flight_session, *, mission=None):
    router = APIRouter()
    synchronize_confirmed_active_marker_profile = gateway.synchronize_confirmed_active_marker_profile

    @router.api_route("/api/flight/{path:path}", methods=["GET", "POST"])
    async def crazyflie_proxy(path: str, request: Request):
        if any(part in {"", ".", ".."} for part in path.split("/")):
            raise HTTPException(404, "not found")
        routes = {
            "status": "/api/flight/status",
            "scan": "/api/scan",
            "connect": "/api/connect",
            "disconnect": "/api/disconnect",
            "active-marker/profile": "/api/active-marker/profile",
            "airframe-led/profile": "/api/airframe-led/profile",
            "trajectory/presets": "/api/trajectory/presets",
            "trajectory/preview": "/api/trajectory/preview",
            "simulation/start": "/api/simulation/start",
            "simulation/stop": "/api/simulation/stop",
            "experiment/start": "/api/experiment/start",
            "experiment/stop": "/api/experiment/stop",
            "experiment/event": "/api/experiment/event",
            "experiment/phase": "/api/experiment/phase",
            "takeoff": "/api/flight/takeoff",
            "land": "/api/flight/land",
            "abort": "/api/flight/abort",
            "emergency": "/api/flight/emergency",
        }
        worker_path = routes.get(path)
        if worker_path is None:
            raise HTTPException(404, "not found")
        owner = mission_link_display(mission)
        if owner is not None:
            if path == 'status' and request.method == 'GET':
                # Preparation/flight has one USB owner. A disconnected sidecar
                # is not evidence that the CLI's Radio link is disconnected.
                return JSONResponse({'radio': owner, 'synchronized_session': dict(flight_session)},
                                    headers={'Cache-Control': 'no-store'})
            raise HTTPException(409, '월드 미션이 기체 연결을 사용 중입니다. 시작·착륙 요청은 월드 미션에서 실행하세요.')
        try:
            await crazyflie.ensure_started(control.client)
            target = CRAZYFLIE_WORKER_URL + worker_path
            if request.url.query:
                target += "?" + request.url.query
            response = await control.client.request(
                request.method,
                target,
                content=await request.body(),
                headers={"Content-Type": request.headers.get("content-type", "application/json")},
                timeout=60 if path in {"scan", "connect", "active-marker/profile", "airframe-led/profile"} else 20,
            )
        except (RuntimeError, httpx.HTTPError) as exc:
            raise HTTPException(503, f"Crazyflie worker is not available: {exc}") from exc
        payload = response.json()
        if path == "status" and isinstance(payload, dict):
            payload["synchronized_session"] = dict(flight_session)
        return JSONResponse(payload, status_code=response.status_code,
                            headers={"Cache-Control": "no-store"})

    @router.api_route("/{path:path}", methods=["GET", "POST"])
    async def worker_proxy(path: str, request: Request):
        if (path.startswith(("api/internal/", "api/system/"))
                or not path.startswith(("api/", "preview/"))
                or any(part in {".", ".."} for part in path.split("/"))):
            raise HTTPException(404, "not found")
        if not control.status()["running"]:
            raise HTTPException(409, "모션캡처 시스템을 먼저 시작해 주세요.")
        generation = control.generation
        if (path == 'api/calibration/solve' and request.method == 'POST'
                and ((mission is not None and mission.running()) or flight_session.get('recording'))):
            raise HTTPException(409,'비행 준비·실행 또는 동기 녹화 중에는 보정 계산을 시작하지 않습니다.')
        if path == "api/camera-recording/start":
            try:
                await synchronize_confirmed_active_marker_profile()
            except RuntimeError as exc:
                raise HTTPException(409, str(exc)) from exc
        target = httpx.URL(WORKER_URL).copy_with(
            path="/" + path,
            query=request.url.query.encode() if request.url.query else None,
        )
        headers = {"Content-Type": request.headers.get("content-type", "application/json")}
        try:
            outbound = control.client.build_request(request.method, target, headers=headers,
                                                     content=await request.body(), timeout=120)
            response = await control.client.send(outbound, stream=True)
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Camera worker is not available.") from exc
        copied = {key: value for key, value in response.headers.items()
                  if key.lower() in {"content-type", "content-disposition", "cache-control"}}
        if path.startswith("preview/"):
            async def chunks():
                try:
                    async for chunk in response.aiter_bytes():
                        if control.state != "running" or control.generation != generation:
                            break
                        yield chunk
                except httpx.TransportError:
                    pass
                finally:
                    await response.aclose()
            return StreamingResponse(chunks(), status_code=response.status_code, headers=copied)
        try:
            content = await response.aread()
            from fastapi.responses import Response
            return Response(content, status_code=response.status_code, headers=copied)
        finally:
            await response.aclose()

    return router
