from __future__ import annotations

import asyncio
import os
import subprocess
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .paths import PROJECT_ROOT
from .runtime import MocapRuntime
from .camera_api import camera, calibration, recording
from .camera_api.schemas import (
    ModeRequest,
    CheckerboardRequest,
    SetupTargetRequest,
    TrackingTargetRequest,
    ActiveMarkerIdentityRequest,
    PoweroffRequest,
    CameraExposureRequest,
    CameraControlsRequest,
    CameraProfileRequest,
    CameraProfileSaveRequest,
    CameraRecordingRequest,
    TrajectoryRecordingRequest,
)


def load_config() -> dict:
    path = Path(os.environ.get("DRONE_MOCAP_CONFIG", PROJECT_ROOT / "config" / "default.yaml"))
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise RuntimeError("configuration must be a YAML mapping")
    controls_path = PROJECT_ROOT / config.get("camera", {}).get("controls_file", "config/camera_controls.yaml")
    if controls_path.exists():
        persisted = yaml.safe_load(controls_path.read_text(encoding="utf-8")) or {}
        values = persisted.get("v4l2_controls", {})
        if isinstance(values, dict):
            config.setdefault("camera", {}).setdefault("v4l2_controls", {}).update(
                {name: int(value) for name, value in values.items() if name in {"frame_rate", "exposure", "analogue_gain"}}
            )
    return config


async def poweroff_jetson_after_response(delay_seconds: float = 1.5) -> None:
    """Let the HTTP response reach the browser before requesting a clean shutdown."""
    await asyncio.sleep(delay_seconds)
    await asyncio.to_thread(
        subprocess.run,
        ["/usr/bin/sudo", "-n", "/usr/bin/systemctl", "poweroff"],
        check=False,
        timeout=15,
    )


def encode_preview(runtime: MocapRuntime, camera_id: str, view: str, width: int, quality: int) -> bytes | None:
    started = time.perf_counter()
    frame = runtime.preview_frame(camera_id, view, native=True)
    if frame is None:
        return None
    if width > 0 and frame.shape[1] > width:
        scale = width / frame.shape[1]
        frame = cv2.resize(frame, (width, max(1, int(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    runtime.record_profile_ms("T_display", (time.perf_counter() - started) * 1000.0)
    return encoded.tobytes() if ok else None


def create_app(config: dict | None = None) -> FastAPI:
    effective_config = config or load_config()
    runtime = MocapRuntime(effective_config, PROJECT_ROOT)
    shutdown_lock = asyncio.Lock()
    stopped = False
    stopping = False
    active_mutations = 0

    async def stop_runtime():
        nonlocal stopping, stopped
        stopping = True
        async with shutdown_lock:
            if not stopped:
                while active_mutations:
                    await asyncio.sleep(0.05)
                await asyncio.to_thread(runtime.stop)
                stopped = True

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        runtime.start()
        try:
            yield
        finally:
            await stop_runtime()

    app = FastAPI(title="OV9281 Four-Camera Mocap", version=__version__, lifespan=lifespan)
    app.state.runtime = runtime

    @app.middleware("http")
    async def stop_gate(request: Request, call_next):
        nonlocal active_mutations
        mutation = request.method == "POST" and not request.url.path.startswith("/api/internal/")
        if mutation and stopping:
            return JSONResponse({"detail": "Camera worker is stopping."}, status_code=409)
        calculating=getattr(runtime,'_calculation_active',None)
        if mutation and calculating is not None and calculating.is_set():
            return JSONResponse({'detail':'보정 계산 중입니다. 카메라·설정 변경은 완료 후 다시 시도하세요.'},status_code=409)
        if mutation:
            active_mutations += 1
        try:
            return await call_next(request)
        finally:
            if mutation:
                active_mutations -= 1

    def require_control(request: Request):
        expected = os.environ.get("DRONE_MOCAP_CONTROL_TOKEN", "")
        supplied = request.headers.get("X-Mocap-Control", "")
        if not expected or not secrets.compare_digest(expected, supplied):
            raise HTTPException(404, "not found")

    @app.get("/api/internal/health")
    async def internal_health(request: Request):
        require_control(request)
        frames = runtime.provider.get_latest_frame_set()
        return {"ready": not stopping and len(frames) == len(runtime.camera_order),
                "capture_error": runtime.capture_error}

    @app.post("/api/internal/stop")
    async def internal_stop(request: Request):
        require_control(request)
        await stop_runtime()
        return {"stopped": True, "recordings": {"camera": runtime.camera_recorder.status(),
                                                  "trajectory": runtime.recorder.status()}}
    static_root = PROJECT_ROOT / "web"
    app.mount("/static", StaticFiles(directory=static_root), name="static")

    @app.get("/")
    async def index():
        return FileResponse(static_root / "index.html")

    @app.get("/api/status")
    async def status():
        # status() already produces JSON-compatible primitives. Avoid FastAPI's
        # recursive conversion of the full trajectory on the camera event loop.
        return JSONResponse(runtime.status())

    @app.get("/api/tracking/snapshot")
    async def tracking_snapshot(include_trajectory: bool = False):
        """Read the current pose without serializing trajectory/history status.

        Requires an existing capture runtime; produces unchanged sample times.
        Must not require or initialize BLE, flight readiness or a new capture.
        """
        tracking = runtime.tracking_status()
        if include_trajectory:
            return tracking
        return {key: tracking.get(key) for key in ("target", "pose", "pose_processing")}

    app.include_router(camera.create_router(runtime))

    @app.post("/api/mode")
    async def set_mode(request: ModeRequest):
        try:
            runtime.set_mode(request.mode)
            return {"mode": runtime.mode}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/preview/{camera_id}.mjpg")
    async def preview(camera_id: str, view: str = "viewer", width: int | None = None):
        if camera_id not in runtime.camera_order:
            raise HTTPException(404, "unknown camera")
        if view not in runtime.modes:
            raise HTTPException(400, "unknown preview mode")
        preview_fps = float(effective_config["camera"].get("preview_fps", 15))
        calibration_preview_fps = float(effective_config["checkerboard"].get("preview_fps", 5))
        preview_width = int(
            effective_config["camera"].get(
                "workbench_preview_width" if view in {"calibration", "world", "tracking"} else "preview_width",
                480 if view in {"calibration", "world", "tracking"} else 640,
            )
        )
        if width is not None:
            if width < 160 or width > 1280:
                raise HTTPException(400, "preview width must be between 160 and 1280")
            preview_width = int(width)
        quality = int(effective_config["web"].get("preview_quality", 75))

        async def frames():
            last_frame_id = -1
            while not stopping:
                packet = runtime.provider.get_latest_frame(camera_id)
                if packet is None or packet.frame_id == last_frame_id:
                    await asyncio.sleep(0.01)
                    continue
                last_frame_id = packet.frame_id
                jpeg = await asyncio.to_thread(encode_preview, runtime, camera_id, view, preview_width, quality)
                if jpeg is not None:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                active_preview_fps = calibration_preview_fps if view == "calibration" else preview_fps
                await asyncio.sleep(max(0.0, 1.0 / active_preview_fps))

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    app.include_router(calibration.create_router(runtime))

    @app.post("/api/profiling/reset")
    async def profiling_reset():
        return runtime.reset_profiling()

    app.include_router(recording.create_router(runtime))

    @app.post("/api/system/poweroff")
    async def system_poweroff(request: PoweroffRequest):
        if os.environ.get("DRONE_MOCAP_CONTROL_TOKEN"):
            raise HTTPException(409, "Use the control server to finalize recordings before shutdown.")
        if request.confirmation != "POWER_OFF":
            raise HTTPException(400, "explicit power-off confirmation is required")
        asyncio.create_task(poweroff_jetson_after_response())
        return {"accepted": True, "message": "Jetson safe shutdown requested"}

    @app.get("/api/recording/latest")
    async def recording_latest():
        path = runtime.recorder.path
        if path is None or not path.exists():
            raise HTTPException(404, "no trajectory CSV exists")
        return FileResponse(path, filename=path.name, media_type="text/csv")

    @app.post("/api/actuation/enable")
    async def enable_actuation():
        raise HTTPException(403, "flight actuation is outside this camera groundwork and remains disabled")

    return app


app = create_app()
