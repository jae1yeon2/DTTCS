"""Existing recording HTTP adapters; domain behavior remains in MocapRuntime."""
from __future__ import annotations

import asyncio
from fastapi import APIRouter, HTTPException
from .schemas import TrajectoryRecordingRequest, CameraRecordingRequest


def create_router(runtime):
    router = APIRouter()

    @router.post("/api/recording/start")
    async def recording_start(request: TrajectoryRecordingRequest | None = None):
        path = runtime.recorder.start(None if request is None else request.session_id)
        return {"recording": True, "file": str(path)}

    @router.post("/api/recording/stop")
    async def recording_stop():
        path = runtime.recorder.stop()
        return {"recording": False, "file": None if path is None else str(path)}

    @router.post("/api/camera-recording/start")
    async def camera_recording_start(request: CameraRecordingRequest):
        try:
            return await asyncio.to_thread(
                runtime.start_camera_recording,
                request.fps,
                request.experiment_name,
                request.description,
                request.camera_profile,
            )
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/camera-recording/stop")
    async def camera_recording_stop():
        return await asyncio.to_thread(runtime.stop_camera_recording)

    @router.post("/api/trajectory/clear")
    async def trajectory_clear():
        runtime.clear_trajectory()
        return {"cleared": True}

    return router
