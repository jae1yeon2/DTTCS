"""Existing camera HTTP adapters; domain behavior remains in MocapRuntime."""
from __future__ import annotations

import asyncio
from fastapi import APIRouter, HTTPException
from .schemas import CameraExposureRequest, CameraControlsRequest, CameraProfileRequest, CameraProfileSaveRequest


def create_router(runtime):
    router = APIRouter()

    @router.post("/api/camera/retry")
    async def retry_camera():
        try:
            await asyncio.to_thread(runtime.retry_camera)
            return runtime.status()["camera"]
        except Exception as exc:
            raise HTTPException(503, str(exc)) from exc

    @router.post("/api/camera/exposure")
    async def set_camera_exposure(request: CameraExposureRequest):
        result = await asyncio.to_thread(runtime.set_camera_exposure, request.exposure)
        if not result.get("applied"):
            raise HTTPException(503, result.get("error") or "failed to apply exposure")
        return result

    @router.post("/api/camera/controls")
    async def set_camera_controls(request: CameraControlsRequest):
        if request.exposure is None and request.analogue_gain is None and request.frame_rate is None:
            raise HTTPException(400, "at least one camera control is required")
        result = await asyncio.to_thread(
            runtime.set_camera_controls,
            exposure=request.exposure,
            analogue_gain=request.analogue_gain,
            frame_rate=request.frame_rate,
        )
        if not result.get("applied") or result.get("verified") is False:
            raise HTTPException(503, result.get("error") or "camera controls did not verify")
        return result

    @router.get("/api/camera/profiles")
    async def camera_profiles():
        return runtime.camera_profiles_status()

    @router.post("/api/camera/profile")
    async def apply_camera_profile(request: CameraProfileRequest):
        try:
            result = await asyncio.to_thread(runtime.apply_camera_profile, request.profile_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        if not result.get("applied") or result.get("verified") is False:
            raise HTTPException(503, result.get("error") or "camera profile did not verify")
        return result

    @router.post("/api/camera/profile/save")
    async def save_camera_profile(request: CameraProfileSaveRequest):
        result = await asyncio.to_thread(
            runtime.save_camera_profile,
            request.profile_id,
            label=request.label,
            purpose=request.purpose,
            exposure=request.exposure,
            analogue_gain=request.analogue_gain,
            frame_rate=request.frame_rate,
            apply=request.apply,
        )
        if request.apply and (not result.get("applied") or result.get("verified") is False):
            raise HTTPException(503, result.get("error") or "camera profile saved but controls did not verify")
        return result

    return router
