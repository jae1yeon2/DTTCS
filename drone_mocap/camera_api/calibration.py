"""Existing calibration HTTP adapters; domain behavior remains in MocapRuntime."""
from __future__ import annotations

import asyncio
from fastapi import APIRouter, HTTPException
import cv2
from fastapi.responses import FileResponse
from .schemas import CheckerboardRequest, SetupTargetRequest, TrackingTargetRequest, ActiveMarkerIdentityRequest
from .schemas import SavedCalibrationRequest


def create_router(runtime):
    router = APIRouter()

    @router.post("/api/calibration/settings")
    async def calibration_settings(request: CheckerboardRequest):
        try:
            runtime.update_checkerboard(
                request.columns_inner_corners,
                request.rows_inner_corners,
                request.square_spacing,
                request.spacing_unit,
            )
            return runtime.calibration_session.status()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post("/api/setup/target")
    async def setup_target(request: SetupTargetRequest):
        values = None
        if request.target == "aruco" and request.markers_x is not None:
            required = {
                "markers_x": request.markers_x,
                "markers_y": request.markers_y,
                "marker_length": request.marker_length,
                "marker_separation": request.marker_separation,
                "spacing_unit": request.spacing_unit,
                "dictionary": request.dictionary,
                "first_marker_id": request.first_marker_id,
                "border_bits": request.border_bits,
                "id_layout": request.id_layout,
                "corner_order_shift": request.corner_order_shift,
            }
            missing = [key for key, value in required.items() if value is None]
            if missing:
                raise HTTPException(400, f"custom ArUco profile is missing: {', '.join(missing)}")
            values = required
        elif request.target == "checkerboard" and request.columns_inner_corners is not None:
            required = {
                "columns_inner_corners": request.columns_inner_corners,
                "rows_inner_corners": request.rows_inner_corners,
                "square_spacing": request.square_spacing,
                "spacing_unit": request.spacing_unit,
            }
            missing = [key for key, value in required.items() if value is None]
            if missing:
                raise HTTPException(400, f"custom Checkerboard profile is missing: {', '.join(missing)}")
            values = required
        try:
            return runtime.configure_setup_target(
                request.scope,
                request.target,
                request.profile_id,
                values,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/tracking/target")
    async def tracking_target(request: TrackingTargetRequest):
        try:
            return runtime.set_tracking_target(request.target)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/tracking/active-marker/profile")
    async def active_marker_identity_profile(request: ActiveMarkerIdentityRequest):
        try:
            return runtime.set_active_marker_identity_profile(request.profile)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post("/api/calibration/capture")
    async def calibration_capture():
        try:
            return await asyncio.to_thread(runtime.capture_calibration_sample)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/calibration/session/new")
    async def calibration_new_session():
        try:
            return runtime.start_new_calibration_session()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/calibration/solve")
    async def calibration_solve():
        try:
            return runtime.start_calibration_solve()
        except (RuntimeError, cv2.error) as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get('/api/calibration/progress')
    async def calibration_progress():
        return runtime.calibration_compute_status()

    @router.get('/api/calibration/progress/log')
    async def calibration_progress_log():
        job=getattr(runtime,'_calculation_job',None)
        if job is not None and job.snapshot()['busy']:
            raise HTTPException(409,'계산 중에는 화면 로그를 확인하세요. 파일 다운로드는 계산 종료 후 가능합니다.')
        path=None if job is None or job.directory is None else job.directory/'events.jsonl'
        if path is None or not path.is_file():
            raise HTTPException(404,'저장된 계산 로그가 없습니다')
        return FileResponse(path,media_type='application/x-ndjson',filename=job.job_id+'_events.jsonl')

    @router.post("/api/calibration/save")
    async def calibration_save():
        try:
            runtime.save_calibration()
            return runtime.calibration_summary()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/calibration/apply")
    async def calibration_apply():
        try:
            return runtime.apply_calibration_candidate()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/calibration/load")
    async def calibration_load():
        try:
            return runtime.load_calibration()
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/api/calibration/library")
    async def saved_calibrations():
        return await asyncio.to_thread(runtime.saved_calibrations)

    @router.post("/api/calibration/library/load")
    async def load_saved_calibration(request: SavedCalibrationRequest):
        try:
            return await asyncio.to_thread(runtime.load_saved_calibration, request.id)
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/world/candidates/retain-current")
    async def retain_current_world_candidate():
        try:
            return await asyncio.to_thread(runtime.retain_current_world_candidate)
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/world/candidates/{candidate_id}/apply")
    async def set_world_origin(candidate_id: str):
        try:
            return runtime.set_world_origin(candidate_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/api/world/candidates/{candidate_id}/image/{camera_id}")
    async def world_candidate_image(candidate_id: str, camera_id: str):
        try:
            return FileResponse(runtime.world_candidate_image_path(candidate_id, camera_id), media_type="image/png")
        except FileNotFoundError as exc:
            raise HTTPException(404, "world-origin candidate image not found") from exc

    @router.post("/api/world/reorigin")
    async def reset_world_origin():
        try:
            return runtime.reset_world_origin()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/world/candidate/reject")
    async def reject_world_origin_candidate():
        try:
            return runtime.reject_world_origin_candidate()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    return router
