"""Camera-worker request contracts; retained names/defaults/validation."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ModeRequest(BaseModel):
    mode: str


class CheckerboardRequest(BaseModel):
    columns_inner_corners: int = Field(ge=3, le=30)
    rows_inner_corners: int = Field(ge=3, le=30)
    square_spacing: float = Field(gt=0, le=1000)
    spacing_unit: str = Field(pattern="^(mm|cm|m)$")


class SetupTargetRequest(BaseModel):
    scope: str = Field(pattern="^(calibration|world|tracking)$")
    target: str = Field(pattern="^(checkerboard|aruco|active_marker|single_blob)$")
    profile_id: str = Field(default="profile_1", min_length=1, max_length=40, pattern="^[A-Za-z0-9_-]+$")
    markers_x: int | None = Field(default=None, ge=1, le=20)
    markers_y: int | None = Field(default=None, ge=1, le=20)
    marker_length: float | None = Field(default=None, gt=0, le=1000)
    marker_separation: float | None = Field(default=None, ge=0, le=1000)
    spacing_unit: str | None = Field(default=None, pattern="^(mm|cm|m)$")
    dictionary: str | None = None
    first_marker_id: int | None = Field(default=None, ge=0)
    border_bits: int | None = Field(default=None, ge=1, le=4)
    id_layout: str | None = Field(default=None, pattern="^(top_left_row_major|bottom_left_row_major)$")
    corner_order_shift: int | None = Field(default=None, ge=0, le=3)
    columns_inner_corners: int | None = Field(default=None, ge=3, le=30)
    rows_inner_corners: int | None = Field(default=None, ge=3, le=30)
    square_spacing: float | None = Field(default=None, gt=0, le=1000)


class TrackingTargetRequest(BaseModel):
    target: str = Field(pattern="^(checkerboard|aruco|active_marker|active-marker|single_blob|two_led)$")


class ActiveMarkerIdentityRequest(BaseModel):
    profile: str = Field(pattern="^(front_brightest|front_dimmest|front_off)$")


class SavedCalibrationRequest(BaseModel):
    id: str = Field(min_length=1, max_length=180)


class PoweroffRequest(BaseModel):
    confirmation: str = Field(pattern="^POWER_OFF$")


class CameraExposureRequest(BaseModel):
    exposure: int = Field(ge=1, le=65523)


class CameraControlsRequest(BaseModel):
    exposure: int | None = Field(default=None, ge=1, le=65523)
    analogue_gain: int | None = Field(default=None, ge=100, le=1590)
    frame_rate: int | None = Field(default=None, ge=1, le=45)


class CameraProfileRequest(BaseModel):
    profile_id: str = Field(min_length=1, max_length=40, pattern="^[A-Za-z0-9_-]+$")


class CameraProfileSaveRequest(BaseModel):
    profile_id: str | None = Field(default=None, min_length=1, max_length=40, pattern="^[A-Za-z0-9_-]+$")
    label: str = Field(min_length=1, max_length=80)
    purpose: str = Field(default="", max_length=200)
    exposure: int = Field(ge=1, le=65523)
    analogue_gain: int = Field(ge=100, le=1590)
    frame_rate: int = Field(ge=1, le=45)
    apply: bool = True


class CameraRecordingRequest(BaseModel):
    fps: float | None = Field(default=None, ge=1, le=45)
    experiment_name: str | None = Field(default=None, max_length=80)
    description: str | None = Field(default=None, max_length=500)
    camera_profile: str | None = Field(default=None, max_length=40, pattern="^[A-Za-z0-9_-]+$")


class TrajectoryRecordingRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=80, pattern="^[A-Za-z0-9_-]+$")
