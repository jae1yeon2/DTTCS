"""Public control API request contracts; field constraints are unchanged."""
from __future__ import annotations

from pydantic import BaseModel, Field


class PoweroffRequest(BaseModel):
    confirmation: str = Field(pattern="^POWER_OFF$")


class FlightSessionRequest(BaseModel):
    name: str | None = Field(default=None, max_length=60)
    description: str | None = Field(default=None, max_length=500)
    camera_fps: float = Field(default=15.0, ge=1, le=30)
    telemetry_hz: float = Field(default=10.0, ge=1, le=20)


class FlightSessionEventRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    details: dict = Field(default_factory=dict)
