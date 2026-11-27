"""Measured spatial envelope for the separate hover-observation profile.

The operator checklist token CLEAR_60CM is not a distance measurement.
Loading and validating this file is side-effect free and must precede BLE.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FlightEnvelope:
    source_file: str
    sha256: str
    measured_at: str
    source_note: str
    horizontal_obstacle_clearance_m: float
    protected_horizontal_radius_m: float
    tracked_horizontal_radius_m: float
    vertical_clearance_above_target_m: float
    body_propeller_radius_m: float
    position_uncertainty_m: float
    landing_overrun_allowance_m: float
    reaction_time_s: float
    maximum_horizontal_speed_mps: float
    maximum_tilt_deg: float
    hard_radius_m: float
    route4_physical_clearance_verified: bool = False
    route4_physical_clearance_operator_reported: bool = False
    route4_optical_detection_verified: bool = False

    @classmethod
    def load(cls, path: str | Path) -> "FlightEnvelope":
        source = Path(path).resolve()
        raw = source.read_bytes()
        data = json.loads(raw)
        if data.get("schema") != "drone-mocap.measured-flight-envelope.v1":
            raise ValueError("flight envelope schema missing or unsupported")
        def number(name: str) -> float:
            value = data.get(name)
            if isinstance(value, bool) or value is None:
                raise ValueError(f"flight envelope {name} is not measured")
            try:
                result = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"flight envelope {name} is invalid") from exc
            if not math.isfinite(result) or result <= 0:
                raise ValueError(f"flight envelope {name} must be positive finite")
            return result
        fields = {name: number(name) for name in (
            "horizontal_obstacle_clearance_m", "protected_horizontal_radius_m",
            "tracked_horizontal_radius_m", "vertical_clearance_above_target_m",
            "body_propeller_radius_m", "position_uncertainty_m",
            "landing_overrun_allowance_m", "reaction_time_s",
            "maximum_horizontal_speed_mps", "maximum_tilt_deg",
        )}
        measured_at = str(data.get("measured_at") or "").strip()
        source_note = str(data.get("source_note") or "").strip()
        if not measured_at or not source_note:
            raise ValueError("flight envelope measurement time and source are required")
        if fields["body_propeller_radius_m"] < 0.07:
            raise ValueError("body/propeller radius below conservative Crazyflie 2.1 extent")
        if fields["position_uncertainty_m"] < 0.01:
            raise ValueError("position uncertainty allowance below 1 cm")
        if fields["landing_overrun_allowance_m"] < 0.05:
            raise ValueError("landing overrun allowance below conservative 5 cm")
        # The optical bound is already a *marker-center* radius: the four LED
        # offsets were projected individually. Subtract propeller extent only
        # from the physical obstacle/net bound, not from optical coverage.
        physical_center_radius = min(
            fields["horizontal_obstacle_clearance_m"],
            fields["protected_horizontal_radius_m"],
        ) - fields["body_propeller_radius_m"]
        hard_radius = min(
            physical_center_radius, fields["tracked_horizontal_radius_m"]
        ) - (fields["position_uncertainty_m"]
             + fields["landing_overrun_allowance_m"])
        if not 0.08 < hard_radius < 0.5:
            raise ValueError("measured envelope leaves no bounded 8 cm observation radius")
        if fields["vertical_clearance_above_target_m"] < 0.20:
            raise ValueError("insufficient measured vertical clearance above target")
        if fields["reaction_time_s"] < 0.4:
            raise ValueError("reaction-time allowance shorter than last measured BLE land response")
        if not 0.05 <= fields["maximum_horizontal_speed_mps"] <= 0.5:
            raise ValueError("horizontal speed limit outside bounded observation range")
        if not 3.0 <= fields["maximum_tilt_deg"] <= 20.0:
            raise ValueError("tilt limit outside bounded observation range")
        return cls(str(source), hashlib.sha256(raw).hexdigest(), measured_at,
                   source_note, **fields, hard_radius_m=hard_radius,
                   route4_physical_clearance_verified=(
                       data.get("route4_physical_clearance_verified") is True),
                   route4_physical_clearance_operator_reported=(
                       data.get("route4_physical_clearance_operator_reported") is True),
                   route4_optical_detection_verified=(
                       data.get("route4_optical_detection_verified") is True))


def observation_authorization_conditions(envelope: FlightEnvelope, *,
                                         lift_m: float, takeoff_s: float,
                                         observe_s: float, land_s: float) -> dict:
    """Bind the expanded authorization to the exact envelope and mission clock."""
    return {
        "envelope_sha256": envelope.sha256,
        "hard_radius_m": round(envelope.hard_radius_m, 6),
        "performance_warning_m": 0.06,
        "lift_m": round(lift_m, 6),
        "takeoff_s": round(takeoff_s, 6),
        "observe_s": round(observe_s, 6),
        "land_s": round(land_s, 6),
    }
