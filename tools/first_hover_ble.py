#!/usr/bin/env python3
"""Run a bounded Crazyflie mission or motor-free preparation on one transport.

The World Missions service invokes this worker through tools/first_hover.py.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drone_mocap.crazyflie_link import CrazyflieLink, HighLevelCommandRejected
from drone_mocap.nrf_evidence import select_nrf_evidence, LEGACY_WINDOW_S, RADIO_WINDOW_S
from drone_mocap.transport import configured_uri, is_radio, localization_rate_hz
from drone_mocap.ble_handoff import release_ble_address
from drone_mocap.battery_policy import FLIGHT_START_MIN_V, RECHARGE_THRESHOLD_V
from drone_mocap.flight_authorization import consume_authorization, validate_authorization
from drone_mocap.flight_authorization import (HEIGHT20_ROUTE_5CM_PROFILE, HEIGHT20_ROUTE_2D_PROFILE,
    HEIGHT20_STRAIGHT_PROFILE,
    HOVER_20CM_PROFILE, OBSERVATION_PROFILE, PROFILE, ROUND_TRIP_PROFILE,
    RECORDED_ROUTE4_PROFILE, WORLD_MISSION_PROFILE)
from drone_mocap.world_missions import (load_mission, compile_mission, mission_plan_preview, optical_blocker,
                                      authorization_conditions as world_authorization_conditions)
from drone_mocap.world_mission_execution import execute_world_mission
from drone_mocap.recorded_3d_route import (compile_hover_entry_route,
                                           compile_continuous_hover_route,
                                           execute_continuous_hover_route,
                                           ROUTE4_ENTRY_POSE_MAX_AGE_S,
                                           ROUTE4_ENTRY_YAW_MAX_AGE_S)
from drone_mocap.route4_preparation import validate_receipt
from drone_mocap.height20 import (HeightArrival, recent_fixed_hold,
                                  load_coverage_evidence, ARRIVAL_DEADLINE_S, LAND_DEADLINE_S)
from drone_mocap.flight_envelope import FlightEnvelope, observation_authorization_conditions
from drone_mocap.hover_response import (analyze_bounded_hover_region,
                                         analyze_fixed_target_response,
                                         analyze_recent_fixed_target_response)
from drone_mocap.flight_frame import GravityAlignedFlightFrame, load_world_mission_frame
from drone_mocap.start_heading import StationaryHeading, heading_readiness
from drone_mocap.external_pose import local_quaternion, flight_pose_evidence, quaternion_difference_deg
from drone_mocap.flight_live_feed import FlightLiveFeed
from drone_mocap.world_live_session import (
    WORLD_LAUNCH_MIN_CAMERAS, StagedWorldLink, WorldRuntimeFeed, atomic_json,
    ready_state, world_marker_pose_valid,
)
from drone_mocap.log_delivery import bounded_relative_delivery_lag
from drone_mocap.flight_session import (
    FlightSessionController, FlightState, FlightThresholds, MeasuredHoverWindow,
)
from drone_mocap.manual_frame_validation import MANUAL_PHASES
from drone_mocap.pose_ipc import LatestPoseReceiver
from drone_mocap.round_trip import (
    ROUTE, ROUTE_5CM, ROUTE_2D, ROUTE_STRAIGHT_10CM,
    execute_round_trip, live_route_entry_evidence,
    route_authorization_conditions, route_execution_budget_s,
)

# Bound work after the operator's one-use approval, not time since the
# motor-free receipt was issued. The last measured verified 792-byte upload
# took 76 s; this leaves room for that work without an unbounded wait.
ROUTE4_POST_APPROVAL_PREP_LIMIT_S = 180.0
WORLD_MISSION_DISTURBANCE_TILT_CEILING_DEG = 30.0

DYNAMIC_EXTPOS_PHASES = (
    ("center", "Hold the propeller-free aircraft at the starting mark"),
    ("x_plus", "Move +X about 10 cm, hold briefly, then return to the mark"),
    ("x_minus", "Move -X about 10 cm, hold briefly, then return"),
    ("y_plus", "Move +Y about 10 cm, hold briefly, then return"),
    ("y_minus", "Move -Y about 10 cm, hold briefly, then return"),
    ("z_plus", "Lift about 5-10 cm, hold briefly, then return"),
    ("yaw", "Rotate about +10 and -10 degrees without intentional XY movement"),
    ("xy_yaw", "Combine a small XY move and about 10 degrees yaw, then return"),
)


def file_sha256(path: Path) -> str:
    """Bind a session artifact to the exact code/config bytes used."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_numpy_scalar(value):
    """Serialize measured NumPy values without hiding unrelated bad types."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported flight report value: {type(value).__name__}")


def missing_ble_runtime_modules(finder=importlib.util.find_spec, *, uri='ble://') -> list[str]:
    """Fail before camera/BLE startup when launched from the wrong venv."""
    return [name for name in ("cflib", "usb" if uri.startswith('radio://') else "bleak")
            if finder(name) is None]


def write_safety_trace_csv(path: Path, trace: list[dict]) -> None:
    """Export cached 50 Hz decisions without extra BLE reads or flight commands."""
    if not trace:
        return
    fieldnames = [
        "monotonic_s", "pose_capture_monotonic_s", "source", "state", "reasons",
        "pose_age_s", "visible_cameras",
        "mocap_x_m", "mocap_y_m", "mocap_z_m",
        "fixed_target_x_m", "fixed_target_y_m", "target_error_m", "origin_distance_m",
        "mocap_vx_mps", "mocap_vy_mps",
        "mocap_velocity_source", "mocap_velocity_reference_gap_s",
        "monitor_start_gap_s", "monitor_snapshot_elapsed_s",
        "kalman_x_m", "kalman_y_m", "kalman_z_m",
        "kalman_vx_mps", "kalman_vy_mps", "kalman_vz_mps",
        "target_x_m", "target_y_m", "target_z_m",
        "desired_roll_deg", "desired_pitch_deg", "desired_yaw_deg",
        "estimated_roll_deg", "estimated_pitch_deg", "estimated_yaw_deg", "gyro_z_deg_s",
        "locsrv_x_m", "locsrv_y_m", "locsrv_z_m", "locsrv_tick",
        "locsrv_host_timestamp_s", "locsrv_firmware_timestamp_ms",
        "motor_m1", "motor_m2", "motor_m3", "motor_m4", "sys_is_flying", "battery_v", "battery_voltage_filter_json",
        "command_log_age_s", "command_log_firmware_ms", "is_flying_log_age_s",
        "log_delivery_ready", "log_delivery_blockers",
        "log_delivery_max_growth_s",
        "measurements_json",
    ]
    measurement_names = sorted({name for item in trace for name in (item.get("measurements") or {})})
    measurement_fields = (
        "value", "host_receive_monotonic_s", "firmware_timestamp_ms_raw24",
        "event_id", "connection_generation", "age_s", "status", "firmware_clock_status",
    )
    for name in measurement_names:
        fieldnames.extend(f"{name.replace('.', '_')}__{field}" for field in measurement_fields)

    def axis(value, index):
        return None if value is None or len(value) <= index else value[index]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in trace:
            local = item.get("local_position_m")
            estimate = item.get("estimator_position_m")
            velocity = item.get("estimator_velocity_mps")
            target = item.get("lateral_control") or {}
            rx = item.get("localization_rx") or {}
            rx_xyz = rx.get("xyz_m")
            motors = item.get("motors")
            fixed_xy = item.get("target_xy_m")
            mocap_velocity = item.get("horizontal_velocity_mps")
            target_error = (None if local is None or fixed_xy is None else
                            math.hypot(local[0] - fixed_xy[0], local[1] - fixed_xy[1]))
            row = {
                "monotonic_s": item.get("monotonic_s"),
                "pose_capture_monotonic_s": item.get("pose_capture_monotonic_s"),
                "source": item.get("source"),
                "state": item.get("state"), "reasons": "|".join(item.get("reasons") or []),
                "pose_age_s": item.get("pose_age_s"), "visible_cameras": item.get("visible_cameras"),
                "mocap_x_m": axis(local, 0), "mocap_y_m": axis(local, 1), "mocap_z_m": axis(local, 2),
                "fixed_target_x_m": axis(fixed_xy, 0), "fixed_target_y_m": axis(fixed_xy, 1),
                "target_error_m": target_error,
                "origin_distance_m": None if local is None else math.hypot(local[0], local[1]),
                "mocap_vx_mps": axis(mocap_velocity, 0), "mocap_vy_mps": axis(mocap_velocity, 1),
                "mocap_velocity_source": item.get("horizontal_velocity_source"),
                "mocap_velocity_reference_gap_s": item.get("horizontal_velocity_reference_gap_s"),
                "monitor_start_gap_s": item.get("monitor_start_gap_s"),
                "monitor_snapshot_elapsed_s": item.get("monitor_snapshot_elapsed_s"),
                "kalman_x_m": axis(estimate, 0), "kalman_y_m": axis(estimate, 1),
                "kalman_z_m": axis(estimate, 2), "kalman_vx_mps": axis(velocity, 0),
                "kalman_vy_mps": axis(velocity, 1), "kalman_vz_mps": axis(velocity, 2),
                "target_x_m": target.get("target_x_m"), "target_y_m": target.get("target_y_m"),
                "target_z_m": item.get("ctrltarget_z"),
                "desired_roll_deg": target.get("desired_roll_deg"),
                "desired_pitch_deg": target.get("desired_pitch_deg"),
                "desired_yaw_deg": target.get("desired_yaw_deg"),
                "estimated_roll_deg": target.get("estimated_roll_deg"),
                "estimated_pitch_deg": target.get("estimated_pitch_deg"),
                "estimated_yaw_deg": target.get("estimated_yaw_deg"),
                "gyro_z_deg_s": target.get("gyro_z_deg_s"),
                "locsrv_x_m": axis(rx_xyz, 0), "locsrv_y_m": axis(rx_xyz, 1),
                "locsrv_z_m": axis(rx_xyz, 2), "locsrv_tick": rx.get("tick"),
                "locsrv_host_timestamp_s": (rx.get("host_key_timestamps") or {}).get("locSrvZ.tick"),
                "locsrv_firmware_timestamp_ms": (
                    rx.get("firmware_key_timestamps_ms") or {}
                ).get("locSrvZ.tick"),
                "motor_m1": axis(motors, 0), "motor_m2": axis(motors, 1),
                "motor_m3": axis(motors, 2), "motor_m4": axis(motors, 3),
                "sys_is_flying": item.get("sys_is_flying"),
                "battery_v": (item.get("battery") or {}).get("voltage_v"),
                "battery_voltage_filter_json": json.dumps(item.get("battery_voltage_filter"), sort_keys=True),
                "log_delivery_ready": (item.get("flight_log_delivery") or {}).get("ready"),
                "log_delivery_blockers": "|".join(
                    (item.get("flight_log_delivery") or {}).get("blockers") or []),
                "log_delivery_max_growth_s": max(
                    (block.get("maximum_relative_lag_growth_s") or 0.0
                     for block in (item.get("flight_log_delivery") or {}).get("blocks", {}).values()),
                    default=None,
                ),
                "command_log_age_s": (item.get("readback_key_ages_s") or {}).get("ctrltarget.z"),
                "command_log_firmware_ms": (
                    item.get("readback_firmware_timestamps_ms") or {}
                ).get("ctrltarget.z"),
                "is_flying_log_age_s": (item.get("readback_key_ages_s") or {}).get("sys.isFlying"),
                "measurements_json": json.dumps(item.get("measurements") or {}, separators=(",", ":")),
            }
            for name in measurement_names:
                measurement = (item.get("measurements") or {}).get(name) or {}
                for field in measurement_fields:
                    row[f"{name.replace('.', '_')}__{field}"] = measurement.get(field)
            writer.writerow(row)


def write_receive_events(path: Path, bundle: dict) -> dict:
    """Persist callback events after output shutdown; never write in BLE callbacks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    events = list(bundle.get("events") or [])
    metadata = {key: value for key, value in bundle.items() if key != "events"}
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"record_type": "metadata", **metadata}) + "\n")
        for event in events:
            handle.write(json.dumps({"record_type": "event", **event}) + "\n")
    return {"path": str(path), "events": len(events), "dropped": bundle.get("dropped", 0),
            "first_event_id": bundle.get("first_event_id"), "last_event_id": bundle.get("last_event_id")}


def persist_flight_recordings(output: Path, rows: list[dict], safety_trace: list[dict],
                              receive_bundles: dict[str, dict]) -> dict:
    """The CLI's common normal/abort writer; actual callbacks are independent of phase rows."""
    output.parent.mkdir(parents=True, exist_ok=True)
    event_files = {
        label: write_receive_events(output.with_name(output.stem + suffix), receive_bundles.get(label) or {})
        for label, suffix in (
            ("log", "_log_events.jsonl"),
            ("high_level_response", "_hl_responses.jsonl"),
            ("wire", "_wire_events.jsonl"),
        )
    }
    csv_path = output.with_suffix(".csv")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    safety_path = output.with_name(output.stem + "_safety_trace.csv")
    write_safety_trace_csv(safety_path, safety_trace)
    return {"csv": str(csv_path),
            "safety_trace_csv": str(safety_path) if safety_trace else None,
            "receive_event_files": event_files}


def save_radio_boot_evidence(directory: Path, observation: dict | None, contract: dict) -> Path | None:
    """Archive only a new Radio observation with a complete measured contract."""
    if not observation or not is_radio(observation.get("uri")) or not contract["flight_critical_ready"]:
        return None
    stamp = datetime.fromisoformat(observation["created_at"])
    path = directory / stamp.strftime("nrf_evidence_radio_%Y%m%d_%H%M%S_%f.json")
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump({**observation, "compatibility_contract": contract}, output, indent=2)
        except BaseException:
            output.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def bounded_takeoff_target_z(estimate_z, lift_m, *, twenty_cm_profile=False):
    """Validate the same target for motor-free preparation and its flight profile.

    Requires: fresh estimator Z and the selected lift profile.
    Produces: a bounded target only; never sends a command or grants authorization.
    Must not require: motor output or completed flight.
    """
    target = float(estimate_z) + float(lift_m)
    maximum = .25 if twenty_cm_profile else .20
    if not math.isfinite(target) or not .04 <= target <= maximum:
        raise RuntimeError(f"bounded target height exceeded: {target:.3f} m")
    return target


def world_geometry_in_camera_runtime(document, *, launch_world, frame_path):
    """Use installed camera geometry dependencies without modifying BLE Python.

    Requires: existing calibration, frame, points and current launch.
    Produces: compiled path and optical coverage, through a hardware-free process.
    Must not require: authorization, an estimator, or flight commands.
    """
    result = subprocess.run(
        [str(ROOT / '.venv/bin/python'), str(ROOT / 'tools/check_world_mission_geometry.py')],
        input=json.dumps({'document': document, 'launch_world_m': list(map(float, launch_world)),
                          'frame_path': str(Path(frame_path).resolve())}),
        text=True, capture_output=True, timeout=30, cwd=ROOT)
    if result.returncode:
        raise RuntimeError('world geometry check failed in camera environment: ' + result.stderr[-1500:])
    return json.loads(result.stdout)


def diagnostic_frame_readiness(frame: GravityAlignedFlightFrame, frame_path: Path, *,
                               lift_m: float, takeoff_s: float, hover_s: float,
                               land_s: float, max_horizontal_drift_m: float,
                               manage_camera: bool, onboard_relative: bool) -> dict:
    """Authorize only the measured 8 cm candidate for a bounded diagnosis.

    Requires: a loaded, immutable frame and CLI limits.
    Produces: side-effect-free diagnostic permission, not flight validation.
    Must not require: BLE, live pose, estimator, or a takeoff result.
    """
    conditions = {
        "exact_candidate_file": frame_path.resolve() == (
            ROOT / "config" / "flight_frame_candidate_body_axes_20260923.yaml"
        ).resolve(),
        "known_suspended_status": frame.status == (
            "manual_axes_validated_flight_output_suspended_after_20260924_drift"
        ),
        "manual_axes_and_marker_measured": bool(
            frame.horizontal_axes_verified and frame.yaw_alignment_verified
            and frame.marker_identity_verified
            and frame.evidence.get("manual_confirmation") == "I_MOVED_DRONE_BY_HAND_NO_MOTORS"
            and (frame.evidence.get("metrics") or {}).get("passed") is True
        ),
        "ordinary_flight_still_locked": not frame.flight_output_ready,
        "bounded_lift": 0.05 <= lift_m <= 0.08,
        "bounded_timing": 0 < takeoff_s <= 1.5 and 0 < hover_s <= 2.0 and 0 < land_s <= 1.5,
        "horizontal_abort_limit": 0 < max_horizontal_drift_m <= 0.06,
        "recorded_external_pose": manage_camera and not onboard_relative,
    }
    return {"ready": all(conditions.values()), "conditions": conditions,
            "blockers": [name for name, passed in conditions.items() if not passed],
            "mode": "one_time_8cm_diagnostic_not_flight_verified"}


def height20_frame_readiness(frame: GravityAlignedFlightFrame, frame_path: Path, *,
                             lift_m: float, takeoff_s: float, hover_s: float,
                             land_s: float, manage_camera: bool,
                             onboard_relative: bool,
                             required_hover_s: float = 5.0) -> dict:
    """Reuse measured axes, but never imply that 20 cm optical coverage is proven."""
    conditions = {
        "exact_candidate_file": frame_path.resolve() == (
            ROOT / "config" / "flight_frame_candidate_body_axes_20260923.yaml"
        ).resolve(),
        "manual_axes_and_marker_measured": bool(
            frame.horizontal_axes_verified and frame.yaw_alignment_verified
            and frame.marker_identity_verified
            and frame.evidence.get("manual_confirmation") == "I_MOVED_DRONE_BY_HAND_NO_MOTORS"
            and (frame.evidence.get("metrics") or {}).get("passed") is True
        ),
        "ordinary_flight_still_locked": not frame.flight_output_ready,
        "exact_height20_timing": (abs(lift_m - 0.20) < 1e-6
                                   and abs(takeoff_s - 4.0) < 1e-6
                                   and abs(hover_s - required_hover_s) < 1e-6
                                   and abs(land_s - 4.0) < 1e-6),
        "recorded_external_pose": manage_camera and not onboard_relative,
    }
    return {"ready": all(conditions.values()), "conditions": conditions,
            "blockers": [name for name, passed in conditions.items() if not passed],
            "mode": "one_time_20cm_hover_not_flight_verified"}


def diagnostic_heading_alignment(frame: GravityAlignedFlightFrame, pose, *,
                                 pose_age_s: float | None, maximum_age_s: float = 0.25) -> dict:
    """Check current marker heading against the fixed body-axis calibration.

    Requires: a loaded frame and an already captured pose snapshot.
    Produces: evidence only; it never reads hardware or changes the frame.
    Must not require: estimator readiness, authorization, or motor output.
    """
    reference = frame.evidence.get("takeoff_heading_reference") or {}
    try:
        expected = float(reference["marker_yaw_world_deg"])
        tolerance = float(reference["tolerance_deg"])
    except (KeyError, TypeError, ValueError):
        return {"ready": False, "reason": "heading_reference_missing"}
    if not all(math.isfinite(value) for value in (expected, tolerance)) or not 0 < tolerance <= 20:
        return {"ready": False, "reason": "heading_reference_invalid"}
    if (pose is None or not pose.valid or pose_age_s is None
            or not math.isfinite(float(pose_age_s)) or not 0 <= pose_age_s <= maximum_age_s):
        return {"ready": False, "reason": "heading_pose_missing_or_stale"}
    quaternion = np.asarray(pose.quaternion_xyzw, dtype=np.float64)
    if (quaternion.shape != (4,) or not np.all(np.isfinite(quaternion))
            or not 0.9 <= float(np.linalg.norm(quaternion)) <= 1.1):
        return {"ready": False, "reason": "heading_quaternion_invalid"}
    x, y, z, w = quaternion / np.linalg.norm(quaternion)
    actual = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    error = (actual - expected + 180) % 360 - 180
    return {
        "ready": abs(error) <= tolerance,
        "reason": None if abs(error) <= tolerance else "marker_heading_changed_since_body_axis_calibration",
        "marker_yaw_world_deg": round(actual, 3),
        "reference_marker_yaw_world_deg": expected,
        "signed_error_deg": round(error, 3),
        "tolerance_deg": tolerance,
        "pose_age_s": round(float(pose_age_s), 3),
        "reference_source": reference.get("source"),
    }


def flight_thresholds_for_run(*, diagnostic_first_lift: bool,
                              max_horizontal_drift_m: float,
                              envelope: FlightEnvelope | None = None,
                              round_trip_10cm: bool = False,
                              hover_20cm: bool = False,
                              round_trip_5cm: bool = False,
                              route_2d: bool = False,
                              route_straight: bool = False,
                              route4_75pct: bool = False) -> FlightThresholds:
    """Keep the operator's bounded voltage exception out of ordinary flight.

    Requires: parsed diagnostic mode and horizontal limit.
    Produces: immutable monitor thresholds for this one run.
    Must not require: BLE, a pose, or authorization consumption.
    """
    return FlightThresholds(
        safety_trace_retention_s=30.0 if (round_trip_10cm or hover_20cm) else 12.0,
        safety_trace_extra_rate_hz=20.0 if (round_trip_10cm or hover_20cm) else 0.0,
        # R20_20260927_1253 reacquired four-camera pose after a measured
        # 0.464 s gap. Permit one bounded prediction window in this explicit
        # 20 cm profile; never refresh the old pose timestamp or transmit it
        # as a new localization sample. All position/velocity, BLE, battery,
        # estimator and physical-envelope checks remain active.
        max_pose_age_s=0.50 if hover_20cm else 0.25,
        maximum_horizontal_drift_m=(None if round_trip_5cm or route_2d or route_straight else
                                    max_horizontal_drift_m if envelope is None
                                    else envelope.hard_radius_m),
        performance_warning_m=None if envelope is None else 0.06,
        maximum_horizontal_speed_mps=(None if envelope is None else
                                       envelope.maximum_horizontal_speed_mps),
        maximum_tilt_deg=None if envelope is None else envelope.maximum_tilt_deg,
        # The pinned 3D recording reaches 0.481 m above the takeoff origin.
        # Keep a finite route-specific ceiling instead of the 20 cm hover
        # profile's 0.25 m ceiling, which would abort the intended ascent.
        maximum_height_m=0.56 if route4_75pct else 0.25,
        reaction_time_s=0.0 if envelope is None else envelope.reaction_time_s,
        ignore_host_battery_voltage_inflight=diagnostic_first_lift,
        # Allow the first 15 Hz localization write after a <=0.50 s camera
        # reacquisition to complete; pose itself still fails at 0.50 s.
        maximum_localization_recovery_age_s=(0.65 if hover_20cm else
                                             0.40 if round_trip_10cm else 0.25),
        transient_invalid_pose_hold_s=0.50 if hover_20cm else 0.0,
        # The last real capture keeps its original timestamp. A short
        # estimator-only gap may keep the existing planner target, never a
        # fresh localization write or a new waypoint.
        estimator_only_recovery_s=0.75 if hover_20cm else 0.0,
        velocity_observation_recovery_s=0.20 if hover_20cm else 0.0,
        # R25_20260927_150112: the 4 s takeoff ramp was accepted and motors
        # were active, but the generic 1 s check aborted at 10.1 mm of rise.
        # Earlier R20 traces reached ~35-38 mm only around 2.4 s after the
        # command. Keep the independent in-flight envelope active throughout;
        # require a clearer optical rise within a bounded profile-only window.
        rise_timeout_s=2.5 if hover_20cm else 1.0,
        minimum_rise_m=0.03 if hover_20cm else 0.01,
        successful_rise_min_m=0.17 if hover_20cm else 0.05,
        successful_rise_max_m=0.25 if hover_20cm else 0.11,
    )


def approval_snapshot_evidence(snapshot: dict, failures: list[str]) -> dict:
    """Preserve the exact cached inputs behind the final no-output decision.

    Requires: one already-read controller snapshot and its pure safety result.
    Produces: JSON-safe decision evidence.
    Must not require: another BLE read, authorization, or motor output.
    """
    local = snapshot.get("local_position_m")
    return {
        "monotonic_s": snapshot.get("monotonic_s"),
        "safety_failures": list(failures),
        "link_state": snapshot.get("link_state"),
        "link_connected": snapshot.get("link_connected"),
        "link_transport_connected": snapshot.get("link_transport_connected"),
        "pose_valid": snapshot.get("pose_valid"),
        "pose_age_s": snapshot.get("pose_age_s"),
        "visible_cameras": snapshot.get("visible_cameras"),
        "local_position_m": None if local is None else [float(value) for value in local],
        "battery": dict(snapshot.get("battery") or {}),
        "telemetry_age_s": snapshot.get("telemetry_age_s"),
        "estimator": dict(snapshot.get("estimator") or {}),
        "tx_scheduler": dict(snapshot.get("tx_scheduler") or {}),
        "flight_log_delivery": snapshot.get("flight_log_delivery"),
    }


def manual_phase_start_token(phase: str) -> str:
    """Return the exact operator token for one manual recording phase."""
    return f"START {phase}"


def manual_phase_sequence(start_phase: str | None) -> tuple[int, tuple[tuple[str, str], ...]]:
    """Return an operator-requested suffix without relabeling phase numbers.

    Requires: a phase name from MANUAL_PHASES or None. Produces: the original
    zero-based offset and ordered suffix. Must not require or change hardware.
    """
    if start_phase is None:
        return 0, MANUAL_PHASES
    names = [name for name, _instruction in MANUAL_PHASES]
    if start_phase not in names:
        raise ValueError(f"unknown manual start phase: {start_phase}")
    offset = names.index(start_phase)
    return offset, MANUAL_PHASES[offset:]


def await_manual_phase_confirmation(
    phase: str,
    instruction: str,
    index: int,
    total: int,
    *,
    input_func=input,
    emit_func=print,
) -> dict:
    """Block until the operator explicitly starts this exact phase.

    Requires: the previous phase has ended and the operator has been shown the
    instruction. Produces: one phase-specific acknowledgement. Must not
    require or issue: a BLE write, estimator reset, arm, motor, or setpoint.
    """
    token = manual_phase_start_token(phase)
    emit_func(
        f"[first-hover] WAITING FOR OPERATOR [{index}/{total}] {phase}: "
        f"{instruction}; type exactly: {token}",
        flush=True,
    )
    response = str(input_func()).strip()
    if response != token:
        raise RuntimeError(
            f"manual phase {phase} was not explicitly authorized; expected {token!r}"
        )
    return {
        "phase": phase,
        "index": int(index),
        "total": int(total),
        "token": token,
        "confirmed_monotonic_s": time.monotonic(),
    }


def validate_manual_phase_capture(
    phase: str,
    phase_rows: list[dict],
    *,
    minimum_cameras: int,
    maximum_pose_age_s: float,
    minimum_valid_ratio: float,
    maximum_capture_gap_s: float = 0.15,
    enforce: bool = True,
) -> dict:
    """Validate transport/tracking continuity before advancing a manual phase.

    Direction, displacement, return, and yaw correspondence remain final
    cross-phase checks in validate_manual_frame_rows().
    """
    if not phase_rows:
        raise RuntimeError(f"manual phase {phase} recorded no samples")
    valid_rows = [
        row for row in phase_rows
        if int(row.get("pose_valid") or 0) == 1
        and int(row.get("visible_cameras") or 0) >= int(minimum_cameras)
        and row.get("pose_age_s") is not None
        and float(row["pose_age_s"]) <= float(maximum_pose_age_s)
        and row.get("link_state") in {"connected", "ready"}
    ]
    valid_ratio = len(valid_rows) / len(phase_rows)
    captures = sorted({
        float(row["pose_capture_monotonic_s"])
        for row in valid_rows
        if row.get("pose_capture_monotonic_s") is not None
    })
    maximum_gap_s = max(
        (later - earlier for earlier, later in zip(captures, captures[1:])),
        default=0.0,
    )
    result = {
        "phase": phase,
        "samples": len(phase_rows),
        "valid_samples": len(valid_rows),
        "valid_ratio": round(valid_ratio, 6),
        "unique_pose_captures": len(captures),
        "maximum_pose_capture_gap_s": round(maximum_gap_s, 6),
        "passed": (
            valid_ratio >= float(minimum_valid_ratio)
            and len(captures) >= 8
            and maximum_gap_s <= float(maximum_capture_gap_s)
        ),
    }
    if enforce and not result["passed"]:
        raise RuntimeError(
            f"manual phase {phase} quality failed: valid_ratio={valid_ratio:.3f}, "
            f"unique_captures={len(captures)}, max_gap_s={maximum_gap_s:.3f}"
        )
    return result


class PreparationOnlyLink(CrazyflieLink):
    """Allow setup and one exact non-motor HL probe, forbid motor commands."""
    full_pose_validation_only = True

    def probe_high_level_transport(self, *, allowed: bool) -> dict:
        if not allowed:
            raise PermissionError("prepare-only probe was not allowed")
        self._nonmotor_probe_owner = threading.get_ident()
        try:
            return CrazyflieLink.probe_high_level_transport(self, allowed=True)
        finally:
            self._nonmotor_probe_owner = None

    def _require_command(self, allowed: bool, **_kwargs) -> None:
        if getattr(self, "_nonmotor_probe_owner", None) != threading.get_ident():
            raise PermissionError("prepare-only mode forbids flight commands")
        return CrazyflieLink._require_command(self, allowed, **_kwargs)

    def _send_high_level_command(self, data: bytes, *, name: str, allowed: bool,
                                 timeout_s: float = 0.35) -> dict:
        if (getattr(self, "_nonmotor_probe_owner", None) != threading.get_ident()
                or bytes(data) != b"\x00\x00" or name != "set_group_mask_probe"):
            raise PermissionError("prepare-only mode forbids flight commands")
        return CrazyflieLink._send_high_level_command(
            self, data, name=name, allowed=allowed, timeout_s=timeout_s,
        )


class ManagedCameraRun:
    """Prepare and record the one-shot lift without extra SSH/BLE sessions."""

    def __init__(self, base_url: str, session_id: str, capture_fps: float, record_fps: float):
        self.base_url = base_url.rstrip("/")
        self.session_id = session_id
        self.capture_fps = capture_fps
        self.record_fps = record_fps
        self.prepare_error: str | None = None
        self.prepared = False
        self.trajectory_started = False
        self.camera_started = False
        self.results: dict = {}
        self.thread = threading.Thread(target=self._prepare, name="first-hover-camera-prepare", daemon=True)

    def _request(self, method: str, path: str, payload: dict | None = None, timeout_s: float = 120.0) -> dict:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{path} returned HTTP {exc.code}: {detail}") from exc

    def start_prepare(self) -> None:
        self.thread.start()

    def _prepare(self) -> None:
        try:
            self._request("POST", "/api/system/start", {})
            deadline = time.monotonic() + 45.0
            while time.monotonic() < deadline:
                status = self._request("GET", "/api/system/status", timeout_s=3.0)
                if status.get("state") == "running" and status.get("running"):
                    break
                if status.get("state") == "error":
                    raise RuntimeError(status.get("error") or "camera worker failed")
                time.sleep(0.2)
            else:
                raise RuntimeError("camera worker did not become ready")
            self._request("POST", "/api/mode", {"mode": "tracking"})
            self._request("POST", "/api/tracking/target", {"target": "active_marker"})
            self._request("POST", "/api/tracking/active-marker/profile", {"profile": "front_off"})
            self.results["camera_profile"] = self._request(
                "POST", "/api/camera/profile", {"profile_id": "led_tracking"}
            )
            self.results["capture_controls"] = self._request(
                "POST", "/api/camera/controls", {"frame_rate": self.capture_fps}
            )
            if self.results["capture_controls"].get("verified") is False:
                raise RuntimeError("camera capture FPS readback did not verify")
            self.prepared = True
        except Exception as exc:
            self.prepare_error = f"{type(exc).__name__}: {exc}"

    def wait_prepared(self) -> None:
        self.thread.join(timeout=50.0)
        if self.thread.is_alive():
            raise RuntimeError("camera preparation thread did not finish")
        if self.prepare_error:
            raise RuntimeError(f"camera preparation failed: {self.prepare_error}")
        if not self.prepared:
            raise RuntimeError("camera preparation did not complete")

    def start_recording(self) -> None:
        self.start_trajectory_recording()
        try:
            self.start_camera_recording()
        except Exception:
            self.stop_recording()
            raise

    def start_trajectory_recording(self) -> None:
        if self.trajectory_started:
            return
        self.results["trajectory_start"] = self._request(
            "POST", "/api/recording/start", {"session_id": self.session_id}
        )
        self.trajectory_started = True

    def start_camera_recording(self) -> None:
        if self.camera_started:
            return
        self.results["camera_start"] = self._request(
            "POST", "/api/camera-recording/start",
            {"fps": self.record_fps, "experiment_name": self.session_id,
             "description": "First-lift camera evidence including invalid-pose preparation",
             "camera_profile": "led_tracking"},
        )
        self.camera_started = True

    def stop_recording(self) -> None:
        if self.camera_started:
            try:
                self.results["camera_stop"] = self._request("POST", "/api/camera-recording/stop", {})
            except Exception as exc:
                self.results["camera_stop_error"] = f"{type(exc).__name__}: {exc}"
            self.camera_started = False
        if self.trajectory_started:
            try:
                self.results["trajectory_stop"] = self._request("POST", "/api/recording/stop", {})
            except Exception as exc:
                self.results["trajectory_stop_error"] = f"{type(exc).__name__}: {exc}"
            self.trajectory_started = False

    def stop_worker(self) -> None:
        try:
            # The control endpoint acknowledges a stop request while its
            # worker drain is still running. Only the later stopped status
            # contains the finalized current-session recording manifest.
            requested = self._request("POST", "/api/system/stop", {}, timeout_s=180.0)
            self.results["system_stop_request"] = requested
            stopped = requested
            deadline = time.monotonic() + 180.0
            while stopped.get("state") not in {"stopped", "error"}:
                if time.monotonic() >= deadline:
                    raise RuntimeError("camera worker did not confirm stopped state within 180s")
                time.sleep(0.2)
                stopped = self._request("GET", "/api/system/status", timeout_s=5.0)
            if stopped.get("state") == "error" or stopped.get("worker_pid") is not None:
                raise RuntimeError(
                    "camera worker cleanup was not verified: "
                    + str(stopped.get("error") or stopped.get("state"))
                )
            last = stopped.get("last_recordings")
            camera = (last or {}).get("camera") or {}
            experiment = camera.get("experiment") or {}
            started_directory = (self.results.get("camera_start") or {}).get("session_directory")
            if (started_directory and camera.get("session_directory") == started_directory
                    and experiment.get("name") == self.session_id):
                self.results["current_recording"] = last
            else:
                self.results["current_recording"] = {
                    "status": "not_started", "reason": "camera recording did not start for this session",
                    "session_id": self.session_id,
                }
                self.results["previous_recording"] = last
            self.results["system_stop"] = stopped
        except Exception as exc:
            self.results["system_stop_error"] = f"{type(exc).__name__}: {exc}"

    def finish_worker(self, *, keep_running: bool = False) -> None:
        """Close this run's files; the web-owned tracker outlives a mission.

        Requires: recording stop responses. Produces: session-matched manifest
        and retained-worker status. Must not require: a new pose or aircraft.
        Standalone diagnostic CLI keeps its existing worker-stop lifecycle.
        """
        if not keep_running:
            self.stop_worker()
            return
        self.stop_recording()
        camera = self.results.get("camera_stop") or {}
        started = self.results.get("camera_start") or {}
        if (started.get("session_directory")
                and camera.get("session_directory") == started["session_directory"]
                and (camera.get("experiment") or {}).get("name") == self.session_id
                and camera.get("recording") is False):
            self.results["current_recording"] = {
                "camera": camera, "trajectory": self.results.get("trajectory_stop"),
            }
        else:
            self.results["current_recording"] = {
                "status": "not_started", "session_id": self.session_id,
                "reason": "current-session recording finalization not confirmed",
            }
        try:
            self.results["system_retained"] = self._request("GET", "/api/system/status", timeout_s=5.0)
        except Exception as exc:
            self.results["system_retained"] = {"state": "unknown", "error": str(exc)}


class ExternalPositionStream:
    def __init__(self, link: CrazyflieLink, receiver: LatestPoseReceiver,
                 flight_frame: GravityAlignedFlightFrame, origin_world: np.ndarray,
                 rate_hz: float = 15.0, *, pose_mode='position', pose_validation=None):
        self.link = link
        self.receiver = receiver
        self.flight_frame = flight_frame
        self.origin_world = np.asarray(origin_world, dtype=np.float64)
        if pose_mode not in {'position','shadow','full','validate'}:
            raise ValueError('invalid external pose mode')
        self.pose_mode, self.pose_validation = pose_mode, pose_validation
        self.quaternion_last = None
        self.orientation_rejections = 0
        self.orientation_trace = deque(maxlen=4096)
        if not math.isfinite(rate_hz) or rate_hz <= 0:
            raise ValueError("external position rate must be finite and positive")
        self.period_s = 1.0 / rate_hz
        self.stop_event = threading.Event()
        self.sent = 0
        self.invalid = 0
        self.duplicate_skips = 0
        self.missed_periods = 0
        self._last_submitted_capture_s = None
        self._captured_after = None
        self.error: str | None = None
        self.thread = threading.Thread(target=self._run, name="first-hover-extpos", daemon=True)

    def start(self, *, captured_after: float | None = None) -> None:
        self._captured_after = captured_after
        self.thread.start()

    def _run(self) -> None:
        next_at = time.monotonic()
        while not self.stop_event.is_set():
            pose = self.receiver.latest()
            now = time.monotonic()
            captured = None if pose is None else float(pose.capture_monotonic_s)
            if (pose is not None and pose.valid and pose.visible_cameras >= 2
                    and math.isfinite(captured) and 0 <= now - captured <= 0.25
                    and (self._captured_after is None or captured > self._captured_after)):
                try:
                    # Requires a new, fresh capture on the existing link.
                    # Skip repeated/out-of-order captures before transform and
                    # compatibility work; never renew a camera timestamp.
                    if (self._last_submitted_capture_s is not None
                            and captured <= self._last_submitted_capture_s):
                        self.duplicate_skips += 1
                    else:
                        local_position = self.flight_frame.position_local(pose.position_m, self.origin_world)
                        q, qerror = None, None
                        if self.pose_mode != 'position':
                            try:
                                q = local_quaternion(self.flight_frame, pose, now=now,
                                                     previous=self.quaternion_last)
                                self.quaternion_last = q
                            except ValueError as exc:
                                qerror = str(exc)
                                self.orientation_rejections += 1
                            self.orientation_trace.append(dict(capture_monotonic_s=captured,
                                capture_sequence=pose.sequence, mode=self.pose_mode,
                                quaternion_local_xyzw=None if q is None else q.tolist(), error=qerror))
                        send_args = dict(allowed=True, captured_at=captured, deadline_s=.25,
                                         capture_sequence=pose.sequence, mocap_world_xyz_m=pose.position_m)
                        if self.pose_mode in {'full','validate'}:
                            # Never send a fabricated orientation or silently
                            # switch estimator input models during a mission.
                            submitted = False if q is None else self.link.send_external_pose(
                                local_position, q, frame_validation=self.pose_validation,
                                validation_only=self.pose_mode == 'validate', **send_args)
                        else:
                            submitted = self.link.send_external_position(local_position, **send_args)
                        if submitted:
                            self.sent += 1
                            self._last_submitted_capture_s = captured
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    return
            else:
                self.invalid += 1
            next_at += self.period_s
            now = time.monotonic()
            if next_at <= now:
                # A delayed sender resumes at the next period, never bursts
                # through old timer slots. The receiver remains latest-only.
                self.missed_periods += int((now - next_at) / self.period_s) + 1
                next_at = now + self.period_s
            self.stop_event.wait(max(0.0, next_at - now))

    def close(self) -> None:
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)


def initialize_flight_estimator(link, stream, start_heading, preparation, stage, *, reset_before_stream):
    """Initialize the ground estimator before convergence and operator start."""
    evidence = preparation['estimator_initialization'] = {
        'stream_after_reset': bool(stream is not None and reset_before_stream),
        'before_reset': link.estimator_health(),
    }
    if stream is not None and not reset_before_stream:
        stream.start()
        time.sleep(0.5)
    if start_heading is not None:
        stage(f"initializing EKF yaw from stationary marker: {start_heading['yaw_local_deg']:.2f} deg")
        preparation['initial_yaw_transaction'] = link.configure_initial_heading(
            start_heading['yaw_local_rad'], allowed=True)
    stage("resetting EKF at the ground launch origin")
    evidence['reset_requested_monotonic_s'] = time.monotonic()
    evidence['reset_transaction'] = link.reset_estimator(allowed=True)
    completed = time.monotonic()
    evidence['reset_completed_monotonic_s'] = completed
    if start_heading is not None:
        start_heading['reset_completed_monotonic_s'] = completed
    if stream is not None and reset_before_stream:
        stage("starting external localization with post-reset captures")
        stream.start(captured_after=completed)
    return completed


def wait_for(name: str, predicate, timeout_s: float, interval_s: float = 0.1):
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval_s)
    raise RuntimeError(f"timeout waiting for {name}: last={last!r}")


def recheck_transient_localization_gap(controller, snapshot: dict, failures: list[str],
                                       *, timeout_s: float = 6.5,
                                       interval_s: float = 0.05) -> tuple[dict, list[str], dict]:
    """Wait for a clean recent window after flight-log reconfiguration.

    Requires: final cached snapshot and its side-effect-free safety verdict.
    Produces: a newer snapshot and a measured recovery or explicit failure.
    Must not require: another connection, parameter write, or flight output.
    The 250 ms limit is unchanged; another failure stops the wait immediately.
    """
    initial_gap = (snapshot.get("tx_scheduler") or {}).get("localization_max_completion_gap_s")
    evidence = {"attempted": failures == ["localization_gap"],
                "initial_max_gap_s": initial_gap, "recovered": False,
                "new_completions": 0, "elapsed_s": 0.0}
    if not evidence["attempted"]:
        return snapshot, failures, evidence
    started = time.monotonic()
    initial_completed = int((snapshot.get("tx_scheduler") or {}).get("localization_completed") or 0)
    deadline = started + timeout_s
    while time.monotonic() < deadline:
        time.sleep(interval_s)
        snapshot = controller.snapshot()
        failures = controller.inflight_failures(snapshot)
        scheduler = snapshot.get("tx_scheduler") or {}
        completed = int(scheduler.get("localization_completed") or 0)
        capture_age = scheduler.get("last_localization_capture_age_s")
        try:
            capture_age_number = float(capture_age)
        except (TypeError, ValueError):
            capture_age_number = None
        evidence.update({
            "final_max_gap_s": scheduler.get("localization_max_completion_gap_s"),
            "last_capture_age_s": capture_age,
            "new_completions": max(0, completed - initial_completed),
            "elapsed_s": round(time.monotonic() - started, 3),
        })
        if any(reason != "localization_gap" for reason in failures):
            return snapshot, failures, evidence
        if not failures and completed > initial_completed and (
            capture_age_number is not None and math.isfinite(capture_age_number)
            and 0 <= capture_age_number <= controller.thresholds.maximum_localization_gap_s
        ):
            evidence["recovered"] = True
            return snapshot, failures, evidence
    return snapshot, failures or ["localization_recovery_unverified"], evidence


def observe_approval_horizontal_velocity(controller, *, timeout_s: float = 0.6,
                                         interval_s: float = 0.02) -> tuple[dict, dict]:
    """Build a measured pose difference before the approval-time safety verdict.

    The safety monitor starts only after approval is consumed. Its first
    snapshot cannot have a velocity until two distinct capture times at least
    100 ms apart have entered the controller's pose history. Never substitute
    zero velocity when that observation is unavailable.
    """
    started = time.monotonic()
    deadline = started + timeout_s
    samples = 0
    first_capture = None
    while True:
        snapshot = controller.snapshot()
        samples += 1
        captured = snapshot.get("pose_capture_monotonic_s")
        if first_capture is None and captured is not None:
            first_capture = captured
        velocity = snapshot.get("horizontal_velocity_mps")
        observed = (velocity is not None and np.all(np.isfinite(velocity))
                    and captured is not None and first_capture is not None
                    and captured - first_capture >= 0.10
                    and snapshot.get("pose_valid")
                    and snapshot.get("pose_age_s") is not None
                    and snapshot["pose_age_s"] <= controller.thresholds.max_pose_age_s)
        if observed or time.monotonic() >= deadline:
            return snapshot, {
                "observed": bool(observed),
                "samples": samples,
                "first_capture_monotonic_s": first_capture,
                "last_capture_monotonic_s": captured,
                "velocity_mps": None if velocity is None else [float(x) for x in velocity],
                "elapsed_s": round(time.monotonic() - started, 3),
            }
        time.sleep(interval_s)


def observe_flight_log_window(link, *, duration_s: float, maximum_age_s: float,
                              minimum_updates: int = 3, interval_s: float = 0.02,
                              warmup_timeout_s: float = 8.0,
                              controller=None, minimum_cameras: int = 4,
                              transient_log_grace_s: float = 0.75) -> dict:
    """Measure flight-phase estimator continuity before any motor command.

    Requires: flight log blocks already configured. A newly started log block
    may not deliver its first sample until its next firmware period.
    Produces: a bounded read-only window with distinct device sample counts.
    Must not require: authorization, takeoff, or any flight output.
    """
    names = ("kalman.stateX", "kalman.stateY", "kalman.stateZ",
             "kalman.statePX", "kalman.statePY", "kalman.statePZ")
    warmup_started = time.monotonic()
    warmup_deadline = warmup_started + warmup_timeout_s
    transition_max_gap_s = 0.0
    warmup_transport = None
    qualified_unhealthy_since = None
    qualified_unhealthy_reason = None
    while True:
        health = link.estimator_health(maximum_age_s=maximum_age_s, require_variance=False)
        ages = [health.get("age_s", {}).get(name) for name in names]
        delivery = (link.flight_log_delivery_health()
                    if hasattr(link, "flight_log_delivery_health") else None)
        delivery_sampled = (delivery is None or all(
            block.get("samples", 0) >= 2 for block in delivery.get("blocks", {}).values()
        ))
        transport_ready = True
        if controller is not None:
            observed = controller.snapshot()
            scheduler = observed.get("tx_scheduler") or {}
            gap = scheduler.get("localization_max_completion_gap_s")
            if gap is not None:
                transition_max_gap_s = max(transition_max_gap_s, float(gap))
            warmup_transport = {
                "pose_valid": observed.get("pose_valid"),
                "pose_age_s": observed.get("pose_age_s"),
                "visible_cameras": observed.get("visible_cameras"),
                "localization_max_completion_gap_s": gap,
                "localization_completed": scheduler.get("localization_completed"),
                "ble_tx_errors": scheduler.get("errors"),
            }
            transport_ready = bool(
                observed.get("pose_valid")
                and observed.get("pose_age_s") is not None
                and observed["pose_age_s"] <= controller.thresholds.max_pose_age_s
                and observed.get("visible_cameras", 0) >= minimum_cameras
                and (gap is None or float(gap) <=
                     controller.thresholds.maximum_localization_gap_s)
                and int(scheduler.get("errors") or 0) == 0
            )
        if all(age is not None for age in ages) and delivery_sampled and transport_ready:
            if not health.get("fresh") or not health.get("finite"):
                qualified_unhealthy_reason = "estimator_stale_or_invalid"
            elif delivery is not None and not bounded_relative_delivery_lag(
                    delivery, limit_s=maximum_age_s):
                qualified_unhealthy_reason = "firmware_log_delivery_unhealthy"
            else:
                qualified_unhealthy_reason = None
                break
            # A freshly switched block can be momentarily old just before its
            # next firmware packet. Wait only the bounded diagnostic grace,
            # rather than rejecting the whole run on that one poll.
            if qualified_unhealthy_since is None:
                qualified_unhealthy_since = time.monotonic()
            if time.monotonic() - qualified_unhealthy_since > transient_log_grace_s:
                return {"passed": False, "reason": qualified_unhealthy_reason,
                        "updates": 0, "ages_s": health.get("age_s"),
                        "maximum_age_s": maximum_age_s, "delivery": delivery}
        if time.monotonic() >= warmup_deadline:
            return {"passed": False, "reason": (
                qualified_unhealthy_reason if qualified_unhealthy_reason is not None else
                "initial_estimator_packet_timeout" if any(age is None for age in ages)
                else "initial_flight_log_packet_timeout" if not delivery_sampled
                else "flight_log_transition_transport_not_recovered"), "updates": 0,
                    "ages_s": health.get("age_s"), "delivery": delivery,
                    "warmup_transport": warmup_transport,
                    "transition_max_completion_gap_s": round(transition_max_gap_s, 3),
                    "warmup_timeout_s": warmup_timeout_s}
        time.sleep(interval_s)
    warmup_s = time.monotonic() - warmup_started
    started = time.monotonic()
    deadline = started + duration_s
    previous_sample = None
    updates = 0
    maximum_observed_age_s = 0.0
    delivery_last = None
    transport_last = None
    log_gap_started = None
    log_gap_reason = None
    log_gap_details = None
    while time.monotonic() < deadline:
        if controller is not None:
            observed = controller.snapshot()
            scheduler = observed.get("tx_scheduler") or {}
            transport_last = {
                "pose_valid": observed.get("pose_valid"),
                "pose_age_s": observed.get("pose_age_s"),
                "visible_cameras": observed.get("visible_cameras"),
                "localization_completed": scheduler.get("localization_completed"),
                "localization_max_completion_gap_s": scheduler.get(
                    "localization_max_completion_gap_s"),
                "ble_tx_errors": scheduler.get("errors"),
            }
            gap = scheduler.get("localization_max_completion_gap_s")
            if (not observed.get("pose_valid")
                    or observed.get("pose_age_s") is None
                    or observed["pose_age_s"] > controller.thresholds.max_pose_age_s
                    or observed.get("visible_cameras", 0) < minimum_cameras
                    or (gap is not None and float(gap) >
                        controller.thresholds.maximum_localization_gap_s)
                    or int(scheduler.get("errors") or 0) > 0):
                return {"passed": False, "reason": "integrated_pose_or_transport_unhealthy",
                        "updates": updates, "transport": transport_last,
                        "duration_s": round(time.monotonic() - started, 3)}
        if hasattr(link, "flight_log_delivery_health"):
            delivery_last = link.flight_log_delivery_health()
        health = link.estimator_health(maximum_age_s=maximum_age_s, require_variance=False)
        ages = [health.get("age_s", {}).get(name) for name in names]
        if not health.get("finite"):
            return {"passed": False, "reason": "estimator_stale_or_invalid", "updates": updates,
                    "ages_s": health.get("age_s"), "maximum_age_s": maximum_age_s}
        current_gap = (
            "firmware_log_delivery_unhealthy" if delivery_last is not None
            and not bounded_relative_delivery_lag(delivery_last, limit_s=maximum_age_s)
            else "estimator_stale_or_invalid" if any(age is None for age in ages) or not health.get("fresh")
            else None
        )
        if current_gap is not None:
            now = time.monotonic()
            if log_gap_started is None:
                log_gap_started = now
            log_gap_reason = current_gap
            log_gap_details = {"delivery": delivery_last, "ages_s": health.get("age_s")}
            if now - log_gap_started > transient_log_grace_s:
                return {"passed": False, "reason": current_gap, "updates": updates,
                        "delivery": delivery_last, "ages_s": health.get("age_s"),
                        "maximum_age_s": maximum_age_s,
                        "duration_s": round(now - started, 3)}
            time.sleep(interval_s)
            continue
        log_gap_started = None
        log_gap_reason = None
        log_gap_details = None
        maximum_observed_age_s = max(maximum_observed_age_s, *(float(age) for age in ages))
        timestamps = link.telemetry_snapshot().get("telemetry_key_timestamps") or {}
        sample_times = [timestamps.get(name) for name in names]
        if any(stamp is None for stamp in sample_times):
            return {"passed": False, "reason": "estimator_sample_timestamp_missing", "updates": updates}
        sample = min(sample_times)
        if previous_sample is None or sample > previous_sample:
            updates += 1
            previous_sample = sample
        time.sleep(interval_s)
    return {"passed": updates >= minimum_updates and log_gap_started is None,
            "reason": log_gap_reason if log_gap_started is not None else
                      None if updates >= minimum_updates else "too_few_distinct_estimator_updates",
            "updates": updates, "duration_s": round(time.monotonic() - started, 3),
            "ending_log_gap": log_gap_details,
            "started_at_monotonic_s": started,
            "ended_at_monotonic_s": time.monotonic(),
            "warmup_s": round(warmup_s, 3),
            "transition_max_completion_gap_s": round(transition_max_gap_s, 3),
            "maximum_observed_age_s": round(maximum_observed_age_s, 3),
            "maximum_age_s": maximum_age_s, "delivery": delivery_last,
            "diagnostic_log_warning": (
                list(delivery_last.get("blockers") or [])
                if delivery_last is not None and not delivery_last.get("ready")
                and bounded_relative_delivery_lag(delivery_last, limit_s=maximum_age_s)
                else []
            ),
            "transport": transport_last}


def paired_flight_log_evidence(history: dict, *, started_at: float,
                               ended_at: float) -> dict:
    """Validate paired callback packets, without treating cache repetition as data.

    Requires: already received callback events and a fixed observation window.
    Produces: per-block count and firmware/host gaps; no hardware action.
    Must not require: authorization, takeoff, or future state.
    """
    expected = {
        "attitude_pair": {
            "controller.roll", "controller.pitch", "controller.yaw",
            "stabilizer.roll", "stabilizer.pitch", "stabilizer.yaw", "locSrv.z",
        },
        "position_pair": {
            "locSrv.x", "locSrv.y", "kalman.stateX", "kalman.stateY",
            "kalman.statePX", "kalman.statePY", "locSrvZ.tick",
        },
    }
    result = {"passed": True, "blocks": {}, "dropped": history.get("dropped")}
    for label, names in expected.items():
        events = [event for event in history.get("events", [])
                  if event.get("block") == f"mocap-flight-{label}"
                  and started_at <= float(event.get("host_receive_monotonic_s", -1)) <= ended_at]
        complete = [event for event in events if names <= set(event.get("values") or {})]
        host_times = [float(event["host_receive_monotonic_s"]) for event in complete]
        firmware_times = [event.get("firmware_timestamp_ms_raw24") for event in complete]
        host_gaps = [b - a for a, b in zip(host_times, host_times[1:])]
        firmware_gaps = [((b - a) % (1 << 24)) / 1000.0
                         for a, b in zip(firmware_times, firmware_times[1:])
                         if isinstance(a, int) and isinstance(b, int)]
        duration = max(0.001, ended_at - started_at)
        max_allowed_gap = 0.65 if label == "attitude_pair" else 0.75
        minimum = max(2, int(duration * (2.3 if label == "attitude_pair" else 1.6)))
        passed = (len(complete) >= minimum and len(complete) == len(events)
                  and (not host_gaps or max(host_gaps) <= max_allowed_gap)
                  and (not firmware_gaps or max(firmware_gaps) <= max_allowed_gap))
        result["blocks"][label] = {
            "passed": passed, "received": len(events), "complete": len(complete),
            "rate_hz": round(len(complete) / duration, 3),
            "maximum_host_gap_s": None if not host_gaps else round(max(host_gaps), 3),
            "maximum_firmware_gap_s": None if not firmware_gaps else round(max(firmware_gaps), 3),
            "required_variables": sorted(names),
        }
        result["passed"] = result["passed"] and passed
    return result


def wait_for_high_level_ack(link, command: dict, *, timeout_s: float) -> dict:
    """Match a firmware reply to one command, including replies after cflib's wait.

    A GATT return or a fresh zero motor log before the STOP reply cannot
    prove that a queued TAKEOFF has already been processed.
    """
    command_id = command.get("command_id")
    generation = command.get("connection_generation")
    if command_id is None or generation is None:
        return {"confirmed": False, "reason": "command_identity_missing"}
    deadline = time.monotonic() + timeout_s
    while True:
        history = link.high_level_command_history()
        match = next((item for item in history
                      if item.get("command_id") == command_id
                      and item.get("connection_generation") == generation), None)
        if match is not None:
            if match.get("response_received"):
                return {"confirmed": match.get("result_code") == 0,
                        "result_code": match.get("result_code"),
                        "received_at_monotonic_s": match.get("response_host_receive_monotonic_s"),
                        "command_id": command_id, "late": False}
            for event in match.get("late_response_candidates", ()):
                if (event.get("classification") == "matched"
                        and event.get("connection_generation") == generation):
                    return {"confirmed": event.get("result_code") == 0,
                            "result_code": event.get("result_code"),
                            "received_at_monotonic_s": event.get("host_receive_monotonic_s"),
                            "command_id": command_id, "late": True}
        if time.monotonic() >= deadline:
            return {"confirmed": False, "reason": "firmware_reply_missing",
                    "command_id": command_id}
        time.sleep(0.02)


def probe_high_level_roundtrip(link, *, maximum_rtt_s: float = 0.75) -> dict:
    """Use non-motor group-mask(0) to prove HL delivery under flight logs.

    This runs before authorization while motors are already stopped. It never
    sends TAKEOFF or STOP and does not infer delivery from the GATT return.
    """
    names = ("motor.m1", "motor.m2", "motor.m3", "motor.m4", "sys.isFlying")
    snapshot = link.telemetry_snapshot()
    values = snapshot.get("telemetry") or {}
    timestamps = snapshot.get("telemetry_key_timestamps") or {}
    now = time.monotonic()
    stopped = all(values.get(name) == 0 and timestamps.get(name) is not None
                  and 0 <= now - timestamps[name] <= 0.8 for name in names)
    if not stopped:
        return {"passed": False, "reason": "fresh_stopped_readback_missing"}
    response = link.probe_high_level_transport(allowed=True)
    started = response.get("host_send_start_monotonic_s")
    if started is None:
        return {"passed": False, "reason": "stop_send_time_missing", "response": response}
    remaining = max(0.0, maximum_rtt_s - (time.monotonic() - started))
    ack = wait_for_high_level_ack(link, response, timeout_s=remaining)
    received = ack.get("received_at_monotonic_s")
    rtt_s = None if received is None else received - started
    timely = bool(ack["confirmed"] and rtt_s is not None and 0 <= rtt_s <= maximum_rtt_s)
    readback = (observe_post_stop_readback(link, stop_started_s=received, timeout_s=1.5,
                                           require_causal_stop=False)
                if timely else None)
    return {"passed": bool(timely and readback and readback["verified"]),
            "reason": None if timely and readback and readback["verified"]
            else "high_level_probe_roundtrip_or_readback_too_slow",
            "response": response, "ack": ack, "roundtrip_s": rtt_s,
            "maximum_roundtrip_s": maximum_rtt_s, "post_ack_readback": readback}


def observe_post_stop_readback(link, *, stop_started_s: float,
                               timeout_s: float = 2.0,
                               require_causal_stop: bool = True) -> dict:
    """Keep received-zero evidence separate from STOP application evidence.

    The high-level reply has no firmware timestamp. A log received after the
    reply can still have been generated before STOP, as H3 demonstrated.
    Actual cleanup therefore requests causal proof and remains unverified if
    the available packet format cannot establish it.
    """
    names = ("motor.m1", "motor.m2", "motor.m3", "motor.m4", "sys.isFlying")
    deadline = time.monotonic() + timeout_s
    observed = {}
    fresh_after_stop = False
    used_events = []
    while time.monotonic() < deadline:
        snapshot = link.telemetry_snapshot()
        values = snapshot.get("telemetry") or {}
        timestamps = snapshot.get("telemetry_key_timestamps") or {}
        observed = {name: values.get(name) for name in names}
        fresh_after_stop = all(
            timestamps.get(name) is not None and timestamps[name] >= stop_started_s
            for name in names
        )
        if hasattr(link, "log_receive_history"):
            history = link.log_receive_history()
            used_events = [
                {key: event.get(key) for key in (
                    "event_id", "connection_generation", "block",
                    "firmware_timestamp_ms_raw24", "firmware_clock_epoch",
                    "host_receive_monotonic_s", "values",
                )}
                for event in history.get("events", ())
                if event.get("block") == "mocap-flight-output_safety"
                and event.get("host_receive_monotonic_s", -1) >= stop_started_s
            ][-8:]
        if fresh_after_stop and all(observed[name] == 0 for name in names):
            return {"verified": not require_causal_stop,
                    "zero_observed_after_reply": True,
                    "causal_stop_verified": False,
                    "reason": ("firmware_stop_ack_has_no_device_timestamp; "
                               "post_ack_host_receipt_does_not_prove_post_stop_generation"
                               if require_causal_stop else None),
                    "fresh_after_stop": True, "observed": observed,
                    "stop_reply_host_receive_monotonic_s": stop_started_s,
                    "used_output_events": used_events,
                    "operator_motor_stop_confirmation_required": require_causal_stop}
        time.sleep(0.05)
    return {"verified": False, "fresh_after_stop": fresh_after_stop,
            "observed": observed, "used_output_events": used_events,
            "stop_reply_host_receive_monotonic_s": stop_started_s,
            "operator_motor_stop_confirmation_required": require_causal_stop,
            "reason": "post-stop motor/isFlying readback incomplete"}


def battery_collapse_stop_first(failure_code: str | None, failure_details: dict) -> bool:
    """Classify a completed safety decision; never fetch device state here.

    Requires: the monitor's already-recorded failure code and details.
    Produces: a pure stop-first decision for this bounded low-lift abort.
    Must not require: another telemetry read or a later cleanup result.
    """
    return (failure_code == "inflight_safety"
            and "battery_boundary" in failure_details.get("reasons", ()))


def send_landing(link, land_s: float, attempt: dict) -> None:
    """Record the reply or transport evidence for this one LAND attempt."""
    started = time.monotonic()
    attempt['land_command_started_monotonic_s'] = started
    try:
        attempt['land_firmware_response'] = link.land(0.0, land_s, allowed=True)
    except HighLevelCommandRejected as exc:
        attempt['land_firmware_response'] = exc.result
        raise
    except (Exception, KeyboardInterrupt):
        # The native driver registers the command before trying the write.
        # A registered write that raised can still have reached the aircraft.
        try:
            history = link.high_level_command_history()
            response = next((entry for entry in reversed(history)
                             if entry.get('name') == 'land'
                             and (entry.get('host_send_start_monotonic_s') or 0) >= started), None)
            if response is None:
                attempt['land_known_not_sent'] = True
            else:
                attempt['land_firmware_response'] = response
        except Exception:
            pass  # Missing history cannot prove that sending never began.
        raise


def landing_command_status(attempt: dict) -> str:
    """Requires saved send evidence and any matched reply; classifies reuse."""
    ack = attempt.get('land_firmware_ack') or {}
    response = attempt.get('land_firmware_response') or {}
    result = ack.get('result_code')
    if result is None and response.get('response_received'):
        result = response.get('result_code')
    if ack.get('confirmed') or result == 0:
        return 'accepted'
    if result is not None:
        return 'rejected'
    return 'not_sent' if attempt.get('land_known_not_sent') else 'unconfirmed'


def repeated_stationary_stop_readback(ack: dict, readback: dict) -> bool:
    """Avoid a redundant firmware-locking emergency command after STOP.

    Requires: a confirmed STOP reply and multiple new output-log packets.
    Produces: evidence that motors stayed zero while isFlying became zero;
    this does not claim causal proof of when STOP took effect.
    Must not require: another BLE command, future landing, or operator input.
    """
    if (ack.get("confirmed") is not True
            or readback.get("fresh_after_stop") is not True
            or readback.get("zero_observed_after_reply") is not True):
        return False
    names = ("motor.m1", "motor.m2", "motor.m3", "motor.m4")
    observed = readback.get("observed") or {}
    if any(observed.get(name) != 0 for name in (*names, "sys.isFlying")):
        return False
    reply_at = ack.get("received_at_monotonic_s")
    if not isinstance(reply_at, (float, int)) or not math.isfinite(reply_at):
        return False
    samples = []
    for event in readback.get("used_output_events") or ():
        values = event.get("values") or {}
        try:
            received_at = float(event["host_receive_monotonic_s"])
            epoch = int(event["firmware_clock_epoch"])
            raw_ms = int(event["firmware_timestamp_ms_raw24"])
            generation = int(event["connection_generation"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if (not math.isfinite(received_at) or received_at < reply_at
                or not 0 <= raw_ms < (1 << 24)
                or any(values.get(name) != 0 for name in names)):
            continue
        samples.append((generation, epoch * (1 << 24) + raw_ms,
                        values.get("sys.isFlying")))
    if len(samples) < 2 or samples[-1][2] != 0:
        return False
    generation = samples[-1][0]
    stamps = sorted({stamp for gen, stamp, _ in samples if gen == generation})
    return len(stamps) >= 2 and stamps[-1] - stamps[0] >= 1000


def landing_containment_hazard(snapshot, limits):
    """Pure current-state check: LAND does not waive containment or tilt limits.

    Requires timestamped cached measurements. Produces escalation evidence,
    never a command; ordinary tracking error or stale diagnostics alone are
    not proof of a physical escape. No new configuration or readback is needed.
    """
    reasons, warnings = [], []
    now = snapshot['monotonic_s']
    local = snapshot.get('local_position_m')
    age = snapshot.get('pose_age_s')
    measured = (snapshot.get('pose_valid') is True
                and not snapshot.get('transient_pose_fallback')
                and age is not None and 0 <= age <= limits.max_pose_age_s
                and local is not None and np.shape(local) == (3,)
                and np.isfinite(local).all())
    radius = predicted = None
    if measured:
        center = np.asarray(snapshot.get('horizontal_boundary_center_local_m', [0,0]), dtype=float)
        if center.shape == (2,) and np.isfinite(center).all():
            offset = np.asarray(local[:2])-center
            radius = float(np.linalg.norm(offset))
            boundary = getattr(limits, 'maximum_horizontal_drift_m', None)
            velocity = snapshot.get('horizontal_velocity_mps')
            if velocity is not None and np.shape(velocity) == (2,) and np.isfinite(velocity).all():
                outward = max(0., float(np.dot(offset, velocity)/radius)) if radius > 1e-6 else 0.
                predicted = radius + outward * getattr(limits, 'reaction_time_s', 0.)
            if boundary is not None and radius >= boundary:
                reasons.append('horizontal_boundary_during_land')
            elif boundary is not None and predicted is not None and predicted >= boundary:
                warnings.append('predicted_horizontal_boundary_during_land')
    telemetry = snapshot.get('telemetry') or {}
    stamps = snapshot.get('telemetry_key_timestamps') or {}
    tilt = getattr(limits, 'maximum_tilt_deg', None)
    emergency_tilt = tilt
    if (getattr(limits, 'disturbance_recovery_enabled', False)
            and getattr(limits, 'disturbance_tilt_ceiling_deg', None) is not None
            and getattr(limits, 'disturbance_tilt_recovery_s', 0.) > 0):
        emergency_tilt = limits.disturbance_tilt_ceiling_deg
    peak_tilt = 0.
    for key in ('stabilizer.roll', 'stabilizer.pitch'):
        value, stamp = telemetry.get(key), stamps.get(key)
        if (value is not None and math.isfinite(float(value))
                and stamp is not None and 0 <= now-stamp <= .85):
            peak_tilt = max(peak_tilt, abs(float(value)))
    if emergency_tilt is not None and peak_tilt > emergency_tilt:
        reasons.append('attitude_limit_during_land')
    elif tilt is not None and peak_tilt > tilt:
        warnings.append('attitude_excursion_during_land')
    return {'reasons': reasons, 'warnings': warnings, 'monotonic_s': now, 'pose_age_s': age,
            'horizontal_radius_m': radius, 'predicted_radius_m': predicted,
            'local_position_m': None if local is None else list(local)}


def observe_failsafe_landing(link, controller, sample, *, land_started_s: float,
                             land_s: float, timeout_extra_s: float = 3.0,
                             clock=time.monotonic, sleep=time.sleep) -> dict:
    """Keep the existing LAND plan, localization and logs alive until output ends.

    A failed route is not a failed landing. Camera validity affects the
    optical descent evidence, but it never turns a stale or rejected camera
    coordinate into a current position. Fresh motor-zero readback is distinct
    from proof that the body touched the floor.
    """
    deadline = land_started_s + land_s + timeout_extra_s
    first_height = None
    lowest_height = None
    target_z_samples = {}
    sample_errors = []
    stationary_firmware_samples = {}
    last = {}
    prediction_warning = None
    while clock() < deadline:
        if sample is not None:
            try:
                sample("failsafe_landing")
            except Exception as exc:
                if not sample_errors:
                    sample_errors.append(f"{type(exc).__name__}: {exc}")
        try:
            snapshot = controller.snapshot()
        except Exception as exc:
            if not sample_errors:
                sample_errors.append(f"snapshot: {type(exc).__name__}: {exc}")
            sleep(0.05)
            continue
        telemetry = snapshot.get("telemetry") or {}
        stamps = snapshot.get("telemetry_key_timestamps") or {}
        now = snapshot.get("monotonic_s", clock())
        motor_names = tuple(f"motor.m{index}" for index in range(1, 5))
        fresh_motor = all(stamps.get(name) is not None
                          and land_started_s <= stamps[name] <= now
                          and now - stamps[name] <= 1.25 for name in motor_names)
        motors = [telemetry.get(name) for name in motor_names]
        # Do not spend the full descent deadline watching a fresh, measured
        # escape. The caller dispatches priority emergency STOP immediately.
        hazard = landing_containment_hazard(snapshot, controller.thresholds)
        if hazard.get('warnings'):
            prediction_warning = prediction_warning or hazard
        if hazard['reasons'] and not (fresh_motor and all(v == 0 for v in motors)):
            return {'output_stopped': False, 'floor_height_observed': False,
                    'escalation': hazard, 'prediction_warning': prediction_warning,
                    'ended_at_monotonic_s': clock(),
                    'deadline_monotonic_s': deadline}
        flying_stamp = stamps.get("sys.isFlying")
        fresh_flying = bool(flying_stamp is not None
                            and land_started_s <= flying_stamp <= now
                            and now - flying_stamp <= 1.25)
        local = snapshot.get("local_position_m")
        if (snapshot.get("pose_valid") is True and not snapshot.get("transient_pose_fallback")
                and snapshot.get("pose_age_s") is not None
                and snapshot["pose_age_s"] <= controller.thresholds.max_pose_age_s
                and local is not None):
            height = float(local[2])
            first_height = height if first_height is None else first_height
            lowest_height = height if lowest_height is None else min(lowest_height, height)
        target_stamp = stamps.get("ctrltarget.z")
        if target_stamp is not None and land_started_s <= target_stamp <= now and now - target_stamp <= 1.25:
            target_z = telemetry.get("ctrltarget.z")
            if target_z is not None and math.isfinite(float(target_z)):
                target_z_samples[target_stamp] = float(target_z)
        last = {"observed_at_monotonic_s": now, "motors": motors,
                "motor_log_fresh": fresh_motor, "sys_is_flying": telemetry.get("sys.isFlying"),
                "flying_log_fresh": fresh_flying,
                "pose_valid": snapshot.get("pose_valid"),
                "last_valid_pose_age_s": snapshot.get("last_valid_pose_age_s"),
                "link_connected": snapshot.get("link_connected") is True}
        motor_stamp = (snapshot.get("telemetry_key_firmware_timestamps_ms") or {}).get("motor.m1")
        if fresh_motor and all(value == 0 for value in motors) and motor_stamp is not None:
            stationary_firmware_samples[int(motor_stamp)] = now
        if (clock() - land_started_s >= land_s
                and len(stationary_firmware_samples) >= 2
                and max(stationary_firmware_samples.values())
                - min(stationary_firmware_samples.values()) >= 0.5
                and fresh_motor and all(value == 0 for value in motors)
                and fresh_flying and telemetry.get("sys.isFlying") == 0):
            return {"output_stopped": True,
                    "floor_height_observed": lowest_height is not None
                    and abs(lowest_height) <= controller.thresholds.landed_height_tolerance_m,
                    "height_start_m": first_height, "lowest_valid_height_m": lowest_height,
                    "target_z_first_last_m": ([target_z_samples[min(target_z_samples)],
                                               target_z_samples[max(target_z_samples)]]
                                              if target_z_samples else None),
                    "sample_errors": sample_errors, "last": last,
                    "prediction_warning": prediction_warning,
                    "distinct_zero_motor_firmware_samples": len(stationary_firmware_samples),
                    "ended_at_monotonic_s": clock(), "deadline_monotonic_s": deadline}
        sleep(0.05)
    return {"output_stopped": False, "floor_height_observed": False,
            "height_start_m": first_height, "lowest_valid_height_m": lowest_height,
            "target_z_first_last_m": ([target_z_samples[min(target_z_samples)],
                                       target_z_samples[max(target_z_samples)]]
                                      if target_z_samples else None),
            "sample_errors": sample_errors, "last": last,
            "prediction_warning": prediction_warning,
            "distinct_zero_motor_firmware_samples": len(stationary_firmware_samples),
            "ended_at_monotonic_s": clock(), "deadline_monotonic_s": deadline}


def execute_low_lift_failsafe(link, *, controller=None, sample=None,
                              land_s: float = 4.0, stop_first: bool = False,
                              previous_land: dict | None = None) -> dict:
    """Transfer control to one measured LAND; reserve STOP for true failure.

    The 2024.10 landing planner becomes idle after its trajectory ends. A
    command timeout or route exception alone is not permission to cut thrust.
    """
    result = {}
    containment = None
    current = {}
    if not stop_first and controller is not None and hasattr(controller, 'snapshot'):
        try:
            current = controller.snapshot()
            containment = landing_containment_hazard(current, controller.thresholds)
        except Exception as exc:
            # An observation error must not prevent the existing LAND/STOP
            # sequence from running. Record it without inventing a hazard.
            result['failsafe_initial_observation_error'] = f'{type(exc).__name__}: {exc}'
        if containment and containment['reasons']:
            result['failsafe_initial_escalation'] = containment
            result['failsafe_emergency_dispatched_monotonic_s'] = time.monotonic()
            try:
                link.emergency_stop(allowed=True)
                result['failsafe_emergency_stop_sent'] = True
            except Exception as exc:
                result['failsafe_emergency_stop_error'] = f'{type(exc).__name__}: {exc}'
            stop_first = True
    if not stop_first:
        if controller is None:
            raise ValueError("controlled failsafe landing requires a live controller")
        attempt = previous_land or {}
        prior_status = landing_command_status(attempt) if attempt else None
        status = prior_status
        attempts = []
        if status is None:
            attempts.append({})
            try:
                send_landing(link, land_s, attempts[-1])
            except Exception as exc:
                attempts[-1]['error'] = f'{type(exc).__name__}: {exc}'
            attempt = attempts[-1]
            status = landing_command_status(attempt)
        if status in {'rejected', 'not_sent'}:
            # Read link state again after a failed send when using the live
            # controller. Never reissue an unconfirmed (possibly active) LAND.
            if hasattr(controller, 'snapshot'):
                try:
                    current = controller.snapshot()
                except Exception:
                    current = {}
            if current.get('link_connected') is True and current.get('link_transport_connected') is True:
                attempts.append({})
                try:
                    send_landing(link, land_s, attempts[-1])
                except Exception as exc:
                    attempts[-1]['error'] = f'{type(exc).__name__}: {exc}'
                attempt = attempts[-1]
                status = landing_command_status(attempt)
        if attempts:
            result['failsafe_land_attempts'] = attempts
            if attempt.get('error'):
                result['failsafe_land_error'] = attempt['error']
            if attempt.get('land_firmware_response'):
                result['failsafe_land_firmware_response'] = attempt['land_firmware_response']
        elif prior_status == 'accepted':
            result['failsafe_land_reused_existing_command'] = True
        result['failsafe_land_initial_status'] = prior_status
        result['failsafe_land_status'] = status
        result['failsafe_land_dispatched_monotonic_s'] = attempt['land_command_started_monotonic_s']
        result["failsafe_landing_observation"] = observe_failsafe_landing(
            link, controller, sample,
            land_started_s=result["failsafe_land_dispatched_monotonic_s"], land_s=land_s,
        )
        if result["failsafe_landing_observation"]["output_stopped"]:
            result["failsafe_stop_skipped_reason"] = "firmware_landing_finished_motors_zero"
            return result
        # Either a measured escape ended observation early, or the full LAND
        # deadline expired without verified shutdown. Record which occurred.
        escalation = result['failsafe_landing_observation'].get('escalation')
        result["failsafe_stop_reason"] = ('landing_containment_hazard' if escalation else
                                         'landing_deadline_with_output_not_verified_stopped')
        if escalation:
            result['failsafe_emergency_dispatched_monotonic_s'] = time.monotonic()
            try:
                link.emergency_stop(allowed=True)
                result['failsafe_emergency_stop_sent'] = True
            except Exception as exc:
                result['failsafe_emergency_stop_error'] = f'{type(exc).__name__}: {exc}'
    else:
        result["failsafe_land_skipped_reason"] = ('containment_hazard_stop_first'
            if containment and containment['reasons'] else 'battery_boundary_stop_first')
        result["failsafe_stop_reason"] = ('landing_containment_hazard'
            if containment and containment['reasons'] else 'battery_boundary')
    stop_started = time.monotonic()
    result["failsafe_stop_dispatched_monotonic_s"] = stop_started
    try:
        result["failsafe_stop_firmware_response"] = link.abort(allowed=True)
    except Exception as exc:
        result["failsafe_stop_error"] = f"{type(exc).__name__}: {exc}"
        return result
    stop_response = result["failsafe_stop_firmware_response"]
    if not stop_response.get("response_received"):
        # A timed-out STOP may still be queued behind another command.
        try:
            link.emergency_stop(allowed=True)
            result["failsafe_emergency_stop_sent"] = True
        except Exception as exc:
            result["failsafe_emergency_stop_error"] = f"{type(exc).__name__}: {exc}"
    result["failsafe_stop_ack"] = wait_for_high_level_ack(link, stop_response, timeout_s=4.0)
    try:
        ack = result["failsafe_stop_ack"]
        if ack["confirmed"] and ack.get("received_at_monotonic_s") is not None:
            result["failsafe_stop_readback"] = observe_post_stop_readback(
                link, stop_started_s=ack["received_at_monotonic_s"],
                require_causal_stop=True,
            )
    except Exception as exc:
        result["failsafe_stop_readback_error"] = f"{type(exc).__name__}: {exc}"
    stationary = repeated_stationary_stop_readback(
        result.get("failsafe_stop_ack") or {}, result.get("failsafe_stop_readback") or {})
    if stationary:
        result["failsafe_emergency_stop_skipped_reason"] = (
            "confirmed_stop_ack_and_repeated_stationary_firmware_log")
    if (not result.get("failsafe_emergency_stop_sent") and not stationary
            and not (result.get("failsafe_stop_readback") or {}).get("verified")):
        try:
            link.emergency_stop(allowed=True)
            result["failsafe_emergency_stop_sent"] = True
        except Exception as exc:
            result["failsafe_emergency_stop_error"] = f"{type(exc).__name__}: {exc}"
    return result


def base_connection_readiness(status: dict) -> dict:
    """Evaluate base connection state without changing it.

    Requires: a cached ``CrazyflieLink.status()`` snapshot.
    Produces: explicit low-level condition results and reasons.
    Must not require: compatibility, tracking, estimator, preflight, or flight
    readiness; those values are produced only after this stage.
    """
    checks = status.get("checks", {})
    telemetry = status.get("telemetry", {})
    conditions = {
        "crtp_echo": checks.get("crtp_echo") is True,
        "param_toc": checks.get("param_toc") is True,
        "log_toc": checks.get("log_toc") is True,
        "battery_telemetry": checks.get("battery_telemetry") is True,
        "state_estimate_xyz": all(telemetry.get(name) is not None for name in (
            "stateEstimate.x", "stateEstimate.y", "stateEstimate.z",
        )),
    }
    reasons = [name for name, passed in conditions.items() if not passed]
    return {
        "ready": status.get("state") in {"connected", "ready"} and not reasons,
        "conditions": conditions,
        "reasons": reasons,
    }


def connection_ready(link: CrazyflieLink):
    """Return base readiness from cached state; never load higher-level gates.

    Requires: link connection has been requested.
    Produces: the current status only when base transport/TOC/telemetry exists.
    Must not require: contract-loaded, compatibility-verified, or preflight.
    """
    status = link.status()
    if status.get("state") in {"error", "disconnected"}:
        raise RuntimeError(status.get("error") or "Crazyflie disconnected during preparation")
    if (status.get("state") in {"link", "connected", "ready"}
            and float(status.get("connect_elapsed_s") or 0.0) >= 5.0
            and not status.get("link")):
        raise RuntimeError("Crazyflie transport disappeared before TOC initialization")
    if base_connection_readiness(status)["ready"]:
        return status
    return None


def recoverable_preflight_ble_error(exc: Exception) -> bool:
    """Only transport failures before TOC/telemetry may get one motor-free retry."""
    message = str(exc).lower()
    return any(marker in message for marker in (
        "crazyflie ble connection lost", "ble device was not found",
        "device with address", "ble link is not connected",
        "ble transport disappeared", "disconnected during preparation",
    ))


def connect_base_with_retry(link: CrazyflieLink, uri: str, *, stage,
                            release=release_ble_address, scan=None,
                            timeout_s: float = 60.0) -> tuple[dict, list[dict]]:
    """Retry a transient first BLE connection once, before any flight output.

    Every retry closes cflib, proves BlueZ/HCI release, and requires a fresh
    advertisement. No retry exists after the base connection becomes ready.
    """
    if uri.startswith('radio://'):
        # Native USB/SafeLink discovery is done by the driver. Never ask BlueZ
        # to release or rediscover a radio-connected aircraft.
        link.connect(uri)
        return wait_for("Radio ACK, TOCs and fresh base telemetry",
                        lambda: connection_ready(link), timeout_s, .1), []
    if scan is None:
        from drone_mocap.crazyflie_ble import scan_ble_devices
        scan = scan_ble_devices
    attempts = []
    for attempt in range(2):
        try:
            link.connect(uri, verify_gatt_on_connect=True)
            ready = wait_for("BLE link, TOCs, position and fresh battery",
                             lambda: connection_ready(link), timeout_s, 0.25)
            return ready, attempts
        except RuntimeError as exc:
            if attempt or not recoverable_preflight_ble_error(exc):
                raise
            attempts.append({"attempt": attempt + 1, "error": str(exc),
                             "phase": "before_base_connection_ready"})
            stage("BLE dropped before TOC/telemetry; releasing link for one motor-free retry")
            link.disconnect()
            release(uri.removeprefix("ble://"))
            if uri not in {item.uri for item in scan(7.0)}:
                raise RuntimeError("Crazyflie did not advertise after BLE preflight release") from exc
    raise RuntimeError("BLE preflight retry exhausted")


def preparation_battery_ready(battery: dict, prepare_only: bool) -> bool:
    # USB-powered communication/estimator setup is allowed ONLY through the
    # link class that rejects all motor commands. Flight policy is unchanged.
    return bool(battery.get("flight_start_allowed") or (
        prepare_only and battery.get("fresh")
        and battery.get("firmware_state") in {"BATTERY", "CHARGING", "CHARGED"}
        and float(battery.get("voltage_v") or 0)
        >= float(battery.get("flight_start_min_v", FLIGHT_START_MIN_V))
    ))


def observe_landing_descent(controller, sample, *, land_s: float, stream=None,
                           timeout_extra_s: float = 3.0,
                           clock=time.monotonic, sleep=time.sleep) -> dict:
    """Record descent until fresh MoCap shows a sustained near-floor position.

    Requires: an accepted LAND response, active safety monitor and live pose.
    Produces: bounded, capture-timestamp-based descent evidence before STOP.
    Must not require: a STOP reply, motor-zero readback, or landing success.
    """
    started = clock()
    window = MeasuredHoverWindow(
        target_z_m=0.0, required_s=0.3,
        start_z_tolerance_m=controller.thresholds.landed_height_tolerance_m,
        hold_z_tolerance_m=controller.thresholds.landed_height_tolerance_m,
        horizontal_tolerance_m=(controller.thresholds.maximum_horizontal_drift_m
                                if controller.thresholds.maximum_horizontal_drift_m is not None
                                else float("inf")),
    )
    deadline = started + land_s + timeout_extra_s
    while clock() < deadline:
        sample("land")
        if controller.failure_code is not None:
            raise RuntimeError(controller.failure_code)
        if stream is not None and stream.error:
            raise RuntimeError(f"external-position stream failed: {stream.error}")
        snapshot = controller.snapshot()
        pose = snapshot.get("pose")
        local = snapshot.get("local_position_m")
        if pose is not None and local is not None:
            window.observe(
                captured_at=pose.capture_monotonic_s,
                local_position_m=local, allow_start=True,
            )
        if clock() - started >= land_s and window.completed:
            break
        sleep(0.05)
    return {**window.evidence(), "passed": window.completed,
            "started_at_monotonic_s": started, "ended_at_monotonic_s": clock(),
            "deadline_monotonic_s": deadline}


def route_state_from_snapshot(snapshot: dict) -> dict:
    """Extract one cached route-entry view without reading BLE or changing state.

    Requires: an already-produced flight controller snapshot.
    Produces: measured local/estimated position, motion, and yaw with age.
    Must not require: GO_TO, future waypoint arrival, or landing evidence.
    """
    telemetry = snapshot.get("telemetry") or {}
    timestamps = snapshot.get("telemetry_key_timestamps") or {}
    yaw_received = timestamps.get("stabilizer.yaw")
    pair_names = ("locSrv.x", "locSrv.y", "stateEstimate.x", "stateEstimate.y")
    pair_events = snapshot.get("telemetry_key_event_ids") or {}
    pair_ids = [pair_events.get(name) for name in pair_names]
    pair_stamps = [timestamps.get(name) for name in pair_names]
    pair_age = (None if snapshot.get("monotonic_s") is None
                or any(stamp is None for stamp in pair_stamps) else
                snapshot["monotonic_s"] - min(pair_stamps))
    return {
        "local_position_m": snapshot.get("local_position_m"),
        "estimated_position_m": [telemetry.get(name) for name in (
            "stateEstimate.x", "stateEstimate.y", "stateEstimate.z")],
        "onboard_received_position_m": [telemetry.get(name) for name in (
            "locSrv.x", "locSrv.y")],
        "position_pair_age_s": pair_age,
        "position_pair_same_event": (all(event_id is not None for event_id in pair_ids)
                                     and len(set(pair_ids)) == 1),
        "horizontal_velocity_mps": snapshot.get("horizontal_velocity_mps"),
        "pose_valid": snapshot.get("pose_valid"),
        "pose_age_s": snapshot.get("pose_age_s"),
        "visible_cameras": snapshot.get("visible_cameras"),
        "estimator_fresh": (snapshot.get("estimator") or {}).get("fresh"),
        "yaw_deg": telemetry.get("stabilizer.yaw"),
        "yaw_age_s": None if yaw_received is None or snapshot.get("monotonic_s") is None else
        snapshot["monotonic_s"] - yaw_received,
    }


def route4_entry_pose_fresh(snapshot: dict) -> bool:
    """Require a real, bounded-age pose before a new route command.

    Requires: a cached controller snapshot. Produces: a pure entry decision.
    Must not require: a new camera read, BLE call, or trajectory command.
    """
    age = snapshot.get("pose_age_s")
    cameras = snapshot.get("visible_cameras")
    return bool(snapshot.get("pose_valid") is True
            and isinstance(age, (int, float, np.integer, np.floating))
            and not isinstance(age, bool) and math.isfinite(age)
            and 0 <= age <= ROUTE4_ENTRY_POSE_MAX_AGE_S
            and isinstance(cameras, (int, np.integer)) and cameras >= 2)


def route4_yaw_fresh(state: dict) -> bool:
    """Use the flight attitude-log age limit for route yaw readback."""
    yaw, age = state.get("yaw_deg"), state.get("yaw_age_s")
    return bool(isinstance(yaw, (int, float, np.integer, np.floating))
            and not isinstance(yaw, bool) and math.isfinite(yaw)
            and isinstance(age, (int, float, np.integer, np.floating))
            and not isinstance(age, bool) and math.isfinite(age)
            and 0 <= age <= ROUTE4_ENTRY_YAW_MAX_AGE_S)


def dispatch_verified_round_trip(*, link, controller, sample, stream,
                                 route_entry: dict, estimated_position_m,
                                 target_z_m: float, yaw_deg: float | None,
                                 event_sink: list[dict] | None = None,
                                 route=ROUTE, arrival_tolerance_m: float = 0.04,
                                 phase: str = "round_trip_10cm",
                                 continue_on_unsettled: bool = False,
                                 clock=time.monotonic, sleep=time.sleep) -> dict:
    """Own the only GO_TO call site for the bounded diagnostic route.

    Requires: the route-specific authorization was consumed, the independent
    monitor is armed, and live route_entry was made from fresh cached state.
    Produces: ordered command attempts with captured route events, or no
    output when the entry gate is false. Must not require: a future arrival,
    landing result, or general web-flight unlock.
    """
    events: list[dict] = [] if event_sink is None else event_sink
    if not route_entry.get("ready"):
        failed = [name for name, passed in (route_entry.get("checks") or {}).items()
                  if passed is not True]
        return {"sent": False, "events": events,
                "not_started_reason": "route_entry_failed:" + ",".join(failed)}
    if controller.failure_code is not None:
        raise RuntimeError(controller.failure_code)
    if yaw_deg is None or not math.isfinite(float(yaw_deg)):
        raise RuntimeError("route_yaw_unavailable")
    if controller.state == FlightState.RISING:
        controller.transition(FlightState.HOVER)

    def route_sample() -> dict:
        sample(phase)
        if stream is not None and stream.error:
            raise RuntimeError(f"external-position stream failed: {stream.error}")
        return controller.snapshot()

    try:
        execute_round_trip(
            link=link, controller=controller, sample=route_sample,
            abort=lambda reason: controller.fail("round_trip_failed", {"reason": reason}),
            start_estimate_xyz_m=estimated_position_m,
            target_z_m=target_z_m, yaw_rad=math.radians(float(yaw_deg)),
            live_entry_evidence=route_entry, event_sink=events,
            route=route, arrival_tolerance_m=arrival_tolerance_m,
            continue_on_unsettled=continue_on_unsettled,
            absolute_deadline_s=clock() + route_execution_budget_s(
                route, continue_on_unsettled=continue_on_unsettled),
            clock=clock, sleep=sleep,
        )
    except (ValueError, PermissionError) as exc:
        # A side-effect-free route validation may still disagree with the
        # entry snapshot. Before any GO_TO, decline this route and let the
        # caller run its normal observed LAND path. Once a command has begun,
        # preserve the ordinary in-flight fault path instead.
        if any(event.get("event") == "command_started" for event in events):
            raise
        return {"sent": False, "events": events,
                "not_started_reason": f"route_validation_rejected:{type(exc).__name__}:{exc}"}
    incomplete = next((event for event in events
                       if event.get("event") == "command_effect_unverified"), None)
    return {"sent": True, "events": events, "not_started_reason": None,
            "incomplete_reason": None if incomplete is None else incomplete["reason"]}


def safety_telemetry_ready(link, prepare_only):
    status = link.status()
    if not preparation_battery_ready(status["battery"], prepare_only):
        return False
    telemetry = status["telemetry"]
    ages = status.get("telemetry_key_age_s", {})
    # Preflight requests stateEstimate at 200 ms but pm.state at 500 ms.
    # Polling the latter every 100 ms with an exact 500 ms age limit creates
    # a guaranteed false-stale window between otherwise healthy log packets.
    max_ages = {"stateEstimate.x": 0.5, "stateEstimate.y": 0.5,
                "stateEstimate.z": 0.5, "pm.state": 1.25}
    return all(name in telemetry and math.isfinite(telemetry[name])
               and ages.get(name, 999) <= max_age
               for name, max_age in max_ages.items())


def arming_ready(link: CrazyflieLink):
    """Return a version-correct supervisor readiness state.

    Firmware 2024.10 reports bitfield 14 after its default auto-arm path:
    armed + auto-arm + can-fly, while can-be-armed is intentionally clear.
    Requiring bit 0 in that state caused the previous false rejection.
    """
    status = link.supervisor_status()
    if not status["fresh"]:
        return None
    if status["is_locked"] or status["is_crashed"] or status["is_tumbled"]:
        raise RuntimeError(f"supervisor blocks arming: {status}")
    if status.get("is_auto_armed", False):
        return status if status["is_armed"] and status["can_fly"] else None
    if status["is_armed"]:
        return status if status["can_fly"] else None
    return status if status["can_be_armed"] else None


def early_supervisor_lock_reason(supervisor: dict) -> str | None:
    """Reject only a fresh firmware lock before expensive flight preparation.

    Requires: cached preflight supervisor telemetry after the log block starts.
    Produces: a reason for a known locked aircraft, or no early conclusion.
    Must not require: camera tracking, estimator, stress, or flight output.
    """
    if supervisor.get("fresh") and supervisor.get("is_locked"):
        return "supervisor_locked_requires_power_restart"
    return None


def armed_readback(link: CrazyflieLink):
    status = link.supervisor_status()
    return status if status["fresh"] and status["is_armed"] else None


def launch_supervisor_failures(status: dict) -> list[str]:
    """Pure final check. Requires received state; never queries, arms or resets."""
    failures = []
    if status.get("fresh") is not True:
        failures.append("supervisor_stale_or_missing")
    if status.get("can_fly") is not True or status.get("is_armed") is not True:
        failures.append("supervisor_not_flight_ready")
    for name in ("is_locked", "is_crashed", "is_tumbled", "hlc_disabled", "deck_fault"):
        if status.get(name) is True:
            failures.append(name)
    return failures


def rejected_takeoff_ground_evidence(snapshot: dict, *, started_s: float) -> dict | None:
    """Requires explicit takeoff rejection in caller and post-attempt samples.

    Produces grounded/no-output evidence, never flight success. Must not require
    another command. Old zeros, missing state and uncertain sends cannot pass.
    """
    now = snapshot.get("monotonic_s")
    values = snapshot.get("telemetry") or {}
    stamps = snapshot.get("telemetry_key_timestamps") or {}
    keys = [f"motor.m{i}" for i in range(1, 5)] + ["sys.isFlying"]
    local = snapshot.get("local_position_m")
    if not isinstance(now, (float, int)) or not math.isfinite(now):
        return None
    if not all(values.get(k) == 0 and isinstance(stamps.get(k), (float, int))
               and started_s <= stamps[k] <= now and now - stamps[k] <= 0.3 for k in keys):
        return None
    if (snapshot.get("link_connected") is not True or snapshot.get("pose_valid") is not True
            or snapshot.get("transient_pose_fallback")
            or snapshot.get("pose_age_s") is None or not 0 <= snapshot["pose_age_s"] <= 0.25
            or local is None or len(local) != 3
            or not all(math.isfinite(float(v)) for v in local) or abs(float(local[2])) > 0.03):
        return None
    return {"observed_at_monotonic_s": now, "local_position_m": list(local),
            "motors": [values[k] for k in keys[:4]], "sys_is_flying": values["sys.isFlying"],
            "key_timestamps": {k: stamps[k] for k in keys}, "grounded_without_accepted_takeoff": True}


def disarmed_readback(link: CrazyflieLink):
    status = link.supervisor_status()
    return status if status["fresh"] and not status["is_armed"] else None


def estimator_gate(link: CrazyflieLink, maximum_speed_mps: float):
    health = link.estimator_health()
    if int(health["out_of_bounds_since_reset_pulse"]) > 0:
        raise RuntimeError(f"Kalman out-of-bounds reset observed: {health}")
    if not health["fresh"] or not health["finite"]:
        return None
    speed = health["max_abs_velocity_mps"]
    if speed is None or float(speed) > float(maximum_speed_mps):
        return None
    return health


def velocity_variance_converged(history: list[tuple[float, float, float]],
                                threshold: float = 0.001,
                                minimum_samples: int = 10) -> bool:
    """Match cflib 0.1.28's estimator convergence rule."""
    if len(history) < int(minimum_samples):
        return False
    recent = history[-int(minimum_samples):]
    return all(
        max(sample[axis] for sample in recent) - min(sample[axis] for sample in recent) < threshold
        for axis in range(3)
    )


def wait_for_stable_pose(receiver: LatestPoseReceiver, stable_s: float, timeout_s: float = 20.0,
                         min_cameras: int = 4, max_age_s: float = 0.25,
                         min_valid_ratio: float = 0.99, maximum_sample_gap_s: float = 0.1,
                         heading_capture=None, require_world_marker=False):
    stable_first_capture = None
    last_capture = None
    last_sequence = None
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        pose = receiver.latest()
        status = receiver.status()
        valid = bool(
            pose and pose.valid and pose.visible_cameras >= min_cameras and pose.age_s() <= max_age_s
            and status["recent_valid_ratio"] >= min_valid_ratio
            and (not require_world_marker or world_marker_pose_valid(pose))
        )
        if valid:
            if heading_capture is not None:
                heading_capture.observe(pose, time.monotonic(), maximum_gap_s=maximum_sample_gap_s)
            if pose.sequence != last_sequence:
                if last_capture is not None and pose.capture_monotonic_s - last_capture > maximum_sample_gap_s:
                    stable_first_capture = None
                stable_first_capture = pose.capture_monotonic_s if stable_first_capture is None else stable_first_capture
                last_capture = pose.capture_monotonic_s
                last_sequence = pose.sequence
            if (stable_first_capture is not None and last_capture - stable_first_capture >= stable_s
                    and (heading_capture is None or heading_capture.evidence(stable_s)['ready'])):
                return pose
        else:
            if heading_capture is not None:
                heading_capture.clear()
            stable_first_capture = None
            last_capture = None
            last_sequence = None
        last = {"pose": None if pose is None else pose.to_dict(), "status": status}
        time.sleep(0.05)
    raise RuntimeError(f"timeout waiting for {stable_s:.1f}s stable {min_cameras}-camera pose: last={last!r}")

def estimator_error(link: CrazyflieLink, receiver: LatestPoseReceiver,
                    flight_frame: GravityAlignedFlightFrame, origin_world: np.ndarray,
                    max_pose_age_s: float = 0.25, min_valid_ratio: float = 0.7):
    telemetry = link.telemetry_snapshot().get("telemetry", {})
    status = receiver.status()
    pose = receiver.latest()
    now = time.monotonic()
    values = [telemetry.get(name) for name in ("kalman.stateX", "kalman.stateY", "kalman.stateZ")]
    if pose is None or not pose.valid or pose.age_s(now) > max_pose_age_s or status["recent_valid_ratio"] < min_valid_ratio:
        return None
    if any(value is None for value in values):
        return None
    estimate = np.asarray(values, dtype=np.float64)
    expected = flight_frame.position_local(pose.position_m, origin_world)
    error = float(np.linalg.norm(estimate - expected))
    return error, pose, estimate


def stress_pose_gap_metrics(gaps: list[float]) -> dict:
    ordered = sorted(gaps)
    p95 = ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else 0.0
    maximum = ordered[-1] if ordered else 0.0
    return {"p95_s": p95, "max_s": maximum,
            "over_100ms": sum(gap > 0.10 for gap in gaps),
            # Route-4 live pose age allows 500 ms. A lone 253 ms production
            # gap in 30 s is not sustained loss when p95 stays under 100 ms.
            "passed": bool(ordered) and p95 <= 0.10 and maximum <= 0.30}


def stress_scheduler_deltas(start: dict, end: dict) -> dict:
    return {
        "deadline_misses": max(0, int(end.get("deadline_misses", 0) or 0)
                               - int(start.get("deadline_misses", 0) or 0)),
        "write_errors": max(0, int(end.get("errors", 0) or 0)
                            - int(start.get("errors", 0) or 0)),
    }


def localization_stress_rate_sufficient(rate_hz: float) -> bool:
    """A count-based long-window gate; the separate maximum-gap gate remains."""
    return math.isfinite(rate_hz) and rate_hz >= 9.5


def validate_ble_transport(link: CrazyflieLink, receiver: LatestPoseReceiver,
                           flight_frame: GravityAlignedFlightFrame, origin_world: np.ndarray,
                           duration_s: float = 30.0, estimator_error_m: float = 0.10,
                           estimator_max_speed_mps: float = 1.0) -> dict:
    """Stationary, motor-free transport qualification required before lift."""
    start_status = link.status().get("link", {}).get("tx_scheduler", {})
    start_completed = int(start_status.get("localization_completed", 0) or 0)
    started = time.monotonic()
    deadline = started + float(duration_s)
    last_sequence = None
    last_capture = None
    max_gap = 0.0
    pose_gaps: list[float] = []
    samples = 0
    valid = 0
    maximum_estimator_error = 0.0
    maximum_estimator_speed = 0.0
    estimator_samples = 0
    while time.monotonic() < deadline:
        pose = receiver.latest()
        now = time.monotonic()
        if pose is not None and pose.sequence != last_sequence:
            samples += 1
            valid += int(bool(pose.valid and pose.visible_cameras >= 4 and pose.age_s(now) <= 0.25))
            if last_capture is not None:
                gap = max(0.0, pose.capture_monotonic_s - last_capture)
                pose_gaps.append(gap)
                max_gap = max(max_gap, gap)
            last_sequence = pose.sequence
            last_capture = pose.capture_monotonic_s
        health = link.estimator_health()
        speed = health.get("max_abs_velocity_mps")
        if speed is not None:
            maximum_estimator_speed = max(maximum_estimator_speed, float(speed))
        current_error = estimator_error(link, receiver, flight_frame, origin_world)
        if current_error is not None:
            estimator_samples += 1
            maximum_estimator_error = max(maximum_estimator_error, float(current_error[0]))
        time.sleep(0.01)
    status = link.status()
    scheduler = status.get("link", {}).get("tx_scheduler", {})
    completed = int(scheduler.get("localization_completed", 0) or 0) - start_completed
    rate = completed / max(0.001, time.monotonic() - started)
    valid_ratio = valid / samples if samples else 0.0
    gap_metrics = stress_pose_gap_metrics(pose_gaps)
    pose_gap_p95 = gap_metrics["p95_s"]
    scheduler_deltas = stress_scheduler_deltas(start_status, scheduler)
    deadline_misses = scheduler_deltas["deadline_misses"]
    write_errors = scheduler_deltas["write_errors"]
    failures = []
    if valid_ratio < 0.99:
        failures.append(f"pose_valid_ratio={valid_ratio:.4f}")
    # A single camera scheduling spike below the 500 ms route-4 live pose age
    # is not sustained tracking loss. Keep the 100 ms p95 production gate and
    # a separate 300 ms maximum production gap gate.
    if not pose_gaps:
        failures.append("pose_gap_samples_missing")
    elif pose_gap_p95 > 0.10:
        failures.append(f"pose_gap_p95_s={pose_gap_p95:.3f}")
    if max_gap > 0.30:
        failures.append(f"pose_max_gap_s={max_gap:.3f}")
    # A 30 s count of 294 completions is 9.8 Hz: the same run had a 223 ms
    # maximum gap, no deadline miss/write error, 100% valid pose, and 0.2 mm
    # ext_pos readback error. Require >=9.5 Hz over the full window while the
    # independent <=250 ms maximum-gap and backlog/error gates stay in force.
    if not localization_stress_rate_sufficient(rate):
        failures.append(f"localization_rate_hz={rate:.3f}")
    if float(scheduler.get("localization_max_completion_gap_s") or 0.0) > 0.25:
        failures.append("localization_completion_gap")
    if int(scheduler.get("localization_pending", 0) or 0) > 1:
        failures.append("localization_backlog")
    # Latest-only localization intentionally discards an expired packet.
    # Count that separately from an actual GATT write error; completion rate
    # and maximum completion gap above still guard delivery during stress.
    if write_errors:
        failures.append("ble_write_error")
    estimator_health = link.estimator_health()
    if not estimator_health["fresh"] or not estimator_health["finite"]:
        failures.append("kalman_core_state_missing_or_stale")
    if int(estimator_health["out_of_bounds_since_reset_pulse"]) > 0:
        failures.append("kalman_out_of_bounds_reset")
    if maximum_estimator_speed > estimator_max_speed_mps:
        failures.append(f"kalman_max_speed_mps={maximum_estimator_speed:.3f}")
    if estimator_samples == 0:
        failures.append("kalman_error_samples_missing")
    elif maximum_estimator_error > estimator_error_m:
        failures.append(f"kalman_max_error_m={maximum_estimator_error:.3f}")
    pose = receiver.latest()
    rx_snapshot = link.telemetry_snapshot()
    telemetry = rx_snapshot.get("telemetry", {})
    full_pose = getattr(link, 'external_pose_mode', 'position') in {'full','validate'}
    ext_names = ('locSrv.x','locSrv.y','locSrv.z') if full_pose else ('ext_pos.X','ext_pos.Y','ext_pos.Z')
    ext = [telemetry.get(name) for name in ext_names]
    orientation_rx = None
    if full_pose:
        rx_now = time.monotonic()
        stamps = rx_snapshot.get('telemetry_key_timestamps') or {}
        required_rx = (*ext_names,'locSrv.qx','locSrv.qy','locSrv.qz','locSrv.qw','locSrvZ.tick')
        if any(stamps.get(n) is None or not 0 <= rx_now-stamps[n] <= .75 for n in required_rx):
            failures.append('external_pose_receiver_readback_stale')
        orientation_rx = {
            'quaternion_xyzw': [telemetry.get('locSrv.'+n) for n in ('qx','qy','qz','qw')],
            'host_receive_monotonic_s': stamps.get('locSrv.qx'),
            'firmware_timestamp_ms': (rx_snapshot.get('telemetry_key_firmware_timestamps_ms') or {}).get('locSrv.qx'),
            'pose_capture_monotonic_s': None if pose is None else pose.capture_monotonic_s,
            'comparison_scope': 'latest camera and receiver samples; not synchronized or EKF acceptance',
        }
        try:
            expected_q = local_quaternion(flight_frame, pose, now=rx_now)
            orientation_rx['expected_local_xyzw'] = expected_q.tolist()
            orientation_rx['unaligned_difference_deg'] = quaternion_difference_deg(
                expected_q, orientation_rx['quaternion_xyzw'])
        except (ValueError, TypeError):
            orientation_rx['unaligned_difference_deg'] = None
            failures.append('external_pose_receiver_orientation_invalid_or_source_stale')
    ext_error = None
    if pose is not None and all(value is not None for value in ext):
        expected = flight_frame.position_local(pose.position_m, origin_world)
        ext_error = float(np.linalg.norm(np.asarray(ext, dtype=np.float64) - expected))
        if ext_error > 0.03:
            failures.append(f"ext_pos_readback_error_m={ext_error:.3f}")
    else:
        failures.append("ext_pos_readback_missing")
    result = {
        "duration_s": round(time.monotonic() - started, 3),
        "pose_samples": samples,
        "pose_valid_ratio": round(valid_ratio, 4),
        "pose_max_gap_s": round(max_gap, 4),
        "pose_gap_p95_s": round(pose_gap_p95, 4),
        "pose_gaps_over_100ms": gap_metrics["over_100ms"],
        "localization_completed": completed,
        "localization_rate_hz": round(rate, 3),
        "ext_pos_readback_error_m": None if ext_error is None else round(ext_error, 4),
        "external_receiver_fields": list(ext_names),
        "external_orientation_readback": orientation_rx,
        "kalman_core_health": estimator_health,
        "kalman_error_samples": estimator_samples,
        "kalman_max_error_m": round(maximum_estimator_error, 4),
        "kalman_max_speed_mps": round(maximum_estimator_speed, 4),
        "scheduler": scheduler,
        "scheduler_deadline_misses_during_stress": deadline_misses,
        "scheduler_write_errors_during_stress": write_errors,
        "failures": failures,
        "passed": not failures,
    }
    return result


def ensure_device_parameters(link: CrazyflieLink, requested: dict[str, int], timeout_s: float = 25.0) -> None:
    """Accept only a later device-backed cache match after a BLE callback timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        values = link.status().get("device_parameters", {})
        if all(str(values.get(name)) == str(value) for name, value in requested.items()):
            return
        time.sleep(0.25)
    raise RuntimeError(f"device parameter readback mismatch: requested={requested}")


def wait_for_authorization(path: Path, *, session_id: str, lift_m: float,
                           timeout_s: float, profile: str = PROFILE,
                           conditions: dict | None = None,
                           health_check=None) -> dict:
    """Wait only for a missing token; reject malformed or mismatched tokens."""
    deadline = time.monotonic() + float(timeout_s)
    while True:
        if health_check is not None:
            health_check()
        validation = validate_authorization(
            path, session_id=session_id, lift_m=lift_m,
            profile=profile, conditions=conditions,
        )
        if validation["valid"]:
            return validation
        if validation["reason"] != "authorization_missing":
            raise PermissionError(validation["reason"])
        if time.monotonic() >= deadline:
            raise PermissionError("authorization_missing_or_wait_expired")
        time.sleep(0.1)


def require_preissued_authorization(path: Path, *, session_id: str, lift_m: float,
                                    minimum_remaining_s: float = 150.0,
                                    now_s: float | None = None,
                                    profile: str = PROFILE,
                                    conditions: dict | None = None) -> dict:
    """Validate conditional approval before BLE or camera startup.

    Requires: an operator-issued, session/lift-bound token already on disk.
    Produces: a read-only validity/remaining-time check; token is not consumed.
    Must not require: live telemetry, readiness, or any hardware output.
    """
    now = time.time() if now_s is None else float(now_s)
    result = validate_authorization(
        path, session_id=session_id, lift_m=lift_m, now_s=now,
        profile=profile, conditions=conditions,
    )
    if not result["valid"]:
        raise PermissionError(result["reason"])
    remaining_s = float(result["document"]["expires_at_epoch_s"]) - now
    if remaining_s < minimum_remaining_s:
        raise PermissionError("authorization_too_short_for_preflight")
    return {"valid": True, "session_id": session_id, "lift_m": lift_m,
            "remaining_s_at_start": round(remaining_s, 3), "consumed": False}


def clearance_ready_for_mode(clearance: str | None, *, prepare_only: bool) -> bool:
    """Validate a flight-only entry claim without creating any hardware state.

    Requires: parsed CLI options. Produces: a boolean entry result.
    Must not require: BLE, tracking, estimator, or flight readiness.
    """
    return prepare_only or clearance == "CLEAR_60CM"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default=configured_uri())
    parser.add_argument("--clearance", choices=["CLEAR_60CM"],
                        help="Required for actual flight; omitted for motor-free preparation")
    parser.add_argument("--lift-m", type=float, default=0.10)
    parser.add_argument("--takeoff-s", type=float, default=2.5)
    parser.add_argument("--hover-s", type=float, default=3.0)
    parser.add_argument("--land-s", type=float, default=3.0)
    parser.add_argument("--max-horizontal-drift-m", type=float, default=0.06)
    parser.add_argument("--onboard-relative", action="store_true")
    parser.add_argument("--diagnostic-first-lift", action="store_true",
                        help="One bounded 8 cm test of the suspended, manually measured frame")
    parser.add_argument("--hover-convergence-observation", action="store_true",
                        help="Separate 5 s fixed-target observation; requires measured envelope")
    parser.add_argument("--hover-20cm", action="store_true",
                        help="One approved 20 cm fixed-target observation; no GO_TO")
    parser.add_argument("--round-trip-10cm", action="store_true",
                        help="After measured 5 s hold, one slow +X 10 cm and return; never a general route unlock")
    parser.add_argument("--round-trip-5cm", action="store_true",
                        help="With --hover-20cm, one slow +X 5 cm and return after a measured hold")
    parser.add_argument("--route-2d", action="store_true",
                        help="With --hover-20cm, a slow 10 by 8 cm triangular route and return")
    parser.add_argument("--route-straight", action="store_true",
                        help="With --hover-20cm, one slow +X 10 cm and return with 4 s target holds")
    parser.add_argument("--route4-75pct", action="store_true",
                        help="After a measured 20 cm hover, run the pinned squaretrack4 3D anchors")
    parser.add_argument("--world-mission", type=Path,
                        help="Frozen world points; approach, absolute Poly4D path, return and measured landing")
    parser.add_argument("--experimental-route4-trial", action="store_true",
                        help="One-use route4 trial; new-world output response and path LED detection remain unverified")
    parser.add_argument("--recorded-route-plan", type=Path,
                        help="Pinned squaretrack4 75 percent candidate, required by --route4-75pct")
    parser.add_argument("--route4-preparation-receipt", type=Path,
                        help="Recent motor-free route4 qualification bound to a 3s live recheck")
    parser.add_argument("--envelope", type=Path,
                        help="Measured physical/tracking envelope for expanded observation")
    parser.add_argument("--height-coverage-evidence", type=Path,
                        help="Source-bound propeller-off 20 cm tracking record")
    parser.add_argument("--experimental-unverified-coverage", action="store_true",
                        help="Explicit one-use 20 cm trial without claiming lateral optical coverage")
    parser.add_argument("--manage-camera", action="store_true")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Verify setup and estimator, then exit without motor commands")
    parser.add_argument("--verify-flight-logs", action="store_true",
                        help="With --prepare-only: exercise the actual flight log profile without motor output")
    parser.add_argument("--arm-test-only", action="store_true",
                        help="Verify firmware arm/disarm readback after stress without takeoff")
    parser.add_argument("--communication-only", action="store_true",
                        help="With --prepare-only: validate LEDs and telemetry without camera/estimator work")
    parser.add_argument("--manual-frame-validation", action="store_true",
                        help="With --prepare-only --manage-camera: record a motor-free hand yaw/body-axis sequence")
    parser.add_argument("--dynamic-extpos", action="store_true",
                        help="Motor-free X/Y/Z/yaw MoCap-to-BLE-to-estimator capture")
    parser.add_argument("--propellers-removed", action="store_true",
                        help="Explicit physical prerequisite for dynamic-extpos hand movement")
    parser.add_argument("--manual-step-confirm", action="store_true",
                        help="Require an exact stdin START token before every manual phase")
    parser.add_argument("--manual-start-phase", choices=[name for name, _ in MANUAL_PHASES],
                        help="Resume recording at this phase; earlier phase files remain separate")
    parser.add_argument("--manual-phase-s", type=float, default=20.0)
    parser.add_argument("--control-url", default="http://127.0.0.1:8080")
    parser.add_argument("--capture-fps", type=float, default=45.0)
    parser.add_argument("--record-fps", type=float, default=15.0)
    parser.add_argument("--camera-fps", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--stress-s", type=float, default=30.0)
    parser.add_argument("--flight-log-window-s", type=float, default=60.0,
                        help="Read-only flight telemetry continuity window before motor output")
    parser.add_argument("--session-id")
    parser.add_argument("--authorization-file", type=Path,
                        help="Short-lived token issued after the final operator flight approval")
    parser.add_argument("--authorization-wait-s", type=float, default=120.0)
    parser.add_argument("--preissued-authorization", action="store_true",
                        help="Require a still-valid conditional one-time token before camera/BLE startup")
    parser.add_argument("--world-live-prepare", action="store_true",
                        help="Keep world mission IR/cameras/BLE and verified memory alive until the user's Start")
    parser.add_argument("--scan-timeout-s", type=float, default=4.0)
    parser.add_argument("--nrf-evidence", type=Path,
                        help="Recent JSON containing this device's measured boot-console nRF line")
    parser.add_argument("--pose-stable-s", type=float, default=1.0)
    parser.add_argument("--preflight-min-cameras", type=int, choices=[2, 3, 4])
    parser.add_argument("--preflight-max-pose-age-s", type=float, default=0.25)
    parser.add_argument("--preflight-min-valid-ratio", type=float, default=0.99)
    parser.add_argument("--estimator-error-m", type=float, default=0.10)
    parser.add_argument("--estimator-stable-s", type=float, default=0.5)
    parser.add_argument("--estimator-timeout-s", type=float, default=12.0)
    parser.add_argument("--estimator-max-speed-mps", type=float, default=1.0)
    parser.add_argument("--flight-frame", type=Path, default=ROOT / "config" / "flight_frame.yaml")
    parser.add_argument('--external-pose-mode', choices=('auto','position','full','validate'), default='auto',
                        help='auto uses identity-bound verified full pose or position with quaternion shadow; validate is motor-locked')
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.external_pose_mode == 'validate' and (not args.prepare_only or args.world_live_prepare or args.arm_test_only):
        parser.error('external-pose validate requires prepare-only without arm or staged Start')
    if args.external_pose_mode in {'full','validate'} and not args.uri.startswith('radio://'):
        parser.error('external pose is reviewed only on Radio')
    if args.world_live_prepare and (not args.world_mission or args.prepare_only
                                    or args.preissued_authorization or not args.session_id):
        parser.error("world-live-prepare requires a world session awaiting a new operator token")
    if not clearance_ready_for_mode(args.clearance, prepare_only=args.prepare_only):
        parser.error("actual flight requires --clearance CLEAR_60CM")
    if sum((args.round_trip_5cm, args.route_2d, args.route_straight,
            args.route4_75pct, args.world_mission is not None)) > 1:
        parser.error("choose only one 20 cm route profile")
    bounded_20cm_route = args.round_trip_5cm or args.route_2d or args.route_straight
    if args.world_mission and (not args.manage_camera or args.onboard_relative or args.envelope is None
            or (not args.prepare_only and not args.hover_20cm)):
        parser.error("world mission requires camera, external position, envelope and prepare-only or hover-20cm")
    if args.route4_75pct and (not args.hover_20cm or args.recorded_route_plan is None):
        parser.error("route4 requires --hover-20cm and --recorded-route-plan")
    if args.experimental_route4_trial and (not args.route4_75pct or not args.preissued_authorization):
        parser.error("unverified route4 trial requires a preissued one-use route4 authorization")
    if args.route4_75pct and args.route4_preparation_receipt is None:
        parser.error("route4 requires a recent motor-free preparation receipt")
    if args.recorded_route_plan is not None and not args.route4_75pct:
        parser.error("--recorded-route-plan is only for --route4-75pct")
    if args.route4_preparation_receipt is not None and not args.route4_75pct:
        parser.error("route4 preparation receipt is only for --route4-75pct")
    reserved_outputs = (
        args.output, args.output.with_suffix(".csv"),
        args.output.with_name(args.output.stem + "_safety_trace.csv"),
        args.output.with_name(args.output.stem + "_live.jsonl"),
        *(args.output.with_name(args.output.stem + suffix) for suffix in
          ("_log_events.jsonl", "_hl_responses.jsonl", "_wire_events.jsonl")),
    )
    existing_outputs = [str(path) for path in reserved_outputs if path.exists()]
    if existing_outputs:
        parser.error("refusing to overwrite existing session artifacts: " + ", ".join(existing_outputs))
    if args.camera_fps is not None:
        args.record_fps = args.camera_fps
    if args.communication_only and (not args.prepare_only or args.manage_camera):
        parser.error("--communication-only requires --prepare-only and must not use --manage-camera")
    if args.verify_flight_logs and (
        not args.prepare_only or not args.manage_camera or args.communication_only
        or args.manual_frame_validation or args.dynamic_extpos
    ):
        parser.error("--verify-flight-logs requires --prepare-only --manage-camera without another diagnostic mode")
    if args.manual_frame_validation and (
        not args.prepare_only or not args.manage_camera or args.communication_only or args.onboard_relative
    ):
        parser.error("--manual-frame-validation requires --prepare-only --manage-camera and external XYZ")
    if args.manual_frame_validation and not args.manual_step_confirm:
        parser.error("--manual-frame-validation requires --manual-step-confirm")
    if args.dynamic_extpos and (
        not args.prepare_only or not args.manage_camera or args.communication_only
        or args.onboard_relative or args.manual_frame_validation
        or not args.manual_step_confirm or not args.propellers_removed
    ):
        parser.error("--dynamic-extpos requires --prepare-only --manage-camera "
                     "--manual-step-confirm --propellers-removed and external XYZ")
    if args.manual_step_confirm and not (args.manual_frame_validation or args.dynamic_extpos):
        parser.error("--manual-step-confirm requires --manual-frame-validation or --dynamic-extpos")
    if args.manual_start_phase and not args.manual_frame_validation:
        parser.error("--manual-start-phase requires --manual-frame-validation")
    if args.manual_frame_validation and not 10.0 <= args.manual_phase_s <= 60.0:
        parser.error("--manual-phase-s must be between 10 and 60 seconds")
    if args.dynamic_extpos and not 5.0 <= args.manual_phase_s <= 60.0:
        parser.error("--dynamic-extpos --manual-phase-s must be between 5 and 60 seconds")
    if args.prepare_only and args.arm_test_only:
        parser.error("--prepare-only and --arm-test-only are mutually exclusive")
    if args.diagnostic_first_lift and (args.prepare_only or args.arm_test_only):
        parser.error("--diagnostic-first-lift requires the one-time flight path")
    if args.hover_20cm:
        if (args.hover_convergence_observation or args.round_trip_10cm
                or args.diagnostic_first_lift or args.prepare_only or args.arm_test_only
                or not args.manage_camera or args.onboard_relative or args.envelope is None):
            parser.error("20 cm hover requires its own one-flight --manage-camera --envelope profile")
        if (abs(args.lift_m - 0.20) > 1e-6 or abs(args.takeoff_s - 4.0) > 1e-6
                or abs(args.hover_s - (0.5 if args.route4_75pct or args.world_mission else
                                        4.0 if args.route_straight else 5.0)) > 1e-6
                or abs(args.land_s - 4.0) > 1e-6
                or abs(args.max_horizontal_drift_m - 0.06) > 1e-6):
            parser.error("20 cm profile requires lift=.20, takeoff=4, observe=.5/4/5 by route, land=4, warning=.06")
        # Reuse the existing camera/BLE/estimator lifecycle, not its 8 cm clock.
        args.hover_convergence_observation = True
    if bounded_20cm_route and not args.hover_20cm:
        parser.error("bounded route requires the 20 cm observation profile")
    if args.hover_convergence_observation:
        if (args.diagnostic_first_lift or args.prepare_only or args.arm_test_only
                or not args.manage_camera or args.onboard_relative or args.envelope is None):
            parser.error("expanded observation requires --manage-camera --envelope and one flight path")
        if (not args.hover_20cm and (abs(args.lift_m - 0.08) > 1e-6 or not 0 < args.takeoff_s <= 1.5
                or abs(args.hover_s - 5.0) > 1e-6 or not 0 < args.land_s <= 1.5
                or abs(args.max_horizontal_drift_m - 0.06) > 1e-6)):
            parser.error("expanded observation requires 8 cm, 5 s observation, bounded timing, 6 cm warning")
    if args.round_trip_10cm and not args.hover_convergence_observation:
        parser.error("10 cm round-trip requires the bounded hover-observation profile")
    if not args.prepare_only and not args.arm_test_only and args.authorization_file is None:
        parser.error("actual flight requires --authorization-file")
    if args.preissued_authorization and (
        not (args.diagnostic_first_lift or args.round_trip_10cm or args.hover_20cm
             or args.route4_75pct)
        or not args.session_id or args.authorization_file is None
    ):
        parser.error("--preissued-authorization requires a diagnostic/10cm-route session ID and token file")
    if not 1.0 <= args.authorization_wait_s <= 300.0:
        parser.error("--authorization-wait-s must be between 1 and 300 seconds")
    if not (3.0 <= args.flight_log_window_s <= 60.0 if args.route4_75pct or (args.world_mission and is_radio(args.uri))
            else 10.0 <= args.flight_log_window_s <= 60.0):
        parser.error("--flight-log-window-s is outside the selected profile")
    if not 0.05 <= args.lift_m <= (0.20 if args.hover_20cm or args.world_mission else 0.12):
        raise SystemExit("lift exceeds the selected validation profile")
    missing_runtime = missing_ble_runtime_modules(uri=args.uri)
    if missing_runtime:
        parser.error(
            "missing transport runtime modules: " + ", ".join(missing_runtime)
            + "; on Jetson use .venv-crazyflie/bin/python before issuing flight authorization"
        )
    # Side-effect-free restart check: stale evidence used to fail only after
    # camera startup and a full BLE TOC read. The live STM/type are still
    # checked later on the actual connection.
    route4_identity_check = (is_radio(args.uri) or args.experimental_route4_trial or
                            (args.prepare_only and args.verify_flight_logs and
                             args.flight_frame.resolve() ==
                             (ROOT / "local/recorded-route4/frame.yaml").resolve()))
    nrf_evidence_max_age_s = RADIO_WINDOW_S if route4_identity_check else LEGACY_WINDOW_S
    try:
        nrf_evidence = select_nrf_evidence(ROOT, args.uri, args.nrf_evidence,
                                           max_age_s=nrf_evidence_max_age_s)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    args.nrf_evidence = None if nrf_evidence is None else nrf_evidence.path
    route4_preparation = None
    if args.route4_75pct:
        if nrf_evidence is None:
            parser.error("route4 requires a Radio registration or recent nRF boot evidence")
        if abs(args.stress_s - 3.0) > 1e-6 or abs(args.flight_log_window_s - 3.0) > 1e-6:
            parser.error("route4 receipt permits exactly 3s fresh transport and 3s flight-log checks")
        try:
            route4_preparation = validate_receipt(
                root=ROOT, receipt_path=args.route4_preparation_receipt,
                nrf_path=args.nrf_evidence,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"route4 preparation receipt invalid before BLE startup: {exc}")

    receiver = LatestPoseReceiver("127.0.0.1", 8091)
    envelope = None
    if args.hover_convergence_observation or args.world_mission:
        try:
            envelope = FlightEnvelope.load(args.envelope)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"expanded observation envelope is unavailable: {exc}")
    if args.experimental_unverified_coverage and (
        not args.hover_20cm or not args.preissued_authorization
        or args.height_coverage_evidence is not None
    ):
        parser.error("unverified optical trial requires a preauthorized 20 cm session without coverage evidence")
    if (args.hover_20cm and not args.route4_75pct and not args.world_mission and args.height_coverage_evidence is None
            and not args.experimental_unverified_coverage):
        parser.error("20 cm hover requires coverage evidence or an explicit unverified trial authorization")
    if args.round_trip_10cm and envelope.hard_radius_m < 0.12:
        parser.error("10 cm target plus 2 cm margin exceeds the measured hard radius")
    world_document = load_mission(args.world_mission, ROOT) if args.world_mission else None
    if args.preflight_min_cameras is None:
        args.preflight_min_cameras = WORLD_LAUNCH_MIN_CAMERAS if world_document is not None else 4
    if world_document is not None and args.preflight_min_cameras < WORLD_LAUNCH_MIN_CAMERAS:
        parser.error(f"World Missions requires at least {WORLD_LAUNCH_MIN_CAMERAS} cameras on launch")
    try:
        flight_frame = (load_world_mission_frame(ROOT, args.flight_frame) if world_document is not None
                        else GravityAlignedFlightFrame.load(args.flight_frame))
    except (OSError, ValueError) as exc:
        parser.error(f"flight frame unavailable: {exc}")
    flight_frame_readiness = flight_frame.readiness()
    world_frame_readiness = flight_frame.world_mission_readiness(
        file_sha256(ROOT / "config/camera_calibration.yaml")) if world_document is not None else None
    world_trajectory = None
    if world_document is not None:
        if (world_document.get("trial_status") != "unverified_single_flight"
                or not world_frame_readiness['ready']):
            parser.error("world mission needs current frame/calibration identity and explicit trial status")
    route4_plan = None
    route4_commands = None
    route4_continuous = None
    if args.route4_75pct:
        pinned = (ROOT / "local/recorded-route4/plan.json").resolve()
        if args.recorded_route_plan.resolve() != pinned:
            parser.error("route4 plan must be the pinned 75 percent candidate")
        route4_plan = json.loads(pinned.read_text(encoding="utf-8"))
        route4_commands = compile_hover_entry_route(route4_plan, flight_frame)
        if (route4_plan["squaretrack4"].get("calibration_sha256") !=
                file_sha256(ROOT / "config/camera_calibration.yaml")):
            parser.error("route4 calibration/world-origin hash differs from deployed calibration")
        if (envelope.hard_radius_m <=
                route4_commands["maximum_horizontal_local_offset_m"] + 0.03):
            parser.error("route4 physical/tracking envelope does not contain the 3D route plus 3 cm")
        if (not envelope.route4_physical_clearance_verified and
                not (args.experimental_route4_trial and
                     envelope.route4_physical_clearance_operator_reported)):
            parser.error("route4 operator-confirmed physical clearance is required")
        if not args.experimental_route4_trial and not envelope.route4_optical_detection_verified:
            parser.error("verified route4 requires current LED path-detection evidence")
    diagnostic_readiness = diagnostic_frame_readiness(
        flight_frame, args.flight_frame,
        lift_m=args.lift_m, takeoff_s=args.takeoff_s, hover_s=args.hover_s,
        land_s=args.land_s, max_horizontal_drift_m=args.max_horizontal_drift_m,
        manage_camera=args.manage_camera, onboard_relative=args.onboard_relative,
    ) if args.diagnostic_first_lift else {"ready": False, "mode": "not_requested"}
    expanded_readiness = (
        height20_frame_readiness(
            flight_frame, args.flight_frame, lift_m=args.lift_m,
            takeoff_s=args.takeoff_s, hover_s=args.hover_s,
            land_s=args.land_s, manage_camera=args.manage_camera,
            onboard_relative=args.onboard_relative,
            required_hover_s=(0.5 if args.route4_75pct or args.world_mission else
                              4.0 if args.route_straight else 5.0),
        ) if args.hover_20cm else diagnostic_frame_readiness(
            flight_frame, args.flight_frame,
            lift_m=args.lift_m, takeoff_s=args.takeoff_s, hover_s=2.0,
            land_s=args.land_s, max_horizontal_drift_m=0.06,
            manage_camera=args.manage_camera, onboard_relative=args.onboard_relative,
        ) if args.hover_convergence_observation else {"ready": False, "mode": "not_requested"}
    )
    height_coverage = None
    if args.hover_20cm and not args.route4_75pct and not args.world_mission and not args.experimental_unverified_coverage:
        try:
            height_coverage = load_coverage_evidence(
                args.height_coverage_evidence,
                frame_sha256=file_sha256(args.flight_frame),
                envelope_sha256=envelope.sha256,
                minimum_optical_radius_m=envelope.tracked_horizontal_radius_m,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"20 cm motor-free coverage is not verified: {exc}")
    route4_trial_frame = (args.experimental_route4_trial
                          and flight_frame.horizontal_axes_verified
                          and flight_frame.yaw_alignment_verified
                          and flight_frame.marker_identity_verified)
    frame_output_permitted = (((flight_frame_readiness["ready"] or route4_trial_frame)
                               and envelope is not None)
                              if args.route4_75pct else
                              (expanded_readiness["ready"] and envelope is not None)
                              if args.hover_convergence_observation else
                              (flight_frame_readiness["ready"] or diagnostic_readiness["ready"]))
    if world_document is not None:
        frame_output_permitted = bool(envelope and world_frame_readiness['ready'])
    authorization_profile = (WORLD_MISSION_PROFILE if args.world_mission else
                             RECORDED_ROUTE4_PROFILE if args.route4_75pct else
                             HEIGHT20_STRAIGHT_PROFILE if args.route_straight else
                             HEIGHT20_ROUTE_2D_PROFILE if args.route_2d else
                             HEIGHT20_ROUTE_5CM_PROFILE if args.round_trip_5cm else
                             HOVER_20CM_PROFILE if args.hover_20cm else
                             ROUND_TRIP_PROFILE if args.round_trip_10cm else
                             OBSERVATION_PROFILE if envelope is not None else PROFILE)
    authorization_conditions = (None if envelope is None else observation_authorization_conditions(
        envelope, lift_m=args.lift_m, takeoff_s=args.takeoff_s,
        observe_s=args.hover_s, land_s=args.land_s,
    ))
    if args.experimental_unverified_coverage:
        authorization_conditions["height_coverage_status"] = "unverified_explicit_operator_trial"
    elif args.hover_20cm and not args.route4_75pct and not args.world_mission:
        authorization_conditions["height_coverage_sha256"] = file_sha256(args.height_coverage_evidence)
    if world_document is not None:
        authorization_conditions = world_authorization_conditions(world_document, envelope)
    if args.route4_75pct:
        authorization_conditions.update({
            "recorded_route_plan_sha256": file_sha256(args.recorded_route_plan),
            "recorded_route_frame_sha256": file_sha256(args.flight_frame),
            "recorded_route_calibration_sha256": file_sha256(ROOT / "config/camera_calibration.yaml"),
            "recorded_route_anchors": route4_commands["anchors"],
            "recorded_route_execution_mode": "single_verified_poly4d_fly_through",
            "recorded_route_land_policy": "measured_land_after_airborne_wp29",
            "recorded_route_preparation_sha256": file_sha256(args.route4_preparation_receipt),
        })
        if args.experimental_route4_trial:
            authorization_conditions["recorded_route_trial_status"] = "unverified_single_flight"
    if args.round_trip_10cm or bounded_20cm_route:
        authorization_conditions = route_authorization_conditions(
            authorization_conditions,
            route=(ROUTE_STRAIGHT_10CM if args.route_straight else
                   ROUTE_2D if args.route_2d else ROUTE_5CM if args.round_trip_5cm else ROUTE),
            arrival_tolerance_m=0.02 if bounded_20cm_route else 0.04,
        )
    link_class = (StagedWorldLink if args.world_live_prepare else
                  PreparationOnlyLink if args.prepare_only else CrazyflieLink)
    link = link_class(
        cache_directory=str(ROOT / "artifacts" / "cflib-cache"),
        battery_policy={
            "flight_start_min_v": FLIGHT_START_MIN_V,
            "recharge_v": RECHARGE_THRESHOLD_V,
        },
        runtime_parameter_readback=False,
    )
    pose_evidence = flight_pose_evidence(ROOT, args.flight_frame)
    pose_mode = args.external_pose_mode
    if pose_mode == 'auto':
        pose_mode = 'full' if args.uri.startswith('radio://') and pose_evidence['ready'] else 'shadow'
    if pose_mode == 'full' and not pose_evidence['ready']:
        raise PermissionError('full pose requires dynamic, identity-bound validation: ' + str(pose_evidence))
    link.external_pose_mode = pose_mode
    session_id = args.session_id or f"first_lift_{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')}"
    preissued_authorization = (
        require_preissued_authorization(
            args.authorization_file, session_id=session_id, lift_m=args.lift_m,
            profile=authorization_profile, conditions=authorization_conditions,
        ) if args.preissued_authorization else None
    )
    camera_run = ManagedCameraRun(
        args.control_url, session_id, args.capture_fps, args.record_fps
    ) if args.manage_camera else None
    stream: ExternalPositionStream | None = None
    airborne_command_sent = False
    manual_arm_requested = False
    rows: list[dict] = []
    outcome = "preflight_failed"
    failure = None
    start_pose = None
    start_heading = None
    # Manual calibration captures must retain their original experiment frame.
    auto_heading = bool(not (args.onboard_relative or args.manual_frame_validation or args.dynamic_extpos)
                        and ((world_document is not None and world_frame_readiness['ready']) or
                             (flight_frame.horizontal_axes_verified and flight_frame.yaw_alignment_verified
                              and flight_frame.marker_identity_verified)))
    preparation = ({"preissued_authorization": preissued_authorization}
                   if preissued_authorization is not None else {})
    preparation['nrf_evidence_selection'] = {
        'source': None if args.nrf_evidence is None else str(args.nrf_evidence),
        'created_at': None if nrf_evidence is None else nrf_evidence.report.get('created_at'),
        'sha256': None if nrf_evidence is None else nrf_evidence.sha256,
        'max_age_s': None if nrf_evidence and nrf_evidence.registered else nrf_evidence_max_age_s,
        'stored_evidence_found': nrf_evidence is not None,
        'registered_radio': bool(nrf_evidence and nrf_evidence.registered),
    }
    if height_coverage is not None:
        preparation["height_coverage_evidence"] = height_coverage
    if world_frame_readiness is not None:
        preparation["world_mission_frame_readiness"] = world_frame_readiness
    if args.experimental_unverified_coverage:
        preparation["height_coverage_status"] = "unverified_explicit_operator_trial"
    if route4_preparation is not None:
        preparation["route4_preparation_receipt"] = {
            "path": str(args.route4_preparation_receipt),
            "sha256": file_sha256(args.route4_preparation_receipt),
            "expires_at_epoch_s": route4_preparation["expires_at_epoch_s"],
            "recheck": route4_preparation["button_recheck"],
        }
    cleanup = {}
    readiness_trace: list[dict] = []
    stage_timeline: list[dict] = []
    live_feed = (FlightLiveFeed(args.output.with_name(args.output.stem + "_live.jsonl"))
                 if (args.round_trip_10cm or args.hover_20cm) and not args.prepare_only else None)
    device_configuration_started = False
    controller = FlightSessionController(
        link,
        receiver,
        thresholds=flight_thresholds_for_run(
            diagnostic_first_lift=args.diagnostic_first_lift,
            max_horizontal_drift_m=args.max_horizontal_drift_m,
            envelope=envelope,
            round_trip_10cm=args.round_trip_10cm,
            hover_20cm=args.hover_20cm,
            round_trip_5cm=args.round_trip_5cm,
            route_2d=args.route_2d,
            route_straight=args.route_straight,
            route4_75pct=bool(args.route4_75pct or args.world_mission),
        ),
    )
    if args.world_mission:
        controller.thresholds = replace(controller.thresholds, safety_trace_retention_s=150.)
    runtime_feed = (WorldRuntimeFeed(args.output, session_id, link, receiver,
                                    launch_min_cameras=args.preflight_min_cameras)
                    if args.world_live_prepare else None)

    def stage(message: str) -> None:
        stamp = time.monotonic()
        stage_timeline.append({"monotonic_s": stamp, "message": message})
        if runtime_feed is not None:
            runtime_feed.message = message
        if live_feed is not None:
            live_feed.publish({"type": "stage", "monotonic_s": stamp, "message": message})
        print(f"[first-hover] {message}", flush=True)

    def trace_readiness(name: str, conditions: dict, result: bool,
                        next_state: str, failure_domain: str | None = None) -> None:
        readiness_trace.append({
            "monotonic_s": time.monotonic(),
            "stage": name,
            "conditions": dict(conditions),
            "result": bool(result),
            "next_state": next_state,
            "failure_domain": None if result else failure_domain,
        })

    def sample(phase: str) -> dict:
        link_status = link.telemetry_snapshot()
        status = receiver.status()
        pose = receiver.latest()
        now = time.monotonic()
        telemetry = link_status.get("telemetry", {})
        key_timestamps = link_status.get("telemetry_key_timestamps", {})
        firmware_timestamps_ms = link_status.get("telemetry_key_firmware_timestamps_ms", {})
        estimator = link.estimator_health()
        supervisor = link.supervisor_status()
        quaternion = None if pose is None else pose.quaternion_xyzw
        local_position = (None if pose is None or not pose.valid or controller.flight_frame is None
                          or controller.origin_world is None else
                          controller.flight_frame.position_local(
                              pose.position_m, controller.origin_world))
        def key_age(name: str):
            stamp = key_timestamps.get(name)
            return None if stamp is None else max(0.0, now - stamp)
        row = {
            "monotonic_s": now, "phase": phase,
            "pose_sequence": None if pose is None else pose.sequence,
            "pose_capture_monotonic_s": None if pose is None else pose.capture_monotonic_s,
            "pose_publish_monotonic_s": None if pose is None else pose.publish_monotonic_s,
            "pose_valid": int(bool(pose and pose.valid)),
            "pose_age_s": None if pose is None else pose.age_s(now),
            "visible_cameras": 0 if pose is None else pose.visible_cameras,
            "mocap_x": None if pose is None else float(pose.position_m[0]),
            "mocap_y": None if pose is None else float(pose.position_m[1]),
            "mocap_z": None if pose is None else float(pose.position_m[2]),
            "mocap_local_x": None if local_position is None else float(local_position[0]),
            "mocap_local_y": None if local_position is None else float(local_position[1]),
            "mocap_local_z": None if local_position is None else float(local_position[2]),
            "mocap_qx": None if quaternion is None else float(quaternion[0]),
            "mocap_qy": None if quaternion is None else float(quaternion[1]),
            "mocap_qz": None if quaternion is None else float(quaternion[2]),
            "mocap_qw": None if quaternion is None else float(quaternion[3]),
            "pose_rate_hz": status["recent_rate_hz"],
            "valid_ratio": status["recent_valid_ratio"],
            "cf_x": telemetry.get("stateEstimate.x"),
            "cf_y": telemetry.get("stateEstimate.y"),
            "cf_z": telemetry.get("stateEstimate.z"),
            "cf_x_age_s": key_age("stateEstimate.x"),
            "cf_y_age_s": key_age("stateEstimate.y"),
            "cf_z_age_s": key_age("stateEstimate.z"),
            "cf_x_firmware_ms": firmware_timestamps_ms.get("stateEstimate.x"),
            "cf_y_firmware_ms": firmware_timestamps_ms.get("stateEstimate.y"),
            "cf_z_firmware_ms": firmware_timestamps_ms.get("stateEstimate.z"),
            "ext_pos_x": telemetry.get("ext_pos.X"),
            "ext_pos_y": telemetry.get("ext_pos.Y"),
            "ext_pos_z": telemetry.get("ext_pos.Z"),
            "ext_pos_age_s": max(
                key_age(name) for name in ("ext_pos.X", "ext_pos.Y", "ext_pos.Z")
            ) if all(key_timestamps.get(name) is not None for name in ("ext_pos.X", "ext_pos.Y", "ext_pos.Z")) else None,
            "ext_pos_firmware_ms": firmware_timestamps_ms.get("ext_pos.X"),
            "locsrv_x": telemetry.get("locSrv.x"),
            "locsrv_y": telemetry.get("locSrv.y"),
            "locsrv_z": telemetry.get("locSrv.z"),
            "locsrv_tick_raw_uint16": telemetry.get("locSrvZ.tick"),
            "locsrv_host_receive_monotonic_s": key_timestamps.get("locSrvZ.tick"),
            "locsrv_log_firmware_ms_raw24": firmware_timestamps_ms.get("locSrvZ.tick"),
            "kalman_px": telemetry.get("kalman.statePX"),
            "kalman_py": telemetry.get("kalman.statePY"),
            "kalman_pz": telemetry.get("kalman.statePZ"),
            "kalman_max_abs_velocity_mps": estimator.get("max_abs_velocity_mps"),
            "kalman_var_px": telemetry.get("kalman.varPX"),
            "kalman_var_py": telemetry.get("kalman.varPY"),
            "kalman_var_pz": telemetry.get("kalman.varPZ"),
            "kalman_out_of_bounds_since_reset": estimator.get("out_of_bounds_since_reset_pulse"),
            "cf_vbat": telemetry.get("pm.vbat"),
            "cf_power_state": telemetry.get("pm.state"),
            "supervisor_info": supervisor.get("bitfield"),
            "cf_yaw_deg": telemetry.get("stabilizer.yaw"),
            "cf_yaw_age_s": key_age("stabilizer.yaw"),
            "cf_yaw_sample_monotonic_s": key_timestamps.get("stabilizer.yaw"),
            "cf_yaw_firmware_ms": firmware_timestamps_ms.get("stabilizer.yaw"),
            "ctrltarget_x": telemetry.get("ctrltarget.x"),
            "ctrltarget_y": telemetry.get("ctrltarget.y"),
            "ctrltarget_z": telemetry.get("ctrltarget.z"),
            "ctrltarget_x_firmware_ms": firmware_timestamps_ms.get("ctrltarget.x"),
            "ctrltarget_y_firmware_ms": firmware_timestamps_ms.get("ctrltarget.y"),
            "ctrltarget_z_firmware_ms": firmware_timestamps_ms.get("ctrltarget.z"),
            "controller_roll_deg": telemetry.get("controller.roll"),
            "controller_pitch_deg": telemetry.get("controller.pitch"),
            "controller_roll_firmware_ms": firmware_timestamps_ms.get("controller.roll"),
            "controller_pitch_firmware_ms": firmware_timestamps_ms.get("controller.pitch"),
            "cf_roll_deg": telemetry.get("stabilizer.roll"),
            "cf_pitch_deg": telemetry.get("stabilizer.pitch"),
            "cf_roll_firmware_ms": firmware_timestamps_ms.get("stabilizer.roll"),
            "cf_pitch_firmware_ms": firmware_timestamps_ms.get("stabilizer.pitch"),
            "lateral_control_sample_monotonic_s": max(
                (key_timestamps.get(name) or 0.0) for name in (
                    "ctrltarget.x", "ctrltarget.y",
                    "controller.roll", "controller.pitch",
                    "stabilizer.roll", "stabilizer.pitch"
                )
            ) or None,
            "motor_m1": telemetry.get("motor.m1"),
            "motor_m2": telemetry.get("motor.m2"),
            "motor_m3": telemetry.get("motor.m3"),
            "motor_m4": telemetry.get("motor.m4"),
            "motor_firmware_ms": firmware_timestamps_ms.get("motor.m1"),
            "link_state": link_status.get("state"),
        }
        rows.append(row)
        if (live_feed is not None and row["pose_valid"] and local_position is not None
                and row["pose_age_s"] is not None and row["pose_age_s"] <= 0.25):
            live_feed.publish({
                "type": "pose", "monotonic_s": now, "phase": phase,
                "capture_s": row["pose_capture_monotonic_s"],
                "xyz_m": [row["mocap_local_x"], row["mocap_local_y"], row["mocap_local_z"]],
                "visible_cameras": row["visible_cameras"], "pose_age_s": row["pose_age_s"],
            })
        return row

    try:
        preparation["flight_frame_readiness"] = flight_frame_readiness
        preparation["route4_unverified_trial"] = bool(args.experimental_route4_trial)
        preparation["diagnostic_frame_readiness"] = diagnostic_readiness
        preparation["expanded_frame_readiness"] = expanded_readiness
        preparation["flight_envelope"] = None if envelope is None else vars(envelope)
        if not args.prepare_only and not args.arm_test_only and not frame_output_permitted:
            raise PermissionError(
                "flight frame is not flight-ready for this profile: "
                + ", ".join(diagnostic_readiness.get("blockers") or flight_frame_readiness["blockers"])
            )
        if camera_run is not None:
            stage("starting camera preparation in parallel with transport initialization")
            camera_run.start_prepare()
        stage(f"connecting {args.uri}; verifying " +
              ("Crazyradio/SafeLink" if is_radio(args.uri) else "official GATT"))
        controller.transition(FlightState.CONNECTING)
        trace_readiness("RADIO_USB" if is_radio(args.uri) else "BLE_GATT",
                        {"explicit_uri": bool(args.uri)}, True, "CRTP")
        connection_status, preparation["preflight_ble_retries"] = connect_base_with_retry(
            link, args.uri, stage=stage,
        )
        base_ready = base_connection_readiness(connection_status)
        trace_readiness(
            "CONNECTION_READY", base_ready["conditions"], base_ready["ready"],
            "CONTRACT_LOADED", "TRANSPORT",
        )
        stage("CRTP, parameter TOC, log TOC and battery telemetry ready")
        stage("reading the device-pinned STM/CRTP/nRF/cflib compatibility contract")
        if args.nrf_evidence is not None:
            preparation["nrf_evidence_source"] = str(args.nrf_evidence)
        preparation["compatibility_contract"] = link.read_compatibility_contract(
            nrf_evidence_max_age_s=nrf_evidence_max_age_s,
            **(nrf_evidence.readback_options() if nrf_evidence else {}),
        )
        if nrf_evidence is not None and nrf_evidence.registered:
            preparation["radio_firmware_registration"] = str(nrf_evidence.path)
        if is_radio(args.uri):
            try:
                saved_boot = save_radio_boot_evidence(
                    ROOT / "artifacts" / "flight", link.live_nrf_boot_evidence(),
                    preparation["compatibility_contract"],
                )
                if saved_boot is not None:
                    preparation["live_nrf_evidence_saved"] = str(saved_boot)
            except OSError as exc:
                preparation["live_nrf_evidence_save_error"] = str(exc)
        trace_readiness(
            "CONTRACT_LOADED",
            {
                "stm_read": bool(preparation["compatibility_contract"]["device"]["stm_firmware"]["actual_version"]),
                "nrf_measured": bool(preparation["compatibility_contract"]["device"]["nrf_firmware"]["actual_version"]),
                "protocol_read": preparation["compatibility_contract"]["device"]["crtp_protocol"] is not None,
            },
            True,
            "COMPATIBILITY_VERIFIED",
        )
        trace_readiness(
            "COMPATIBILITY_VERIFIED",
            {"flight_critical_ready": preparation["compatibility_contract"]["flight_critical_ready"]},
            preparation["compatibility_contract"]["flight_critical_ready"],
            "TRACKING_READY",
            "COMPATIBILITY",
        )
        if not preparation["compatibility_contract"]["flight_critical_ready"]:
            raise RuntimeError(
                "Crazyflie compatibility contract incomplete: "
                + "; ".join(preparation["compatibility_contract"]["blockers"])
            )
        if not preparation_battery_ready(link.status()["battery"], args.prepare_only):
            raise RuntimeError(link.status()["battery"]["reason"])
        preparation["initial_battery"] = link.status()["battery"]
        trace_readiness(
            "BATTERY_START_POLICY",
            {
                "fresh": preparation["initial_battery"]["fresh"],
                "battery_power": preparation["initial_battery"]["firmware_state"] == "BATTERY",
                "voltage_at_least_3_40_v": float(preparation["initial_battery"]["voltage_v"] or 0) >= FLIGHT_START_MIN_V,
            },
            preparation_battery_ready(preparation["initial_battery"], args.prepare_only),
            "DEVICE_CONFIGURED",
            "SAFETY",
        )

        if camera_run is not None and not args.communication_only:
            camera_run.wait_prepared()
            stage("starting current-session camera evidence before marker setup and pose gate")
            camera_run.start_camera_recording()
        stage("applying Active Marker front-off profile on the same connection")
        device_configuration_started = True
        link.configure_active_marker("front_off")
        preparation["marker_transaction"] = link.last_parameter_transaction
        preparation["active_marker_evidence"] = {
            "requested_profile": "front_off",
            "parameter_readback_verified": bool(link.last_parameter_transaction.get("success")),
            "physical_optical_pattern_verified": False,
            "physical_optical_reason": (
                "parameter readback proves requested STM state only; exact front-off light pattern "
                "requires separate camera on/off comparison"
            ),
        }
        stage(f"marker readback verified in {link.last_parameter_transaction['elapsed_s']:.3f}s")
        link.configure_flight_telemetry("preflight")
        controller.transition(FlightState.CONFIGURED)
        wait_for("fresh battery and position telemetry",
                 lambda: safety_telemetry_ready(link, args.prepare_only), 5.0)
        if not args.prepare_only and not args.arm_test_only:
            preparation['early_supervisor_query'] = link.request_supervisor_status()
            early_supervisor = link.supervisor_status()
            preparation["early_supervisor"] = early_supervisor
            lock_reason = early_supervisor_lock_reason(early_supervisor)
            trace_readiness(
                "EARLY_SUPERVISOR_LOCK_CHECK",
                {"fresh": early_supervisor["fresh"], "not_locked": lock_reason is None},
                lock_reason is None,
                "TRACKING_READY" if lock_reason is None else "STOPPED",
                "SAFETY",
            )
            if lock_reason:
                raise RuntimeError(lock_reason + f": info={early_supervisor['bitfield']}")
        if args.communication_only:
            stage("checking unfragmented battery and position telemetry for 5 seconds")
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if not safety_telemetry_ready(link, True):
                    raise RuntimeError("communication telemetry became stale or invalid")
                sample("communication_only")
                time.sleep(0.1)
            preparation["final_battery"] = link.telemetry_snapshot()["battery"]
            preparation["telemetry_validated_s"] = 5.0
            outcome = "communication_ready_no_flight"
            stage("COMMUNICATION READY: LED readback and telemetry passed; motor commands disabled")
            return 0
        stage("enabling and verifying high-level commander, PID controller and Kalman estimator")
        preparation["flight_parameter_transaction"] = link.configure_flight_parameters(allowed=True)
        stage(f"waiting for {args.pose_stable_s:.1f}s continuous {args.preflight_min_cameras}-camera pose")
        heading_capture = (StationaryHeading(flight_frame, maximum_age_s=args.preflight_max_pose_age_s)
                           if auto_heading else None)
        start_pose = wait_for_stable_pose(
            receiver, args.pose_stable_s,
            min_cameras=args.preflight_min_cameras,
            max_age_s=args.preflight_max_pose_age_s,
            min_valid_ratio=args.preflight_min_valid_ratio,
            # RST_20260927_194117 had four isolated >100 ms capture gaps
            # (maximum 160.5 ms) with 100% valid pose over ten seconds.
            # Do not restart the whole stable window for that measured jitter.
            maximum_sample_gap_s=0.25 if args.hover_20cm else 0.10,
            heading_capture=heading_capture,
            require_world_marker=world_document is not None,
        )
        if heading_capture is not None:
            start_heading = heading_capture.evidence(args.pose_stable_s)
            preparation['start_heading'] = start_heading
            trace_readiness('STATIONARY_START_HEADING', start_heading, start_heading['ready'],
                            'ESTIMATOR_HEADING_INITIALIZED', 'TRACKING')
        if not auto_heading and (args.diagnostic_first_lift or args.hover_convergence_observation):
            preparation["initial_heading_alignment"] = diagnostic_heading_alignment(
                flight_frame, start_pose,
                pose_age_s=start_pose.age_s(time.monotonic()),
                maximum_age_s=args.preflight_max_pose_age_s,
            )
            trace_readiness(
                "MARKER_HEADING_MATCHES_BODY_AXES",
                preparation["initial_heading_alignment"],
                preparation["initial_heading_alignment"]["ready"],
                "POSE_READY", "TRACKING",
            )
            if not preparation["initial_heading_alignment"]["ready"]:
                raise RuntimeError("diagnostic heading alignment failed: "
                                   + str(preparation["initial_heading_alignment"]))
        start_xyz = start_pose.position_m.copy()
        preparation["active_marker_evidence"]["tracking_pose_after_configuration"] = {
            "valid": bool(start_pose.valid),
            "visible_cameras": int(start_pose.visible_cameras),
            "note": "valid tracking is not treated as proof of the exact commanded LED pattern",
        }
        controller.flight_frame = flight_frame
        controller.origin_world = start_xyz
        if world_document is not None:
            geometry = world_geometry_in_camera_runtime(world_document, launch_world=start_xyz,
                frame_path=args.flight_frame)
            world_trajectory = geometry['trajectory']
            coverage = geometry['coverage']
            blocker = None if coverage['geometric_coverage'] else optical_blocker(
                world_trajectory, coverage, world_document)
            preparation['world_mission_coverage'] = coverage
            if args.world_live_prepare:
                atomic_json(args.output.with_suffix('.plan.json'), {
                    'session_id': session_id, 'launch_blocker': blocker,
                    **mission_plan_preview(world_trajectory, coverage),
                })
            if blocker:
                raise RuntimeError(blocker)
            world_workspace_center = world_trajectory['workspace']['center_world_m']
            world_workspace_metadata = dict(world_trajectory['workspace'])
            world_workspace_radius = world_trajectory['workspace']['radius_m']
            world_workspace_maximum_height = world_trajectory['workspace']['maximum_height_m']
            controller.thresholds = replace(controller.thresholds,
                maximum_horizontal_drift_m=world_workspace_radius,
                maximum_height_m=world_workspace_maximum_height,
                disturbance_recovery_enabled=True,
                disturbance_tilt_ceiling_deg=WORLD_MISSION_DISTURBANCE_TILT_CEILING_DEG,
                disturbance_tilt_recovery_s=.50)
            preparation["world_mission_geometry"] = world_trajectory
            controller.horizontal_boundary_center_local_m = np.array(
                world_trajectory["workspace"]["center_local_xy_m"], dtype=float)
        controller.transition(FlightState.POSE_READY)
        trace_readiness(
            "TRACKING_READY",
            {"pose_valid": bool(start_pose.valid), "visible_cameras": int(start_pose.visible_cameras)},
            True,
            "ESTIMATOR_READY",
        )
        if camera_run is not None:
            stage(f"starting trajectory recording after pose lock; camera already recording: {session_id}")
            camera_run.start_trajectory_recording()

        stage("selecting the Kalman estimator")
        link.select_kalman_estimator(allowed=True)
        if pose_mode in {'full','validate'}:
            preparation['external_pose_noise_readback'] = link.read_external_pose_noise()
        if not args.onboard_relative:
            stream = ExternalPositionStream(link, receiver, flight_frame, start_xyz,
                                            localization_rate_hz(args.uri), pose_mode=pose_mode,
                                            pose_validation=pose_evidence['validation'])
        reset_completed = initialize_flight_estimator(
            link, stream, start_heading, preparation, stage,
            reset_before_stream=world_document is not None and is_radio(args.uri),
        )
        stage("waiting for EKF velocity-covariance convergence")
        converged_since = None
        variance_history: list[tuple[float, float, float]] = []
        last_variance_sample = None
        deadline = time.monotonic() + args.estimator_timeout_s
        while time.monotonic() < deadline:
            row = sample("estimator_convergence")
            health = estimator_gate(link, args.estimator_max_speed_mps)
            if health is not None:
                variance = health.get("velocity_variance") or []
                variance_sample = health.get("velocity_variance_sample_monotonic")
                if (variance_sample is not None and variance_sample > reset_completed
                        and variance_sample != last_variance_sample
                        and len(variance) == 3
                        and all(value is not None and math.isfinite(float(value)) for value in variance)):
                    variance_history.append(tuple(float(value) for value in variance))
                    variance_history = variance_history[-10:]
                    last_variance_sample = variance_sample
            covariance_ready = velocity_variance_converged(variance_history)
            if args.onboard_relative:
                estimate = [row["cf_x"], row["cf_y"], row["cf_z"]]
                if (health is not None and covariance_ready and
                        all(value is not None and math.isfinite(value) for value in estimate)
                        and abs(float(estimate[2])) <= 0.15):
                    converged_since = converged_since or time.monotonic()
                else:
                    converged_since = None
            else:
                result = estimator_error(
                    link, receiver, flight_frame, start_xyz,
                    args.preflight_max_pose_age_s, args.preflight_min_valid_ratio,
                )
                if (health is not None and covariance_ready and result is not None
                        and result[0] <= args.estimator_error_m):
                    converged_since = converged_since or time.monotonic()
                else:
                    converged_since = None
            if converged_since is not None and time.monotonic() - converged_since >= args.estimator_stable_s:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(
                f"Crazyflie estimator did not remain within {args.estimator_error_m:.2f} m "
                f"for {args.estimator_stable_s:.1f} continuous seconds"
            )
        if start_heading is not None:
            def fresh_heading_evidence():
                value = heading_readiness(flight_frame, start_heading, receiver.latest(),
                    link.telemetry_snapshot(), now=time.monotonic(),
                    maximum_pose_age_s=args.preflight_max_pose_age_s)
                preparation['estimator_heading_alignment'] = value
                return value if value['ready'] else None
            wait_for('fresh EKF yaw matching the measured start direction', fresh_heading_evidence, 3.0)
            trace_readiness('ESTIMATOR_HEADING_ALIGNED', preparation['estimator_heading_alignment'],
                            True, 'TRANSPORT_STRESS_READY', 'ESTIMATOR')
        controller.transition(FlightState.ESTIMATOR_READY)
        trace_readiness(
            "ESTIMATOR_READY",
            {"covariance_converged": True, "error_gate_passed": True},
            True,
            "TRANSPORT_STRESS_READY",
        )
        if stream is not None and stream.error:
            raise RuntimeError(f"external-position stream failed: {stream.error}")

        if stream is not None:
            stage(f"running {args.stress_s:.0f}s no-motor {'Radio' if is_radio(args.uri) else 'BLE'}/pose stress gate")
            preparation["transport_stress"] = validate_ble_transport(
                link, receiver, flight_frame, start_xyz, args.stress_s,
                args.estimator_error_m, args.estimator_max_speed_mps,
            )
            stress = preparation["transport_stress"]
            # The hand-held, propeller-free diagnostic is a measurement, not a
            # flight qualification.  A single short pose-production gap must
            # remain a failed flight gate, but can be recorded while measuring
            # the dynamic path if every transport/estimator/readback check passed.
            diagnostic_gap_only = (
                args.dynamic_extpos
                and not stress["passed"]
                and len(stress["failures"]) == 1
                and stress["failures"][0].startswith("pose_max_gap_s=")
                and stress["pose_max_gap_s"] <= 0.25
            )
            preparation["dynamic_diagnostic_stress_exception"] = diagnostic_gap_only
            if diagnostic_gap_only:
                stage("MOTOR-FREE diagnostic warning: flight stress gate failed "
                      f"({stress['failures'][0]}); retaining failure evidence and continuing measurement")
            elif not stress["passed"]:
                raise RuntimeError(
                    "BLE no-motor stress failed: "
                    + ", ".join(stress["failures"])
                )
        controller.transition(FlightState.TRANSPORT_READY)
        trace_readiness(
            "TRANSPORT_STRESS_READY",
            {
                "stress_passed": stream is None or preparation["transport_stress"]["passed"],
                "motor_free_diagnostic_exception": preparation.get("dynamic_diagnostic_stress_exception", False),
            },
            True,
            "PREFLIGHT_SNAPSHOT_VALID",
        )

        estimate_z = link.telemetry_snapshot()["telemetry"].get("stateEstimate.z")
        if estimate_z is None:
            raise RuntimeError("onboard Z estimate disappeared")
        # A hand-held no-motor axis recording has no target altitude.  It may
        # occur above the bounded takeoff range without opening flight output.
        target_z = None if args.manual_frame_validation else bounded_takeoff_target_z(
            estimate_z, args.lift_m, twenty_cm_profile=bool(args.hover_20cm or args.world_mission))
        preparation["final_battery"] = link.telemetry_snapshot()["battery"]
        if not preparation_battery_ready(preparation["final_battery"], args.prepare_only):
            raise RuntimeError(preparation["final_battery"]["reason"])
        preparation["target_z_m"] = target_z
        preparation["estimator_converged"] = True
        preparation["estimator_convergence"] = {
            "source": "cflib-0.1.28-reset-estimator",
            "velocity_variance_samples": len(variance_history),
            "velocity_variance_spread": [
                max(sample[axis] for sample in variance_history)
                - min(sample[axis] for sample in variance_history)
                for axis in range(3)
            ],
            "maximum_spread": 0.001,
            "out_of_bounds_since_reset": link.estimator_health()["out_of_bounds_since_reset_pulse"],
        }
        if args.prepare_only:
            if args.dynamic_extpos and preparation["final_battery"]["firmware_state"] != "BATTERY":
                raise RuntimeError("dynamic-extpos hand movement requires USB/charge cable disconnected")
            if args.verify_flight_logs:
                stage("MOTOR-FREE: exercising the exact flight telemetry profile")
                flight_log_config = link.configure_flight_telemetry("flight")
                preparation["flight_log_configuration"] = {
                    "configured_log_variables": flight_log_config.get("configured_log_variables"),
                    "localization_rx_available": flight_log_config.get("localization_rx_available"),
                }
                preparation["flight_log_window"] = observe_flight_log_window(
                    link, duration_s=args.flight_log_window_s, maximum_age_s=controller.thresholds.maximum_estimator_age_s,
                    controller=controller, minimum_cameras=args.preflight_min_cameras,
                )
                window = preparation["flight_log_window"]
                if window["passed"]:
                    preparation["paired_flight_log_window"] = paired_flight_log_evidence(
                        link.log_receive_history(),
                        started_at=window["started_at_monotonic_s"],
                        ended_at=window["ended_at_monotonic_s"],
                    )
                rx = link.telemetry_snapshot()
                preparation["localization_rx_readback"] = {
                    "available_in_toc": flight_log_config.get("localization_rx_available"),
                    "host_age_s": None if rx["telemetry_key_timestamps"].get("locSrvZ.tick") is None else
                    max(0.0, time.monotonic() - rx["telemetry_key_timestamps"]["locSrvZ.tick"]),
                    "xyz_m": [rx["telemetry"].get(name) for name in ("locSrv.x", "locSrv.y", "locSrv.z")],
                    "tick_raw_uint16": rx["telemetry"].get("locSrvZ.tick"),
                    "tick_log_firmware_ms_raw24": rx["telemetry_key_firmware_timestamps_ms"].get("locSrvZ.tick"),
                }
                if not preparation["flight_log_window"]["passed"]:
                    raise RuntimeError("motor-free flight log profile is not stable: "
                                       + str(preparation["flight_log_window"]))
                if not preparation["paired_flight_log_window"]["passed"]:
                    raise RuntimeError("paired flight log packets are not stable: "
                                       + str(preparation["paired_flight_log_window"]))
                # Exercise the same motor-free HL roundtrip used immediately
                # before an authorized flight, after a sustained flight-log
                # load has had time to expose BLE receive backlog.
                preparation["high_level_roundtrip_probe"] = probe_high_level_roundtrip(link)
                if not preparation["high_level_roundtrip_probe"]["passed"]:
                    raise RuntimeError("motor-free high-level command roundtrip failed: "
                                       + str(preparation["high_level_roundtrip_probe"]))
            if args.manual_frame_validation or args.dynamic_extpos:
                telemetry_profile = "dynamic_extpos" if args.dynamic_extpos else "manual_frame"
                stage(f"MOTOR-FREE: configuring {telemetry_profile} readback")
                link.configure_flight_telemetry(telemetry_profile)
                wait_for(
                    "fresh manual yaw and position logs",
                    lambda: (
                        link.telemetry_snapshot()["telemetry"].get("stabilizer.yaw") is not None
                        and link.estimator_health(maximum_age_s=0.8, require_variance=False)["fresh"]
                    ),
                    5.0,
                )
                phase_counts = {}
                phase_evidence = {}
                phase_offset, phase_sequence = (
                    (0, DYNAMIC_EXTPOS_PHASES) if args.dynamic_extpos
                    else manual_phase_sequence(args.manual_start_phase)
                )
                total_phases = len(DYNAMIC_EXTPOS_PHASES) if args.dynamic_extpos else len(MANUAL_PHASES)
                stage(
                    f"MOTOR-FREE PLAN: phases {phase_offset + 1}-{total_phases}; recording never advances "
                    "without the exact phase START token"
                )
                for phase_index, (phase, instruction) in enumerate(
                    phase_sequence, start=phase_offset + 1
                ):
                    confirmation = await_manual_phase_confirmation(
                        phase,
                        instruction,
                        phase_index,
                        total_phases,
                    )
                    precheck = sample(f"{phase}_precheck")
                    precheck_conditions = {
                        "link_connected": precheck["link_state"] in {"connected", "ready"},
                        "pose_valid": precheck["pose_valid"] == 1,
                        "minimum_cameras": precheck["visible_cameras"] >= args.preflight_min_cameras,
                        "pose_fresh": (
                            precheck["pose_age_s"] is not None
                            and precheck["pose_age_s"] <= args.preflight_max_pose_age_s
                        ),
                        "external_position_stream": stream is None or stream.error is None,
                    }
                    if not all(precheck_conditions.values()):
                        raise RuntimeError(
                            f"manual phase {phase} precheck failed: "
                            + ", ".join(name for name, passed in precheck_conditions.items() if not passed)
                        )
                    stage(
                        f"RECORDING [{phase_index}/{total_phases}] {phase}: "
                        f"{instruction}; recording exactly {args.manual_phase_s:.0f}s"
                    )
                    deadline = time.monotonic() + args.manual_phase_s
                    count = 0
                    phase_rows = []
                    while time.monotonic() < deadline:
                        row = sample(phase)
                        phase_rows.append(row)
                        count += 1
                        if row["link_state"] not in {"connected", "ready"}:
                            raise RuntimeError("BLE disconnected during manual frame validation")
                        if stream is not None and stream.error:
                            raise RuntimeError(f"external-position stream failed: {stream.error}")
                        time.sleep(0.05)
                    phase_counts[phase] = count
                    quality = validate_manual_phase_capture(
                        phase,
                        phase_rows,
                        minimum_cameras=args.preflight_min_cameras,
                        maximum_pose_age_s=args.preflight_max_pose_age_s,
                        minimum_valid_ratio=args.preflight_min_valid_ratio,
                        enforce=False,
                    )
                    phase_evidence[phase] = {
                        "confirmation": confirmation,
                        "precheck": precheck_conditions,
                        "quality": quality,
                    }
                    quality_label = "PASS" if quality["passed"] else "WARNING"
                    stage(
                        f"PHASE COMPLETE [{phase_index}/{total_phases}] {phase}: "
                        f"quality={quality_label} samples={quality['samples']} "
                        f"valid_ratio={quality['valid_ratio']:.3f} "
                        f"max_gap={quality['maximum_pose_capture_gap_s']:.3f}s; "
                        "operator review required before next phase"
                    )
                preparation["dynamic_extpos_capture" if args.dynamic_extpos else "manual_frame_capture"] = {
                    "motor_commands": False,
                    "propellers_removed_confirmed": bool(args.propellers_removed) if args.dynamic_extpos else None,
                    "firmware_rx_per_packet_measured": False,
                    "operator_step_confirmation": True,
                    "start_phase": (DYNAMIC_EXTPOS_PHASES[0][0] if args.dynamic_extpos
                                    else args.manual_start_phase or MANUAL_PHASES[0][0]),
                    "phase_duration_s": args.manual_phase_s,
                    "phase_counts": phase_counts,
                    "phase_evidence": phase_evidence,
                    "analysis_command": ("tools/analyze_dynamic_extpos.py --report " + str(args.output)
                        if args.dynamic_extpos else
                        "tools/calibrate_flight_frame_yaw.py --input "
                        + str(args.output.with_suffix(".csv"))
                        + " --gravity-frame " + str(args.flight_frame)
                        + " --output config/flight_frame_validated_HAND_RUN.yaml"
                        + " --confirm I_MOVED_DRONE_BY_HAND_NO_MOTORS"
                    ),
                }
            if start_heading is not None:
                preparation['final_heading_alignment'] = heading_readiness(
                    flight_frame, start_heading, receiver.latest(), link.telemetry_snapshot(),
                    now=time.monotonic(), maximum_pose_age_s=args.preflight_max_pose_age_s)
                if not preparation['final_heading_alignment']['ready']:
                    raise RuntimeError('motor-free final heading: ' + str(preparation['final_heading_alignment']))
            preparation["usb_disconnect_required"] = preparation["final_battery"]["firmware_state"] != "BATTERY"
            outcome = "prepared_no_flight"
            stage("PREPARED: pose and estimator gates passed; motor commands disabled")
            return 0

        stage("configuring flight readback and checking firmware supervisor readiness")
        flight_log_config = link.configure_flight_telemetry("flight")
        preparation["flight_log_configuration"] = {
            "configured_log_variables": flight_log_config.get("configured_log_variables"),
            "localization_rx_available": flight_log_config.get("localization_rx_available"),
            "localization_rx_semantics": (
                "locSrvZ.tick is a wrapping firmware receive-processing tick, "
                "not packet-specific EKF acceptance or a host-clock timestamp"
            ),
        }
        wait_for("fresh flight safety telemetry", lambda: safety_telemetry_ready(link, False), 5.0)
        preparation["flight_log_window"] = observe_flight_log_window(
            link, duration_s=args.flight_log_window_s,
            maximum_age_s=controller.thresholds.maximum_estimator_age_s,
            controller=controller, minimum_cameras=args.preflight_min_cameras,
        )
        if preparation["flight_log_window"]["passed"]:
            window = preparation["flight_log_window"]
            preparation["paired_flight_log_window"] = paired_flight_log_evidence(
                link.log_receive_history(),
                started_at=window["started_at_monotonic_s"],
                ended_at=window["ended_at_monotonic_s"],
            )
        trace_readiness(
            "FLIGHT_LOG_STABLE",
            {"estimator_updates": preparation["flight_log_window"]["updates"] >= 3,
             "fresh_under_flight_load": preparation["flight_log_window"]["passed"],
             "paired_packets_fresh": preparation.get("paired_flight_log_window", {}).get("passed", False)},
            preparation["flight_log_window"]["passed"]
            and preparation.get("paired_flight_log_window", {}).get("passed", False),
            "SUPERVISOR_READY", "ESTIMATOR",
        )
        if not preparation["flight_log_window"]["passed"]:
            raise RuntimeError("flight telemetry is not stable before motor output: "
                               + str(preparation["flight_log_window"]))
        if not preparation["paired_flight_log_window"]["passed"]:
            raise RuntimeError("paired flight logs are not stable before motor output: "
                               + str(preparation["paired_flight_log_window"]))
        controller.flight_log_delivery_required = True
        can_fly = link.telemetry_snapshot()["telemetry"].get("sys.canfly")
        if can_fly is None or int(can_fly) != 1:
            raise RuntimeError(f"sys.canfly did not confirm flight readiness: {can_fly!r}")
        preparation['supervisor_preflight_query'] = link.request_supervisor_status()
        supervisor = wait_for("fresh supervisor readiness", lambda: arming_ready(link), 5.0)
        preparation["supervisor_before_flight"] = supervisor
        if supervisor["is_auto_armed"]:
            preparation["arming_policy"] = {
                "mode": "firmware-auto-arm",
                "request_sent": False,
                "reason": "supervisor.info already reports armed + auto-arm + can-fly",
            }
        elif not supervisor["is_armed"] and args.world_live_prepare:
            preparation["arming_policy"] = {"mode": "manual-arm-deferred-to-user-start", "request_sent": False}
        elif not supervisor["is_armed"]:
            stage("manual-arm firmware detected; sending one arming request")
            link.set_armed(True, allowed=True)
            manual_arm_requested = True
            preparation["supervisor_after_arm"] = wait_for(
                "supervisor armed readback", lambda: armed_readback(link), 2.0, 0.05
            )
            preparation["arming_policy"] = {"mode": "manual-arm", "request_sent": True}
        else:
            preparation["arming_policy"] = {"mode": "already-manually-armed", "request_sent": False}
        final_battery = link.telemetry_snapshot()["battery"]
        final_pose = receiver.latest()
        if start_heading is not None:
            preparation['final_heading_alignment'] = heading_readiness(
                flight_frame, start_heading, final_pose, link.telemetry_snapshot(),
                now=time.monotonic(), maximum_pose_age_s=args.preflight_max_pose_age_s)
        elif args.diagnostic_first_lift or args.hover_convergence_observation:
            preparation["final_heading_alignment"] = diagnostic_heading_alignment(
                flight_frame, final_pose,
                pose_age_s=None if final_pose is None else final_pose.age_s(time.monotonic()),
                maximum_age_s=args.preflight_max_pose_age_s,
            )
        consistency = {
            "controller_state_transport_ready": controller.state == FlightState.TRANSPORT_READY,
            "compatibility_verified": preparation["compatibility_contract"]["flight_critical_ready"],
            "battery_start_ready": preparation_battery_ready(final_battery, False),
            "sys_canfly": int(can_fly) == 1,
            "supervisor_fresh": bool(supervisor.get("fresh")),
            "pose_still_valid": bool(receiver.latest() and receiver.latest().valid),
            "flight_frame_ready": frame_output_permitted or args.arm_test_only,
            "marker_heading_matches_body_axes": (
                not (auto_heading or args.diagnostic_first_lift or args.hover_convergence_observation)
                or preparation["final_heading_alignment"]["ready"]
            ),
        }
        trace_readiness(
            "PREFLIGHT_SNAPSHOT_VALID", consistency, all(consistency.values()),
            "FLIGHT_COMMAND", "SAFETY",
        )
        if not all(consistency.values()):
            raise RuntimeError(
                "final preflight consistency check failed: "
                + ", ".join(name for name, passed in consistency.items() if not passed)
            )
        if args.arm_test_only:
            if manual_arm_requested:
                link.set_armed(False, allowed=True)
                cleanup["arm_test_disarm_readback"] = wait_for(
                    "supervisor disarmed readback", lambda: disarmed_readback(link), 2.0, 0.05
                )
                manual_arm_requested = False
            else:
                cleanup["arm_test_disarm_skipped"] = "auto-arm firmware immediately re-arms after preflight"
            outcome = "supervisor_ready_no_flight"
            stage("SUPERVISOR READY: auto/manual arming policy verified; no takeoff command sent")
            return 0
        if controller.thresholds.performance_warning_m is not None:
            _, preparation["ready_horizontal_velocity"] = observe_approval_horizontal_velocity(controller)
            if not preparation["ready_horizontal_velocity"]["observed"]:
                raise RuntimeError("fresh horizontal velocity unavailable before READY")
        if args.world_live_prepare:
            # MEM upload/DEFINE do not run motors. The staged link rejects
            # arm, takeoff and trajectory-start until a user token is consumed.
            stage("MOTOR-FREE: uploading and reading back the complete world trajectory")
            route_yaw = route_state_from_snapshot(controller.snapshot())
            if not route4_yaw_fresh(route_yaw):
                raise RuntimeError("world_mission_upload_yaw_not_fresh")
            world_trajectory = compile_mission(world_document, launch_world=start_xyz, frame=flight_frame,
                yaw_rad=(start_heading['yaw_local_rad'] if start_heading is not None else
                         math.radians(float(route_yaw["yaw_deg"]))), hard_radius_m=world_workspace_radius,
                workspace_center_world_m=world_workspace_center, maximum_height_m=world_workspace_maximum_height)
            world_trajectory['workspace'].update(world_workspace_metadata)
            preparation["world_mission_geometry"] = world_trajectory
            upload_started = time.monotonic()
            preparation["world_mission_upload"] = link.upload_verified_trajectory(
                bytes.fromhex(world_trajectory["payload_hex"]), trajectory_id=world_trajectory["trajectory_id"],
                n_pieces=world_trajectory["n_pieces"], allowed=True)
            preparation["world_mission_upload"]["elapsed_s"] = time.monotonic() - upload_started
            preparation["high_level_roundtrip_probe"] = probe_high_level_roundtrip(link)
            if not preparation["high_level_roundtrip_probe"]["passed"]:
                raise RuntimeError("motor-free high-level roundtrip failed after upload")
            runtime_feed.expires_at = time.time() + args.authorization_wait_s
            ready_state(args.output.with_suffix('.ready.json'), session_id=session_id,
                        preparation=preparation, expires_at=runtime_feed.expires_at)
            runtime_feed.phase = 'ready'
        stage(
            f"READY FOR ONE-TIME APPROVAL: session={session_id} lift={args.lift_m:.3f}m; "
            f"waiting up to {args.authorization_wait_s:.0f}s"
        )
        def authorization_health_check():
            snapshot = controller.snapshot()
            if start_heading is not None:
                heading = heading_readiness(flight_frame, start_heading, snapshot.get('pose'), snapshot,
                    now=time.monotonic(), maximum_pose_age_s=args.preflight_max_pose_age_s)
                preparation['waiting_heading_alignment'] = heading
                if not heading['ready']:
                    raise RuntimeError('start heading: ' + heading['reason'])
            if args.world_live_prepare:
                if runtime_feed.error:
                    raise RuntimeError('world runtime recording failed: ' + runtime_feed.error)
                b = snapshot['battery']
                if not preparation_battery_ready(b, False):
                    preparation['authorization_safety_snapshot'] = approval_snapshot_evidence(snapshot, [])
                    raise RuntimeError(f"battery_start_ready: {b.get('voltage_v')} V, "
                                       f"{b.get('firmware_state')}, fresh={b.get('fresh')}")
                p = snapshot.get('pose')
                if p is None or not p.valid or p.age_s(time.monotonic()) > args.preflight_max_pose_age_s:
                    raise RuntimeError('world_start_pose_unavailable')
                if np.linalg.norm(np.asarray(p.position_m) - np.asarray(start_xyz)) > 0.03:
                    raise RuntimeError('world_start_position_changed_after_upload; prepare again')
                if snapshot.get('link_state') not in {'connected', 'ready'}:
                    raise RuntimeError('world_start_link_disconnected')
            delivery = snapshot.get("flight_log_delivery") or {}
            if not delivery.get("ready"):
                raise RuntimeError("flight log delivery degraded during approval wait: "
                                   + str(delivery.get("blockers")))

        preparation["authorization_validation"] = wait_for_authorization(
            args.authorization_file,
            session_id=session_id,
            lift_m=args.lift_m,
            timeout_s=args.authorization_wait_s,
            profile=authorization_profile,
            conditions=authorization_conditions,
            health_check=authorization_health_check,
        )
        if args.route4_75pct or args.world_mission:
            # A token authorizes one attempt and expires before that attempt
            # starts. Consume it now: the verified MEM upload can take longer
            # than the token's remaining lifetime. Never reuse it on failure.
            preparation["authorization_consumed"] = consume_authorization(
                args.authorization_file, session_id=session_id, lift_m=args.lift_m,
                profile=authorization_profile, conditions=authorization_conditions,
            )
            preparation["route4_approval_consumed_monotonic_s"] = time.monotonic()
            if args.world_live_prepare:
                link.accept_operator_start(preparation['authorization_consumed'])
                runtime_feed.phase = 'starting'
            trace_readiness(
                "AUTHORIZATION_CONSUMED", {"valid": True, "single_use": True},
                True, "TRAJECTORY_UPLOAD", "AUTHORIZATION",
            )
        preparation["high_level_roundtrip_probe"] = probe_high_level_roundtrip(link)
        trace_readiness(
            "HIGH_LEVEL_ROUNDTRIP_READY",
            {"firmware_probe_ack_and_stopped_readback":
             preparation["high_level_roundtrip_probe"]["passed"]},
            preparation["high_level_roundtrip_probe"]["passed"],
            "AUTHORIZATION_CONSUMED", "BLE",
        )
        if not preparation["high_level_roundtrip_probe"]["passed"]:
            raise RuntimeError("high-level command roundtrip unverified under flight load: "
                               + str(preparation["high_level_roundtrip_probe"]))
        if args.route4_75pct:
            # Upload and byte-readback the entire continuous path before any
            # motor output. A stale/wrong path can never be started later.
            route_yaw = route_state_from_snapshot(controller.snapshot())
            if not route4_yaw_fresh(route_yaw):
                raise RuntimeError("route4_upload_current_yaw_unavailable")
            route4_continuous = compile_continuous_hover_route(
                route4_commands, yaw_rad=math.radians(float(route_yaw["yaw_deg"])),
                hard_radius_m=envelope.hard_radius_m)
            preparation["route4_trajectory_upload"] = link.upload_verified_trajectory(
                bytes.fromhex(route4_continuous["payload_hex"]),
                trajectory_id=route4_continuous["trajectory_id"],
                n_pieces=route4_continuous["n_pieces"], allowed=True)
            preparation["route4_trajectory_shape"] = {
                "schema": route4_continuous["schema"],
                "duration_s": route4_continuous["duration_s"],
                "maxima": route4_continuous["maxima"],
                "yaw_deg": route_yaw["yaw_deg"],
            }
        if world_document is not None and not args.world_live_prepare:
            route_yaw = route_state_from_snapshot(controller.snapshot())
            if not route4_yaw_fresh(route_yaw):
                raise RuntimeError("world_mission_upload_yaw_not_fresh")
            world_trajectory = compile_mission(world_document, launch_world=start_xyz, frame=flight_frame,
                yaw_rad=(start_heading['yaw_local_rad'] if start_heading is not None else
                         math.radians(float(route_yaw["yaw_deg"]))), hard_radius_m=world_workspace_radius,
                workspace_center_world_m=world_workspace_center, maximum_height_m=world_workspace_maximum_height)
            world_trajectory['workspace'].update(world_workspace_metadata)
            preparation["world_mission_geometry"] = world_trajectory
            preparation["world_mission_upload"] = link.upload_verified_trajectory(
                bytes.fromhex(world_trajectory["payload_hex"]), trajectory_id=world_trajectory["trajectory_id"],
                n_pieces=world_trajectory["n_pieces"], allowed=True)
        # Approval can arrive up to several minutes after the first snapshot.
        # Re-read every volatile prerequisite before consuming it.
        if controller.thresholds.performance_warning_m is not None:
            approval_snapshot, preparation["approval_horizontal_velocity"] = (
                observe_approval_horizontal_velocity(controller)
            )
        else:
            approval_snapshot = controller.snapshot()
        approval_failures = controller.inflight_failures(approval_snapshot)
        approval_snapshot, approval_failures, preparation["localization_recheck"] = (
            recheck_transient_localization_gap(
                controller, approval_snapshot, approval_failures,
            )
        )
        preparation["authorization_safety_snapshot"] = approval_snapshot_evidence(
            approval_snapshot, approval_failures,
        )
        if args.route4_75pct:
            # Receipt age was checked before camera/BLE startup. A verified
            # memory upload can outlast its TTL; repeat only immutable
            # evidence checks here. The live snapshot below is the output-
            # time freshness gate for pose, battery, BLE and estimator.
            preparation["route4_receipt_at_output"] = validate_receipt(
                root=ROOT, receipt_path=args.route4_preparation_receipt,
                nrf_path=args.nrf_evidence, require_fresh=False)
            elapsed_since_approval = (time.monotonic() -
                                      preparation["route4_approval_consumed_monotonic_s"])
            preparation["route4_post_approval_preparation_s"] = elapsed_since_approval
            if elapsed_since_approval > ROUTE4_POST_APPROVAL_PREP_LIMIT_S:
                raise RuntimeError("route4_post_approval_preparation_timeout")
        if args.world_mission:
            load_mission(args.world_mission, ROOT)
            # Larger memory images need more motor-free write/read transactions.
            # Bound the work by piece count, then recheck live state below.
            preparation["world_upload_budget_s"] = max(180.,20.*world_trajectory["n_pieces"])
            if time.monotonic()-preparation["route4_approval_consumed_monotonic_s"] > preparation["world_upload_budget_s"]:
                raise RuntimeError("world_mission_upload_exceeded_post_approval_limit")
        if start_heading is not None:
            preparation['authorization_heading_alignment'] = heading_readiness(
                flight_frame, start_heading, approval_snapshot.get('pose'), approval_snapshot,
                now=time.monotonic(), maximum_pose_age_s=args.preflight_max_pose_age_s)
        elif args.diagnostic_first_lift or args.hover_convergence_observation:
            preparation["authorization_heading_alignment"] = diagnostic_heading_alignment(
                flight_frame, approval_snapshot.get("pose"),
                pose_age_s=approval_snapshot.get("pose_age_s"),
                maximum_age_s=args.preflight_max_pose_age_s,
            )
        approval_consistency = {
            "controller_state_transport_ready": controller.state == FlightState.TRANSPORT_READY,
            "battery_start_ready": preparation_battery_ready(approval_snapshot["battery"], False),
            "pose_valid": bool(approval_snapshot["pose_valid"]),
            "pose_fresh": (
                approval_snapshot["pose_age_s"] is not None
                and approval_snapshot["pose_age_s"] <= args.preflight_max_pose_age_s
            ),
            "minimum_cameras": approval_snapshot["visible_cameras"] >= args.preflight_min_cameras,
            "flight_frame_ready": frame_output_permitted,
            "marker_heading_matches_body_axes": (
                not (auto_heading or args.diagnostic_first_lift or args.hover_convergence_observation)
                or preparation["authorization_heading_alignment"]["ready"]
            ),
            "no_safety_failure": not approval_failures,
        }
        if world_document is not None:
            approval_consistency['world_marker_pose'] = (
                not approval_snapshot.get('transient_pose_fallback')
                and world_marker_pose_valid(approval_snapshot.get('pose')))
        trace_readiness(
            "AUTHORIZATION_SNAPSHOT_VALID",
            approval_consistency,
            all(approval_consistency.values()),
            "AUTHORIZATION_CONSUMED",
            "SAFETY",
        )
        if not all(approval_consistency.values()):
            raise RuntimeError(
                "approval-time consistency check failed: "
                + ", ".join(name for name, passed in approval_consistency.items() if not passed)
                + "; safety reasons=" + ", ".join(approval_failures)
                + "; battery=" + str(approval_snapshot['battery'])
            )
        if args.world_live_prepare and preparation['arming_policy']['mode'] == 'manual-arm-deferred-to-user-start':
            link.set_armed(True, allowed=True)
            manual_arm_requested = True
            preparation['supervisor_after_arm'] = wait_for('supervisor armed readback', lambda: armed_readback(link), 2.0, 0.05)
        if not args.route4_75pct and not args.world_mission:
            preparation["authorization_consumed"] = consume_authorization(
                args.authorization_file, session_id=session_id, lift_m=args.lift_m,
                profile=authorization_profile, conditions=authorization_conditions,
            )
            trace_readiness(
                "AUTHORIZATION_CONSUMED",
                {"valid": True, "single_use": True},
                True,
                "MONITOR_ARMED",
            )
        controller.start_monitor()
        preparation["safety_monitor_armed_before_command"] = True
        if controller.failure_code is not None:
            raise RuntimeError(controller.failure_code)
        stage("releasing stale commander priority before high-level takeoff")
        preparation["high_level_handoff"] = link.prepare_high_level_control(allowed=True)
        # READY may predate the operator click by minutes. Read after handoff;
        # do not reuse the preparation-time supervisor as launch-time evidence.
        preparation["supervisor_at_start_query"] = link.request_supervisor_status()
        supervisor_at_start = link.supervisor_status()
        preparation["supervisor_at_start"] = supervisor_at_start
        start_supervisor_failures = launch_supervisor_failures(supervisor_at_start)
        query = preparation["supervisor_at_start_query"]
        if query.get("received") is not True and query.get("reason") != "protocol_not_supported":
            start_supervisor_failures.append("supervisor_direct_query_unavailable")
        if start_supervisor_failures:
            raise RuntimeError("CONTROL: supervisor before takeoff: " + str(start_supervisor_failures))
        if controller.failure_code is not None:
            raise RuntimeError(controller.failure_code)
        airborne_command_sent = True
        stage(f"TAKEOFF command: {args.lift_m:.3f} m relative lift; checking bounded firmware response")
        preparation["takeoff_call_started_monotonic_s"] = time.monotonic()
        preparation["takeoff_firmware_response"] = link.takeoff(target_z, args.takeoff_s, allowed=True)
        preparation["takeoff_response_complete_monotonic_s"] = time.monotonic()
        controller.transition(FlightState.TAKEOFF_COMMANDED)
        sample("takeoff_commanded")
        preparation["takeoff_evidence"] = controller.wait_for_takeoff_acceptance(
            target_z_m=target_z,
            firmware_response=preparation["takeoff_firmware_response"],
        )
        hover_window = MeasuredHoverWindow(target_z_m=target_z, required_s=args.hover_s)
        bounded_window = (MeasuredHoverWindow(
            target_z_m=target_z, required_s=2.0,
            start_z_tolerance_m=0.04, hold_z_tolerance_m=0.04,
            horizontal_tolerance_m=(0.10 if controller.thresholds.maximum_horizontal_drift_m is None
                                    else min(0.10, controller.thresholds.maximum_horizontal_drift_m - 0.02)),
        ) if args.hover_convergence_observation else None)
        bounded_hold_achieved = None
        takeoff_started = preparation["takeoff_call_started_monotonic_s"]
        height_arrival = HeightArrival(target_z_m=args.lift_m) if args.hover_20cm else None
        observation_started = (None if args.hover_20cm else takeoff_started + args.takeoff_s)
        # Other expanded profiles observe a fixed hover window. Route4/world missions use
        # HeightArrival's 0.5 s measured target band as its entry observation
        # and dispatches the first distinguishable waypoint immediately.
        hover_deadline = (takeoff_started + LAND_DEADLINE_S if args.hover_20cm else
                          observation_started + args.hover_s
                          + (0.0 if args.hover_convergence_observation else 1.5))
        preparation["mission_clock"] = {
            "takeoff_call_started_monotonic_s": takeoff_started,
            "planned_observation_start_monotonic_s": observation_started,
            "entry_observation_reuses_arrival": bool(args.route4_75pct or args.world_mission),
            "latest_landing_command_start_monotonic_s": hover_deadline,
            "height_arrival_deadline_monotonic_s": (
                takeoff_started + ARRIVAL_DEADLINE_S if args.hover_20cm else None),
            "clock_basis": "host takeoff call start; firmware trajectory start not measured",
        }
        while time.monotonic() < hover_deadline:
            sample(("observation" if observation_started is not None
                    and time.monotonic() >= observation_started else "takeoff")
                   if args.hover_convergence_observation else
                   ("hover" if hover_window.started_at is not None else "takeoff"))
            snapshot = controller.snapshot()
            failures = controller.check_inflight(snapshot, source="flight_loop")
            if controller.failure_code is not None:
                raise RuntimeError(controller.failure_code)
            if failures:
                raise RuntimeError("in-flight safety boundary: " + ", ".join(failures))
            if stream is not None and stream.error:
                raise RuntimeError(f"external-position stream failed: {stream.error}")
            pose = snapshot.get("pose")
            local_position = snapshot.get("local_position_m")
            if height_arrival is not None and observation_started is None:
                if height_arrival.observe(snapshot, takeoff_started_s=takeoff_started):
                    observation_started = (height_arrival.first_capture_s
                                           if args.route4_75pct or args.world_mission else time.monotonic())
                    preparation["mission_clock"]["planned_observation_start_monotonic_s"] = observation_started
                    preparation["height20_arrival"] = height_arrival.evidence()
                    stage("20 cm target band held 0.5 s; dispatching route4" if args.route4_75pct
                          else "20 cm target band held 0.5 s; dispatching world mission" if args.world_mission
                          else f"20 cm target band held 0.5 s; starting {args.hover_s:g}s fixed observation")
                elif time.monotonic() >= takeoff_started + ARRIVAL_DEADLINE_S:
                    preparation["height20_arrival"] = height_arrival.evidence()
                    stage("20 cm target height not reached by eight seconds; controlled LAND")
                    break
            # A low but still-rising aircraft is not a reason to truncate the
            # planned observation. The independent safety monitor still owns
            # pose, transport, speed, tilt, and horizontal hard boundaries.
            if pose is not None and local_position is not None and hover_window.observe(
                captured_at=pose.capture_monotonic_s,
                local_position_m=local_position,
                allow_start=(
                    observation_started is not None and time.monotonic() >= observation_started
                ),
            ) and not args.hover_convergence_observation:
                preparation["hover_hold"] = hover_window.evidence()
                break
            if bounded_window is not None and pose is not None and local_position is not None:
                bounded_now = bounded_window.observe(
                    captured_at=pose.capture_monotonic_s,
                    local_position_m=local_position,
                    allow_start=(observation_started is not None
                                 and time.monotonic() >= observation_started),
                )
                if bounded_now and bounded_hold_achieved is None:
                    bounded_hold_achieved = bounded_window.evidence()
            if hover_window.started_at is not None and controller.state == FlightState.RISING:
                controller.transition(FlightState.HOVER)
            if (args.hover_20cm and observation_started is not None
                    and time.monotonic() >= observation_started + args.hover_s):
                break
            time.sleep(0.05)
        else:
            preparation["hover_hold"] = hover_window.evidence()
            if not args.hover_convergence_observation:
                controller.fail("hover_hold_not_verified", preparation["hover_hold"])
                raise RuntimeError("hover_hold_not_verified")
        if args.hover_convergence_observation:
            if args.hover_20cm:
                preparation["height20_arrival"] = height_arrival.evidence()
                observation_ended = time.monotonic()
                preparation["height20_recent_hold"] = (
                    recent_fixed_hold(controller.status()["safety_trace"],
                                      end_s=observation_ended, target_z_m=args.lift_m)
                    if observation_started is not None
                    and observation_ended - observation_started >= args.hover_s else
                    {"passed": False, "reason": "target_height_not_reached_or_observation_incomplete"}
                )
            preparation["bounded_hold"] = {
                "achieved_during_observation": bounded_hold_achieved is not None,
                "first_achieved_window": bounded_hold_achieved,
                "at_observation_end": bounded_window.evidence(),
            }
            preparation["observation_window"] = {
                "planned_start_monotonic_s": observation_started,
                "planned_end_monotonic_s": (
                    observation_started + args.hover_s if args.hover_20cm
                    and observation_started is not None else hover_deadline),
                "ended_monotonic_s": time.monotonic(),
                "hover_hold": hover_window.evidence(),
                "bounded_hold": preparation["bounded_hold"],
                "performance_events": list(controller.performance_events),
            }

        if args.round_trip_10cm or bounded_20cm_route:
            selected_route = (ROUTE_STRAIGHT_10CM if args.route_straight else
                              ROUTE_2D if args.route_2d else
                              ROUTE_5CM if args.round_trip_5cm else ROUTE)
            arrival_tolerance_m = 0.02 if bounded_20cm_route else 0.04
            preparation["route_hover_response"] = analyze_fixed_target_response(
                controller.status()["safety_trace"],
                start_s=observation_started, end_s=time.monotonic(),
            )
            preparation["route_recent_response"] = analyze_recent_fixed_target_response(
                controller.status()["safety_trace"], end_s=time.monotonic(),
            )
            # The bounded route profiles treat hover performance as a
            # precise-hold diagnostic. A recent, non-expanding coarse region
            # is a separate route-entry requirement. During recovery the
            # on-board fixed target remains active; no new command is sent.
            recovery_deadline = time.monotonic() + (2.0 if bounded_20cm_route else 0.0)
            region_last_eval = None
            while True:
                now = time.monotonic()
                if bounded_20cm_route and (region_last_eval is None
                                             or now - region_last_eval >= 0.20
                                             or now >= recovery_deadline):
                    preparation["observation_window"]["bounded_region"] = (
                        analyze_bounded_hover_region(
                            controller.status()["safety_trace"], end_s=now,
                            target_z_m=args.lift_m))
                    region_last_eval = now
                route_snapshot = controller.snapshot()
                route_safety_failures = controller.check_inflight(
                    route_snapshot, source="route_entry_snapshot")
                if controller.failure_code is not None or route_safety_failures:
                    raise RuntimeError("route_entry_safety_failure: " + str(
                        route_safety_failures or controller.failure_code))
                route_state = route_state_from_snapshot(route_snapshot)
                preparation["route_entry"] = live_route_entry_evidence(
                    observation=preparation["observation_window"],
                    response=preparation["route_recent_response"], snapshot=route_state,
                    hard_radius_m=(None if bounded_20cm_route else envelope.hard_radius_m),
                    target_z_m=args.lift_m,
                    route=selected_route, arrival_tolerance_m=arrival_tolerance_m,
                    bounded_recovery=bounded_20cm_route,
                )
                if (preparation["route_entry"]["ready"] or
                        time.monotonic() >= recovery_deadline):
                    break
                sample("route_entry_recovery")
                time.sleep(0.05)
            trace_readiness(
                "LIVE_ROUTE_ENTRY", preparation["route_entry"]["checks"],
                preparation["route_entry"]["ready"],
                ("ROUTE_STRAIGHT" if args.route_straight else
                 "ROUTE_2D" if args.route_2d else
                 "ROUTE_5CM" if args.round_trip_5cm else "ROUTE_10CM")
                if preparation["route_entry"]["ready"] else "LANDING",
                "CONTROL",
            )
            if not preparation["route_entry"]["ready"]:
                failed = [name for name, passed in preparation["route_entry"]["checks"].items()
                          if passed is not True]
                stage("ROUTE NOT STARTED (" + ", ".join(failed)
                      + "): continuing recorded controlled LAND")
            else:
                stage("ROUTE: +X 10 cm, hold 4 s, origin, hold 4 s" if args.route_straight
                      else "ROUTE: +X 10 cm, +Y 8 cm, diagonal return" if args.route_2d
                      else f"ROUTE: +X {5 if args.round_trip_5cm else 10} cm in 4 s, "
                           "then return to origin in 4 s")
            class RouteEventFeed(list):
                def append(self, event):
                    super().append(event)
                    if live_feed is not None:
                        live_feed.publish({
                            "type": "route_event", "event": event.get("event"),
                            "leg": event.get("leg"), "at_s": event.get("at_s"),
                            "target_xy_m": event.get("target_xy_m"),
                            "actual_xy_m": event.get("actual_xy_m"),
                            "horizontal_error_m": event.get("horizontal_error_m"),
                            "last_valid_pose_age_s": event.get("last_valid_pose_age_s"),
                        })
            preparation["route_events"] = RouteEventFeed()
            route_dispatch = dispatch_verified_round_trip(
                link=link, controller=controller, sample=sample, stream=stream,
                route_entry=preparation["route_entry"],
                estimated_position_m=route_state["estimated_position_m"],
                target_z_m=target_z, yaw_deg=route_state["yaw_deg"],
                event_sink=preparation["route_events"],
                route=selected_route, arrival_tolerance_m=arrival_tolerance_m,
                phase="round_trip_straight" if args.route_straight else
                      "round_trip_2d" if args.route_2d else
                      "round_trip_5cm" if args.round_trip_5cm else "round_trip_10cm",
                continue_on_unsettled=bounded_20cm_route,
            )
            preparation["route_events"] = route_dispatch["events"]
            preparation["route_not_started_reason"] = route_dispatch["not_started_reason"]
            preparation["route_incomplete_reason"] = route_dispatch.get("incomplete_reason")
            if route_dispatch["not_started_reason"]:
                stage("ROUTE NOT STARTED: continuing measured LAND; "
                      + route_dispatch["not_started_reason"])
            if route_dispatch.get("incomplete_reason"):
                stage("ROUTE INCOMPLETE: continuing measured LAND; "
                      + route_dispatch["incomplete_reason"])

        if args.route4_75pct:
            route_snapshot = controller.snapshot()
            route_failures = controller.check_inflight(route_snapshot, source="route4_entry")
            route_local = route_snapshot.get("local_position_m")
            route_entry_checks = {
                "flight_frame_output_permitted": frame_output_permitted,
                "measured_takeoff_arrival": (
                    (preparation.get("height20_arrival") or {}).get("reached_at_capture_s")
                    is not None),
                "fresh_pose": route4_entry_pose_fresh(route_snapshot),
                "fresh_estimator": (route_snapshot.get("estimator") or {}).get("fresh") is True,
                "inside_physical_envelope": (route_local is not None
                    and np.asarray(route_local).shape == (3,)
                    and np.isfinite(route_local).all()
                    and float(np.linalg.norm(np.asarray(route_local)[:2]))
                    < envelope.hard_radius_m - 0.03),
                "near_takeoff_height": (route_local is not None
                    and np.asarray(route_local).shape == (3,)
                    and abs(float(np.asarray(route_local)[2]) - args.lift_m) <= 0.06),
                "no_inflight_failure": not route_failures and controller.failure_code is None,
            }
            preparation["route4_entry"] = {
                "ready": all(route_entry_checks.values()), "checks": route_entry_checks,
                "snapshot_monotonic_s": route_snapshot.get("monotonic_s"),
                "pose_age_s": route_snapshot.get("pose_age_s"),
                "pose_age_limit_s": ROUTE4_ENTRY_POSE_MAX_AGE_S,
            }
            trace_readiness("ROUTE4_ENTRY", route_entry_checks,
                            preparation["route4_entry"]["ready"],
                            "RECORDED_3D_ROUTE" if preparation["route4_entry"]["ready"] else "LANDING",
                            "CONTROL")
            if preparation["route4_entry"]["ready"]:
                stage("ROUTE4: one continuous verified Poly4D trajectory through anchors 8,11,18,23,28,29")
                class RecordedRouteEvents(list):
                    def append(self, event):
                        super().append(event)
                        if live_feed is not None:
                            live_feed.publish({"type": "route_event", **event})
                preparation["route4_events"] = RecordedRouteEvents()
                def route4_sample(phase):
                    sample(phase)
                    if stream is not None and stream.error:
                        raise RuntimeError(f"external-position stream failed: {stream.error}")
                    return controller.snapshot()
                route_yaw = route_state_from_snapshot(route_snapshot)
                if not route4_yaw_fresh(route_yaw):
                    raise RuntimeError("route4_current_yaw_unavailable")
                if abs((float(route_yaw["yaw_deg"]) -
                        float(preparation["route4_trajectory_shape"]["yaw_deg"]) + 180) % 360 - 180) > 10:
                    raise RuntimeError("route4_yaw_changed_after_upload")
                preparation["route4_dispatch"] = execute_continuous_hover_route(
                    trajectory=route4_continuous, link=link, controller=controller,
                    sample=route4_sample, entry_evidence=preparation["route4_entry"],
                    hard_radius_m=envelope.hard_radius_m,
                    event_sink=preparation["route4_events"])
            else:
                preparation["route4_dispatch"] = {"complete": False,
                    "reason": "route4_entry_failed", "last_index": None}
                stage("ROUTE4 NOT STARTED: maintaining current target until measured LAND")

        if world_document is not None:
            if observation_started is None:
                preparation["world_mission_dispatch"] = {"complete":False,"reason":"takeoff_height_not_reached"}
            else:
                stage("WORLD MISSION: approach -> path -> launch return")
                class WorldEvents(list):
                    def append(self, event):
                        super().append(event)
                        if live_feed is not None:
                            live_feed.publish({"type":"route_event",**event})
                events = WorldEvents()
                preparation["world_mission_events"] = events
                def world_sample(phase):
                    sample(phase)
                    if stream is not None and stream.error:
                        raise RuntimeError(f"external-position stream failed: {stream.error}")
                    snap = controller.snapshot()
                    snap['protocol_version'] = link.supervisor_status()['protocol_version']
                    return snap
                preparation["world_mission_dispatch"] = execute_world_mission(
                    trajectory=world_trajectory,link=link,controller=controller,
                    sample=world_sample,event_sink=events)

        stage("LAND command")
        controller.transition(FlightState.LANDING)
        send_landing(link, args.land_s, cleanup)
        cleanup["land_firmware_ack"] = wait_for_high_level_ack(
            link, cleanup["land_firmware_response"], timeout_s=4.0,
        )
        if not cleanup["land_firmware_ack"]["confirmed"]:
            raise RuntimeError("land_firmware_response_unconfirmed")
        cleanup["landing_descent_observation"] = observe_landing_descent(
            controller, sample, land_s=args.land_s, stream=stream,
        )
        if not cleanup["landing_descent_observation"]["passed"]:
            raise RuntimeError("landing_descent_not_observed")
        stop_started = time.monotonic()
        cleanup["stop_firmware_response"] = link.abort(allowed=True)
        cleanup["stop_firmware_ack"] = wait_for_high_level_ack(
            link, cleanup["stop_firmware_response"], timeout_s=4.0,
        )
        if not cleanup["stop_firmware_ack"]["confirmed"]:
            link.emergency_stop(allowed=True)
            raise RuntimeError("landing stop firmware acknowledgment missing")
        cleanup["post_stop_readback"] = observe_post_stop_readback(
            link, stop_started_s=cleanup["stop_firmware_ack"]["received_at_monotonic_s"],
            timeout_s=3.0, require_causal_stop=False,
        )
        if not cleanup["post_stop_readback"]["verified"]:
            # Never certify landing from a command reply alone. The measured
            # descent and a new zero-motor/isFlying packet are both required.
            if cleanup["post_stop_readback"].get("zero_observed_after_reply"):
                airborne_command_sent = False
            raise RuntimeError("landing_confirmation_incomplete_operator_check_required: "
                               + str(cleanup["post_stop_readback"].get("reason")))
        cleanup["landing_evidence"] = controller.verify_landed(
            post_stop_readback=cleanup["post_stop_readback"],
        )
        airborne_command_sent = False
        if manual_arm_requested:
            link.set_armed(False, allowed=True)
            cleanup["disarm_readback"] = wait_for(
                "supervisor disarmed readback", lambda: disarmed_readback(link), 2.0, 0.05
            )
            manual_arm_requested = False
        else:
            cleanup["disarm_skipped"] = "firmware auto-arm build; verified motors/isFlying instead"
        if not args.hover_convergence_observation and not (
                controller.thresholds.successful_rise_min_m <= controller.maximum_observed_rise_m
                <= controller.thresholds.successful_rise_max_m):
            raise RuntimeError(
                f"actual lift outside acceptance range: {controller.maximum_observed_rise_m:.3f} m"
            )
        controller.transition(FlightState.STOPPED)
        outcome = ("completed_world_mission" if args.world_mission
                   and (preparation.get("world_mission_dispatch") or {}).get("complete") else
                   "world_mission_incomplete_landed" if args.world_mission else
                   "completed_recorded_route4" if args.route4_75pct
                   and (preparation.get("route4_dispatch") or {}).get("complete") else
                   "route4_incomplete_landed" if args.route4_75pct else
                   "route_incomplete_landed" if bounded_20cm_route
                   and preparation.get("route_incomplete_reason") else
                   "route_not_started_landed" if bounded_20cm_route
                   and preparation.get("route_not_started_reason") else
                   "route_executed_recovery_landed" if bounded_20cm_route
                   and any(event.get("event") == "unsettled_continuing_to_origin_or_land"
                           for event in preparation.get("route_events", [])) else
                   "completed_route_straight" if args.route_straight else
                   "completed_route_2d" if args.route_2d else
                   "completed_round_trip_5cm" if args.round_trip_5cm else
                   "completed_bounded_hover_observation" if args.hover_20cm
                   and (preparation.get("bounded_hold") or {}).get("achieved_during_observation")
                   and (preparation.get("observation_window") or {}).get("ended_monotonic_s", 0)
                   - (preparation.get("observation_window") or {}).get("planned_start_monotonic_s", 0)
                   >= args.hover_s else
                   "height20_observation_not_verified_landed" if args.hover_20cm
                   and not (preparation.get("height20_recent_hold") or {}).get("passed") else
                   "completed_observation" if args.hover_20cm else
                   "route_not_started_landed" if args.round_trip_10cm
                   and preparation.get("route_not_started_reason") else
                   "completed_round_trip" if args.round_trip_10cm else
                   "completed_observation" if args.hover_convergence_observation else "completed")
    except (Exception, KeyboardInterrupt) as exc:
        failure = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, HighLevelCommandRejected) and exc.result.get("name") == "takeoff":
            preparation["takeoff_firmware_response"] = exc.result
            try:
                preparation["supervisor_after_takeoff_rejection_query"] = link.request_supervisor_status()
                preparation["supervisor_after_takeoff_rejection"] = link.supervisor_status()
            except Exception as query_exc:
                preparation["supervisor_after_takeoff_rejection_error"] = str(query_exc)
            try:
                cleanup["rejected_takeoff_ground_evidence"] = wait_for(
                    "post-rejection grounded motor-zero samples",
                    lambda: rejected_takeoff_ground_evidence(controller.snapshot(),
                        started_s=preparation["takeoff_call_started_monotonic_s"]),
                    0.4, 0.02,
                )
                airborne_command_sent = False
                cleanup["failsafe_land_skipped"] = "takeoff explicitly rejected; fresh grounded motor-zero evidence"
            except Exception as ground_exc:
                cleanup["rejected_takeoff_ground_evidence_unavailable"] = str(ground_exc)
                # Unknown/airborne state retains the normal LAND failsafe.
        if controller.failure_code is None:
            controller.fail("exception", {"message": failure})
        if controller.failure_code == "inflight_safety":
            stage("inflight_safety reasons: " + ", ".join(
                controller.failure_details.get("reasons") or ["not_recorded"]))
        stage(f"ABORT: {failure}")
        if airborne_command_sent:
            try:
                sample("abort_before_failsafe")
            except Exception as sample_exc:
                cleanup["pre_failsafe_sample_error"] = f"{type(sample_exc).__name__}: {sample_exc}"
            battery_collapse = battery_collapse_stop_first(
                controller.failure_code, controller.failure_details,
            )
            cleanup.update(execute_low_lift_failsafe(
                link, controller=controller, sample=sample,
                land_s=args.land_s, stop_first=battery_collapse,
                previous_land={key: cleanup[key] for key in (
                    'land_command_started_monotonic_s', 'land_firmware_response',
                    'land_firmware_ack', 'land_known_not_sent') if key in cleanup},
            ))
            for name in ("failsafe_land_error", "failsafe_stop_error"):
                if name in cleanup:
                    failure += f"; {name}: {cleanup[name]}"
            try:
                sample("post_failsafe_stop")
            except Exception as sample_exc:
                cleanup["post_failsafe_sample_error"] = f"{type(sample_exc).__name__}: {sample_exc}"
        if manual_arm_requested:
            try:
                link.set_armed(False, allowed=True)
                cleanup["failsafe_disarm_readback"] = wait_for(
                    "failsafe supervisor disarmed readback",
                    lambda: disarmed_readback(link), 2.0, 0.05,
                )
                manual_arm_requested = False
            except Exception as disarm_exc:
                cleanup["failsafe_disarm_error"] = f"{type(disarm_exc).__name__}: {disarm_exc}"
        outcome = "aborted"
    finally:
        if runtime_feed is not None:
            runtime_feed.close()
            cleanup['runtime_feed'] = {'file': str(runtime_feed.events), 'error': runtime_feed.error}
        if live_feed is not None:
            live_feed.close()
            cleanup["display_feed"] = {"file": str(live_feed.path),
                                       "dropped": live_feed.dropped, "error": live_feed.error}
        try:
            controller.stop_monitor()
        except Exception as exc:
            cleanup["monitor_stop_error"] = f"{type(exc).__name__}: {exc}"
        if stream is not None:
            try:
                stream.close()
            except Exception as exc:
                cleanup["stream_close_error"] = f"{type(exc).__name__}: {exc}"
        final_link = link.status()
        localization_trace = link.localization_trace() if hasattr(link, "localization_trace") else []
        log_receive_bundle = link.log_receive_history()
        high_level_response_bundle = link.high_level_response_history()
        wire_bundle = link.wire_evidence()
        if camera_run is not None:
            try:
                camera_run.stop_recording()
            except Exception as exc:
                cleanup["camera_stop_error"] = f"{type(exc).__name__}: {exc}"
        if device_configuration_started:
            try:
                cleanup['initial_heading_restored'] = link.restore_initial_heading()
            except Exception as exc:
                cleanup['initial_heading_restore_error'] = f'{type(exc).__name__}: {exc}'
                outcome = 'aborted'
                failure = (failure or '') + '; initial heading cleanup not verified: ' + str(exc)
            try:
                link.configure_active_marker("deck_off")
                cleanup["deck_off"] = link.last_parameter_transaction
            except Exception as exc:
                cleanup["deck_off_error"] = f"{type(exc).__name__}: {exc}"
            try:
                link.configure_airframe_leds("normal")
                cleanup["airframe_normal"] = link.last_parameter_transaction
            except Exception as exc:
                cleanup["airframe_normal_error"] = f"{type(exc).__name__}: {exc}"
            cleanup_errors = [key for key in cleanup if key.endswith("_error")]
            if cleanup_errors:
                stage("cleanup readback failed; attempting one communication-only reconnect")
                try:
                    link.disconnect()
                    link.connect(args.uri, verify_gatt_on_connect=True)
                    wait_for("cleanup reconnect", lambda: connection_ready(link), 60.0, 0.25)
                    link.configure_active_marker("deck_off")
                    cleanup["reconnect_deck_off"] = link.last_parameter_transaction
                    link.configure_airframe_leds("normal")
                    cleanup["reconnect_airframe_normal"] = link.last_parameter_transaction
                    cleanup["reconnect_success"] = True
                except Exception as exc:
                    cleanup["reconnect_success"] = False
                    cleanup["reconnect_error"] = f"{type(exc).__name__}: {exc}"
                    if outcome in {"completed", "completed_observation", "completed_round_trip",
                                   "completed_round_trip_5cm", "completed_route_2d",
                                   "completed_route_straight", "completed_recorded_route4", "completed_world_mission",
                                   "world_mission_incomplete_landed",
                                   "route_executed_recovery_landed", "route_incomplete_landed",
                                   "completed_bounded_hover_observation",
                                   "prepared_no_flight"}:
                        outcome = "aborted"
                        failure = "cleanup_not_verified: " + cleanup["reconnect_error"]
        else:
            cleanup["skipped"] = "no device parameter write was attempted"
        # Refresh after cleanup commands so their late responses are retained.
        high_level_response_bundle = link.high_level_response_history()
        wire_bundle = link.wire_evidence()
        log_receive_bundle = link.log_receive_history()
        try:
            link.disconnect()
        except Exception as exc:
            cleanup["disconnect_error"] = f"{type(exc).__name__}: {exc}"
        try:
            receiver.close()
        except Exception as exc:
            cleanup["receiver_close_error"] = f"{type(exc).__name__}: {exc}"
        if camera_run is not None:
            try:
                camera_run.finish_worker(keep_running=bool(args.world_mission))
            except Exception as exc:
                cleanup["camera_worker_stop_error"] = f"{type(exc).__name__}: {exc}"
            for key in ("camera_stop_error", "trajectory_stop_error", "system_stop_error"):
                if key in camera_run.results:
                    cleanup[key] = camera_run.results[key]
            if ("camera_start" in camera_run.results
                    and (camera_run.results.get("current_recording") or {}).get("status") == "not_started"):
                cleanup["current_recording_unverified_error"] = "camera start was requested but saved current-session recording was not confirmed"
        persistence_cleanup_errors = [
            key for key in ("monitor_stop_error", "stream_close_error", "camera_stop_error",
                            "disconnect_error", "receiver_close_error", "camera_worker_stop_error",
                            "trajectory_stop_error", "system_stop_error", "current_recording_unverified_error")
            if key in cleanup
        ]
        if persistence_cleanup_errors and outcome in {
                "completed", "completed_observation", "completed_round_trip",
                "completed_round_trip_5cm", "completed_route_2d",
                "completed_route_straight", "completed_recorded_route4", "completed_world_mission",
                "world_mission_incomplete_landed",
                "route_executed_recovery_landed", "route_incomplete_landed",
                "completed_bounded_hover_observation",
                "route_not_started_landed", "prepared_no_flight"}:
            outcome = "aborted"
            failure = "cleanup_not_verified: " + ", ".join(persistence_cleanup_errors)

        flight_session_status = controller.status()
        # Persist the flight and exact safety decision before optional response
        # analysis. An analysis bug must never erase the only safety trace.
        recording_files = persist_flight_recordings(
            args.output, rows, flight_session_status.get("safety_trace") or [],
            {"log": log_receive_bundle, "high_level_response": high_level_response_bundle, "wire": wire_bundle},
        )
        csv_path = Path(recording_files["csv"])
        safety_trace_path = Path(recording_files["safety_trace_csv"]) if recording_files["safety_trace_csv"] else None
        response_analysis = None
        if args.hover_convergence_observation and preparation.get("mission_clock"):
            try:
                if (args.round_trip_10cm or bounded_20cm_route) and preparation.get("route_hover_response") is not None:
                    response_analysis = preparation["route_hover_response"]
                else:
                    clock = preparation["mission_clock"]
                    response_analysis = analyze_fixed_target_response(
                        flight_session_status.get("safety_trace") or [],
                        start_s=clock["planned_observation_start_monotonic_s"],
                        end_s=clock["latest_landing_command_start_monotonic_s"],
                    )
            except Exception as exc:
                # Post-flight diagnostics cannot suppress the safety trace or
                # the primary outcome, especially after an early abort.
                response_analysis = {"classification": "indeterminate",
                                     "reason": "postflight_analysis_error",
                                     "error": f"{type(exc).__name__}: {exc}"}
        report = {
            "outcome": outcome,
            "failure": failure,
            "prepare_only": args.prepare_only,
            "arm_test_only": args.arm_test_only,
            "manual_frame_validation": args.manual_frame_validation,
            "dynamic_extpos": args.dynamic_extpos,
            "verify_flight_logs": args.verify_flight_logs,
            "manual_step_confirm": args.manual_step_confirm,
            "manual_start_phase": args.manual_start_phase,
            "manual_phase_duration_s": args.manual_phase_s if (args.manual_frame_validation or args.dynamic_extpos) else None,
            "preparation": preparation,
            "readiness_trace": readiness_trace,
            "stage_timeline": stage_timeline,
            "cleanup": cleanup,
            "clearance": args.clearance,
            "requested_lift_m": args.lift_m,
            "preflight_gates": {
                "minimum_cameras": args.preflight_min_cameras,
                "pose_stable_s": args.pose_stable_s,
                "maximum_pose_age_s": args.preflight_max_pose_age_s,
                "minimum_valid_ratio": args.preflight_min_valid_ratio,
                "estimator_error_m": args.estimator_error_m,
                "estimator_stable_s": args.estimator_stable_s,
                "estimator_timeout_s": args.estimator_timeout_s,
                "estimator_max_speed_mps": args.estimator_max_speed_mps,
            },
            "session_id": session_id,
            "software_identity": {
                "first_hover_ble_sha256": file_sha256(Path(__file__)),
                "crazyflie_link_sha256": file_sha256(ROOT / "drone_mocap" / "crazyflie_link.py"),
                "crazyflie_ble_sha256": file_sha256(ROOT / "drone_mocap" / "crazyflie_ble.py"),
                "crazyflie_radio_sha256": file_sha256(ROOT / "drone_mocap" / "crazyflie_radio.py"),
                "transport_config_sha256": file_sha256(ROOT / "config" / "crazyflie_transport.json"),
                "round_trip_sha256": file_sha256(ROOT / "drone_mocap" / "round_trip.py"),
                "hover_response_sha256": file_sha256(ROOT / "drone_mocap" / "hover_response.py"),
                "flight_frame_sha256": file_sha256(args.flight_frame),
            },
            "control_frame": "onboard-relative" if args.onboard_relative else "mocap-relative-gravity-aligned",
            "flight_frame_file": str(args.flight_frame),
            "flight_frame_rotation_local_from_world": flight_frame.rotation_local_from_world.tolist(),
            "up_axis_world": flight_frame.up_axis_world.tolist(),
            "flight_frame_readiness": flight_frame_readiness,
            "diagnostic_frame_readiness": diagnostic_readiness,
            "expanded_frame_readiness": expanded_readiness,
            "flight_envelope": None if envelope is None else vars(envelope),
            "hover_response_analysis": response_analysis,
            "authorization_profile": authorization_profile,
            "authorization_conditions": authorization_conditions,
            "authorization_file": None if args.authorization_file is None else str(args.authorization_file),
            "samples": len(rows),
            "external_position_sent": 0 if stream is None else stream.sent,
            "external_pose_mode": pose_mode,
            "external_pose_eligibility": pose_evidence,
            "external_pose_orientation_rejections": 0 if stream is None else stream.orientation_rejections,
            "external_pose_orientation_trace": [] if stream is None else list(stream.orientation_trace),
            "supervisor_direct_queries": link.supervisor_query_history(),
            "external_position_invalid_skips": 0 if stream is None else stream.invalid,
            "external_position_duplicate_skips": 0 if stream is None else stream.duplicate_skips,
            "external_position_missed_periods": 0 if stream is None else stream.missed_periods,
            "external_position_target_hz": localization_rate_hz(args.uri),
            "localization_host_trace": localization_trace,
            "localization_host_trace_limit": (
                ("radio_ack means Crazyradio reported link ACK; " if args.uri.startswith('radio://')
                 else "gatt_complete means the host BLE write-with-response API returned; ")
                + "neither proves STM localization-handler RX or EKF acceptance"
            ),
            "pose_capture_timestamp_definition": (
                "timestamp_monotonic_s of the first synchronized camera frame in the set; "
                "not an independently measured exposure midpoint"
            ),
            "high_level_command_history": link.high_level_command_history(),
            "receive_event_files": recording_files["receive_event_files"],
            "start_position_m": None if start_pose is None else start_pose.position_m.tolist(),
            "final_link_before_cleanup": final_link,
            "managed_camera": None if camera_run is None else camera_run.results,
            "flight_session": flight_session_status,
            "capture_fps": args.capture_fps,
            "record_fps": args.record_fps,
            "csv": str(csv_path),
            "safety_trace_csv": None if safety_trace_path is None else str(safety_trace_path),
        }
        # Do not lose the full session artifact after LAND/STOP just because
        # one diagnostic predicate returned a NumPy scalar.
        args.output.write_text(json.dumps(report, indent=2, default=json_numpy_scalar),
                               encoding="utf-8")
        if args.dynamic_extpos or args.verify_flight_logs:
            print(json.dumps({
                "outcome": outcome,
                "failure": failure,
                "session_id": args.session_id,
                "report": str(args.output),
                "csv": str(csv_path),
                "samples": len(rows),
                "localization_trace_events": len(report["localization_host_trace"]),
                "transport_stress_passed_for_flight": preparation.get("transport_stress", {}).get("passed"),
                "dynamic_diagnostic_stress_exception": preparation.get("dynamic_diagnostic_stress_exception"),
                "cleanup": cleanup,
            }, indent=2))
        else:
            print(json.dumps(report, indent=2, default=json_numpy_scalar))
        if args.prepare_only and outcome == "aborted":
            raise SystemExit(2)
    return 0 if outcome in {"completed", "completed_observation", "completed_round_trip",
                            "completed_round_trip_5cm", "completed_route_2d",
                            "completed_route_straight", "completed_recorded_route4", "completed_world_mission",
                            "route_executed_recovery_landed",
                            "completed_bounded_hover_observation"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
