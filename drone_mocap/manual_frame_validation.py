from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .flight_frame import GravityAlignedFlightFrame
from .flight_frame_calibration import solve_yaw_aligned_frame


# All motion is by hand with motors disabled. Return to the starting location
# between each body-axis translation so each sign test has one clear baseline.
MANUAL_PHASES = (
    ("manual_center_start", "Hold the aircraft at the starting point"),
    ("manual_yaw_ccw", "Rotate the aircraft slowly counter-clockwise by hand"),
    ("manual_yaw_cw", "Rotate it slowly clockwise by hand"),
    ("manual_center_after_yaw", "Return to the starting point and heading"),
    ("manual_forward", "Move the aircraft 8-12 cm BODY FORWARD and hold"),
    ("manual_center_after_forward", "Return to the starting point"),
    ("manual_backward", "Move the aircraft 8-12 cm BODY BACKWARD and hold"),
    ("manual_center_after_backward", "Return to the starting point"),
    ("manual_left", "Move the aircraft 8-12 cm BODY LEFT and hold"),
    ("manual_center_after_left", "Return to the starting point"),
    ("manual_right", "Move the aircraft 8-12 cm BODY RIGHT and hold"),
    ("manual_center_after_right", "Return to the starting point"),
)


def _numeric(row: dict, key: str) -> float:
    try:
        result = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"missing or invalid {key}") from exc
    if not math.isfinite(result):
        raise ValueError(f"non-finite {key}")
    return result


def _eligible(row: dict) -> bool:
    """Requires: cached row only. Produces: eligibility. Must not require BLE."""
    try:
        return (
            _numeric(row, "pose_valid") == 1
            and _numeric(row, "visible_cameras") >= 3
            and _numeric(row, "pose_age_s") <= 0.25
            and _numeric(row, "cf_yaw_age_s") <= 0.40
            and max(_numeric(row, f"cf_{axis}_age_s") for axis in "xyz") <= 0.80
        )
    except ValueError:
        return False


def _late_median(rows: list[dict], keys: tuple[str, ...], dwell_s: float) -> np.ndarray:
    end = max(_numeric(row, "monotonic_s") for row in rows)
    late = [row for row in rows if _numeric(row, "monotonic_s") >= end - dwell_s]
    if len(late) < 5:
        raise ValueError("need at least five fresh pose samples at each phase hold")
    values = np.asarray([
        [_numeric(row, key) for key in keys] for row in late
    ], dtype=np.float64)
    median = np.median(values, axis=0)
    if keys == ("mocap_x", "mocap_y", "mocap_z"):
        maximum_spread = float(np.max(np.linalg.norm(values - median, axis=1)))
        if maximum_spread > 0.025:
            raise ValueError(f"manual hold was not stationary: max spread {maximum_spread:.3f} m")
    return median


def _heading_deg(rows: list[dict], frame: GravityAlignedFlightFrame, dwell_s: float) -> float:
    end = max(_numeric(row, "monotonic_s") for row in rows)
    late = [row for row in rows if _numeric(row, "monotonic_s") >= end - dwell_s]
    if len(late) < 5:
        raise ValueError("need at least five fresh heading samples at each phase hold")
    angles = []
    for row in late:
        quaternion = np.asarray([_numeric(row, f"mocap_q{axis}") for axis in "xyzw"])
        norm = float(np.linalg.norm(quaternion))
        if norm < 0.5:
            raise ValueError("invalid mocap quaternion norm")
        # Quaternion q and -q are the same orientation; averaging components
        # can cancel them and create a false axis failure.
        forward_world = Rotation.from_quat(quaternion / norm).apply([1.0, 0.0, 0.0])
        forward_local = frame.rotation_local_from_world @ forward_world
        angles.append(float(np.arctan2(forward_local[1], forward_local[0])))
    heading = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
    if max(abs((angle - heading + math.pi) % (2 * math.pi) - math.pi) for angle in angles) > math.radians(10):
        raise ValueError("manual heading hold was not stationary")
    return math.degrees(heading)


def _angle_error_deg(left: float, right: float) -> float:
    return abs((left - right + 180.0) % 360.0 - 180.0)


def validate_manual_frame_rows(
    rows: list[dict], recording_frame: GravityAlignedFlightFrame, *, dwell_s: float = 1.5,
    minimum_displacement_m: float = 0.06,
    maximum_cross_axis_m: float = 0.035,
    maximum_estimator_error_m: float = 0.04,
    allow_occlusion_gaps: bool = False,
    phase3_continuation: bool = False,
    body_axis_pair_fit: bool = False,
    maximum_return_error_m: float = 0.03,
    maximum_heading_change_deg: float = 15.0,
) -> tuple[GravityAlignedFlightFrame, dict]:
    """Validate yaw plus four independent no-motor body-axis translations.

    Requires: a phase-labelled CSV and the exact frame used to send extpos.
    Produces: frame/readiness evidence. Must not require: a live link, motor,
    estimator reset, or any flight-stage permission.
    """
    required = [name for name, _instruction in MANUAL_PHASES]
    analysis_required = required[2:] if phase3_continuation else required
    grouped = {name: [] for name in required}
    for row in rows:
        phase = row.get("phase")
        if phase in grouped and _eligible(row):
            grouped[phase].append(row)
    missing = [name for name in analysis_required if len(grouped[name]) < 5]
    if missing:
        raise ValueError("missing fresh manual phase data: " + ", ".join(missing))
    observed_gaps = {}
    for phase in analysis_required:
        phase_rows = grouped[phase]
        captures = sorted({_numeric(row, "pose_capture_monotonic_s") for row in phase_rows})
        row_span = _numeric(phase_rows[-1], "monotonic_s") - _numeric(phase_rows[0], "monotonic_s")
        maximum_gap = max(
            (later - earlier for earlier, later in zip(captures, captures[1:])),
            default=0.0,
        )
        observed_gaps[phase] = round(maximum_gap, 6)
        if (
            len(captures) < 8 or row_span < 2.5
            or (maximum_gap > 0.15 and not allow_occlusion_gaps)
        ):
            raise ValueError(f"manual phase {phase} lacks continuous fresh pose production")

    xyz = ("mocap_x", "mocap_y", "mocap_z")
    cf_xyz = ("cf_x", "cf_y", "cf_z")
    origin_phase = "manual_center_after_yaw" if phase3_continuation else "manual_center_start"
    origin_world = _late_median(grouped[origin_phase], xyz, dwell_s)
    origin_cf = _late_median(grouped[origin_phase], cf_xyz, dwell_s)
    if body_axis_pair_fit:
        up = np.asarray(recording_frame.up_axis_world, dtype=np.float64)
        forward_pair = (
            _late_median(grouped["manual_forward"], xyz, dwell_s)
            - _late_median(grouped["manual_backward"], xyz, dwell_s)
        ) / 2.0
        left_pair = (
            _late_median(grouped["manual_left"], xyz, dwell_s)
            - _late_median(grouped["manual_right"], xyz, dwell_s)
        ) / 2.0
        forward_horizontal = forward_pair - float(forward_pair @ up) * up
        left_horizontal = left_pair - float(left_pair @ up) * up
        forward_norm = float(np.linalg.norm(forward_horizontal))
        left_norm = float(np.linalg.norm(left_horizontal))
        if min(forward_norm, left_norm) < minimum_displacement_m:
            raise ValueError("paired body-axis displacement is below the minimum")
        x_axis_world = forward_horizontal / forward_norm
        observed_left = left_horizontal / left_norm
        y_axis_world = np.cross(up, x_axis_world)
        y_axis_world /= np.linalg.norm(y_axis_world)
        axis_dot = float(x_axis_world @ observed_left)
        left_alignment = float(y_axis_world @ observed_left)
        if abs(axis_dot) > 0.25 or left_alignment < 0.90:
            raise ValueError(
                f"paired body axes are inconsistent: dot={axis_dot:.4f}, "
                f"left_alignment={left_alignment:.4f}"
            )
        if max(abs(float(forward_pair @ up)), abs(float(left_pair @ up))) > maximum_cross_axis_m:
            raise ValueError("paired body-axis motion contains too much vertical movement")
        rotation = np.vstack((x_axis_world, y_axis_world, up))
        yaw_frame = GravityAlignedFlightFrame(
            rotation_local_from_world=GravityAlignedFlightFrame._validated_rotation(rotation),
            source="paired no-motor forward/back/left/right body translations",
            status="manual_body_axis_pair_fit_no_motor",
            horizontal_axes_verified=False,
            yaw_alignment_verified=False,
            marker_identity_verified=False,
            flight_output_ready=False,
        )
        yaw_metrics = {
            "method": "paired_body_axis_fit",
            "forward_pair_horizontal_m": round(forward_norm, 6),
            "left_pair_horizontal_m": round(left_norm, 6),
            "horizontal_axis_dot": round(axis_dot, 6),
            "left_axis_alignment": round(left_alignment, 6),
            "forward_vertical_m": round(float(forward_pair @ up), 6),
            "left_vertical_m": round(float(left_pair @ up), 6),
        }
    else:
        yaw_rows = (
            grouped["manual_yaw_cw"]
            if phase3_continuation
            else grouped["manual_yaw_ccw"] + grouped["manual_yaw_cw"]
        )
        unique_yaw = {}
        for row in yaw_rows:
            timestamp = _numeric(row, "cf_yaw_sample_monotonic_s")
            unique_yaw[timestamp] = row
        if len(unique_yaw) < 20:
            raise ValueError("need at least 20 distinct fresh Crazyflie yaw readbacks")
        samples = [{
            "quaternion_xyzw": [_numeric(row, f"mocap_q{axis}") for axis in "xyzw"],
            "cf_yaw_deg": _numeric(row, "cf_yaw_deg"),
        } for row in unique_yaw.values()]
        yaw_frame, yaw_metrics = solve_yaw_aligned_frame(samples, recording_frame.up_axis_world)
    origin_heading = _heading_deg(grouped[origin_phase], yaw_frame, dwell_s)
    origin_cf_yaw = float(np.median([_numeric(row, "cf_yaw_deg") for row in grouped[origin_phase]]))
    phase_results = {}
    directions = {
        "manual_forward": (0, 1),
        "manual_backward": (0, -1),
        "manual_left": (1, 1),
        "manual_right": (1, -1),
    }
    for phase, (axis, sign) in directions.items():
        world = _late_median(grouped[phase], xyz, dwell_s)
        onboard = _late_median(grouped[phase], cf_xyz, dwell_s)
        local = yaw_frame.position_local(world, origin_world)
        estimate = onboard - origin_cf
        cross = 1 - axis
        signed = float(sign * local[axis])
        cross_axis = float(abs(local[cross]))
        vertical = float(abs(local[2]))
        # The hand recording still streams positions in recording_frame.  A
        # candidate yaw correction has not yet been installed on the aircraft.
        # Compare estimator readback to the coordinates actually transmitted,
        # while the physical hand-direction checks use the candidate frame.
        transmitted = recording_frame.position_local(world, origin_world)
        error = float(np.linalg.norm(transmitted - estimate))
        heading_error = _angle_error_deg(_heading_deg(grouped[phase], yaw_frame, dwell_s), origin_heading)
        onboard_heading_error = _angle_error_deg(
            float(np.median([_numeric(row, "cf_yaw_deg") for row in grouped[phase]])),
            origin_cf_yaw,
        )
        passed = (
            signed >= minimum_displacement_m
            and cross_axis <= maximum_cross_axis_m
            and vertical <= maximum_cross_axis_m
            and error <= maximum_estimator_error_m
            and heading_error <= maximum_heading_change_deg
            and onboard_heading_error <= maximum_heading_change_deg
        )
        phase_results[phase] = {
            "passed": passed,
            "mocap_local_delta_m": [round(float(value), 5) for value in local],
            "crazyflie_estimate_delta_m": [round(float(value), 5) for value in estimate],
            "transmitted_frame_delta_m": [round(float(value), 5) for value in transmitted],
            "signed_axis_m": round(signed, 5),
            "cross_axis_abs_m": round(cross_axis, 5),
            "vertical_abs_m": round(vertical, 5),
            "estimator_error_m": round(error, 5),
            "mocap_heading_change_deg": round(heading_error, 3),
            "crazyflie_heading_change_deg": round(onboard_heading_error, 3),
        }

    return_phases = [name for name in analysis_required if name.startswith("manual_center_after")]
    if phase3_continuation:
        return_phases.remove("manual_center_after_yaw")
    for phase in return_phases:
        local = yaw_frame.position_local(_late_median(grouped[phase], xyz, dwell_s), origin_world)
        error = float(np.linalg.norm(local))
        heading_error = _angle_error_deg(_heading_deg(grouped[phase], yaw_frame, dwell_s), origin_heading)
        phase_results[phase] = {
            "passed": error <= maximum_return_error_m and heading_error <= maximum_heading_change_deg,
            "return_error_m": round(error, 5),
            "mocap_heading_change_deg": round(heading_error, 3),
        }

    failures = [name for name, item in phase_results.items() if not item["passed"]]
    metrics = {
        "passed": not failures,
        "yaw": yaw_metrics,
        "phases": phase_results,
        "failures": failures,
        "fresh_samples_by_phase": {name: len(grouped[name]) for name in required},
        "observed_pose_capture_gap_s_by_phase": observed_gaps,
        "occlusion_gaps_allowed": bool(allow_occlusion_gaps),
        "analysis_mode": "phase3_continuation" if phase3_continuation else "complete_sequence",
        "frame_fit_method": "paired_body_axis_fit" if body_axis_pair_fit else "onboard_yaw_fit",
        "origin_phase": origin_phase,
        "ignored_reference_phases": required[:2] if phase3_continuation else [],
        "maximum_pose_capture_gap_s": 0.15,
        "minimum_phase_span_s": 2.5,
        "limits": {
            "minimum_displacement_m": minimum_displacement_m,
            "maximum_cross_axis_m": maximum_cross_axis_m,
            "maximum_estimator_error_m": maximum_estimator_error_m,
            "maximum_return_error_m": maximum_return_error_m,
            "maximum_heading_change_deg": maximum_heading_change_deg,
        },
    }
    if failures:
        raise ValueError("manual frame validation failed: " + ", ".join(failures))
    return replace(
        yaw_frame,
        status="manual_yaw_and_body_axes_validated_no_motor",
        horizontal_axes_verified=True,
        yaw_alignment_verified=True,
        marker_identity_verified=True,
        flight_output_ready=True,
        evidence={"manual_frame_validation": metrics},
    ), metrics
