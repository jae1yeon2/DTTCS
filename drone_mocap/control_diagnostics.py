"""Read-only, firmware-agnostic control evidence from a saved first-lift report.

Requires: a completed JSON report containing cached safety-trace samples.
Produces: observed command/actuator/motion timing and evidence-limited verdict.
Must not require: BLE, a camera, a live drone, or a new flight gate.
"""

from __future__ import annotations

import math


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _first_offset(rows, started, predicate):
    for row in rows:
        when = _finite(row.get("monotonic_s"))
        if when is not None and when >= started and predicate(row):
            return round(when - started, 3)
    return None


def _fresh_readback(row, key, started):
    timestamp = _finite((row.get("readback_key_timestamps") or {}).get(key))
    return timestamp is not None and timestamp >= started


def analyze_first_lift(report: dict) -> dict:
    """Describe what was observed; never infer controller quality without a hold.

    A missing trace field stays unknown. In particular a transmitted takeoff
    packet, motor output, or a static estimator match is not proof of hover.
    """
    preparation = report.get("preparation") or {}
    session = report.get("flight_session") or {}
    started = _finite(preparation.get("takeoff_call_started_monotonic_s"))
    trace = list(session.get("safety_trace") or [])
    rows = sorted(
        (row for row in trace if isinstance(row, dict)
         and _finite(row.get("monotonic_s")) is not None),
        key=lambda row: float(row["monotonic_s"]),
    )
    post = [row for row in rows if started is not None
            and float(row["monotonic_s"]) >= started]
    voltages = [v for row in post
                if (v := _finite((row.get("battery") or {}).get("voltage_v"))) is not None
                and (row.get("battery") or {}).get("fresh") is True]
    preflight_v = _finite((preparation.get("final_battery") or {}).get("voltage_v"))
    min_v = min(voltages) if voltages else None
    rise_m = _finite(session.get("maximum_observed_rise_m"))
    hold = preparation.get("hover_hold") or {}

    if started is None:
        verdict = "no_takeoff_command_evidence"
    elif "battery_boundary" in str(report.get("failure") or "") and rise_m is not None and rise_m < 0.05:
        verdict = "power_boundary_before_hover"
    elif hold.get("completed") is True:
        verdict = "measured_hover_available_for_control_review"
    elif rise_m is not None and rise_m < 0.05:
        verdict = "no_measured_hover"
    else:
        verdict = "hover_quality_unverified"

    result = {
        "verdict": verdict,
        "takeoff_call_observed": started is not None,
        "trace_samples_after_takeoff": len(post),
        "takeoff_to_flying_readback_s": None,
        "takeoff_to_target_z_readback_s": None,
        "takeoff_to_motor_readback_s": None,
        "takeoff_to_10mm_mocap_rise_s": None,
        "preflight_battery_v": preflight_v,
        "minimum_fresh_post_command_battery_v": min_v,
        "observed_voltage_sag_v": (round(preflight_v - min_v, 3)
                                   if preflight_v is not None and min_v is not None else None),
        "maximum_mocap_rise_m": rise_m,
        "measured_hover_completed": hold.get("completed") is True,
        "control_gain_or_axis_tuning_supported": hold.get("completed") is True,
    }
    if started is None:
        return result
    result["takeoff_to_flying_readback_s"] = _first_offset(
        post, started, lambda row: _fresh_readback(row, "sys.isFlying", started)
        and (_finite(row.get("sys_is_flying")) or 0) > 0)
    result["takeoff_to_target_z_readback_s"] = _first_offset(
        post, started, lambda row: _fresh_readback(row, "ctrltarget.z", started)
        and (_finite(row.get("ctrltarget_z")) or 0) > 0.001)
    result["takeoff_to_motor_readback_s"] = _first_offset(
        post, started, lambda row: any(
            _fresh_readback(row, f"motor.m{index}", started)
            and index <= len(row.get("motors") or [])
            and (_finite(row["motors"][index - 1]) or 0) > 0
            for index in range(1, 5)))
    result["takeoff_to_10mm_mocap_rise_s"] = _first_offset(
        post, started, lambda row: isinstance(row.get("local_position_m"), list)
        and len(row["local_position_m"]) >= 3
        and (_finite(row["local_position_m"][2]) or 0) >= 0.01
        and row.get("pose_valid") is True)
    return result


def main() -> None:
    """Offline report reader; intentionally has no hardware imports."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Analyze saved first-lift control evidence")
    parser.add_argument("report", type=Path, help="existing flight report JSON")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    print(json.dumps(analyze_first_lift(report), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
