#!/usr/bin/env python3
"""Summarize a motor-free live MoCap -> BLE -> sampled firmware-log run.

The stock firmware log lacks a per-packet RX sequence. Never interpret GATT
completion or a 2 Hz ext_pos readback as per-packet firmware acceptance.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def number(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def phase_extent(values: list[float], baseline: float, direction: int) -> float | None:
    if len(values) < 3:
        return None
    return float(np.percentile(np.asarray(values) - baseline, 90 if direction > 0 else 10))


def summarize(report: dict, rows: list[dict]) -> dict:
    trace = report.get("localization_host_trace") or []
    start = np.asarray(report["start_position_m"], dtype=float)
    rotation = np.asarray(report["flight_frame_rotation_local_from_world"], dtype=float)
    for row in rows:
        world = [number(row.get(f"mocap_{axis}")) for axis in "xyz"]
        row["_local"] = None if any(x is None for x in world) else rotation @ (world - start)
    center = [row for row in rows if row.get("phase") == "center" and row["_local"] is not None]
    if len(center) < 3:
        raise ValueError("center phase has no usable MoCap baseline")
    baseline = np.median([row["_local"] for row in center], axis=0)
    completed = [event for event in trace if event.get("event") == "gatt_complete"]
    age_ms = [number(event.get("capture_to_gatt_complete_ms")) for event in completed]
    age_ms = [value for value in age_ms if value is not None]
    table = []
    for name, axis, direction in (("x_plus", 0, 1), ("x_minus", 0, -1),
                                   ("y_plus", 1, 1), ("y_minus", 1, -1),
                                   ("z_plus", 2, 1)):
        phase = [row for row in rows if row.get("phase") == name]
        if not phase:
            table.append({"phase": name, "error": "no samples"})
            continue
        lo = number(phase[0].get("monotonic_s"))
        hi = number(phase[-1].get("monotonic_s"))
        event_window = [event for event in completed if lo is not None and hi is not None
                        and lo <= event["at_monotonic_s"] <= hi]
        def values(key, age_key=None, max_age=None):
            result = []
            for row in phase:
                value = number(row.get(key))
                age = None if age_key is None else number(row.get(age_key))
                if value is not None and (age_key is None or (age is not None and age <= max_age)):
                    result.append(value)
            return result
        mocap = [float(row["_local"][axis]) for row in phase if row["_local"] is not None]
        submitted = [float(event["local_xyz_m"][axis]) for event in trace
                     if event.get("event") == "queue_enter" and event.get("local_xyz_m")
                     and lo is not None and hi is not None and lo <= event["at_monotonic_s"] <= hi]
        complete_xyz = [float(event["local_xyz_m"][axis]) for event in event_window
                        if event.get("local_xyz_m")]
        ext = values(f"ext_pos_{'xyz'[axis]}", "ext_pos_age_s", 0.8)
        kalman = values(f"cf_{'xyz'[axis]}", f"cf_{'xyz'[axis]}_age_s", 0.8)
        # All values are local relative to the takeoff origin except MoCap's
        # center correction; this is an approximate excursion, not a pairing.
        table.append({
            "phase": name, "axis": "xyz"[axis], "direction": direction,
            "mocap_excursion_m": phase_extent(mocap, float(baseline[axis]), direction),
            "submitted_extpos_excursion_m": phase_extent(submitted, 0., direction),
            "ble_completed_excursion_m": phase_extent(complete_xyz, 0., direction),
            "sampled_firmware_extpos_excursion_m": phase_extent(ext, 0., direction),
            "sampled_kalman_excursion_m": phase_extent(kalman, 0., direction),
            "counts": {"mocap": len(mocap), "submitted": len(submitted),
                       "ble_completed": len(complete_xyz), "firmware_extpos": len(ext),
                       "kalman": len(kalman)},
        })
    return {
        "session": report.get("session_id"), "outcome": report.get("outcome"),
        "host_capture_to_gatt_complete_ms": {
            "p50": None if not age_ms else float(np.percentile(age_ms, 50)),
            "p95": None if not age_ms else float(np.percentile(age_ms, 95)),
            "max": None if not age_ms else max(age_ms),
        },
        "sampled_stage_table": table,
        "firmware_rx_sequence_available": False,
        "capture_to_firmware_rx_ms": None,
        "kalman_response_delay_ms": None,
        "interpretation": "Firmware ext_pos is periodic stale-filtered readback, not sequence-matched RX. The table compares phase excursions, not identical packets. No localization PASS without per-packet firmware RX evidence.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    with args.report.with_suffix(".csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result = summarize(report, rows)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
