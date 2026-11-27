#!/usr/bin/env python3
"""Validate a no-motor yaw and four-axis recording before making a frame."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drone_mocap.flight_frame import GravityAlignedFlightFrame
from drone_mocap.manual_frame_validation import validate_manual_frame_rows


CONFIRMATION = "I_MOVED_DRONE_BY_HAND_NO_MOTORS"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--gravity-frame", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--confirm", required=True)
    parser.add_argument(
        "--allow-occlusion-gaps", action="store_true",
        help="Ignore brief invalid-pose gaps but keep all direction, hold, estimator, and return limits",
    )
    parser.add_argument(
        "--phase3-continuation", action="store_true",
        help="Use the coherent phase-3..12 session after a BLE/EKF reconnect",
    )
    parser.add_argument(
        "--body-axis-pair-fit", action="store_true",
        help="Fit horizontal axes from paired forward/back/left/right translations",
    )
    parser.add_argument("--maximum-return-error-m", type=float, default=0.03)
    parser.add_argument("--maximum-heading-change-deg", type=float, default=15.0)
    args = parser.parse_args()
    if args.confirm != CONFIRMATION:
        parser.error(f"--confirm must exactly equal {CONFIRMATION}")
    if args.output.exists():
        parser.error("output frame already exists; choose a new path to preserve evidence")
    gravity = GravityAlignedFlightFrame.load(args.gravity_frame)
    capture_report_path = args.input.with_suffix(".json")
    if not capture_report_path.is_file():
        parser.error("matching capture JSON is required to bind the recording frame")
    capture_report = json.loads(capture_report_path.read_text(encoding="utf-8"))
    if (
        capture_report.get("manual_frame_validation") is not True
        or capture_report.get("prepare_only") is not True
        or capture_report.get("outcome") != "prepared_no_flight"
        or Path(str(capture_report.get("csv", ""))).name != args.input.name
    ):
        parser.error("capture report is not a successful manual no-motor session")
    recorded_rotation = capture_report.get("flight_frame_rotation_local_from_world")
    try:
        recorded_rotation_array = np.asarray(recorded_rotation, dtype=np.float64)
        rotation_matches = (
            isinstance(recorded_rotation, list)
            and recorded_rotation_array.shape == (3, 3)
            and np.allclose(recorded_rotation_array, gravity.rotation_local_from_world, atol=1e-5)
        )
    except (TypeError, ValueError):
        rotation_matches = False
    if not rotation_matches:
        parser.error("gravity frame does not match the recorded extpos frame")
    cleanup = capture_report.get("cleanup", {})
    cleanup_verified = cleanup.get("reconnect_success") is True or (
        "deck_off" in cleanup and "airframe_normal" in cleanup
        and not any(key.endswith("_error") for key in cleanup)
    )
    if not cleanup_verified:
        parser.error("marker/LED cleanup was not verified")
    with args.input.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    try:
        frame, metrics = validate_manual_frame_rows(
            rows, gravity,
            allow_occlusion_gaps=args.allow_occlusion_gaps,
            phase3_continuation=args.phase3_continuation,
            body_axis_pair_fit=args.body_axis_pair_fit,
            maximum_return_error_m=args.maximum_return_error_m,
            maximum_heading_change_deg=args.maximum_heading_change_deg,
        )
    except ValueError as exc:
        report = {"passed": False, "error": str(exc), "input": str(args.input), "motor_commands": False}
        report_path = args.output.with_suffix(".report.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2
    document = {
        "version": 2,
        "source": f"{frame.source}: {args.input}",
        "created_at": datetime.now().astimezone().isoformat(),
        "origin_mode": "capture_current_pose_at_flight_start",
        "up_axis_world": [float(value) for value in frame.up_axis_world],
        "rotation_local_from_world": [
            [float(value) for value in row] for row in frame.rotation_local_from_world
        ],
        "status": frame.status,
        "horizontal_axes_verified": frame.horizontal_axes_verified,
        "yaw_alignment_verified": frame.yaw_alignment_verified,
        "marker_identity_verified": frame.marker_identity_verified,
        "flight_output_ready": frame.flight_output_ready,
        "evidence": {
            "manual_confirmation": CONFIRMATION,
            "motor_commands": False,
            "input": str(args.input),
            "gravity_frame": str(args.gravity_frame),
            "allow_occlusion_gaps": bool(args.allow_occlusion_gaps),
            "phase3_continuation": bool(args.phase3_continuation),
            "body_axis_pair_fit": bool(args.body_axis_pair_fit),
            "maximum_return_error_m": float(args.maximum_return_error_m),
            "maximum_heading_change_deg": float(args.maximum_heading_change_deg),
            "metrics": metrics,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    args.output.with_suffix(".report.json").write_text(
        json.dumps({"passed": True, "metrics": metrics, "frame": str(args.output)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"created": str(args.output), "readiness": frame.readiness(), "metrics": metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
