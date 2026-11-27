"""Replay synchronized point-pointer recordings without camera or BLE access."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_mocap.single_blob import BrightPointEstimator
from drone_mocap.world import WorldFrame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-area", type=int, default=4096)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    cv2.setNumThreads(2)
    calibration = yaml.safe_load(args.calibration.read_text(encoding="utf-8"))
    with (args.session / "timestamps.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        timestamps = list(csv.DictReader(handle))
    manifest = json.loads((args.session / "manifest.json").read_text(encoding="utf-8"))
    names = manifest["camera_order"]
    caps = {name: cv2.VideoCapture(str(args.session / f"{name}.avi")) for name in names}
    tracker = BrightPointEstimator({"max_area_px": args.max_area})
    rows, timings, failure, camera_counts = [], [], Counter(), Counter()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for index, stamp in enumerate(timestamps):
            decoded = {name: cap.read() for name, cap in caps.items()}
            if not all(ok for ok, _ in decoded.values()):
                raise RuntimeError(f"video ended before timestamp row {index}")
            if index % args.stride:
                continue
            t = float(stamp["timestamp_unix_s"])
            frames = {
                name: SimpleNamespace(
                    frame=frame,
                    timestamp_monotonic_s=t,
                    timestamp_unix_s=t,
                    capture_cycle_id=int(stamp["capture_cycle_id"]),
                )
                for name, (_, frame) in decoded.items()
            }
            started = time.perf_counter()
            tracker.estimate_all(frames, calibration)
            timings.append((time.perf_counter() - started) * 1000)
            result = tracker.last_result
            count = int(result.get("visible_cameras", 0))
            camera_counts[count] += 1
            row = {
                "record_index": index + 1,
                "capture_cycle_id": stamp["capture_cycle_id"],
                "timestamp_unix_s": t,
                "valid": result["valid"],
                "visible_cameras": count,
                "reason": result.get("reason"),
                "orientation_valid": False,
                "x": None,
                "y": None,
                "z": None,
                "reprojection_rms_px": result.get("reprojection_rms_px"),
                "camera_ids": ",".join(result.get("camera_ids", [])),
            }
            if result["valid"]:
                transform = np.eye(4)
                transform[:3, 3] = result["position_rig_m"]
                if WorldFrame.is_set(calibration):
                    transform = WorldFrame.target_in_world(calibration, transform)
                row.update(zip(("x", "y", "z"), transform[:3, 3].tolist()))
            else:
                failure[result.get("reason")] += 1
            rows.append(row)
    finally:
        tracker.close()
        for cap in caps.values():
            cap.release()
    if not rows:
        raise ValueError("recording contains no timestamped frame sets")
    with (args.output / "trajectory.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    good = [row for row in rows if row["valid"]]
    points = np.array([[row[k] for k in ("x", "y", "z")] for row in good])
    times = np.array([row["timestamp_unix_s"] for row in good])
    summary = {
        "session": args.session.name,
        "experiment": manifest.get("experiment"),
        "calibration_sha256": hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
        "world_set": WorldFrame.is_set(calibration),
        "orientation_measured": False,
        "timestamp_basis": "saved host frame-read Unix timestamps, not sensor exposure",
        "sampled_sets": len(rows),
        "valid_sets": len(good),
        "valid_fraction": len(good) / len(rows),
        "camera_counts": camera_counts,
        "rejections": failure,
        "duration_s": rows[-1]["timestamp_unix_s"] - rows[0]["timestamp_unix_s"],
        "processing_ms_median": float(np.median(timings)),
        "processing_ms_p95": float(np.percentile(timings, 95)),
        "world_min_m": points.min(axis=0).tolist() if len(points) else None,
        "world_max_m": points.max(axis=0).tolist() if len(points) else None,
        "max_valid_gap_s": float(np.diff(times).max()) if len(times) > 1 else None,
        "max_adjacent_step_m": (
            float(np.linalg.norm(np.diff(points, axis=0), axis=1).max())
            if len(points) > 1
            else None
        ),
        "reprojection_rms_p95_px": (
            float(np.percentile([r["reprojection_rms_px"] for r in good], 95))
            if good
            else None
        ),
        "motor_output_sent": False,
        "ble_used": False,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
