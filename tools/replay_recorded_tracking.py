"""Replay synchronized camera recordings through the real tracking pipeline.

This is a diagnostic only: it reads AVI/timestamps, never modifies calibration,
origin, recordings, or the running service.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drone_mocap.camera_provider import FramePacket
from drone_mocap.checkerboard import CheckerboardSpec
from drone_mocap.tracking import CheckerboardPoseEstimator, PoseFusion, tracking_pose_from_transform
from drone_mocap.world import WorldFrame


def load_timestamps(path: Path) -> list[tuple[int, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [(int(row["capture_cycle_id"]), float(row["timestamp_unix_s"])) for row in rows]


def replay(session: Path, calibration: dict, config: dict, pace: float, drop_late: bool, target_fps: float, preload: bool) -> dict:
    camera_ids = list(config["camera"]["camera_order"])
    captures = {camera_id: cv2.VideoCapture(str(session / f"{camera_id}.avi")) for camera_id in camera_ids}
    timestamps = load_timestamps(session / "timestamps.csv")
    frame_count = min([len(timestamps)] + [int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures.values()])
    preloaded_frames = None
    preload_seconds = 0.0
    if preload:
        preload_started = time.monotonic()
        preloaded_frames = {camera_id: [] for camera_id in camera_ids}
        for _index in range(frame_count):
            for camera_id, capture in captures.items():
                frame_ok, frame = capture.read()
                if not frame_ok:
                    frame_count = _index
                    break
                preloaded_frames[camera_id].append(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                )
            else:
                continue
            break
        for capture in captures.values():
            capture.release()
        preload_seconds = time.monotonic() - preload_started
    board = config["checkerboard"]
    spec = CheckerboardSpec(
        int(board["columns_inner_corners"]),
        int(board["rows_inner_corners"]),
        float(board["square_spacing"]),
        str(board["spacing_unit"]),
    )
    tracker = CheckerboardPoseEstimator(spec, len(camera_ids), config["tracking"]["detection_max_width"], config["tracking"])
    cv2.setNumThreads(int(config["tracking"].get("opencv_threads", 1)))
    started = time.monotonic()
    source_start = timestamps[0][1]
    durations: list[float] = []
    valid_counts: list[int] = []
    z_values: list[float] = []
    transitions: list[dict] = []
    first_fused = None
    last_count = None
    skipped_late = 0
    skipped_rate = 0
    trajectory = []
    processed_samples: list[dict] = []
    last_source_index = None
    last_selected_timestamp = None
    path_counts: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    try:
        index = 0
        while index < frame_count:
            if target_fps > 0 and last_selected_timestamp is not None and timestamps[index][1] - last_selected_timestamp < (1.0 / target_fps) * 0.98:
                if not preload:
                    for capture in captures.values():
                        capture.grab()
                skipped_rate += 1
                index += 1
                continue
            if pace > 0:
                if drop_late:
                    # Match MocapRuntime's one-element latest-frame queue: if
                    # recovery consumed longer than one capture interval, do
                    # not build latency by processing obsolete frame sets.
                    elapsed = time.monotonic() - started
                    while index + 1 < frame_count and (timestamps[index + 1][1] - source_start) / pace <= elapsed:
                        if not preload:
                            for capture in captures.values():
                                capture.grab()
                        index += 1
                        skipped_late += 1
                target = started + (timestamps[index][1] - source_start) / pace
                time.sleep(max(0.0, target - time.monotonic()))
            packets = {}
            ok = True
            for camera_id, capture in captures.items():
                if preload:
                    frame_ok, frame = True, preloaded_frames[camera_id][index]
                else:
                    frame_ok, frame = capture.read()
                ok &= frame_ok
                if frame_ok:
                    cycle_id, timestamp = timestamps[index]
                    packets[camera_id] = FramePacket(camera_id, frame, cycle_id, cycle_id, time.monotonic(), timestamp)
            if not ok:
                break
            before = time.perf_counter()
            estimates, _ = tracker.estimate_all(packets, calibration)
            last_source_index = index
            last_selected_timestamp = timestamps[index][1]
            durations.append((time.perf_counter() - before) * 1000.0)
            valid_count = sum(estimate.valid for estimate in estimates)
            valid_counts.append(valid_count)
            processed_samples.append({
                "frame": index,
                "source_time_s": round(timestamps[index][1] - source_start, 6),
                "valid_cameras": valid_count,
            })
            for estimate in estimates:
                path = estimate.search_mode or "none"
                path_counts[path] = path_counts.get(path, 0) + 1
                if not estimate.valid:
                    reason = estimate.reason or "unknown"
                    reason_counts[reason] = reason_counts.get(reason, 0) + 1
            fused = PoseFusion.fuse(estimates) if valid_count >= int(config["tracking"]["required_camera_observations"]) else None
            z = None
            if fused is not None:
                transformed = WorldFrame.target_in_world(calibration, fused) if WorldFrame.is_set(calibration) else fused
                z = float(transformed[2, 3])
                z_values.append(z)
                trajectory.append(tracking_pose_from_transform(
                    transformed,
                    timestamps[index][1],
                    timestamps[index][0],
                    valid_count,
                    "world" if WorldFrame.is_set(calibration) else "rig",
                ).to_dict())
                if first_fused is None:
                    first_fused = index
            if valid_count != last_count:
                transitions.append({
                    "frame": index,
                    "source_time_s": round(timestamps[index][1] - source_start, 3),
                    "valid_cameras": valid_count,
                    "z_m": None if z is None else round(z, 4),
                })
                last_count = valid_count
            index += 1
    finally:
        tracker.close()
        for capture in captures.values():
            capture.release()
    wall = time.monotonic() - started
    duration_array = np.asarray(durations, dtype=np.float64)
    fused_sets = sum(count >= int(config["tracking"]["required_camera_observations"]) for count in valid_counts)
    required = int(config["tracking"]["required_camera_observations"])
    episodes: list[dict] = []
    current_episode = None
    for sample in processed_samples:
        valid = sample["valid_cameras"] >= required
        if valid and current_episode is None:
            current_episode = {
                "start_frame": sample["frame"],
                "start_source_time_s": sample["source_time_s"],
                "end_frame": sample["frame"],
                "end_source_time_s": sample["source_time_s"],
                "points": 0,
            }
        if valid:
            current_episode["end_frame"] = sample["frame"]
            current_episode["end_source_time_s"] = sample["source_time_s"]
            current_episode["points"] += 1
        elif current_episode is not None:
            episodes.append(current_episode)
            current_episode = None
    if current_episode is not None:
        episodes.append(current_episode)
    for episode in episodes:
        episode["duration_s"] = round(
            episode["end_source_time_s"] - episode["start_source_time_s"], 6
        )
    return {
        "session": str(session),
        "frames_replayed": len(durations),
        "source_frames_total": frame_count,
        "skipped_late_sets": skipped_late,
        "skipped_rate_sets": skipped_rate,
        "target_pose_fps": target_fps,
        "source_duration_s": round(timestamps[last_source_index][1] - source_start, 3) if last_source_index is not None else 0.0,
        "pace": pace,
        "wall_s": round(wall, 3),
        "preloaded": preload,
        "preload_seconds_excluded": round(preload_seconds, 3),
        "foreground_compute_ms": {
            "mean": round(float(duration_array.mean()), 3) if len(duration_array) else None,
            "p95": round(float(np.percentile(duration_array, 95)), 3) if len(duration_array) else None,
            "max": round(float(duration_array.max()), 3) if len(duration_array) else None,
        },
        "first_fused_frame": first_fused,
        "first_fused_source_time_s": None if first_fused is None else round(timestamps[first_fused][1] - source_start, 3),
        "fused_sets": fused_sets,
        "trajectory_points": len(trajectory),
        "trajectory_point_rate_hz": round(len(trajectory) / max(0.001, wall), 3),
        "trajectory_start_events": 1 if episodes else 0,
        "trajectory_stop_events": sum(
            episode["end_frame"] != processed_samples[-1]["frame"] for episode in episodes
        ) if processed_samples else 0,
        "trajectory_resume_events": max(0, len(episodes) - 1),
        "trajectory_episodes": episodes,
        "invalid_processed_sets": sum(count < required for count in valid_counts),
        "four_camera_sets": sum(count == 4 for count in valid_counts),
        "fused_rate_all_frames": round(fused_sets / max(1, len(valid_counts)), 4),
        "z_m": None if not z_values else {
            "min": round(min(z_values), 4),
            "max": round(max(z_values), 4),
            "median": round(float(np.median(z_values)), 4),
        },
        "search_modes": path_counts,
        "invalid_reasons": reason_counts,
        "transitions": transitions,
        "trajectory": trajectory,
        "note": "foreground time excludes asynchronous acquisition worker CPU; wall time includes paced replay and background acquisition",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config/default.yaml")
    parser.add_argument("--calibration", type=Path, default=ROOT / "config/camera_calibration.yaml")
    parser.add_argument("--pace", type=float, default=1.0, help="1.0 = original capture timing, 0 = unpaced")
    parser.add_argument("--drop-late", action="store_true", help="match live latest-frame priority instead of accumulating latency")
    parser.add_argument("--target-fps", type=float, default=0.0, help="throttle pose processing while retaining capture timing")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary-only", action="store_true", help="omit per-point trajectory data from stdout")
    parser.add_argument("--preload", action="store_true", help="decode recordings before timed replay to isolate live tracking throughput")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    calibration = yaml.safe_load(args.calibration.read_text(encoding="utf-8"))
    reports = [replay(session, calibration, config, args.pace, args.drop_late, args.target_fps, args.preload) for session in args.sessions]
    text = json.dumps(reports, ensure_ascii=False, indent=2)
    stdout_reports = reports
    if args.summary_only:
        stdout_reports = [{key: value for key, value in report.items() if key != "trajectory"} for report in reports]
    print(json.dumps(stdout_reports, ensure_ascii=False, indent=2), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
