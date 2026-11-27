#!/usr/bin/env python3
"""Cluster bright blobs in saved JPG sequences or four-camera AVI recordings."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drone_mocap.detection import IRBlobDetector


def _summarize_tracks(tracks: list[dict], total: int) -> dict:
    total = max(1, total)
    output = []
    for index, track in enumerate(sorted(tracks, key=lambda item: -len(item["samples"]))):
        values = np.asarray(track["samples"], dtype=np.float64)
        output.append({
            "track": index,
            "center_px": [round(float(np.median(values[:, 1])), 2), round(float(np.median(values[:, 2])), 2)],
            "frames_visible": int(len(values)),
            "duty_fraction": round(float(len(values) / total), 3),
            "area_px_median": round(float(np.median(values[:, 3])), 2),
            "intensity_median": round(float(np.median(values[:, 4])), 2),
            "classification": "deck-led-candidate" if np.median(values[:, 3]) >= 15 and len(values) / total >= 0.8 else "body-led-or-reflection",
        })
    return {"frames": total, "tracks": output}


def _append_detections(detector: IRBlobDetector, tracks: list[dict], frame: np.ndarray, frame_index: int, radius_px: float) -> None:
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for blob in detector.detect(frame):
        eligible = [
            item for item in tracks
            if item["last_frame"] != frame_index
            and np.hypot(item["x"] - blob.x_px, item["y"] - blob.y_px) <= radius_px
        ]
        if eligible:
            track = min(eligible, key=lambda item: np.hypot(item["x"] - blob.x_px, item["y"] - blob.y_px))
        else:
            track = {"samples": [], "x": blob.x_px, "y": blob.y_px, "last_frame": -1}
            tracks.append(track)
        track["samples"].append((frame_index, blob.x_px, blob.y_px, blob.area_px, blob.intensity))
        track["x"] = float(np.mean([sample[1] for sample in track["samples"]]))
        track["y"] = float(np.mean([sample[2] for sample in track["samples"]]))
        track["last_frame"] = frame_index


def analyze_camera(paths: list[Path], radius_px: float) -> dict:
    detector = IRBlobDetector()
    tracks: list[dict] = []
    for frame_index, path in enumerate(paths):
        frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            continue
        _append_detections(detector, tracks, frame, frame_index, radius_px)
    return _summarize_tracks(tracks, len(paths))


def analyze_video(path: Path, radius_px: float, sample_every: int = 1, max_frames: int | None = None) -> dict:
    detector = IRBlobDetector()
    tracks: list[dict] = []
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    source_index = 0
    analyzed = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if source_index % max(1, sample_every) == 0:
                _append_detections(detector, tracks, frame, analyzed, radius_px)
                analyzed += 1
                if max_frames is not None and analyzed >= max_frames:
                    break
            source_index += 1
    finally:
        capture.release()
    result = _summarize_tracks(tracks, analyzed)
    result.update({"source": str(path), "source_frames_read": source_index + (1 if analyzed else 0), "sample_every": max(1, sample_every)})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--radius-px", type=float, default=8.0)
    parser.add_argument("--sample-every", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"session": str(args.directory), "manifest": None, "cameras": {}}
    manifest_path = args.directory / "manifest.json"
    if manifest_path.exists():
        result["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    videos = sorted(args.directory.glob("cam*.avi"))
    if videos:
        for path in videos:
            result["cameras"][path.stem] = analyze_video(path, args.radius_px, args.sample_every, args.max_frames)
    else:
        for camera_dir in sorted(path for path in args.directory.iterdir() if path.is_dir()):
            result["cameras"][camera_dir.name] = analyze_camera(sorted(camera_dir.glob("*.jpg")), args.radius_px)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
