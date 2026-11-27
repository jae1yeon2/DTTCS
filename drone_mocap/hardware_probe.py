from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import yaml

from .arducam_camarray import ArducamCamArrayProvider


def main() -> int:
    parser = argparse.ArgumentParser(description="Read the real B0267 stream and retain evidence without calibration.")
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    provider = ArducamCamArrayProvider(config["camera"])
    start = time.monotonic()
    first_cycle = None
    last_cycle = None
    pixel_stats = {}
    start_error = None
    try:
        try:
            provider.start()
        except Exception as exc:
            start_error = str(exc)
        if start_error is None:
            while time.monotonic() - start < args.seconds:
                frames = provider.get_latest_frame_set()
                if len(frames) == provider.get_camera_count():
                    cycle = next(iter(frames.values())).capture_cycle_id
                    first_cycle = cycle if first_cycle is None else first_cycle
                    last_cycle = cycle
                    pixel_stats = {
                        camera_id: {
                            "mean": float(packet.frame.mean()),
                            "stddev": float(packet.frame.std()),
                            "min": int(packet.frame.min()),
                            "max": int(packet.frame.max()),
                        }
                        for camera_id, packet in frames.items()
                    }
                time.sleep(0.02)
        status = provider.get_status()
    finally:
        provider.stop()
    captured_cycles = 0 if first_cycle is None or last_cycle is None else last_cycle - first_cycle + 1
    evidence = {
        "captured_at": datetime.now().astimezone().isoformat(),
        "duration_requested_s": args.seconds,
        "start_error": start_error,
        "captured_cycles_observed": captured_cycles,
        "frame_counter_increased": captured_cycles > 1,
        "camera_count_expected": provider.get_camera_count(),
        "camera_count_received": len(status["cameras"]),
        "status": status,
        "last_frame_pixel_statistics": pixel_stats,
        "interpretation": {
            "covered_lens_black_frame_is_allowed": True,
            "camera_order_mapping_physically_verified": False,
            "hardware_sync_verified": False,
            "sync_note": status["sync"]["basis"],
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / datetime.now().strftime("hardware_probe_%Y%m%d_%H%M%S.json")
    output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    print(f"evidence_file={output.resolve()}")
    return 0 if evidence["frame_counter_increased"] and all(item["connected"] for item in status["cameras"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
