#!/usr/bin/env python3
"""Camera-environment geometry check. Reads files/stdin; never opens hardware."""
import json
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drone_mocap.flight_frame import load_world_mission_frame
from drone_mocap.world_missions import CALIBRATION_FILE, compile_calibrated_mission


def main():
    request = json.load(sys.stdin)
    calibration = yaml.safe_load((ROOT / CALIBRATION_FILE).read_text(encoding='utf-8'))
    frame = load_world_mission_frame(ROOT, request['frame_path'])
    trajectory = compile_calibrated_mission(request['document'], launch_world=request['launch_world_m'],
                                            frame=frame, calibration=calibration, require_coverage=False)
    print(json.dumps({'trajectory':trajectory, 'coverage':trajectory['optical_coverage']},
                     allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
