from __future__ import annotations

import json

import cv2
import numpy as np

from .camera import CamArrayLayout
from .controller import PositionVelocityController
from .detection import IRBlobDetector
from .mavlink_guard import ActuationBlocked, MavlinkSafetyGate
from .simulate import run_triangulation_demo


def run() -> dict[str, object]:
    layout = CamArrayLayout()
    aggregate = np.zeros((layout.sensor_height, layout.aggregate_width), dtype=np.uint8)
    frames = layout.split(aggregate)

    detector_frame = np.zeros((800, 1280), dtype=np.uint8)
    for point in ((100, 100), (300, 220), (600, 400), (1000, 650)):
        cv2.circle(detector_frame, point, 4, 255, -1)
    blobs = IRBlobDetector().detect(detector_frame)

    controller = PositionVelocityController.from_values((0.7, 0.7, 0.8), (0.18, 0.18, 0.22), 0.3)
    velocity = controller.step((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    gate = MavlinkSafetyGate()
    try:
        gate.require_actuation()
    except ActuationBlocked:
        actuation_blocked = True
    else:
        actuation_blocked = False

    triangulation = run_triangulation_demo()
    if len(frames) != 4 or len(blobs) != 4 or triangulation["position_error_m"] >= 1e-6 or not actuation_blocked:
        raise RuntimeError("groundwork self-check failed")
    return {
        "aggregate_split": [list(frame.shape) for frame in frames],
        "detected_synthetic_ir_blobs": len(blobs),
        "triangulation": triangulation,
        "velocity_command_mps": velocity.round(4).tolist(),
        "actuation_blocked": actuation_blocked,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
