from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .flight_frame import GravityAlignedFlightFrame


def _wrap_radians(value: np.ndarray) -> np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def solve_yaw_aligned_frame(samples: list[dict], up_axis_world, *,
                            minimum_samples: int = 20,
                            minimum_rotation_span_deg: float = 25.0,
                            maximum_rmse_deg: float = 8.0) -> tuple[GravityAlignedFlightFrame, dict]:
    """Fit a candidate yaw alignment from a no-motor manual yaw sweep.

    Each sample binds an Active Marker quaternion to the aircraft's cached
    ``stabilizer.yaw``.  Rotating the measured body-forward vector back by the
    onboard yaw yields repeated observations of a candidate inertial +X axis.
    This alone cannot resolve a rotated marker identity; manual body-axis
    translations must independently validate it before flight output.
    """
    z_axis = np.asarray(up_axis_world, dtype=np.float64)
    if z_axis.shape != (3,) or not np.isfinite(z_axis).all() or np.linalg.norm(z_axis) < 1e-9:
        raise ValueError("up_axis_world must contain three finite values")
    z_axis /= np.linalg.norm(z_axis)
    candidates = []
    onboard_angles = []
    measured_forward = []
    for sample in samples:
        try:
            quaternion = np.asarray(sample["quaternion_xyzw"], dtype=np.float64)
            yaw = math.radians(float(sample["cf_yaw_deg"]))
        except (KeyError, TypeError, ValueError):
            continue
        if quaternion.shape != (4,) or not np.isfinite(quaternion).all() or not math.isfinite(yaw):
            continue
        norm = float(np.linalg.norm(quaternion))
        if norm < 1e-9:
            continue
        forward = Rotation.from_quat(quaternion / norm).as_matrix()[:, 0]
        forward = forward - float(forward @ z_axis) * z_axis
        forward_norm = float(np.linalg.norm(forward))
        if forward_norm < 0.5:
            continue
        forward /= forward_norm
        candidate = Rotation.from_rotvec(-yaw * z_axis).apply(forward)
        candidate -= float(candidate @ z_axis) * z_axis
        candidate /= np.linalg.norm(candidate)
        candidates.append(candidate)
        onboard_angles.append(yaw)
        measured_forward.append(forward)
    if len(candidates) < int(minimum_samples):
        raise ValueError(f"need at least {minimum_samples} synchronized valid yaw samples")

    onboard_unwrapped = np.unwrap(np.asarray(onboard_angles, dtype=np.float64))
    span_deg = float(np.degrees(np.ptp(onboard_unwrapped)))
    if span_deg < float(minimum_rotation_span_deg):
        raise ValueError(
            f"manual yaw span {span_deg:.2f} deg is below {minimum_rotation_span_deg:.2f} deg"
        )
    x_axis_world = np.mean(np.asarray(candidates), axis=0)
    consistency = float(np.linalg.norm(x_axis_world))
    if consistency < 0.95:
        raise ValueError(f"yaw alignment direction consistency is too low: {consistency:.4f}")
    x_axis_world -= float(x_axis_world @ z_axis) * z_axis
    x_axis_world /= np.linalg.norm(x_axis_world)
    y_axis_world = np.cross(z_axis, x_axis_world)
    y_axis_world /= np.linalg.norm(y_axis_world)
    rotation_local_from_world = np.vstack((x_axis_world, y_axis_world, z_axis))

    measured = np.asarray(measured_forward)
    predicted_yaw = np.arctan2(measured @ y_axis_world, measured @ x_axis_world)
    errors = _wrap_radians(predicted_yaw - np.asarray(onboard_angles))
    rmse_deg = float(np.degrees(np.sqrt(np.mean(errors * errors))))
    max_error_deg = float(np.degrees(np.max(np.abs(errors))))
    if rmse_deg > float(maximum_rmse_deg):
        raise ValueError(f"yaw alignment RMSE {rmse_deg:.2f} deg exceeds {maximum_rmse_deg:.2f} deg")
    metrics = {
        "sample_count": len(candidates),
        "onboard_yaw_span_deg": round(span_deg, 4),
        "direction_consistency": round(consistency, 6),
        "yaw_rmse_deg": round(rmse_deg, 4),
        "yaw_max_error_deg": round(max_error_deg, 4),
        "minimum_rotation_span_deg": float(minimum_rotation_span_deg),
        "maximum_rmse_deg": float(maximum_rmse_deg),
    }
    return GravityAlignedFlightFrame(
        rotation_local_from_world=GravityAlignedFlightFrame._validated_rotation(rotation_local_from_world),
        source="manual no-motor yaw sweep",
        status="manual_yaw_sweep_validated_no_motor",
        # Yaw alone permits a 90/180-degree marker-identity offset.
        horizontal_axes_verified=False,
        yaw_alignment_verified=True,
        marker_identity_verified=False,
        flight_output_ready=False,
        evidence={"yaw_alignment": metrics},
    ), metrics
