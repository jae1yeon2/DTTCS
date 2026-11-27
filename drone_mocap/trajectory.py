from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass(frozen=True)
class FlightVolume:
    x_min: float = -1.5
    x_max: float = 1.5
    y_min: float = -1.5
    y_max: float = 1.5
    z_min: float = 0.15
    z_max: float = 2.0


@dataclass(frozen=True)
class TrajectoryLimits:
    max_speed_mps: float = 0.7
    max_acceleration_mps2: float = 1.5
    max_jerk_mps3: float = 8.0


@dataclass(frozen=True)
class TrajectoryValidation:
    valid: bool
    reasons: tuple[str, ...]
    max_speed_mps: float
    max_acceleration_mps2: float
    max_jerk_mps3: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class TrajectoryPlan:
    name: str
    times_s: np.ndarray
    positions_m: np.ndarray
    velocities_mps: np.ndarray
    accelerations_mps2: np.ndarray
    yaw_rad: np.ndarray
    yaw_rate_rps: np.ndarray

    @property
    def duration_s(self) -> float:
        return float(self.times_s[-1])

    def sample_at(self, time_s: float) -> dict[str, list[float] | float]:
        t = float(np.clip(time_s, self.times_s[0], self.times_s[-1]))
        return {
            "time_s": t,
            "position_m": [float(np.interp(t, self.times_s, self.positions_m[:, i])) for i in range(3)],
            "velocity_mps": [float(np.interp(t, self.times_s, self.velocities_mps[:, i])) for i in range(3)],
            "acceleration_mps2": [float(np.interp(t, self.times_s, self.accelerations_mps2[:, i])) for i in range(3)],
            "yaw_rad": float(np.interp(t, self.times_s, np.unwrap(self.yaw_rad))),
            "yaw_rate_rps": float(np.interp(t, self.times_s, self.yaw_rate_rps)),
        }

    def to_dict(self, max_points: int = 500) -> dict:
        stride = max(1, int(np.ceil(len(self.times_s) / max_points)))
        sl = slice(None, None, stride)
        return {
            "name": self.name,
            "duration_s": self.duration_s,
            "sample_count": int(len(self.times_s)),
            "times_s": self.times_s[sl].round(5).tolist(),
            "positions_m": self.positions_m[sl].round(5).tolist(),
            "velocities_mps": self.velocities_mps[sl].round(5).tolist(),
            "accelerations_mps2": self.accelerations_mps2[sl].round(5).tolist(),
            "yaw_rad": self.yaw_rad[sl].round(5).tolist(),
            "yaw_rate_rps": self.yaw_rate_rps[sl].round(5).tolist(),
        }


PRESET_NAMES = ("line", "circle", "ellipse", "figure_eight", "helix", "vertical_circle", "rectangle", "star")


def _timeline(duration_s: float, sample_hz: float) -> np.ndarray:
    if duration_s <= 0 or sample_hz <= 0:
        raise ValueError("duration_s and sample_hz must be positive")
    return np.linspace(0.0, float(duration_s), max(2, int(np.ceil(duration_s * sample_hz)) + 1))


def _yaw_from_velocity(velocity: np.ndarray, fixed_yaw_rad: float | None) -> tuple[np.ndarray, np.ndarray]:
    if fixed_yaw_rad is not None:
        yaw = np.full(len(velocity), float(fixed_yaw_rad), dtype=np.float64)
    else:
        yaw = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
        slow = np.linalg.norm(velocity[:, :2], axis=1) < 1e-6
        if np.all(slow):
            yaw[:] = 0.0
        else:
            for index in np.flatnonzero(slow):
                yaw[index] = yaw[index - 1] if index else yaw[np.flatnonzero(~slow)[0]]
    times = np.arange(len(yaw), dtype=np.float64)
    yaw_rate = np.gradient(yaw, times) if len(yaw) > 1 else np.zeros_like(yaw)
    return yaw, yaw_rate


def _make_plan(name: str, times: np.ndarray, position: np.ndarray, fixed_yaw_rad: float | None = 0.0) -> TrajectoryPlan:
    edge_order = 2 if len(times) >= 3 else 1
    velocity = np.gradient(position, times, axis=0, edge_order=edge_order)
    acceleration = np.gradient(velocity, times, axis=0, edge_order=edge_order)
    yaw, _ = _yaw_from_velocity(velocity, fixed_yaw_rad)
    yaw_rate = np.gradient(yaw, times, edge_order=edge_order)
    return TrajectoryPlan(name, times, position, velocity, acceleration, yaw, yaw_rate)


def generate_spline(
    control_points_m: Sequence[Sequence[float]],
    duration_s: float,
    sample_hz: float = 50.0,
    *,
    closed: bool = False,
    name: str = "custom",
    fixed_yaw_rad: float | None = 0.0,
) -> TrajectoryPlan:
    points = np.asarray(control_points_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < (3 if closed else 2):
        raise ValueError("control points must be an Nx3 array")
    if not np.isfinite(points).all():
        raise ValueError("control points must be finite")
    if closed and not np.allclose(points[0], points[-1]):
        points = np.vstack((points, points[0]))
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(lengths < 1e-6):
        raise ValueError("adjacent control points must be distinct")
    knots = np.concatenate(([0.0], np.cumsum(lengths)))
    knots = knots / knots[-1] * float(duration_s)
    boundary = "periodic" if closed else "clamped"
    spline = CubicSpline(knots, points, axis=0, bc_type=boundary)
    times = _timeline(duration_s, sample_hz)
    position = spline(times)
    velocity = spline(times, 1)
    acceleration = spline(times, 2)
    yaw, _ = _yaw_from_velocity(velocity, fixed_yaw_rad)
    yaw_rate = np.gradient(yaw, times, edge_order=2 if len(times) >= 3 else 1)
    return TrajectoryPlan(name, times, position, velocity, acceleration, yaw, yaw_rate)


def generate_preset(name: str, parameters: Mapping[str, object] | None = None, sample_hz: float = 50.0) -> TrajectoryPlan:
    p = dict(parameters or {})
    duration = float(p.get("duration_s", 10.0))
    center = np.asarray(p.get("center_m", [0.0, 0.0, 0.8]), dtype=np.float64)
    if center.shape != (3,):
        raise ValueError("center_m must contain XYZ")
    yaw_value = p.get("yaw_rad", 0.0)
    fixed_yaw = None if yaw_value is None else float(yaw_value)
    times = _timeline(duration, sample_hz)
    phase = times / duration

    if name == "line":
        start = np.asarray(p.get("start_m", [-0.5, 0.0, 0.8]), dtype=np.float64)
        end = np.asarray(p.get("end_m", [0.5, 0.0, 0.8]), dtype=np.float64)
        smooth = 3.0 * phase**2 - 2.0 * phase**3
        return _make_plan(name, times, start + smooth[:, None] * (end - start), fixed_yaw)
    if name in {"circle", "ellipse", "figure_eight", "helix", "vertical_circle"}:
        theta = 2.0 * np.pi * phase
        radius = float(p.get("radius_m", 0.5))
        rx = float(p.get("radius_x_m", radius))
        ry = float(p.get("radius_y_m", radius))
        rz = float(p.get("radius_z_m", radius * 0.5))
        if name == "circle":
            position = center + np.column_stack((rx * np.cos(theta), ry * np.sin(theta), np.zeros_like(theta)))
        elif name == "ellipse":
            position = center + np.column_stack((rx * np.cos(theta), ry * np.sin(theta), np.zeros_like(theta)))
        elif name == "figure_eight":
            position = center + np.column_stack((rx * np.sin(theta), ry * np.sin(theta) * np.cos(theta), np.zeros_like(theta)))
        elif name == "helix":
            height = float(p.get("height_m", 0.6))
            position = center + np.column_stack((rx * np.cos(theta), ry * np.sin(theta), height * (phase - 0.5)))
        else:
            position = center + np.column_stack((rx * np.cos(theta), np.zeros_like(theta), rz * np.sin(theta)))
        return _make_plan(name, times, position, fixed_yaw)
    if name in {"rectangle", "star"}:
        if name == "rectangle":
            rx = float(p.get("radius_x_m", 0.55))
            ry = float(p.get("radius_y_m", 0.35))
            offsets = np.array([[-rx, -ry, 0], [rx, -ry, 0], [rx, ry, 0], [-rx, ry, 0]], dtype=np.float64)
        else:
            outer = float(p.get("radius_m", 0.55))
            inner = float(p.get("inner_radius_m", outer * 0.45))
            angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 10, endpoint=False)
            radii = np.where(np.arange(10) % 2 == 0, outer, inner)
            offsets = np.column_stack((radii * np.cos(angles), radii * np.sin(angles), np.zeros(10)))
        return generate_spline(center + offsets, duration, sample_hz, closed=True, name=name, fixed_yaw_rad=fixed_yaw)
    raise ValueError(f"unknown trajectory preset: {name}")


def validate_trajectory(
    plan: TrajectoryPlan,
    volume: FlightVolume = FlightVolume(),
    limits: TrajectoryLimits = TrajectoryLimits(),
) -> TrajectoryValidation:
    reasons: list[str] = []
    arrays = (plan.times_s, plan.positions_m, plan.velocities_mps, plan.accelerations_mps2, plan.yaw_rad, plan.yaw_rate_rps)
    if any(not np.isfinite(array).all() for array in arrays):
        reasons.append("trajectory contains non-finite values")
    if len(plan.times_s) < 2 or np.any(np.diff(plan.times_s) <= 0):
        reasons.append("trajectory time must be strictly increasing")
    position = plan.positions_m
    if position.ndim != 2 or position.shape[1] != 3:
        reasons.append("trajectory positions must be Nx3")
    else:
        axes = ((0, volume.x_min, volume.x_max, "x"), (1, volume.y_min, volume.y_max, "y"), (2, volume.z_min, volume.z_max, "z"))
        for axis, lower, upper, label in axes:
            if np.any(position[:, axis] < lower) or np.any(position[:, axis] > upper):
                reasons.append(f"{label} leaves configured flight volume [{lower}, {upper}] m")
    speed = np.linalg.norm(plan.velocities_mps, axis=1)
    acceleration = np.linalg.norm(plan.accelerations_mps2, axis=1)
    jerk_vectors = np.gradient(plan.accelerations_mps2, plan.times_s, axis=0, edge_order=2 if len(plan.times_s) >= 3 else 1)
    jerk = np.linalg.norm(jerk_vectors, axis=1)
    maxima = tuple(float(np.max(values)) for values in (speed, acceleration, jerk))
    if maxima[0] > limits.max_speed_mps:
        reasons.append(f"speed {maxima[0]:.3f} m/s exceeds {limits.max_speed_mps:.3f} m/s")
    if maxima[1] > limits.max_acceleration_mps2:
        reasons.append(f"acceleration {maxima[1]:.3f} m/s2 exceeds {limits.max_acceleration_mps2:.3f} m/s2")
    if maxima[2] > limits.max_jerk_mps3:
        reasons.append(f"jerk {maxima[2]:.3f} m/s3 exceeds {limits.max_jerk_mps3:.3f} m/s3")
    return TrajectoryValidation(not reasons, tuple(reasons), *maxima)
