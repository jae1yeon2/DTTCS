from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass
from enum import Enum

import numpy as np

from .trajectory import TrajectoryPlan


class FlightState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTED = "connected"
    READY = "ready"
    TAKEOFF = "takeoff"
    HOVER = "hover"
    TRAJECTORY = "trajectory"
    ABORTING = "aborting"
    LANDING = "landing"
    LANDED = "landed"
    ERROR = "error"
    EMERGENCY = "emergency"


@dataclass(frozen=True)
class SafetyInputs:
    radio_connected: bool = False
    battery_ready: bool = False
    battery_reason: str | None = "fresh battery telemetry is unavailable"
    active_marker_config_verified: bool = False
    live_tracking_enabled: bool = False
    pose_valid: bool = False
    pose_age_s: float | None = None
    pose_rate_hz: float = 0.0
    minimum_pose_rate_hz: float = 0.0
    recent_valid_ratio: float = 0.0
    minimum_valid_ratio: float = 0.0
    ble_link_acceptable: bool = False
    compatibility_contract_verified: bool = False
    estimator_ready: bool = False
    flight_frame_verified: bool = False
    external_pose_enabled: bool = False
    command_output_enabled: bool = False
    trajectory_valid: bool = False
    hardware_validation_complete: bool = False
    simulation: bool = False


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


class SafetyGate:
    def __init__(self, max_pose_age_s: float = 0.15):
        self.max_pose_age_s = float(max_pose_age_s)

    def external_pose(self, inputs: SafetyInputs) -> GateDecision:
        if inputs.simulation:
            return GateDecision(True, ())
        reasons: list[str] = []
        checks = (
            (inputs.hardware_validation_complete, "hardware validation is incomplete"),
            (inputs.radio_connected, "Crazyflie radio is disconnected"),
            (inputs.active_marker_config_verified, "Active Marker coordinates are unverified"),
            (inputs.live_tracking_enabled, "live Active Marker tracking is disabled"),
            (inputs.pose_valid, "6DoF pose is invalid"),
            (inputs.ble_link_acceptable, "BLE link has not passed the runtime quality gate"),
            (inputs.compatibility_contract_verified, "Crazyflie device compatibility contract is incomplete"),
            (inputs.estimator_ready, "Crazyflie estimator is not ready"),
            (inputs.flight_frame_verified, "mocap-to-Crazyflie frame transform is unverified"),
            (inputs.external_pose_enabled, "external pose output is disabled by configuration"),
        )
        reasons.extend(reason for passed, reason in checks if not passed)
        if inputs.pose_age_s is None or inputs.pose_age_s > self.max_pose_age_s:
            reasons.append("tracking pose is stale")
        if inputs.pose_rate_hz < inputs.minimum_pose_rate_hz:
            reasons.append(
                f"tracking pose rate {inputs.pose_rate_hz:.1f} Hz is below {inputs.minimum_pose_rate_hz:.1f} Hz"
            )
        if inputs.recent_valid_ratio < inputs.minimum_valid_ratio:
            reasons.append(
                f"recent valid ratio {inputs.recent_valid_ratio:.2f} is below {inputs.minimum_valid_ratio:.2f}"
            )
        return GateDecision(not reasons, tuple(reasons))

    def takeoff(self, inputs: SafetyInputs) -> GateDecision:
        if inputs.simulation:
            return GateDecision(True, ())
        external = self.external_pose(inputs)
        reasons = list(external.reasons)
        if not inputs.battery_ready:
            reasons.append(inputs.battery_reason or "battery is not ready for flight")
        if not inputs.command_output_enabled:
            reasons.append("flight command output is disabled by configuration")
        return GateDecision(not reasons, tuple(reasons))

    def trajectory(self, inputs: SafetyInputs) -> GateDecision:
        takeoff = self.takeoff(inputs)
        reasons = list(takeoff.reasons)
        if not inputs.trajectory_valid:
            reasons.append("trajectory has not passed validation")
        return GateDecision(not reasons, tuple(reasons))


class FlightSimulation:
    """Deterministic software-only trajectory follower. It never talks to a radio."""

    def __init__(self, lag_s: float = 0.22, noise_std_m: float = 0.002, seed: int = 7):
        self.lag_s = max(float(lag_s), 1e-3)
        self.noise_std_m = max(float(noise_std_m), 0.0)
        self._rng = np.random.default_rng(seed)
        self._lock = threading.RLock()
        self._plan: TrajectoryPlan | None = None
        self._started_at: float | None = None
        self._last_tick: float | None = None
        self._actual = np.zeros(3, dtype=np.float64)
        self._history: list[list[float]] = []
        self.state = FlightState.LANDED

    def start(self, plan: TrajectoryPlan, now: float | None = None) -> None:
        timestamp = time.monotonic() if now is None else float(now)
        with self._lock:
            self._plan = plan
            self._started_at = timestamp
            self._last_tick = timestamp
            self._actual = plan.positions_m[0].astype(np.float64).copy()
            self._history = [self._actual.tolist()]
            self.state = FlightState.TRAJECTORY

    def stop(self) -> None:
        with self._lock:
            self.state = FlightState.LANDED
            self._plan = None
            self._started_at = None
            self._last_tick = None

    def tick(self, now: float | None = None) -> dict:
        timestamp = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._plan is None or self._started_at is None:
                return self.status()
            elapsed = max(0.0, timestamp - self._started_at)
            dt = max(0.0, timestamp - (self._last_tick or timestamp))
            desired = np.asarray(self._plan.sample_at(elapsed)["position_m"], dtype=np.float64)
            alpha = 1.0 - math.exp(-dt / self.lag_s)
            noise = self._rng.normal(0.0, self.noise_std_m, 3) if dt > 0 else np.zeros(3)
            self._actual += alpha * (desired - self._actual) + noise
            self._history.append(self._actual.tolist())
            if len(self._history) > 1200:
                self._history = self._history[-1200:]
            self._last_tick = timestamp
            if elapsed >= self._plan.duration_s:
                self.state = FlightState.HOVER
            return self._status_unlocked(elapsed, desired)

    def status(self) -> dict:
        with self._lock:
            elapsed = 0.0 if self._started_at is None else max(0.0, time.monotonic() - self._started_at)
            desired = self._actual if self._plan is None else np.asarray(self._plan.sample_at(elapsed)["position_m"])
            return self._status_unlocked(elapsed, desired)

    def _status_unlocked(self, elapsed: float, desired: np.ndarray) -> dict:
        error = desired - self._actual
        return {
            "mode": "simulation",
            "state": self.state.value,
            "running": self._plan is not None,
            "elapsed_s": round(float(elapsed), 4),
            "desired_position_m": desired.round(5).tolist(),
            "actual_position_m": self._actual.round(5).tolist(),
            "position_error_m": error.round(5).tolist(),
            "error_norm_m": round(float(np.linalg.norm(error)), 5),
            "actual_history_m": self._history[-500:],
            "plan": None if self._plan is None else self._plan.to_dict(max_points=360),
        }
