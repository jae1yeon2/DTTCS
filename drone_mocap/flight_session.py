from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from enum import Enum

import numpy as np

from .battery_policy import INFLIGHT_ABORT_BELOW_V
from .battery_voltage_filter import BatteryVoltageFilter
from .log_delivery import bounded_relative_delivery_lag


class FlightState(str, Enum):
    IDLE = "idle"
    CONNECTING = "connecting"
    CONFIGURED = "configured"
    POSE_READY = "pose_ready"
    ESTIMATOR_READY = "estimator_ready"
    TRANSPORT_READY = "transport_ready"
    TAKEOFF_COMMANDED = "takeoff_commanded"
    RISING = "rising"
    HOVER = "hover"
    LANDING = "landing"
    LANDED = "landed"
    ABORTING = "aborting"
    STOPPED = "stopped"


@dataclass(frozen=True)
class FlightThresholds:
    monitor_rate_hz: float = 50.0
    safety_trace_retention_s: float = 12.0
    safety_trace_extra_rate_hz: float = 0.0
    max_pose_age_s: float = 0.25
    transient_invalid_pose_hold_s: float = 0.0
    estimator_only_recovery_s: float = 0.0
    diagnostic_log_recovery_s: float = 0.75
    battery_log_recovery_s: float = 0.50
    velocity_observation_recovery_s: float = 0.0
    minimum_flight_cameras: int = 2
    maximum_horizontal_drift_m: float | None = 0.06
    performance_warning_m: float | None = None
    performance_recovery_m: float = 0.04
    maximum_horizontal_speed_mps: float | None = None
    disturbance_recovery_enabled: bool = False
    maximum_tilt_deg: float | None = None
    disturbance_tilt_ceiling_deg: float | None = None
    disturbance_tilt_recovery_s: float = 0.0
    reaction_time_s: float = 0.0
    maximum_height_m: float = 0.25
    minimum_battery_v: float = INFLIGHT_ABORT_BELOW_V
    ignore_host_battery_voltage_inflight: bool = False
    maximum_localization_gap_s: float = 0.25
    # An explicitly selected profile may allow one short, bounded BLE scheduling
    # pause while the independent pose, estimator and envelope checks continue.
    maximum_localization_recovery_age_s: float = 0.25
    maximum_estimator_age_s: float = 0.75
    maximum_estimator_velocity_mps: float = 1.0
    command_accept_timeout_s: float = 0.75
    rise_timeout_s: float = 1.0
    minimum_rise_m: float = 0.01
    successful_rise_min_m: float = 0.05
    successful_rise_max_m: float = 0.11
    landed_height_tolerance_m: float = 0.03


class MeasuredHoverWindow:
    """Count a hover only from distinct, continuous MoCap capture timestamps.

    Requires: post-takeoff local positions and capture monotonic timestamps.
    Produces: a measured hold duration and bounded position-error evidence.
    Must not require: BLE calls, commander output, or landing verification.
    """

    def __init__(self, *, target_z_m: float, required_s: float,
                 start_z_tolerance_m: float = 0.02,
                 hold_z_tolerance_m: float = 0.03,
                 horizontal_tolerance_m: float = 0.06,
                 max_sample_gap_s: float = 0.10):
        self.target_z_m = float(target_z_m)
        self.required_s = float(required_s)
        self.start_z_tolerance_m = float(start_z_tolerance_m)
        self.hold_z_tolerance_m = float(hold_z_tolerance_m)
        self.horizontal_tolerance_m = float(horizontal_tolerance_m)
        self.max_sample_gap_s = float(max_sample_gap_s)
        self.started_at: float | None = None
        self.last_capture_at: float | None = None
        self.sample_count = 0
        self.resets = 0
        self.max_horizontal_error_m = 0.0
        self.max_vertical_error_m = 0.0
        self._position_sum = np.zeros(3, dtype=float)
        self._horizontal_error_sq_sum = 0.0
        self._vertical_error_sq_sum = 0.0
        self.completed = False

    def observe(self, *, captured_at: float, local_position_m, allow_start: bool) -> bool:
        captured_at = float(captured_at)
        if self.last_capture_at is not None and captured_at <= self.last_capture_at:
            return self.completed  # Re-reading one pose cannot add hold time.
        position = np.asarray(local_position_m, dtype=float)
        horizontal_error = float(np.linalg.norm(position[:2]))
        vertical_error = abs(float(position[2]) - self.target_z_m)
        in_hold_band = (np.isfinite(position).all()
                        and horizontal_error <= self.horizontal_tolerance_m
                        and vertical_error <= self.hold_z_tolerance_m)
        if self.started_at is not None and (
                not in_hold_band or self.last_capture_at is None
                or captured_at - self.last_capture_at > self.max_sample_gap_s):
            self.started_at = None
            self.sample_count = 0
            self.max_horizontal_error_m = 0.0
            self.max_vertical_error_m = 0.0
            self._position_sum.fill(0.0)
            self._horizontal_error_sq_sum = 0.0
            self._vertical_error_sq_sum = 0.0
            self.completed = False
            self.resets += 1
        self.last_capture_at = captured_at
        if self.started_at is None:
            if not allow_start or not in_hold_band or vertical_error > self.start_z_tolerance_m:
                return False
            self.started_at = captured_at
        self.sample_count += 1
        self.max_horizontal_error_m = max(self.max_horizontal_error_m, horizontal_error)
        self.max_vertical_error_m = max(self.max_vertical_error_m, vertical_error)
        self._position_sum += position[:3]
        self._horizontal_error_sq_sum += horizontal_error * horizontal_error
        self._vertical_error_sq_sum += vertical_error * vertical_error
        self.completed = captured_at - self.started_at >= self.required_s
        return self.completed

    def evidence(self) -> dict:
        duration = (0.0 if self.started_at is None or self.last_capture_at is None
                    else max(0.0, self.last_capture_at - self.started_at))
        return {
            "completed": self.completed,
            "required_s": self.required_s,
            "measured_continuous_s": round(duration, 3),
            "sample_count": self.sample_count,
            "resets": self.resets,
            "target_z_m": self.target_z_m,
            "max_horizontal_error_m": round(self.max_horizontal_error_m, 4),
            "max_vertical_error_m": round(self.max_vertical_error_m, 4),
            "rms_horizontal_error_m": round(
                (self._horizontal_error_sq_sum / self.sample_count) ** 0.5, 4
            ) if self.sample_count else None,
            "rms_vertical_error_m": round(
                (self._vertical_error_sq_sum / self.sample_count) ** 0.5, 4
            ) if self.sample_count else None,
            "mean_local_position_m": (
                [round(float(x), 4) for x in self._position_sum / self.sample_count]
                if self.sample_count else None
            ),
            "capture_timestamps_used": True,
        }


class FlightSessionController:
    """Shared, cached-input first-lift state machine.

    It never performs a synchronous telemetry request. The safety loop reads
    cached link data first, then fetches the newest pose and evaluates both at
    one monotonic timestamp, avoiding the old stale-object false abort.
    """

    _ALLOWED = {
        FlightState.IDLE: {FlightState.CONNECTING, FlightState.ABORTING},
        FlightState.CONNECTING: {FlightState.CONFIGURED, FlightState.ABORTING},
        FlightState.CONFIGURED: {FlightState.POSE_READY, FlightState.ABORTING},
        FlightState.POSE_READY: {FlightState.ESTIMATOR_READY, FlightState.ABORTING},
        FlightState.ESTIMATOR_READY: {FlightState.TRANSPORT_READY, FlightState.ABORTING},
        FlightState.TRANSPORT_READY: {FlightState.TAKEOFF_COMMANDED, FlightState.ABORTING},
        FlightState.TAKEOFF_COMMANDED: {FlightState.RISING, FlightState.ABORTING},
        FlightState.RISING: {FlightState.HOVER, FlightState.LANDING, FlightState.ABORTING},
        FlightState.HOVER: {FlightState.LANDING, FlightState.ABORTING},
        FlightState.LANDING: {FlightState.LANDED, FlightState.ABORTING},
        FlightState.LANDED: {FlightState.STOPPED, FlightState.ABORTING},
        FlightState.ABORTING: {FlightState.STOPPED},
        FlightState.STOPPED: {FlightState.CONNECTING},
    }

    def __init__(self, link, receiver, *, flight_frame=None, origin_world=None,
                 thresholds: FlightThresholds | None = None):
        self.link = link
        self.receiver = receiver
        self.flight_frame = flight_frame
        self.origin_world = None if origin_world is None else np.asarray(origin_world, dtype=np.float64)
        self.thresholds = thresholds or FlightThresholds()
        self._battery_voltage_filter = BatteryVoltageFilter(threshold_v=self.thresholds.minimum_battery_v)
        self._battery_log_gap_since_s: float | None = None
        self._lock = threading.RLock()
        self.state = FlightState.IDLE
        self.state_changed_monotonic = time.monotonic()
        self.failure_code: str | None = None
        self.failure_details: dict = {}
        self.last_snapshot: dict | None = None
        self.command_evidence: dict = {}
        self.maximum_observed_rise_m = 0.0
        self._monitor_stop = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._monitor_armed = False
        self._monitor_last_started_s: float | None = None
        self._pose_motion = deque(maxlen=20)
        self.performance_events: list[dict] = []
        self._warning_active = False
        self._recovery_since_capture_s: float | None = None
        self._tracking_recovery_active = False
        self._diagnostic_log_gap_since_s: float | None = None
        self._velocity_gap_since_s: float | None = None
        self._tilt_since_s: float | None = None
        self._last_tilt_sample_s = float('-inf')
        self.target_xy_m = np.zeros(2, dtype=np.float64)
        # Other profiles retain their launch-centered boundary. World Missions
        # freezes this independent offset from the calibrated workspace center.
        self.horizontal_boundary_center_local_m = np.zeros(2, dtype=np.float64)
        # Enabled only after the flight log profile has passed its sustained
        # no-motor window. Preflight log blocks have different names/rates.
        self.flight_log_delivery_required = False
        # Keep the two seconds preceding an abort, including command-to-first-
        # readback. A phase-only CSV can have no rows when takeoff aborts early.
        # Keep the full bounded first-lift window, including rise, hover,
        # landing and the first abort. Two seconds lost the takeoff context.
        # The independent monitor is not the only writer: the flight/route
        # loop can add about 20 decisions/s. Reserve space for both so the
        # first takeoff samples survive a full bounded round trip.
        self._safety_trace = deque(maxlen=max(
            2, int((self.thresholds.monitor_rate_hz
                    + self.thresholds.safety_trace_extra_rate_hz)
                   * self.thresholds.safety_trace_retention_s)))

    def transition(self, state: FlightState | str) -> None:
        target = FlightState(state)
        with self._lock:
            if target == self.state:
                return
            if target not in self._ALLOWED[self.state]:
                raise RuntimeError(f"invalid flight state transition: {self.state.value} -> {target.value}")
            if target == FlightState.CONNECTING:
                self._battery_log_gap_since_s = None
                self._tilt_since_s = None
                self._last_tilt_sample_s = float('-inf')
            self.state = target
            self.state_changed_monotonic = time.monotonic()

    @staticmethod
    def _number(value):
        try:
            return None if value is None else float(value)
        except (TypeError, ValueError):
            return None

    def snapshot(self) -> dict:
        link_snapshot = self.link.telemetry_snapshot()
        pose_status = self.receiver.status()
        raw_pose = self.receiver.latest()
        now = time.monotonic()
        pose = raw_pose
        transient_pose_fallback = False
        if (self.thresholds.transient_invalid_pose_hold_s > 0
                and raw_pose is not None and not raw_pose.valid
                and hasattr(self.receiver, "latest_valid")):
            prior = self.receiver.latest_valid()
            if (prior is not None and prior.sequence < raw_pose.sequence
                    and prior.visible_cameras >= self.thresholds.minimum_flight_cameras
                    and 0 <= prior.age_s(now) <= min(
                        self.thresholds.transient_invalid_pose_hold_s,
                        self.thresholds.max_pose_age_s)):
                pose = prior
                transient_pose_fallback = True
        telemetry = dict(link_snapshot.get("telemetry") or {})
        battery = dict(link_snapshot.get("battery") or {})
        battery_source = battery.get('source')
        # Aggregation action only: predicates below read this completed verdict.
        # Legacy inputs without per-key provenance retain their fail-closed path.
        battery_filter = None
        if battery_source in {'pm.vbat','pm.vbatMV'}:
            raw_voltage = telemetry.get(battery_source)
            if battery_source == 'pm.vbatMV' and isinstance(raw_voltage,(int,float)):
                raw_voltage /= 1000.
            battery_filter = self._battery_voltage_filter.observe(
                voltage_v=raw_voltage,
                received_at=(link_snapshot.get('telemetry_key_timestamps') or {}).get(battery_source),
                firmware_ms=(link_snapshot.get('telemetry_key_firmware_timestamps_ms') or {}).get(battery_source),
                generation=link_snapshot.get('connection_generation'),now=now,fresh=battery.get('fresh') is True)
        local = None
        if (pose is not None and pose.valid and self.flight_frame is not None
                and self.origin_world is not None):
            local = self.flight_frame.position_local(pose.position_m, self.origin_world)
            self.maximum_observed_rise_m = max(self.maximum_observed_rise_m, float(local[2]))
            captured = float(pose.capture_monotonic_s)
            motion_window_s = min(0.50, max(0.30, self.thresholds.max_pose_age_s))
            with self._lock:
                if not self._pose_motion or captured > self._pose_motion[-1][0]:
                    self._pose_motion.append((captured, np.asarray(local[:2], dtype=np.float64)))
                cached_prior = next((item for item in reversed(self._pose_motion)
                                     if captured - item[0] >= 0.10), None)
            # R25_20260927_152345: all four cameras produced valid captures,
            # but a delayed monitor snapshot skipped one intermediate pose.
            # Prefer the receiver's actual capture history, independent of the
            # monitor cadence. The bounded cache remains for other receivers.
            reference = (self.receiver.motion_reference(
                captured, min_gap_s=0.10, max_gap_s=motion_window_s)
                if hasattr(self.receiver, "motion_reference") else None)
            if reference is not None:
                prior = (reference[0], np.asarray(self.flight_frame.position_local(
                    reference[1], self.origin_world)[:2], dtype=np.float64))
                velocity_source = "receiver_capture_history"
            else:
                prior = cached_prior
                velocity_source = "monitor_capture_cache"
            velocity_xy = (None if prior is None or not 0.10 <= captured - prior[0] <= motion_window_s else
                           (np.asarray(local[:2], dtype=np.float64) - prior[1]) /
                           (captured - prior[0]))
            velocity_reference_gap_s = None if velocity_xy is None else captured - prior[0]
        else:
            velocity_xy = None
            velocity_source = "unavailable"
            velocity_reference_gap_s = None
        if velocity_xy is None:
            velocity_source = "unavailable"
        status = self.link.status()
        scheduler = dict(status.get("link", {}).get("tx_scheduler", {}))
        estimator = (
            self.link.estimator_health(
                maximum_age_s=self.thresholds.maximum_estimator_age_s,
                require_variance=False,
            )
            if hasattr(self.link, "estimator_health") else {}
        )
        snapshot = {
            "monotonic_s": now,
            "link_state": link_snapshot.get("state"),
            "link_connected": status.get("connected"),
            "link_transport_connected": status.get("transport_connected"),
            "pose": pose,
            "raw_pose_valid": bool(raw_pose and raw_pose.valid),
            "raw_pose_sequence": None if raw_pose is None else getattr(raw_pose, "sequence", None),
            "last_valid_pose_age_s": (
                None if not hasattr(self.receiver, "latest_valid")
                or (last_valid := self.receiver.latest_valid()) is None
                else last_valid.age_s(now)
            ),
            "transient_pose_fallback": transient_pose_fallback,
            "pose_valid": bool(pose and pose.valid),
            "pose_age_s": None if pose is None else pose.age_s(now),
            "visible_cameras": 0 if pose is None else pose.visible_cameras,
            "pose_rate_hz": float(pose_status.get("recent_rate_hz", 0.0)),
            "pose_valid_ratio": float(pose_status.get("recent_valid_ratio", 0.0)),
            "local_position_m": local,
            "horizontal_velocity_mps": velocity_xy,
            "horizontal_velocity_source": velocity_source,
            "horizontal_velocity_reference_gap_s": velocity_reference_gap_s,
            "target_xy_m": self.target_xy_m.copy(),
            "horizontal_boundary_center_local_m": self.horizontal_boundary_center_local_m.copy(),
            "pose_capture_monotonic_s": None if pose is None else pose.capture_monotonic_s,
            "telemetry": telemetry,
            "telemetry_key_timestamps": dict(link_snapshot.get("telemetry_key_timestamps") or {}),
            "telemetry_key_firmware_timestamps_ms": dict(
                link_snapshot.get("telemetry_key_firmware_timestamps_ms") or {}
            ),
            "telemetry_key_event_ids": dict(link_snapshot.get("telemetry_key_event_ids") or {}),
            "connection_generation": link_snapshot.get("connection_generation"),
            "battery": dict(link_snapshot.get("battery") or {}),
            "battery_voltage_filter": battery_filter,
            "telemetry_age_s": link_snapshot.get("telemetry_age_s"),
            "tx_scheduler": scheduler,
            "estimator": estimator,
            "flight_log_delivery": (
                self.link.flight_log_delivery_health(now_s=now)
                if self.flight_log_delivery_required
                and hasattr(self.link, "flight_log_delivery_health") else None
            ),
        }
        with self._lock:
            self.last_snapshot = snapshot
        return snapshot

    def inflight_failures(self, snapshot: dict | None = None) -> list[str]:
        value = snapshot or self.snapshot()
        limits = self.thresholds
        reasons = []
        if (value.get("link_state") not in {"connected", "ready"}
                or value.get("link_connected") is not True
                or value.get("link_transport_connected") is not True):
            reasons.append("ble_link_unavailable")
        if not value["pose_valid"]:
            reasons.append("pose_invalid")
        if value["pose_age_s"] is None or value["pose_age_s"] > limits.max_pose_age_s:
            reasons.append("pose_stale")
        if value["visible_cameras"] < limits.minimum_flight_cameras:
            reasons.append("insufficient_cameras")
        local = value.get("local_position_m")
        if local is not None:
            boundary_center = np.asarray(value.get("horizontal_boundary_center_local_m",
                                                   self.horizontal_boundary_center_local_m), dtype=float)
            if boundary_center.shape != (2,) or not np.isfinite(boundary_center).all():
                reasons.append("horizontal_boundary_invalid")
                boundary_center = np.zeros(2)
            boundary_position = np.asarray(local[:2]) - boundary_center
            radius = float(np.linalg.norm(boundary_position))
            if (limits.maximum_horizontal_drift_m is not None
                    and radius > limits.maximum_horizontal_drift_m):
                reasons.append("horizontal_drift")
            if float(local[2]) > limits.maximum_height_m:
                reasons.append("height_limit")
            if limits.performance_warning_m is not None:
                velocity_xy = value.get("horizontal_velocity_mps")
                if velocity_xy is None or not np.all(np.isfinite(velocity_xy)):
                    reasons.append("horizontal_velocity_unavailable")
                else:
                    speed = float(np.linalg.norm(velocity_xy))
                    if (limits.maximum_horizontal_speed_mps is not None
                            and speed > limits.maximum_horizontal_speed_mps):
                        reasons.append("horizontal_speed_limit")
                    outward = (0.0 if radius < 1e-6 else
                               max(0.0, float(np.dot(boundary_position, velocity_xy) / radius)))
                    # During a bounded camera dropout, account for the age of
                    # the last real capture as well as landing reaction time.
                    # This never refreshes that capture or hides a hard drift.
                    projection_s = max(limits.reaction_time_s,
                                       float(value.get("pose_age_s") or 0.0))
                    if (limits.maximum_horizontal_drift_m is not None
                            and radius + outward * projection_s >= limits.maximum_horizontal_drift_m):
                        reasons.append("predicted_horizontal_boundary")
        elif limits.performance_warning_m is not None:
            reasons.append("flight_position_unavailable")
        # Inspect both axes: a moderate roll must never hide a severe pitch.
        if limits.performance_warning_m is not None:
            telemetry = value.get("telemetry") or {}
            times = value.get("telemetry_key_timestamps") or {}
            peak = 0.0
            for name in ("stabilizer.roll", "stabilizer.pitch"):
                measured = self._number(telemetry.get(name))
                stamp = times.get(name)
                if (stamp is None or not 0 <= value["monotonic_s"] - stamp <= 0.85
                        or measured is None or not np.isfinite(measured)):
                    if "attitude_log_unavailable" not in reasons:
                        reasons.append("attitude_log_unavailable")
                else:
                    peak = max(peak, abs(measured))
            value['measured_tilt_deg'] = peak if 'attitude_log_unavailable' not in reasons else None
            if limits.maximum_tilt_deg is not None and peak > limits.maximum_tilt_deg:
                reasons.append("attitude_limit")
        battery = value["battery"]
        voltage = self._number(battery.get("voltage_v"))
        # The bounded first-lift diagnosis may ignore the host's voltage
        # threshold after authorization. It must still have fresh power data
        # and abort on a firmware-reported unsafe power state.
        if not battery.get("fresh") or voltage is None or not np.isfinite(voltage) or voltage <= 0:
            reasons.append("battery_telemetry_unavailable")
        elif battery.get("firmware_state") in {"SHUTDOWN", "CHARGING", "CHARGED", "UNKNOWN"}:
            reasons.append("battery_boundary")
        elif (limits.ignore_host_battery_voltage_inflight
              and battery.get("firmware_state") not in {"BATTERY", "LOW_POWER"}):
            reasons.append("battery_boundary")
        elif value.get('battery_voltage_filter') is not None:
            filtered = value['battery_voltage_filter']
            if not filtered.get('valid'):
                reasons.append('battery_telemetry_unavailable')
            elif filtered.get('confirmed_low'):
                reasons.append("battery_boundary")
        elif voltage <= limits.minimum_battery_v:
            # Older inputs lacking sample provenance cannot claim filtering.
            reasons.append("battery_boundary")
        scheduler = value.get("tx_scheduler") or {}
        delivery = value.get("flight_log_delivery")
        if (self.flight_log_delivery_required
                and not bounded_relative_delivery_lag(
                    delivery, limit_s=limits.maximum_estimator_age_s)):
            reasons.append("firmware_log_delivery_unhealthy")
        # The rolling five-second maximum is historical: it stays high even
        # after fresh writes resume. Use the age of the last completed GATT
        # write so an actual sustained outage fails, not a recovered gap.
        completion_age = self._number(scheduler.get("last_localization_completion_age_s"))
        if completion_age is None or not np.isfinite(completion_age) or completion_age < 0:
            reasons.append("localization_unavailable")
        elif completion_age > limits.maximum_localization_recovery_age_s:
            reasons.append("localization_gap")
        if int(scheduler.get("errors", 0) or 0) > 0:
            reasons.append("ble_tx_error")
        estimator = value.get("estimator") or {}
        if not estimator:
            reasons.append("kalman_state_unavailable")
        else:
            if not estimator.get("fresh") or not estimator.get("finite"):
                reasons.append("kalman_state_stale_or_invalid")
            if int(estimator.get("out_of_bounds_since_reset_pulse", 0) or 0) > 0:
                reasons.append("kalman_out_of_bounds_reset")
            velocity = self._number(estimator.get("max_abs_velocity_mps"))
            if velocity is not None and velocity > limits.maximum_estimator_velocity_mps:
                reasons.append("kalman_velocity_boundary")
        # In the explicit world-mission disturbance trial, the existing
        # onboard position controller keeps its original planner target.
        # A push speed is an observation, not loss of a control input. Do not
        # suppress any coincident pose, estimator, attitude, power or link fault.
        disturbance = bool(
            limits.disturbance_recovery_enabled and reasons
            and set(reasons) <= {'horizontal_speed_limit', 'predicted_horizontal_boundary'}
            and value.get('pose_valid') is True
            and value.get('raw_pose_valid', True) is True
            and not value.get('transient_pose_fallback')
            and value.get('pose_age_s') is not None
            and 0 <= value['pose_age_s'] <= limits.max_pose_age_s
            and estimator.get('fresh') is True and estimator.get('finite') is True
        )
        value['disturbance_warning_reasons'] = list(reasons) if disturbance else []
        if disturbance:
            return []
        return reasons

    def _world_tilt_window(self, snapshot: dict) -> bool:
        """Time one continuous excursion using the paired onboard attitude sample."""
        limits = self.thresholds
        tilt = snapshot.get('measured_tilt_deg')
        if (not limits.disturbance_recovery_enabled or limits.disturbance_tilt_recovery_s <= 0
                or self.state not in {FlightState.RISING, FlightState.HOVER}
                or tilt is None or limits.maximum_tilt_deg is None
                or limits.disturbance_tilt_ceiling_deg is None):
            return False
        times = snapshot['telemetry_key_timestamps']
        stamp = min(times['stabilizer.roll'], times['stabilizer.pitch'])
        with self._lock:
            if stamp > self._last_tilt_sample_s:
                self._last_tilt_sample_s = stamp
                if tilt <= limits.maximum_tilt_deg:
                    self._tilt_since_s = None
                elif self._tilt_since_s is None:
                    self._tilt_since_s = stamp
            if self._tilt_since_s is None:
                # The monitor and route loop can finish snapshots out of order.
                # A newer in-band sample has already closed this excursion.
                return (stamp < self._last_tilt_sample_s
                        and limits.maximum_tilt_deg < tilt <= limits.disturbance_tilt_ceiling_deg)
            elapsed = snapshot['monotonic_s'] - self._tilt_since_s
            snapshot['tilt_excursion_s'] = elapsed
            return (limits.maximum_tilt_deg < tilt <= limits.disturbance_tilt_ceiling_deg
                    and 0 <= elapsed < limits.disturbance_tilt_recovery_s)

    def check_inflight(self, snapshot: dict, *, source: str) -> list[str]:
        """Record and classify the cached inputs of a flight safety decision.

        Requires: capture ages, raw/fallback pose provenance, current link and
        onboard state already read by snapshot(). Produces: a recorded verdict
        or bounded recovery of the existing planner command. Must not require:
        a new camera solve, localization write, connection or flight command.
        """
        failures = self.inflight_failures(snapshot)
        # A rejected camera solve is not a measured position. During one
        # bounded gap, keep the already-active firmware target only when the
        # independent onboard estimate and link are still fresh. Never send a
        # stale camera position or dispatch a new waypoint from this state.
        observation_reasons = {
            "pose_invalid", "pose_stale", "insufficient_cameras",
            "flight_position_unavailable", "horizontal_velocity_unavailable",
            "localization_gap",
        }
        diagnostic_reasons = {"attitude_log_unavailable", "firmware_log_delivery_unhealthy"}
        motion_reasons = ({"horizontal_speed_limit", "predicted_horizontal_boundary"}
                          if self.thresholds.disturbance_recovery_enabled else set())
        inside_tilt_window = self._world_tilt_window(snapshot)
        if (inside_tilt_window and 'attitude_limit' in failures
                and set(failures) <= (motion_reasons | {'attitude_limit'})
                and snapshot.get('raw_pose_valid') is True
                and not snapshot.get('transient_pose_fallback')
                and snapshot.get('local_position_m') is not None
                and np.isfinite(snapshot['local_position_m']).all()):
            snapshot['disturbance_warning_reasons'] = list(failures)
            failures = []
        recoverable_reasons = observation_reasons | diagnostic_reasons | motion_reasons
        estimator = snapshot.get("estimator") or {}
        position_value = estimator.get("position_m")
        estimate = np.asarray(() if position_value is None else position_value, dtype=float)
        estimate_height_ok = bool(
            estimate.shape == (3,) and np.isfinite(estimate).all()
            and -self.thresholds.landed_height_tolerance_m <= estimate[2]
            <= self.thresholds.maximum_height_m
        )
        last_valid_age = self._number(snapshot.get("last_valid_pose_age_s"))
        tracking_recovery_active = bool(
            self.thresholds.estimator_only_recovery_s > 0
            # SQ4_20260930_223945: snapshot() selected the last valid capture
            # (age 0.432 s) while the new solve was invalid. Its pose_valid=True
            # previously hid the tracking gap from this recovery predicate,
            # so localization age 0.659 s aborted before the existing 0.75 s
            # recovery expired. Fallback provenance must survive selection.
            and (snapshot.get("raw_pose_valid") is False
                 or snapshot.get("transient_pose_fallback") is True
                 or not snapshot.get("pose_valid") or "pose_stale" in failures)
            and failures and set(failures) <= recoverable_reasons
            and last_valid_age is not None
            and 0 <= last_valid_age <= self.thresholds.estimator_only_recovery_s
            and estimator.get("fresh") is True and estimator.get("finite") is True
            and estimate_height_ok
            and snapshot.get("link_connected") is True
            and snapshot.get("link_transport_connected") is True
        )
        # A paired diagnostic log is evidence about the controller, not its
        # control input. One late callback can be observed for a bounded time
        # if live pose, onboard estimate and BLE are independently healthy.
        diagnostic_candidate = bool(
            set(failures) & diagnostic_reasons
            and set(failures) <= recoverable_reasons
            and (tracking_recovery_active or (
                snapshot.get("pose_valid") is True
                and snapshot.get("pose_age_s") is not None
                and 0 <= snapshot["pose_age_s"] <= self.thresholds.max_pose_age_s))
            and estimator.get("fresh") is True and estimator.get("finite") is True
            and snapshot.get("link_connected") is True
            and snapshot.get("link_transport_connected") is True
        )
        with self._lock:
            if diagnostic_candidate:
                if self._diagnostic_log_gap_since_s is None:
                    self._diagnostic_log_gap_since_s = snapshot["monotonic_s"]
                diagnostic_elapsed = snapshot["monotonic_s"] - self._diagnostic_log_gap_since_s
            else:
                self._diagnostic_log_gap_since_s = None
                diagnostic_elapsed = None
        diagnostic_recovery_active = bool(
            diagnostic_candidate and diagnostic_elapsed is not None
            and 0 <= diagnostic_elapsed <= self.thresholds.diagnostic_log_recovery_s
        )
        # A fresh solve after an optical gap has no >=100ms derivative yet.
        # Requires independent fresh EKF/link and fresh real pose. Produces a
        # bounded observation grace, never a fabricated velocity or pose write.
        velocity_candidate = bool(
            'horizontal_velocity_unavailable' in failures
            and set(failures) <= ({'horizontal_velocity_unavailable'} | diagnostic_reasons | motion_reasons)
            and snapshot.get('raw_pose_valid') is True
            and not snapshot.get('transient_pose_fallback')
            and snapshot.get('pose_valid') is True
            and snapshot.get('pose_age_s') is not None
            and 0 <= snapshot['pose_age_s'] <= .25
            and estimator.get('fresh') is True and estimator.get('finite') is True
            and snapshot.get('link_connected') is True
            and snapshot.get('link_transport_connected') is True
        )
        with self._lock:
            if velocity_candidate:
                if self._velocity_gap_since_s is None:
                    self._velocity_gap_since_s = snapshot['monotonic_s']
                velocity_elapsed = snapshot['monotonic_s'] - self._velocity_gap_since_s
            else:
                # Intermittent invalid frames cannot renew the grace forever.
                # Only an actually observed derivative clears this timer.
                if 'horizontal_velocity_unavailable' not in failures:
                    self._velocity_gap_since_s = None
                velocity_elapsed = None
        velocity_recovery_active = bool(
            velocity_candidate and self.thresholds.velocity_observation_recovery_s > 0
            and velocity_elapsed is not None
            and 0 <= velocity_elapsed <= self.thresholds.velocity_observation_recovery_s)
        # Only an isolated observation gap gets airtime. Preflight, a real
        # voltage boundary, and coincident safety faults keep their own verdicts.
        battery_gap = 'battery_telemetry_unavailable' in failures
        with self._lock:
            airborne = self.state in {FlightState.TAKEOFF_COMMANDED, FlightState.RISING,
                                      FlightState.HOVER, FlightState.LANDING}
            if not battery_gap:
                self._battery_log_gap_since_s = None
            elif airborne and self._battery_log_gap_since_s is None:
                self._battery_log_gap_since_s = snapshot['monotonic_s']
            battery_elapsed = (None if self._battery_log_gap_since_s is None else
                               snapshot['monotonic_s'] - self._battery_log_gap_since_s)
        battery_recovery_active = bool(
            airborne and failures == ['battery_telemetry_unavailable']
            and snapshot.get('raw_pose_valid') is True
            and not snapshot.get('transient_pose_fallback')
            and snapshot.get('pose_valid') is True
            and snapshot.get('local_position_m') is not None
            and estimate_height_ok
            and self.thresholds.battery_log_recovery_s > 0
            and battery_elapsed is not None
            and 0 <= battery_elapsed < self.thresholds.battery_log_recovery_s)
        disturbance_recovery_active = bool(snapshot.get('disturbance_warning_reasons') and not failures)
        # Simultaneous soft faults need each applicable budget, not a larger
        # single timeout. Cover only individually supported reasons; an expired
        # budget or any hard fault remains uncovered and must end recovery.
        uncovered = set(failures)
        if tracking_recovery_active:
            uncovered -= observation_reasons
        if diagnostic_recovery_active:
            uncovered -= diagnostic_reasons
        if velocity_recovery_active:
            uncovered.discard('horizontal_velocity_unavailable')
        if battery_recovery_active:
            uncovered.discard('battery_telemetry_unavailable')
        if motion_reasons and (tracking_recovery_active or diagnostic_recovery_active or velocity_recovery_active):
            uncovered -= motion_reasons
        recovery_active = bool(failures and not uncovered) or disturbance_recovery_active
        snapshot['recovery_pending_reasons'] = sorted(uncovered)
        snapshot['recovery_suppressed_reasons'] = list(failures) if recovery_active else []
        snapshot["recovery_active"] = recovery_active
        snapshot["recovery_reason"] = (
            "tracking_or_localization" if tracking_recovery_active else
            "diagnostic_log" if diagnostic_recovery_active else
            "velocity_observation" if velocity_recovery_active else
            "battery_telemetry" if battery_recovery_active else
            "external_disturbance_keep_position_feedback" if disturbance_recovery_active else None
        )
        if not recovery_active:
            snapshot['recovery_reason'] = None
        telemetry = snapshot.get("telemetry") or {}
        estimator = snapshot.get("estimator") or {}
        local = snapshot.get("local_position_m")
        # Diagnostic only: preserve each received value with the clocks and
        # callback event that produced it. This does not alter any safety gate.
        observed_names = (
            "locSrv.x", "locSrv.y", "locSrv.z", "locSrvZ.tick",
            "kalman.stateX", "kalman.stateY", "kalman.stateZ",
            "kalman.statePX", "kalman.statePY", "kalman.statePZ",
            "ctrltarget.x", "ctrltarget.y", "ctrltarget.z",
            "controller.roll", "controller.pitch", "controller.yaw",
            "stabilizer.roll", "stabilizer.pitch", "stabilizer.yaw", "gyro.z",
            "motor.m1", "motor.m2", "motor.m3", "motor.m4", "sys.isFlying",
        )
        host_times = snapshot.get("telemetry_key_timestamps") or {}
        firmware_times = snapshot.get("telemetry_key_firmware_timestamps_ms") or {}
        event_ids = snapshot.get("telemetry_key_event_ids") or {}
        completion_age = self._number((snapshot.get("tx_scheduler") or {}).get(
            "last_localization_completion_age_s"))
        measurements = {}
        for name in observed_names:
            received_at = host_times.get(name)
            age = None if received_at is None else max(0.0, float(snapshot["monotonic_s"]) - float(received_at))
            maximum_age = (self.thresholds.maximum_estimator_age_s if name.startswith("kalman.")
                           else 1.25 if name.startswith(("locSrv", "ctrltarget.x", "ctrltarget.y", "stabilizer."))
                           else 0.75)
            measurements[name] = {
                "value": telemetry.get(name) if received_at is not None else None,
                "host_receive_monotonic_s": received_at,
                "firmware_timestamp_ms_raw24": firmware_times.get(name),
                "event_id": event_ids.get(name),
                "connection_generation": snapshot.get("connection_generation"),
                "age_s": age,
                "status": "missing" if received_at is None else "stale" if age > maximum_age else "received",
                "firmware_clock_status": "received" if name in firmware_times else "missing",
            }
        trace = {
            "monotonic_s": snapshot.get("monotonic_s"),
            "source": source,
            "state": self.state.value,
            "link_state": snapshot.get("link_state"),
            "link_connected": snapshot.get("link_connected"),
            "link_transport_connected": snapshot.get("link_transport_connected"),
            "reasons": list(failures),
            "disturbance_warning_reasons": list(snapshot.get('disturbance_warning_reasons') or []),
            "tilt_excursion_s": snapshot.get('tilt_excursion_s'),
            "recovery_pending_reasons": list(snapshot['recovery_pending_reasons']),
            "recovery_suppressed_reasons": list(snapshot['recovery_suppressed_reasons']),
            "disposition": "recovering" if recovery_active else "abort" if failures else "nominal",
            "recovery_reason": snapshot["recovery_reason"],
            "last_valid_pose_age_s": last_valid_age,
            "pose_valid": snapshot.get("pose_valid"),
            "raw_pose_valid": snapshot.get("raw_pose_valid"),
            "raw_pose_sequence": snapshot.get("raw_pose_sequence"),
            "transient_pose_fallback": snapshot.get("transient_pose_fallback"),
            "pose_age_s": snapshot.get("pose_age_s"),
            "visible_cameras": snapshot.get("visible_cameras"),
            "local_position_m": None if local is None else [float(x) for x in local],
            "target_xy_m": [float(x) for x in snapshot.get("target_xy_m", self.target_xy_m)],
            "horizontal_boundary_center_local_m": [float(x) for x in snapshot.get(
                "horizontal_boundary_center_local_m", self.horizontal_boundary_center_local_m)],
            "horizontal_velocity_mps": None if snapshot.get("horizontal_velocity_mps") is None
            else [float(x) for x in snapshot["horizontal_velocity_mps"]],
            "horizontal_velocity_source": snapshot.get("horizontal_velocity_source"),
            "horizontal_velocity_reference_gap_s": snapshot.get("horizontal_velocity_reference_gap_s"),
            "monitor_start_gap_s": snapshot.get("monitor_start_gap_s"),
            "monitor_snapshot_elapsed_s": snapshot.get("monitor_snapshot_elapsed_s"),
            "pose_capture_monotonic_s": snapshot.get("pose_capture_monotonic_s"),
            "battery": dict(snapshot.get("battery") or {}),
            "battery_voltage_filter": snapshot.get("battery_voltage_filter"),
            "battery_log_gap_s": battery_elapsed,
            "telemetry_age_s": snapshot.get("telemetry_age_s"),
            "readback_key_timestamps": {
                name: (snapshot.get("telemetry_key_timestamps") or {}).get(name)
                for name in ("sys.isFlying", "ctrltarget.z", "motor.m1", "motor.m2", "motor.m3", "motor.m4")
            },
            "readback_key_ages_s": {
                name: None if (snapshot.get("telemetry_key_timestamps") or {}).get(name) is None
                else max(0.0, float(snapshot["monotonic_s"]) - float(snapshot["telemetry_key_timestamps"][name]))
                for name in ("sys.isFlying", "ctrltarget.z", "controller.roll", "controller.pitch",
                             "motor.m1", "motor.m2", "motor.m3", "motor.m4")
            },
            "readback_firmware_timestamps_ms": {
                name: (snapshot.get("telemetry_key_firmware_timestamps_ms") or {}).get(name)
                for name in ("sys.isFlying", "ctrltarget.z", "controller.roll", "controller.pitch",
                             "motor.m1", "motor.m2", "motor.m3", "motor.m4")
            },
            "localization_rx": {
                "xyz_m": [telemetry.get(name) for name in ("locSrv.x", "locSrv.y", "locSrv.z")],
                "tick": telemetry.get("locSrvZ.tick"),
                "host_key_timestamps": {
                    name: (snapshot.get("telemetry_key_timestamps") or {}).get(name)
                    for name in ("locSrv.x", "locSrv.y", "locSrv.z", "locSrvZ.tick")
                },
                "firmware_key_timestamps_ms": {
                    name: (snapshot.get("telemetry_key_firmware_timestamps_ms") or {}).get(name)
                    for name in ("locSrv.x", "locSrv.y", "locSrv.z", "locSrvZ.tick")
                },
            },
            "estimator_fresh": estimator.get("fresh"),
            "estimator_finite": estimator.get("finite"),
            "estimator_age_s": dict(estimator.get("age_s") or {}),
            "estimator_fresh_limit_s": estimator.get("maximum_age_s"),
            "estimator_position_m": estimator.get("position_m"),
            "estimator_velocity_mps": estimator.get("velocity_mps"),
            "estimator_out_of_bounds_since_reset_pulse": estimator.get("out_of_bounds_since_reset_pulse"),
            "sys_is_flying": telemetry.get("sys.isFlying"),
            "ctrltarget_z": telemetry.get("ctrltarget.z"),
            "lateral_control": {
                "target_x_m": telemetry.get("ctrltarget.x"),
                "target_y_m": telemetry.get("ctrltarget.y"),
                "desired_roll_deg": telemetry.get("controller.roll"),
                "desired_pitch_deg": telemetry.get("controller.pitch"),
                "desired_yaw_deg": telemetry.get("controller.yaw"),
                "estimated_roll_deg": telemetry.get("stabilizer.roll"),
                "estimated_pitch_deg": telemetry.get("stabilizer.pitch"),
                "estimated_yaw_deg": telemetry.get("stabilizer.yaw"),
                "gyro_z_deg_s": telemetry.get("gyro.z"),
                "key_timestamps": {
                    name: (snapshot.get("telemetry_key_timestamps") or {}).get(name)
                    for name in ("ctrltarget.x", "ctrltarget.y",
                                 "controller.roll", "controller.pitch", "controller.yaw",
                                 "stabilizer.roll", "stabilizer.pitch", "stabilizer.yaw", "gyro.z")
                },
            },
            "motors": [telemetry.get(f"motor.m{index}") for index in range(1, 5)],
            "measurements": measurements,
            "tx_scheduler": dict(snapshot.get("tx_scheduler") or {}),
            "localization_recovery": {
                "active": (
                    completion_age is not None and np.isfinite(completion_age)
                    and self.thresholds.maximum_localization_gap_s
                    < completion_age
                    <= self.thresholds.maximum_localization_recovery_age_s
                ),
                "nominal_gap_s": self.thresholds.maximum_localization_gap_s,
                "hard_completion_age_s": self.thresholds.maximum_localization_recovery_age_s,
            },
            "flight_log_delivery": snapshot.get("flight_log_delivery"),
            "diagnostic_log_warning": (
                list((snapshot.get("flight_log_delivery") or {}).get("blockers") or [])
                if self.flight_log_delivery_required
                and not (snapshot.get("flight_log_delivery") or {}).get("ready")
                and bounded_relative_delivery_lag(
                    snapshot.get("flight_log_delivery"),
                    limit_s=self.thresholds.maximum_estimator_age_s)
                else []
            ),
        }
        with self._lock:
            self._safety_trace.append(trace)
            if (self.thresholds.performance_warning_m is not None and local is not None
                    and snapshot.get("pose_valid") and not failures):
                target = np.asarray(trace["target_xy_m"], dtype=np.float64)
                error = float(np.linalg.norm(np.asarray(local[:2]) - target))
                captured = snapshot.get("pose_capture_monotonic_s")
                if error >= self.thresholds.performance_warning_m and not self._warning_active:
                    self._warning_active = True
                    self._recovery_since_capture_s = None
                    self.performance_events.append({"event": "warning_enter", "monotonic_s": trace["monotonic_s"],
                                                    "capture_monotonic_s": captured, "target_error_m": error,
                                                    "origin_distance_m": float(np.linalg.norm(local[:2]))})
                elif self._warning_active and error <= self.thresholds.performance_recovery_m:
                    if self._recovery_since_capture_s is None:
                        self._recovery_since_capture_s = captured
                    elif captured is not None and captured - self._recovery_since_capture_s >= 0.5:
                        self._warning_active = False
                        self._recovery_since_capture_s = None
                        self.performance_events.append({"event": "recovered", "monotonic_s": trace["monotonic_s"],
                                                        "capture_monotonic_s": captured,
                                                        "target_error_m": error})
                elif error > self.thresholds.performance_recovery_m:
                    self._recovery_since_capture_s = None
        if recovery_active != self._tracking_recovery_active:
            self.performance_events.append({
                "event": ("tracking_recovery_enter" if recovery_active else
                          "tracking_recovery_timeout" if failures else "tracking_recovery_exit"),
                "monotonic_s": snapshot.get("monotonic_s"),
                "last_valid_pose_age_s": last_valid_age,
            })
            self._tracking_recovery_active = recovery_active
        if failures and not recovery_active:
            self.fail("inflight_safety", dict(trace))
        return [] if recovery_active else failures

    @staticmethod
    def _motor_active(telemetry: dict) -> bool:
        motors = [telemetry.get(f"motor.m{index}") for index in range(1, 5)]
        numeric = [FlightSessionController._number(value) for value in motors]
        return any(value is not None and value > 0 for value in numeric)

    def wait_for_takeoff_acceptance(self, *, target_z_m: float,
                                    firmware_response: dict | None = None) -> dict:
        started = time.monotonic()
        # On 2024.10 the high-level response confirms that the planner accepted
        # the command. ctrltarget.z then follows a seventh-order takeoff ramp;
        # requiring it to equal the final height inside 750 ms incorrectly
        # rejects a real lift. Keep motor and MoCap rise as separate evidence.
        firmware_accepted = bool(
            firmware_response is not None
            and firmware_response.get("response_received") is True
            and firmware_response.get("result_code") == 0
            and firmware_response.get("accepted") is True
        )
        accepted = firmware_accepted
        firmware_rejected = bool(
            firmware_response is not None
            and firmware_response.get("response_received") is True
            and firmware_response.get("result_code") not in {None, 0}
        )
        readback_accepted = False
        motor_seen = False
        motor_sample_seen = False
        rise_seen = False
        period = 1.0 / self.thresholds.monitor_rate_hz
        while time.monotonic() - started <= self.thresholds.rise_timeout_s:
            if self.failure_code is not None:
                raise RuntimeError(self.failure_code)
            snapshot = self.snapshot()
            failures = self.check_inflight(snapshot, source="takeoff_acceptance")
            if failures:
                raise RuntimeError("in-flight safety boundary: " + ", ".join(failures))
            telemetry = snapshot["telemetry"]
            key_timestamps = snapshot.get("telemetry_key_timestamps") or {}
            target = self._number(telemetry.get("ctrltarget.z"))
            is_flying = self._number(telemetry.get("sys.isFlying"))
            target_new = (key_timestamps.get("ctrltarget.z") or 0.0) >= started
            flying_new = (key_timestamps.get("sys.isFlying") or 0.0) >= started
            if (target_new and target is not None and abs(target - target_z_m) <= 0.04) or (flying_new and is_flying == 1):
                readback_accepted = True
                accepted = True
            motor_seen = motor_seen or any(
                (key_timestamps.get(f"motor.m{index}") or 0.0) >= started
                and (self._number(telemetry.get(f"motor.m{index}")) or 0.0) > 0
                for index in range(1, 5)
            )
            motor_sample_seen = motor_sample_seen or all(
                (key_timestamps.get(f"motor.m{index}") or 0.0) >= started
                for index in range(1, 5)
            )
            local = snapshot.get("local_position_m")
            rise_seen = rise_seen or bool(local is not None and float(local[2]) >= self.thresholds.minimum_rise_m)
            elapsed = time.monotonic() - started
            # The short response window expiring means "unknown", not
            # "firmware rejected" or "no thrust". Continue to the bounded
            # observation deadline while the independent safety monitor runs.
            if firmware_rejected:
                break
            if accepted and motor_seen and rise_seen:
                evidence = {
                    "accepted": True,
                    "firmware_accepted": firmware_accepted,
                    "readback_accepted": readback_accepted,
                    "motor_seen": True,
                    "motor_sample_seen": motor_sample_seen,
                    "rise_seen": True,
                    "elapsed_s": round(elapsed, 3),
                    "target_z_m": target,
                    "sys_is_flying": is_flying,
                }
                self.command_evidence = evidence
                self.transition(FlightState.RISING)
                return evidence
            time.sleep(period)
        evidence = {
            "accepted": accepted,
            "firmware_accepted": firmware_accepted,
            "firmware_rejected": firmware_rejected,
            "firmware_response_state": (
                "explicitly_rejected" if firmware_rejected else
                "accepted_in_initial_wait" if firmware_accepted else
                "unconfirmed_at_deadline"
            ),
            "readback_accepted": readback_accepted,
            "motor_seen": motor_seen,
            "motor_sample_seen": motor_sample_seen,
            "rise_seen": rise_seen,
            "elapsed_s": round(time.monotonic() - started, 3),
            "initial_response_deadline_s": self.thresholds.command_accept_timeout_s,
            "total_observation_deadline_s": self.thresholds.rise_timeout_s,
            "subclassification": (
                "firmware_explicit_rejection" if firmware_rejected else
                "rise_observed_motor_unobserved_response_unconfirmed"
                if rise_seen and not motor_sample_seen and not accepted else
                "response_unconfirmed" if not accepted else
                "motor_output_not_observed" if not motor_seen else
                "optical_rise_not_observed"
            ),
        }
        self.command_evidence = evidence
        failure_code = (
            "takeoff_rise_not_observed"
            if accepted and motor_seen and not rise_seen and not firmware_rejected
            else "command_not_accepted_or_no_thrust"
        )
        self.fail(failure_code, evidence)
        raise RuntimeError(failure_code)

    def start_monitor(self) -> None:
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return
        self._monitor_stop.clear()
        self._monitor_last_started_s = None
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, name="first-lift-safety", daemon=True
        )
        self._monitor_armed = True
        self._monitor_thread.start()

    def _monitor_loop(self) -> None:
        period = 1.0 / self.thresholds.monitor_rate_hz
        next_at = time.monotonic()
        active = {
            # Start the safety sampler before the takeoff packet is sent.  It
            # must not lose the command-to-first-readback interval again.
            FlightState.TRANSPORT_READY,
            FlightState.TAKEOFF_COMMANDED,
            FlightState.RISING,
            FlightState.HOVER,
            FlightState.LANDING,
            # Keep recording current hazards after the first failure while
            # the caller completes or escalates its controlled descent.
            FlightState.ABORTING,
        }
        while not self._monitor_stop.is_set():
            loop_started = time.monotonic()
            monitor_gap = (None if self._monitor_last_started_s is None else
                           loop_started - self._monitor_last_started_s)
            self._monitor_last_started_s = loop_started
            with self._lock:
                state = self.state
            if state in active:
                try:
                    snapshot = self.snapshot()
                    snapshot["monitor_start_gap_s"] = monitor_gap
                    snapshot["monitor_snapshot_elapsed_s"] = time.monotonic() - loop_started
                    failures = self.check_inflight(snapshot, source="safety_monitor")
                except Exception as exc:
                    self.fail("safety_monitor_error", {"message": f"{type(exc).__name__}: {exc}"})
            next_at += period
            self._monitor_stop.wait(max(0.0, next_at - time.monotonic()))

    def stop_monitor(self) -> None:
        self._monitor_stop.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=1.0)
        self._monitor_thread = None
        self._monitor_armed = False

    def verify_landed(self, *, post_stop_readback: dict | None = None) -> dict:
        snapshot = self.snapshot()
        local = snapshot.get("local_position_m")
        telemetry = snapshot["telemetry"]
        height_ok = bool(local is not None and abs(float(local[2])) <= self.thresholds.landed_height_tolerance_m)
        is_flying = self._number(telemetry.get("sys.isFlying"))
        motors_off = all(self._number(telemetry.get(f"motor.m{index}")) == 0.0 for index in range(1, 5))
        fresh_stop = bool((post_stop_readback or {}).get("verified"))
        result = {"height_ok": height_ok, "motors_off": motors_off,
                  "sys_is_flying": is_flying, "fresh_post_stop_readback": fresh_stop}
        if not height_ok or not motors_off or is_flying != 0.0 or not fresh_stop:
            self.fail("landing_not_verified", result)
            raise RuntimeError("landing_not_verified")
        self.transition(FlightState.LANDED)
        return result

    def fail(self, code: str, details: dict | None = None) -> None:
        with self._lock:
            if self.failure_code is not None:
                return
            self.failure_code = str(code)
            self.failure_details = dict(details or {})
            if self.state not in {FlightState.ABORTING, FlightState.STOPPED}:
                self.state = FlightState.ABORTING
                self.state_changed_monotonic = time.monotonic()

    def status(self) -> dict:
        with self._lock:
            return {
                "state": self.state.value,
                "state_changed_monotonic": self.state_changed_monotonic,
                "failure_code": self.failure_code,
                "failure_details": dict(self.failure_details),
                "safety_trace": list(self._safety_trace),
                "command_evidence": dict(self.command_evidence),
                "maximum_observed_rise_m": self.maximum_observed_rise_m,
                "performance_events": list(self.performance_events),
                "safety_monitor_armed": self._monitor_armed,
                "thresholds": asdict(self.thresholds),
            }

    def web_command(self, command: str, payload: dict | None = None) -> dict:
        """Use the shared state machine while retaining general flight locks."""
        del payload
        if command in {"abort", "emergency"}:
            if command == "emergency":
                self.link.emergency_stop(allowed=True)
            else:
                self.link.abort(allowed=True)
            self.fail(f"operator_{command}")
            return self.status()
        raise PermissionError(
            "general web flight remains locked; run the bounded first_lift validation profile"
        )
