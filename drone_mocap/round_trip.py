"""Bounded waypoint programs with separate precision and progression decisions.

This is an execution component, not an output unlock. The caller must establish
the BLE/pose/estimator/authorization lifecycle and provide an abort callback.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class RouteLeg:
    name: str
    offset_x_m: float
    offset_y_m: float = 0.0
    move_s: float = 2.0
    observe_s: float = 2.0


ROUTE = (
    RouteLeg("x_plus_10cm", 0.10, move_s=4.0),
    RouteLeg("origin_from_plus_10cm", 0.0, move_s=4.0),
)
ROUTE_5CM = (
    RouteLeg("x_plus_5cm", 0.05, move_s=4.0),
    RouteLeg("origin_from_plus_5cm", 0.0, move_s=4.0),
)
ROUTE_2D = (
    RouteLeg("x_plus_10cm", 0.10, move_s=4.0, observe_s=1.5),
    RouteLeg("xy_plus_10_8cm", 0.10, 0.08, move_s=4.0, observe_s=1.5),
    RouteLeg("origin_diagonal", 0.0, 0.0, move_s=5.0, observe_s=2.0),
)
ROUTE_STRAIGHT_10CM = (
    RouteLeg("x_plus_10cm_hold", 0.10, move_s=4.0, observe_s=4.0),
    RouteLeg("origin_hold", 0.0, move_s=4.0, observe_s=4.0),
)


def bounded_route(route) -> bool:
    return route in (ROUTE_5CM, ROUTE_2D, ROUTE_STRAIGHT_10CM)


def route_execution_budget_s(route, *, continue_on_unsettled: bool) -> float:
    """Bound a route while accounting for its actual per-leg wait phases.

    Requires: fixed route timing and recovery policy. Produces: time budget.
    Must not require: a command response, a live clock, or hardware state.
    """
    return (sum(leg.move_s + leg.observe_s for leg in route)
            + len(route) * (2.0  # uncertain-response target readback
                            + (2.0 if continue_on_unsettled else 0.0)
                            + 1.0)  # command/GATT response wait margin
            + 1.0)  # scheduler jitter at the route boundary

# A fixed +10 cm target remains inside the 12.7 cm hard radius regardless of
# a small start offset. R10_1841 measured 3.0 cm MoCap and 1.4 cm estimator
# offset after a 5 s damped observation; the former 2/1 cm entry limits
# rejected it even though both were inside the measured route corridor.
ROUTE_ENTRY_LOCAL_RADIUS_M = 0.04
ROUTE_ENTRY_ESTIMATOR_RADIUS_M = 0.02


def route_authorization_conditions(observation_conditions: dict, *, route=ROUTE,
                                   arrival_tolerance_m: float = 0.04) -> dict:
    """Bind one-session approval to the exact route; never read hardware."""
    return {**observation_conditions,
            "route_x_targets_m": [leg.offset_x_m for leg in route],
            "route_y_targets_m": [leg.offset_y_m for leg in route],
            "route_move_s": [leg.move_s for leg in route],
            "route_observe_s": [leg.observe_s for leg in route],
            "route_arrival_tolerance_m": arrival_tolerance_m,
            # R25 has no fixed origin-radius abort. The fresh pose, motion,
            # attitude, and transport checks remain independent requirements.
            "route_entry_local_radius_m": (None if bounded_route(route)
                                           else ROUTE_ENTRY_LOCAL_RADIUS_M),
            "route_entry_estimator_radius_m": (None if bounded_route(route)
                                               else ROUTE_ENTRY_ESTIMATOR_RADIUS_M),
            "route_requires_live_hover_gate": True,
            **({"horizontal_radius_abort_disabled": True} if bounded_route(route) else {})}


def live_route_entry_evidence(*, observation: dict, response: dict,
                              snapshot: dict, hard_radius_m: float | None,
                              target_z_m: float, route=ROUTE,
                              arrival_tolerance_m: float = 0.04,
                              bounded_recovery: bool = False) -> dict:
    """Check already-recorded live state before GO_TO; no fetch or output.

    Requires: completed fixed-target observation and current cached pose and
    estimator. Produces: named route-entry checks. R10 additionally requires
    its measured radius; bounded R25 does not use a fixed origin radius.
    Must not require: a future waypoint, GO_TO response, or landing result.
    """
    def finite_number(value) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    def vector(value):
        try:
            return None if value is None else np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            return None

    local = vector(snapshot.get("local_position_m"))
    estimate = vector(snapshot.get("estimated_position_m"))
    velocity = vector(snapshot.get("horizontal_velocity_mps"))
    finite_state = bool(
        local is not None and local.shape == (3,) and np.isfinite(local).all()
        and estimate is not None and estimate.shape == (3,) and np.isfinite(estimate).all()
        and velocity is not None and velocity.shape == (2,) and np.isfinite(velocity).all()
    )
    onboard = vector(snapshot.get("onboard_received_position_m"))
    pair_age = finite_number(snapshot.get("position_pair_age_s"))
    paired_input = bool(
        onboard is not None and onboard.shape == (2,) and np.isfinite(onboard).all()
        and snapshot.get("position_pair_same_event") is True
        and pair_age is not None and 0 <= pair_age <= 0.75
    )
    late_error = finite_number(response.get("late_median_error_m"))
    late_speed = finite_number(response.get("late_median_speed_mps"))
    yaw = finite_number(snapshot.get("yaw_deg"))
    yaw_age = finite_number(snapshot.get("yaw_age_s"))
    pose_age = finite_number(snapshot.get("pose_age_s"))
    visible_cameras = finite_number(snapshot.get("visible_cameras"))
    observed_start = finite_number(observation.get("planned_start_monotonic_s"))
    observed_end = finite_number(observation.get("ended_monotonic_s"))
    hard_radius = finite_number(hard_radius_m)
    target_z = finite_number(target_z_m)
    performance = {
        "bounded_hold_measured": bool((observation.get("bounded_hold") or {}).get(
            "achieved_during_observation")),
        "fixed_target_response": (
            response.get("classification") in {"stable_hold", "damped_convergence"}
            and late_error is not None and late_error <= 0.04
            and late_speed is not None and late_speed <= 0.05
        ),
    }
    checks = {
        "observation_full_duration": (
            observed_start is not None and observed_end is not None
            and observed_end - observed_start >= (3.95 if route == ROUTE_STRAIGHT_10CM
                                                 else 4.95)
        ),
        "route_inside_measured_envelope": (
            bounded_recovery or (hard_radius is not None and all(
                math.hypot(leg.offset_x_m, leg.offset_y_m) + arrival_tolerance_m <= hard_radius
                for leg in route))
        ),
        "fresh_pose": (snapshot.get("pose_valid") is True
                       and pose_age is not None and 0 <= pose_age <= 0.25
                       and visible_cameras is not None and visible_cameras >= 2),
        "fresh_estimator": snapshot.get("estimator_fresh") is True,
        "fresh_yaw": yaw is not None and yaw_age is not None and 0 <= yaw_age <= 0.55,
        "finite_state": finite_state,
    }
    if bounded_recovery:
        # Do not subtract a current camera pose from a 2 Hz cached estimator
        # sample as if the two positions were simultaneous. Check the onboard
        # received input against its estimator in their one firmware log event,
        # plus a separate measured multi-second camera region.
        checks["bounded_hover_region"] = (observation.get("bounded_region") or {}).get("ready") is True
        checks["bounded_entry_geometry_and_motion"] = bool(
            finite_state and target_z is not None
            and np.linalg.norm(local[:2]) <= 0.065
            and np.linalg.norm(estimate[:2]) <= 0.085
            and np.linalg.norm(local[:2] - estimate[:2]) <= 0.08
            and np.linalg.norm(velocity) <= 0.15
            and abs(float(local[2]) - target_z) <= 0.05)
        checks["onboard_position_pair"] = paired_input
        checks["onboard_input_follows_estimator"] = bool(
            finite_state and paired_input
            and np.linalg.norm(onboard - estimate[:2]) <= 0.02
            and np.linalg.norm(onboard) <= 0.085)
    else:
        checks["centered_and_slow"] = bool(
            finite_state and target_z is not None
            and np.linalg.norm(local[:2]) <= ROUTE_ENTRY_LOCAL_RADIUS_M
            and np.linalg.norm(estimate[:2]) <= ROUTE_ENTRY_ESTIMATOR_RADIUS_M
            and np.linalg.norm(local[:2] - estimate[:2]) <= 0.03
            and np.linalg.norm(velocity) <= 0.05
            and abs(float(local[2]) - target_z) <= 0.03)
    if not bounded_recovery:
        checks.update(performance)
    # NumPy comparisons return np.bool_, which otherwise survives in this
    # evidence dict and can crash the final JSON write after a real landing.
    checks = {name: bool(passed) for name, passed in checks.items()}
    return {"ready": all(checks.values()), "checks": checks,
            "performance_observations": performance,
            "entry_policy": "bounded_recovery" if bounded_recovery else "verified_hold",
            "local_position_m": None if not finite_state else local.tolist(),
            "estimated_position_m": None if not finite_state else estimate.tolist(),
            "horizontal_velocity_mps": None if not finite_state else velocity.tolist(),
            "pose_age_s": pose_age, "visible_cameras": visible_cameras,
            "estimator_fresh": snapshot.get("estimator_fresh"),
            "yaw_deg": yaw, "yaw_age_s": yaw_age,
            "onboard_received_position_m": None if not paired_input else onboard.tolist(),
            "position_pair_age_s": pair_age,
            "local_estimator_xy_difference_m": (None if not finite_state else
                                                float(np.linalg.norm(local[:2] - estimate[:2]))),
            "hard_radius_m": hard_radius_m, "target_z_m": target_z_m}


def route_entry_evidence(hover_report: dict) -> dict:
    """A saved H result cannot substitute for body/floor video review."""
    response = hover_report.get("hover_response_analysis") or {}
    landing = (hover_report.get("cleanup") or {}).get("landing_evidence") or {}
    try:
        late_error = float(response.get("late_median_error_m"))
        late_speed = float(response.get("late_median_speed_mps"))
    except (TypeError, ValueError):
        late_error = late_speed = float("inf")
    checks = {
        "fixed_target_observation_completed": hover_report.get("outcome") == "completed_observation",
        "measured_xy_hold": response.get("classification") in {"stable_hold", "damped_convergence"}
                            and late_error <= 0.04 and late_speed <= 0.05,
        "airborne_video_reviewed": hover_report.get("airborne_body_floor_video_confirmed") is True,
        "clean_landing": all(landing.get(key) is True
                             for key in ("height_ok", "motors_off", "fresh_post_stop_readback"))
                         and landing.get("sys_is_flying") == 0.0,
    }
    return {"ready": all(checks.values()), "checks": checks}


def route_arrival_sample(snapshot: dict, *, target_xy, target_z_m: float,
                         previous_capture_s: float | None,
                         arrival_tolerance_m: float = 0.04) -> tuple[bool, float | None]:
    """Evaluate a cached waypoint sample without BLE reads or state changes.

    Requires: a completed sample callback and fixed target. Produces: a
    measured arrival bit and capture timestamp. Must not require: the next
    waypoint or command acknowledgement.
    """
    capture = snapshot.get("pose_capture_monotonic_s")
    try:
        capture = float(capture)
        age = float(snapshot.get("pose_age_s"))
        position = np.asarray(snapshot.get("local_position_m"), dtype=float)
        velocity = np.asarray(snapshot.get("horizontal_velocity_mps"), dtype=float)
    except (TypeError, ValueError):
        return False, None
    if (not math.isfinite(capture) or not math.isfinite(age)
            or position.shape != (3,) or velocity.shape != (2,)
            or not np.isfinite(position).all() or not np.isfinite(velocity).all()):
        return False, None
    # Match the unchanged in-flight 250 ms pose-freshness boundary. A rare
    # 155-200 ms camera gap should not erase a real, measured waypoint hold;
    # the caller still requires multiple distinct captures over 0.5 s.
    continuous = (previous_capture_s is None or capture == previous_capture_s
                  or 0 < capture - previous_capture_s <= 0.25)
    arrived = bool(
        snapshot.get("pose_valid") is True and 0 <= age <= 0.25 and continuous
        and np.linalg.norm(position[:2] - target_xy) <= arrival_tolerance_m
        and np.linalg.norm(velocity) <= 0.05
        and abs(float(position[2]) - target_z_m) <= 0.03
    )
    return arrived, capture


def route_planner_progress(snapshot: dict, *, previous_xy, target_xy,
                           previous_firmware_ms: int | None,
                           write_return_s: float | None) -> bool:
    """Confirm an uncertain GO_TO through a new onboard planner target.

    Requires: a pre-command target and a post-write cached telemetry sample.
    Produces: evidence of target progress, not a firmware response match.
    Must not require: another command, future waypoint, or landing result.
    """
    try:
        old = np.asarray(previous_xy, dtype=float)
        goal = np.asarray(target_xy, dtype=float)
        telemetry = snapshot.get("telemetry") or {}
        current = np.asarray([telemetry["ctrltarget.x"], telemetry["ctrltarget.y"]], dtype=float)
        times = snapshot.get("telemetry_key_timestamps") or {}
        firmware = snapshot.get("telemetry_key_firmware_timestamps_ms") or {}
        received = min(float(times[name]) for name in ("ctrltarget.x", "ctrltarget.y"))
        current_firmware_ms = min(int(firmware[name]) for name in ("ctrltarget.x", "ctrltarget.y"))
        write_return = float(write_return_s)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    if (old.shape != (2,) or goal.shape != (2,) or current.shape != (2,)
            or not np.isfinite(old).all() or not np.isfinite(goal).all()
            or not np.isfinite(current).all() or not math.isfinite(received)
            or not math.isfinite(write_return) or received <= write_return
            or previous_firmware_ms is None
            or current_firmware_ms <= previous_firmware_ms):
        return False
    initial_error = float(np.linalg.norm(old - goal))
    return (initial_error >= 0.015
            and initial_error - float(np.linalg.norm(current - goal)) >= 0.005)


def execute_round_trip(*, link, controller, sample: Callable[[], dict],
                       abort: Callable[[str], None], start_estimate_xyz_m,
                       target_z_m: float, yaw_rad: float, hover_report: dict | None = None,
                       live_entry_evidence: dict | None = None,
                       event_sink: list[dict] | None = None,
                       route=ROUTE, arrival_tolerance_m: float = 0.04,
                       continue_on_unsettled: bool = False,
                       absolute_deadline_s: float,
                       clock: Callable[[], float] = time.monotonic,
                       sleep: Callable[[float], None] = time.sleep) -> list[dict]:
    """Send non-overlapping GO_TO legs; require measured arrival before each next leg.

    An exception notifies the supplied abort owner before re-raising; the
    outer session owns LAND/STOP. No envelope or yaw limit is changed here.
    """
    evidence = (live_entry_evidence if live_entry_evidence is not None
                else route_entry_evidence(hover_report or {}))
    if not evidence["ready"]:
        raise PermissionError(f"round-trip H proof incomplete: {evidence['checks']}")
    if bounded_route(route) and abs(arrival_tolerance_m - 0.02) > 1e-9:
        raise ValueError("bounded route requires its distinct 2 cm arrival band")
    hard_radius = evidence.get("hard_radius_m")
    if (hard_radius is not None and not all(
            math.hypot(leg.offset_x_m, leg.offset_y_m) + arrival_tolerance_m <= hard_radius
            for leg in route)):
        raise PermissionError("route arrival band exceeds measured hard radius")
    start = np.asarray(start_estimate_xyz_m, dtype=float)
    if (start.shape != (3,) or not np.isfinite(start).all()
            or not math.isfinite(target_z_m) or not math.isfinite(yaw_rad)):
        raise ValueError("round-trip start, target altitude and yaw must be finite")
    estimator_limit_m = (None if bounded_route(route)
                         and evidence.get("entry_policy") == "bounded_recovery"
                         else ROUTE_ENTRY_ESTIMATOR_RADIUS_M)
    if estimator_limit_m is not None and float(np.linalg.norm(start[:2])) > estimator_limit_m:
        raise ValueError(
            f"round-trip estimator origin exceeds the approved {estimator_limit_m * 100:g} cm entry radius")
    start_local = evidence.get("local_position_m")
    if bounded_route(route):
        try:
            start_local = np.asarray(start_local, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("bounded route requires a measured start position") from None
        if start_local.shape != (3,) or not np.isfinite(start_local).all():
            raise ValueError("bounded route requires a measured start position")
    if absolute_deadline_s - clock() < sum(leg.move_s + leg.observe_s for leg in route):
        raise ValueError("round-trip absolute deadline is too short")
    events: list[dict] = [] if event_sink is None else event_sink
    recovery_in_progress = False
    def record_recovery(snapshot: dict, leg_name: str) -> None:
        nonlocal recovery_in_progress
        active = snapshot.get("recovery_active") is True
        if active != recovery_in_progress:
            events.append({"leg": leg_name,
                           "event": "tracking_recovery_wait" if active else "tracking_recovery_resumed",
                           "at_s": clock(), "last_valid_pose_age_s": snapshot.get("last_valid_pose_age_s")})
            recovery_in_progress = active
    try:
        for leg in route:
            # Do not create a new planner segment from a rejected camera
            # sample. A transient recovery keeps the preceding target active;
            # a fresh observation can resume this same mission.
            while True:
                before = sample()
                failures = (controller.check_inflight(before, source=f"round_trip:{leg.name}:handoff")
                            if hasattr(controller, "check_inflight") else [])
                record_recovery(before, leg.name)
                if failures or getattr(controller, "failure_code", None) is not None:
                    raise RuntimeError(
                        f"round_trip_inflight:{leg.name}:{failures or controller.failure_code}")
                if not before.get("recovery_active"):
                    break
                if clock() >= absolute_deadline_s:
                    raise RuntimeError(f"round_trip_recovery_deadline:{leg.name}")
                sleep(0.05)
            if clock() + leg.move_s + leg.observe_s > absolute_deadline_s:
                raise RuntimeError("round_trip_deadline")
            target_xy = np.array([leg.offset_x_m, leg.offset_y_m])
            pre_command = controller.snapshot() if hasattr(controller, "snapshot") else {}
            previous_target = (pre_command.get("telemetry") or {})
            previous_target_xy = [previous_target.get("ctrltarget.x"),
                                  previous_target.get("ctrltarget.y")]
            previous_target_firmware = (pre_command.get(
                "telemetry_key_firmware_timestamps_ms") or {}).get("ctrltarget.x")
            controller.target_xy_m = target_xy.copy()
            events.append({"leg": leg.name, "event": "command_started", "at_s": clock(),
                           "target_xy_m": target_xy.tolist(), "target_z_m": target_z_m,
                           "yaw_rad": yaw_rad, "duration_s": leg.move_s})
            response = link.go_to((float(target_xy[0]), float(target_xy[1]), target_z_m),
                                  yaw_rad, leg.move_s, allowed=True, mission_verified=True)
            if response.get("accepted") is False:
                raise RuntimeError(f"round_trip_command_not_accepted:{leg.name}")
            command_at = clock()
            if response.get("accepted") is not True:
                events.append({"leg": leg.name, "event": "command_response_uncertain",
                               "at_s": command_at, "response": response})
                progress_deadline = min(command_at + 2.0, absolute_deadline_s)
                progressed = False
                while clock() < progress_deadline:
                    snapshot = sample()
                    failures = controller.check_inflight(
                        snapshot, source=f"round_trip:{leg.name}:uncertain")
                    record_recovery(snapshot, leg.name)
                    if failures or controller.failure_code is not None:
                        raise RuntimeError(
                            f"round_trip_inflight:{leg.name}:{failures or controller.failure_code}")
                    if route_planner_progress(
                            snapshot, previous_xy=previous_target_xy,
                            target_xy=target_xy,
                            previous_firmware_ms=previous_target_firmware,
                            write_return_s=response.get("gatt_write_return_monotonic_s")):
                        progressed = True
                        events.append({"leg": leg.name, "event": "command_effect_observed",
                                       "at_s": clock(), "evidence": "new_onboard_target_progress"})
                        break
                    sleep(0.05)
                if not progressed:
                    # No second waypoint is dispatched. The caller owns a
                    # measured LAND instead of turning an ambiguous reply into
                    # an immediate motor STOP.
                    events.append({"leg": leg.name, "event": "command_effect_unverified",
                                   "at_s": clock(), "reason": "ambiguous_reply_no_fresh_target_progress"})
                    return events
            leg_max_displacement_m = 0.0
            def track_measured_displacement(snapshot: dict) -> None:
                nonlocal leg_max_displacement_m
                if not bounded_route(route) or not snapshot.get("pose_valid"):
                    return
                try:
                    age = float(snapshot.get("pose_age_s"))
                    measured = np.asarray(snapshot.get("local_position_m"), dtype=float)
                except (TypeError, ValueError):
                    return
                if 0 <= age <= 0.25 and measured.shape == (3,) and np.isfinite(measured).all():
                    leg_max_displacement_m = max(
                        leg_max_displacement_m,
                        float(np.linalg.norm(measured[:2] - start_local[:2])))
            events.append({"leg": leg.name,
                           "event": ("command_accepted" if response.get("accepted") is True
                                     else "command_effect_verified"),
                           "at_s": command_at if response.get("accepted") is True else clock(),
                           "target_xy_m": target_xy.tolist(),
                           "response": response})
            # Do not queue the next GO_TO while the current polynomial is active.
            while clock() < command_at + leg.move_s:
                snapshot = sample()
                track_measured_displacement(snapshot)
                failures = controller.check_inflight(snapshot, source=f"round_trip:{leg.name}:move")
                record_recovery(snapshot, leg.name)
                if failures or controller.failure_code is not None:
                    raise RuntimeError(f"round_trip_inflight:{leg.name}:{failures or controller.failure_code}")
                if clock() >= absolute_deadline_s:
                    raise RuntimeError("round_trip_deadline")
                sleep(0.05)
            hold_until = command_at + leg.move_s + leg.observe_s
            recovery_until = hold_until + (2.0 if continue_on_unsettled else 0.0)
            settled_since_capture = None
            settled_distinct_samples = 0
            last_capture = None
            last_snapshot = None
            while clock() < recovery_until:
                snapshot = sample()
                last_snapshot = snapshot
                track_measured_displacement(snapshot)
                failures = controller.check_inflight(snapshot, source=f"round_trip:{leg.name}:hold")
                record_recovery(snapshot, leg.name)
                if failures or controller.failure_code is not None:
                    raise RuntimeError(f"round_trip_inflight:{leg.name}:{failures or controller.failure_code}")
                arrived, capture = route_arrival_sample(
                    snapshot, target_xy=target_xy, target_z_m=target_z_m,
                    previous_capture_s=last_capture,
                    arrival_tolerance_m=arrival_tolerance_m,
                )
                if not arrived:
                    settled_since_capture = None
                    settled_distinct_samples = 0
                elif capture != last_capture and settled_since_capture is None:
                    settled_since_capture = capture
                    settled_distinct_samples = 1
                elif capture != last_capture:
                    settled_distinct_samples += 1
                last_capture = capture
                if clock() >= absolute_deadline_s:
                    raise RuntimeError("round_trip_deadline")
                if continue_on_unsettled and clock() >= hold_until and not snapshot.get("recovery_active"):
                    # Precision is reported separately. A fresh, valid,
                    # in-envelope state can progress after the planned hold
                    # even if the 2 cm / 5 cm/s precision score is missed.
                    if (snapshot.get("pose_valid") is True
                            and snapshot.get("pose_age_s") is not None
                            and 0 <= snapshot["pose_age_s"] <= 0.25):
                        break
                sleep(0.05)
            settled = (settled_since_capture is not None and last_capture is not None
                       and settled_distinct_samples >= 5
                       and last_capture - settled_since_capture >= 0.5)
            displacement_proven = not (bounded_route(route) and leg == route[0]
                                       and leg_max_displacement_m < 0.03)
            if not settled or not displacement_proven:
                if not continue_on_unsettled:
                    raise RuntimeError(f"round_trip_not_settled:{leg.name}" if not settled
                                       else "round_trip_measured_displacement_under_3cm")
                # The preceding GO_TO has ended. Continuing to the next
                # fixed target (the origin after +X) is a controlled recovery,
                # not evidence that the waypoint was reached. Never proceed
                # with an unknown or out-of-envelope current position.
                try:
                    position = np.asarray(last_snapshot["local_position_m"], dtype=float)
                    pose_age = float(last_snapshot["pose_age_s"])
                except (KeyError, TypeError, ValueError):
                    raise RuntimeError(f"round_trip_recovery_pose_unavailable:{leg.name}") from None
                if (last_snapshot.get("recovery_active") or
                        last_snapshot.get("pose_valid") is not True or
                        position.shape != (3,) or not np.isfinite(position).all() or
                        not 0 <= pose_age <= 0.25 or
                        (hard_radius is not None and
                         np.linalg.norm(position[:2]) >= hard_radius)):
                    raise RuntimeError(f"round_trip_recovery_pose_unsafe:{leg.name}")
                events.append({"leg": leg.name, "event": "precision_missed_progression_allowed",
                               "at_s": clock(), "target_xy_m": target_xy.tolist(),
                               "actual_xy_m": position[:2].tolist(),
                               "horizontal_error_m": float(np.linalg.norm(position[:2] - target_xy))})
            events.append({"leg": leg.name,
                           "event": "settled" if settled and displacement_proven
                                    else "unsettled_continuing_to_origin_or_land",
                           "settled": bool(settled and displacement_proven),
                           "at_s": clock(),
                           "capture_duration_s": (None if settled_since_capture is None or
                                                  last_capture is None else
                                                  last_capture - settled_since_capture),
                           "distinct_capture_samples": settled_distinct_samples,
                           "maximum_start_displacement_m": (
                               leg_max_displacement_m if bounded_route(route) else None)})
        return events
    except Exception as exc:
        try:
            abort(str(exc))
        except Exception as cleanup_exc:
            events.append({"event": "abort_cleanup_error", "error": repr(cleanup_exc)})
        raise
