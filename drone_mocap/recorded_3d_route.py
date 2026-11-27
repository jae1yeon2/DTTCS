"""Pure command preview for the pinned squaretrack4 75% recording.

This module does not own a link or authorize flight. It makes the missing
world-to-local, takeoff, waypoint, and measured-LAND contract explicit before
any motor-capable caller is allowed to use a recorded route.
"""
from __future__ import annotations

import math
import hashlib
import struct
import time
from collections.abc import Callable

import numpy as np

from .flight_frame import GravityAlignedFlightFrame


ROUTE_NAME = "squaretrack4"
ROUTE_SCALE = 0.75
ROUTE_KIND = "scaled_recorded_3d_route_analysis_not_flight_authorization"
# The first recorded anchor is only 1.9 cm from the takeoff target. It is
# smaller than the measured hover excursion and adds a separate stop/ACK.
# Fold its time into the first distinguishable transit instead.
ROUTE_ANCHORS = (8, 11, 18, 23, 28, 29)
# Match the bounded 20 cm in-flight pose window and the paired attitude-log
# freshness bound. These limits apply only to route-4 command entry/evidence.
ROUTE4_ENTRY_POSE_MAX_AGE_S = 0.50
ROUTE4_ENTRY_YAW_MAX_AGE_S = 0.85


def compile_continuous_hover_route(plan: dict, *, yaw_rad: float = 0.0,
                                   hard_radius_m: float = 0.35) -> dict:
    """Encode one 2024.10 Poly4D path, not six stop-at-waypoint GO_TO calls.

    The polynomial starts at the 20 cm hover setpoint and is uploaded before
    takeoff. START_TRAJECTORY with relative=True shifts its XYZ origin to the
    current estimator position used by the firmware command. Yaw is absolute
    in this firmware, so the fresh
    onboard yaw must be supplied before upload. No command is sent here.
    """
    if plan.get("schema") != "drone-mocap.recorded-route-hover-entry.v1":
        raise ValueError("continuous route requires the pinned hover-entry plan")
    anchors = plan.get("anchors") or []
    if [item.get("waypoint_index") for item in anchors] != list(ROUTE_ANCHORS):
        raise ValueError("continuous route anchors changed")
    if not math.isfinite(yaw_rad) or not 0.20 < hard_radius_m < 0.5:
        raise ValueError("continuous route yaw or envelope invalid")
    durations = np.asarray([float(item["move_s"]) for item in anchors], dtype=float)
    # The recorded terminal 0.8 s leg would demand a large jerk while
    # braking to the LAND handoff. Give that 3.7 cm segment 1.5 s instead.
    durations[-1] = max(durations[-1], 1.5)
    absolute = np.asarray([[0.0, 0.0, float(plan["takeoff_relative_m"])]] +
                          [item["target_local_xyz_m"] for item in anchors], dtype=float)
    if (absolute.shape != (len(ROUTE_ANCHORS) + 1, 3)
            or not np.isfinite(absolute).all() or not np.isfinite(durations).all()
            or np.any(durations < 0.5) or np.any(durations > 9.0)):
        raise ValueError("continuous route shape or timing invalid")
    knots = np.concatenate(([0.0], np.cumsum(durations)))
    # Component-wise monotone knot velocities prevent the long natural-spline
    # overshoot that would leave this route's existing 3 cm output margin.
    # A reversal may have zero instantaneous velocity; no dwell is inserted.
    relative = absolute - absolute[0]
    secants = np.diff(relative, axis=0) / durations[:, None]
    knot_velocity = np.zeros_like(relative)
    for index in range(1, len(relative) - 1):
        previous, following = secants[index - 1], secants[index]
        same_direction = previous * following > 0
        knot_velocity[index, same_direction] = (
            np.sign(previous[same_direction]) * np.minimum(
                np.abs(previous[same_direction]), np.abs(following[same_direction])))
    coefficients = []
    for index, duration in enumerate(durations):
        coeff = np.zeros((3, 8), dtype=float)
        coeff[:, 0] = relative[index]
        coeff[:, 1] = knot_velocity[index]
        matrix = np.asarray([[duration ** 3, duration ** 4, duration ** 5],
                             [3 * duration ** 2, 4 * duration ** 3, 5 * duration ** 4],
                             [6 * duration, 12 * duration ** 2, 20 * duration ** 3]])
        remainder = np.stack((relative[index + 1] - relative[index]
                              - knot_velocity[index] * duration,
                              knot_velocity[index + 1] - knot_velocity[index],
                              np.zeros(3)))
        coeff[:, 3:6] = np.linalg.solve(matrix, remainder).T
        coefficients.append(coeff)
    samples_t = np.linspace(0.0, float(knots[-1]),
                            int(math.ceil(knots[-1] * 100)) + 1)
    samples = np.empty((len(samples_t), 3), dtype=float)
    velocity = np.empty_like(samples)
    acceleration = np.empty_like(samples)
    jerk = np.empty_like(samples)
    for index, coeff in enumerate(coefficients):
        selection = (samples_t >= knots[index]) & (samples_t <= knots[index + 1])
        t = samples_t[selection] - knots[index]
        for derivative, output in ((0, samples), (1, velocity),
                                   (2, acceleration), (3, jerk)):
            output[selection] = sum(
                (math.factorial(power) / math.factorial(power - derivative))
                * coeff[:, power][None, :] * t[:, None] ** (power - derivative)
                for power in range(derivative, 8))
    samples += absolute[0]
    radii = np.linalg.norm(samples[:, :2], axis=1)
    maxima = {
        "horizontal_radius_m": float(np.max(radii)),
        "speed_mps": float(np.max(np.linalg.norm(velocity, axis=1))),
        "acceleration_mps2": float(np.max(np.linalg.norm(acceleration, axis=1))),
        "jerk_mps3": float(np.max(np.linalg.norm(jerk, axis=1))),
        "height_m": float(np.max(samples[:, 2])),
        "minimum_height_m": float(np.min(samples[:, 2])),
    }
    if (maxima["horizontal_radius_m"] + 0.03 >= hard_radius_m
            or maxima["height_m"] > 0.56
            or maxima["minimum_height_m"] < 0.07
            or maxima["speed_mps"] > 0.20
            or maxima["acceleration_mps2"] > 0.50
            or maxima["jerk_mps3"] > 2.0):
        raise ValueError(f"continuous route exceeds output envelope: {maxima}")
    pieces = []
    for index, duration in enumerate(durations):
        # scipy stores descending powers; Crazyflie Poly4D stores ascending.
        axes = []
        for axis in range(3):
            axes.append(coefficients[index][axis].tolist())
        axes.append([float(yaw_rad)] + [0.0] * 7)
        pieces.append({"duration_s": float(duration), "coefficients": axes})
    from .poly4d import encode_poly4d
    payload = encode_poly4d(pieces)
    if len(payload) > 4096:
        raise ValueError("continuous route exceeds firmware trajectory memory")
    return {"schema": "drone-mocap.route4-continuous-poly4d.v1",
            "trajectory_id": 1, "relative_position": True,
            "duration_s": float(knots[-1]), "n_pieces": len(pieces),
            "payload_hex": payload.hex(), "maxima": maxima,
            "knots_s": knots.tolist(), "pieces": pieces,
            "preview_local_xyz_m": samples[::2].round(6).tolist(),
            "preview_times_s": samples_t[::2].round(3).tolist()}


def compile_route_preview(document: dict, frame: GravityAlignedFlightFrame) -> dict:
    """Convert recorded world offsets into a non-executable local plan.

    Requires: a parsed pinned candidate and a validated rotation matrix.
    Produces: command preview in Crazyflie local metres and seconds.
    Must not require: BLE, camera, authorization, or flight readiness.
    """
    route = document.get(ROUTE_NAME)
    if not isinstance(route, dict) or route.get("kind") != ROUTE_KIND:
        raise ValueError("not the pinned squaretrack4 analysis route")
    if route.get("route_scale_xyz") != ROUTE_SCALE:
        raise ValueError("squaretrack4 route scale changed")
    if route.get("flight_output_ready") is not False:
        raise ValueError("analysis candidate must not claim flight output readiness")
    waypoints = route.get("waypoints")
    if not isinstance(waypoints, list) or len(waypoints) < 4:
        raise ValueError("recorded route waypoints missing")
    try:
        world = np.asarray([point["relative_world_xyz_m"] for point in waypoints], dtype=float)
        durations = np.asarray([point["provisional_move_s"] for point in waypoints], dtype=float)
        indexes = [point["index"] for point in waypoints]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("malformed recorded waypoint") from exc
    if (world.shape != (len(waypoints), 3) or not np.isfinite(world).all()
            or durations.shape != (len(waypoints),) or not np.isfinite(durations).all()
            or indexes != list(range(len(waypoints))) or not np.allclose(world[0], 0)
            or not np.all((durations[1:] >= 0.2) & (durations[1:] <= 5.0))
            or np.max(world[:, 2]) > 0.60 or np.min(world[:, 2]) < -0.001):
        raise ValueError("recorded route geometry, timing, or order invalid")
    local = (frame.rotation_local_from_world @ world.T).T
    if not np.isfinite(local).all() or np.min(local[:, 2]) < -0.02:
        raise ValueError("route is not consistently above the local flight origin")
    # A high-level GO_TO near the floor is not a landing. Leave the final two
    # descending samples to the existing measured LAND / motor-off readback.
    if not (0.05 <= local[1, 2] <= 0.15 and local[-1, 2] < 0.05
            and local[-2, 2] > local[-1, 2]):
        raise ValueError("takeoff or near-ground terminal segment is not valid")
    commands = [{"kind": "takeoff", "waypoint_index": 1,
                 "target_z_m": round(float(local[1, 2]), 6),
                 "duration_s": round(float(durations[1]), 6)}]
    for index in range(2, len(waypoints) - 2):
        target = local[index]
        commands.append({"kind": "go_to", "waypoint_index": index,
                         "target_local_xyz_m": [round(float(v), 6) for v in target],
                         "duration_s": round(float(durations[index]), 6)})
    commands.append({"kind": "land", "from_waypoint_index": len(waypoints) - 3,
                     "target_z_m": 0.0,
                     "duration_s": round(float(durations[-2] + durations[-1]), 6),
                     "requires_measured_descent_and_motor_stop": True})
    total_s = sum(command["duration_s"] for command in commands)
    if not math.isfinite(total_s) or total_s > 45.0:
        raise ValueError("recorded route exceeds the 45-second command budget")
    return {"schema": "drone-mocap.recorded-route-command-preview.v1",
            "route": ROUTE_NAME, "route_scale_xyz": ROUTE_SCALE,
            "executable": False, "commands": commands,
            "total_nominal_command_s": round(total_s, 3),
            "maximum_relative_local_height_m": round(float(np.max(local[:, 2])), 6),
            "maximum_horizontal_local_offset_m": round(float(np.max(
                np.linalg.norm(local[:, :2], axis=1))), 6),
            "flight_frame_readiness": frame.readiness()}


def compile_hover_entry_route(document: dict, frame: GravityAlignedFlightFrame) -> dict:
    """Build the executable *shape* after the existing measured 20 cm takeoff.

    Requires: pinned route and frame rotation. Produces: sparse 3D waypoints.
    Must not require: output approval or current hardware state. This pure
    plan is not itself permission to send any command.
    """
    preview = compile_route_preview(document, frame)
    points = document[ROUTE_NAME]["waypoints"]
    world = np.asarray([item["relative_world_xyz_m"] for item in points], dtype=float)
    local = (frame.rotation_local_from_world @ world.T).T
    durations = [float(item["provisional_move_s"]) for item in points]
    anchors = []
    previous = 2  # takeoff at 20 cm replaces the recorded first 2 samples
    for index in ROUTE_ANCHORS:
        target = local[index]
        move_s = sum(durations[previous + 1:index + 1])
        if not 0.5 <= move_s <= 9.0:
            raise ValueError("sparse recorded-route leg duration outside 0.5..9 s")
        anchors.append({"waypoint_index": index,
                        "target_local_xyz_m": [round(float(v), 6) for v in target],
                        "move_s": round(move_s, 6)})
        previous = index
    if anchors[-1]["target_local_xyz_m"][2] < 0.07:
        raise ValueError("last airborne waypoint is too close to the ground")
    return {"schema": "drone-mocap.recorded-route-hover-entry.v1",
            "route": ROUTE_NAME, "executable": False,
            "takeoff_relative_m": 0.20, "takeoff_s": 4.0,
            "anchors": anchors, "land_s": 4.0,
            "maximum_horizontal_local_offset_m": preview["maximum_horizontal_local_offset_m"],
            "maximum_relative_local_height_m": preview["maximum_relative_local_height_m"],
            "nominal_airborne_s": round(4.0 + sum(item["move_s"] for item in anchors) + 4.0, 3)}


def fresh_planner_target_progress(snapshot: dict, *, previous_xyz,
                                  target_xyz, previous_firmware_ms: int | None,
                                  write_return_s: float | None) -> bool:
    """Confirm an uncertain 3D GO_TO from a *new* onboard target sample.

    Requires: a cached pre-command target, a completed GATT write, and new
    firmware target telemetry. Produces: evidence of planner progression only.
    Must not require: the next waypoint, a repeated command, or landing.
    """
    try:
        old = np.asarray(previous_xyz, dtype=float)
        goal = np.asarray(target_xyz, dtype=float)
        telemetry = snapshot.get("telemetry") or {}
        names = ("ctrltarget.x", "ctrltarget.y", "ctrltarget.z")
        current = np.asarray([telemetry[name] for name in names], dtype=float)
        times = snapshot.get("telemetry_key_timestamps") or {}
        firmware = snapshot.get("telemetry_key_firmware_timestamps_ms") or {}
        received = min(float(times[name]) for name in names)
        current_firmware_ms = min(int(firmware[name]) for name in names)
        write_return = float(write_return_s)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    if (old.shape != (3,) or goal.shape != (3,) or current.shape != (3,)
            or not np.isfinite(old).all() or not np.isfinite(goal).all()
            or not np.isfinite(current).all() or not math.isfinite(received)
            or not math.isfinite(write_return) or received <= write_return
            or previous_firmware_ms is None
            or current_firmware_ms <= previous_firmware_ms):
        return False
    initial_error = float(np.linalg.norm(old - goal))
    return (initial_error >= 0.03
            and initial_error - float(np.linalg.norm(current - goal)) >= 0.01)


def execute_hover_entry_route(*, plan: dict, link, controller,
                              sample: Callable[[str], dict], yaw_rad: float,
                              entry_evidence: dict, hard_radius_m: float,
                              estimator_origin_z_m: float,
                              event_sink: list[dict],
                              clock: Callable[[], float] = time.monotonic,
                              sleep: Callable[[float], None] = time.sleep) -> dict:
    """Send sequential 3D GO_TO commands after the outer CLI's takeoff.

    Requires: consumed one-use approval, armed safety monitor, a measured
    hover, fresh route entry, and an envelope covering every planned target.
    Produces: one command/response and fresh-pose trace per reached anchor.
    Must not require: a future waypoint or landing result. The caller owns
    measured LAND/STOP even when this function rejects or raises.
    """
    if not entry_evidence.get("ready") or plan.get("schema") != "drone-mocap.recorded-route-hover-entry.v1":
        raise PermissionError("recorded route entry or plan is not ready")
    if (not math.isfinite(yaw_rad) or not math.isfinite(estimator_origin_z_m)
            or not 0.20 < hard_radius_m < 0.5):
        raise ValueError("recorded route yaw or physical envelope is invalid")
    anchors = plan.get("anchors") or []
    if len(anchors) != len(ROUTE_ANCHORS):
        raise ValueError("recorded route anchor count changed")
    for item, index in zip(anchors, ROUTE_ANCHORS):
        target = np.asarray(item.get("target_local_xyz_m"), dtype=float)
        if (item.get("waypoint_index") != index or target.shape != (3,)
                or not np.isfinite(target).all()
                or float(np.linalg.norm(target[:2])) + 0.03 >= hard_radius_m
                or not 0.07 <= target[2] <= 0.60
                or not 0.5 <= float(item.get("move_s", 0)) <= 9.0):
            raise ValueError(f"recorded route waypoint {index} exceeds its output contract")
    deadline = clock() + min(45.0, sum(item["move_s"] for item in anchors) + 15.0)
    for item in anchors:
        index = item["waypoint_index"]
        target_local = np.asarray(item["target_local_xyz_m"], dtype=float)
        target = target_local + np.array([0.0, 0.0, estimator_origin_z_m])
        before = sample(f"route4_before_{index}")
        failures = controller.check_inflight(before, source=f"route4:{index}:before")
        if failures or controller.failure_code is not None:
            raise RuntimeError(f"route4_inflight_before_{index}:{failures or controller.failure_code}")
        if (before.get("pose_valid") is not True or before.get("pose_age_s") is None
                or not 0 <= float(before["pose_age_s"]) <= ROUTE4_ENTRY_POSE_MAX_AGE_S):
            raise RuntimeError(f"route4_pose_not_fresh_before_{index}")
        previous_telemetry = before.get("telemetry") or {}
        previous_target = [previous_telemetry.get(name) for name in
                           ("ctrltarget.x", "ctrltarget.y", "ctrltarget.z")]
        previous_firmware = (before.get("telemetry_key_firmware_timestamps_ms")
                             or {}).get("ctrltarget.x")
        controller.target_xy_m = target[:2].copy()
        command_started_at = clock()
        event_sink.append({"event": "command_started", "waypoint_index": index,
                           "at_s": command_started_at, "target_local_xyz_m": target_local.tolist(),
                           "target_estimator_xyz_m": target.tolist(),
                           "duration_s": item["move_s"]})
        response = link.go_to(tuple(float(v) for v in target), yaw_rad,
                              item["move_s"], allowed=True, mission_verified=True)
        event_sink.append({"event": "command_response", "waypoint_index": index,
                           "at_s": clock(), "response": response})
        if response.get("accepted") is False:
            return {"complete": False, "reason": "go_to_rejected", "last_index": index}
        if response.get("accepted") is not True:
            # This firmware's response has no request ID. A missing or
            # ambiguous reply can be rescued only by a fresh *device* target
            # moving towards the new 3D goal, never by a host send alone.
            effect_deadline = min(clock() + 2.0, deadline)
            effect_observed = False
            while clock() < effect_deadline:
                snapshot = sample(f"route4_uncertain_{index}")
                failures = controller.check_inflight(
                    snapshot, source=f"route4:{index}:uncertain")
                if failures or controller.failure_code is not None:
                    raise RuntimeError(
                        f"route4_inflight_{index}:{failures or controller.failure_code}")
                if (not snapshot.get("recovery_active") and fresh_planner_target_progress(
                        snapshot, previous_xyz=previous_target, target_xyz=target,
                        previous_firmware_ms=previous_firmware,
                        write_return_s=response.get("gatt_write_return_monotonic_s"))):
                    effect_observed = True
                    event_sink.append({"event": "command_effect_verified",
                                       "waypoint_index": index, "at_s": clock(),
                                       "evidence": "fresh_onboard_target_progress"})
                    break
                sleep(0.05)
            if not effect_observed:
                return {"complete": False, "reason": "go_to_not_confirmed",
                        "last_index": index}
        # The trajectory begins when the firmware receives the write, not
        # when its response reaches Python. Waiting a full move_s after the
        # response introduced an extra pause at every waypoint.
        write_completed = response.get("gatt_write_return_monotonic_s")
        ended = (float(write_completed) if write_completed is not None
                 else command_started_at) + item["move_s"]
        while clock() < ended:
            snapshot = sample(f"route4_move_{index}")
            failures = controller.check_inflight(snapshot, source=f"route4:{index}:move")
            if failures or controller.failure_code is not None:
                raise RuntimeError(f"route4_inflight_{index}:{failures or controller.failure_code}")
            if clock() >= deadline:
                raise RuntimeError("route4_absolute_deadline")
            sleep(0.05)
        after = sample(f"route4_after_{index}")
        actual = after.get("local_position_m")
        event_sink.append({"event": "segment_finished", "waypoint_index": index,
                           "at_s": clock(), "pose_age_s": after.get("pose_age_s"),
                           "actual_local_xyz_m": None if actual is None else
                           np.asarray(actual, dtype=float).tolist()})
    return {"complete": True, "reason": None, "last_index": ROUTE_ANCHORS[-1]}


def execute_continuous_hover_route(*, trajectory: dict, link, controller,
                                   sample: Callable[[str], dict],
                                   entry_evidence: dict, hard_radius_m: float,
                                   event_sink: list[dict],
                                   clock: Callable[[], float] = time.monotonic,
                                   sleep: Callable[[float], None] = time.sleep) -> dict:
    """Start one verified uploaded trajectory and observe it through to LAND.

    No per-waypoint GO_TO, arrival wait, or intermediate hover is issued.
    The outer flight owner still performs measured LAND and motor readback.
    """
    if (entry_evidence.get("ready") is not True
            or trajectory.get("schema") != "drone-mocap.route4-continuous-poly4d.v1"):
        raise PermissionError("continuous route entry or trajectory is not ready")
    payload = bytes.fromhex(trajectory["payload_hex"])
    if len(payload) != 132 * trajectory["n_pieces"]:
        raise ValueError("continuous trajectory payload length changed")
    before = sample("route4_before_continuous")
    failures = controller.check_inflight(before, source="route4:before")
    if failures or controller.failure_code is not None:
        raise RuntimeError(f"route4_inflight_before:{failures or controller.failure_code}")
    if (before.get("pose_valid") is not True or before.get("pose_age_s") is None
            or not 0 <= float(before["pose_age_s"]) <= ROUTE4_ENTRY_POSE_MAX_AGE_S):
        raise RuntimeError("route4_pose_not_fresh_before_continuous")
    base = np.asarray(before.get("local_position_m"), dtype=float)
    times = np.asarray(trajectory["preview_times_s"], dtype=float)
    points = np.asarray(trajectory["preview_local_xyz_m"], dtype=float)
    if (base.shape != (3,) or not np.isfinite(base).all()
            or points.ndim != 2 or points.shape[1] != 3
            or len(points) != len(times) or not np.isfinite(points).all()
            or not math.isfinite(hard_radius_m)):
        raise ValueError("continuous route entry position or preview invalid")
    shifted = base + points - points[0]
    if (np.max(np.linalg.norm(shifted[:, :2], axis=1)) + 0.03 >= hard_radius_m
            or np.min(shifted[:, 2]) < 0.07 or np.max(shifted[:, 2]) > 0.56):
        raise ValueError("continuous route shifted path exceeds flight envelope")
    telemetry = before.get("telemetry") or {}
    previous_target = [telemetry.get(name) for name in
                       ("ctrltarget.x", "ctrltarget.y", "ctrltarget.z")]
    previous_firmware = (before.get("telemetry_key_firmware_timestamps_ms")
                         or {}).get("ctrltarget.x")
    started = clock()
    event_sink.append({"event": "continuous_route_start_requested", "at_s": started,
                       "duration_s": trajectory["duration_s"],
                       "n_pieces": trajectory["n_pieces"],
                       "payload_sha256": hashlib.sha256(payload).hexdigest()})
    result = link.start_verified_trajectory(
        trajectory_id=trajectory["trajectory_id"],
        payload_sha256=hashlib.sha256(payload).hexdigest(), allowed=True)
    event_sink.append({"event": "continuous_route_start_response", "at_s": clock(),
                       "response": result})
    if result.get("accepted") is False:
        return {"complete": False, "reason": "trajectory_rejected", "last_index": None}
    write_at = result.get("gatt_write_return_monotonic_s")
    if result.get("accepted") is not True:
        # A lost ACK is not rejection. Require a new onboard planner target
        # progressing along the first substantial movement, not the host send.
        first_piece = trajectory["pieces"][0]
        first = np.asarray([
            sum(coefficient * first_piece["duration_s"] ** power
                for power, coefficient in enumerate(first_piece["coefficients"][axis]))
            for axis in range(3)], dtype=float)
        goal = np.asarray(previous_target, dtype=float) + first
        observed = False
        until = clock() + 2.0
        while clock() < until:
            snapshot = sample("route4_continuous_uncertain")
            failures = controller.check_inflight(snapshot, source="route4:uncertain")
            if failures or controller.failure_code is not None:
                raise RuntimeError(f"route4_inflight_uncertain:{failures or controller.failure_code}")
            if fresh_planner_target_progress(
                    snapshot, previous_xyz=previous_target, target_xyz=goal,
                    previous_firmware_ms=previous_firmware,
                    write_return_s=write_at):
                observed = True
                break
            sleep(0.05)
        if not observed:
            return {"complete": False, "reason": "trajectory_start_not_confirmed",
                    "last_index": None}
        event_sink.append({"event": "command_effect_verified", "at_s": clock(),
                           "evidence": "fresh_onboard_target_progress",
                           "command": "start_trajectory"})
    flight_started = float(write_at) if write_at is not None else started
    checkpoints = {index: False for index in (0, 2)}  # wp8 and wp18
    knots = np.asarray(trajectory["knots_s"], dtype=float)
    peak_mocap_horizontal_m = 0.0
    while clock() < flight_started + trajectory["duration_s"]:
        elapsed = max(0.0, clock() - flight_started)
        if hasattr(controller, "target_xy_m"):
            controller.target_xy_m = np.array([
                np.interp(elapsed, times, shifted[:, 0]),
                np.interp(elapsed, times, shifted[:, 1]),
            ])
        snapshot = sample("route4_continuous_move")
        failures = controller.check_inflight(snapshot, source="route4:move")
        if failures or controller.failure_code is not None:
            raise RuntimeError(f"route4_inflight_move:{failures or controller.failure_code}")
        actual_value = snapshot.get("local_position_m")
        actual = np.asarray(() if actual_value is None else actual_value, dtype=float)
        if (snapshot.get("pose_valid") is True and snapshot.get("pose_age_s") is not None
                and 0 <= float(snapshot["pose_age_s"]) <= ROUTE4_ENTRY_POSE_MAX_AGE_S
                and actual.shape == (3,) and np.isfinite(actual).all()):
            peak_mocap_horizontal_m = max(peak_mocap_horizontal_m,
                                          float(np.linalg.norm(actual[:2] - base[:2])))
            for anchor_position in checkpoints:
                target_t = knots[anchor_position + 1]
                target = shifted[np.argmin(np.abs(times - target_t))]
                if (target_t - 0.5 <= elapsed <= target_t + 2.0
                        and np.linalg.norm(actual[:2] - target[:2]) <= 0.12):
                    checkpoints[anchor_position] = True
        sleep(0.05)
    final = sample("route4_continuous_finished")
    event_sink.append({"event": "continuous_route_finished", "at_s": clock(),
                       "pose_age_s": final.get("pose_age_s"),
                       "checkpoint_hits": {"wp8": checkpoints[0], "wp18": checkpoints[2]},
                       "peak_mocap_horizontal_m": peak_mocap_horizontal_m,
                       "actual_local_xyz_m": None if final.get("local_position_m") is None
                       else np.asarray(final["local_position_m"], dtype=float).tolist()})
    followed = all(checkpoints.values()) and peak_mocap_horizontal_m >= 0.10
    return {"complete": followed,
            "reason": None if followed else "continuous_route_not_followed_by_mocap",
            "checkpoint_hits": {"wp8": checkpoints[0], "wp18": checkpoints[2]},
            "peak_mocap_horizontal_m": peak_mocap_horizontal_m,
            "last_index": ROUTE_ANCHORS[-1]}
