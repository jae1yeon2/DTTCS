"""Absolute world-mission dispatch inside the existing first_hover BLE owner.

Requires verified trajectory memory, current full-marker pose, authorization
already consumed and the independent safety monitor. Produces measured route
events. The caller retains LAND, descent observation and fresh motor readback.
"""

from __future__ import annotations
import time
import numpy as np

from .recorded_3d_route import fresh_planner_target_progress
from .firmware_feedback import TrajectoryFeedback


def execute_world_mission(
    *,
    trajectory,
    link,
    controller,
    sample,
    event_sink,
    clock=time.monotonic,
    sleep=time.sleep,
):
    if (
        trajectory.get("schema") != "drone-mocap.world-poly4d.v1"
        or trajectory.get("relative_position") is not False
    ):
        raise ValueError("world mission requires an absolute compiled trajectory")
    before = sample("world_mission_before")
    failures = controller.check_inflight(before, source="world_mission:entry")
    if failures or controller.failure_code:
        raise RuntimeError(f"world_mission_entry:{failures or controller.failure_code}")
    if (
        not before.get("pose_valid")
        or before.get("pose_age_s") is None
        or not 0 <= before["pose_age_s"] <= 0.25
    ):
        raise RuntimeError("world_mission_pose_not_fresh")
    position = np.asarray(before.get("local_position_m"), dtype=float)
    first = np.asarray(trajectory["preview_local_xyz_m"][0])
    if (
        position.shape != (3,)
        or not np.isfinite(position).all()
        or np.linalg.norm(position - first) > 0.12
    ):
        raise RuntimeError("world_mission_entry_too_far_from_uploaded_start")
    requested = clock()
    response = link.start_verified_trajectory(
        trajectory_id=trajectory["trajectory_id"],
        payload_sha256=trajectory["payload_sha256"],
        allowed=True,
        relative_position=False,
    )
    event_sink.append(
        {
            "event": "world_mission_start",
            "at_s": requested,
            "response": response,
            "relative_position": False,
            "launch_world_m": trajectory["launch_world_m"],
        }
    )
    if response.get("accepted") is False:
        return {"complete": False, "reason": "trajectory_rejected"}
    write_at = response.get("gatt_write_return_monotonic_s")
    started = requested if write_at is None else float(write_at)
    planner_feedback = TrajectoryFeedback(started, before)
    if response.get("accepted") is not True:
        telemetry = before.get("telemetry") or {}
        previous = [
            telemetry.get(k) for k in ("ctrltarget.x", "ctrltarget.y", "ctrltarget.z")
        ]
        prior_ms = (before.get("telemetry_key_firmware_timestamps_ms") or {}).get(
            "ctrltarget.x"
        )
        goal = trajectory["preview_local_xyz_m"][
            min(len(trajectory["preview_local_xyz_m"]) - 1, 50)
        ]
        verified = False
        until = clock() + 2.0
        while clock() < until:
            snap = sample("world_mission_start_unconfirmed")
            failures = controller.check_inflight(snap, source="world_mission:ack")
            if failures or controller.failure_code:
                raise RuntimeError(
                    f"world_mission_ack:{failures or controller.failure_code}"
                )
            if fresh_planner_target_progress(
                snap,
                previous_xyz=previous,
                target_xyz=goal,
                previous_firmware_ms=prior_ms,
                write_return_s=write_at,
            ):
                verified = True
                break
            sleep(0.05)
        if not verified:
            return {"complete": False, "reason": "trajectory_start_unconfirmed"}
    times = np.asarray(trajectory["preview_times_s"])
    coords = np.asarray(trajectory["preview_local_xyz_m"])
    errors, final, stage_id = [], None, None
    while clock() < started + trajectory["duration_s"]:
        elapsed = max(0.0, clock() - started)
        desired = np.array(
            [np.interp(elapsed, times, coords[:, axis]) for axis in range(3)]
        )
        controller.target_xy_m = desired[:2]
        current = next(
            (i for i, s in enumerate(trajectory["stages"]) if elapsed < s["end_s"]),
            len(trajectory["stages"]) - 1,
        )
        if current != stage_id:
            stage_id = current
            event_sink.append(
                {
                    "event": "world_mission_phase",
                    "at_s": clock(),
                    "index": current,
                    **trajectory["stages"][current],
                }
            )
        snap = sample("world_mission_" + trajectory["stages"][current]["phase"])
        feedback = planner_feedback.observe(snap, clock())
        if feedback is not None:
            event_sink.append(feedback)
        failures = controller.check_inflight(snap, source="world_mission:running")
        if failures or controller.failure_code:
            raise RuntimeError(
                f"world_mission_running:{failures or controller.failure_code}"
            )
        if (
            snap.get("pose_valid")
            and snap.get("pose_age_s") is not None
            and 0 <= snap["pose_age_s"] <= 0.25
        ):
            actual = np.asarray(snap.get("local_position_m"), dtype=float)
            if actual.shape == (3,) and np.isfinite(actual).all():
                error = float(np.linalg.norm(actual - desired))
                errors.append(error)
                final = actual
        # Deviation is measured throughout; no waypoint dwell/arrival loop.
        sleep(0.05)
    final = None  # a historic near-origin sample cannot establish current return
    snap = sample("world_mission_finished")
    feedback = planner_feedback.observe(snap, clock())
    if feedback is not None:
        event_sink.append(feedback)
    if (
        snap.get("pose_valid")
        and snap.get("pose_age_s") is not None
        and 0 <= snap["pose_age_s"] <= 0.25
    ):
        final = np.asarray(snap.get("local_position_m"), dtype=float)
    returned = bool(
        final is not None
        and final.shape == (3,)
        and np.isfinite(final).all()
        and np.linalg.norm(final - coords[-1]) <= 0.12
    )
    result = {
        "complete": bool(errors) and returned,
        "execution_finished": True,
        "firmware_planner": planner_feedback.summary(),
        "path_tracking_verified": False,
        "completion_scope": "trajectory time elapsed and fresh return observed; not waypoint accuracy certification",
        "executed_duration_s": clock() - started,
        "return_observed": returned,
        "rmse_m": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "error_p95_m": float(np.percentile(errors, 95)) if errors else None,
        "error_max_m": max(errors) if errors else None,
        "reason": None if errors and returned else "return_not_observed",
    }
    event_sink.append({"event": "world_mission_finished", "at_s": clock(), **result})
    return result
