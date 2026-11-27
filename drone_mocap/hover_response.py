"""Post-flight fixed-target XY response analysis; never drives motor output."""
from __future__ import annotations

from statistics import median

import numpy as np


def analyze_bounded_hover_region(traces: list[dict], *, end_s: float,
                                 target_xy=(0.0, 0.0), target_z_m: float,
                                 window_s: float = 4.0) -> dict:
    """Decide whether a coarse hover region is currently bounded, not precise.

    Uses distinct, genuinely received camera captures. Brief invalid frames do
    not erase later valid data, but a real capture gap, growing orbit, or pose
    jump cannot be hidden by repeated monitor rows. This is route-entry
    evidence only; the independent in-flight monitor remains authoritative.
    """
    selected = {}
    invalid_received = 0
    for trace in traces:
        received = trace.get("monotonic_s")
        if received is None or not end_s - window_s <= received <= end_s:
            continue
        capture = trace.get("pose_capture_monotonic_s")
        xyz = trace.get("local_position_m")
        age = trace.get("pose_age_s")
        if (trace.get("pose_valid") is not True or trace.get("raw_pose_valid") is False
                or trace.get("transient_pose_fallback") or capture is None or xyz is None
                or age is None or not 0 <= age <= 0.25):
            invalid_received += 1
            continue
        try:
            capture = float(capture)
            point = np.asarray(xyz, dtype=float)
        except (TypeError, ValueError):
            invalid_received += 1
            continue
        if (not end_s - window_s <= capture <= end_s or point.shape != (3,)
                or not np.isfinite(point).all()):
            invalid_received += 1
            continue
        selected[capture] = point
    samples = sorted(selected.items())
    result = {"ready": False, "sample_count": len(samples),
              "invalid_received": invalid_received, "window_s": window_s,
              "end_s": end_s, "timestamp_source": "camera_capture_monotonic"}
    if len(samples) < 30:
        return {**result, "reason": "too_few_distinct_captures"}
    times = np.asarray([item[0] for item in samples])
    positions = np.asarray([item[1] for item in samples])
    gaps = np.diff(times)
    maximum_gap = float(np.max(gaps))
    if (times[0] > end_s - window_s + 0.25 or times[-1] < end_s - 0.25
            or maximum_gap > 0.25):
        return {**result, "reason": "incomplete_capture_window",
                "maximum_capture_gap_s": maximum_gap}
    target = np.asarray(target_xy, dtype=float)
    radii = np.linalg.norm(positions[:, :2] - target, axis=1)
    midpoint = (times[0] + times[-1]) / 2
    early = float(np.percentile(radii[times < midpoint], 95))
    late = float(np.percentile(radii[times >= midpoint], 95))
    jumps = np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1)
    center = np.mean(positions[:, :2], axis=0)
    velocities = []
    for index in range(1, len(samples)):
        previous = index - 1
        while previous > 0 and times[index] - times[previous] < 0.15:
            previous -= 1
        dt = times[index] - times[previous]
        if 0.10 <= dt <= 0.30:
            velocities.append(float(np.linalg.norm(
                (positions[index, :2] - positions[previous, :2]) / dt)))
    if not velocities:
        return {**result, "reason": "capture_speed_unavailable"}
    checks = {
        "inside_six_and_half_cm_region": float(np.max(radii)) <= 0.065,
        "region_center_near_target": float(np.linalg.norm(center - target)) <= 0.03,
        "orbit_not_expanding": late <= early + 0.005,
        "height_within_five_cm": float(np.max(np.abs(positions[:, 2] - target_z_m))) <= 0.05,
        "no_four_cm_pose_jump": float(np.max(jumps)) <= 0.04,
        "median_speed_below_half_envelope_limit": float(median(velocities)) <= 0.15,
    }
    return {**result, "ready": all(checks.values()), "checks": checks,
            "reason": None if all(checks.values()) else "bounded_region_check_failed",
            "maximum_capture_gap_s": maximum_gap,
            "maximum_target_radius_m": float(np.max(radii)),
            "early_p95_radius_m": early, "late_p95_radius_m": late,
            "mean_xy_m": center.tolist(), "median_speed_mps": float(median(velocities)),
            "maximum_height_error_m": float(np.max(np.abs(positions[:, 2] - target_z_m))),
            "maximum_adjacent_xy_jump_m": float(np.max(jumps))}


def analyze_recent_fixed_target_response(traces: list[dict], *, end_s: float,
                                         target_xy=(0.0, 0.0),
                                         window_s: float = 2.0) -> dict:
    """Live/replay route-entry decision using only already received captures.

    Historical gaps remain in the full analysis but cannot permanently veto
    a later complete window. Missing or invalid captures are never filled.
    """
    selected = {}
    invalid_received = False
    for trace in traces:
        received = trace.get("monotonic_s")
        if received is None or not end_s - window_s <= received <= end_s:
            continue
        capture = trace.get("pose_capture_monotonic_s")
        xyz = trace.get("local_position_m")
        age = trace.get("pose_age_s")
        if (not trace.get("pose_valid") or trace.get("raw_pose_valid") is False
                or trace.get("transient_pose_fallback") or capture is None or xyz is None
                or age is None or not 0 <= age <= 0.25):
            invalid_received = True
            continue
        try:
            capture = float(capture)
            point = np.asarray(xyz[:3], dtype=float)
        except (TypeError, ValueError, IndexError):
            invalid_received = True
            continue
        if (not end_s - window_s <= capture <= end_s or point.shape != (3,)
                or not np.all(np.isfinite(point))):
            invalid_received = True
            continue
        selected[capture] = point
    samples = sorted(selected.items())
    result = {"classification": "indeterminate", "sample_count": len(samples),
              "window_s": window_s, "end_s": end_s,
              "timestamp_source": "camera_capture_monotonic_received_by_host",
              "invalid_received": invalid_received}
    if len(samples) < 15:
        return {**result, "reason": "too_few_recent_captures"}
    times = np.asarray([t for t, _ in samples])
    positions = np.asarray([p for _, p in samples])
    gaps = np.diff(times)
    max_gap = float(np.max(gaps))
    if (invalid_received or times[0] > end_s - window_s + 0.25
            or times[-1] < end_s - 0.25 or max_gap > 0.25):
        return {**result, "reason": "recent_capture_gap_or_invalid",
                "maximum_capture_gap_s": max_gap}
    errors = np.linalg.norm(positions[:, :2] - np.asarray(target_xy, dtype=float), axis=1)
    velocities = []
    for i, (t, p) in enumerate(samples):
        j = i - 1
        while j >= 0 and t - samples[j][0] < 0.15:
            j -= 1
        if j >= 0 and t - samples[j][0] <= 0.30:
            velocities.append(float(np.linalg.norm((p[:2] - samples[j][1][:2]) /
                                                   (t - samples[j][0]))))
    if not velocities:
        return {**result, "reason": "recent_speed_unavailable"}
    error = float(np.median(errors))
    speed = float(median(velocities))
    steady = error <= 0.04 and speed <= 0.05 and float(np.max(errors)) <= 0.04
    return {**result, "classification": "stable_hold" if steady else "not_settled",
            "reason": None if steady else "recent_position_or_speed_outside_band",
            "late_median_error_m": error, "late_median_speed_mps": speed,
            "maximum_target_error_m": float(np.max(errors)),
            "maximum_capture_gap_s": max_gap,
            "fixed_target_xy_m": list(target_xy)}


def analyze_fixed_target_response(traces: list[dict], *, start_s: float | None,
                                  end_s: float | None, target_xy=(0.0, 0.0)) -> dict:
    """Classify only a measured multi-second window with fixed target/capture times.

    Raw observations remain in the trace/CSV. This summarizes them without
    interpolating missing data or calling a host monitor row a camera capture.
    """
    if start_s is None or end_s is None:
        return {"classification": "indeterminate", "sample_count": 0,
                "timestamp_source": "camera_capture_monotonic",
                "reason": "observation_not_started"}
    target = np.asarray(target_xy, dtype=float)
    samples = []
    seen_capture_times = set()
    for trace in traces:
        t = trace.get("pose_capture_monotonic_s")
        xyz = trace.get("local_position_m")
        age = trace.get("pose_age_s")
        if (t is None or xyz is None or t in seen_capture_times or not start_s <= t <= end_s
                or not trace.get("pose_valid") or age is None or age > 0.25):
            continue
        point = np.asarray(xyz[:3], dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            continue
        seen_capture_times.add(t)
        samples.append((float(t), point))
    samples.sort(key=lambda item: item[0])
    unavailable = {"classification": "indeterminate", "sample_count": len(samples),
                   "timestamp_source": "camera_capture_monotonic", "reason": None}
    if len(samples) < 15:
        return {**unavailable, "reason": "too_few_distinct_capture_samples"}
    times = np.asarray([item[0] for item in samples])
    positions = np.asarray([item[1] for item in samples])
    duration = float(times[-1] - times[0])
    gaps = np.diff(times)
    max_gap = float(np.max(gaps))
    p95_gap = float(np.percentile(gaps, 95))
    # Runtime pose freshness already aborts above 250 ms. A single shorter
    # capture gap must not invalidate five seconds of otherwise dense samples;
    # requiring a 100 ms *maximum* here made R10's measured recovery invisible
    # to the route-entry classifier. Keep dense coverage and both window edges.
    if (duration < 3.0 or p95_gap > 0.10 or max_gap > 0.25
            or times[0] - start_s > 0.25 or end_s - times[-1] > 0.25):
        return {**unavailable, "duration_s": duration, "maximum_capture_gap_s": max_gap,
                "p95_capture_gap_s": p95_gap,
                "reason": "insufficient_continuous_observation"}
    errors = positions[:, :2] - target
    radius = np.linalg.norm(errors, axis=1)
    first_warning = next((i for i, r in enumerate(radius) if r >= 0.06), None)
    maximum_index = int(np.argmax(radius))
    axis = errors[maximum_index] / max(radius[maximum_index], 1e-9)
    signed = errors @ axis
    # Five-sample median is a display/peak detector only, not a safety input.
    smoothed = np.asarray([median(signed[max(0, i - 2):min(len(signed), i + 3)])
                           for i in range(len(signed))])
    extrema = []
    for i in range(1, len(smoothed) - 1):
        if ((smoothed[i] > smoothed[i - 1] and smoothed[i] >= smoothed[i + 1])
                or (smoothed[i] < smoothed[i - 1] and smoothed[i] <= smoothed[i + 1])):
            if abs(smoothed[i]) >= 0.01 and (not extrema or times[i] - extrema[-1]["capture_s"] >= 0.20):
                extrema.append({"capture_s": float(times[i]),
                                "signed_error_m": float(smoothed[i]),
                                "amplitude_m": float(abs(smoothed[i]))})
    velocities = []
    for i in range(len(times)):
        j = i
        while j > 0 and times[i] - times[j] < 0.15:
            j -= 1
        if j < i and 0.10 <= times[i] - times[j] <= 0.30:
            velocities.append((float(times[i]),
                               float(np.linalg.norm((positions[i, :2] - positions[j, :2]) /
                                                    (times[i] - times[j])))))
    late_indices = times >= end_s - 2.0
    late_error = float(np.median(radius[late_indices])) if np.any(late_indices) else None
    late_speeds = [v for t, v in velocities if t >= end_s - 2.0]
    late_speed = float(median(late_speeds)) if late_speeds else None
    classification = "indeterminate"
    reason = "insufficient_signed_peaks_or_velocity"
    alternating = [a for a, b in zip(extrema, extrema[1:])
                   if a["signed_error_m"] * b["signed_error_m"] < 0]
    amplitudes = [peak["amplitude_m"] for peak in extrema]
    if late_speed is not None and late_error is not None:
        if len(alternating) >= 2 and len(amplitudes) >= 3:
            ratios = [b / a for a, b in zip(amplitudes, amplitudes[1:]) if a > 0.01]
            if ratios and median(ratios) < 0.8 and late_error <= 0.04 and late_speed <= 0.05:
                classification, reason = "damped_convergence", None
            elif ratios and 0.8 <= median(ratios) <= 1.15:
                classification, reason = "persistent_oscillation", None
            elif ratios and median(ratios) > 1.15:
                classification, reason = "divergence", None
        elif late_error > 0.04 and late_speed <= 0.05:
            classification, reason = "residual_offset", None
        elif first_warning is not None and radius[-1] > radius[first_warning] * 1.5:
            classification, reason = "divergence", None
        elif late_error <= 0.04 and late_speed <= 0.05 and float(np.max(radius[late_indices])) <= 0.04:
            classification, reason = "stable_hold", None
    return {
        "classification": classification, "reason": reason,
        "timestamp_source": "camera_capture_monotonic", "sample_count": len(samples),
        "duration_s": round(duration, 3), "maximum_capture_gap_s": round(max_gap, 3),
        "p95_capture_gap_s": round(p95_gap, 3),
        "fixed_target_xy_m": target.tolist(),
        "first_warning_capture_s": None if first_warning is None else float(times[first_warning]),
        "maximum_target_error_m": float(radius[maximum_index]),
        "maximum_target_error_capture_s": float(times[maximum_index]),
        "peak_events": extrema, "late_median_error_m": late_error,
        "late_median_speed_mps": late_speed,
        "velocity_window_s": "capture-time finite difference, 0.10-0.30 s",
        "peak_smoother": "five-distinct-sample median; analysis only",
        "airborne_body_floor_video_confirmed": False,
    }
