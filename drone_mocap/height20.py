"""Pure, capture-time checks for the bounded 20 cm fixed-target experiment.

These checks have no radio access. A missing or invalid observation is never
interpolated, and old monitor rows cannot become new camera captures.
"""
from __future__ import annotations

import math
import hashlib
import json
import csv
from bisect import bisect_left
from statistics import median
from pathlib import Path

import numpy as np

from .flight_frame import GravityAlignedFlightFrame


LIFT_M = 0.20
TAKEOFF_S = 4.0
OBSERVE_S = 5.0
LAND_S = 4.0
ARRIVAL_DEADLINE_S = 8.0
LAND_DEADLINE_S = 13.0


def load_coverage_evidence(path: str | Path, *, frame_sha256: str,
                           envelope_sha256: str,
                           minimum_optical_radius_m: float) -> dict:
    """Require a source-bound motor-free 20 cm coverage record before output.

    This verifies the saved evidence, not physical propeller removal itself;
    the operator must confirm that independent physical prerequisite on site.
    """
    source = Path(path).resolve()
    data = json.loads(source.read_text(encoding="utf-8"))
    if data.get("schema") != "drone-mocap.height20-coverage.v1":
        raise ValueError("20 cm coverage schema missing")
    if (data.get("flight_frame_sha256") != frame_sha256
            or data.get("envelope_sha256") != envelope_sha256):
        raise ValueError("20 cm coverage belongs to different frame/envelope")
    if data.get("propellers_removed") is not True or data.get("motor_output_sent") is not False:
        raise ValueError("20 cm coverage must be a propeller-off no-motor record")
    paths = {}
    for name in ("trajectory", "camera_diagnostics", "flight_frame"):
        item = data.get(name) or {}
        raw_path = item.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(f"20 cm coverage {name} source missing")
        evidence_path = Path(raw_path).resolve()
        if not evidence_path.is_file() or hashlib.sha256(evidence_path.read_bytes()).hexdigest() != item.get("sha256"):
            raise ValueError(f"20 cm coverage {name} source changed or missing")
        paths[name] = evidence_path
    if data["flight_frame"]["sha256"] != frame_sha256:
        raise ValueError("20 cm coverage flight frame changed")
    measures = measure_coverage_sources(
        trajectory=paths["trajectory"], diagnostics=paths["camera_diagnostics"],
        flight_frame=paths["flight_frame"],
        start_unix_s=float(data["start_unix_s"]),
        end_unix_s=float(data["end_unix_s"]),
    )
    stored = data.get("measures") or {}
    for name, actual in measures.items():
        declared = stored.get(name)
        if declared is None or not math.isclose(float(declared), actual, abs_tol=1e-5):
            raise ValueError(f"20 cm coverage {name} does not match source records")
    required = {"valid_pose_ratio": 0.99, "minimum_visible_cameras": 2,
                "maximum_capture_gap_s": 0.25, "peak_local_z_m": 0.17}
    try:
        if (float(measures["valid_pose_ratio"]) < required["valid_pose_ratio"]
                or int(measures["minimum_visible_cameras"]) < required["minimum_visible_cameras"]
                or float(measures["maximum_capture_gap_s"]) > required["maximum_capture_gap_s"]
                or not 0.17 <= float(measures["peak_local_z_m"]) <= 0.23
                or float(measures["confirmed_xy_radius_m"]) < minimum_optical_radius_m):
            raise ValueError("20 cm motor-free coverage measurements do not pass")
    except (KeyError, TypeError) as exc:
        raise ValueError("20 cm coverage measurements incomplete") from exc
    return data


def measure_coverage_sources(*, trajectory: Path, diagnostics: Path,
                             flight_frame: Path, start_unix_s: float,
                             end_unix_s: float) -> dict:
    """Recompute no-motor coverage from synchronized camera and trajectory files.

    Eight 45-degree sectors must actually reach the reported radial bound at
    target height. This is a sampled coverage check, not a continuous optical
    guarantee between samples or proof that propellers were removed.
    """
    if not math.isfinite(start_unix_s) or not math.isfinite(end_unix_s) or end_unix_s - start_unix_s < 8:
        raise ValueError("20 cm coverage window must contain at least eight seconds")
    with trajectory.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    valid_rows = []
    for row in rows:
        try:
            t = float(row["timestamp"])
            p = np.asarray([float(row[key]) for key in ("x", "y", "z")])
            valid = int(row["valid"]) == 1
        except (KeyError, ValueError, TypeError):
            continue
        if start_unix_s <= t <= end_unix_s and valid and np.isfinite(p).all():
            valid_rows.append((t, p))
    valid_rows.sort(key=lambda item: item[0])
    if len(valid_rows) < 100:
        raise ValueError("20 cm coverage has too few valid trajectory samples")
    baseline = [p for t, p in valid_rows if t <= start_unix_s + 1.5]
    if len(baseline) < 10:
        raise ValueError("20 cm coverage needs stationary floor samples at the start")
    origin = np.median(np.asarray(baseline), axis=0)
    if np.max(np.linalg.norm(np.asarray(baseline) - origin, axis=1)) > .01:
        raise ValueError("20 cm coverage floor origin moved during baseline")
    frame = GravityAlignedFlightFrame.load(flight_frame)
    capture_times = [t for t, _ in valid_rows]
    camera_rows = []
    dropped = None
    with diagnostics.open(encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            if event.get("record_type") == "metadata":
                dropped = int(event.get("dropped", -1))
            elif event.get("record_type") == "frame":
                t = event.get("capture_unix_s")
                if t is not None and start_unix_s <= float(t) <= end_unix_s:
                    camera_rows.append(event)
    if dropped != 0 or len(camera_rows) < 100:
        raise ValueError("20 cm coverage camera diagnostics missing or dropped")
    camera_rows.sort(key=lambda item: float(item["capture_unix_s"]))
    accepted = []
    for event in camera_rows:
        t = float(event["capture_unix_s"])
        if not event.get("pose_valid") or int(event.get("visible_cameras", 0)) < 2:
            continue
        index = bisect_left(capture_times, t)
        options = [i for i in (index - 1, index) if 0 <= i < len(valid_rows)]
        if not options:
            continue
        nearest = min(options, key=lambda i: abs(capture_times[i] - t))
        if abs(capture_times[nearest] - t) > .03:
            continue
        accepted.append((t, int(event["visible_cameras"]),
                         frame.position_local(valid_rows[nearest][1], origin)))
    if len(accepted) < 100:
        raise ValueError("20 cm camera and trajectory captures do not match")
    valid_ratio = len(accepted) / len(camera_rows)
    gaps = [b[0] - a[0] for a, b in zip(accepted, accepted[1:])]
    if accepted[0][0] - start_unix_s > .25 or end_unix_s - accepted[-1][0] > .25:
        raise ValueError("20 cm coverage is missing either window edge")
    sectors = [0.0] * 8
    center_count = 0
    for _, _, p in accepted:
        radius = math.hypot(float(p[0]), float(p[1]))
        if .17 <= p[2] <= .23:
            if radius <= .03:
                center_count += 1
            sector = min(7, int((math.atan2(float(p[1]), float(p[0])) + math.pi)
                                / (2 * math.pi) * 8))
            sectors[sector] = max(sectors[sector], radius)
    if center_count < 5 or min(sectors) == 0:
        raise ValueError("20 cm center or all-direction radial coverage is missing")
    local_z = [float(p[2]) for _, _, p in accepted]
    if min(local_z) > .03:
        raise ValueError("20 cm vertical path from the floor is missing")
    return {
        "valid_pose_ratio": round(valid_ratio, 6),
        "minimum_visible_cameras": min(cameras for _, cameras, _ in accepted),
        "maximum_capture_gap_s": round(max(gaps), 6),
        "peak_local_z_m": round(max(local_z), 6),
        "confirmed_xy_radius_m": round(min(sectors), 6),
        "center_height_samples": center_count,
        "matched_capture_samples": len(accepted),
        "camera_capture_samples": len(camera_rows),
    }


class HeightArrival:
    def __init__(self, *, target_z_m: float):
        self.target_z_m = float(target_z_m)
        self.first_capture_s: float | None = None
        self.last_capture_s: float | None = None
        self.samples = 0
        self.first_target_capture_s: float | None = None
        self.reached_at_capture_s: float | None = None

    def observe(self, snapshot: dict, *, takeoff_started_s: float) -> bool:
        capture = snapshot.get("pose_capture_monotonic_s")
        position = snapshot.get("local_position_m")
        age = snapshot.get("pose_age_s")
        if capture is None or position is None or age is None:
            self._reset()
            return False
        try:
            capture = float(capture)
            z = float(position[2])
            age = float(age)
        except (TypeError, ValueError, IndexError):
            self._reset()
            return False
        if self.last_capture_s is not None and capture <= self.last_capture_s:
            return self.reached_at_capture_s is not None
        measured_target_band = (snapshot.get("pose_valid") is True and math.isfinite(capture)
                 and capture >= takeoff_started_s
                 and math.isfinite(z) and 0 <= age <= 0.25
                 and snapshot.get("visible_cameras", 0) >= 2
                 and abs(z - self.target_z_m) <= 0.03)
        if measured_target_band and self.first_target_capture_s is None:
            self.first_target_capture_s = capture
        valid = measured_target_band and capture >= takeoff_started_s + TAKEOFF_S
        if not valid or (self.last_capture_s is not None
                         and capture - self.last_capture_s > 0.10):
            self._reset()
        self.last_capture_s = capture
        if not valid:
            return False
        if self.first_capture_s is None:
            self.first_capture_s = capture
        self.samples += 1
        if capture - self.first_capture_s >= 0.5 and self.samples >= 5:
            self.reached_at_capture_s = capture
        return self.reached_at_capture_s is not None

    def _reset(self) -> None:
        self.first_capture_s = None
        self.last_capture_s = None
        self.samples = 0
        self.reached_at_capture_s = None

    def evidence(self) -> dict:
        return {"target_z_m": self.target_z_m,
                "first_target_capture_s": self.first_target_capture_s,
                "reached_at_capture_s": self.reached_at_capture_s,
                "distinct_samples": self.samples,
                "continuous_s": (None if self.first_capture_s is None
                                 or self.last_capture_s is None else
                                 round(self.last_capture_s - self.first_capture_s, 3))}


def recent_fixed_hold(traces: list[dict], *, end_s: float, target_z_m: float,
                      target_xy=(0.0, 0.0), window_s: float = 2.0) -> dict:
    """Evaluate only records received by ``end_s`` and the last two seconds."""
    selected = []
    seen = set()
    invalid_received = False
    for row in traces:
        received = row.get("monotonic_s")
        capture = row.get("pose_capture_monotonic_s")
        if received is None or not end_s - window_s <= received <= end_s:
            continue
        valid = (row.get("pose_valid") is True
                 and row.get("raw_pose_valid") is not False
                 and not row.get("transient_pose_fallback")
                 and capture is not None
                 and row.get("pose_age_s") is not None
                 and 0 <= row["pose_age_s"] <= 0.25)
        if not valid:
            invalid_received = True
            continue
        if capture in seen or not end_s - window_s <= capture <= end_s:
            continue
        xyz = row.get("local_position_m")
        if xyz is None or len(xyz) < 3 or not all(math.isfinite(float(v)) for v in xyz[:3]):
            invalid_received = True
            continue
        seen.add(capture)
        selected.append((float(capture), tuple(float(v) for v in xyz[:3])))
    selected.sort()
    result = {"passed": False, "sample_count": len(selected),
              "invalid_received": invalid_received, "window_s": window_s,
              "target_xy_m": list(target_xy), "target_z_m": target_z_m}
    if len(selected) < 10:
        return {**result, "reason": "insufficient_new_pose"}
    times = [sample[0] for sample in selected]
    gaps = [b - a for a, b in zip(times, times[1:])]
    if (times[0] > end_s - window_s + 0.25 or times[-1] < end_s - 0.25
            or max(gaps, default=0) > 0.25 or invalid_received):
        return {**result, "reason": "recent_pose_gap_or_invalid",
                "maximum_capture_gap_s": max(gaps, default=0)}
    horizontal = [math.hypot(p[0] - target_xy[0], p[1] - target_xy[1])
                  for _, p in selected]
    vertical = [abs(p[2] - target_z_m) for _, p in selected]
    speeds = []
    for i, (t, p) in enumerate(selected):
        j = i - 1
        while j >= 0 and t - selected[j][0] < 0.15:
            j -= 1
        if j >= 0 and t - selected[j][0] <= 0.30:
            old_t, old_p = selected[j]
            speeds.append(math.hypot(p[0] - old_p[0], p[1] - old_p[1]) / (t - old_t))
    if not speeds:
        return {**result, "reason": "horizontal_speed_unavailable"}
    passed = (max(horizontal) <= 0.04 and max(vertical) <= 0.03
              and max(speeds) <= 0.05)
    return {**result, "passed": passed,
            "reason": None if passed else "recent_hold_outside_tolerance",
            "maximum_horizontal_error_m": max(horizontal),
            "rms_horizontal_error_m": math.sqrt(sum(v*v for v in horizontal)/len(horizontal)),
            "maximum_vertical_error_m": max(vertical),
            "median_horizontal_speed_mps": median(speeds),
            "maximum_horizontal_speed_mps": max(speeds),
            "maximum_capture_gap_s": max(gaps, default=0)}
