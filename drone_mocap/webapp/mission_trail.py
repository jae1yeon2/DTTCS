"""Read a completed mission's world trajectory for display only."""

import csv
import json
import math
from pathlib import Path
import re

from ..world_missions import CALIBRATION_FILE, sha


class MissionTrail:
    """Bound and cache archived display data, without touching live state."""

    def __init__(self, root):
        self.root = Path(root)
        self._key = None
        self._value = None

    def read(self, session_id, *, running, limit=3000):
        # Requires: completed session files and the same world calibration.
        # Produces: archived world samples. Must not require a live pose or BLE.
        empty = {"session_id": session_id, "samples": [], "frame_name": "world"}
        if running or not isinstance(session_id, str) or not re.fullmatch(r"WM_[A-Za-z0-9_]+", session_id):
            return {**empty, "reason": "no_completed_session"}
        csv_path = self.root / "recordings" / f"trajectory_{session_id}.csv"
        mission = self.root / "artifacts/flight" / f"{session_id}.mission.json"
        report = mission.with_name(f"{session_id}.json")
        if not all(p.is_file() for p in (csv_path, mission, report)):
            return {**empty, "reason": "recording_missing"}
        try:
            calibration = sha(self.root / CALIBRATION_FILE)
            key = (session_id, calibration, limit,
                   tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in (csv_path, mission)))
        except OSError:
            return {**empty, "reason": "recording_unreadable"}
        if key == self._key:
            return self._value
        try:
            document = json.loads(mission.read_text(encoding="utf-8"))
            if not calibration or document.get("identity", {}).get(CALIBRATION_FILE) != calibration:
                return {**empty, "reason": "calibration_changed"}
            samples = []
            with csv_path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("valid") not in ("1", "True", "true") or row.get("frame_name") != "world":
                        continue
                    try:
                        stamp = float(row["timestamp"])
                        point = [float(row[k]) for k in ("x", "y", "z")]
                    except (KeyError, TypeError, ValueError):
                        continue
                    if stamp <= 0 or not all(math.isfinite(v) for v in [stamp, *point]):
                        continue
                    samples.append({"timestamp_unix_s": stamp, "xyz_m": point})
        except (OSError, ValueError, AttributeError, csv.Error):
            return {**empty, "reason": "recording_unreadable"}
        count = len(samples)
        # Preserve both endpoints; the full-rate file stays untouched.
        if count > limit:
            samples = [samples[i * (count - 1) // (limit - 1)] for i in range(limit)]
        value = {**empty, "samples": samples, "valid_sample_count": count,
                 "calibration_sha256": calibration, "source": str(csv_path.relative_to(self.root)),
                 "reason": None}
        self._key, self._value = key, value
        return value
