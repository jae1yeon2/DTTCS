"""Short-lived route-4 preparation receipt for a bounded button-time recheck.

The receipt never authorizes motor output. It only permits replacing two
already-completed long observation windows with new three-second windows.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

from .transport import configured_uri
from .nrf_evidence import REGISTRATION


SCHEMA = "drone-mocap.route4-preparation.v1"
MAX_AGE_S = 180.0
FILES = (
    "tools/first_hover_ble.py",
    "drone_mocap/crazyflie_link.py",
    "drone_mocap/crazyflie_ble.py",
    "drone_mocap/crazyflie_radio.py",
    "drone_mocap/transport.py",
    "config/crazyflie_transport.json",
    "drone_mocap/nrf_evidence.py",
    "drone_mocap/recorded_3d_route.py",
    "local/recorded-route4/frame.yaml",
    "config/camera_calibration.yaml",
    "local/recorded-route4/envelope.json",
    "local/recorded-route4/plan.json",
)


def file_hashes(root: Path) -> dict[str, str]:
    """Read exact input bytes; never start hardware or change state."""
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in FILES}


def build_receipt(*, root: Path, report_path: Path, nrf_path: Path,
                  route_preflight: dict, now_s: float | None = None) -> dict:
    """Build a receipt from a recent real motor-free stress/log result.

    Requires: immutable same-device preparation and current route preflight.
    Produces: a JSON-serializable receipt, not flight approval.
    Must not require: an active link, takeoff, or future button click.
    """
    now = time.time() if now_s is None else float(now_s)
    hashes = file_hashes(root)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    preparation = report.get("preparation") or {}
    identity = report.get("software_identity") or {}
    nrf_sha = hashlib.sha256(nrf_path.read_bytes()).hexdigest()
    selection = preparation.get("nrf_evidence_selection") or {}
    checks = {
        "fresh_report": -1.0 <= now - report_path.stat().st_mtime <= 120.0,
        "motor_free_outcome": report.get("outcome") == "prepared_no_flight"
                              and report.get("prepare_only") is True,
        "full_motor_free_windows": report.get("verify_flight_logs") is True
                                   and float((preparation.get("transport_stress") or {}).get(
                                       "duration_s") or 0) >= 30.0
                                   and float((preparation.get("flight_log_window") or {}).get(
                                       "duration_s") or 0) >= 10.0,
        "same_transport_uri": (report.get("final_link_before_cleanup") or {}).get("uri")
                              == configured_uri(root),
        "stress_passed": (preparation.get("transport_stress") or {}).get("passed") is True,
        "flight_log_window_passed": (preparation.get("flight_log_window") or {}).get("passed") is True,
        "paired_logs_passed": (preparation.get("paired_flight_log_window") or {}).get("passed") is True,
        "hl_probe_passed": (preparation.get("high_level_roundtrip_probe") or {}).get("passed") is True,
        "compatibility_passed": (preparation.get("compatibility_contract") or {}).get(
            "flight_critical_ready") is True,
        "current_route_ready": (route_preflight.get("flight_ready") is True
                              or route_preflight.get("unverified_trial_ready") is True)
                              and route_preflight.get("motor_output_sent") is False
                              and route_preflight.get("ble_used") is False,
        "fresh_route_preflight": (isinstance(route_preflight.get("checked_at_unix_s"), (int, float))
                                   and 0 <= now - route_preflight["checked_at_unix_s"] <= 15.0),
        "same_plan": route_preflight.get("plan_sha256") == hashes[FILES[-1]],
        "same_calibration": route_preflight.get("calibration_sha256") == hashes[FILES[-3]],
        "current_software": all(identity.get(label) == hashes[path] for label, path in (
            ("first_hover_ble_sha256", "tools/first_hover_ble.py"),
            ("crazyflie_link_sha256", "drone_mocap/crazyflie_link.py"),
            ("crazyflie_ble_sha256", "drone_mocap/crazyflie_ble.py"),
            ("crazyflie_radio_sha256", "drone_mocap/crazyflie_radio.py"),
            ("transport_config_sha256", "config/crazyflie_transport.json"),
            ("flight_frame_sha256", "local/recorded-route4/frame.yaml"))),
    }
    if nrf_path.resolve() == root.resolve() / REGISTRATION or selection.get("sha256") is not None:
        checks["same_prepared_nrf_evidence"] = (
            selection.get("sha256") == nrf_sha
            and selection.get("source") == str(nrf_path.resolve())
        )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError("route4 preparation incomplete: " + ", ".join(failed))
    return {"schema": SCHEMA, "created_at_epoch_s": now,
            "expires_at_epoch_s": now + MAX_AGE_S,
            "preparation_report": str(report_path.resolve()),
            "preparation_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "nrf_evidence_sha256": nrf_sha,
            "preflight_checked_at_unix_s": route_preflight.get("checked_at_unix_s"),
            "file_sha256": hashes,
            "preparation_checks": checks,
            "button_recheck": {"transport_s": 3.0, "flight_logs_s": 3.0,
                               "fresh_device_battery_pose_estimator_supervisor": True},
            "motor_output_sent": False}


def validate_receipt(*, root: Path, receipt_path: Path, nrf_path: Path,
                     now_s: float | None = None, require_fresh: bool = True) -> dict:
    """Validate a receipt at entry, or its identity after live rechecks.

    Freshness is an entry gate. Once the entry gate has passed, long BLE
    preparation must not make the same receipt expire at the output boundary;
    that boundary instead checks unchanged evidence and fresh device state.
    Requires: a saved receipt and unchanged local inputs.
    Produces: validated receipt or a named failure. Must not require: BLE,
    current pose, estimator, motor output, or future landing.
    """
    now = time.time() if now_s is None else float(now_s)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    report_path = Path(receipt.get("preparation_report") or "")
    created = receipt.get("created_at_epoch_s")
    expires = receipt.get("expires_at_epoch_s")
    issue_time_valid = (isinstance(created, (int, float)) and not isinstance(created, bool)
                        and isinstance(expires, (int, float)) and not isinstance(expires, bool)
                        and math.isfinite(created) and math.isfinite(expires)
                        and created <= now + 1.0
                        and abs(expires - created - MAX_AGE_S) <= 1e-6)
    checks = {
        "schema": receipt.get("schema") == SCHEMA,
        "issue_time_valid": issue_time_valid,
        "fresh": (not require_fresh or
                  (issue_time_valid and now <= expires and now - created <= MAX_AGE_S)),
        "files_unchanged": receipt.get("file_sha256") == file_hashes(root),
        "report_unchanged": (report_path.is_file() and report_path.is_relative_to(
            (root / "artifacts/flight").resolve()) and
            receipt.get("preparation_report_sha256") == hashlib.sha256(report_path.read_bytes()).hexdigest()),
        "nrf_same": receipt.get("nrf_evidence_sha256") == hashlib.sha256(nrf_path.read_bytes()).hexdigest(),
        "checks_passed": all((receipt.get("preparation_checks") or {}).values()),
        "motor_free": receipt.get("motor_output_sent") is False,
        "bounded_recheck": receipt.get("button_recheck") == {
            "transport_s": 3.0, "flight_logs_s": 3.0,
            "fresh_device_battery_pose_estimator_supervisor": True},
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError("route4 preparation receipt invalid: " + ", ".join(failed))
    return receipt
