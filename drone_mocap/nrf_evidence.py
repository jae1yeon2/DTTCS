"""Resolve local firmware evidence before any connection or flight preparation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .transport import configured_uri, is_radio


REGISTRATION = Path("config/crazyflie_radio_identity.json")
LEGACY_WINDOW_S = 21600.0
RADIO_WINDOW_S = 604800.0


@dataclass(frozen=True)
class NrfEvidence:
    path: Path
    report: dict
    sha256: str
    registered: bool

    def readback_options(self) -> dict:
        key = "registered_radio_evidence" if self.registered else "evidence_report"
        return {key: self.report}


def _load(path: Path, uri: str) -> tuple[dict, str]:
    raw = path.read_bytes()
    report = json.loads(raw.decode("utf-8"))
    if not isinstance(report, dict) or report.get("uri") != uri:
        raise ValueError("nRF evidence URI does not match the requested aircraft")
    created = datetime.fromisoformat(str(report.get("created_at") or ""))
    if created.tzinfo is None:
        raise ValueError("nRF evidence timestamp must include a timezone")
    link_status = report.get("link_status")
    if not isinstance(link_status, dict):
        raise ValueError("nRF evidence has no boot-console observation")
    tail = str(link_status.get("firmware_console_tail") or "")
    if "NRF51 version" not in tail.replace("\x00", ""):
        raise ValueError("nRF evidence has no measured boot-console version line")
    return report, hashlib.sha256(raw).hexdigest()


def load_nrf_reference(root: Path, path: Path, uri: str, *,
                       now: datetime | None = None, max_age_s: float = LEGACY_WINDOW_S) -> NrfEvidence:
    """Validate a named file. The fixed registration path still needs live CPU-ID proof."""
    root, path = root.resolve(), path.resolve()
    registration = root / REGISTRATION
    registered = path == registration
    if not registered and not path.is_relative_to(root / "artifacts" / "flight"):
        raise ValueError("nRF evidence must be a flight artifact or the configured Radio registration")
    report, digest = _load(path, uri)
    if registered:
        if not is_radio(uri) or uri != configured_uri(root):
            raise ValueError("Radio firmware registration is only valid for the configured Radio URI")
        config_hash = hashlib.sha256((root / "config" / "crazyflie_transport.json").read_bytes()).hexdigest()
        if (report.get("schema") != 1 or not report.get("stm_cpu_id")
                or report.get("transport_sha256") != config_hash):
            raise ValueError("Radio firmware configuration changed; register the current aircraft firmware again")
    else:
        _check_age(report, now, max_age_s)
    return NrfEvidence(path, report, digest, registered)


def _check_age(report: dict, now: datetime | None, max_age_s: float) -> None:
    created = datetime.fromisoformat(report["created_at"])
    age_s = ((now or datetime.now().astimezone()) - created).total_seconds()
    if not -300.0 <= age_s <= max_age_s:
        raise ValueError(f"nRF evidence age {age_s:.1f}s is outside the allowed window")


def load_recent_nrf_evidence(path: Path | None, uri: str, *, now: datetime | None = None,
                             max_age_s: float = LEGACY_WINDOW_S) -> dict | None:
    """Read a boot-only observation. A copied registration still has legacy expiry."""
    if path is None:
        return None
    report, _ = _load(path, uri)
    _check_age(report, now, max_age_s)
    return report


def find_recent_nrf_evidence(directory: Path, uri: str, *, now: datetime | None = None,
                             max_age_s: float | None = None) -> tuple[Path | None, dict | None]:
    window = (RADIO_WINDOW_S if is_radio(uri) else LEGACY_WINDOW_S) if max_age_s is None else max_age_s
    for path in sorted(directory.glob("nrf_evidence_*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            report = load_recent_nrf_evidence(path, uri, now=now, max_age_s=window)
        except (OSError, TypeError, ValueError):
            continue
        return path, report
    return None, None


def select_nrf_evidence(root: Path, uri: str, explicit: Path | None = None, *,
                        max_age_s: float | None = None) -> NrfEvidence | None:
    """Honor a named input or select the configured registration, then a recent observation."""
    window = (RADIO_WINDOW_S if is_radio(uri) else LEGACY_WINDOW_S) if max_age_s is None else max_age_s
    if explicit is not None:
        return load_nrf_reference(root, explicit, uri, max_age_s=window)
    registration = root / REGISTRATION
    if is_radio(uri) and uri == configured_uri(root) and registration.is_file():
        return load_nrf_reference(root, registration, uri, max_age_s=window)
    path, _ = find_recent_nrf_evidence(root / "artifacts" / "flight", uri, max_age_s=window)
    return None if path is None else load_nrf_reference(root, path, uri, max_age_s=window)
