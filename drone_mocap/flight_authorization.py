from __future__ import annotations

import json
import os
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path


SCHEMA = "drone-mocap.first-lift-authorization.v1"
PROFILE = "first_lift"
OBSERVATION_PROFILE = "hover_convergence_observation"
ROUND_TRIP_PROFILE = "round_trip_10cm"
HOVER_20CM_PROFILE = "hover_20cm"
HEIGHT20_ROUTE_5CM_PROFILE = "height20_round_trip_5cm"
HEIGHT20_ROUTE_2D_PROFILE = "height20_triangle_10x8cm"
HEIGHT20_STRAIGHT_PROFILE = "height20_straight_10cm"
RECORDED_ROUTE4_PROFILE = "squaretrack4_75pct_3d"
WORLD_MISSION_PROFILE = "world_fixed_mission"
OBSERVATION_SCHEMA = "drone-mocap.flight-authorization.v2"


CONDITIONED_PROFILES = {OBSERVATION_PROFILE, ROUND_TRIP_PROFILE,
                        HOVER_20CM_PROFILE, HEIGHT20_ROUTE_5CM_PROFILE,
                        HEIGHT20_ROUTE_2D_PROFILE, HEIGHT20_STRAIGHT_PROFILE,
                        RECORDED_ROUTE4_PROFILE, WORLD_MISSION_PROFILE}


def issue_authorization(path: str | Path, *, session_id: str, lift_m: float,
                        ttl_s: float = 120.0, now_s: float | None = None,
                        profile: str = PROFILE, conditions: dict | None = None) -> dict:
    """Create a short-lived, session-bound authorization artifact."""
    now = time.time() if now_s is None else float(now_s)
    if not session_id or not str(session_id).strip():
        raise ValueError("session_id is required")
    if not 1.0 <= float(ttl_s) <= 300.0:
        raise ValueError("authorization ttl must be between 1 and 300 seconds")
    lift_limit = 0.20 if profile in {HOVER_20CM_PROFILE, HEIGHT20_ROUTE_5CM_PROFILE,
                                    HEIGHT20_ROUTE_2D_PROFILE,
                                    HEIGHT20_STRAIGHT_PROFILE,
                                    RECORDED_ROUTE4_PROFILE, WORLD_MISSION_PROFILE} else 0.12
    if not 0.05 <= float(lift_m) <= lift_limit:
        raise ValueError("authorized lift must remain between 0.05 and 0.12 m")
    if profile not in {PROFILE, *CONDITIONED_PROFILES}:
        raise ValueError("unsupported authorization profile")
    if profile in CONDITIONED_PROFILES and not conditions:
        raise ValueError("conditioned flight requires bound conditions")
    document = {
        "schema": SCHEMA if profile == PROFILE else OBSERVATION_SCHEMA,
        "profile": profile,
        "session_id": str(session_id),
        "lift_m": round(float(lift_m), 6),
        "issued_at_utc": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "issued_at_epoch_s": now,
        "expires_at_epoch_s": now + float(ttl_s),
        "nonce": secrets.token_hex(16),
    }
    if profile in CONDITIONED_PROFILES:
        document["conditions"] = dict(conditions)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    return document


def validate_authorization(path: str | Path, *, session_id: str, lift_m: float,
                           now_s: float | None = None, profile: str = PROFILE,
                           conditions: dict | None = None) -> dict:
    """Read and validate an authorization without consuming it."""
    source = Path(path)
    now = time.time() if now_s is None else float(now_s)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"valid": False, "reason": "authorization_missing", "path": str(source)}
    except (OSError, json.JSONDecodeError) as exc:
        return {"valid": False, "reason": "authorization_invalid_json", "detail": str(exc), "path": str(source)}
    def number(name: str, default: float) -> float:
        try:
            return float(document.get(name, default))
        except (TypeError, ValueError):
            return default

    checks = {
        "schema": document.get("schema") == (SCHEMA if profile == PROFILE else OBSERVATION_SCHEMA),
        "profile": document.get("profile") == profile,
        "session_id": document.get("session_id") == str(session_id),
        "lift_m": abs(number("lift_m", -1.0) - float(lift_m)) <= 1e-6,
        "not_before": number("issued_at_epoch_s", float("inf")) <= now + 1.0,
        "not_expired": now <= number("expires_at_epoch_s", float("-inf")),
        "nonce": isinstance(document.get("nonce"), str) and len(document["nonce"]) >= 16,
    }
    if profile in CONDITIONED_PROFILES:
        checks["conditions"] = bool(conditions) and document.get("conditions") == conditions
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "valid": not failed,
        "reason": None if not failed else "authorization_" + failed[0],
        "checks": checks,
        "path": str(source),
        "document": document,
    }


def consume_authorization(path: str | Path, *, session_id: str, lift_m: float,
                          now_s: float | None = None, profile: str = PROFILE,
                          conditions: dict | None = None) -> dict:
    """Atomically consume a valid authorization so it cannot be reused."""
    validation = validate_authorization(
        path, session_id=session_id, lift_m=lift_m, now_s=now_s,
        profile=profile, conditions=conditions,
    )
    if not validation["valid"]:
        raise PermissionError(validation["reason"])
    source = Path(path)
    consumed = source.with_name(source.name + f".used.{validation['document']['nonce']}")
    try:
        os.replace(source, consumed)
    except FileNotFoundError as exc:
        raise PermissionError("authorization_already_consumed") from exc
    validation["consumed_path"] = str(consumed)
    validation["consumed"] = True
    return validation
