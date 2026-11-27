"""Pure interpretation of an already captured, read-only BLE status snapshot."""


def inspect_readiness(status: dict) -> dict:
    """Classify base-link evidence without connecting or changing the device.

    Requires: status captured after the bounded diagnostic wait.
    Produces: base-link failure reasons, independent of flight readiness.
    Must not require: marker setup, estimator, preflight, or motor output.
    """
    checks = status.get("checks") or {}
    required = ("crtp_echo", "param_toc", "log_toc", "battery_telemetry")
    missing = [name for name in required if not checks.get(name)]
    error = status.get("error")
    return {
        # cflib's fully_connected callback depends on parameter synchronization.
        # Base readiness is the lower-level transport/TOC/telemetry evidence only.
        "base_connection_ready": bool(status.get("connected")) and not missing and not error,
        "failure_domain": "TRANSPORT" if error or not status.get("connected") else "PROTOCOL" if missing else None,
        "missing_base_checks": missing,
        "error": error,
        "state": status.get("state"),
        "connection_milestones_s": status.get("connection_milestones_s") or {},
    }
