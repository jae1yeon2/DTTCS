from __future__ import annotations

from dataclasses import dataclass


class ActuationBlocked(RuntimeError):
    pass


@dataclass(frozen=True)
class MavlinkSafetyGate:
    """Fail closed until hardware, calibration, and flight-safety approval exist."""

    enabled: bool = False
    send_commands: bool = False

    def require_actuation(self) -> None:
        if not (self.enabled and self.send_commands):
            raise ActuationBlocked(
                "MAVLink actuation is intentionally disabled. Groundwork may receive/simulate only."
            )
