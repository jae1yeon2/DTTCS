"""Single source of truth for Crazyflie voltage boundaries.

A new flight still requires 3.40 V. During flight, a fresh voltage at or below
3.00 V aborts in every profile; values above 3.00 V do not trigger the host
voltage boundary. Missing/stale telemetry and non-flying power states remain
separate abort conditions. Firmware power-management behavior is not changed.
"""

FLIGHT_START_MIN_V = 3.40
INFLIGHT_ABORT_BELOW_V = 3.00
RECHARGE_THRESHOLD_V = 3.40
