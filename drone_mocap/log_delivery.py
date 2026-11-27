"""Relative firmware-log delivery health for one Crazyflie connection.

Firmware and host clocks have an unknown epoch offset. Differences of their
elapsed times for the same block still reveal growing delivery backlog. This
module deliberately does not claim an absolute one-way latency.
"""
from __future__ import annotations

from collections import deque
from math import isfinite
from statistics import median


WRAP_MS = 1 << 24
# BLE callbacks can arrive a few tens of milliseconds after their nominal
# period without a growing downlink backlog. This grace applies only to the
# diagnostic per-block receive gap; pose, estimator, battery, attitude and
# localization safety freshness limits are checked independently.
HOST_RECEIVE_JITTER_GRACE_S = 0.10


def bounded_relative_delivery_lag(delivery: dict | None, *, limit_s: float) -> bool:
    """Classify only a moderate same-connection log-clock drift as diagnostic.

    Missing samples, invalid clocks, host receive gaps and unknown blockers
    cannot be downgraded. Callers must still check live pose, estimator,
    battery, BLE and localization freshness independently.
    """
    if delivery and delivery.get("ready") is True:
        return True
    if not isinstance(delivery, dict):
        return False
    blockers = delivery.get("blockers")
    blocks = delivery.get("blocks")
    if not isinstance(blockers, list) or not blockers or not isinstance(blocks, dict):
        return False
    for blocker in blockers:
        if not isinstance(blocker, str) or not blocker.endswith(":cumulative_delivery_lag"):
            return False
        block = blocks.get(blocker.rsplit(":", 1)[0])
        if not isinstance(block, dict):
            return False
        try:
            growth = float(block["relative_lag_growth_s"])
        except (KeyError, TypeError, ValueError):
            return False
        if not isfinite(growth) or growth < 0 or growth >= limit_s:
            return False
    return True


class FirmwareLogDelivery:
    def __init__(self) -> None:
        self._blocks: dict[str, dict] = {}

    def reset(self) -> None:
        self._blocks.clear()

    def observe(self, *, block: str, connection_generation: int, event_id: int,
                host_receive_s: float, firmware_ms: int | None,
                clock_epoch: int, clock_transition: str) -> None:
        state = self._blocks.get(block)
        if state is None or state["connection_generation"] != connection_generation:
            state = {
                "connection_generation": connection_generation,
                "first_event_id": event_id, "last_event_id": event_id,
                "first_host_receive_s": host_receive_s,
                "last_host_receive_s": host_receive_s,
                "first_firmware_ms": None, "last_firmware_ms": None,
                "first_offset_s": None, "recent_offsets_s": deque(maxlen=5),
                "maximum_relative_lag_growth_s": 0.0,
                "maximum_host_gap_s": 0.0, "samples": 0,
                "clock_valid": True, "clock_error": None,
            }
            self._blocks[block] = state
        if (firmware_ms is None or clock_transition not in {"normal", "wrap_candidate"}
                or not isinstance(clock_epoch, int) or clock_epoch < 0):
            state["clock_valid"] = False
            state["clock_error"] = clock_transition
            return
        unwrapped_ms = clock_epoch * WRAP_MS + firmware_ms
        if (state["last_firmware_ms"] is not None
                and (unwrapped_ms <= state["last_firmware_ms"]
                     or host_receive_s < state["last_host_receive_s"])):
            state["clock_valid"] = False
            state["clock_error"] = "non_monotonic_firmware_or_host_time"
            return
        if state["samples"]:
            state["maximum_host_gap_s"] = max(
                state["maximum_host_gap_s"], host_receive_s - state["last_host_receive_s"],
            )
        offset_s = host_receive_s - unwrapped_ms / 1000.0
        if state["first_offset_s"] is None:
            state["first_offset_s"] = offset_s
            state["first_firmware_ms"] = unwrapped_ms
        state["recent_offsets_s"].append(offset_s)
        current_growth = max(0.0, median(state["recent_offsets_s"]) - state["first_offset_s"])
        state["maximum_relative_lag_growth_s"] = max(
            state["maximum_relative_lag_growth_s"], current_growth,
        )
        state["last_event_id"] = event_id
        state["last_host_receive_s"] = host_receive_s
        state["last_firmware_ms"] = unwrapped_ms
        state["samples"] += 1

    def snapshot(self, *, now_s: float, expected_period_ms: dict[str, int],
                 maximum_growth_s: float = 0.25,
                 delivery_margin_s: float = 0.50) -> dict:
        blocks = {}
        blockers = []
        for block, period_ms in expected_period_ms.items():
            # A sparse diagnostic block can arrive at a different point within
            # its requested period without indicating a growing BLE backlog.
            # Keep the 250 ms limit for 500 ms-and-faster blocks (including
            # attitude), and cap the slower-block allowance at 400 ms. Fresh
            # host age and the independent flight safety gates still apply.
            block_maximum_growth_s = min(
                0.40, max(maximum_growth_s, period_ms / 2000.0))
            state = self._blocks.get(block)
            if state is None or state["samples"] < 2:
                blocks[block] = {"ready": False, "reason": "insufficient_firmware_samples"}
                blockers.append(f"{block}:insufficient_firmware_samples")
                continue
            recent_offset = median(state["recent_offsets_s"])
            growth = max(0.0, recent_offset - state["first_offset_s"])
            host_age = max(0.0, now_s - state["last_host_receive_s"])
            max_age = period_ms / 1000.0 + delivery_margin_s + HOST_RECEIVE_JITTER_GRACE_S
            fw_span = (state["last_firmware_ms"] - state["first_firmware_ms"]) / 1000.0
            host_span = state["last_host_receive_s"] - state["first_host_receive_s"]
            reasons = []
            if not state["clock_valid"]:
                reasons.append("firmware_clock_invalid")
            # Keep the historical maximum in evidence, but readiness must be
            # allowed to recover when the recent same-block offsets catch up.
            if growth > block_maximum_growth_s:
                reasons.append("cumulative_delivery_lag")
            if host_age > max_age:
                reasons.append("host_receive_gap")
            blocks[block] = {
                "ready": not reasons, "reasons": reasons,
                "connection_generation": state["connection_generation"],
                "first_event_id": state["first_event_id"],
                "last_event_id": state["last_event_id"],
                "samples": state["samples"],
                "first_firmware_ms_unwrapped": state["first_firmware_ms"],
                "last_firmware_ms_unwrapped": state["last_firmware_ms"],
                "host_elapsed_s": round(host_span, 6),
                "firmware_elapsed_s": round(fw_span, 6),
                "relative_lag_growth_s": round(growth, 6),
                "maximum_allowed_growth_s": round(block_maximum_growth_s, 6),
                "maximum_relative_lag_growth_s": round(
                    state["maximum_relative_lag_growth_s"], 6),
                "host_receive_age_s": round(host_age, 6),
                "maximum_host_receive_age_s": round(max_age, 6),
                "maximum_host_gap_s": round(state["maximum_host_gap_s"], 6),
                "firmware_production_rate_hz": (
                    None if fw_span <= 0 else round((state["samples"] - 1) / fw_span, 3)),
                "host_receive_rate_hz": (
                    None if host_span <= 0 else round((state["samples"] - 1) / host_span, 3)),
                "clock_error": state["clock_error"],
            }
            blockers.extend(f"{block}:{reason}" for reason in reasons)
        return {"ready": not blockers, "blockers": blockers, "blocks": blocks,
                "maximum_allowed_growth_s": maximum_growth_s,
                "meaning": "relative same-block host-minus-firmware elapsed drift; not absolute one-way latency"}
