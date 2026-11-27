#!/usr/bin/env python3
"""Read and save the Crazyflie's non-actuating compatibility contract."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drone_mocap.crazyflie_ble import scan_ble_devices
from drone_mocap.crazyflie_link import CrazyflieLink
from drone_mocap.nrf_evidence import LEGACY_WINDOW_S, select_nrf_evidence
from drone_mocap.transport import configured_uri, is_radio


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default=configured_uri(ROOT))
    parser.add_argument("--scan-timeout-s", type=float, default=4.0)
    parser.add_argument("--connect-timeout-s", type=float, default=60.0)
    parser.add_argument("--nrf-evidence", type=Path,
                        help="Recent JSON containing this device's measured boot-console nRF line")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = {
        "schema": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "non_actuating": True,
        "parameter_writes": False,
        "motor_commands": False,
        "radio_scan_during_ble": False,
    }
    link = CrazyflieLink(
        cache_directory=str(ROOT / "artifacts" / "cflib-cache"),
        runtime_parameter_readback=False,
    )
    result = 1
    try:
        uri = args.uri
        nrf = select_nrf_evidence(ROOT, uri, args.nrf_evidence, max_age_s=LEGACY_WINDOW_S)
        if not is_radio(uri):
            devices = [item.to_dict() for item in scan_ble_devices(args.scan_timeout_s)]
            report["discovery"] = devices
            if uri not in {item["uri"] for item in devices}:
                raise RuntimeError("requested Crazyflie is not present in the verified BLE discovery set")
            link.last_ble_scan = {"devices": devices}
        report["uri"] = uri
        link.connect(uri)
        deadline = time.monotonic() + args.connect_timeout_s
        status = link.status()
        ready_states = {"ready"} if is_radio(uri) else {"connected", "ready"}
        while time.monotonic() < deadline and status.get("state") not in ready_states | {"error"}:
            time.sleep(0.1)
            status = link.status()
        if status.get("state") not in ready_states:
            raise RuntimeError(status.get("error") or f"link stopped in state {status.get('state')}")
        if nrf is not None:
            report["nrf_evidence_source"] = str(nrf.path)
        report["compatibility_contract"] = link.read_compatibility_contract(
            **(nrf.readback_options() if nrf else {}),
        )
        report["link_status"] = link.status()
        result = 0 if report["compatibility_contract"]["complete"] else 2
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["link_status"] = link.status()
    finally:
        link.disconnect()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(args.output)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    raise SystemExit(main())
