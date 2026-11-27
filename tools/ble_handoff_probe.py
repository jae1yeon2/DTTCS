"""No-motor BLE advertisement check for the web-to-flight-CLI handoff."""
from __future__ import annotations

import asyncio
import sys

from bleak import BleakScanner


async def main(address: str) -> int:
    device = await BleakScanner.find_device_by_address(address, timeout=7.0)
    if device is None:
        print(f"Crazyflie {address} was not found in a fresh BLE scan")
        return 1
    print(f"Crazyflie BLE advertisement found: {device.address}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1])))
