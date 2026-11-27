"""Motor-free release check between the web BLE inspector and one-shot CLI."""
from __future__ import annotations

import shutil
import subprocess
import time


def _command(*args: str) -> str:
    result = subprocess.run(args, capture_output=True, text=True, timeout=5, check=False)
    return result.stdout + result.stderr


def ble_connection_present(address: str) -> bool:
    """Check BlueZ and, when available, the actual HCI connection table."""
    info = _command("bluetoothctl", "info", address)
    if "Connected: yes" in info:
        return True
    if shutil.which("hcitool") is not None:
        return address.upper() in _command("hcitool", "con").upper()
    return False


def release_ble_address(address: str, *, timeout_s: float = 10.0,
                        quiet_s: float = 2.0) -> dict:
    """Release only this address, then require a sustained disconnected interval.

    This does not connect, arm, send CRTP packets, or issue motor commands.
    A stuck HCI connection is an error, never a successful handoff.
    """
    was_connected = ble_connection_present(address)
    if was_connected:
        _command("bluetoothctl", "disconnect", address)
    deadline = time.monotonic() + timeout_s
    quiet_since = None
    while time.monotonic() < deadline:
        if ble_connection_present(address):
            quiet_since = None
        else:
            quiet_since = quiet_since or time.monotonic()
            if time.monotonic() - quiet_since >= quiet_s:
                return {"address": address, "released": True,
                        "was_connected": was_connected, "quiet_s": quiet_s}
        time.sleep(0.2)
    raise RuntimeError(f"BlueZ/HCI still holds {address} after BLE release")
