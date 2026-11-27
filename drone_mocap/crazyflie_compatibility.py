"""Version-pinned flight-critical contract for the deployed Crazyflie.

The protocol number is a routing hint, not a firmware version.  This module
keeps device readback, host software, wire semantics, and reference source in
one machine-readable object so current/master documentation can not silently
change protocol-8 behavior.
"""
from __future__ import annotations

from dataclasses import dataclass


POSITION_ONLY_MODE = "MOCAP_POSITION_ONLY"
FULL_POSE_MODE = "MOCAP_FULL_POSE"

FULL_POSE_REQUIREMENTS = (
    "xyz_axis_verified",
    "xyz_sign_verified",
    "world_z_verified",
    "body_axes_verified",
    "yaw_zero_verified",
    "yaw_sign_verified",
    "quaternion_xyzw_verified",
    "quaternion_normalized",
    "dynamic_rotation_verified",
)


@dataclass(frozen=True)
class CompatibilityEvidence:
    protocol_version: int | None
    stm_firmware_version: str | None
    nrf_firmware_version: str | None
    device_type: str | None
    cflib_version: str | None
    transport: str
    ble_framing: str | None = None


def _tag(value: str | None) -> str | None:
    if not value:
        return None
    return str(value).strip().split()[0].rstrip("*")


def build_compatibility_contract(evidence: CompatibilityEvidence) -> dict:
    """Select a reviewed transport/firmware tuple from actual readback."""
    stm_tag = _tag(evidence.stm_firmware_version)
    nrf_tag = _tag(evidence.nrf_firmware_version)
    blockers: list[str] = []
    warnings: list[str] = []
    radio = evidence.transport == "radio"
    expected_protocol = 12 if radio else 8
    expected_tag = "2026.08" if radio else "2024.10"

    if evidence.protocol_version is None:
        blockers.append("CRTP protocol version was not read from the device")
    elif evidence.protocol_version != expected_protocol:
        blockers.append(
            f"CRTP protocol {evidence.protocol_version} has no reviewed contract; expected device protocol {expected_protocol}"
        )
    if stm_tag is None:
        blockers.append("STM firmware version was not read from Platform Service")
    elif stm_tag != expected_tag:
        blockers.append(f"STM firmware {stm_tag!r} does not match the reviewed {expected_tag} source tag")
    if nrf_tag is None:
        blockers.append("nRF firmware version was not captured from the device boot console")
    elif nrf_tag != expected_tag:
        blockers.append(f"nRF firmware {nrf_tag!r} does not match the reviewed {expected_tag} source tag")
    if not evidence.cflib_version:
        blockers.append("installed cflib version is unavailable")
    elif radio and evidence.cflib_version != "0.1.33":
        blockers.append("Radio adapter requires reviewed cflib 0.1.33 SafeLink implementation")
    elif not radio and evidence.cflib_version != "0.1.28":
        warnings.append(
            f"host uses cflib {evidence.cflib_version}; wire behavior must stay inside its protocol<=8 compatibility branch"
        )
    if evidence.transport not in {"ble", "radio"}:
        blockers.append(f"unsupported transport {evidence.transport!r}")

    return {
        "schema": 1,
        "hardware": {
            "device_type": evidence.device_type,
            "expected_family": "Crazyflie 2.1+",
        },
        "device": {
            "stm_firmware": {"actual_version": evidence.stm_firmware_version, "tag": stm_tag},
            "crtp_protocol": evidence.protocol_version,
            "nrf_firmware": {
                "actual_version": evidence.nrf_firmware_version,
                "tag": nrf_tag,
                "readback_source": "STM boot console: NRF51 version",
            },
        },
        "host": {
            "cflib_version": evidence.cflib_version,
            "transport": evidence.transport,
            "radio_implementation": "drone_mocap.crazyflie_radio.CrazyflieRadioDriver" if radio else None,
            "ble_implementation": "drone_mocap.crazyflie_ble.CrazyflieBleDriver",
            "observed_ble_framing": evidence.ble_framing,
        },
        "reference_source": {
            "crazyflie_firmware": {
                "tag": expected_tag,
                "commit": "54f31e243a0b28b67efef5ba20dbb6d9890a5478" if radio else "80ee72ad480a64b2d763cc1077530fc022a359ab",
            },
            "crazyflie2_nrf_firmware": {
                "tag": expected_tag,
                "commit": "884071f9c87978ef75a7c7ec34d46360405662cc" if radio else "a684d896c9c0a42f35ac68b3370cf2069f5829ac",
            },
            "historical_cflib": {
                "version": "0.1.28",
                "commit": "70d10a13a5f61258dd9677a875b85ff32bfae135",
            },
        },
        "wire_contract": {
            "generic_commander": {
                "owner": "cflib API selects packet types by actual CRTP protocol; no host yaw conversion",
                "legacy_packet_types": {"velocity_world": 1, "z_distance": 2, "hover": 5},
                "firmware_yawrate_conversion": "protocol>8 current types" if radio else "firmware negates legacy yawrate",
            },
            "arming": ("CRTP SUPERVISOR port 9 channel 1 command 1 via cflib"
                       if radio else "CRTP PLATFORM port 13 channel 0 command 1"),
            "supervisor_state": "LOG_UINT16 supervisor.info, bits 0..11" if radio else "LOG_UINT16 supervisor.info, bits 0..7",
            "external_position": "LOCALIZATION port 6 channel 0, little-endian <fff>, radio ACK" if radio else "LOCALIZATION port 6 channel 0, little-endian <fff>, one BLE write",
            "external_pose": "generic localization EXT_POSE; not used by this position-only flight path",
            "command_source": "high-level commander only during first lift",
        },
        "mocap_mode": POSITION_ONLY_MODE,
        "complete": not blockers,
        "flight_critical_ready": not blockers,
        "blockers": blockers,
        "warnings": warnings,
    }


def validate_full_pose_evidence(evidence: dict | None) -> tuple[bool, list[str]]:
    values = evidence or {}
    missing = [name for name in FULL_POSE_REQUIREMENTS if values.get(name) is not True]
    return not missing, missing
