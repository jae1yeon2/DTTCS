from __future__ import annotations

import threading
import time
import struct
import hashlib
import re
import math
from collections import deque
from datetime import datetime
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Callable, Iterable

from .crazyflie_compatibility import (
    CompatibilityEvidence,
    build_compatibility_contract,
    validate_full_pose_evidence,
)
from .battery_policy import FLIGHT_START_MIN_V, RECHARGE_THRESHOLD_V
from .log_delivery import FirmwareLogDelivery
from .transport import is_radio, RADIO_FLIGHT_LOG_PERIODS_MS
from .firmware_feedback import FreshSupervisorQuery
from .external_pose import normalized_quaternion


FLIGHT_LOG_PERIODS_MS = {
    # SQ4_TRIAL_MF_20260929_221727: 10.18 requested packets/s produced
    # 0.57-0.83 s of same-connection downlink backlog within 10 s. Keep the
    # safety-critical attitude, position and battery/height rates, and pack
    # motors with planner targets and power/supervisor state with battery.
    # Four unfragmented blocks now request 9.25 packets/s. This is only a
    # candidate until the same motor-free load proves no growing backlog.
    "attitude_pair": 250,
    "position_pair": 500,
    "output_safety": 800,
    "battery_height": 500,
}


@dataclass(frozen=True)
class CrazyflieRadioStatus:
    cflib_version: str | None
    interfaces: tuple[tuple[str, str], ...]
    ready: bool
    reason: str | None

    def to_dict(self) -> dict:
        return asdict(self)


class HighLevelCommandRejected(RuntimeError):
    """A matched firmware rejection, distinct from an uncertain send/timeout."""

    def __init__(self, result: dict):
        self.result = dict(result)
        super().__init__(f"{result['name']} rejected by firmware: errno={result['result_code']}")


class DirectParamTransaction:
    """Bounded PARAM request/response path that cannot wedge cflib's queue."""

    READ_CHANNEL = 1
    WRITE_CHANNEL = 2

    def __init__(self, cf):
        self.cf = cf
        self.lock = threading.Lock()

    def _packet(self, element, channel: int, value=None):
        from cflib.crtp.crtpstack import CRTPPacket, CRTPPort

        packet = CRTPPacket()
        packet.set_header(CRTPPort.PARAM, channel)
        id_format = "<H" if self.cf.param._useV2 else "<B"
        packet.data = struct.pack(id_format, element.ident)
        if channel == self.WRITE_CHANNEL:
            numeric = float(value) if element.pytype in {"<f", "<d"} else int(value)
            packet.data += struct.pack(element.pytype, numeric)
        return packet

    def request(self, element, *, value=None, timeout_s: float = 1.5, retries: int = 3):
        """Read or write one TOC element and return its device response."""
        from cflib.crtp.crtpstack import CRTPPort

        channel = self.READ_CHANNEL if value is None else self.WRITE_CHANNEL
        id_size = 2 if self.cf.param._useV2 else 1
        ident = struct.pack("<H" if id_size == 2 else "<B", element.ident)
        with self.lock:
            last_error = None
            for attempt in range(1, int(retries) + 1):
                ready = threading.Event()
                response = {}

                def callback(packet):
                    if packet.channel != channel or bytes(packet.data[:id_size]) != ident:
                        return
                    offset = id_size + (1 if channel == self.READ_CHANNEL and id_size == 2 else 0)
                    try:
                        observed = struct.unpack(element.pytype, bytes(packet.data[offset:]))[0]
                    except (struct.error, ValueError) as exc:
                        response["error"] = exc
                    else:
                        response["value"] = observed
                    ready.set()

                self.cf.add_port_callback(CRTPPort.PARAM, callback)
                started = time.monotonic()
                try:
                    self.cf.send_packet(self._packet(element, channel, value))
                    if ready.wait(float(timeout_s)):
                        if "error" in response:
                            raise RuntimeError(f"invalid PARAM response: {response['error']}")
                        observed = response["value"]
                        values = self.cf.param.values
                        values.setdefault(element.group, {})[element.name] = str(observed)
                        return {
                            "value": observed,
                            "attempt": attempt,
                            "elapsed_s": round(time.monotonic() - started, 3),
                            "channel": "read" if channel == self.READ_CHANNEL else "write",
                        }
                    last_error = TimeoutError(f"PARAM id {element.ident} reply timeout")
                finally:
                    self.cf.remove_port_callback(CRTPPort.PARAM, callback)
            raise last_error or TimeoutError(f"PARAM id {element.ident} failed")


def installed_cflib_version() -> str | None:
    try:
        return version("cflib")
    except PackageNotFoundError:
        return None


def scan_crazyflie_interfaces(
    scanner: Callable[[], Iterable[tuple[str, str]]] | None = None,
) -> CrazyflieRadioStatus:
    installed = installed_cflib_version()
    if installed is None:
        return CrazyflieRadioStatus(None, (), False, "cflib is not installed in this Python environment")
    try:
        if scanner is None:
            import cflib.crtp

            cflib.crtp.init_drivers(enable_debug_driver=False)
            scanner = cflib.crtp.scan_interfaces
        interfaces = tuple((str(uri), str(description)) for uri, description in scanner())
    except Exception as exc:
        return CrazyflieRadioStatus(installed, (), False, f"{type(exc).__name__}: {exc}")
    if not interfaces:
        return CrazyflieRadioStatus(installed, (), False, "no Crazyflie interfaces found")
    return CrazyflieRadioStatus(installed, interfaces, True, None)


class CrazyflieLink:
    """Long-lived cflib adapter with no implicit connection or command output."""

    _PARAM_ALIASES = {
        "activeMarker.front": ("front", "font"),
        "activeMarker.back": ("back", "bck"),
        "activeMarker.left": ("left", "lft"),
        "activeMarker.right": ("right", "rght"),
        "activeMarker.mode": ("mode", "mde"),
        "activeMarker.poll": ("poll", "pll"),
        "deck.bcActiveMarker": ("bcActiveMarker", "bcActiveMrker"),
        "led.bitmask": ("bitmask",),
        "kalman.resetEstimation": ("resetEstimation", "resetEsimation"),
        "stabilizer.estimator": ("estimator", "estmator"),
        "stabilizer.controller": ("controller", "conroller"),
        "commander.enHighLevel": ("enHighLevel", "enHihLevel"),
    }
    _BLE_REQUIRED_PARAMETERS = (
        "activeMarker.front",
        "activeMarker.back",
        "activeMarker.left",
        "activeMarker.right",
        "activeMarker.mode",
    )
    _PARAM_TYPE_CODES = {
        "int8_t": 0x00,
        "int16_t": 0x01,
        "int32_t": 0x02,
        "int64_t": 0x03,
        "float": 0x06,
        "double": 0x07,
        "uint8_t": 0x08,
        "uint16_t": 0x09,
        "uint32_t": 0x0A,
        "uint64_t": 0x0B,
    }

    def __init__(self, *, cache_directory: str = "./artifacts/cflib-cache", battery_policy: dict | None = None,
                 runtime_parameter_readback: bool = False):
        self.cache_directory = cache_directory
        policy = battery_policy or {}
        self.battery_telemetry_max_age_s = float(policy.get("telemetry_max_age_s", 3.0))
        self.battery_flight_start_min_v = float(policy.get("flight_start_min_v", FLIGHT_START_MIN_V))
        self.battery_recharge_v = float(policy.get("recharge_v", RECHARGE_THRESHOLD_V))
        self.battery_low_v = float(policy.get("firmware_low_v", 3.2))
        self.battery_critical_v = float(policy.get("firmware_critical_v", 3.0))
        self._lock = threading.RLock()
        # Serialize parameter transactions without blocking cflib's incoming
        # thread, whose telemetry callbacks need _lock before PARAM replies.
        self._parameter_lock = threading.RLock()
        self._cf = None
        self._log_configs = []
        self._drivers_initialized = False
        self.state = "disconnected"
        self.uri: str | None = None
        self.error: str | None = None
        self.telemetry: dict[str, float] = {}
        self.telemetry_timestamp: float | None = None
        self.telemetry_key_timestamps: dict[str, float] = {}
        # Raw 24-bit firmware log clock. Diagnostic only: host receive times
        # above remain the sole input to freshness and safety predicates.
        self.telemetry_key_firmware_timestamps_ms: dict[str, int] = {}
        self.connection_started_monotonic: float | None = None
        self.connected_monotonic: float | None = None
        self.ready_monotonic: float | None = None
        self.last_ble_scan: dict | None = None
        self.active_marker_profile: str | None = None
        self.airframe_led_profile: str | None = None
        self._telemetry_started = False
        self._param_sync_mode = "standard"
        self._runtime_param_thread: threading.Thread | None = None
        self._connection_milestones: dict[str, float] = {}
        self.last_parameter_transaction: dict | None = None
        self._direct_param: DirectParamTransaction | None = None
        self._crtp_echo_verified = False
        self._ble_latency_sampling_stopped = False
        self._command_lock = threading.Lock()
        self._platform_version_lock = threading.Lock()
        self.last_high_level_command: dict | None = None
        self.last_high_level_handoff: dict | None = None
        self._verified_trajectory: dict | None = None
        self._trajectory_transfer_evidence: dict | None = None
        self._console_tail = ""
        self._console_partial = ""
        self._kalman_out_of_bounds_count = 0
        self._kalman_out_of_bounds_last_monotonic: float | None = None
        self._kalman_reset_baseline_count = 0
        self._stm_firmware_version: str | None = None
        self._nrf_firmware_version: str | None = None
        self._live_nrf_boot_evidence: dict | None = None
        self._registered_nrf_source: bool = False
        self._device_type: str | None = None
        self._high_level_command_events: list[dict] = []
        self._high_level_response_events: deque[dict] = deque(maxlen=512)
        self._high_level_response_dropped = 0
        self._high_level_response_sequence = 0
        self._high_level_command_sequence = 0
        self._high_level_command_dropped = 0
        self._high_level_waiters: dict[int, threading.Event] = {}
        self._high_level_callback_cf = None
        self._connection_generation = 0
        self._supervisor_query_lock = threading.Lock()
        self._supervisor_query = None
        self._supervisor_query_events = deque(maxlen=128)
        self.external_pose_mode = 'position'
        self._log_receive_events: deque[dict] = deque(maxlen=16384)
        self._log_receive_dropped = 0
        self._log_receive_sequence = 0
        self.telemetry_key_event_ids: dict[str, int] = {}
        self._log_clock_by_block: dict[str, tuple[int, int]] = {}
        self._log_delivery = FirmwareLogDelivery()
        self._archived_wire_events: deque[dict] = deque(maxlen=65536)
        self._archived_wire_dropped = 0
        self._archived_wire_driver_ids: set[int] = set()
        self.runtime_parameter_readback = bool(runtime_parameter_readback)

    def scan(self) -> CrazyflieRadioStatus:
        with self._lock:
            if self._cf is not None and (self.uri or "").lower().startswith("ble://"):
                raise RuntimeError("radio/interface scan is forbidden while the BLE flight link is open")
        return scan_crazyflie_interfaces()

    def scan_ble(self, timeout_s: float = 6.0) -> dict:
        from .crazyflie_ble import scan_ble_devices

        with self._lock:
            if self._cf is not None:
                raise RuntimeError("BLE scan is forbidden while a Crazyflie link is open")

        try:
            devices = [item.to_dict() for item in scan_ble_devices(timeout_s)]
            result = {
                "transport": "ble",
                "cflib_version": installed_cflib_version(),
                "devices": devices,
                "interfaces": [(item["uri"], f'{item["name"]} · RSSI {item["rssi"]} dBm') for item in devices],
                "ready": bool(devices),
                "reason": None if devices else "no advertisement with the official Crazyflie service UUID was found",
            }
        except Exception as exc:
            result = {"transport": "ble", "cflib_version": installed_cflib_version(), "devices": [], "interfaces": [], "ready": False, "reason": f"{type(exc).__name__}: {exc}"}
        self.last_ble_scan = result
        return result

    def connect(self, uri: str, *, verify_gatt_on_connect: bool = False) -> dict:
        with self._lock:
            if not uri:
                raise ValueError("Crazyflie URI is required")
            if self._cf is not None:
                if self.uri == uri:
                    return self.status()
                raise RuntimeError("disconnect the current Crazyflie before changing URI")
            if uri.lower().startswith("ble://"):
                candidates = {
                    str(item.get("uri")) for item in (self.last_ble_scan or {}).get("devices", [])
                }
                if uri not in candidates and not verify_gatt_on_connect:
                    raise PermissionError("BLE device must be discovered before connecting")
                # The bounded tool may connect directly to its explicit URI.
                # CrazyflieBleDriver._connect_async validates the real service
                # and all three CRTP characteristics BEFORE accepting packets.
                # No fabricated scan result or service verification is used.
            try:
                import cflib.crtp
                from cflib.crazyflie import Crazyflie

                if not self._drivers_initialized:
                    cflib.crtp.init_drivers(enable_debug_driver=False)
                    self._drivers_initialized = True
                if uri.lower().startswith("ble://"):
                    from .crazyflie_ble import register_ble_driver

                    register_ble_driver()
                elif is_radio(uri):
                    from .crazyflie_radio import register_radio_driver
                    register_radio_driver()
                cf = Crazyflie(rw_cache=self.cache_directory)
                if uri.lower().startswith("ble://"):
                    # cflib normally serially requests every parameter value
                    # after the Param TOC.  That is useful for a desktop
                    # inspector but needlessly occupies the BLE bridge for the
                    # small runtime control surface used here.  Keep cflib and
                    # its TOC cache intact, but request only the parameters the
                    # application reads/writes.  Do not fake _initialized.
                    self._param_sync_mode = "targeted" if self.runtime_parameter_readback else "on-demand"
                    if self.runtime_parameter_readback:
                        cf.param.request_update_of_all_params = lambda: self._request_ble_runtime_parameters(cf)
                    else:
                        # The one-shot flight orchestrator reads/writes only
                        # parameters needed by its current stage. Avoid a
                        # second background queue competing for BLE downlink.
                        cf.param.request_update_of_all_params = lambda: None
                else:
                    self._param_sync_mode = "standard"
                cf.connected.add_callback(self._on_connected)
                cf.link_established.add_callback(self._on_link_established)
                cf.fully_connected.add_callback(self._on_fully_connected)
                cf.disconnected.add_callback(self._on_disconnected)
                cf.connection_failed.add_callback(self._on_connection_failed)
                cf.connection_lost.add_callback(self._on_connection_lost)
                console = getattr(cf, "console", None)
                received = getattr(console, "receivedChar", None)
                if received is not None:
                    received.add_callback(self._on_console_text)
                self._cf = cf
                self._connection_generation += 1
                # Keep previous-generation evidence across the one allowed
                # communication-only cleanup reconnect. Generation numbers
                # prevent any old response from satisfying a new command.
                self._high_level_waiters.clear()
                self._high_level_callback_cf = None
                self.telemetry_key_event_ids.clear()
                self._log_clock_by_block.clear()
                self._log_delivery.reset()
                self.uri = uri
                self.state = "connecting"
                self.error = None
                self.connection_started_monotonic = time.monotonic()
                self._connection_milestones = {"connect_requested": self.connection_started_monotonic}
                self.connected_monotonic = None
                self.ready_monotonic = None
                self._telemetry_started = False
                self.telemetry_key_timestamps = {}
                self.telemetry_key_firmware_timestamps_ms = {}
                self.telemetry_key_event_ids = {}
                self.last_parameter_transaction = None
                self._direct_param = None
                self._crtp_echo_verified = False
                self._ble_latency_sampling_stopped = False
                self.last_high_level_command = None
                self._verified_trajectory = None
                self._console_tail = ""
                self._console_partial = ""
                self._kalman_out_of_bounds_count = 0
                self._kalman_out_of_bounds_last_monotonic = None
                self._kalman_reset_baseline_count = 0
                self._stm_firmware_version = None
                self._nrf_firmware_version = None
                self._live_nrf_boot_evidence = None
                self._registered_nrf_source = False
                self._device_type = None
            except Exception as exc:
                self._cf = None
                self.state = "error"
                self.error = f"{type(exc).__name__}: {exc}"
                return self.status()
        # Opening BLE can invoke callbacks on another thread. Never wait for
        # the transport while holding the lock those callbacks acquire.
        try:
            cf.open_link(uri)
        except Exception as exc:
            self._on_connection_failed(uri, f"{type(exc).__name__}: {exc}")
        return self.status()

    def disconnect(self) -> dict:
        with self._lock:
            cf = self._cf
        if cf is not None and self._high_level_callback_cf is cf:
            try:
                from cflib.crtp.crtpstack import CRTPPort
                cf.remove_port_callback(CRTPPort.SETPOINT_HL, self._on_high_level_response)
            except Exception:
                pass
            self._high_level_callback_cf = None
        if cf is not None:
            # Requires only the current cf object, not ready/flight state.
            # cflib stops latency in the disconnected callback, AFTER driver
            # close. Join the ping producer first so it cannot write to a
            # closed Radio link. Do not hold our state lock while joining.
            statistics = getattr(cf, 'link_statistics', None)
            if statistics is not None:
                try:
                    statistics.stop()
                except Exception as exc:
                    with self._lock:
                        self.error = f"statistics stop: {type(exc).__name__}: {exc}"
            # cflib clears cf.link before invoking disconnected callbacks.
            # Retain the driver until its final receive evidence is archived.
            closing_driver = getattr(cf, 'link', None)
            try:
                cf.close_link()
            except Exception as exc:
                with self._lock:
                    self.error = f"{type(exc).__name__}: {exc}"
            self._archive_wire_evidence(cf, driver=closing_driver)
        with self._lock:
            self._cf = None
            self._verified_trajectory = None
            self._direct_param = None
            self._log_configs = []
            self.state = "disconnected"
            self.uri = None
            self.telemetry = {}
            self.telemetry_timestamp = None
            self.telemetry_key_timestamps = {}
            self.telemetry_key_firmware_timestamps_ms = {}
            self.telemetry_key_event_ids = {}
            self._telemetry_started = False
            self._crtp_echo_verified = False
            self._ble_latency_sampling_stopped = False
        return self.status()

    def status(self) -> dict:
        with self._lock:
            age = None if self.telemetry_timestamp is None else max(0.0, time.monotonic() - self.telemetry_timestamp)
            cf = self._cf
            link_details = {}
            latency = None
            protocol_version = None
            param_toc_count = 0
            param_value_count = 0
            log_toc_count = 0
            device_parameters = {}
            if cf is not None:
                try:
                    link_details = dict(cf.link.get_status() or {}) if cf.link is not None else {}
                except Exception:
                    link_details = {}
                try:
                    latency = float(cf.link_statistics.latency.latency)
                except Exception:
                    latency = None
                if latency is not None and latency > 0:
                    self._crtp_echo_verified = True
                try:
                    protocol_version = int(cf.platform.get_protocol_version())
                except Exception:
                    protocol_version = None
                param_toc_count = self._toc_count(getattr(cf, "param", None))
                log_toc_count = self._toc_count(getattr(cf, "log", None))
                values = getattr(getattr(cf, "param", None), "values", {})
                if isinstance(values, dict):
                    param_value_count = sum(
                        len(group_values)
                        for group_values in values.values()
                        if isinstance(group_values, dict)
                    )
                # Publish canonical names while retaining aliases observed on
                # the current legacy-framed link.  Transport counters now
                # distinguish measured PID/reassembly failures from this
                # compatibility mapping.
                for complete_name, aliases in self._PARAM_ALIASES.items():
                    group = complete_name.split(".", 1)[0]
                    group_values = values.get(group, {}) if isinstance(values, dict) else {}
                    for alias in aliases:
                        if alias in group_values:
                            device_parameters[complete_name] = group_values[alias]
                            break
                required_values_ready = all(name in device_parameters for name in self._BLE_REQUIRED_PARAMETERS)
                connected_for = 0.0 if self.connection_started_monotonic is None else time.monotonic() - self.connection_started_monotonic
                if (
                    self._param_sync_mode == "targeted"
                    and
                    self.state in {"link", "connected"}
                    and connected_for >= 2.0
                    and param_toc_count > 0
                    and log_toc_count > 0
                    and required_values_ready
                    and "runtime_param_readback_complete" in self._connection_milestones
                ):
                    self.state = "ready"
                    self.ready_monotonic = time.monotonic()
                    self._connection_milestones.setdefault("runtime_params_ready", self.ready_monotonic)
                    self._start_telemetry_locked()
                if self.state in {"connected", "ready"}:
                    self._stop_ble_latency_sampling_locked()
            transport = "ble" if (self.uri or "").lower().startswith("ble://") else "radio"
            # cflib can clear cf.link before the loss callback has updated our
            # state. Never report a stale "connected" snapshot in that gap.
            transport_connected = link_details.get("connected") is True
            battery = self._battery_status(age)
            compatibility = self.compatibility_contract(
                protocol_version=protocol_version,
                transport=transport,
                link_details=link_details,
            )
            return {
                "state": self.state,
                "connected": self.state in {"link", "connected", "ready"} and transport_connected,
                "transport_connected": transport_connected,
                "uri": self.uri,
                "error": self.error,
                "cflib_version": installed_cflib_version(),
                "telemetry": dict(self.telemetry),
                "telemetry_age_s": None if age is None else round(age, 3),
                "telemetry_key_age_s": {
                    key: round(max(0.0, time.monotonic() - timestamp), 3)
                    for key, timestamp in self.telemetry_key_timestamps.items()
                },
                "battery": battery,
                "transport": transport,
                "link": link_details,
                # Successful upload already returns full detail to the run
                # report. Keep frequent status polls small; failures retain
                # individual attempts for the final error snapshot.
                "trajectory_transfer": (None if self._trajectory_transfer_evidence is None else
                    {k: v for k, v in self._trajectory_transfer_evidence.items()
                     if not self._trajectory_transfer_evidence.get('complete')
                     or k not in {'transactions', 'attempts'}}),
                "latency_p95_ms": None if latency is None else round(latency, 3),
                "latency_sampling_active": transport != "ble" or not self._ble_latency_sampling_stopped,
                "protocol_version": protocol_version,
                "compatibility_contract": compatibility,
                "param_toc_count": param_toc_count,
                "param_value_count": param_value_count,
                "param_value_coverage": None if not param_toc_count else round(param_value_count / param_toc_count, 4),
                "param_sync_mode": self._param_sync_mode,
                "runtime_parameter_count": len(device_parameters),
                "log_toc_count": log_toc_count,
                "device_parameters": device_parameters,
                "active_marker_profile": self.active_marker_profile,
                "airframe_led_profile": self.airframe_led_profile,
                "last_parameter_transaction": self.last_parameter_transaction,
                "last_high_level_handoff": self.last_high_level_handoff,
                "last_high_level_command": self.last_high_level_command,
                "firmware_console_tail": self._console_tail,
                "kalman_out_of_bounds_count": self._kalman_out_of_bounds_count,
                "kalman_out_of_bounds_last_monotonic": self._kalman_out_of_bounds_last_monotonic,
                "connection_milestones_s": {
                    name: round(timestamp - self.connection_started_monotonic, 3)
                    for name, timestamp in self._connection_milestones.items()
                } if self.connection_started_monotonic is not None else {},
                "connect_elapsed_s": None if self.connection_started_monotonic is None else round(time.monotonic() - self.connection_started_monotonic, 3),
                "link_established_s": None if self.connected_monotonic is None or self.connection_started_monotonic is None else round(self.connected_monotonic - self.connection_started_monotonic, 3),
                "fully_connected_s": None if self.ready_monotonic is None or self.connection_started_monotonic is None else round(self.ready_monotonic - self.connection_started_monotonic, 3),
                "checks": {
                    "crtp_echo": self._crtp_echo_verified,
                    "param_toc": param_toc_count > 0,
                    "log_toc": log_toc_count > 0,
                    "battery_telemetry": bool(battery["fresh"] and battery["voltage_v"] is not None),
                    "compatibility_contract": compatibility["flight_critical_ready"],
                },
            }

    def compatibility_contract(self, *, protocol_version: int | None = None,
                               transport: str | None = None,
                               link_details: dict | None = None) -> dict:
        """Return the cached, device-specific wire contract without I/O."""
        with self._lock:
            cf = self._cf
            uri = self.uri
            stm = self._stm_firmware_version
            nrf = self._nrf_firmware_version
            device_type = self._device_type
            registered_nrf = self._registered_nrf_source
        if protocol_version is None and cf is not None:
            try:
                protocol_version = int(cf.platform.get_protocol_version())
            except Exception:
                protocol_version = None
        resolved_transport = transport or ("ble" if (uri or "").lower().startswith("ble://") else "radio")
        details = link_details or {}
        contract = build_compatibility_contract(CompatibilityEvidence(
            protocol_version=protocol_version,
            stm_firmware_version=stm,
            nrf_firmware_version=nrf,
            device_type=device_type,
            cflib_version=installed_cflib_version(),
            transport=resolved_transport,
            ble_framing=details.get("framing"),
        ))
        if registered_nrf:
            contract["device"]["nrf_firmware"]["readback_source"] = "registered boot readback; live STM CPU ID matched"
        contract['external_input_mode'] = self.external_pose_mode
        if self.external_pose_mode in {'full', 'validate'}:
            contract['mocap_mode'] = 'MOCAP_FULL_POSE'
            contract['wire_contract']['external_pose'] = (
                'LOCALIZATION port 6 channel 1, type 8, little-endian <B7f>; '
                'XYZ and normalized xyzw share capture timestamp and latest-only Radio queue')
        # Device/protocol compatibility does not certify optical orientation.
        contract['full_pose_validation_required'] = self.external_pose_mode == 'full'
        contract['motor_free_pose_validation'] = self.external_pose_mode == 'validate'
        return contract

    def _request_platform_string(self, command: int, *, timeout_s: float = 2.0) -> str:
        """Read a Platform Service version string with exact reply matching."""
        from cflib.crtp.crtpstack import CRTPPacket, CRTPPort

        with self._lock:
            cf = self._cf
            state = self.state
        if cf is None or state not in {"connected", "ready"}:
            raise RuntimeError("Crazyflie must be connected before version readback")
        with self._platform_version_lock:
            ready = threading.Event()
            response: dict[str, str] = {}

            def callback(packet):
                raw = bytes(packet.data)
                if packet.channel != 1 or not raw or int(raw[0]) != int(command):
                    return
                response["value"] = raw[1:].split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
                ready.set()

            packet = CRTPPacket()
            packet.set_header(CRTPPort.PLATFORM, 1)
            packet.data = bytes((int(command),))
            cf.add_port_callback(CRTPPort.PLATFORM, callback)
            try:
                cf.send_packet(packet)
                if not ready.wait(float(timeout_s)):
                    raise TimeoutError(f"Platform Service version command {command} timed out")
            finally:
                cf.remove_port_callback(CRTPPort.PLATFORM, callback)
            if not response.get("value"):
                raise RuntimeError(f"Platform Service version command {command} returned an empty value")
            return response["value"]

    def _apply_nrf_console_evidence(self, report: dict, *, max_age_s: float = 21600.0) -> None:
        """Reuse a recent boot-console read from this exact BLE device.

        The nRF version is emitted only once at STM boot.  Separate diagnostic
        and flight processes therefore need to carry that measured evidence
        forward instead of inventing a value or requiring another power cycle.
        """
        if not isinstance(report, dict):
            raise ValueError("compatibility evidence must be a JSON object")
        with self._lock:
            live_uri = self.uri
            live_stm = self._stm_firmware_version
            live_device_type = self._device_type
        if report.get("uri") != live_uri:
            raise ValueError("compatibility evidence BLE URI or Radio URI does not match the connected device")
        prior_contract = report.get("compatibility_contract") or {}
        prior_device = prior_contract.get("device") or {}
        prior_stm = (prior_device.get("stm_firmware") or {}).get("actual_version")
        prior_type = (prior_contract.get("hardware") or {}).get("device_type")
        # A boot-console-only artifact intentionally has no prior STM/type.
        # Both are read freshly from Platform Service above. Compare prior
        # values only when that artifact actually recorded them.
        if prior_stm is not None and prior_stm != live_stm:
            raise ValueError("compatibility evidence STM version does not match live readback")
        if prior_type is not None and prior_type != live_device_type:
            raise ValueError("compatibility evidence device type does not match live readback")
        created_at = report.get("created_at")
        if not isinstance(created_at, str):
            raise ValueError("compatibility evidence has no creation timestamp")
        observed_at = datetime.fromisoformat(created_at)
        if observed_at.tzinfo is None:
            raise ValueError("compatibility evidence timestamp must include a timezone")
        age_s = (datetime.now().astimezone() - observed_at).total_seconds()
        if age_s < -300.0 or age_s > float(max_age_s):
            raise ValueError(f"compatibility evidence age {age_s:.1f}s is outside the allowed window")
        tail = str((report.get("link_status") or {}).get("firmware_console_tail") or "")
        clean_tail = tail.replace("\x00", "")
        match = re.search(
            r"NRF51\s+version\s*:?\s*([^\r\n]+)",
            clean_tail,
            flags=re.IGNORECASE,
        )
        if not match:
            raise ValueError("compatibility evidence contains no measured NRF51 version line")
        with self._lock:
            # A newer live line always takes precedence over stored evidence.
            if self._live_nrf_boot_evidence is None:
                self._nrf_firmware_version = match.group(1).strip()

    def live_nrf_boot_evidence(self) -> dict | None:
        """Return only a boot line observed on the current connection."""
        with self._lock:
            evidence = self._live_nrf_boot_evidence
            if evidence is None or self.uri is None or evidence["uri"] != self.uri:
                return None
            return {**evidence, "link_status": dict(evidence["link_status"])}

    def read_radio_cpu_id(self) -> str:
        """Read the three immutable STM ID words on the active Radio connection."""
        with self._parameter_lock:
            with self._lock:
                cf = self._cf
                if cf is None or self.state != "ready" or not is_radio(self.uri):
                    raise RuntimeError("Radio Param TOC is not ready for identity readback")
            transport = self._direct_parameter_transport(cf)
            words = []
            for i in (2, 1, 0):
                name = f"cpu.id{i}"
                element = cf.param.toc.get_element_by_complete_name(name)
                if element is None or element.ctype != "uint32_t":
                    raise RuntimeError(f"Missing read-only Radio identity parameter {name}")
                words.append(transport.request(element, timeout_s=0.6, retries=2)["value"])
            with self._lock:
                if self._cf is not cf or self.state != "ready":
                    raise RuntimeError("Radio changed while reading the aircraft identity")
            return "".join(f"{word:08X}" for word in words)

    def _apply_registered_radio_evidence(self, report: dict) -> None:
        live = self.compatibility_contract()
        bound = report.get("compatibility_contract") or {}
        stm = "stm_firmware"
        proof = str((report.get("link_status") or {}).get("firmware_console_tail") or "")
        uid = re.search(r"\bI am 0x([0-9A-F]{24})\b", proof, re.IGNORECASE)
        nrf = re.search(r"NRF51\s+version\s*:?\s*([^\r\n]+)", proof, re.IGNORECASE)
        if (not is_radio(self.uri) or report.get("uri") != self.uri
                or not uid or not nrf or uid[1].upper() != report.get("stm_cpu_id")
                or not bound.get("flight_critical_ready")
                or live["hardware"] != bound.get("hardware")
                or live["device"][stm] != bound.get("device", {}).get(stm)
                or live["device"]["crtp_protocol"] != bound.get("device", {}).get("crtp_protocol")
                or nrf[1].strip() != bound.get("device", {}).get("nrf_firmware", {}).get("actual_version")):
            raise RuntimeError("Registered Radio firmware record does not match the current hardware or protocol")
        if self.read_radio_cpu_id() != uid[1].upper():
            raise RuntimeError("Connected Radio aircraft differs from the registered STM CPU ID")
        with self._lock:
            # Preserve any new console read, including an unexpected firmware version.
            if self._live_nrf_boot_evidence is None:
                self._nrf_firmware_version = nrf[1].strip()
                self._registered_nrf_source = True

    def read_compatibility_contract(self, *, timeout_s: float = 2.0,
                                    evidence_report: dict | None = None,
                                    registered_radio_evidence: dict | None = None,
                                    attempts: int = 3,
                                    nrf_evidence_max_age_s: float = 21600.0) -> dict:
        """Read STM/device strings and return a flight-blocking manifest.

        The nRF tag comes from a boot-console observation. A saved Radio
        registration also requires a matching readback from the current device.
        The contract remains incomplete without valid nRF evidence.
        """
        def bounded_read(command: int) -> str:
            errors: list[str] = []
            for attempt in range(max(1, int(attempts))):
                try:
                    return self._request_platform_string(command, timeout_s=timeout_s)
                except (TimeoutError, RuntimeError) as exc:
                    errors.append(f"attempt {attempt + 1}: {exc}")
                    if attempt + 1 < max(1, int(attempts)):
                        time.sleep(0.1)
            raise TimeoutError(
                f"Platform Service version command {command} failed after "
                f"{max(1, int(attempts))} bounded attempts: {'; '.join(errors)}"
            )

        stm = bounded_read(1)
        device_type = bounded_read(2)
        with self._lock:
            self._stm_firmware_version = stm
            self._device_type = device_type
            self._connection_milestones["compatibility_readback_complete"] = time.monotonic()
        if registered_radio_evidence is not None:
            self._apply_registered_radio_evidence(registered_radio_evidence)
        elif evidence_report is not None and self.live_nrf_boot_evidence() is None:
            self._apply_nrf_console_evidence(
                evidence_report, max_age_s=nrf_evidence_max_age_s)
        return self.compatibility_contract()

    def _stop_ble_latency_sampling_locked(self) -> None:
        """Latch one echo, then remove cflib's continuous 10 Hz BLE ping load."""
        if (
            self._ble_latency_sampling_stopped
            or not (self.uri or "").lower().startswith("ble://")
            or self._cf is None
            or not self._crtp_echo_verified
        ):
            return
        statistics = self._cf.link_statistics
        self._ble_latency_sampling_stopped = True
        self._connection_milestones.setdefault("continuous_latency_sampling_stopped", time.monotonic())
        threading.Thread(target=statistics.stop, name="ble-latency-stop", daemon=True).start()

    def _request_ble_runtime_parameters(self, cf) -> None:
        """Read only application parameters, sequentially, off cflib's RX thread."""
        if self._runtime_param_thread is not None and self._runtime_param_thread.is_alive():
            return
        self._connection_milestones.setdefault("runtime_param_requests_queued", time.monotonic())
        self._runtime_param_thread = threading.Thread(
            target=self._read_ble_runtime_parameters,
            args=(cf,),
            name="crazyflie-runtime-params",
            daemon=True,
        )
        self._runtime_param_thread.start()

    def _read_ble_runtime_parameters(self, cf) -> None:
        results: dict[str, bool] = {}
        try:
            # Only these five values are needed to expose the web marker
            # control surface. Every later parameter operation uses its own
            # bounded direct transaction. Continuing through unrelated
            # controller/estimator parameters used to leave the shared PARAM
            # reply channel busy after the UI already reported ready.
            for canonical in self._BLE_REQUIRED_PARAMETERS:
                if self._cf is not cf:
                    return
                actual_name, _ = self._resolve_parameter(cf, canonical)
                group_name, parameter_name = actual_name.split(".", 1)
                event = threading.Event()

                def callback(_name, _value, *, ready=event):
                    ready.set()

                cf.param.add_update_callback(group=group_name, name=parameter_name, cb=callback)
                try:
                    for _attempt in range(3):
                        cf.param.request_param_update(actual_name)
                        if event.wait(1.5):
                            break
                finally:
                    cf.param.remove_update_callback(group=group_name, name=parameter_name, cb=callback)
                results[canonical] = event.is_set()
            with self._lock:
                self._connection_milestones.setdefault("runtime_param_readback_complete", time.monotonic())
                missing = [name for name in self._BLE_REQUIRED_PARAMETERS if not results.get(name)]
                if missing:
                    self.error = "runtime parameter readback incomplete: " + ", ".join(missing)
        except Exception as exc:
            with self._lock:
                self.error = f"runtime parameter readback failed: {type(exc).__name__}: {exc}"

    @staticmethod
    def _coerce_param_value(value):
        try:
            return int(str(value), 0)
        except (TypeError, ValueError):
            try:
                return int(float(value))
            except (TypeError, ValueError):
                return value

    def _resolve_parameter(self, cf, canonical: str):
        group_name = canonical.split(".", 1)[0]
        groups = getattr(getattr(getattr(cf, "param", None), "toc", None), "toc", {})
        group = groups.get(group_name, {}) if isinstance(groups, dict) else {}
        aliases = self._PARAM_ALIASES.get(canonical, (canonical.split(".", 1)[1],))
        actual = next((name for name in aliases if name in group), None)
        if actual is None:
            raise RuntimeError(f"Crazyflie parameter is unavailable: {canonical}")
        element = group[actual]
        ctype = getattr(element, "ctype", "uint8_t")
        if ctype not in self._PARAM_TYPE_CODES:
            raise RuntimeError(f"unsupported Crazyflie parameter type for {canonical}: {ctype}")
        return f"{group_name}.{actual}", self._PARAM_TYPE_CODES[ctype]

    def _send_parameter_by_id(self, cf, actual_name: str, value: int) -> None:
        """Send a short TOC-ID write without waiting for full Param initialization."""
        from cflib.crazyflie.param import WRITE_CHANNEL
        from cflib.crtp.crtpstack import CRTPPacket, CRTPPort

        element = cf.param.toc.get_element_by_complete_name(actual_name)
        if element is None:
            raise RuntimeError(f"Crazyflie parameter is unavailable: {actual_name}")
        packet = CRTPPacket()
        packet.set_header(CRTPPort.PARAM, WRITE_CHANNEL)
        packet.data = struct.pack("<H" if cf.param._useV2 else "<B", element.ident)
        numeric_value = float(value) if element.pytype in {"<f", "<d"} else int(value)
        packet.data += struct.pack(element.pytype, numeric_value)
        cf.param.param_updater.request_param_setvalue(packet)

    def _direct_parameter_transport(self, cf) -> DirectParamTransaction:
        if self._direct_param is not None and self._direct_param.cf is cf:
            return self._direct_param
        # cflib's updater has an unbounded wait for one matching response. Once
        # the TOC is ready, retire it before issuing bounded direct requests so
        # a lost reply cannot wedge every later cleanup transaction.
        updater = getattr(cf.param, "param_updater", None)
        if updater is not None:
            updater.close()
            cf.param.param_updater = None
            time.sleep(0.05)
        self._direct_param = DirectParamTransaction(cf)
        return self._direct_param

    def _write_verified_parameters_fake(self, cf, values: dict[str, int], *, timeout_s: float) -> dict:
        """Protocol-shaped fallback for lightweight unit fakes only."""
        started = time.monotonic()
        resolved = {canonical: self._resolve_parameter(cf, canonical)[0] for canonical in values}
        cached = getattr(cf.param, "values", {})
        observed = {}
        verified = {}
        pending = []
        for canonical, requested in values.items():
            group, name = resolved[canonical].split(".", 1)
            current = self._coerce_param_value(cached.get(group, {}).get(name))
            observed[canonical] = current
            verified[canonical] = current == self._coerce_param_value(requested)
            if not verified[canonical]:
                pending.append(canonical)
        writes_sent = 0
        for canonical in pending:
            actual_name = resolved[canonical]
            self._send_parameter_by_id(cf, actual_name, int(values[canonical]))
            writes_sent += 1
            cf.param.request_param_update(actual_name)
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                group, name = actual_name.split(".", 1)
                current = self._coerce_param_value(cf.param.values.get(group, {}).get(name))
                if current == self._coerce_param_value(values[canonical]):
                    observed[canonical] = current
                    verified[canonical] = True
                    break
                time.sleep(min(0.01, timeout_s))
            if not verified[canonical]:
                break
        transaction = {
            "mode": "existing-targeted-readback" if not pending else "unit-fake-targeted-readback",
            "elapsed_s": round(time.monotonic() - started, 3),
            "attempts": 0 if not pending else 1,
            "requested": dict(values),
            "writes_sent": writes_sent,
            "observed": observed,
            "verified": verified,
            "success": all(verified.values()),
        }
        self.last_parameter_transaction = transaction
        if not transaction["success"]:
            missing = ", ".join(name for name, ok in verified.items() if not ok)
            raise RuntimeError(f"Crazyflie parameter readback failed: {missing}")
        return transaction

    def _write_verified_parameters(self, values: dict[str, int], *, timeout_s: float = 1.5, retries: int = 3) -> dict:
        with self._parameter_lock:
            with self._lock:
                cf = self._cf
                state = self.state
            if cf is None or state not in {"connected", "ready"}:
                raise RuntimeError("Crazyflie runtime parameters are not ready")
            if not hasattr(cf, "send_packet"):
                return self._write_verified_parameters_fake(cf, values, timeout_s=timeout_s)
            started = time.monotonic()
            resolved = {canonical: self._resolve_parameter(cf, canonical)[0] for canonical in values}
            transport = self._direct_parameter_transport(cf)
            paused_logs = []
            observed = {}
            verified = {canonical: False for canonical in values}
            attempts = 0
            writes_sent = 0
            try:
                if (self.uri or "").lower().startswith("ble://"):
                    paused_logs = list(self._log_configs)
                    for config in paused_logs:
                        config.stop()
                    if paused_logs:
                        time.sleep(0.1)
                for canonical, requested in values.items():
                    actual_name = resolved[canonical]
                    element = cf.param.toc.get_element_by_complete_name(actual_name)
                    if element is None:
                        raise RuntimeError(f"Crazyflie parameter is unavailable: {canonical}")
                    target = self._coerce_param_value(requested)
                    read = transport.request(element, timeout_s=timeout_s, retries=retries)
                    attempts = max(attempts, int(read["attempt"]))
                    current = self._coerce_param_value(read["value"])
                    if current != target:
                        write = transport.request(element, value=target, timeout_s=timeout_s, retries=retries)
                        writes_sent += 1
                        attempts = max(attempts, int(write["attempt"]))
                    confirm = transport.request(element, timeout_s=timeout_s, retries=retries)
                    attempts = max(attempts, int(confirm["attempt"]))
                    observed[canonical] = self._coerce_param_value(confirm["value"])
                    verified[canonical] = observed[canonical] == target
                    if not verified[canonical]:
                        raise RuntimeError(
                            f"Crazyflie parameter readback mismatch: {canonical} "
                            f"requested={target} observed={observed[canonical]}"
                        )
            finally:
                for config in paused_logs:
                    try:
                        config.start()
                    except Exception as exc:
                        self.error = f"telemetry resume failed: {type(exc).__name__}: {exc}"
            transaction = {
                "mode": "bounded-direct-param",
                "elapsed_s": round(time.monotonic() - started, 3),
                "attempts": attempts,
                "requested": dict(values),
                "writes_sent": writes_sent,
                "observed": observed,
                "verified": verified,
                "success": all(verified.values()),
            }
            self.last_parameter_transaction = transaction
            return transaction

    def _pulse_verified_parameter(
        self,
        canonical: str,
        *,
        active_value: int = 1,
        idle_value: int = 0,
        pulse_s: float = 0.1,
        timeout_s: float = 1.5,
        retries: int = 3,
    ) -> dict:
        """Write a self-clearing parameter pulse and verify only its final idle state.

        Firmware may consume the active value before the PARAM write response is
        observed.  Requiring an intermediate active readback therefore produces a
        false mismatch for command-style parameters such as resetEstimation.
        """
        with self._parameter_lock:
            with self._lock:
                cf = self._cf
                state = self.state
            if cf is None or state not in {"connected", "ready"}:
                raise RuntimeError("Crazyflie runtime parameters are not ready")
            if not hasattr(cf, "send_packet"):
                active = self._write_verified_parameters_fake(
                    cf, {canonical: active_value}, timeout_s=timeout_s
                )
                time.sleep(float(pulse_s))
                final = self._write_verified_parameters_fake(
                    cf, {canonical: idle_value}, timeout_s=timeout_s
                )
                transaction = {
                    "mode": "unit-fake-bounded-direct-param-pulse",
                    "requested_pulse": [active_value, idle_value],
                    "active_write_response": active["observed"].get(canonical),
                    "observed_final": final["observed"].get(canonical),
                    "verified_final_idle": final["success"],
                    "success": final["success"],
                }
                self.last_parameter_transaction = transaction
                return transaction

            started = time.monotonic()
            actual_name = self._resolve_parameter(cf, canonical)[0]
            element = cf.param.toc.get_element_by_complete_name(actual_name)
            if element is None:
                raise RuntimeError(f"Crazyflie parameter is unavailable: {canonical}")
            transport = self._direct_parameter_transport(cf)
            paused_logs = []
            attempts = 0
            initial = None
            active_response = None
            observed_final = None
            try:
                if (self.uri or "").lower().startswith("ble://"):
                    paused_logs = list(self._log_configs)
                    for config in paused_logs:
                        config.stop()
                    if paused_logs:
                        time.sleep(0.1)
                read = transport.request(element, timeout_s=timeout_s, retries=retries)
                attempts = max(attempts, int(read["attempt"]))
                initial = self._coerce_param_value(read["value"])

                active = transport.request(
                    element, value=active_value, timeout_s=timeout_s, retries=retries
                )
                attempts = max(attempts, int(active["attempt"]))
                active_response = self._coerce_param_value(active["value"])
                time.sleep(float(pulse_s))

                idle = transport.request(
                    element, value=idle_value, timeout_s=timeout_s, retries=retries
                )
                attempts = max(attempts, int(idle["attempt"]))
                confirm = transport.request(element, timeout_s=timeout_s, retries=retries)
                attempts = max(attempts, int(confirm["attempt"]))
                observed_final = self._coerce_param_value(confirm["value"])
                if observed_final != self._coerce_param_value(idle_value):
                    raise RuntimeError(
                        f"Crazyflie parameter pulse did not return idle: {canonical} "
                        f"requested={idle_value} observed={observed_final}"
                    )
            finally:
                for config in paused_logs:
                    try:
                        config.start()
                    except Exception as exc:
                        self.error = f"telemetry resume failed: {type(exc).__name__}: {exc}"
            transaction = {
                "mode": "bounded-direct-param-pulse",
                "elapsed_s": round(time.monotonic() - started, 3),
                "attempts": attempts,
                "parameter": canonical,
                "requested_pulse": [active_value, idle_value],
                "observed_initial": initial,
                "active_write_response": active_response,
                "observed_final": observed_final,
                "verified_final_idle": observed_final == self._coerce_param_value(idle_value),
                "writes_sent": 2,
                "success": observed_final == self._coerce_param_value(idle_value),
            }
            self.last_parameter_transaction = transaction
            return transaction

    def _battery_status(self, general_age_s: float | None) -> dict:
        voltage = self.telemetry.get("pm.vbat")
        source = "pm.vbat" if voltage is not None else None
        if voltage is None and self.telemetry.get("pm.vbatMV") is not None:
            voltage = float(self.telemetry["pm.vbatMV"]) / 1000.0
            source = "pm.vbatMV"
        state_code = None if self.telemetry.get("pm.state") is None else int(self.telemetry["pm.state"])
        state_names = {0: "BATTERY", 1: "CHARGING", 2: "CHARGED", 3: "LOW_POWER", 4: "SHUTDOWN"}
        voltage_key = "pm.vbat" if source == "pm.vbat" else "pm.vbatMV"
        required_timestamps = (
            self.telemetry_key_timestamps.get(voltage_key),
            self.telemetry_key_timestamps.get("pm.state"),
        )
        # The battery decision is only as fresh as its oldest participating
        # value. A new voltage sample must not make a stale CHARGING/LOW_POWER
        # pm.state look current.
        age = (None if any(value is None for value in required_timestamps)
               else max(0.0, time.monotonic() - min(required_timestamps)))
        fresh = bool(
            self.state in {"connected", "ready"}
            and age is not None
            and age <= self.battery_telemetry_max_age_s
        )
        label = "NO_DATA"
        start_allowed = False
        reason = "fresh battery telemetry is unavailable"
        if fresh and voltage is not None:
            if state_code == 4 or voltage <= self.battery_critical_v:
                label, reason = "CRITICAL", "battery is at the shutdown/critical boundary"
            elif state_code == 3 or voltage <= self.battery_low_v:
                label, reason = "LOW_POWER", "Crazyflie reports low power"
            elif state_code == 1:
                label, reason = "CHARGING", "disconnect USB before flight"
            elif state_code == 2:
                label, reason = "CHARGED", "disconnect USB before flight"
            elif state_code != 0:
                label, reason = "UNKNOWN_POWER_STATE", "fresh BATTERY power state is required"
            elif voltage >= self.battery_flight_start_min_v:
                label, start_allowed, reason = "READY", True, "battery is in the configured experiment start range"
            elif voltage >= self.battery_recharge_v:
                label, reason = "RECHARGE_SOON", "charge before starting a new flight experiment"
            else:
                label, reason = "DO_NOT_START", "battery voltage is too low for a new flight experiment"
        elif general_age_s is not None:
            label = "STALE"
        return {
            "voltage_v": None if voltage is None else round(float(voltage), 3),
            "source": source,
            "fresh": fresh,
            "age_s": None if age is None else round(age, 3),
            "firmware_state_code": state_code,
            "firmware_state": state_names.get(state_code, "UNKNOWN" if state_code is not None else None),
            "status": label,
            "flight_start_allowed": start_allowed,
            "reason": reason,
            "telemetry_max_age_s": self.battery_telemetry_max_age_s,
            "flight_start_min_v": self.battery_flight_start_min_v,
            "recharge_v": self.battery_recharge_v,
            "firmware_low_v": self.battery_low_v,
            "firmware_critical_v": self.battery_critical_v,
        }

    def configure_active_marker(self, profile: str, *, expected_uri: str | None = None) -> dict:
        """Configure only IR emitters, including one-emitter position pointers.

        Requires: existing transport, Param TOC and connected/ready link.
        Produces: bounded verified parameter writes and confirmed profile.
        Must not require: tracking, estimator or flight readiness; never connects
        or produces motor commands.
        """
        profiles = {
            # Put mode first.  The BLE downlink can take seconds per verified
            # parameter and mode is the switch that changes coded Qualisys
            # blinking into simultaneous constant illumination.  Sending it
            # last previously left a half-applied optical profile (brightness
            # values changed while mode remained 3).
            "front_brightest": {"mode": 1, "front": 255, "back": 96, "left": 96, "right": 96},
            "front_off": {"mode": 1, "front": 0, "back": 255, "left": 255, "right": 255},
            **{f"{side}_only": {"mode": 1, **{
                name: 255 if name == side else 0
                for name in ("front", "back", "left", "right")
            }} for side in ("front", "back", "left", "right")},
            # Mode 0 is the firmware's all-emitter-off switch. Preserve the
            # brightness values so the next run needs only one mode write.
            "deck_off": {"mode": 0},
            "qualisys_default": {"mode": 3, "front": 1, "right": 2, "back": 3, "left": 4},
        }
        if profile not in profiles:
            raise ValueError(f"unknown Active Marker profile: {profile}")
        with self._parameter_lock:
            with self._lock:
                cf = self._cf
                if cf is None or self.state not in {"connected", "ready"}:
                    raise RuntimeError("Crazyflie parameter TOC is not ready")
                if expected_uri is not None and self.uri != expected_uri:
                    raise RuntimeError("Crazyflie connection target changed before configuring the marker")
            raw_values = {f"activeMarker.{name}": value for name, value in profiles[profile].items()}
            # These parameters affect only the IR deck and never arm or
            # command motors.
            self._write_verified_parameters(raw_values)
            with self._lock:
                if self._cf is not cf or self.state not in {"connected", "ready"}:
                    raise RuntimeError("Crazyflie disconnected during marker configuration")
                self.active_marker_profile = profile
        return self.status()

    def configure_airframe_leds(self, profile: str) -> dict:
        """Override only onboard indicator LEDs for optical diagnostics."""
        values = {"diagnostic_off": 0x80, "normal": 0x00}
        if profile not in values:
            raise ValueError(f"unknown airframe LED profile: {profile}")
        with self._parameter_lock:
            with self._lock:
                cf = self._cf
                if cf is None or self.state not in {"connected", "ready"}:
                    raise RuntimeError("Crazyflie parameter TOC is not ready")
            # bit 7 enables the override; zero color bits make every onboard
            # indicator dark. Value 0 hands control back to the LED sequencer.
            self._write_verified_parameters({"led.bitmask": values[profile]})
            with self._lock:
                if self._cf is not cf or self.state not in {"connected", "ready"}:
                    raise RuntimeError("Crazyflie disconnected during LED configuration")
                self.airframe_led_profile = profile
        return self.status()

    def configure_flight_telemetry(self, phase: str = "preflight") -> dict:
        """Use phase-specific safety blocks that fit one BLE notification.

        XYZ (12 bytes) plus battery/state (5 bytes) in one log produces a
        22-byte CRTP packet including log headers. The legacy bridge corrupts
        that fragmented payload. Separate blocks are only 17 and 10 bytes.
        """
        with self._lock:
            cf = self._cf
            if cf is None or self.state not in {"connected", "ready"}:
                raise RuntimeError("Crazyflie telemetry cannot be configured before the link is ready")
            old_configs = list(self._log_configs)
            self._log_configs = []

        for config in old_configs:
            try:
                config.stop()
            except Exception:
                pass
            try:
                config.delete()
            except Exception:
                pass

        from cflib.crazyflie.log import LogConfig

        available = self._log_name_map(cf)
        # The 2024.10 Kalman supervisor resets on either position (>100 m) or
        # body-frame velocity (>10 m/s). stateEstimate alone can therefore
        # look healthy immediately after a reset and hide the actual failure.
        # Fetch all six core states as FP16: 12 data bytes + 5 CRTP/log bytes,
        # below the stock nRF BLE bridge's 19-byte safe boundary.
        required = ["kalman.stateX", "kalman.stateY", "kalman.stateZ"]
        velocity = ["kalman.statePX", "kalman.statePY", "kalman.statePZ"]
        variance = ["kalman.varPX", "kalman.varPY", "kalman.varPZ"]
        missing = [name for name in required if name not in available]
        missing += [name for name in velocity if name not in available]
        missing += [name for name in variance if name not in available]
        if missing:
            raise RuntimeError("Crazyflie Kalman state telemetry is unavailable: " + ", ".join(missing))
        battery_voltage = next((name for name in ("pm.vbat", "pm.vbatMV") if name in available), None)
        if battery_voltage is None or "pm.state" not in available:
            raise RuntimeError("Crazyflie battery telemetry is unavailable")
        with self._lock:
            # A readiness check must see NEW replies, not old diagnostic data.
            for name in required + velocity + variance + [
                "stateEstimate.x", "stateEstimate.y", "stateEstimate.z",
                battery_voltage, "pm.state",
            ]:
                self.telemetry.pop(name, None)
                self.telemetry_key_timestamps.pop(name, None)
                self.telemetry_key_firmware_timestamps_ms.pop(name, None)
        safety_variables = [name for name in (
            battery_voltage, "pm.state", "supervisor.info",
            "sys.canfly", "sys.isFlying", "sys.isTumbled"
        ) if name and name in available]
        yaw_variables = ["stabilizer.yaw"] if "stabilizer.yaw" in available else []
        with self._lock:
            for name in safety_variables + yaw_variables:
                self.telemetry.pop(name, None)
                self.telemetry_key_timestamps.pop(name, None)
                self.telemetry_key_firmware_timestamps_ms.pop(name, None)
        # The legacy nRF BLE downlink is constrained. Flight blocks below
        # must be checked at their actual receive rate before motor output;
        # requested periods alone are not a throughput guarantee.
        groups = []
        if phase == "preflight":
            groups.extend([
                ("estimator", 200, [(name, "FP16") for name in required + velocity]),
                ("safety", 500, [
                    (name, "FP16" if name == "stabilizer.yaw" else None)
                    for name in safety_variables + yaw_variables
                ]),
                ("variance", 400, [(name, "FP16") for name in variance]),
            ])
            extpos = [name for name in ("ext_pos.X", "ext_pos.Y", "ext_pos.Z") if name in available]
            if len(extpos) == 3:
                groups.append(("extpos", 1000, [(name, "FP16") for name in extpos]))
        elif phase == "flight":
            # Pair causally related values in the *same* firmware-timestamped
            # log packet. With the pinned 2024.10 types, no block exceeds 14
            # payload bytes (19 including the CRTP/log header). Keep vbat as
            # native float32: FP16 rounding at the 3.40 V boundary would
            # silently change the operator-selected battery contract.
            # Gyro Z is diagnostic, not an in-flight safety input; omit it
            # from this bandwidth-limited profile while retaining target and
            # estimated yaw at 250 ms. Manual-frame logging still has gyro Z.
            attitude = (
                "controller.roll", "controller.pitch", "controller.yaw",
                "stabilizer.roll", "stabilizer.pitch", "stabilizer.yaw",
            )
            position = (
                "locSrv.x", "locSrv.y", "kalman.stateX", "kalman.stateY",
                "kalman.statePX", "kalman.statePY", "locSrvZ.tick",
            )
            motors = ("motor.m1", "motor.m2", "motor.m3", "motor.m4")
            power_state = ("pm.state", "supervisor.info", "sys.isFlying",
                           "sys.canfly", "sys.isTumbled")
            target = ("ctrltarget.x", "ctrltarget.y", "ctrltarget.z")
            auxiliary = (*target, "locSrv.z")
            height_estimate = ("kalman.stateZ", "kalman.statePZ")
            flight_required = (*attitude, *position, *motors, *power_state,
                               *auxiliary, *height_estimate, battery_voltage)
            missing_flight = [name for name in flight_required if name not in available]
            if missing_flight:
                raise RuntimeError("Crazyflie paired flight log TOC is unavailable: "
                                   + ", ".join(missing_flight))
            groups.extend([
                # Keep all position, target, motor, power and supervisor
                # observables. Moving the five state values into the 500 ms
                # battery/height block leaves 14 bytes for motors and target
                # XYZ in the 800 ms output block. locSrv.z occupies the
                # attitude block's freed FP16 slot; locSrvZ.tick stays in
                # position as fresh receiver evidence.
                ("attitude_pair", FLIGHT_LOG_PERIODS_MS["attitude_pair"],
                 [(name, "FP16") for name in (*attitude, "locSrv.z")]),
                ("position_pair", FLIGHT_LOG_PERIODS_MS["position_pair"],
                 [(name, None if name == "locSrvZ.tick" else "FP16")
                                         for name in position]),
                ("output_safety", FLIGHT_LOG_PERIODS_MS["output_safety"],
                 [(name, None) for name in motors]
                 + [(name, "FP16") for name in target]),
                ("battery_height", FLIGHT_LOG_PERIODS_MS["battery_height"],
                 [(battery_voltage, None)]
                 + [(name, "FP16") for name in height_estimate]
                 + [(name, None) for name in power_state]),
            ])
        elif phase == "manual_frame":
            if not yaw_variables:
                raise RuntimeError("manual frame validation requires stabilizer.yaw log TOC")
            # Three unfragmented blocks, 9 packets/s total. The aircraft is
            # moved only by hand; no motor or commander packet is permitted.
            groups.extend([
                ("estimator", 500, [(name, "FP16") for name in required + velocity]),
                ("safety", 500, [(name, None) for name in safety_variables]),
                ("yaw", 200, [("stabilizer.yaw", "FP16")]),
            ])
        elif phase == "dynamic_extpos":
            # Motor-off diagnostic only. Keep the total at 7 packets/s so
            # ext_pos readback does not crowd out localization on legacy BLE.
            extpos = [name for name in ("ext_pos.X", "ext_pos.Y", "ext_pos.Z") if name in available]
            if len(extpos) != 3 or not yaw_variables:
                raise RuntimeError("dynamic extpos diagnostic requires XYZ and yaw log TOC")
            groups.extend([
                ("estimator", 500, [(name, "FP16") for name in required + velocity]),
                ("extpos", 500, [(name, "FP16") for name in extpos]),
                ("safety", 1000, [(name, None) for name in safety_variables]),
                ("yaw", 500, [("stabilizer.yaw", "FP16")]),
            ])
        else:
            raise ValueError(f"unknown flight telemetry phase: {phase}")
        if is_radio(self.uri):
            radio_periods = RADIO_FLIGHT_LOG_PERIODS_MS if phase == 'flight' else {
                'estimator': 50, 'safety': 100, 'variance': 100, 'extpos': 100, 'yaw': 50}
            groups = [(label, radio_periods.get(label, period), variables)
                      for label, period, variables in groups]
            if self.external_pose_mode in {'full', 'validate'}:
                # ext_pos.* is position-only legacy storage, NOT extpose RX.
                aliases = dict(zip(('ext_pos.X','ext_pos.Y','ext_pos.Z'),
                                   ('locSrv.x','locSrv.y','locSrv.z')))
                groups = [(label,period,[(aliases.get(n,n),t) for n,t in variables])
                          for label,period,variables in groups]
                qnames = ('locSrv.qx','locSrv.qy','locSrv.qz','locSrv.qw')
                needed = (*qnames,'locSrv.x','locSrv.y','locSrv.z','locSrvZ.tick')
                if any(n not in available for n in needed):
                    raise RuntimeError('external pose RX log TOC unavailable')
                groups.append(('external_orientation', 100,
                               [(n,'FP16') for n in qnames]+[('locSrvZ.tick',None)]))
        configs = []
        for label, period_ms, variables in groups:
            config = LogConfig(name=f"mocap-flight-{label}", period_in_ms=period_ms)
            for variable, fetch_as in variables:
                config.add_variable(available[variable], fetch_as)
            config.data_received_cb.add_callback(self._on_log_data)
            config.error_cb.add_callback(self._on_log_error)
            cf.log.add_config(config)
            config.start()
            configs.append(config)
        with self._lock:
            if self._cf is not cf:
                try:
                    for config in configs:
                        config.stop()
                        config.delete()
                except Exception:
                    pass
                raise RuntimeError("Crazyflie disconnected while flight telemetry was configured")
            self._log_configs = configs
            self._telemetry_started = True
            self._connection_milestones["flight_telemetry_started"] = time.monotonic()
        status = self.status()
        status["configured_log_variables"] = {
            label: [name for name, _fetch_as in variables]
            for label, _period_ms, variables in groups
        }
        status["configured_log_period_ms"] = {
            label: period_ms for label, period_ms, _variables in groups
        }
        status["scheduled_log_rate_hz"] = round(
            sum(1000.0 / period_ms for _label, period_ms, _variables in groups), 3
        )
        status["localization_rx_available"] = bool(
            self._flight_localization_rx_variables(available)
        )
        return status

    @staticmethod
    def _flight_localization_rx_variables(available: dict[str, str]) -> list[tuple[str, str | None]]:
        required = ("locSrv.x", "locSrv.y", "locSrv.z", "locSrvZ.tick")
        if not all(name in available for name in required):
            return []
        return [(name, "FP16") for name in required[:3]] + [(required[3], None)]

    @staticmethod
    def _log_name_map(cf) -> dict[str, str]:
        """Map normalized log names to the exact names held by cflib's TOC.

        The legacy BLE framing used by this aircraft has produced otherwise
        valid TOC names with a trailing NUL (notably stateEstimate.x/y/z).
        Keep the exact name for the ID lookup, while exposing and consuming a
        clean canonical name everywhere else.
        """
        result: dict[str, str] = {}
        toc = getattr(getattr(cf.log, "toc", None), "toc", {})
        for group, variables in toc.items():
            if not isinstance(variables, dict):
                continue
            for name in variables:
                exact = f"{group}.{name}"
                clean = f"{str(group).rstrip(chr(0))}.{str(name).rstrip(chr(0))}"
                result.setdefault(clean, exact)
        aliases = {
            "controller.cmdthrust": "controller.cmd_thrust",
            # Observed on this 2024.10 BLE Log TOC: names are truncated and
            # NUL-padded, but their IDs and source order match the baseline.
            "controller.cmdroll": "controller.cmd_roll",
            "controller.cmdpitch": "controller.cmd_pitch",
            "controller.rol": "controller.roll",
            "controller.pith": "controller.pitch",
            "stabilizer.rol": "stabilizer.roll",
            "stabilizer.pith": "stabilizer.pitch",
            "supervisor.inf": "supervisor.info",
            "stabilizer.thrst": "stabilizer.thrust",
        }
        for legacy, canonical in aliases.items():
            if legacy in result:
                result.setdefault(canonical, result[legacy])
        return result

    @staticmethod
    def _toc_count(service) -> int:
        toc = getattr(getattr(service, "toc", None), "toc", {})
        if not isinstance(toc, dict):
            return 0
        return sum(len(value) if isinstance(value, dict) else 1 for value in toc.values())

    def send_external_pose(self, position_m, quaternion_xyzw, *, allowed: bool,
                           frame_validation: dict | None = None, captured_at=None,
                           deadline_s=.25, capture_sequence=None,
                           mocap_world_xyz_m=None, validation_only=False) -> bool:
        if not allowed:
            raise PermissionError("external pose output is blocked by the safety gate")
        verified, missing = validate_full_pose_evidence(frame_validation)
        # Experimental estimator injection is available only on the CLI's
        # permanently motor-locked owner, never a staged/user-startable link.
        validating = validation_only and getattr(self, 'full_pose_validation_only', False)
        if not verified and not validating:
            raise PermissionError(
                "MOCAP_FULL_POSE is locked; missing verified evidence: " + ", ".join(missing)
            )
        contract = self.compatibility_contract()
        if not contract["flight_critical_ready"]:
            raise PermissionError(
                "Crazyflie compatibility contract is incomplete: " + "; ".join(contract["blockers"])
            )
        with self._lock:
            cf = self._cf
            state = self.state
        if cf is None or state not in {"connected", "ready"}:
            raise RuntimeError("Crazyflie is not connected")
        x, y, z = (float(value) for value in position_m)
        if not all(math.isfinite(v) for v in (x,y,z)):
            raise ValueError('nonfinite external pose position')
        q = normalized_quaternion(quaternion_xyzw)
        if not is_radio(self.uri):
            raise PermissionError('full pose is reviewed only for Radio protocol 12')
        from cflib.crtp.crtpstack import CRTPPacket, CRTPPort
        packet = CRTPPacket()
        packet.set_header(CRTPPort.LOCALIZATION, 1)
        packet.data = struct.pack('<B7f', 8, x,y,z,*q)
        driver = getattr(cf, 'link', None)
        if not hasattr(driver, 'submit_localization'):
            raise RuntimeError('full pose requires latest-only Radio scheduler')
        return bool(driver.submit_localization(packet,
            captured_at=time.monotonic() if captured_at is None else captured_at,
            deadline_s=deadline_s, capture_sequence=capture_sequence,
            mocap_world_xyz_m=mocap_world_xyz_m))

    def request_supervisor_status(self, *, timeout_s=.25) -> dict:
        """Preparation action, outside monitor/state locks. Never arms or resets.

        Requires connected protocol12; produces a fresh direct response or an
        explicit unknown result. Existing log telemetry is never overwritten.
        """
        with self._supervisor_query_lock:
            with self._lock:
                cf, generation, state = self._cf, self._connection_generation, self.state
            if cf is None or state not in {'connected','ready'}:
                return {'received': False, 'reason': 'disconnected'}
            if cf.platform.get_protocol_version() != 12:
                return {'received': False, 'reason': 'protocol_not_supported'}
            owner = self._supervisor_query
            if owner is None or owner.cf is not cf or owner.generation != generation:
                owner = self._supervisor_query = FreshSupervisorQuery(cf, generation)
            def current():
                with self._lock:
                    return self._cf is cf and self._connection_generation == generation and self.state in {'connected','ready'}
            try:
                result = owner.request(current, timeout_s)
            except Exception as exc:
                result = {'received': False, 'reason': f'{type(exc).__name__}: {exc}'}
            self._supervisor_query_events.append(dict(result))
            return result

    def supervisor_query_history(self):
        with self._supervisor_query_lock:
            return list(self._supervisor_query_events)

    def send_external_position(self, position_m, *, allowed: bool, captured_at: float | None = None,
                               deadline_s: float = 0.25, capture_sequence: int | None = None,
                               mocap_world_xyz_m=None) -> bool:
        """Forward latest mocap XYZ without holding the link state lock."""
        if not allowed:
            raise PermissionError("external position output is blocked by the safety gate")
        contract = self.compatibility_contract()
        if not contract["flight_critical_ready"]:
            raise PermissionError(
                "Crazyflie compatibility contract is incomplete: " + "; ".join(contract["blockers"])
            )
        with self._lock:
            cf = self._cf
            state = self.state
        if cf is None or state not in {"connected", "ready"}:
            raise RuntimeError("Crazyflie is not connected")
        x, y, z = (float(value) for value in position_m)
        driver = getattr(cf, "link", None)
        if hasattr(driver, "submit_localization"):
            from cflib.crtp.crtpstack import CRTPPacket, CRTPPort

            packet = CRTPPacket()
            packet.set_header(CRTPPort.LOCALIZATION, 0)
            packet.data = struct.pack("<fff", x, y, z)
            return bool(driver.submit_localization(
                packet,
                captured_at=time.monotonic() if captured_at is None else float(captured_at),
                deadline_s=float(deadline_s),
                capture_sequence=capture_sequence,
                mocap_world_xyz_m=mocap_world_xyz_m,
            ))
        cf.extpos.send_extpos(x, y, z)
        return True

    def localization_trace(self, *, clear: bool = False) -> list[dict]:
        """Host BLE evidence only; this does not prove firmware RX or EKF use."""
        with self._lock:
            cf = self._cf
            driver = None if cf is None else getattr(cf, "link", None)
        if driver is None or not hasattr(driver, "localization_trace"):
            return []
        return driver.localization_trace(clear=clear)

    def configure_initial_heading(self, yaw_rad: float, *, allowed: bool) -> dict:
        """Requires connected Param TOC; produces verified radians before EKF reset.

        No arm/commander output. Must not require estimator convergence. Use
        float32 exactly: the legacy integer parameter helper truncates floats.
        """
        if not allowed:
            raise PermissionError("initial heading configuration is blocked")
        if not math.isfinite(yaw_rad):
            raise ValueError("initial heading must be finite radians")
        target = struct.unpack('<f', struct.pack('<f', yaw_rad))[0]
        with self._parameter_lock:
            with self._lock:
                cf, state = self._cf, self.state
            if cf is None or state not in {'connected', 'ready'}:
                raise RuntimeError('initial heading requires a connected device')
            saved = getattr(self, '_initial_heading_restore', None)
            if saved is not None and saved[0] is not cf:
                raise RuntimeError('initial heading cleanup pending from a different connection')
            name, _ = self._resolve_parameter(cf, 'kalman.initialYaw')
            element = cf.param.toc.get_element_by_complete_name(name)
            if element.pytype != '<f':
                raise RuntimeError('kalman.initialYaw must be float32 radians')
            transport = self._direct_parameter_transport(cf)
            before = float(transport.request(element, timeout_s=1.5, retries=3)['value'])
            if not math.isfinite(before):
                raise RuntimeError('initial heading original readback is invalid')
            # Save before write so a lost write reply still has a cleanup path.
            if getattr(self, '_initial_heading_restore', None) is None:
                self._initial_heading_restore = (cf, before)
            transport.request(element, value=target, timeout_s=1.5, retries=3)
            observed = float(transport.request(element, timeout_s=1.5, retries=3)['value'])
            if observed != target:
                raise RuntimeError(f'initial heading readback mismatch: {observed} != {target}')
            return {'parameter': name, 'unit': 'rad', 'requested': yaw_rad,
                    'wire_float32': target, 'observed': observed, 'previous': before,
                    'success': True, 'readback_monotonic_s': time.monotonic()}

    def restore_initial_heading(self) -> dict:
        """Restore this connection's temporary reset parameter; never reset EKF."""
        saved = getattr(self, '_initial_heading_restore', None)
        if saved is None:
            return {'success': True, 'skipped': 'no temporary initial heading'}
        if self._cf is not saved[0]:
            raise RuntimeError('initial heading cleanup belongs to a different connection')
        result = self.configure_initial_heading(saved[1], allowed=True)
        self._initial_heading_restore = None
        return result

    def read_external_pose_noise(self):
        """Read actual noise parameters before pose injection; never tune them."""
        values = {}
        with self._parameter_lock:
            with self._lock:
                cf, state = self._cf, self.state
            if cf is None or state not in {'connected','ready'}:
                raise RuntimeError('external pose parameters require connection')
            transaction = self._direct_parameter_transport(cf)
            for name in ('locSrv.extPosStdDev','locSrv.extQuatStdDev'):
                actual, _ = self._resolve_parameter(cf, name)
                element = cf.param.toc.get_element_by_complete_name(actual)
                value = float(transaction.request(element, timeout_s=1.5, retries=2)['value'])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f'invalid external pose noise: {actual}')
                values[name] = value
        return dict(values=values, readback_monotonic_s=time.monotonic(), changed=False)

    def reset_estimator(self, *, allowed: bool) -> dict:
        """Pulse the Kalman estimator reset parameter using its TOC id."""
        if not allowed:
            raise PermissionError("estimator reset is blocked by the safety gate")
        result = self._pulse_verified_parameter("kalman.resetEstimation")
        with self._lock:
            self._kalman_reset_baseline_count = self._kalman_out_of_bounds_count
        return result

    def select_kalman_estimator(self, *, allowed: bool) -> None:
        """Select estimator 2 with repeated idempotent BLE writes."""
        if not allowed:
            raise PermissionError("estimator selection is blocked by the safety gate")
        self._write_verified_parameters({"stabilizer.estimator": 2})

    def configure_flight_parameters(self, *, allowed: bool) -> dict:
        """Configure the reviewed controller/estimator parameter surface.

        commander.enHighLevel is a no-op in 2024.10 and 2026.08. It
        is retained as a readback compatibility probe, never as evidence that
        the commander accepted a trajectory.
        """
        if not allowed:
            raise PermissionError("flight parameter output is blocked by the safety gate")
        result = self._write_verified_parameters({
            "commander.enHighLevel": 1,
            "stabilizer.controller": 1,
            "stabilizer.estimator": 2,
        })
        result["semantics"] = {
            "commander.enHighLevel": "reviewed firmware compatibility no-op; not a readiness gate",
            "stabilizer.controller": "PID controller selector",
            "stabilizer.estimator": "Kalman estimator selector",
        }
        self.last_parameter_transaction = result
        return result

    def telemetry_snapshot(self) -> dict:
        """Return cached flight telemetry without synchronous link queries."""
        with self._lock:
            now = time.monotonic()
            age = None if self.telemetry_timestamp is None else max(0.0, now - self.telemetry_timestamp)
            return {
                "telemetry": dict(self.telemetry),
                "telemetry_age_s": age,
                "telemetry_key_timestamps": dict(self.telemetry_key_timestamps),
                "telemetry_key_firmware_timestamps_ms": dict(self.telemetry_key_firmware_timestamps_ms),
                "telemetry_key_event_ids": dict(self.telemetry_key_event_ids),
                "connection_generation": self._connection_generation,
                "battery": self._battery_status(age),
                "state": self.state,
            }

    def high_level_command_history(self) -> list[dict]:
        """Host command attempts; a GATT return is not proof of execution."""
        with self._lock:
            return [dict(event) for event in self._high_level_command_events]

    def high_level_response_history(self) -> dict:
        """Persistent RX evidence, including packets arriving after a wait ends."""
        with self._lock:
            events = [dict(event) for event in self._high_level_response_events]
            return {
                "events": events,
                "dropped": self._high_level_response_dropped,
                "connection_generation": self._connection_generation,
                "command_history_dropped": self._high_level_command_dropped,
                "first_event_id": None if not events else events[0]["event_id"],
                "last_event_id": None if not events else events[-1]["event_id"],
            }

    def log_receive_history(self) -> dict:
        """Return actual log callback events, not repeated safety snapshots."""
        with self._lock:
            events = [dict(event) for event in self._log_receive_events]
            return {
                "events": events,
                "dropped": self._log_receive_dropped,
                "first_event_id": None if not events else events[0]["event_id"],
                "last_event_id": None if not events else events[-1]["event_id"],
                "connection_generation": self._connection_generation,
            }

    def flight_log_delivery_health(self, *, now_s: float | None = None) -> dict:
        """Return sticky same-connection flight-log backlog evidence."""
        expected = {f"mocap-flight-{name}": period
                    for name, period in (RADIO_FLIGHT_LOG_PERIODS_MS if is_radio(self.uri)
                                         else FLIGHT_LOG_PERIODS_MS).items()}
        with self._lock:
            return self._log_delivery.snapshot(
                now_s=time.monotonic() if now_s is None else now_s,
                expected_period_ms=expected,
            )

    def wire_evidence(self) -> dict:
        with self._lock:
            cf = self._cf
            driver = None if cf is None else getattr(cf, "link", None)
            archived = [dict(event) for event in self._archived_wire_events]
            dropped = self._archived_wire_dropped
            generation = self._connection_generation
            already_archived = driver is not None and id(driver) in self._archived_wire_driver_ids
        if driver is None or not hasattr(driver, "wire_evidence") or already_archived:
            events = archived
            return {"events": events, "dropped": dropped, "available": bool(events),
                    "first_event_id": None if not events else events[0]["event_id"],
                    "last_event_id": None if not events else events[-1]["event_id"]}
        live = driver.wire_evidence()
        events = archived + [{**event, "connection_generation": generation}
                             for event in live.get("events") or []]
        return {"events": events, "dropped": dropped + int(live.get("dropped") or 0),
                "available": True,
                "first_event_id": None if not events else events[0]["event_id"],
                "last_event_id": None if not events else events[-1]["event_id"]}

    def _archive_wire_evidence(self, cf, *, driver=None) -> None:
        driver = driver if driver is not None else (None if cf is None else getattr(cf, "link", None))
        if driver is None or not hasattr(driver, "wire_evidence"):
            return
        with self._lock:
            if id(driver) in self._archived_wire_driver_ids:
                return
            generation = self._connection_generation
            self._archived_wire_driver_ids.add(id(driver))
        bundle = driver.wire_evidence()
        with self._lock:
            self._archived_wire_dropped += int(bundle.get("dropped") or 0)
            for event in bundle.get("events") or []:
                if len(self._archived_wire_events) == self._archived_wire_events.maxlen:
                    self._archived_wire_dropped += 1
                self._archived_wire_events.append({**event, "connection_generation": generation})

    def _on_high_level_response(self, packet) -> None:
        """Record every 2024.10 HL response without extending command waits.

        Requires: a connected CRTP callback. Produces: bounded RX evidence.
        Must not require: a still-waiting command or a flight state transition.
        """
        raw = bytes(packet.data)
        channel = getattr(packet, "channel", None)
        received_at = time.monotonic()
        with self._lock:
            candidates = [
                event for event in self._high_level_command_events
                if len(raw) >= 2 and event.get("command") == raw[0]
                and event.get("group") == raw[1]
                and event.get("host_send_start_monotonic_s", float("inf")) <= received_at
                and event.get("connection_generation") == self._connection_generation
                # A command with a matched response is no longer outstanding.
                # Keeping it here made every later GO_TO reply ambiguous.
                and not event.get("response_received")
                and not event.get("late_response_received")
            ]
            classification = (
                "wrong_channel" if channel not in (None, 0) else
                "malformed" if len(raw) != 4 else
                "unmatched" if not candidates else
                "ambiguous" if len(candidates) > 1 or self._high_level_command_dropped else "matched"
            )
            self._high_level_response_sequence += 1
            event = {
                "event_id": self._high_level_response_sequence,
                "host_receive_monotonic_s": received_at,
                "port": 8, "channel": channel, "payload_hex": raw.hex(),
                "wire_event_id": getattr(packet, "wire_event_id", None),
                "result_code": int(raw[3]) if len(raw) == 4 else None,
                "classification": classification,
                "candidate_command_ids": [item["command_id"] for item in candidates],
                "candidate_timing": {
                    str(item["command_id"]): (
                        "within_wait" if item.get("wait_ended_monotonic_s") is None
                        else "late_after_wait"
                    ) for item in candidates
                },
                "connection_generation": self._connection_generation,
            }
            if len(self._high_level_response_events) == self._high_level_response_events.maxlen:
                self._high_level_response_dropped += 1
            self._high_level_response_events.append(event)
            if classification != "matched":
                return
            command = candidates[0]
            in_wait = command.get("wait_ended_monotonic_s") is None
            if in_wait and command.get("response_received"):
                event["classification"] = "duplicate"
                return
            event["timing"] = "within_wait" if in_wait else "late_after_wait"
            if in_wait:
                command.update(
                    response_received=True, response_hex=raw.hex(),
                    result_code=int(raw[3]), accepted=int(raw[3]) == 0,
                    uncertain=False, response_host_receive_monotonic_s=received_at,
                )
                waiter = self._high_level_waiters.get(command["command_id"])
                if waiter is not None:
                    waiter.set()
            else:
                command["late_response_received"] = True
                command.setdefault("late_response_candidates", []).append(dict(event))

    def _record_high_level_command(self, result: dict, data: bytes, started: float) -> dict:
        event = {
            **result,
            "payload_hex": data.hex(),
            "host_send_start_monotonic_s": started,
            "host_return_monotonic_s": time.monotonic(),
        }
        with self._lock:
            self._high_level_command_events.append(event)
            self._high_level_command_events = self._high_level_command_events[-64:]
            self.last_high_level_command = dict(event)
        return event

    def _send_high_level_command(self, data: bytes, *, name: str, allowed: bool,
                                 timeout_s: float = 0.35) -> dict:
        """Send one 2024.10 command and classify missing replies as unknown.

        The command packet is response-less at the cflib API boundary.  This
        aircraft's firmware also emits an errno packet, but its legacy nRF BLE
        bridge can lose that downlink after the command has already executed.
        A timeout must therefore never be treated as command rejection or as
        proof that no motors can be active; physical telemetry and MoCap make
        the final acceptance decision.
        """
        cf = self._require_command(allowed)
        command_started = time.monotonic()
        if not hasattr(cf, "add_port_callback"):
            # Lightweight unit fakes retain the public cflib-shaped surface.
            command = int(data[0])
            if command == 7:
                _command, _group, height, _yaw, _use_yaw, duration = struct.unpack("<BBff?f", data)
                cf.high_level_commander.takeoff(height, duration, yaw=None)
            elif command == 8:
                _command, _group, height, _yaw, _use_yaw, duration = struct.unpack("<BBff?f", data)
                cf.high_level_commander.land(height, duration, yaw=None)
            elif command == 3:
                cf.high_level_commander.stop()
            elif command == 12:
                (_command, _group, relative, linear, x, y, z, yaw, duration) = struct.unpack(
                    "<BBBBfffff", data,
                )
                cf.high_level_commander.go_to(
                    x, y, z, yaw, duration, relative=bool(relative), linear=bool(linear),
                )
            result = {"name": name, "command": command, "response_received": False,
                      "result_code": None, "accepted": None, "mode": "unit-fake-cflib",
                      "gatt_write_return_monotonic_s": None}
            return self._record_high_level_command(result, data, command_started)

        from cflib.crtp.crtpstack import CRTPPacket, CRTPPort

        with self._command_lock:
            ready = threading.Event()
            command = int(data[0])
            group = int(data[1]) if len(data) > 1 else 0
            packet = CRTPPacket()
            packet.set_header(CRTPPort.SETPOINT_HL, 0)
            packet.data = bytes(data)
            with self._lock:
                if self._high_level_callback_cf is not cf:
                    # Register before send; the callback outlives the bounded
                    # wait so late packets cannot disappear at timeout.
                    cf.add_port_callback(CRTPPort.SETPOINT_HL, self._on_high_level_response)
                    self._high_level_callback_cf = cf
                self._high_level_command_sequence += 1
                command_id = self._high_level_command_sequence
                record = {
                    "command_id": command_id, "name": name,
                    "command": command, "group": group,
                    "payload_hex": data.hex(),
                    "connection_generation": self._connection_generation,
                    "host_send_start_monotonic_s": time.monotonic(),
                    "gatt_write_return_monotonic_s": None,
                    "wait_ended_monotonic_s": None,
                    "response_received": False, "late_response_received": False,
                    "result_code": None, "accepted": None, "uncertain": True,
                    "mode": "firmware-command-response",
                }
                self._high_level_command_events.append(record)
                if len(self._high_level_command_events) > 64:
                    self._high_level_command_dropped += 1
                self._high_level_command_events = self._high_level_command_events[-64:]
                self._high_level_waiters[command_id] = ready
            try:
                cf.send_packet(packet)
                gatt_write_return = time.monotonic()
                with self._lock:
                    record["gatt_write_return_monotonic_s"] = gatt_write_return
                    record["transport_complete_monotonic_s"] = gatt_write_return
                    record["transport_completion_semantics"] = (
                        "radio_ack" if is_radio(self.uri) else "gatt_write_return")
                ready.wait(float(timeout_s))
            except Exception as exc:
                with self._lock:
                    record["send_error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                with self._lock:
                    record["wait_ended_monotonic_s"] = time.monotonic()
                    record["host_return_monotonic_s"] = record["wait_ended_monotonic_s"]
                    record["elapsed_s"] = round(
                        record["wait_ended_monotonic_s"] - record["host_send_start_monotonic_s"], 3
                    )
                    self._high_level_waiters.pop(command_id, None)
                    self.last_high_level_command = dict(record)
                    result = dict(record)
            if result["response_received"] and result["result_code"] != 0:
                raise HighLevelCommandRejected(result)
            return result

    def prepare_high_level_control(self, *, allowed: bool) -> dict:
        """Release any stale higher-priority setpoint before a HL command.

        Firmware 2024.10 ignores ``commander.enHighLevel``.  The effective
        hand-off mechanism is the generic commander's notify-setpoint-stop
        packet, which calls ``commanderRelaxPriority()`` in the firmware.
        The BLE link's synchronous send path returns only after the GATT write
        completes; actual command acceptance is still checked separately by
        the high-level firmware response and flight readback.
        """
        cf = self._require_command(allowed, require_contract=True)
        started = time.monotonic()
        cf.commander.send_notify_setpoint_stop(remain_valid_milliseconds=0)
        result = {
            "sent": True,
            "mode": "commanderRelaxPriority-via-notify-setpoint-stop",
            "remain_valid_milliseconds": 0,
            "gatt_completed": True,
            "elapsed_s": round(time.monotonic() - started, 3),
        }
        self.last_high_level_handoff = result
        return result

    def probe_high_level_transport(self, *, allowed: bool) -> dict:
        """Send the non-motor SET_GROUP_MASK(0) command through the flight path.

        The firmware's all-groups value is 0. Using command ID 0 avoids
        confusing its response with a later STOP response: the 2024.10 reply
        has command/group bytes but no per-request sequence number.
        """
        self._require_command(allowed, require_contract=True)
        return self._send_high_level_command(struct.pack("<BB", 0, 0),
                                             name="set_group_mask_probe", allowed=allowed)

    def takeoff(self, height_m: float, duration_s: float, *, allowed: bool) -> dict:
        self._require_command(allowed, require_contract=True)
        data = struct.pack("<BBff?f", 7, 0, float(height_m), 0.0, True, float(duration_s))
        return self._send_high_level_command(data, name="takeoff", allowed=allowed)

    def go_to(self, position_m, yaw_rad: float, duration_s: float, *,
              allowed: bool, mission_verified: bool = False) -> dict:
        """Encode 2024.10 GO_TO_2; execution remains locked before F3.

        Requires: a separately verified mission session and an explicit output
        decision by its controller. Produces: one high-level command attempt.
        Must not require: a future target arrival or hover result.
        """
        if not mission_verified:
            raise PermissionError("GO_TO_2 remains locked until F1/F2 and mission validation")
        self._require_command(allowed, require_contract=True)
        coordinates = tuple(float(value) for value in position_m)
        if len(coordinates) != 3 or not all(math.isfinite(value) for value in coordinates):
            raise ValueError("go_to position must contain three finite metres values")
        yaw = float(yaw_rad)
        duration = float(duration_s)
        if not math.isfinite(yaw) or not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("go_to yaw and positive duration must be finite")
        # Protocol v8: command 12, group 0, absolute target, smooth polynomial.
        data = struct.pack("<BBBBfffff", 12, 0, 0, 0, *coordinates, yaw, duration)
        return self._send_high_level_command(data, name="go_to", allowed=allowed)

    def upload_verified_trajectory(self, payload: bytes, *, trajectory_id: int,
                                   n_pieces: int, allowed: bool) -> dict:
        """Bounded MEM write/readback before motor output; no cflib queue stall.

        A successful GATT write is not proof that the trajectory was stored.
        Every byte is read back from the device before DEFINE_TRAJECTORY.
        """
        from cflib.crtp.crtpstack import CRTPPacket, CRTPPort
        from cflib.crazyflie.mem.memory_element import MemoryElement

        from .poly4d import decode_poly4d
        from .trajectory_memory import transfer_trajectory

        raw = bytes(payload)
        decoded = decode_poly4d(raw, n_pieces)
        cf = self._require_command(allowed, require_contract=True)
        if (not 1 <= trajectory_id <= 255 or not 1 <= n_pieces <= 30
                or len(raw) != 132 * n_pieces):
            raise ValueError("invalid Poly4D trajectory payload")
        memories = cf.mem.get_mems(MemoryElement.TYPE_TRAJ)
        if len(memories) != 1 or len(raw) > memories[0].size:
            raise RuntimeError("trajectory memory missing or too small")
        mem_id = memories[0].id
        digest = hashlib.sha256(raw).hexdigest()
        with self._command_lock:
            self._verified_trajectory = None
            self._trajectory_transfer_evidence = None
            try:
                observed, transfer = transfer_trajectory(cf, mem_id, raw,
                    write_chunk_bytes=25 if is_radio(self.uri) else 14,
                    read_chunk_bytes=24 if is_radio(self.uri) else 12)
            except Exception as exc:
                self._trajectory_transfer_evidence = {
                    'connection_generation': self._connection_generation,
                    'sha256': digest,
                    **getattr(exc, 'transfer_evidence', {}),
                    'error': f'{type(exc).__name__}: {exc}', 'complete': False}
                raise
            self._trajectory_transfer_evidence = {
                'connection_generation': self._connection_generation,
                'sha256': digest, **transfer}
            if bytes(observed) != raw:
                raise RuntimeError("trajectory memory readback mismatch")
        # Firmware 2024.10: command 6, location 1, Poly4D type 0, offset 0.
        defined = self._send_high_level_command(
            struct.pack("<BBBBIB", 6, trajectory_id, 1, 0, 0, n_pieces),
            name="define_trajectory", allowed=allowed, timeout_s=1.0,
        )
        if defined.get("accepted") is not True:
            raise RuntimeError("trajectory definition not acknowledged by firmware")
        evidence = {"trajectory_id": trajectory_id, "n_pieces": n_pieces,
                    "bytes": len(raw), "sha256": digest,
                    "connection_generation": self._connection_generation,
                    "memory_readback_match": True, "definition": defined,
                    "payload_layout": "xyzyaw_8floats_each_then_duration",
                    "decoded_duration_s": sum(p["duration_s"] for p in decoded),
                    "transfer": transfer}
        self._verified_trajectory = evidence
        return evidence

    def start_verified_trajectory(self, *, trajectory_id: int, payload_sha256: str,
                                  allowed: bool, relative_position: bool = True) -> dict:
        evidence = self._verified_trajectory
        if (not evidence or evidence["trajectory_id"] != trajectory_id
                or evidence["sha256"] != payload_sha256
                or evidence["connection_generation"] != self._connection_generation):
            raise PermissionError("trajectory was not verified on this connection")
        # Firmware shifts relative XYZ to its current position at START;
        # yaw coefficients stay absolute.
        packet = struct.pack("<BBBBBf", 5, 0, int(relative_position), 0, trajectory_id, 1.0)
        return self._send_high_level_command(packet, name="start_trajectory", allowed=allowed)

    def set_armed(self, armed: bool, *, allowed: bool) -> None:
        """Request an explicit arm/disarm transition; callers verify readback."""
        cf = self._require_command(allowed, require_contract=True)
        # cflib uses the legacy PLATFORM request automatically for protocol
        # versions below 12, which includes this aircraft's protocol v8.
        cf.supervisor.send_arming_request(bool(armed))

    def supervisor_status(self) -> dict:
        """Decode reviewed supervisor.info bits for the actual CRTP version."""
        with self._lock:
            value = self.telemetry.get("supervisor.info")
            timestamp = self.telemetry_key_timestamps.get("supervisor.info")
            cf = self._cf
            generation = self._connection_generation
            state = self.state
        source = 'log'
        owner = self._supervisor_query
        direct = None if owner is None else owner.last
        if (direct and owner.cf is cf and owner.generation == generation
                and (timestamp is None or direct['host_receive_monotonic_s'] > timestamp)):
            value, timestamp = direct['bitfield'], direct['host_receive_monotonic_s']
            source = direct['source']
        try:
            protocol_version = None if cf is None else int(cf.platform.get_protocol_version())
        except Exception:
            protocol_version = None
        bitfield = None if value is None else int(value)
        age_s = None if timestamp is None else max(0.0, time.monotonic() - timestamp)
        return {
            "available": bitfield is not None,
            # Preflight requests supervisor.info at 500 ms; the flight output
            # block uses 660 ms. Do not call a normal inter-packet interval
            # stale while retaining the separate explicit lock/crash bits.
            "fresh": cf is not None and state in {'connected','ready'} and bitfield is not None and age_s is not None and age_s <= 1.25,
            "source": source,
            "host_receive_monotonic_s": timestamp,
            "connection_generation": generation,
            "age_s": None if age_s is None else round(age_s, 3),
            "bitfield": bitfield,
            "schema": "crazyflie-firmware-2026.08" if protocol_version == 12 else "crazyflie-firmware-2024.10",
            "protocol_version": protocol_version,
            "can_be_armed": bool(bitfield is not None and bitfield & (1 << 0)),
            "is_armed": bool(bitfield is not None and bitfield & (1 << 1)),
            "is_auto_armed": bool(bitfield is not None and bitfield & (1 << 2)),
            "can_fly": bool(bitfield is not None and bitfield & (1 << 3)),
            "is_flying": bool(bitfield is not None and bitfield & (1 << 4)),
            "is_tumbled": bool(bitfield is not None and bitfield & (1 << 5)),
            "is_locked": bool(bitfield is not None and bitfield & (1 << 6)),
            "is_crashed": bool(bitfield is not None and bitfield & (1 << 7)),
            "hlc_flying": bool(bitfield & (1 << 8)) if bitfield is not None and protocol_version == 12 else None,
            "trajectory_finished": bool(bitfield & (1 << 9)) if bitfield is not None and protocol_version == 12 else None,
            "hlc_disabled": bool(bitfield & (1 << 10)) if bitfield is not None and protocol_version == 12 else None,
            "deck_fault": bool(bitfield & (1 << 11)) if bitfield is not None and protocol_version == 12 else None,
        }

    def estimator_health(self, *, maximum_age_s: float = 0.5,
                         require_variance: bool = True) -> dict:
        """Return cached core-state/reset evidence without any BLE request."""
        position_names = ("kalman.stateX", "kalman.stateY", "kalman.stateZ")
        velocity_names = ("kalman.statePX", "kalman.statePY", "kalman.statePZ")
        variance_names = ("kalman.varPX", "kalman.varPY", "kalman.varPZ")
        with self._lock:
            now = time.monotonic()
            position = [self.telemetry.get(name) for name in position_names]
            velocity = [self.telemetry.get(name) for name in velocity_names]
            variance = [self.telemetry.get(name) for name in variance_names]
            ages = {
                name: None if name not in self.telemetry_key_timestamps
                else max(0.0, now - self.telemetry_key_timestamps[name])
                for name in position_names + velocity_names + variance_names
            }
            reset_count = self._kalman_out_of_bounds_count
            reset_since_pulse = reset_count - self._kalman_reset_baseline_count
            reset_last = self._kalman_out_of_bounds_last_monotonic
            variance_timestamps = [
                self.telemetry_key_timestamps.get(name) for name in variance_names
            ]

        def finite(values):
            return all(value is not None and float("-inf") < float(value) < float("inf") for value in values)

        required_names = position_names + velocity_names + (variance_names if require_variance else ())
        required_ages = [ages[name] for name in required_names]
        fresh = all(age is not None and age <= maximum_age_s for age in required_ages)
        max_abs_velocity = None if not finite(velocity) else max(abs(float(value)) for value in velocity)
        variance_sample_monotonic = (
            min(variance_timestamps) if all(value is not None for value in variance_timestamps) else None
        )
        return {
            "fresh": fresh,
            "maximum_age_s": float(maximum_age_s),
            "position_m": position,
            "velocity_mps": velocity,
            "velocity_variance": variance,
            "velocity_variance_sample_monotonic": variance_sample_monotonic,
            "age_s": ages,
            "finite": finite(position) and finite(velocity) and (finite(variance) if require_variance else True),
            "variance_required": bool(require_variance),
            "max_abs_velocity_mps": max_abs_velocity,
            "firmware_bound_position_m": 100.0,
            "firmware_bound_velocity_mps": 10.0,
            "out_of_bounds_count": reset_count,
            "out_of_bounds_since_reset_pulse": reset_since_pulse,
            "out_of_bounds_last_monotonic": reset_last,
        }

    def land(self, height_m: float = 0.0, duration_s: float = 2.5, *, allowed: bool = False) -> dict:
        data = struct.pack("<BBff?f", 8, 0, float(height_m), 0.0, True, float(duration_s))
        return self._send_high_level_command(data, name="land", allowed=allowed)

    def abort(self, *, allowed: bool) -> dict:
        return self._send_high_level_command(struct.pack("<BB", 3, 0), name="stop", allowed=allowed)

    def emergency_stop(self, *, allowed: bool) -> None:
        cf = self._require_command(allowed)
        cf.supervisor.send_emergency_stop()

    def _require_command(self, allowed: bool, *, require_contract: bool = False):
        if not allowed:
            raise PermissionError("flight command output is blocked by the safety gate")
        if require_contract:
            contract = self.compatibility_contract()
            if not contract["flight_critical_ready"]:
                raise PermissionError(
                    "Crazyflie compatibility contract is incomplete: " + "; ".join(contract["blockers"])
                )
        with self._lock:
            cf = self._cf
            state = self.state
        if cf is None or state not in {"connected", "ready"}:
            raise RuntimeError("Crazyflie is not connected")
        if (self.uri or "").lower().startswith("ble://"):
            try:
                physical_link = cf.link.get_status().get("connected") is True
            except Exception:
                physical_link = False
            if not physical_link:
                raise RuntimeError("Crazyflie BLE transport is not connected")
        return cf

    def _on_connected(self, uri: str) -> None:
        with self._lock:
            self.state = "connected"
            self.uri = uri
            self.error = None
            if self.connected_monotonic is None:
                self.connected_monotonic = time.monotonic()
            self._connection_milestones.setdefault("param_toc_connected", time.monotonic())
            # At this callback cflib has already fetched Log TOC, memories and
            # Param TOC. Battery logging does not require all 299 parameter
            # values, so start it immediately in targeted BLE mode.
            if self._param_sync_mode in {"targeted", "on-demand"}:
                self._start_telemetry_locked()

    def _on_link_established(self, uri: str) -> None:
        with self._lock:
            self.state = "link"
            self.uri = uri
            self.error = None
            self.connected_monotonic = time.monotonic()
            self._connection_milestones.setdefault("link_established", self.connected_monotonic)

    def _on_fully_connected(self, uri: str) -> None:
        with self._lock:
            self.state = "ready"
            self.uri = uri
            self.ready_monotonic = time.monotonic()
            self._connection_milestones.setdefault("fully_connected", self.ready_monotonic)
            self._start_telemetry_locked()

    def _start_telemetry_locked(self) -> None:
        if self._telemetry_started or self._cf is None:
            return
        self._telemetry_started = True
        try:
            from cflib.crazyflie.log import LogConfig

            available = self._log_name_map(self._cf)
            battery_voltage = next((name for name in ("pm.vbat", "pm.vbatMV") if name in available), None)
            ble = (self.uri or "").lower().startswith("ble://")
            # Stock 2024.10 BLE downlink was measured at about 9-11 packets/s.
            # The old web-worker defaults requested 22 packets/s while PARAM
            # bootstrap and LED replies used the same downlink. Reserve room
            # for those transactions; radio keeps its original faster rates.
            groups = [
                ("battery", 1000 if ble else 500,
                 # Battery + 2024.10 supervisor.info fit one BLE log packet.
                 # The web prime checks this fresh cached readback before
                 # issuing a button; connection_ready itself stays unchanged.
                 [name for name in (battery_voltage, "pm.state", "supervisor.info")
                  if name and name in available]),
                ("attitude", 500 if ble else 100,
                 [name for name in ("stabilizer.roll", "stabilizer.pitch", "stabilizer.yaw") if name in available]),
                ("position", 500 if ble else 100,
                 [name for name in ("kalman.stateX", "kalman.stateY", "kalman.stateZ") if name in available]),
            ]
            self._log_configs = []
            for label, period_ms, variables in groups:
                if not variables:
                    continue
                config = LogConfig(name=f"mocap-{label}", period_in_ms=period_ms)
                for variable in variables:
                    config.add_variable(available[variable])
                config.data_received_cb.add_callback(self._on_log_data)
                config.error_cb.add_callback(self._on_log_error)
                self._cf.log.add_config(config)
                config.start()
                self._log_configs.append(config)
            self._connection_milestones.setdefault("telemetry_started", time.monotonic())
        except Exception as exc:
            self.error = f"telemetry unavailable: {type(exc).__name__}: {exc}"

    def _on_disconnected(self, uri: str) -> None:
        self._archive_wire_evidence(self._cf)
        with self._lock:
            self.state = "disconnected"
            self.uri = uri
            self._cf = None
            self._direct_param = None
            self._log_configs = []
            self.telemetry = {}
            self.telemetry_timestamp = None
            self.telemetry_key_timestamps = {}
            self.telemetry_key_firmware_timestamps_ms = {}
            self.telemetry_key_event_ids = {}
            self._telemetry_started = False

    def _on_connection_failed(self, uri: str, message: str) -> None:
        self._archive_wire_evidence(self._cf)
        with self._lock:
            self.state = "error"
            self.uri = uri
            self.error = str(message)
            self._cf = None
            self._direct_param = None
            self.telemetry = {}
            self.telemetry_timestamp = None
            self.telemetry_key_timestamps = {}
            self.telemetry_key_firmware_timestamps_ms = {}
            self.telemetry_key_event_ids = {}
            self._telemetry_started = False

    def _on_connection_lost(self, uri: str, message: str) -> None:
        with self._lock:
            self.state = "error"
            self.uri = uri
            self.error = f"connection lost: {message}"
            self._direct_param = None
            self.telemetry = {}
            self.telemetry_timestamp = None
            self.telemetry_key_timestamps = {}
            self.telemetry_key_firmware_timestamps_ms = {}
            self.telemetry_key_event_ids = {}
            self._telemetry_started = False

    def _on_log_data(self, timestamp, data, log_config) -> None:
        with self._lock:
            now = time.monotonic()
            converted = {str(key).replace("\x00", ""): float(value) for key, value in data.items()}
            for source, destination in (
                ("kalman.stateX", "stateEstimate.x"),
                ("kalman.stateY", "stateEstimate.y"),
                ("kalman.stateZ", "stateEstimate.z"),
                ("supervisor.inf", "supervisor.info"),
                ("controller.cmdthrust", "controller.cmd_thrust"),
                ("controller.cmdroll", "controller.cmd_roll"),
                ("controller.cmdpitch", "controller.cmd_pitch"),
                ("controller.rol", "controller.roll"),
                ("controller.pith", "controller.pitch"),
                ("stabilizer.rol", "stabilizer.roll"),
                ("stabilizer.pith", "stabilizer.pitch"),
                ("stabilizer.thrst", "stabilizer.thrust"),
            ):
                if source in converted:
                    converted[destination] = converted[source]
            self.telemetry.update(converted)
            self.telemetry_timestamp = now
            self.telemetry_key_timestamps.update({key: now for key in converted})
            # cflib exposes the 24-bit device timestamp from each log packet.
            # Preserve it raw: no host-clock alignment or wrap inference here.
            device_ms = (timestamp if isinstance(timestamp, int) and not isinstance(timestamp, bool)
                         and 0 <= timestamp < (1 << 24) else None)
            self._log_receive_sequence += 1
            event_id = self._log_receive_sequence
            block_name = str(getattr(log_config, "name", None) or "unknown")
            previous_clock = self._log_clock_by_block.get(block_name)
            clock_epoch = 0 if previous_clock is None else previous_clock[1]
            clock_transition = "missing" if device_ms is None else "normal"
            if device_ms is not None and previous_clock is not None and device_ms < previous_clock[0]:
                clock_epoch += 1
                clock_transition = (
                    "wrap_candidate" if previous_clock[0] - device_ms > (1 << 23)
                    else "backward_reset_or_reorder_unknown"
                )
            if device_ms is not None:
                self._log_clock_by_block[block_name] = (device_ms, clock_epoch)
            event = {
                "event_id": event_id,
                "connection_generation": self._connection_generation,
                "block": block_name,
                "block_id": getattr(log_config, "id", None),
                "host_receive_monotonic_s": now,
                "firmware_timestamp_ms_raw24": device_ms,
                "firmware_clock_epoch": clock_epoch,
                "firmware_clock_transition": clock_transition,
                "values": dict(converted),
            }
            if len(self._log_receive_events) == self._log_receive_events.maxlen:
                self._log_receive_dropped += 1
            self._log_receive_events.append(event)
            self._log_delivery.observe(
                block=block_name, connection_generation=self._connection_generation,
                event_id=event_id, host_receive_s=now, firmware_ms=device_ms,
                clock_epoch=clock_epoch, clock_transition=clock_transition,
            )
            for key in converted:
                self.telemetry_key_event_ids[key] = event_id
                if device_ms is None:
                    self.telemetry_key_firmware_timestamps_ms.pop(key, None)
                else:
                    self.telemetry_key_firmware_timestamps_ms[key] = device_ms
            self._connection_milestones.setdefault("first_telemetry", now)

    def _on_log_error(self, log_config, message: str) -> None:
        del log_config
        with self._lock:
            self.error = f"telemetry error: {message}"

    def _on_console_text(self, text: str) -> None:
        """Collect bounded firmware evidence and count completed reset lines."""
        with self._lock:
            # The 2024.10 console can contain padding NULs at BLE fragment
            # boundaries.  They are transport padding, not part of the boot
            # message, and would otherwise split tokens such as ``CF21``.
            clean_text = str(text).replace("\x00", "")
            combined = self._console_partial + clean_text
            lines = combined.splitlines(keepends=True)
            self._console_partial = ""
            if lines and not lines[-1].endswith(("\n", "\r")):
                self._console_partial = lines.pop()
            now = time.monotonic()
            for line in lines:
                # Legacy BLE fragments have also dropped the 'u' in 'out'
                # on this device, producing the repeatedly observed 'ot'.
                if ("State out of bounds, resetting" in line
                        or "State ot of bounds, resetting" in line):
                    self._kalman_out_of_bounds_count += 1
                    self._kalman_out_of_bounds_last_monotonic = now
                # Deployed 2024.10 prints ``NRF51 version 2024.10 (CF21)``;
                # some releases include a colon after ``version``.
                match = re.search(
                    r"NRF51\s+version\s*:?\s*([^\r\n]+)",
                    line,
                    flags=re.IGNORECASE,
                )
                if match:
                    self._nrf_firmware_version = match.group(1).strip()
                    self._registered_nrf_source = False
                    if self.uri is not None:
                        self._live_nrf_boot_evidence = {
                            "uri": self.uri,
                            "created_at": datetime.now().astimezone().isoformat(),
                            "source": "live STM boot console",
                            "link_status": {"firmware_console_tail": line},
                        }
            self._console_tail = (self._console_tail + clean_text)[-4096:]
