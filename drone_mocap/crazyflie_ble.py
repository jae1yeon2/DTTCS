"""Crazyflie CRTP-over-BLE transport for cflib.

The Crazyflie nRF firmware exposes CRTP packets as one-byte CRTP header plus
up to 30 payload bytes on the official 32-byte GATT characteristic.  This
driver only transports packets; cflib continues to own link echo, Param TOC,
Log TOC, telemetry, and all protocol semantics above CRTP.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import queue
import struct
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any


CRAZYFLIE_SERVICE_UUID = "00000201-1c7f-4f9e-947b-43b7c00a9a08"
CRAZYFLIE_CRTP_UUID = "00000202-1c7f-4f9e-947b-43b7c00a9a08"
CRAZYFLIE_CRTP_UP_UUID = "00000203-1c7f-4f9e-947b-43b7c00a9a08"
CRAZYFLIE_CRTP_DOWN_UUID = "00000204-1c7f-4f9e-947b-43b7c00a9a08"
BLE_URI_PREFIX = "ble://"


@dataclass(frozen=True)
class BleDiscovery:
    uri: str
    address: str
    name: str
    rssi: int | None
    service_uuid_verified: bool
    verification_source: str
    advertised_service_uuids: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _normalize_uuids(values) -> tuple[str, ...]:
    return tuple(sorted({str(value).lower() for value in (values or [])}))


def discovery_from_advertisement(device: Any, advertisement: Any) -> BleDiscovery | None:
    uuids = _normalize_uuids(getattr(advertisement, "service_uuids", None))
    if CRAZYFLIE_SERVICE_UUID not in uuids:
        return None
    address = str(getattr(device, "address", "")).strip()
    if not address:
        return None
    name = str(getattr(advertisement, "local_name", None) or getattr(device, "name", None) or "Crazyflie")
    rssi = getattr(advertisement, "rssi", None)
    return BleDiscovery(
        uri=BLE_URI_PREFIX + address,
        address=address,
        name=name,
        rssi=None if rssi is None else int(rssi),
        service_uuid_verified=True,
        verification_source="advertisement",
        advertised_service_uuids=uuids,
    )


async def _discover(timeout_s: float) -> list[BleDiscovery]:
    from bleak import BleakScanner

    discovered = await BleakScanner.discover(timeout=timeout_s, return_adv=True)
    results = []
    for device, advertisement in discovered.values():
        item = discovery_from_advertisement(device, advertisement)
        name = str(getattr(advertisement, "local_name", None) or getattr(device, "name", None) or "")
        # Current Crazyflie nRF firmware on the tested CF 2.1+ advertises its
        # product name and Device Information service, but not the custom CRTP
        # UUID. Do not open a throw-away GATT session here: this aircraft can
        # stop advertising after that disconnect. The one real connection
        # verifies the official service and all CRTP characteristics before it
        # accepts any packets.
        if item is None and name.startswith("Crazyflie-"):
            item = BleDiscovery(
                uri=BLE_URI_PREFIX + str(device.address),
                address=str(device.address),
                name=name,
                rssi=None if advertisement.rssi is None else int(advertisement.rssi),
                service_uuid_verified=False,
                verification_source="name-candidate; GATT verified on the real connection",
                advertised_service_uuids=_normalize_uuids(advertisement.service_uuids),
            )
        if item is not None:
            results.append(item)
    return sorted(results, key=lambda item: (item.rssi is None, -(item.rssi or -999)))


def scan_ble_devices(timeout_s: float = 6.0) -> list[BleDiscovery]:
    return asyncio.run(_discover(float(timeout_s)))


def register_ble_driver() -> None:
    import cflib.crtp

    if CrazyflieBleDriver not in cflib.crtp.CLASSES:
        cflib.crtp.CLASSES.insert(0, CrazyflieBleDriver)


class CrazyflieBleDriver:
    """Synchronous cflib LinkDriver facade backed by a private asyncio loop."""

    needs_resending = False

    def __init__(self):
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._client = None
        self._receive: queue.Queue = queue.Queue()
        self._link_error_callback = None
        self._closing = False
        self._connected = False
        self._address: str | None = None
        self._name: str | None = None
        self._packets_tx = 0
        self._packets_rx = 0
        self._last_error: str | None = None
        self._write_lock = threading.Lock()
        self._async_write_lock = None
        self._tx_task = None
        self._tx_queue = None
        self._tx_wakeup = None
        self._tx_sequence = 0
        self._tx_state_lock = threading.Lock()
        self._latest_localization = None
        self._queue_wait_samples_ms: list[float] = []
        self._gatt_samples_ms: list[float] = []
        self._localization_completion_times: list[float] = []
        self._localization_capture_to_completion_samples_ms: list[float] = []
        self._last_localization_captured_at: float | None = None
        self._localization_submitted = 0
        self._localization_completed = 0
        self._localization_replaced = 0
        self._localization_expired = 0
        self._localization_trace: list[dict] = []
        self._tx_deadline_misses = 0
        self._tx_errors = 0
        self._poll_packets_tx = 0
        self._tx_pid = 0
        self._rx_pid = -1
        self._rx_length = 0
        self._rx_buffer = bytearray()
        self._rx_control = -1
        self._legacy_fragmentation: bool | None = None
        self._raw_notification_samples: list[str] = []
        self._decoded_packet_samples: list[str] = []
        self._accept_packets = False
        self._rx_fragment_started_monotonic: float | None = None
        self._rx_last_completed_pid: int | None = None
        self._rx_fragment_starts = 0
        self._rx_fragment_completions = 0
        self._rx_pid_gaps = 0
        self._rx_pid_mismatches = 0
        self._rx_fragment_timeouts = 0
        self._rx_single_packets = 0
        self._fragment_events: list[dict] = []
        self._packet_trace: list[dict] = []
        self._wire_lock = threading.Lock()
        self._wire_events: deque[dict] = deque(maxlen=32768)
        self._wire_event_sequence = 0
        self._wire_events_dropped = 0
        self._rx_notification_ids: list[int] = []
        self._tx_single_packets = 0
        self._tx_fragment_starts = 0
        self._tx_fragment_completions = 0
        self._tx_fragment_errors = 0
        self._connected_monotonic: float | None = None
        self._last_nonpoll_tx_monotonic = 0.0

    @staticmethod
    def _address_from_uri(uri: str) -> str:
        from cflib.crtp.exceptions import WrongUriType

        if not str(uri).lower().startswith(BLE_URI_PREFIX):
            raise WrongUriType("not a Crazyflie BLE URI")
        address = str(uri)[len(BLE_URI_PREFIX):].split("?", 1)[0].strip()
        if not address:
            raise ValueError("BLE URI is missing a device address")
        return address

    def _start_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._run_loop, name="crazyflie-ble", daemon=True)
        self._loop_thread.start()

    def _run_loop(self) -> None:
        assert self._loop is not None
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def connect(self, uri, radio_link_statistics_callback=None, link_error_callback=None):
        del radio_link_statistics_callback
        self._address = self._address_from_uri(uri)
        self._link_error_callback = link_error_callback
        self._closing = False
        self._start_loop()
        assert self._loop is not None
        future = asyncio.run_coroutine_threadsafe(self._connect_async(), self._loop)
        try:
            future.result(timeout=20.0)
        except Exception:
            self.close()
            raise

    async def _connect_async(self) -> None:
        from bleak import BleakClient

        self._client = BleakClient(self._address, disconnected_callback=self._on_disconnected)
        await self._client.connect(timeout=15.0)
        services = self._client.services
        if services.get_service(CRAZYFLIE_SERVICE_UUID) is None:
            raise RuntimeError("connected BLE device does not expose the official Crazyflie service UUID")
        characteristic = services.get_characteristic(CRAZYFLIE_CRTP_UUID)
        up_characteristic = services.get_characteristic(CRAZYFLIE_CRTP_UP_UUID)
        down_characteristic = services.get_characteristic(CRAZYFLIE_CRTP_DOWN_UUID)
        if characteristic is None or up_characteristic is None or down_characteristic is None:
            raise RuntimeError("official Crazyflie CRTP GATT characteristic set is incomplete")
        self._name = self._address
        self._async_write_lock = asyncio.Lock()
        self._tx_queue = asyncio.PriorityQueue()
        self._tx_wakeup = asyncio.Event()
        await self._client.start_notify(CRAZYFLIE_CRTP_DOWN_UUID, self._on_notification)
        self._connected = True
        self._connected_monotonic = time.monotonic()
        self._tx_task = asyncio.create_task(self._tx_scheduler())
        # Responses can remain queued in the STM/nRF bridge when an earlier
        # diagnostic link was closed mid-TOC. Drain them before cflib starts a
        # new connection state machine, otherwise an old VERSION_GET_FIRMWARE
        # reply can arrive while cflib is waiting for VERSION_GET_PROTOCOL.
        await asyncio.sleep(0.35)
        self._receive = queue.Queue()
        self._rx_buffer.clear()
        self._rx_pid = -1
        self._rx_control = -1
        self._accept_packets = True

    def _on_notification(self, _characteristic, data: bytearray) -> None:
        if not data:
            return
        now = time.monotonic()
        notification_id = self._record_wire_event("ble_notification", bytes(data), now)
        if (
            self._rx_buffer
            and self._rx_fragment_started_monotonic is not None
            and now - self._rx_fragment_started_monotonic > 0.25
        ):
            self._rx_fragment_timeouts += 1
            self._trace_fragment("timeout", self._rx_pid, self._rx_length)
            self._reset_rx_fragments()
        if len(self._raw_notification_samples) < 12:
            self._raw_notification_samples.append(bytes(data).hex())
        control = int(data[0])
        start = bool(control & 0x80)
        pid = (control >> 5) & 0x03
        encoded_length = control & 0x1F
        # Current framing stores (length - 1); stock 2024.10 stores length.
        # Once the repeated-header legacy continuation has identified the
        # latter, this distinction is also required for a single packet whose
        # CRTP payload is exactly 19 bytes (0x93).  Treating it as current
        # framing would wait forever for a continuation that will never come.
        length = encoded_length if self._legacy_fragmentation else encoded_length + 1
        # nRF firmware before Bitcraze fix #125 repeated the first fragment
        # header for the continuation and encoded the raw length (not len-1).
        # The observed stock CF 2.1+ firmware uses this exact legacy format.
        if start and self._rx_buffer and control == self._rx_control:
            self._legacy_fragmentation = True
            self._rx_buffer.extend(data[1:])
            self._rx_notification_ids.append(notification_id)
            legacy_length = encoded_length
            raw = bytes(self._rx_buffer[:legacy_length])
            notification_ids = list(self._rx_notification_ids)
            self._rx_fragment_completions += 1
            self._trace_fragment("complete-legacy", pid, legacy_length)
            self._reset_rx_fragments()
            self._queue_crtp(raw, notification_ids=notification_ids)
            return
        if start and self._legacy_fragmentation is None and encoded_length <= 19:
            payload_length = len(data) - 1
            if payload_length == encoded_length:
                self._legacy_fragmentation = True
                length = encoded_length
            elif payload_length == encoded_length + 1:
                self._legacy_fragmentation = False
                length = encoded_length + 1
        if start and length <= 19:
            self._rx_single_packets += 1
            self._queue_crtp(bytes(data[1 : 1 + length]), notification_ids=[notification_id])
            return
        if start:
            if self._rx_buffer:
                self._trace_fragment("replaced", self._rx_pid, self._rx_length)
                self._reset_rx_fragments()
            self._rx_pid = pid
            self._rx_length = length
            self._rx_control = control
            self._rx_buffer = bytearray(data[1:])
            self._rx_notification_ids = [notification_id]
            self._rx_fragment_started_monotonic = now
            self._rx_fragment_starts += 1
            self._trace_fragment("start", pid, length)
            return
        if pid != self._rx_pid:
            self._last_error = "BLE CRTPDOWN continuation PID mismatch"
            self._rx_pid_mismatches += 1
            self._trace_fragment("pid-mismatch", pid, self._rx_length)
            self._reset_rx_fragments()
            return
        self._rx_buffer.extend(data[1:])
        self._rx_notification_ids.append(notification_id)
        raw = bytes(self._rx_buffer[: self._rx_length])
        notification_ids = list(self._rx_notification_ids)
        self._rx_fragment_completions += 1
        self._trace_fragment("complete-current", pid, self._rx_length)
        self._record_completed_pid(pid)
        self._reset_rx_fragments()
        self._legacy_fragmentation = False
        self._queue_crtp(raw, notification_ids=notification_ids)

    def _reset_rx_fragments(self) -> None:
        self._rx_buffer.clear()
        self._rx_pid = -1
        self._rx_length = 0
        self._rx_control = -1
        self._rx_fragment_started_monotonic = None
        self._rx_notification_ids = []

    def _record_completed_pid(self, pid: int) -> None:
        if self._rx_last_completed_pid is not None:
            expected = (self._rx_last_completed_pid + 1) % 4
            if pid != expected:
                self._rx_pid_gaps += 1
                self._trace_fragment("pid-gap", pid, 0)
        self._rx_last_completed_pid = pid

    def _trace_fragment(self, event: str, pid: int, length: int) -> None:
        self._fragment_events.append({
            "event": event,
            "pid": int(pid),
            "length": int(length),
            "at_s": round(time.monotonic(), 3),
        })
        if len(self._fragment_events) > 32:
            self._fragment_events = self._fragment_events[-32:]

    def _record_wire_event(self, kind: str, raw: bytes, at: float, **details) -> int:
        """Keep bounded raw evidence in RAM; callbacks never write files."""
        with self._wire_lock:
            self._wire_event_sequence += 1
            event_id = self._wire_event_sequence
            if len(self._wire_events) == self._wire_events.maxlen:
                self._wire_events_dropped += 1
            self._wire_events.append({
                "event_id": event_id, "kind": kind,
                "host_monotonic_s": at, "raw_hex": raw.hex(), **details,
            })
            return event_id

    def wire_evidence(self) -> dict:
        with self._wire_lock:
            events = [dict(event) for event in self._wire_events]
            return {
                "events": events, "dropped": self._wire_events_dropped,
                "first_event_id": None if not events else events[0]["event_id"],
                "last_event_id": None if not events else events[-1]["event_id"],
            }

    def _queue_crtp(self, raw: bytes, *, notification_ids: list[int] | None = None) -> None:
        if not raw or not self._accept_packets:
            return
        wire_id = self._record_wire_event(
            "crtp_packet", raw, time.monotonic(),
            notification_ids=list(notification_ids or []),
            port=(raw[0] >> 4) & 0x0F, channel=raw[0] & 0x03,
        )
        self._trace_packet("rx", "notification-decoded", raw)
        if len(self._decoded_packet_samples) < 12:
            self._decoded_packet_samples.append(raw.hex())
        from cflib.crtp.crtpstack import CRTPPacket

        packet = CRTPPacket(int(raw[0]), bytes(raw[1:]))
        try:
            packet.wire_event_id = wire_id
        except AttributeError:
            # Some cflib builds use slotted packet objects. Raw CRTP evidence
            # remains available by payload and monotonic receive time.
            pass
        self._receive.put(packet)
        self._packets_rx += 1

    def _trace_packet(self, direction: str, event: str, raw: bytes, *,
                      pid: int | None = None, gatt_write: int | None = None,
                      elapsed_ms: float | None = None, error: str | None = None) -> None:
        """Record bounded wire evidence without logging high-rate NULL polls."""
        if raw == b"\xff":
            return
        header = int(raw[0]) if raw else 0
        self._packet_trace.append({
            "at_monotonic_s": round(time.monotonic(), 6),
            "direction": direction,
            "event": event,
            "port": (header >> 4) & 0x0F,
            "channel": header & 0x03,
            "crtp_payload_bytes": max(0, len(raw) - 1),
            "ble_raw_bytes": len(raw),
            "fragmented": len(raw) > 20,
            "pid": pid,
            "gatt_write": gatt_write,
            "elapsed_ms": None if elapsed_ms is None else round(float(elapsed_ms), 3),
            "error": error,
        })
        if len(self._packet_trace) > 256:
            self._packet_trace = self._packet_trace[-256:]

    def _on_disconnected(self, _client) -> None:
        self._connected = False
        if not self._closing and self._link_error_callback is not None:
            self._last_error = "Crazyflie BLE connection lost"
            self._link_error_callback(self._last_error)

    def send_packet(self, packet) -> None:
        if self._closing:
            return
        if not self._connected or self._client is None or self._loop is None:
            raise RuntimeError("Crazyflie BLE link is not connected")
        raw = bytes((packet.get_header(),)) + bytes(packet.data)
        if len(raw) > 31:
            raise ValueError("CRTP packet exceeds BLE characteristic payload")
        completion: concurrent.futures.Future = concurrent.futures.Future()
        self._enqueue_control(raw, completion)
        try:
            completion.result(timeout=4.25)
        except Exception:
            # cflib can finish a latency sender immediately after close.
            if self._closing:
                return
            raise

    @staticmethod
    def _priority_for_raw(raw: bytes) -> int:
        """Map CRTP ports to the fixed flight-safety transmit priority."""
        port = (int(raw[0]) >> 4) & 0x0F
        if port == 0x09:  # SUPERVISOR emergency stop
            return 0
        if port in {0x03, 0x07, 0x08}:  # commander and high-level setpoints
            return 1
        if port in {0x02, 0x05, 0x0F}:  # parameter, logging and link control
            return 2
        if port == 0x06:  # localization; latest-only API is preferred
            return 3
        return 2

    def _enqueue_control(self, raw: bytes, completion: concurrent.futures.Future) -> None:
        loop = self._loop
        if loop is None or self._tx_queue is None:
            raise RuntimeError("Crazyflie BLE transmit scheduler is unavailable")
        now = time.monotonic()
        with self._tx_state_lock:
            sequence = self._tx_sequence
            self._tx_sequence += 1
        item = {
            "kind": "control",
            "raw": raw,
            "enqueued_at": now,
            "deadline_at": now + 4.0,
            "completion": completion,
        }

        def enqueue() -> None:
            if self._tx_queue is None or self._tx_wakeup is None:
                if not completion.done():
                    completion.set_exception(RuntimeError("BLE transmit scheduler stopped"))
                return
            self._tx_queue.put_nowait((self._priority_for_raw(raw), sequence, item))
            self._tx_wakeup.set()

        loop.call_soon_threadsafe(enqueue)

    def _record_localization(self, item: dict, event: str, at: float, **details) -> None:
        """Bounded host-only evidence; never denotes firmware reception."""
        entry = {
            "event": event,
            "at_monotonic_s": float(at),
            "capture_sequence": item.get("capture_sequence"),
            "captured_at_monotonic_s": item.get("captured_at"),
            "mocap_world_xyz_m": item.get("mocap_world_xyz_m"),
            "local_xyz_m": item.get("local_xyz_m"),
            **details,
        }
        with self._tx_state_lock:
            self._localization_trace.append(entry)
            if len(self._localization_trace) > 8192:
                del self._localization_trace[:len(self._localization_trace) - 8192]

    def localization_trace(self, *, clear: bool = False) -> list[dict]:
        """Return the host transmit timeline separately from frequent status polls."""
        with self._tx_state_lock:
            result = [dict(entry) for entry in self._localization_trace]
            if clear:
                self._localization_trace.clear()
        return result

    def submit_localization(self, packet, *, captured_at: float, deadline_s: float = 0.25,
                            capture_sequence: int | None = None,
                            mocap_world_xyz_m=None) -> bool:
        """Queue only the newest external-position packet without blocking.

        A localization sample that waits past its capture deadline is discarded;
        sending an old position later is less safe than dropping it.
        """
        if self._closing or not self._connected or self._loop is None:
            return False
        raw = bytes((packet.get_header(),)) + bytes(packet.data)
        if len(raw) > 31:
            raise ValueError("CRTP packet exceeds BLE characteristic payload")
        now = time.monotonic()
        local_xyz = list(struct.unpack("<fff", bytes(packet.data))) if len(packet.data) == 12 else None
        item = {
            "kind": "localization",
            "raw": raw,
            "enqueued_at": now,
            "captured_at": float(captured_at),
            "capture_sequence": None if capture_sequence is None else int(capture_sequence),
            "mocap_world_xyz_m": (None if mocap_world_xyz_m is None
                                  else [float(value) for value in mocap_world_xyz_m]),
            "local_xyz_m": local_xyz,
            "deadline_at": float(captured_at) + float(deadline_s),
            "completion": None,
        }
        replaced = None
        with self._tx_state_lock:
            self._localization_submitted += 1
            if self._latest_localization is not None:
                self._localization_replaced += 1
                replaced = self._latest_localization
            self._latest_localization = item
        if replaced is not None:
            self._record_localization(replaced, "replaced_before_write", now,
                                      replacement_sequence=item["capture_sequence"])
        self._record_localization(item, "queue_enter", now)
        loop = self._loop
        wakeup = self._tx_wakeup
        if loop is not None and wakeup is not None:
            loop.call_soon_threadsafe(wakeup.set)
        return True

    async def _write_crtp(self, raw: bytes) -> None:
        assert self._client is not None and self._async_write_lock is not None
        async with self._async_write_lock:
            if len(raw) <= 20:
                # Match Bitcraze's reference iOS transport: wait for the GATT
                # write acknowledgement before clocking the bridge again.  A
                # stream of write-without-response NULL packets can overrun the
                # stock 2024.10 nRF bridge and drop the real cflib request.
                started = time.monotonic()
                try:
                    await self._client.write_gatt_char(CRAZYFLIE_CRTP_UUID, raw, response=True)
                except Exception as exc:
                    self._trace_packet("tx", "gatt-error", raw,
                                       elapsed_ms=(time.monotonic() - started) * 1000.0,
                                       error=f"{type(exc).__name__}: {exc}")
                    raise
                if raw != b"\xff":
                    self._tx_single_packets += 1
                    self._trace_packet("tx", "gatt-complete", raw, gatt_write=1,
                                       elapsed_ms=(time.monotonic() - started) * 1000.0)
                return
            pid = self._tx_pid
            self._tx_pid = (self._tx_pid + 1) % 4
            encoded_length = len(raw) if self._legacy_fragmentation else len(raw) - 1
            first_control = 0x80 | (pid << 5) | (encoded_length & 0x1F)
            started = time.monotonic()
            self._tx_fragment_starts += 1
            try:
                await self._client.write_gatt_char(
                    CRAZYFLIE_CRTP_UP_UUID, bytes((first_control,)) + raw[:19], response=True
                )
                self._trace_packet("tx", "fragment-complete", raw, pid=pid, gatt_write=1,
                                   elapsed_ms=(time.monotonic() - started) * 1000.0)
                await self._client.write_gatt_char(
                    CRAZYFLIE_CRTP_UP_UUID, bytes((pid << 5,)) + raw[19:], response=True
                )
            except Exception as exc:
                self._tx_fragment_errors += 1
                self._trace_packet("tx", "fragment-error", raw, pid=pid,
                                   elapsed_ms=(time.monotonic() - started) * 1000.0,
                                   error=f"{type(exc).__name__}: {exc}")
                raise
            self._tx_fragment_completions += 1
            self._trace_packet("tx", "packet-complete", raw, pid=pid, gatt_write=2,
                               elapsed_ms=(time.monotonic() - started) * 1000.0)

    @staticmethod
    def _bounded_append(values: list[float], value: float, limit: int = 256) -> None:
        values.append(float(value))
        if len(values) > limit:
            del values[:-limit]

    async def _tx_scheduler(self) -> None:
        """Own every GATT write; NULL polling happens only while truly idle."""
        assert self._client is not None and self._async_write_lock is not None
        try:
            while self._connected:
                item = None
                if self._tx_queue is not None:
                    try:
                        _priority, _sequence, item = self._tx_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                if item is None:
                    with self._tx_state_lock:
                        item = self._latest_localization
                        self._latest_localization = None
                if item is not None:
                    now = time.monotonic()
                    completion = item.get("completion")
                    if now > item["deadline_at"]:
                        self._tx_deadline_misses += 1
                        if item["kind"] == "localization":
                            self._localization_expired += 1
                            self._record_localization(item, "expired_before_write", now)
                        if completion is not None and not completion.done():
                            completion.set_exception(TimeoutError("BLE transmit deadline expired"))
                        continue
                    started = time.monotonic()
                    if item["kind"] == "localization":
                        self._record_localization(item, "write_start", started)
                    try:
                        await self._write_crtp(item["raw"])
                    except Exception as exc:
                        self._tx_errors += 1
                        self._last_error = f"BLE transmit: {type(exc).__name__}: {exc}"
                        if item["kind"] == "localization":
                            self._record_localization(item, "gatt_error", time.monotonic(),
                                                      error=f"{type(exc).__name__}: {exc}")
                        if completion is not None and not completion.done():
                            completion.set_exception(exc)
                        if not self._closing and self._link_error_callback is not None:
                            self._link_error_callback(self._last_error)
                        continue
                    finished = time.monotonic()
                    self._bounded_append(self._queue_wait_samples_ms, (started - item["enqueued_at"]) * 1000.0)
                    self._bounded_append(self._gatt_samples_ms, (finished - started) * 1000.0)
                    self._packets_tx += 1
                    self._last_nonpoll_tx_monotonic = finished
                    if item["kind"] == "localization":
                        self._record_localization(
                            item, "gatt_complete", finished,
                            capture_to_gatt_complete_ms=(finished - item["captured_at"]) * 1000.0,
                        )
                        self._localization_completed += 1
                        self._bounded_append(self._localization_completion_times, finished)
                        self._bounded_append(
                            self._localization_capture_to_completion_samples_ms,
                            (finished - item["captured_at"]) * 1000.0,
                        )
                        self._last_localization_captured_at = item["captured_at"]
                    if completion is not None and not completion.done():
                        completion.set_result(True)
                    continue

                # A null packet clocks pending downlink data, but never races a
                # real request because this scheduler is the only GATT writer.
                if self._tx_wakeup is not None:
                    self._tx_wakeup.clear()
                queue_ready = self._tx_queue is not None and not self._tx_queue.empty()
                with self._tx_state_lock:
                    localization_ready = self._latest_localization is not None
                if queue_ready or localization_ready:
                    continue
                await self._write_crtp(b"\xff")
                self._poll_packets_tx += 1
                if self._tx_wakeup is not None:
                    try:
                        await asyncio.wait_for(self._tx_wakeup.wait(), timeout=0.02)
                    except asyncio.TimeoutError:
                        pass
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._last_error = f"BLE downlink poll: {type(exc).__name__}: {exc}"
            if not self._closing and self._link_error_callback is not None:
                self._link_error_callback(self._last_error)

    def receive_packet(self, wait=0):
        try:
            if wait < 0:
                return self._receive.get(True)
            if wait == 0:
                return self._receive.get(False)
            return self._receive.get(True, float(wait))
        except queue.Empty:
            return None

    def close(self) -> None:
        self._closing = True
        loop, client = self._loop, self._client
        if loop is not None and client is not None:
            future = asyncio.run_coroutine_threadsafe(self._disconnect_async(), loop)
            try:
                future.result(timeout=6.0)
            except Exception as exc:
                self._last_error = f"BLE close: {type(exc).__name__}: {exc}"
        self._connected = False
        self._client = None
        if loop is not None:
            loop.call_soon_threadsafe(loop.stop)
        if self._loop_thread is not None and self._loop_thread is not threading.current_thread():
            self._loop_thread.join(timeout=3.0)
        if loop is not None and not loop.is_running():
            loop.close()
        self._loop = None
        self._loop_thread = None

    async def _disconnect_async(self) -> None:
        if self._tx_task is not None:
            self._tx_task.cancel()
            await asyncio.gather(self._tx_task, return_exceptions=True)
            self._tx_task = None
        if self._tx_queue is not None:
            while True:
                try:
                    _priority, _sequence, item = self._tx_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                completion = item.get("completion")
                if completion is not None and not completion.done():
                    completion.set_exception(RuntimeError("BLE link closed"))
        with self._tx_state_lock:
            self._latest_localization = None
        if self._client is not None and self._client.is_connected:
            # BlueZ may stop answering stop_notify after a dropped link. A
            # stuck notification teardown must not consume close()'s whole
            # six-second budget and prevent the actual disconnect attempt.
            try:
                await asyncio.wait_for(
                    self._client.stop_notify(CRAZYFLIE_CRTP_DOWN_UUID), timeout=2.0)
            except Exception as exc:
                self._last_error = f"BLE stop_notify: {type(exc).__name__}: {exc}"
            try:
                await asyncio.wait_for(self._client.disconnect(), timeout=3.0)
            except Exception as exc:
                self._last_error = f"BLE disconnect: {type(exc).__name__}: {exc}"

    def get_status(self):
        now = time.monotonic()
        with self._tx_state_lock:
            localization_times = list(self._localization_completion_times)
            localization_pending = int(self._latest_localization is not None)
            submitted = self._localization_submitted
            completed = self._localization_completed
            replaced = self._localization_replaced
            expired = self._localization_expired
            capture_to_completion = list(self._localization_capture_to_completion_samples_ms)
            last_captured_at = self._last_localization_captured_at
        recent_localization = [value for value in localization_times if now - value <= 5.0]
        intervals = [b - a for a, b in zip(recent_localization, recent_localization[1:])]

        def percentile(values: list[float], fraction: float):
            if not values:
                return None
            ordered = sorted(values)
            return round(ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))], 3)

        return {
            "transport": "ble",
            "connected": self._connected,
            "address": self._address,
            "name": self._name,
            "service_uuid_verified": self._connected,
            "service_uuid": CRAZYFLIE_SERVICE_UUID,
            "crtp_characteristic_uuid": CRAZYFLIE_CRTP_UUID,
            "crtp_up_characteristic_uuid": CRAZYFLIE_CRTP_UP_UUID,
            "crtp_down_characteristic_uuid": CRAZYFLIE_CRTP_DOWN_UUID,
            "packets_tx": self._packets_tx,
            "poll_packets_tx": self._poll_packets_tx,
            "poll_mode": "single-writer; NULL only when real transmit queue is idle",
            "packets_rx": self._packets_rx,
            "tx_scheduler": {
                "control_queue_depth": 0 if self._tx_queue is None else self._tx_queue.qsize(),
                "localization_pending": localization_pending,
                "localization_submitted": submitted,
                "localization_completed": completed,
                "localization_replaced": replaced,
                "localization_expired": expired,
                "localization_rate_hz_5s": round(len(recent_localization) / 5.0, 3),
                "localization_max_completion_gap_s": None if not intervals else round(max(intervals), 3),
                # The rolling maximum is a stress-test metric, not the age of
                # the position feed right now. A recovered one-off gap must
                # not remain an in-flight fault for the next five seconds.
                "last_localization_completion_age_s": (
                    None if not localization_times else round(max(0.0, now - localization_times[-1]), 3)
                ),
                "localization_capture_to_gatt_complete_p50_ms": percentile(capture_to_completion, 0.50),
                "localization_capture_to_gatt_complete_p95_ms": percentile(capture_to_completion, 0.95),
                "localization_capture_to_gatt_complete_max_ms": None if not capture_to_completion else round(max(capture_to_completion), 3),
                "last_localization_capture_age_s": None if last_captured_at is None else round(now - last_captured_at, 3),
                "queue_wait_p95_ms": percentile(self._queue_wait_samples_ms, 0.95),
                "gatt_p95_ms": percentile(self._gatt_samples_ms, 0.95),
                "deadline_misses": self._tx_deadline_misses,
                "errors": self._tx_errors,
            },
            "raw_notification_samples": list(self._raw_notification_samples),
            "decoded_packet_samples": list(self._decoded_packet_samples),
            "packet_trace": list(self._packet_trace),
            "framing": "legacy" if self._legacy_fragmentation else "current" if self._legacy_fragmentation is False else "undetermined",
            "fragmentation": {
                "tx_single_packets": self._tx_single_packets,
                "tx_starts": self._tx_fragment_starts,
                "tx_completions": self._tx_fragment_completions,
                "tx_errors": self._tx_fragment_errors,
                "starts": self._rx_fragment_starts,
                "completions": self._rx_fragment_completions,
                "single_packets": self._rx_single_packets,
                "pid_gaps": self._rx_pid_gaps,
                "pid_mismatches": self._rx_pid_mismatches,
                "timeouts": self._rx_fragment_timeouts,
                "in_progress": bool(self._rx_buffer),
                "events": list(self._fragment_events),
            },
            "error": self._last_error,
        }

    def get_name(self):
        return "ble"

    def scan_interface(self, address=None):
        results = scan_ble_devices()
        if address:
            needle = str(address).lower()
            results = [item for item in results if item.address.lower() == needle]
        return [(item.uri, f"{item.name} · RSSI {item.rssi} dBm · official service verified") for item in results]

    def enum(self):
        return self.scan_interface()

    def get_help(self):
        return "ble://<device-address>"
