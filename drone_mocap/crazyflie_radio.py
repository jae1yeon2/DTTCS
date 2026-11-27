"""Instrumented Crazyradio adapter for cflib 0.1.33.

The upstream RadioManager and SafeLink thread still own USB, retransmission,
sequence bits and RX. This adapter selects pending packets and observes actual
radio ACKs; an ACK is not evidence that the STM estimator consumed a position.
No packet already selected by SafeLink is replaced or cancelled in flight.
"""
from __future__ import annotations

import heapq
import math
import queue
import struct
import threading
import time
from collections import deque
from concurrent.futures import Future, TimeoutError
from importlib.metadata import version

from cflib.crtp.radiodriver import RadioDriver, RadioManager, _RadioDriverThread


def register_radio_driver():
    import cflib.crtp
    if CrazyflieRadioDriver not in cflib.crtp.CLASSES:
        cflib.crtp.CLASSES.insert(0, CrazyflieRadioDriver)


def _raw(packet):
    return bytes([packet.get_header()]) + bytes(packet.data)


def _same_packet(a, b):
    return bool(a and b) and a[0] & 0xF3 == b[0] & 0xF3 and a[1:] == b[1:]


def _priority(raw):
    port = raw[0] >> 4
    # HL STOP=3, LAND=2/8; supervisor emergency/arming has its own port.
    if port == 9 or (port == 8 and len(raw) > 1 and raw[1] in (2, 3, 8)):
        return 0
    return 1 if port in (3, 7, 8) else 3 if port == 6 else 2


def _percentile(values, fraction):
    ordered = sorted(values)
    return None if not ordered else ordered[int((len(ordered)-1)*fraction)]


class _PendingPackets:
    """Queue interface used by the upstream SafeLink thread; latest XYZ only."""
    def __init__(self, owner):
        self.owner = owner

    def empty(self):
        with self.owner._condition:
            return not self.owner._controls and self.owner._latest is None

    def get(self, block=True, timeout=None):
        owner = self.owner
        deadline = None if timeout is None else time.monotonic() + timeout
        with owner._condition:
            while True:
                now = time.monotonic()
                item = None
                if owner._controls:
                    _, _, item = heapq.heappop(owner._controls)
                elif owner._latest is not None:
                    item, owner._latest = owner._latest, None
                if item is not None:
                    if item['future'].cancelled() or now > item['deadline']:
                        owner._expired(item, now)
                        continue
                    if not item['future'].set_running_or_notify_cancel():
                        continue
                    item['selected_at'] = now
                    owner._current = item
                    owner._queue_wait.append((now-item['enqueued_at'])*1000)
                    return item['packet']
                if owner._closed or not block or (deadline is not None and now >= deadline):
                    raise queue.Empty
                owner._condition.wait(None if deadline is None else max(0, deadline-now))


class _RadioTap:
    def __init__(self, radio, owner):
        self.radio, self.owner = radio, owner

    def __getattr__(self, name):
        return getattr(self.radio, name)

    def send_packet(self, data):
        raw = bytes(data)
        started = time.monotonic()
        self.owner._write_started(raw, started)
        try:
            ack = self.radio.send_packet(data)
        except Exception as exc:
            self.owner._failed(str(exc))
            raise
        self.owner._write_returned(raw, started, time.monotonic(), ack)
        return ack


class CrazyflieRadioDriver(RadioDriver):
    def __init__(self):
        super().__init__()
        self._condition = threading.Condition(threading.RLock())
        self._controls = []
        self._sequence = 0
        self._latest = self._current = None
        self._closed = True
        self._connected = False
        self._last_capture = None
        self._counts = dict(localization_submitted=0, localization_completed=0,
                            localization_replaced=0, localization_expired=0,
                            deadline_misses=0, errors=0, no_ack_attempts=0)
        self._queue_wait, self._usb_duration = deque(maxlen=2048), deque(maxlen=2048)
        self._capture_age, self._completion_times = deque(maxlen=2048), deque(maxlen=2048)
        self._localization_events = deque(maxlen=8192)
        self._wire_events = deque(maxlen=32768)
        self._wire_sequence = self._wire_dropped = 0
        self._packets_tx = self._packets_rx = 0

    def connect(self, uri, radio_link_statistics_callback, link_error_callback):
        # Same setup and thread as upstream RadioDriver.connect (cflib 0.1.33).
        # Requires USB/URI only; must not require TOCs or flight readiness.
        if not uri.startswith('radio://'):
            # Preserve the standard driver-selection exception for other URIs.
            self.parse_uri(uri)
        if version('cflib') != '0.1.33':
            raise RuntimeError('Radio adapter requires cflib 0.1.33')
        devid, channel, datarate, address, rate_limit = self.parse_uri(uri)
        if self._radio is not None:
            raise RuntimeError('Radio link already open')
        self.uri, self.rate_limit = uri, rate_limit
        self.link_error_callback = link_error_callback
        self.radio_link_statistics_callback = radio_link_statistics_callback
        radio = RadioManager.open(devid)
        radio.set_channel(channel)
        radio.set_data_rate(datarate)
        radio.set_address(address)
        radio.set_arc(3)
        self._radio = _RadioTap(radio, self)
        self.in_queue = queue.Queue()
        self.out_queue = _PendingPackets(self)
        self._closed = False
        self._thread = _RadioDriverThread(self._radio, self.in_queue, self.out_queue,
            radio_link_statistics_callback, self._on_error, self, rate_limit)
        self._thread.start()

    def _on_error(self, message):
        self._failed(message)
        if self.link_error_callback:
            self.link_error_callback(message)

    def _failed(self, message):
        with self._condition:
            self._connected = False
            self._closed = True
            self._counts['errors'] += 1
            for item in [self._current, self._latest] + [v[2] for v in self._controls]:
                if item and not item['future'].done():
                    item['future'].set_exception(ConnectionError(message))
            self._controls.clear()
            self._latest = None
            self._condition.notify_all()

    def _wire(self, kind, raw, at, **extra):
        self._wire_sequence += 1
        if len(self._wire_events) == self._wire_events.maxlen:
            self._wire_dropped += 1
        self._wire_events.append(dict(event_id=self._wire_sequence, kind=kind,
            host_monotonic_s=at, raw_hex=raw.hex(), port=raw[0] >> 4,
            channel=raw[0] & 3, **extra))
        return self._wire_sequence

    def _local_event(self, item, event, now, **extra):
        self._localization_events.append(dict(event=event, at_monotonic_s=now,
            captured_at_monotonic_s=item.get('captured_at'),
            capture_sequence=item.get('capture_sequence'),
            mocap_world_xyz_m=item.get('mocap_world_xyz_m'),
            local_xyz_m=item.get('local_xyz_m'),
            localization_mode=item.get('localization_mode'),
            quaternion_xyzw=item.get('quaternion_xyzw'), **extra))

    def _expired(self, item, now):
        self._counts['deadline_misses'] += 1
        if item['kind'] == 'localization':
            self._counts['localization_expired'] += 1
            self._local_event(item, 'expired_before_write', now)
        if not item['future'].done():
            item['future'].set_exception(TimeoutError('Radio packet expired before selection'))

    def _write_started(self, raw, now):
        with self._condition:
            item = self._current
            if item and _same_packet(raw, item['raw']) and 'write_started_at' not in item:
                item['write_started_at'] = now
                self._wire('radio_write_start', raw, now)
                if item['kind'] == 'localization':
                    self._local_event(item, 'radio_write_start', now,
                        queue_wait_ms=(now-item['enqueued_at'])*1000)

    def _write_returned(self, raw, started, now, ack):
        with self._condition:
            if not ack or not ack.ack:
                self._counts['no_ack_attempts'] += 1
                return
            if self._closed:
                return
            self._connected = True
            item = self._current
            if item and _same_packet(raw, item['raw']):
                self._packets_tx += 1
                self._usb_duration.append((now-started)*1000)
                self._wire('radio_ack', raw, now, usb_round_trip_ms=(now-started)*1000)
                if item['kind'] == 'localization':
                    self._counts['localization_completed'] += 1
                    self._completion_times.append(now)
                    age = (now-item['captured_at'])*1000
                    self._capture_age.append(age)
                    self._local_event(item, 'radio_ack', now, capture_to_ack_ms=age,
                                      deadline_exceeded=now > item['deadline'])
                if not item['future'].done():
                    item['future'].set_result(True)
                self._current = None

    def receive_packet(self, wait=0):
        packet = super().receive_packet(wait)
        if packet is not None and packet.port != 15:
            with self._condition:
                self._packets_rx += 1
                packet.wire_event_id = self._wire('crtp_packet', _raw(packet), time.monotonic())
        return packet

    def send_packet(self, packet):
        # Caller waits for radio ACK, never while holding our state lock.
        now = time.monotonic()
        item = dict(kind='control', packet=packet, raw=_raw(packet), future=Future(),
                    enqueued_at=now, deadline=now+4.0)
        with self._condition:
            if self._closed:
                raise ConnectionError('Radio link is closed')
            self._sequence += 1
            heapq.heappush(self._controls, (_priority(item['raw']), self._sequence, item))
            self._condition.notify_all()
        try:
            return item['future'].result(timeout=4.0)
        except TimeoutError:
            # Cancel only pending packets. A selected packet may still reach
            # the aircraft; high-level response handling must retain this fact.
            cancelled = item['future'].cancel()
            with self._condition:
                self._wire('radio_wait_timeout', item['raw'], time.monotonic(),
                           cancelled_before_selection=cancelled)
            raise

    def submit_localization(self, packet, *, captured_at, deadline_s=.25,
                            capture_sequence=None, mocap_world_xyz_m=None):
        now = time.monotonic()
        captured_at = float(captured_at)
        if not math.isfinite(captured_at) or captured_at > now + .01:
            raise ValueError('invalid localization capture timestamp')
        raw = _raw(packet)
        if raw[0] >> 4 != 6:
            raise ValueError('expected localization packet')
        quaternion = None
        if raw[0] & 3 == 0 and len(raw) == 13:
            xyz = list(struct.unpack('<fff', raw[1:]))
        elif raw[0] & 3 == 1 and len(raw) == 30 and raw[1] == 8:
            values = struct.unpack('<7f', raw[2:])
            xyz, quaternion = list(values[:3]), list(values[3:])
            if (not all(math.isfinite(v) for v in quaternion)
                    or abs(sum(v*v for v in quaternion)-1.) > .002):
                raise ValueError('invalid extpose quaternion')
        else:
            raise ValueError('expected extpos XYZ or extpose XYZ/xyzw packet')
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError('nonfinite localization position')
        item = dict(kind='localization', packet=packet, raw=raw, future=Future(),
                    captured_at=captured_at, capture_sequence=capture_sequence,
                    mocap_world_xyz_m=mocap_world_xyz_m, local_xyz_m=xyz,
                    quaternion_xyzw=quaternion,
                    localization_mode='extpose' if quaternion is not None else 'extpos',
                    enqueued_at=now, deadline=captured_at+float(deadline_s))
        with self._condition:
            if self._closed or not self._connected:
                return False
            if self._last_capture is not None and captured_at <= self._last_capture:
                return False
            self._last_capture = captured_at
            self._counts['localization_submitted'] += 1
            if item['deadline'] <= now:
                self._expired(item, now)
                return False
            if self._latest:
                self._counts['localization_replaced'] += 1
                self._latest['future'].cancel()
                self._local_event(self._latest, 'replaced_before_write', now)
            self._latest = item
            self._local_event(item, 'queue_enter', now)
            self._condition.notify_all()
        return True

    def get_status(self):
        # Copy one coherent snapshot under the lock. Sorting diagnostics must
        # not hold the condition needed by packet selection and ACK processing.
        with self._condition:
            now = time.monotonic()
            recent = [t for t in self._completion_times if now-t <= 5]
            gaps = [b-a for a,b in zip(recent, recent[1:])]
            queue_wait = tuple(self._queue_wait)
            usb_duration = tuple(self._usb_duration)
            capture_age = tuple(self._capture_age)
            result = dict(transport='radio', connected=self._connected and not self._closed,
                uri=self.uri, usb_firmware_version=None if self._radio is None else self._radio.version,
                safelink=bool(self._thread and self._thread._has_safelink),
                packets_tx=self._packets_tx, packets_rx=self._packets_rx,
                tx_scheduler=dict(self._counts,
                    completion_semantics='radio_ack_not_estimator_acceptance',
                    control_queue_depth=len(self._controls), localization_pending=int(self._latest is not None),
                    localization_rate_hz_5s=len(recent)/5,
                    localization_max_completion_gap_s=max(gaps) if gaps else None,
                    last_localization_completion_age_s=now-self._completion_times[-1] if self._completion_times else None,
                    last_localization_capture_age_s=now-self._last_capture if self._last_capture is not None else None))
        result['tx_scheduler'].update(
            queue_wait_p95_ms=_percentile(queue_wait, .95),
            radio_usb_round_trip_p95_ms=_percentile(usb_duration, .95),
            localization_capture_to_ack_p50_ms=_percentile(capture_age,.5),
            localization_capture_to_ack_p95_ms=_percentile(capture_age,.95))
        return result

    def localization_trace(self, *, clear=False):
        with self._condition:
            result = [dict(v) for v in self._localization_events]
            if clear:
                self._localization_events.clear()
            return result

    def wire_evidence(self):
        with self._condition:
            events = [dict(v) for v in self._wire_events]
            return dict(events=events, dropped=self._wire_dropped,
                first_event_id=events[0]['event_id'] if events else None,
                last_event_id=events[-1]['event_id'] if events else None)

    def close(self):
        with self._condition:
            self._closed = True
            self._connected = False
            for item in [self._current, self._latest] + [v[2] for v in self._controls]:
                if item and not item['future'].done():
                    item['future'].set_exception(ConnectionError('Radio link closed'))
            self._controls.clear()
            self._latest = None
            self._condition.notify_all()
        if self._thread is not None:
            super().close()
        self._thread = None
