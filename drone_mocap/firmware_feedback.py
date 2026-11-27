"""Protocol-12 readback and planner evidence; no commander output."""
from __future__ import annotations

import math
import struct
import threading
import time


class FreshSupervisorQuery:
    """One serialized query owner per connection. No cached value on timeout.

    Requires connected protocol 12. Produces timestamped response evidence.
    Must not require tracking, estimator or arm readiness. A timed-out request
    retires this owner: the protocol has no transaction ID to exclude late replies.
    """
    def __init__(self, cf, generation):
        self.cf, self.generation = cf, generation
        self.lock = threading.Lock()
        self.last = None
        self.retired = False

    def request(self, still_current, timeout_s=.25):
        from cflib.crtp.crtpstack import CRTPPacket, CRTPPort
        if not math.isfinite(timeout_s) or not 0 < timeout_s <= 2:
            raise ValueError('invalid supervisor response timeout')
        with self.lock:
            if self.retired or not still_current():
                return {'received': False, 'reason': 'query_retired_or_connection_changed'}
            response, ready = {}, threading.Event()
            started = time.monotonic()
            deadline = started + timeout_s

            def callback(packet):
                now = time.monotonic()
                data = bytes(packet.data)
                if (not still_current() or packet.channel != 0 or len(data) != 3
                        or data[0] != 0x8c or now > deadline):
                    return
                if not response:
                    response.update(received=True, bitfield=struct.unpack('<H', data[1:])[0],
                                    host_receive_monotonic_s=now,
                                    connection_generation=self.generation,
                                    source='supervisor_direct_response',
                                    firmware_timestamp_ms=None)
                    ready.set()

            self.cf.add_port_callback(CRTPPort.SUPERVISOR, callback)
            try:
                packet = CRTPPacket()
                packet.set_header(CRTPPort.SUPERVISOR, 0)
                packet.data = b'\x0c'
                # Transport ACK has its own bounded timeout. Never hold the
                # CrazyflieLink state lock while it waits; response deadline
                # includes that wait and cannot be renewed after send returns.
                self.cf.send_packet(packet)
                ready.wait(max(0., deadline-time.monotonic()))
                if not response or not still_current():
                    self.retired = True
                    return {'received': False, 'reason': 'timeout_or_connection_changed',
                            'requested_monotonic_s': started}
                response['requested_monotonic_s'] = started
                response['response_s'] = response['host_receive_monotonic_s']-started
                self.last = dict(response)
                return response
            except Exception:
                self.retired = True
                raise
            finally:
                self.cf.remove_port_callback(CRTPPort.SUPERVISOR, callback)


class TrajectoryFeedback:
    """Observes one START scope; never changes motion or extends a timer.

    Requires raw log timestamps and connection generation. Produces observed
    planner running->finished evidence, not physical arrival certification.
    Missing/stale/restarted data is unknown; pre-START finished=1 is not success.
    """
    def __init__(self, started_at, before):
        self.started_at = started_at
        self.generation = before.get('connection_generation')
        self.last_host = started_at
        self.last_fw = (before.get('telemetry_key_firmware_timestamps_ms') or {}).get('supervisor.info')
        self.running = self.finished = None
        self.last_bits = None
        self.issue = None
        self.invalidated = False

    def observe(self, snapshot, now):
        if snapshot.get('protocol_version') != 12:
            self.issue = 'protocol_not_supported'
            return None
        if self.generation is None or snapshot.get('connection_generation') != self.generation:
            self.issue, self.invalidated = 'connection_changed_or_unknown', True
            return None
        stamp = (snapshot.get('telemetry_key_timestamps') or {}).get('supervisor.info')
        fw = (snapshot.get('telemetry_key_firmware_timestamps_ms') or {}).get('supervisor.info')
        bits = (snapshot.get('telemetry') or {}).get('supervisor.info')
        if (stamp is None or not math.isfinite(stamp) or not 0 <= now-stamp <= .75
                or not isinstance(fw, int) or not 0 <= fw < 1 << 24
                or bits is None or not math.isfinite(bits) or int(bits) != bits
                or not 0 <= bits <= 65535):
            self.issue = 'supervisor_log_missing_or_stale'
            return None
        if stamp <= self.last_host:
            return None
        if self.last_fw is not None:
            delta = (fw-self.last_fw) % (1 << 24)
            if delta == 0:
                self.issue = 'firmware_timestamp_unchanged'
                return None
            if delta >= 1 << 23:
                self.issue, self.invalidated = 'firmware_clock_reset_or_reordered', True
                return None
        self.last_host, self.last_fw = stamp, fw
        event = dict(event='world_mission_planner_feedback', at_s=now,
                     host_receive_monotonic_s=stamp, firmware_timestamp_ms_raw24=fw,
                     connection_generation=self.generation, bitfield=int(bits),
                     active=bool(int(bits) & 0x100), finished=bool(int(bits) & 0x200),
                     disabled=bool(int(bits) & 0x400))
        if not self.invalidated:
            self.issue = None
            if event['active'] and not event['finished'] and not event['disabled']:
                self.running = self.running or event
            if self.running and event['active'] and event['finished'] and not event['disabled']:
                self.finished = self.finished or event
        changed = bits != self.last_bits
        self.last_bits = bits
        return event if changed else None

    def summary(self):
        return dict(running_observed=self.running is not None,
                    finished_after_running_observed=self.finished is not None and not self.invalidated,
                    running_event=self.running, finished_event=self.finished,
                    issue=self.issue, invalidated=self.invalidated,
                    meaning='planner completion only; not physical path or landing verification')
