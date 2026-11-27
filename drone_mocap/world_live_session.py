"""One connected world mission: motor-free staging, then an operator start.

Requires an existing link/pose receiver. Publishes cached measurements only;
display polling never requests GATT reads or produces flight commands.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import threading
import time

from .crazyflie_link import CrazyflieLink


WORLD_LAUNCH_MIN_CAMERAS = 2


def world_marker_pose_valid(pose):
    """Require a measured Active Marker position and orientation in world coordinates."""
    quality = getattr(pose, 'quality', None) or {}
    return bool(pose and pose.valid and quality.get('frame_name') == 'world'
                and quality.get('tracking_target') == 'active_marker'
                and quality.get('position_valid') is True
                and quality.get('orientation_valid') is True)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False,
        default=lambda v: v.tolist() if hasattr(v, 'tolist') else v.item()), encoding='utf-8')
    os.replace(temporary, path)


class StagedWorldLink(CrazyflieLink):
    """Motor commands stay locked until a validated one-use click is consumed."""
    _operator_started = False
    _nonmotor_owner = None

    def accept_operator_start(self, evidence):
        if evidence.get('valid') is not True or evidence.get('consumed') is not True:
            raise PermissionError('consumed one-use operator start required')
        self._operator_started = True

    def _require_command(self, allowed, **kwargs):
        if not self._operator_started and self._nonmotor_owner != threading.get_ident():
            raise PermissionError('world mission awaits operator Start; motor output locked')
        return super()._require_command(allowed, **kwargs)

    def _send_high_level_command(self, data, *, name, allowed, timeout_s=0.35):
        if not self._operator_started:
            permitted = ((name == 'set_group_mask_probe' and bytes(data) == b'\x00\x00')
                         or (name == 'define_trajectory' and len(data) == 9 and data[0] == 6))
            if self._nonmotor_owner != threading.get_ident() or not permitted:
                raise PermissionError('world mission awaits operator Start; motor output locked')
        return super()._send_high_level_command(data, name=name, allowed=allowed, timeout_s=timeout_s)

    def probe_high_level_transport(self, *, allowed):
        self._nonmotor_owner = threading.get_ident()
        try:
            return super().probe_high_level_transport(allowed=allowed)
        finally:
            self._nonmotor_owner = None

    def upload_verified_trajectory(self, *args, **kwargs):
        self._nonmotor_owner = threading.get_ident()
        try:
            return super().upload_verified_trajectory(*args, **kwargs)
        finally:
            self._nonmotor_owner = None


class WorldRuntimeFeed:
    """Independent cached readout during slow MEM upload and operator wait."""
    def __init__(self, output, session_id, link, receiver, *, launch_min_cameras=WORLD_LAUNCH_MIN_CAMERAS):
        self.path = Path(output).with_suffix('.runtime.json')
        self.events = Path(output).with_name(Path(output).stem + '_runtime.jsonl')
        self.session_id, self.link, self.receiver = session_id, link, receiver
        self.launch_min_cameras = launch_min_cameras
        self.phase, self.message = 'preparing', '기체 준비'
        self.expires_at = None
        self.error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='world-readout', daemon=True)
        self._thread.start()

    def snapshot(self):
        now = time.monotonic()
        s = self.link.telemetry_snapshot()
        p = self.receiver.latest()
        finite_pose = p is not None and all(math.isfinite(float(v)) for v in p.position_m)
        return {
            'session_id': self.session_id, 'updated_at': time.time(),
            'monotonic_s': now, 'phase': self.phase, 'message': self.message,
            'expires_at': self.expires_at, 'link_state': s.get('state'),
            'uri': getattr(self.link, 'uri', None),
            'transport': 'radio' if str(getattr(self.link, 'uri', '')).startswith('radio://') else 'ble',
            'battery': s.get('battery'),
            'launch_min_cameras': self.launch_min_cameras,
            'pose': None if not finite_pose else {
                'valid': bool(p.valid), 'xyz_world_m': [float(v) for v in p.position_m],
                'age_s': p.age_s(now), 'visible_cameras': p.visible_cameras,
                'world_marker_pose_valid': world_marker_pose_valid(p),
                'capture_monotonic_s': p.capture_monotonic_s,
            },
        }

    def _run(self):
        try:
            self.events.parent.mkdir(parents=True, exist_ok=True)
            with self.events.open('x', encoding='utf-8', buffering=1) as handle:
                while not self._stop.is_set():
                    value = self.snapshot()
                    atomic_json(self.path, value)
                    handle.write(json.dumps(value, allow_nan=False) + '\n')
                    self._stop.wait(0.5)
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)


def ready_state(path, *, session_id, preparation, expires_at):
    """No output permission: receipt describes work already done on this link."""
    checks = {
        'heading': preparation.get('estimator_heading_alignment', {}).get('ready') is True,
        'stress': preparation.get('transport_stress', {}).get('passed') is True,
        'logs': preparation.get('flight_log_window', {}).get('passed') is True,
        'paired': preparation.get('paired_flight_log_window', {}).get('passed') is True,
        'coverage': preparation.get('world_mission_coverage', {}).get('geometric_coverage') is True,
        'upload': preparation.get('world_mission_upload', {}).get('memory_readback_match') is True,
    }
    if not all(checks.values()):
        raise RuntimeError('world preparation incomplete: ' + str(checks))
    value = {'session_id': session_id, 'checks': checks, 'expires_at': expires_at,
             'preparation': preparation, 'motor_commands_permitted': False}
    atomic_json(path, value)
    return value


def live_start_blocker(runtime, *, now=None):
    """Pure prerequisite predicate; never connects, resets or grants output."""
    now = time.time() if now is None else now
    age = now - runtime.get('updated_at', 0)
    if age < -0.1 or age > 2:
        return '기체 상태 수신 지연 · 새 준비 필요'
    if runtime.get('link_state') not in {'connected', 'ready'}:
        return '기체 연결 종료 · 새 준비 필요'
    b = runtime.get('battery') or {}
    if not b.get('fresh') or b.get('age_s') is None or b['age_s'] + age > 3:
        return '배터리 새 측정 대기'
    if not b.get('flight_start_allowed'):
        v = b.get('voltage_v')
        return f"시작 배터리 조건 미충족: {v} V · {b.get('firmware_state')}"
    p = runtime.get('pose') or {}
    if not p.get('valid') or p.get('age_s') is None or p['age_s'] + age > 1.5:
        return '새 MoCap 위치 대기'
    required = runtime.get('launch_min_cameras', WORLD_LAUNCH_MIN_CAMERAS)
    if (p.get('visible_cameras') or 0) < required:
        return f'출발 위치 관측 대기 · 보정 카메라 {required}대 필요'
    if p.get('world_marker_pose_valid') is not True:
        return 'Active Marker의 월드 위치·자세 확인 대기'
    return None
