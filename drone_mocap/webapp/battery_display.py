"""Read-only header telemetry; never starts a worker or contacts the aircraft."""
import json
import math
from pathlib import Path
import time

import httpx

from ..processes.endpoints import CRAZYFLIE_WORKER_URL


def mission_link_display(mission):
    """Read the current CLI owner's cached status; never open another Radio.

    Requires a running owner and identity-matched atomic readout. Produces only
    display evidence. Must not require or create flight readiness.
    """
    if mission is None or not mission.running():
        return None
    current = mission.current or {}
    result = dict(connected=False, state='owner_status_unavailable', owner='world_mission',
                  status_source='mission_unavailable', uri=None, transport='radio',
                  battery=display_sample(None, connected=False, source='mission_unavailable'))
    try:
        runtime = json.loads(Path(current['report_path']).with_suffix('.runtime.json').read_text(encoding='utf-8'))
        age = time.time() - float(runtime['updated_at'])
        if runtime.get('session_id') != current.get('session_id') or not 0 <= age <= 2.:
            return result
        connected = runtime.get('link_state') in {'connected', 'ready'}
        result.update(connected=connected, state=runtime.get('link_state'),
                      status_source='world_mission', uri=runtime.get('uri'),
                      transport=runtime.get('transport', 'radio'), readout_age_s=age,
                      battery=display_sample(runtime.get('battery'), connected=connected,
                                             source='mission', extra_age_s=age))
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        pass
    return result


def display_sample(battery, *, connected, source, extra_age_s=0.):
    """Requires received values; produces display metadata, never readiness."""
    b = battery if isinstance(battery, dict) else {}
    voltage, age = b.get('voltage_v'), b.get('age_s')
    finite = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    age = age + extra_age_s if finite(age) and age >= 0 and finite(extra_age_s) and extra_age_s >= 0 else None
    measured = finite(voltage) and voltage > 0
    limit = b.get('telemetry_max_age_s', 3.)
    limit = min(3., limit) if finite(limit) and limit > 0 else 3.
    fresh = bool(connected and measured and b.get('fresh') is True and age is not None and age <= limit)
    return dict(connected=bool(connected), voltage_v=voltage if measured else None,
                age_s=age, fresh=fresh, source=source, max_age_s=limit,
                firmware_state=b.get('firmware_state'), status=b.get('status'))


async def header_battery(gateway, mission):
    """Requires existing owner/readout. Must not require or create readiness.

    Prefer the running mission's atomic readout; otherwise query an already
    running worker's cached status. Never ensure_started/connect/scan/readback.
    """
    current = mission.current or {}
    if mission.running():
        try:
            runtime = json.loads(Path(current['report_path']).with_suffix('.runtime.json').read_text(encoding='utf-8'))
            if runtime.get('session_id') == current.get('session_id'):
                return display_sample(runtime.get('battery'),
                    connected=runtime.get('link_state') in {'connected', 'ready'},
                    source='mission', extra_age_s=time.time() - runtime['updated_at'])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return display_sample(None, connected=False, source='mission_unavailable')
    if gateway.crazyflie.status().get('running'):
        started = time.monotonic()
        try:
            response = await gateway.control.client.get(CRAZYFLIE_WORKER_URL + '/api/status', timeout=1.)
            response.raise_for_status()
            payload = response.json()
            link = payload.get('radio') or payload.get('link') or {}
            return display_sample(link.get('battery'), connected=link.get('connected') is True,
                                  source='worker', extra_age_s=time.monotonic() - started)
        except (httpx.HTTPError, ValueError, TypeError):
            pass
    return display_sample(None, connected=False, source='disconnected')
