"""Shared transport selection for the web worker and flight CLI."""
import json
from pathlib import Path

from .paths import PROJECT_ROOT

DEFAULT_RADIO_URI = 'radio://0/80/2M/E7E7E7E7E7'
RADIO_FLIGHT_LOG_PERIODS_MS = dict(attitude_pair=50, position_pair=50,
                                  output_safety=100, battery_height=100)


def configured_uri(root=PROJECT_ROOT):
    path = Path(root) / 'config' / 'crazyflie_transport.json'
    config = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    uri = config.get('uri', DEFAULT_RADIO_URI)
    if not isinstance(uri, str) or not uri.startswith(('radio://', 'ble://')):
        raise ValueError('crazyflie_transport.json requires a radio:// or ble:// URI')
    return uri


def is_radio(uri):
    return str(uri or '').lower().startswith('radio://')


def localization_rate_hz(uri):
    return 30.0 if is_radio(uri) else 15.0


def preparation_windows(uri):
    """Fresh samples on this connection; no receipt or hardware is produced here.

    Radio requests 30Hz localization, paired logs at20Hz and safety at10Hz.
    Five seconds exercises150 writes; three seconds supplies60 paired samples.
    Existing rate/gap/error gates still evaluate the received evidence.
    """
    return (5.0, 3.0) if is_radio(uri) else (30.0, 10.0)
