"""Saved setup metadata for idle screens; never live pose or readiness."""
from functools import lru_cache
from pathlib import Path
import hashlib
import yaml


@lru_cache(maxsize=8)
def _decode(raw):
    value=yaml.load(raw,Loader=getattr(yaml,'CSafeLoader',yaml.SafeLoader)) or {}
    return value


def saved_setup_status(root):
    path=Path(root)/'config/camera_calibration.yaml'
    digest=None
    try:
        # One byte snapshot owns both identity and parsed setup. Two separate
        # reads can straddle a candidate apply; never cache that mixed verdict.
        raw=path.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        value=_decode(raw)
        if not isinstance(value,dict):
            raise ValueError('saved calibration is not a mapping')
        world=value.get('world') or {}
        if not isinstance(world,dict):
            raise ValueError('saved world origin is not a mapping')
        calibrated=value.get('calibrated') is True
        origin=bool(calibrated and world.get('is_set') and world.get('T_rig_from_world') is not None)
        return {'calibration_applied':calibrated,'world_origin_applied':origin,
                'available':True,'calibration_sha256':digest,
                'source':'current_saved_calibration','file':str(path),
                'world_candidate_id':world.get('source_candidate_id')}
    except (OSError,ValueError,yaml.YAMLError):
        return {'calibration_applied':False,'world_origin_applied':False,
                'available':False,'calibration_sha256':digest,
                'source':'saved_calibration_unavailable','file':str(path)}
