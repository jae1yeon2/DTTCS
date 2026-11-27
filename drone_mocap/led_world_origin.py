"""Pure origin transforms; one point preserves existing axes, never invents gravity."""
import numpy as np


def retained_rotation(calibration):
    world=calibration.get('world',{})
    if world.get('is_set') and world.get('T_rig_from_world') is not None:
        rotation=np.asarray(world['T_rig_from_world'],dtype=float)[:3,:3]
    else:
        value=world.get('orientation_reference_rotation')
        if value is None:raise RuntimeError('LED 1개는 기존 월드 축이 필요합니다. 먼저 3개 LED 또는 보드로 축을 설정하세요.')
        rotation=np.asarray(value,dtype=float)
    if rotation.shape!=(3,3) or not np.isfinite(rotation).all() or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5) or np.linalg.det(rotation)<.999:
        raise RuntimeError('saved world orientation is invalid')
    return rotation.copy()


def origin_from_point(calibration, measured_transform):
    transform=np.asarray(measured_transform,dtype=float).copy()
    if transform.shape!=(4,4) or not np.isfinite(transform).all():raise ValueError('invalid measured LED position')
    transform[:3,:3]=retained_rotation(calibration)
    return transform
