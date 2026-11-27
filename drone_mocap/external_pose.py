"""Body-to-flight quaternion conversion and explicit full-pose eligibility.

Requires an identified Active Marker in calibrated world coordinates. Produces
XYZ and xyzw from the same capture. It never changes a frame or evidence flag.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

from .crazyflie_compatibility import validate_full_pose_evidence


def normalized_quaternion(value):
    q = np.asarray(value, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or not .9 <= np.linalg.norm(q) <= 1.1:
        raise ValueError('external_pose_quaternion_invalid')
    return q / np.linalg.norm(q)


def quaternion_difference_deg(first, second):
    """Sign-invariant angle only; callers must describe timestamp alignment."""
    dot = abs(float(np.dot(normalized_quaternion(first), normalized_quaternion(second))))
    return float(np.degrees(2 * np.arccos(np.clip(dot, 0., 1.))))


def rotation_quaternion(matrix):
    """Right-handed rotation -> xyzw without adding a flight-env dependency."""
    m = np.asarray(matrix, dtype=float)
    trace = float(np.trace(m))
    if trace > 0:
        s = np.sqrt(trace+1)*2
        q = [(m[2,1]-m[1,2])/s,(m[0,2]-m[2,0])/s,(m[1,0]-m[0,1])/s,s/4]
    else:
        i = int(np.argmax(np.diag(m))); j=(i+1)%3; k=(i+2)%3
        s = np.sqrt(1+m[i,i]-m[j,j]-m[k,k])*2
        q = np.zeros(4)
        q[i]=s/4; q[j]=(m[j,i]+m[i,j])/s; q[k]=(m[k,i]+m[i,k])/s
        q[3]=(m[k,j]-m[j,k])/s
    return normalized_quaternion(q)


def local_quaternion(frame, pose, *, now, previous=None):
    if not (frame.horizontal_axes_verified and frame.yaw_alignment_verified and frame.marker_identity_verified):
        raise ValueError('external_pose_frame_unverified')
    if (pose is None or not pose.valid or pose.visible_cameras < 2
            or not 0 <= now-pose.capture_monotonic_s <= .25):
        raise ValueError('external_pose_stale_or_invalid')
    quality = pose.quality
    if (quality.get('frame_name') != 'world' or quality.get('tracking_target') != 'active_marker'
            or quality.get('orientation_valid') is not True):
        raise ValueError('external_pose_requires_identified_body_orientation')
    # runtime emits R_world_from_body from points_body_m (+X front,+Y left,+Z up).
    # Rotate orientation by the SAME fixed world->flight rotation as position;
    # do not subtract launch yaw or make a tilted launch attitude the vertical.
    a = rotation_quaternion(frame.rotation_local_from_world)
    b = normalized_quaternion(pose.quaternion_xyzw)
    q = normalized_quaternion(np.r_[a[3]*b[:3]+b[3]*a[:3]+np.cross(a[:3],b[:3]),
                                    a[3]*b[3]-np.dot(a[:3],b[:3])])
    if previous is not None and np.dot(q, previous) < 0:
        q = -q
    return q


def flight_pose_evidence(root, frame_path):
    """Pure read of reviewed, identity-bound evidence; missing means unavailable."""
    root = Path(root)
    path = root/'config/full_pose_validation.json'
    if not path.is_file():
        return {'ready': False, 'reason': 'full_pose_dynamic_validation_missing', 'validation': {}}
    value = json.loads(path.read_text(encoding='utf-8'))
    valid, missing = validate_full_pose_evidence(value.get('validation'))
    identities = {'flight_frame_sha256': Path(frame_path),
                  'calibration_sha256': root/'config/camera_calibration.yaml',
                  'marker_model_sha256': root/'config/active_marker.yaml'}
    mismatched = [k for k,p in identities.items()
                  if value.get(k) != hashlib.sha256(p.read_bytes()).hexdigest()]
    ready = valid and not mismatched and value.get('firmware_tag') == '2026.08'
    return {'ready': ready, 'reason': None if ready else 'full_pose_evidence_incomplete_or_changed',
            'missing': missing, 'mismatched': mismatched, 'validation': value.get('validation', {})}
