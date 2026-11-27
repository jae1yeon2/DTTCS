"""Stationary launch heading in the fixed, gravity-aligned flight frame.

Requires measured marker identity and fresh pose; produces per-session evidence.
Must not require estimator readiness or flight authorization. All checks are pure.
"""
from __future__ import annotations

import math
import numpy as np


def angle_error_deg(actual, expected):
    return (float(actual) - float(expected) + 180.0) % 360.0 - 180.0


def marker_heading_deg(frame, pose, *, now, maximum_age_s=.25):
    if not frame.marker_axes_available():
        raise ValueError('start_heading_axes_unverified')
    if (pose is None or not pose.valid or pose.visible_cameras < 2
            or not 0 <= now - pose.capture_monotonic_s <= maximum_age_s):
        raise ValueError('start_heading_pose_missing_or_stale')
    q = np.asarray(pose.quaternion_xyzw, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or not .9 <= np.linalg.norm(q) <= 1.1:
        raise ValueError('start_heading_quaternion_invalid')
    x, y, z, w = q / np.linalg.norm(q)
    forward = frame.rotation_local_from_world @ np.array(
        [1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y)])
    if np.linalg.norm(forward[:2]) < .5:
        raise ValueError('start_heading_forward_near_vertical')
    return math.degrees(math.atan2(forward[1], forward[0]))


class StationaryHeading:
    """Uses the pose gate's existing samples, without a second waiting period."""
    def __init__(self, frame, *, maximum_age_s=.25):
        self.frame, self.maximum_age_s = frame, maximum_age_s
        self.samples = []
        self.reason = 'start_heading_samples_missing'

    def clear(self):
        self.samples.clear()

    def observe(self, pose, now, *, maximum_gap_s=.1):
        try:
            yaw = marker_heading_deg(self.frame, pose, now=now, maximum_age_s=self.maximum_age_s)
            xyz = np.asarray(pose.position_m, dtype=float)
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                raise ValueError('start_heading_position_invalid')
        except ValueError as exc:
            self.clear()
            self.reason = str(exc)
            return False
        if self.samples:
            last = self.samples[-1]
            if pose.sequence == last[0] and pose.capture_monotonic_s == last[1]:
                return False
            if (pose.sequence <= last[0] or not 0 < pose.capture_monotonic_s-last[1] <= maximum_gap_s
                    or np.linalg.norm(xyz-self.samples[0][2]) > .01
                    or abs(angle_error_deg(yaw, self.samples[0][3])) > 5):
                self.clear()
                self.reason = 'start_heading_motion_or_sample_gap'
        self.samples.append((pose.sequence, pose.capture_monotonic_s, xyz.copy(), yaw))
        self.samples = self.samples[-256:]
        return True

    def evidence(self, stable_s):
        if len(self.samples) < 5 or self.samples[-1][1]-self.samples[0][1] < stable_s:
            return {'ready': False, 'reason': self.reason}
        radians = np.radians([v[3] for v in self.samples])
        yaw = math.degrees(math.atan2(np.sin(radians).mean(), np.cos(radians).mean()))
        return {'ready': True, 'policy': 'hold_stationary_start_heading',
                'yaw_local_deg': yaw, 'yaw_local_rad': math.radians(yaw),
                'samples': len(self.samples), 'first_capture_s': self.samples[0][1],
                'last_capture_s': self.samples[-1][1],
                'position_world_m': self.samples[-1][2].tolist(),
                'heading_span_deg': max(abs(angle_error_deg(s[3], yaw)) for s in self.samples)*2}


def heading_readiness(frame, reference, pose, telemetry_snapshot, *, now,
                      maximum_pose_age_s=.25, maximum_yaw_age_s=.75):
    """Requires capture + reset + new device yaw; never refreshes cached ages.

    Produces comparison evidence only. Must not require flight/Start permission.
    """
    result = {'ready': False, 'policy': 'hold_stationary_start_heading'}
    try:
        if not reference or reference.get('ready') is not True:
            raise ValueError('start_heading_reference_missing')
        if telemetry_snapshot.get('state', telemetry_snapshot.get('link_state')) not in {'ready', 'connected'}:
            raise ValueError('start_heading_link_disconnected')
        actual = marker_heading_deg(frame, pose, now=now, maximum_age_s=maximum_pose_age_s)
        target = float(reference['yaw_local_deg'])
        reset_end = float(reference['reset_completed_monotonic_s'])
        yaw = float((telemetry_snapshot.get('telemetry') or {})['stabilizer.yaw'])
        stamp = float((telemetry_snapshot.get('telemetry_key_timestamps') or {})['stabilizer.yaw'])
        if not all(math.isfinite(v) for v in (target, reset_end, yaw, stamp, now)):
            raise ValueError('start_heading_nonfinite_readback')
        if stamp <= reset_end or not 0 <= now-stamp <= maximum_yaw_age_s:
            raise ValueError('start_heading_yaw_missing_or_stale')
        displacement = float(np.linalg.norm(np.asarray(pose.position_m)-reference['position_world_m']))
        if not math.isfinite(displacement):
            raise ValueError('start_heading_position_invalid')
        result.update(target_yaw_deg=target, marker_yaw_local_deg=actual,
                      onboard_yaw_deg=yaw, yaw_received_monotonic_s=stamp,
                      yaw_age_s=now-stamp, capture_monotonic_s=pose.capture_monotonic_s,
                      position_change_m=displacement,
                      marker_change_deg=angle_error_deg(actual, target),
                      estimator_error_deg=angle_error_deg(yaw, actual))
        if displacement > .03 or abs(result['marker_change_deg']) > 10:
            raise ValueError('start_placement_changed_after_preparation')
        if abs(result['estimator_error_deg']) > 10:
            raise ValueError('start_heading_estimator_mismatch')
        result.update(ready=True, reason=None)
    except (ValueError, KeyError, TypeError) as exc:
        result['reason'] = str(exc)
    return result
