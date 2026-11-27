from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class GravityAlignedFlightFrame:
    """Relative flight frame with explicit flight-readiness evidence.

    Position tracking and a gravity-aligned Z axis do not establish the body
    forward/right axes.  Flight output therefore remains fail-closed until a
    stored frame explicitly records horizontal/yaw validation.
    """

    rotation_local_from_world: np.ndarray
    source: str = "unspecified"
    status: str = "unverified"
    horizontal_axes_verified: bool = False
    yaw_alignment_verified: bool = False
    marker_identity_verified: bool = False
    flight_output_ready: bool = False
    evidence: dict = field(default_factory=dict)

    @staticmethod
    def _validated_rotation(value) -> np.ndarray:
        rotation = np.asarray(value, dtype=np.float64)
        if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
            raise ValueError("rotation_local_from_world must be a finite 3x3 matrix")
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=2e-3):
            raise ValueError("rotation_local_from_world must be orthonormal")
        determinant = float(np.linalg.det(rotation))
        if not 0.995 <= determinant <= 1.005:
            raise ValueError("rotation_local_from_world must be right-handed")
        return rotation.copy()

    @classmethod
    def from_up_axis(cls, up_axis_world, source: str = "measured") -> "GravityAlignedFlightFrame":
        z_axis = np.asarray(up_axis_world, dtype=np.float64)
        if z_axis.shape != (3,) or not np.all(np.isfinite(z_axis)):
            raise ValueError("up_axis_world must contain three finite values")
        norm = float(np.linalg.norm(z_axis))
        if norm < 1e-9:
            raise ValueError("up_axis_world must be non-zero")
        z_axis /= norm
        x_seed = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_axis = x_seed - float(x_seed @ z_axis) * z_axis
        if float(np.linalg.norm(x_axis)) < 1e-6:
            x_seed = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            x_axis = x_seed - float(x_seed @ z_axis) * z_axis
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)
        rotation = np.vstack((x_axis, y_axis, z_axis))
        return cls(cls._validated_rotation(rotation), source)

    @classmethod
    def load(cls, path: str | Path) -> "GravityAlignedFlightFrame":
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("flight frame document must be a mapping")
        if "rotation_local_from_world" in document:
            rotation = cls._validated_rotation(document["rotation_local_from_world"])
            up = np.asarray(document.get("up_axis_world", rotation[2]), dtype=np.float64)
            if up.shape != (3,) or not np.all(np.isfinite(up)) or np.linalg.norm(up) < 1e-9:
                raise ValueError("up_axis_world must contain three finite values")
            up /= np.linalg.norm(up)
            if not np.allclose(rotation[2], up, atol=2e-3):
                raise ValueError("stored rotation Z axis disagrees with up_axis_world")
        else:
            rotation = cls.from_up_axis(document["up_axis_world"]).rotation_local_from_world
        return cls(
            rotation_local_from_world=rotation,
            source=str(document.get("source", path)),
            status=str(document.get("status", "unverified")),
            horizontal_axes_verified=document.get("horizontal_axes_verified") is True,
            yaw_alignment_verified=document.get("yaw_alignment_verified") is True,
            marker_identity_verified=document.get("marker_identity_verified") is True,
            flight_output_ready=document.get("flight_output_ready") is True,
            evidence=dict(document.get("evidence") or {}),
        )

    def readiness(self) -> dict:
        """Return a side-effect-free gate result for flight output."""
        conditions = {
            "rotation_valid": True,
            "horizontal_axes_verified": self.horizontal_axes_verified,
            "yaw_alignment_verified": self.yaw_alignment_verified,
            "marker_identity_verified": self.marker_identity_verified,
            "flight_output_ready": self.flight_output_ready,
        }
        blockers = [name for name, passed in conditions.items() if not passed]
        return {
            "ready": not blockers,
            "conditions": conditions,
            "blockers": blockers,
            "status": self.status,
            "source": self.source,
        }

    def calibration_readiness(self, calibration_sha256: str) -> dict:
        """Requires current calibration bytes; no filename/date-based identity.

        Produces comparison evidence, never changes validation flags or a frame.
        Must not require hardware, estimator or a flight result.
        """
        recorded = self.evidence.get('calibration_sha256',
                                     self.evidence.get('new_calibration_sha256'))
        checks = {'axes_verified': bool(self.horizontal_axes_verified and self.yaw_alignment_verified),
                  'marker_identity_verified': self.marker_identity_verified,
                  'current_calibration_matches': bool(recorded and recorded == calibration_sha256)}
        return {'ready': all(checks.values()), 'conditions': checks,
                'recorded_calibration_sha256': recorded, 'current_calibration_sha256': calibration_sha256}

    def world_mission_readiness(self, calibration_sha256: str) -> dict:
        """Observed marker axes permit an explicit trial, never ordinary flight."""
        legacy = self.calibration_readiness(calibration_sha256)
        observed = self.evidence.get('observed_world_marker_axes') or {}
        current = bool(observed.get('candidate_id') and
                       observed.get('calibration_sha256') == calibration_sha256 and
                       observed.get('stationary_samples', 0) >= 12)
        return {**legacy, 'ready': legacy['ready'] or current,
                'observed_marker_basis': current, 'ordinary_flight_ready': self.readiness()['ready']}

    def marker_axes_available(self) -> bool:
        """Optical axes for heading capture; not a flight-output permission."""
        observed = self.evidence.get('observed_world_marker_axes') or {}
        return bool((self.horizontal_axes_verified and self.yaw_alignment_verified and
                     self.marker_identity_verified) or
                    (observed.get('candidate_id') and observed.get('calibration_sha256') and
                     observed.get('stationary_samples', 0) >= 12))

    @property
    def up_axis_world(self) -> np.ndarray:
        return self.rotation_local_from_world[2].copy()

    def position_local(self, position_world, origin_world) -> np.ndarray:
        return self.rotation_local_from_world @ (
            np.asarray(position_world, dtype=np.float64) - np.asarray(origin_world, dtype=np.float64)
        )

    def vector_world(self, vector_local) -> np.ndarray:
        return self.rotation_local_from_world.T @ np.asarray(vector_local, dtype=np.float64)


def load_world_mission_frame(root, legacy_path=None):
    """Read current applied optical axes for a motor-free preview/explicit trial.

    Requires a calibrated, applied 3-LED origin and its accepted saved observations.
    Produces a frame tied to current calibration bytes. Must not require or create
    flight validation, an estimator, hardware connection, or an authorization.
    """
    import hashlib

    root = Path(root)
    path = Path(legacy_path or 'config/flight_frame.yaml')
    frame = GravityAlignedFlightFrame.load(path if path.is_absolute() else root / path)
    calibration_path = root / 'config/camera_calibration.yaml'
    digest = hashlib.sha256(calibration_path.read_bytes()).hexdigest()
    if frame.calibration_readiness(digest)['ready']:
        return frame
    calibration = yaml.safe_load(calibration_path.read_text(encoding='utf-8')) or {}
    world = calibration.get('world') or {}
    target = world.get('target') or {}
    if (not calibration.get('calibrated') or world.get('is_set') is not True or
            target.get('type') != 'active_marker' or
            target.get('origin_mode') != 'led_center_and_body_axes'):
        raise ValueError('비행 좌표계가 현재 보정·원점과 다릅니다. 현재 보정의 LED 3개 축 원점이 필요합니다.')
    manifest = yaml.safe_load((root / 'config/world_origin_candidates.yaml').read_text(encoding='utf-8')) or {}
    candidate = next((c for c in manifest.get('candidates', [])
                      if c.get('candidate_id') == world.get('source_candidate_id')), {})
    transform = np.asarray(world.get('T_rig_from_world'), dtype=float)
    saved = np.asarray(candidate.get('T_rig_from_world'), dtype=float)
    quality = candidate.get('quality') or {}
    if (transform.shape != (4, 4) or saved.shape != (4, 4) or
            not np.isfinite(transform).all() or not np.allclose(transform, saved, atol=1e-9) or
            not np.allclose(transform[3], [0, 0, 0, 1]) or
            candidate.get('source_calibration_date') != calibration.get('calibration_date') or
            candidate.get('target') != target or candidate.get('state') != 'applied' or
            quality.get('accepted') is not True or candidate.get('sample_count', 0) < 12 or
            candidate.get('visible_cameras', 0) < 2):
        raise ValueError('현재 LED 월드 원점의 적용 후보·관측 근거가 일치하지 않습니다.')
    GravityAlignedFlightFrame._validated_rotation(transform[:3, :3])
    # World itself is the stationary marker-body basis. Do not transfer an old
    # rig rotation across changed camera geometry or set verified flight flags.
    return GravityAlignedFlightFrame(
        np.eye(3), source='current applied stationary LED world axes',
        status='observed_marker_axes_unverified_flight_trial',
        evidence={'observed_world_marker_axes': {
            'candidate_id': candidate['candidate_id'], 'calibration_sha256': digest,
            'stationary_samples': candidate['sample_count'],
            'limitation': 'optical body axes; independent gravity/flight response not validated'}},
    )
