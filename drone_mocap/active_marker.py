from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .active_marker_model import ActiveMarkerConfigError, ActiveMarkerModel
from .detection import IRBlob, IRBlobDetector
from .geometry import CameraCalibration, project_point, triangulate_many_checked


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


@dataclass(frozen=True)
class RigidBodyFit:
    T_observation_from_body: np.ndarray
    rms_error_m: float


def fit_rigid_body_pose(
    model_points_body_m: Sequence[Sequence[float]],
    observed_points_m: Sequence[Sequence[float]],
    weights: Sequence[float] | None = None,
) -> RigidBodyFit:
    """Weighted Kabsch fit for matched, triangulated LED observations."""
    model = np.asarray(model_points_body_m, dtype=np.float64)
    observed = np.asarray(observed_points_m, dtype=np.float64)
    if model.shape != observed.shape or model.ndim != 2 or model.shape[1] != 3:
        raise ValueError("model and observed points must have matching Nx3 shapes")
    if len(model) < 3 or np.linalg.matrix_rank(model - model.mean(axis=0)) < 2:
        raise ValueError("at least three non-collinear LED correspondences are required")
    point_weights = np.ones(len(model), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if point_weights.shape != (len(model),) or not np.isfinite(point_weights).all() or np.any(point_weights <= 0):
        raise ValueError("weights must be finite and positive")
    point_weights /= point_weights.sum()
    model_center = np.sum(model * point_weights[:, None], axis=0)
    observed_center = np.sum(observed * point_weights[:, None], axis=0)
    covariance = (model - model_center).T @ ((observed - observed_center) * point_weights[:, None])
    left, _, right_t = np.linalg.svd(covariance)
    rotation = right_t.T @ left.T
    if np.linalg.det(rotation) < 0:
        right_t[-1] *= -1
        rotation = right_t.T @ left.T
    translation = observed_center - rotation @ model_center
    fitted = (rotation @ model.T).T + translation
    residual = np.linalg.norm(fitted - observed, axis=1)
    rms = float(np.sqrt(np.sum(point_weights * residual**2)))
    return RigidBodyFit(make_transform(rotation, translation), rms)


@dataclass(frozen=True)
class MarkerObservation:
    camera_name: str
    marker_name: str
    pixel_xy: tuple[float, float]
    intensity: float = 0.0


@dataclass(frozen=True)
class TriangulatedMarker:
    marker_name: str
    world_xyz_m: np.ndarray
    camera_count: int
    reprojection_rms_px: float


@dataclass(frozen=True)
class ActiveMarkerDiagnostics:
    valid: bool
    reason: str | None
    detected_blob_count: int
    associated_observation_count: int
    triangulated_marker_count: int
    pose_rms_error_m: float | None
    mean_reprojection_error_px: float | None

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "reason": self.reason,
            "detected_blob_count": self.detected_blob_count,
            "associated_observation_count": self.associated_observation_count,
            "triangulated_marker_count": self.triangulated_marker_count,
            "pose_rms_error_m": self.pose_rms_error_m,
            "mean_reprojection_error_px": self.mean_reprojection_error_px,
        }


@dataclass(frozen=True)
class ActiveMarkerResult:
    T_world_from_body: np.ndarray | None
    markers: tuple[TriangulatedMarker, ...]
    diagnostics: ActiveMarkerDiagnostics


class MarkerAssociationStrategy(Protocol):
    def associate(
        self,
        camera: CameraCalibration,
        blobs: Sequence[IRBlob],
        predicted_pixels: Mapping[str, Sequence[float]],
    ) -> Mapping[str, IRBlob]: ...


class ProjectedGeometryAssociation:
    """Assign identities by predicted geometry; brightness only breaks close ties."""

    def __init__(self, max_distance_px: float = 45.0, brightness_weight_px: float = 0.25):
        self.max_distance_px = float(max_distance_px)
        self.brightness_weight_px = float(brightness_weight_px)

    def associate(
        self,
        camera: CameraCalibration,
        blobs: Sequence[IRBlob],
        predicted_pixels: Mapping[str, Sequence[float]],
    ) -> Mapping[str, IRBlob]:
        del camera
        names = tuple(predicted_pixels)
        if not names or not blobs:
            return {}
        predictions = np.asarray([predicted_pixels[name] for name in names], dtype=np.float64)
        pixels = np.asarray([[blob.x_px, blob.y_px] for blob in blobs], dtype=np.float64)
        distances = np.linalg.norm(predictions[:, None, :] - pixels[None, :, :], axis=2)
        intensities = np.asarray([blob.intensity for blob in blobs], dtype=np.float64)
        brightness_penalty = (1.0 - intensities / max(1.0, float(intensities.max()))) * self.brightness_weight_px
        measured_cost = distances + brightness_penalty[None, :]
        # One private dummy column per marker prevents an occluded prediction
        # from stealing another marker's real blob in the global assignment.
        dummy = np.full((len(names), len(names)), self.max_distance_px, dtype=np.float64)
        rows, columns = linear_sum_assignment(np.hstack((measured_cost, dummy)))
        return {
            names[row]: blobs[column]
            for row, column in zip(rows, columns)
            if column < len(blobs) and distances[row, column] <= self.max_distance_px
        }


class ActiveMarkerTracker:
    """Detect, associate, triangulate and fit a four-LED rigid body.

    Cold-start identity is intentionally fail-closed. A verified initial pose,
    replay labels, or another association strategy must seed the tracker.
    """

    def __init__(
        self,
        model: ActiveMarkerModel,
        detector: IRBlobDetector | None = None,
        association: MarkerAssociationStrategy | None = None,
        *,
        min_markers: int = 3,
        max_reprojection_error_px: float = 4.0,
        max_pose_rms_error_m: float = 0.015,
    ):
        self.model = model
        self.detector = detector or IRBlobDetector()
        self.association = association or ProjectedGeometryAssociation()
        self.min_markers = int(min_markers)
        self.max_reprojection_error_px = float(max_reprojection_error_px)
        self.max_pose_rms_error_m = float(max_pose_rms_error_m)

    def track_frames(
        self,
        frames: Mapping[str, np.ndarray],
        cameras: Mapping[str, CameraCalibration],
        previous_T_world_from_body: np.ndarray | None,
    ) -> ActiveMarkerResult:
        blobs = {name: self.detector.detect(frame) for name, frame in frames.items() if name in cameras}
        return self.track_blobs(blobs, cameras, previous_T_world_from_body)

    def track_blobs(
        self,
        blobs_by_camera: Mapping[str, Sequence[IRBlob]],
        cameras: Mapping[str, CameraCalibration],
        previous_T_world_from_body: np.ndarray | None,
    ) -> ActiveMarkerResult:
        detected_count = sum(len(items) for items in blobs_by_camera.values())
        if previous_T_world_from_body is None:
            return self._invalid("marker identity requires a verified initial pose or labelled replay seed", detected_count)
        transform = np.asarray(previous_T_world_from_body, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            return self._invalid("previous pose is invalid", detected_count)
        world_points = (transform[:3, :3] @ self.model.points_body_m.T).T + transform[:3, 3]
        matched: dict[str, dict[str, tuple[float, float]]] = {name: {} for name in self.model.names}
        for camera_name, blobs in blobs_by_camera.items():
            camera = cameras.get(camera_name)
            if camera is None:
                continue
            predicted: dict[str, np.ndarray] = {}
            for marker_name, point in zip(self.model.names, world_points):
                try:
                    predicted[marker_name] = project_point(camera, point)
                except ValueError:
                    continue
            assigned = self.association.associate(camera, blobs, predicted)
            for marker_name, blob in assigned.items():
                matched[marker_name][camera_name] = (blob.x_px, blob.y_px)
        return self.track_matched_pixels(matched, cameras, detected_blob_count=detected_count)

    def track_matched_pixels(
        self,
        matched_pixels: Mapping[str, Mapping[str, Sequence[float]]],
        cameras: Mapping[str, CameraCalibration],
        *,
        detected_blob_count: int | None = None,
    ) -> ActiveMarkerResult:
        triangulated: list[TriangulatedMarker] = []
        observation_count = 0
        results = triangulate_many_checked(
            {name: matched_pixels.get(name, {}) for name in self.model.names}, cameras,
            max_reprojection_error_px=self.max_reprojection_error_px,
        )
        for marker_name in self.model.names:
            camera_pixels = matched_pixels.get(marker_name, {})
            observations = [(cameras[name], pixel) for name, pixel in camera_pixels.items() if name in cameras]
            observation_count += len(observations)
            if len(observations) < 2:
                continue
            result = results.get(marker_name)
            if result is None:
                continue
            triangulated.append(
                TriangulatedMarker(marker_name, result.world_xyz, result.camera_count, result.reprojection_rms_px)
            )
        if len(triangulated) < self.min_markers:
            return self._invalid(
                f"only {len(triangulated)} markers triangulated; {self.min_markers} required",
                detected_blob_count if detected_blob_count is not None else observation_count,
                observation_count,
                tuple(triangulated),
            )
        indices = [self.model.names.index(marker.marker_name) for marker in triangulated]
        model_points = self.model.points_body_m[indices]
        observed = np.asarray([marker.world_xyz_m for marker in triangulated])
        weights = [marker.camera_count / max(marker.reprojection_rms_px, 0.25) for marker in triangulated]
        try:
            fit = fit_rigid_body_pose(model_points, observed, weights)
        except ValueError as exc:
            return self._invalid(str(exc), detected_blob_count or observation_count, observation_count, tuple(triangulated))
        mean_reprojection = float(np.mean([marker.reprojection_rms_px for marker in triangulated]))
        valid = fit.rms_error_m <= self.max_pose_rms_error_m
        reason = None if valid else f"rigid-body RMS {fit.rms_error_m:.4f}m exceeds {self.max_pose_rms_error_m:.4f}m"
        diagnostics = ActiveMarkerDiagnostics(
            valid,
            reason,
            detected_blob_count if detected_blob_count is not None else observation_count,
            observation_count,
            len(triangulated),
            fit.rms_error_m,
            mean_reprojection,
        )
        return ActiveMarkerResult(fit.T_observation_from_body if valid else None, tuple(triangulated), diagnostics)

    @staticmethod
    def _invalid(
        reason: str,
        detected: int,
        associated: int = 0,
        markers: tuple[TriangulatedMarker, ...] = (),
    ) -> ActiveMarkerResult:
        mean = float(np.mean([marker.reprojection_rms_px for marker in markers])) if markers else None
        return ActiveMarkerResult(
            None,
            markers,
            ActiveMarkerDiagnostics(False, reason, detected, associated, len(markers), None, mean),
        )
