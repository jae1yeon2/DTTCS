from __future__ import annotations

from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from itertools import combinations
from threading import Lock
from typing import Callable, Optional

import cv2
import numpy as np
import yaml

from .camera_provider import FramePacket
from .checkerboard import CheckerboardDetector, CheckerboardObservation, CheckerboardSpec
from .fiducial import ArucoGridDetector, ArucoGridSpec, shared_observation_points
from .acquisition import search_board


def _matrix(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def _list(value: np.ndarray | None):
    return None if value is None else np.asarray(value).tolist()


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -(rotation.T @ translation)
    return inverse


@dataclass
class CalibrationSample:
    sample_id: int
    capture_cycle_id: int
    timestamp_unix_s: float
    observations: dict[str, CheckerboardObservation] = field(default_factory=dict)
    image_directory: str | None = None
    metadata_file: str | None = None


class CalibrationCaptureSkipped(RuntimeError):
    """A valid board view was intentionally not stored as a duplicate sample."""


class CalibrationSession:
    def __init__(
        self,
        camera_order: list[str],
        spec: CheckerboardSpec | ArucoGridSpec,
        min_samples: int = 12,
        sample_root: Path | None = None,
        min_corner_motion_px: float = 12.0,
        resume_latest: bool = True,
    ):
        self.camera_order = camera_order
        self.spec = spec
        self.min_samples = min_samples
        self.detector = self._make_detector(spec)
        self._detector_pool = ThreadPoolExecutor(max_workers=min(4, len(camera_order)), thread_name_prefix="board-detect")
        self.samples: list[CalibrationSample] = []
        self._lock = Lock()
        self._capture_lock = Lock()
        self.last_observations: dict[str, CheckerboardObservation] = {}
        self.last_inspection_cycle_id = 0
        self.sample_root = sample_root
        self.min_corner_motion_px = float(min_corner_motion_px)
        self.session_directory = self._make_session_directory(sample_root, resume_latest)
        self.last_saved_sample: dict | None = None
        self.restored_sample_count = 0
        self.restore_errors: list[str] = []
        self._restore_saved_samples()

    @staticmethod
    def _make_session_directory(sample_root: Path | None, resume_latest: bool = False) -> Path | None:
        if sample_root is None:
            return None
        sample_root.mkdir(parents=True, exist_ok=True)
        if resume_latest:
            pointer = sample_root / "active_session.txt"
            if pointer.exists():
                candidate = sample_root / pointer.read_text(encoding="utf-8").strip()
                if candidate.is_dir() and candidate.parent.resolve() == sample_root.resolve():
                    return candidate
            for candidate in sorted(sample_root.glob("session_*"), reverse=True):
                if candidate.is_dir() and (
                    any(candidate.glob("sample_*/metadata_*.yaml"))
                    or any(candidate.glob("sample_*/metadata.yaml"))
                ):
                    CalibrationSession._write_active_session(sample_root, candidate)
                    return candidate
        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        directory = sample_root / f"session_{stamp}"
        suffix = 1
        while directory.exists():
            directory = sample_root / f"session_{stamp}_{suffix:02d}"
            suffix += 1
        directory.mkdir(parents=True, exist_ok=True)
        CalibrationSession._write_active_session(sample_root, directory)
        return directory

    @staticmethod
    def _write_active_session(sample_root: Path, directory: Path) -> None:
        pointer = sample_root / "active_session.txt"
        temporary = pointer.with_suffix(".txt.tmp")
        temporary.write_text(directory.name + "\n", encoding="utf-8")
        temporary.replace(pointer)

    def start_new_session(self) -> dict:
        with self._capture_lock:
            with self._lock:
                self.samples.clear()
                self.last_observations.clear()
                self.last_inspection_cycle_id = 0
                self.last_saved_sample = None
                self.restored_sample_count = 0
                self.restore_errors.clear()
                self.session_directory = self._make_session_directory(self.sample_root, resume_latest=False)
                return {
                    "session_id": None if self.session_directory is None else self.session_directory.name,
                    "sample_session_directory": None if self.session_directory is None else str(self.session_directory),
                    "total_sample_sets": 0,
                }

    @staticmethod
    def _make_detector(spec: CheckerboardSpec | ArucoGridSpec):
        return ArucoGridDetector(spec) if isinstance(spec, ArucoGridSpec) else CheckerboardDetector(spec)

    @staticmethod
    def _spec_signature(spec: CheckerboardSpec | ArucoGridSpec) -> dict:
        if isinstance(spec, ArucoGridSpec):
            return spec.signature()
        return {
            "type": "checkerboard",
            "columns_inner_corners": spec.columns_inner_corners,
            "rows_inner_corners": spec.rows_inner_corners,
            "square_spacing": spec.square_spacing,
            "spacing_unit": spec.spacing_unit,
        }

    @staticmethod
    def _observation_object_points(observation: CheckerboardObservation, template: np.ndarray) -> np.ndarray:
        if observation.object_points_m is not None:
            return np.asarray(observation.object_points_m, dtype=np.float32)
        return template.copy()

    def update_spec(self, spec: CheckerboardSpec | ArucoGridSpec) -> bool:
        if spec == self.spec:
            return False
        with self._lock:
            self.spec = spec
            self.detector = self._make_detector(spec)
            self.samples.clear()
            self.last_observations.clear()
            self.last_saved_sample = None
            self.restored_sample_count = 0
            self.restore_errors.clear()
            self.session_directory = self._make_session_directory(self.sample_root, resume_latest=False)
        return True

    def inspect(
        self,
        frames: dict[str, FramePacket],
        precise: bool = True,
        max_width: int | None = None,
    ) -> dict[str, CheckerboardObservation]:
        spec = self.spec
        def inspect_one(frame: np.ndarray) -> CheckerboardObservation:
            detector = self._make_detector(spec)
            observation = detector.detect(frame, precise=precise, max_width=max_width)
            if observation.found or precise or isinstance(spec, ArucoGridSpec):
                return observation
            robust, _stage = search_board(frame, spec)
            if robust.found and CheckerboardDetector.contains_project_apriltag(frame):
                return CheckerboardObservation(
                    False, None, 0.0, robust.image_size,
                    "apriltag_board_not_checkerboard",
                    robust.contrast_span, robust.saturated_fraction,
                )
            return robust

        futures = {
            camera_id: self._detector_pool.submit(inspect_one, packet.frame)
            for camera_id, packet in frames.items()
        }
        observations = {camera_id: future.result() for camera_id, future in futures.items()}
        cycle_id = next(iter(frames.values())).capture_cycle_id if frames else 0
        with self._lock:
            self.last_observations = observations
            self.last_inspection_cycle_id = cycle_id
        return observations

    def close(self) -> None:
        self._detector_pool.shutdown(wait=False, cancel_futures=True)

    def clear_live_observations(self) -> None:
        """Drop stale board badges when re-entering the calibration workspace."""
        with self._lock:
            self.last_observations = {}
            self.last_inspection_cycle_id = 0

    def refine_observations(
        self,
        frames: dict[str, FramePacket],
        observations: dict[str, CheckerboardObservation],
    ) -> dict[str, CheckerboardObservation]:
        spec = self.spec
        futures = {
            camera_id: self._detector_pool.submit(
                self._make_detector(spec).refine_from_observation,
                frames[camera_id].frame,
                observation,
            )
            for camera_id, observation in observations.items()
            if camera_id in frames
        }
        refined = {camera_id: future.result() for camera_id, future in futures.items()}
        cycle_id = next(iter(frames.values())).capture_cycle_id if frames else 0
        with self._lock:
            self.last_observations = refined
            self.last_inspection_cycle_id = cycle_id
        return refined

    def _restore_saved_samples(self) -> None:
        if self.session_directory is None:
            return
        for sample_directory in sorted(self.session_directory.glob("sample_*")):
            try:
                dated = list(sample_directory.glob("metadata_*.yaml"))
                if len(dated) > 1:
                    raise ValueError("multiple metadata files for one sample")
                metadata_path = dated[0] if dated else sample_directory / "metadata.yaml"
                with metadata_path.open("r", encoding="utf-8") as handle:
                    metadata = yaml.load(handle, Loader=getattr(yaml,"CSafeLoader",yaml.SafeLoader)) or {}
                saved_signature = metadata.get("target")
                if saved_signature is None and metadata.get("checkerboard"):
                    saved_signature = {"type": "checkerboard", **metadata["checkerboard"]}
                if saved_signature != self._spec_signature(self.spec):
                    raise ValueError("calibration target specification mismatch")
                observations: dict[str, CheckerboardObservation] = {}
                pending = {}
                missing_corners = False
                for camera_id in self.camera_order:
                    camera = metadata.get("cameras", {}).get(camera_id, {})
                    corners_value = camera.get("corners_px")
                    if corners_value is None:
                        if camera.get("found") is False:
                            size=camera.get("image_size",[1280,800])
                            observations[camera_id]=CheckerboardObservation(False,None,0.,tuple(size),str(camera.get("reason","not_visible_in_saved_sample")))
                            continue
                        missing_corners = True
                        frame = cv2.imread(str(sample_directory / camera.get("file", f"{camera_id}.png")), cv2.IMREAD_GRAYSCALE)
                        if frame is None:
                            raise ValueError(f"{camera_id} image missing")
                        pending[camera_id] = self._detector_pool.submit(self._detect_and_refine_saved_frame, frame)
                        continue
                    else:
                        corners = np.asarray(corners_value, dtype=np.float32).reshape(-1, 2)
                        size = camera.get("image_size", [1280, 800])
                        observation = CheckerboardObservation(
                            bool(camera.get("found", True)),
                            corners,
                            float(camera.get("board_area_px", 0.0)),
                            (int(size[0]), int(size[1])),
                            str(camera.get("reason", "restored")),
                            float(camera.get("contrast_span", 0.0)),
                            float(camera.get("saturated_fraction", 0.0)),
                            None if camera.get("object_points_m") is None else np.asarray(camera["object_points_m"], dtype=np.float32),
                            None if camera.get("point_ids") is None else np.asarray(camera["point_ids"], dtype=np.int32),
                            tuple(int(value) for value in camera.get("marker_ids", [])),
                        )
                    observations[camera_id] = observation
                for camera_id, future in pending.items():
                    observations[camera_id] = future.result()
                sample = CalibrationSample(
                    int(metadata["sample_id"]),
                    int(metadata["capture_cycle_id"]),
                    float(metadata["timestamp_unix_s"]),
                    observations,
                    str(sample_directory),
                    str(metadata_path),
                )
                self.samples.append(sample)
                if missing_corners:
                    self._write_observations_to_metadata(metadata_path, metadata, observations)
            except Exception as exc:
                self.restore_errors.append(f"{sample_directory.name}: {exc}")
        self.samples.sort(key=lambda item: item.sample_id)
        self.restored_sample_count = len(self.samples)
        if self.samples:
            latest = self.samples[-1]
            self.last_observations = latest.observations
            self.last_inspection_cycle_id = latest.capture_cycle_id
            self.last_saved_sample = {
                "sample_id": latest.sample_id,
                "source": "restored",
                "capture_cycle_id": latest.capture_cycle_id,
                "timestamp_unix_s": latest.timestamp_unix_s,
                "image_directory": latest.image_directory,
                "metadata_file": latest.metadata_file,
            }

    def _detect_and_refine_saved_frame(self, frame: np.ndarray) -> CheckerboardObservation:
        detector = self._make_detector(self.spec)
        candidate = detector.detect(frame, precise=False, max_width=640)
        if not candidate.found:
            raise ValueError(f"board restore failed: {candidate.reason}")
        return detector.refine_from_observation(frame, candidate)

    @staticmethod
    def _write_observations_to_metadata(
        metadata_path: Path,
        metadata: dict,
        observations: dict[str, CheckerboardObservation],
    ) -> None:
        for camera_id, observation in observations.items():
            camera = metadata.setdefault("cameras", {}).setdefault(camera_id, {})
            camera.update(
                corners_px=_list(observation.corners_px),
                image_size=list(observation.image_size),
                reason=observation.reason,
                contrast_span=float(observation.contrast_span),
                saturated_fraction=float(observation.saturated_fraction),
                board_area_px=float(observation.area_px),
                object_points_m=_list(observation.object_points_m),
                point_ids=_list(observation.point_ids),
                marker_ids=list(observation.marker_ids),
            )
        temporary = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(metadata, handle, sort_keys=False, allow_unicode=True)
        temporary.replace(metadata_path)

    def _is_diverse_locked(self, observations: dict[str, CheckerboardObservation]) -> bool:
        if not self.samples or self.min_corner_motion_px <= 0:
            return True
        visible = [key for key, item in observations.items() if item.found and item.corners_px is not None]
        # A new overlap connects the rig even if the board is stationary.
        for i, left in enumerate(visible):
            for right in visible[i+1:]:
                if not any(s.observations.get(left) and s.observations[left].found and
                           s.observations.get(right) and s.observations[right].found for s in self.samples):
                    return True
        motions = []
        for camera_id in visible:
            current_item = observations[camera_id]
            previous_item = next((s.observations[camera_id] for s in reversed(self.samples)
                                  if s.observations.get(camera_id) and s.observations[camera_id].found), None)
            if previous_item is None or previous_item.corners_px is None:
                return True
            if current_item.point_ids is not None and previous_item.point_ids is not None:
                shared = shared_observation_points(current_item, previous_item, self.spec.object_points_centered_m())
                if shared is None:
                    return True  # Newly exposed tag region is useful calibration coverage.
                motions.append(float(np.linalg.norm(shared[1] - shared[2], axis=1).mean()))
                continue
            if current_item.corners_px.shape != previous_item.corners_px.shape:
                return True
            motions.append(float(np.linalg.norm(current_item.corners_px - previous_item.corners_px, axis=1).mean()))
        return bool(motions) and max(motions) >= self.min_corner_motion_px

    def coverage_metrics_locked(self) -> dict:
        cameras = {}
        for camera_id in self.camera_order:
            centers, areas, angles, bins = [], [], [], set()
            for sample in self.samples:
                observation = sample.observations.get(camera_id)
                if not observation or not observation.found or observation.corners_px is None:
                    continue
                width, height = observation.image_size
                if width <= 0 or height <= 0:
                    continue
                points = observation.corners_px.reshape(-1, 2)
                center = points.mean(axis=0) / np.array([width, height], dtype=np.float32)
                x, y = float(center[0]), float(center[1])
                centers.append((x, y))
                areas.append(max(1e-9, float(observation.area_px) / float(width * height)))
                distances = np.linalg.norm(points - points[0], axis=1)
                vector = points[int(np.argmax(distances))] - points[0]
                angles.append(float(np.degrees(np.arctan2(vector[1], vector[0])) % 180.0))
                bins.add((min(2, max(0, int(x * 3))), min(2, max(0, int(y * 3)))))
            if centers:
                coordinates = np.asarray(centers, dtype=np.float64)
                x_span = float(np.ptp(coordinates[:, 0]))
                y_span = float(np.ptp(coordinates[:, 1]))
                scale_ratio = float(np.sqrt(max(areas) / min(areas)))
                angle_span = max(
                    (min(abs(left - right), 180.0 - abs(left - right)) for left in angles for right in angles),
                    default=0.0,
                )
            else:
                x_span = y_span = angle_span = 0.0
                scale_ratio = 1.0
            warnings = []
            if len(bins) < 4:
                warnings.append("화면의 서로 다른 위치로 보드 이동")
            if x_span < 0.20:
                warnings.append("좌우 범위 확대")
            if y_span < 0.15:
                warnings.append("상하 범위 확대")
            if scale_ratio < 1.20:
                warnings.append("가까이/멀리 거리 변화")
            if angle_span < 10.0:
                warnings.append("보드 기울기/회전 변화")
            components = [
                min(1.0, len(centers) / max(1, self.min_samples)),
                min(1.0, len(bins) / 5.0),
                min(1.0, x_span / 0.35),
                min(1.0, y_span / 0.30),
                min(1.0, max(0.0, scale_ratio - 1.0) / 0.50),
                min(1.0, angle_span / 25.0),
            ]
            cameras[camera_id] = {
                "sample_count": len(centers),
                "occupied_grid_bins": len(bins),
                "grid_bin_count": 9,
                "x_span_normalized": round(x_span, 4),
                "y_span_normalized": round(y_span, 4),
                "scale_ratio": round(scale_ratio, 3),
                "angle_span_deg": round(angle_span, 1),
                "score": round(float(np.mean(components)) * 100.0, 1),
                "ready": len(centers) >= self.min_samples and not warnings,
                "warnings": warnings,
            }
        return {
            "cameras": cameras,
            "overall_score": min((item["score"] for item in cameras.values()), default=0.0),
            "all_cameras_ready": bool(cameras) and all(item["ready"] for item in cameras.values()),
            "advisory_only": True,
        }

    def _save_images(
        self,
        sample_id: int,
        frames: dict[str, FramePacket],
        observations: dict[str, CheckerboardObservation],
        source: str,
    ) -> Path | None:
        if self.session_directory is None:
            return None
        first = next(iter(frames.values()))
        captured_at = datetime.fromtimestamp(first.timestamp_unix_s, timezone.utc).astimezone()
        metadata_name = captured_at.strftime("metadata_%Y%m%d_%H%M%S_%f.yaml")
        final_directory = self.session_directory / f"sample_{sample_id:03d}_cycle_{first.capture_cycle_id}"
        temporary = self.session_directory / f".sample_{sample_id:03d}_cycle_{first.capture_cycle_id}.tmp"
        temporary.mkdir(parents=True, exist_ok=False)
        try:
            for camera_id in self.camera_order:
                packet = frames[camera_id]
                if not cv2.imwrite(str(temporary / f"{camera_id}.png"), packet.frame):
                    raise RuntimeError(f"failed to save {camera_id} calibration image")
            metadata = {
                "sample_id": sample_id,
                "source": source,
                "capture_cycle_id": int(first.capture_cycle_id),
                "timestamp_unix_s": float(first.timestamp_unix_s),
                "captured_at": captured_at.isoformat(),
                "target": self._spec_signature(self.spec),
                "cameras": {
                    camera_id: {
                        "file": f"{camera_id}.png",
                        "found": bool(observations[camera_id].found),
                        "board_area_px": float(observations[camera_id].area_px),
                        "corners_px": _list(observations[camera_id].corners_px),
                        "image_size": list(observations[camera_id].image_size),
                        "reason": observations[camera_id].reason,
                        "contrast_span": float(observations[camera_id].contrast_span),
                        "saturated_fraction": float(observations[camera_id].saturated_fraction),
                        "object_points_m": _list(observations[camera_id].object_points_m),
                        "point_ids": _list(observations[camera_id].point_ids),
                        "marker_ids": list(observations[camera_id].marker_ids),
                    }
                    for camera_id in self.camera_order
                },
            }
            with (temporary / metadata_name).open("w", encoding="utf-8") as handle:
                yaml.safe_dump(metadata, handle, sort_keys=False, allow_unicode=True)
            temporary.replace(final_directory)
        except Exception:
            for item in temporary.glob("*"):
                item.unlink(missing_ok=True)
            temporary.rmdir()
            raise
        return final_directory / metadata_name

    def capture(
        self,
        frames: dict[str, FramePacket],
        *,
        require_all: bool = False,
        source: str = "manual",
        reject_similar: bool = False,
        precomputed_observations: dict[str, CheckerboardObservation] | None = None,
    ) -> dict:
        with self._capture_lock:
            return self._capture_locked(
                frames,
                require_all=require_all,
                source=source,
                reject_similar=reject_similar,
                precomputed_observations=precomputed_observations,
            )

    def _capture_locked(
        self,
        frames: dict[str, FramePacket],
        *,
        require_all: bool,
        source: str,
        reject_similar: bool,
        precomputed_observations: dict[str, CheckerboardObservation] | None,
    ) -> dict:
        if not frames:
            raise RuntimeError("no camera frame set is available")
        cycle_ids = {packet.capture_cycle_id for packet in frames.values()}
        if len(cycle_ids) != 1:
            raise RuntimeError("calibration sample requires one combined capture cycle")
        first = next(iter(frames.values()))
        with self._lock:
            # Capture cycle IDs restart with the camera worker.
            if any(sample.capture_cycle_id == first.capture_cycle_id
                   and sample.timestamp_unix_s == first.timestamp_unix_s for sample in self.samples):
                raise CalibrationCaptureSkipped("이 capture cycle은 이미 저장되어 있습니다")
        timestamps=[packet.timestamp_monotonic_s for packet in frames.values()]
        if not all(np.isfinite(t) for t in timestamps) or max(timestamps)-min(timestamps)>.01:
            raise RuntimeError("calibration sample requires synchronized capture timestamps")
        observations = (
            self.refine_observations(frames, precomputed_observations)
            if precomputed_observations is not None
            else self.inspect(frames)
        )
        detected = [camera_id for camera_id, item in observations.items() if item.found]
        if len(detected) < min(2, len(self.camera_order)):
            raise RuntimeError("calibration sample needs the board in at least two cameras")
        if require_all and set(detected) != set(self.camera_order):
            raise RuntimeError(f"calibration target detected in {len(detected)}/{len(self.camera_order)} cameras; all cameras are required")
        with self._lock:
            if reject_similar and not self._is_diverse_locked(observations):
                raise CalibrationCaptureSkipped("직전 저장 샘플과 보드 자세가 너무 비슷함")
            sample_id = self.samples[-1].sample_id + 1 if self.samples else 1
        metadata = self._save_images(sample_id, frames, observations, source)
        image_directory = str(metadata.parent) if metadata is not None else None
        metadata_file = str(metadata) if metadata is not None else None
        with self._lock:
            sample = CalibrationSample(sample_id, first.capture_cycle_id, first.timestamp_unix_s,
                                       observations, image_directory, metadata_file)
            self.samples.append(sample)
            counts = self.sample_counts_locked()
            pair_counts = self.pair_sample_counts_locked()
            self.last_saved_sample = {
                "sample_id": sample.sample_id,
                "source": source,
                "capture_cycle_id": sample.capture_cycle_id,
                "timestamp_unix_s": sample.timestamp_unix_s,
                "image_directory": image_directory,
                "metadata_file": metadata_file,
                "detected_cameras": detected,
            }
        return {
            "sample_id": sample.sample_id,
            "capture_cycle_id": sample.capture_cycle_id,
            "detected_cameras": detected,
            "sample_counts": counts,
            "pair_sample_counts": pair_counts,
            "image_directory": image_directory,
            "metadata_file": metadata_file,
            "source": source,
        }

    def sample_counts_locked(self) -> dict[str, int]:
        return {
            camera_id: sum(1 for sample in self.samples if sample.observations.get(camera_id, CheckerboardObservation(False, None, 0, (0, 0))).found)
            for camera_id in self.camera_order
        }

    def pair_sample_counts_locked(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for left_index, left_id in enumerate(self.camera_order):
            for right_id in self.camera_order[left_index + 1 :]:
                counts[f"{left_id}-{right_id}"] = sum(
                    1
                    for sample in self.samples
                    if sample.observations.get(left_id, CheckerboardObservation(False, None, 0, (0, 0))).found
                    and sample.observations.get(right_id, CheckerboardObservation(False, None, 0, (0, 0))).found
                )
        return counts

    def status(self) -> dict:
        with self._lock:
            counts = self.sample_counts_locked()
            pair_counts = self.pair_sample_counts_locked()
            readiness = self.readiness(counts, pair_counts)
            coverage = self.coverage_metrics_locked()
            detected = {camera_id: bool(item.found) for camera_id, item in self.last_observations.items()}
            observation_details = {
                camera_id: {
                    "found": bool(item.found),
                    "corner_count": int(len(item.corners_px)) if item.found and item.corners_px is not None else 0,
                    "reason": item.reason,
                    "contrast_span": round(item.contrast_span, 1),
                    "saturated_fraction": round(item.saturated_fraction, 4),
                    "board_area_px": round(item.area_px, 1),
                }
                for camera_id, item in self.last_observations.items()
            }
            return {
                "target": self._spec_signature(self.spec),
                "total_sample_sets": len(self.samples),
                "sample_counts": counts,
                "pair_sample_counts": pair_counts,
                "ready_pair_count": sum(1 for count in pair_counts.values() if count >= self.min_samples),
                "readiness": readiness,
                "collection_target_per_camera":2*self.min_samples,
                "collection_complete":readiness["ready"] and min(counts.values(),default=0)>=2*self.min_samples,
                "capture_policy": "two_or_more_cameras",
                "combination_counts": self.combination_counts_locked(),
                "combination_counts_by_size": self.combination_counts_by_size_locked(),
                "pair_count": len(pair_counts),
                "detected": detected,
                "observation_details": observation_details,
                "inspection_cycle_id": self.last_inspection_cycle_id,
                "min_samples": self.min_samples,
                "sample_session_directory": None if self.session_directory is None else str(self.session_directory),
                "last_saved_sample": self.last_saved_sample,
                "restored_sample_count": self.restored_sample_count,
                "restore_errors": list(self.restore_errors),
                "session_id": None if self.session_directory is None else self.session_directory.name,
                "available_session_count": 0 if self.sample_root is None else len(list(self.sample_root.glob("session_*"))),
                "coverage": coverage,
            }

    def combination_counts_locked(self) -> dict[str, int]:
        counts = {}
        for sample in self.samples:
            key = "+".join(c for c in self.camera_order if sample.observations.get(c) and sample.observations[c].found)
            counts[key] = counts.get(key, 0) + 1
        return counts

    def combination_counts_by_size_locked(self) -> dict:
        """Exact visible-camera groups; a four-view set is counted once, not 11 times.

        Requires saved observations under _lock. Produces zero-inclusive display
        counts. Does not require calibration, a world origin, or device access.
        Pair support used by readiness still includes triple/four-view subsets.
        """
        exact = self.combination_counts_locked()
        return {
            str(size): {
                "+".join(group): exact.get("+".join(group), 0)
                for group in combinations(self.camera_order, size)
            }
            for size in range(2, min(4, len(self.camera_order)) + 1)
        }

    def readiness(self, counts, pair_counts) -> dict:
        """Requires saved observations; produces graph/count readiness, no I/O."""
        neighbors = {c:set() for c in self.camera_order}
        for i, left in enumerate(self.camera_order):
            for right in self.camera_order[i+1:]:
                if pair_counts.get(f"{left}-{right}",0) >= self.min_samples:
                    neighbors[left].add(right); neighbors[right].add(left)
        remaining, components = set(self.camera_order), []
        while remaining:
            todo=[min(remaining)]; group=set()
            while todo:
                c=todo.pop()
                if c in group:continue
                group.add(c); todo.extend(neighbors[c]-group)
            remaining-=group; components.append(sorted(group))
        missing={c:n for c,n in counts.items() if n<self.min_samples}
        connected=len(components)==1
        # Suggest only the missing bridges needed to connect the camera groups.
        # Prefer already-observed pairs; do not demand all six camera pairs.
        groups = {c:i for i,group in enumerate(components) for c in group}
        suggestions = []
        links = sorted(combinations(self.camera_order, 2),
                       key=lambda pair: (-pair_counts.get("-".join(pair), 0), pair))
        for left, right in links:
            if groups[left] == groups[right]:
                continue
            n = pair_counts.get(f"{left}-{right}", 0)
            suggestions.append({"cameras": [left, right], "sample_count": n,
                                "remaining": max(0, self.min_samples - n)})
            old, new = groups[right], groups[left]
            groups = {c:(new if group == old else group) for c,group in groups.items()}
        return {"ready":not missing and connected,"graph_connected":connected,
                "components":components,"missing_camera_samples":missing,
                "minimum_per_camera":self.min_samples,"minimum_per_link":self.min_samples,
                "minimum_camera_count":min(counts.values(),default=0),
                "suggested_links":suggestions}

    def solve(self, layout_metadata: dict, progress_callback: Callable[[dict], None] | None = None) -> dict:
        def progress(stage: str, **details) -> None:
            if progress_callback is not None:
                progress_callback({"stage": stage, **details})

        with self._lock:
            samples = list(self.samples)
            ready = self.readiness(self.sample_counts_locked(), self.pair_sample_counts_locked())
        if not ready["ready"]:
            raise RuntimeError(f"calibration observations not ready: cameras={ready['missing_camera_samples']}; overlap groups={ready['components']}")
        object_template = self.spec.object_points_centered_m()
        intrinsics: dict[str, dict] = {}
        for camera_id in self.camera_order:
            progress("intrinsic_started", camera_id=camera_id)
            object_points = []
            image_points = []
            image_size = None
            for sample in samples:
                observation = sample.observations.get(camera_id)
                if observation and observation.found and observation.corners_px is not None:
                    image_points.append(observation.corners_px.astype(np.float32))
                    object_points.append(self._observation_object_points(observation, object_template))
                    image_size = observation.image_size
            if len(image_points) < self.min_samples or image_size is None:
                raise RuntimeError(f"{camera_id} has {len(image_points)} samples; need {self.min_samples}")
            rms, K, distortion, _, _ = cv2.calibrateCamera(object_points, image_points, image_size, None, None, flags=cv2.CALIB_USE_LU)
            if not np.isfinite(rms) or not np.isfinite(K).all() or not np.isfinite(distortion).all():
                raise RuntimeError(f'{camera_id} intrinsic calibration returned non-finite values')
            intrinsics[camera_id] = {"K": K, "distortion": distortion, "rms": float(rms), "image_size": image_size}
            progress("intrinsic_completed", camera_id=camera_id, rms_reprojection_error_px=float(rms))

        progress("intrinsic_all_completed", camera_count=len(intrinsics))
        from .calibration_optimization import prepare_board_poses
        progress('board_poses_preparing')
        board_poses = prepare_board_poses(samples,self.camera_order,intrinsics,object_template)
        progress('board_poses_prepared',view_count=len(board_poses))

        reference = self.camera_order[0]
        pairwise: dict[str, dict] = {}
        graph: dict[str, list[tuple[str, np.ndarray]]] = {camera_id: [] for camera_id in self.camera_order}
        for left_index, left_id in enumerate(self.camera_order):
            for right_id in self.camera_order[left_index + 1 :]:
                pair_id=f"{left_id}_to_{right_id}"
                progress('extrinsic_started',pair_id=pair_id)
                object_points, left_points, right_points = [], [], []
                for sample in samples:
                    left_observation = sample.observations.get(left_id)
                    right_observation = sample.observations.get(right_id)
                    if (
                        left_observation
                        and right_observation
                        and left_observation.found
                        and right_observation.found
                        and left_observation.corners_px is not None
                        and right_observation.corners_px is not None
                    ):
                        shared = shared_observation_points(left_observation, right_observation, object_template)
                        if shared is None:
                            continue
                        objects, left_pixels, right_pixels = shared
                        object_points.append(objects)
                        left_points.append(left_pixels)
                        right_points.append(right_pixels)
                left = intrinsics[left_id]
                right = intrinsics[right_id]
                if len(object_points) < self.min_samples:
                    from .calibration_optimization import relative_from_board_views
                    seed = relative_from_board_views(samples,left_id,right_id,intrinsics,object_template,self.min_samples,board_poses=board_poses)
                    if seed is None:
                        progress('extrinsic_processed',pair_id=pair_id,skipped=True,
                                 message='이 쌍은 관측 부족 · 다른 연결 경로 사용')
                        continue
                    T_right_from_left, seed_support = seed
                    shared_count = sum(bool(s.observations.get(left_id) and s.observations[left_id].found and
                                            s.observations.get(right_id) and s.observations[right_id].found) for s in samples)
                    rms = None; essential = fundamental = None
                    method = "known_board_pose_seed"
                else:
                    rms, _, _, _, _, rotation, translation, essential, fundamental = cv2.stereoCalibrate(
                    object_points,
                    left_points,
                    right_points,
                    left["K"],
                    left["distortion"],
                    right["K"],
                    right["distortion"],
                    left["image_size"],
                    flags=cv2.CALIB_FIX_INTRINSIC,
                    criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7),
                    )
                    T_right_from_left = make_transform(rotation, translation)
                    if not np.isfinite(rms) or not np.isfinite(T_right_from_left).all():
                        raise RuntimeError(f'{pair_id} stereo calibration returned non-finite values')
                    shared_count = len(object_points)
                    seed_support = shared_count
                    method = "shared_point_stereo"
                graph[left_id].append((right_id, T_right_from_left))
                graph[right_id].append((left_id, invert_transform(T_right_from_left)))
                pairwise[f"{left_id}_to_{right_id}"] = {
                    "T_right_from_left": _list(T_right_from_left),
                    "baseline_m": float(np.linalg.norm(T_right_from_left[:3,3])),
                    "stereo_rms_px": None if rms is None else float(rms),
                    "shared_samples": shared_count,
                    "initialization_inlier_count":seed_support,
                    "shared_point_samples":len(object_points),
                    "initialization_method":method,
                    "essential": _list(essential),
                    "fundamental": _list(fundamental),
                }
                progress('extrinsic_processed',pair_id=pair_id,skipped=False,method=method)
                if rms is not None: progress(
                    "extrinsic_completed",
                    pair_id=f"{left_id}_to_{right_id}",
                    stereo_rms_px=float(rms),
                    shared_samples=len(object_points),
                )

        transforms = {reference: np.eye(4, dtype=np.float64)}
        queue = [reference]
        while queue:
            current = queue.pop(0)
            for neighbor, T_neighbor_from_current in graph[current]:
                if neighbor in transforms:
                    continue
                transforms[neighbor] = T_neighbor_from_current @ transforms[current]
                queue.append(neighbor)
        missing = [camera_id for camera_id in self.camera_order if camera_id not in transforms]
        if missing:
            raise RuntimeError(
                "camera calibration graph is disconnected; collect at least "
                f"{self.min_samples} shared target views linking: {', '.join(missing)}"
            )

        from .calibration_optimization import refine_rig
        progress("joint_refinement_started")
        transforms, optimization = refine_rig(samples,self.camera_order,intrinsics,transforms,object_template,
            board_poses=board_poses,progress_callback=progress_callback)
        for pair_id,item in pairwise.items():
            left_id,right_id=pair_id.split('_to_')
            item['initial_T_right_from_left']=item['T_right_from_left']
            relative=transforms[right_id] @ invert_transform(transforms[left_id])
            item['T_right_from_left']=_list(relative)
            item['baseline_m']=float(np.linalg.norm(relative[:3,3]))
            if item['stereo_rms_px'] is None:
                item['stereo_rms_px']=max(optimization['camera_rms_px'][left_id],optimization['camera_rms_px'][right_id])
                item['rms_kind']='maximum_joint_camera_rms'
                progress('extrinsic_completed',pair_id=pair_id,stereo_rms_px=item['stereo_rms_px'],shared_samples=item['shared_samples'])
            else:item['rms_kind']='initial_shared_point_stereo_rms'
            tx,ty,tz=relative[:3,3]
            skew=np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]])
            essential=skew @ relative[:3,:3]
            item['essential']=_list(essential)
            item['fundamental']=_list(np.linalg.inv(intrinsics[right_id]['K']).T @ essential @ np.linalg.inv(intrinsics[left_id]['K']))
        progress('joint_refinement_completed',**optimization)

        progress("extrinsic_all_completed", pair_count=len(pairwise))

        now = datetime.now(timezone.utc).astimezone().isoformat()
        cameras = {}
        for camera_id in self.camera_order:
            item = intrinsics[camera_id]
            cameras[camera_id] = {
                "K": _list(item["K"]),
                "distortion": _list(item["distortion"]),
                "T_cam_from_rig": _list(transforms[camera_id]),
                "T_world_from_cam": None,
                "rms_reprojection_error_px": item["rms"],
            }
        result = {
            "schema_version": 1,
            "calibrated": True,
            "calibration_date": now,
            "camera_count": len(self.camera_order),
            "image_width": int(intrinsics[reference]["image_size"][0]),
            "image_height": int(intrinsics[reference]["image_size"][1]),
            "camera_layout": {
                "type": layout_metadata.get("type", "free_4_camera_rig"),
                "order": self.camera_order,
                "viewing_direction": layout_metadata.get("viewing_direction", "parallel_forward"),
                "measured_baselines_m": layout_metadata.get("measured_baselines_m", {}),
            },
            "calibration_target": self._spec_signature(self.spec),
            "world": {
                "is_set": False,
                "convention": "selected_board_center_x_right_y_down_z_normal_at_origin_capture",
                "T_rig_from_world": None,
            },
            "cameras": cameras,
            "pairwise_extrinsics": pairwise,
            "optimization":optimization,
        }
        if isinstance(self.spec, CheckerboardSpec):
            result["checkerboard"] = {
                "rows_inner_corners": self.spec.rows_inner_corners,
                "columns_inner_corners": self.spec.columns_inner_corners,
                "square_spacing": self.spec.square_spacing,
                "spacing_unit": self.spec.spacing_unit,
            }
        else:
            result["aruco_board"] = self.spec.signature()
        return result


class CalibrationStore:
    def __init__(self, path: Path):
        self.path = path

    def save(self, calibration: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(calibration, handle, sort_keys=False, allow_unicode=True)
        temporary.replace(self.path)

    def load(self) -> dict:
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        with self.path.open("r", encoding="utf-8") as handle:
            result = yaml.safe_load(handle)
        if not isinstance(result, dict):
            raise ValueError("calibration YAML must contain a mapping")
        return result


def camera_parameters(calibration: dict, camera_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    item = calibration["cameras"][camera_id]
    if item.get("K") is None or item.get("T_cam_from_rig") is None:
        raise ValueError(f"{camera_id} calibration is incomplete")
    return _matrix(item["K"]), _matrix(item["distortion"]), _matrix(item["T_cam_from_rig"])
