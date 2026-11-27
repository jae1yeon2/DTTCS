from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .checkerboard import CheckerboardObservation


ARUCO_DICTIONARIES = (
    "DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000",
    "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250", "DICT_5X5_1000",
    "DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_6X6_1000",
    "DICT_7X7_50", "DICT_7X7_100", "DICT_7X7_250", "DICT_7X7_1000",
    "DICT_APRILTAG_16h5", "DICT_APRILTAG_25h9", "DICT_APRILTAG_36h10", "DICT_APRILTAG_36h11",
    "DICT_ARUCO_ORIGINAL",
)


@dataclass(frozen=True)
class ArucoGridSpec:
    profile_id: str
    markers_x: int
    markers_y: int
    marker_length: float
    marker_separation: float
    spacing_unit: str = "m"
    dictionary: str = "DICT_6X6_250"
    first_marker_id: int = 0
    border_bits: int = 1
    id_layout: str = "top_left_row_major"
    corner_order_shift: int = 0

    def __post_init__(self) -> None:
        if self.markers_x < 1 or self.markers_y < 1:
            raise ValueError("ArUco board requires at least 1x1 markers")
        if self.marker_length <= 0 or self.marker_separation < 0:
            raise ValueError("ArUco marker size must be positive and separation non-negative")
        if self.spacing_unit.lower() not in {"m", "cm", "mm"}:
            raise ValueError("spacing_unit must be m, cm, or mm")
        if self.dictionary not in ARUCO_DICTIONARIES or not hasattr(cv2.aruco, self.dictionary):
            raise ValueError(f"unsupported ArUco dictionary: {self.dictionary}")
        if self.border_bits < 1 or self.border_bits > 4:
            raise ValueError("marker border_bits must be between 1 and 4")
        if self.id_layout not in {"top_left_row_major", "bottom_left_row_major"}:
            raise ValueError("id_layout must be top_left_row_major or bottom_left_row_major")
        if self.corner_order_shift not in {0, 1, 2, 3}:
            raise ValueError("corner_order_shift must be 0, 1, 2, or 3")
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        capacity = int(dictionary.bytesList.shape[0])
        if self.first_marker_id < 0 or self.first_marker_id + self.marker_count > capacity:
            raise ValueError("ArUco marker IDs exceed the selected dictionary")

    @property
    def marker_count(self) -> int:
        return self.markers_x * self.markers_y

    @property
    def unit_scale(self) -> float:
        return {"m": 1.0, "cm": 0.01, "mm": 0.001}[self.spacing_unit.lower()]

    @property
    def marker_length_m(self) -> float:
        return self.marker_length * self.unit_scale

    @property
    def marker_separation_m(self) -> float:
        return self.marker_separation * self.unit_scale

    @property
    def board_size_m(self) -> tuple[float, float]:
        pitch = self.marker_length_m + self.marker_separation_m
        return (
            self.markers_x * self.marker_length_m + (self.markers_x - 1) * self.marker_separation_m,
            self.markers_y * self.marker_length_m + (self.markers_y - 1) * self.marker_separation_m,
        )

    def marker_object_points_m(self, marker_id: int) -> np.ndarray:
        index = int(marker_id) - self.first_marker_id
        if index < 0 or index >= self.marker_count:
            raise KeyError(marker_id)
        row, column = divmod(index, self.markers_x)
        width, height = self.board_size_m
        pitch = self.marker_length_m + self.marker_separation_m
        x0 = column * pitch - width / 2.0
        size = self.marker_length_m
        if self.id_layout == "top_left_row_major":
            y0 = row * pitch - height / 2.0
            corners = [[x0, y0, 0.0], [x0 + size, y0, 0.0], [x0 + size, y0 + size, 0.0], [x0, y0 + size, 0.0]]
        else:
            # Profile 1 uses the axis arrows printed on the physical board:
            # ID 0 is bottom-left, +X points right, and +Y points up.
            y0 = row * pitch - height / 2.0
            corners = [[x0, y0 + size, 0.0], [x0 + size, y0 + size, 0.0], [x0 + size, y0, 0.0], [x0, y0, 0.0]]
        return np.roll(np.asarray(corners, dtype=np.float32), -self.corner_order_shift, axis=0)

    def object_points_centered_m(self) -> np.ndarray:
        return np.concatenate(
            [self.marker_object_points_m(self.first_marker_id + index) for index in range(self.marker_count)],
            axis=0,
        )

    def point_ids(self) -> np.ndarray:
        return np.arange(self.first_marker_id * 4, (self.first_marker_id + self.marker_count) * 4, dtype=np.int32)

    def signature(self) -> dict:
        return {
            "type": "aruco_grid",
            "profile_id": self.profile_id,
            "markers_x": self.markers_x,
            "markers_y": self.markers_y,
            "marker_length": self.marker_length,
            "marker_separation": self.marker_separation,
            "spacing_unit": self.spacing_unit,
            "dictionary": self.dictionary,
            "first_marker_id": self.first_marker_id,
            "border_bits": self.border_bits,
            "id_layout": self.id_layout,
            "corner_order_shift": self.corner_order_shift,
        }


def aruco_spec_from_mapping(profile_id: str, value: dict) -> ArucoGridSpec:
    return ArucoGridSpec(
        profile_id=str(profile_id),
        markers_x=int(value.get("markers_x", 6)),
        markers_y=int(value.get("markers_y", 6)),
        marker_length=float(value.get("marker_length", 3.52)),
        marker_separation=float(value.get("marker_separation", 1.056)),
        spacing_unit=str(value.get("spacing_unit", "cm")),
        dictionary=str(value.get("dictionary", "DICT_6X6_250")),
        first_marker_id=int(value.get("first_marker_id", 0)),
        border_bits=int(value.get("border_bits", 1)),
        id_layout=str(value.get("id_layout", "top_left_row_major")),
        corner_order_shift=int(value.get("corner_order_shift", 0)),
    )


class ArucoGridDetector:
    def __init__(self, spec: ArucoGridSpec):
        self.spec = spec
        self.dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
        if hasattr(cv2.aruco, "DetectorParameters"):
            self.parameters = cv2.aruco.DetectorParameters()
        else:
            self.parameters = cv2.aruco.DetectorParameters_create()
        self.parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.parameters.adaptiveThreshWinSizeMin = 3
        self.parameters.adaptiveThreshWinSizeMax = 53
        self.parameters.adaptiveThreshWinSizeStep = 4
        self.parameters.minMarkerPerimeterRate = 0.015
        self.parameters.maxMarkerPerimeterRate = 4.0
        self.parameters.minDistanceToBorder = 1
        # The project's physical 6x6 board prints white ArUco cells on black
        # squares. OpenCV treats those as inverted markers and ignores them
        # unless this flag is enabled. The option still accepts conventional
        # black-on-white markers, so profiles remain interchangeable.
        self.parameters.detectInvertedMarker = True
        self.parameters.markerBorderBits = spec.border_bits
        if spec.dictionary.startswith("DICT_APRILTAG_"):
            self.parameters.aprilTagQuadDecimate = 1.0
            self.parameters.aprilTagMinClusterPixels = 5
        self._detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters) if hasattr(cv2.aruco, "ArucoDetector") else None

    @staticmethod
    def _gray(frame: np.ndarray) -> np.ndarray:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return np.ascontiguousarray(gray.astype(np.uint8, copy=False))

    def detect(
        self,
        frame: np.ndarray,
        precise: bool = True,
        max_width: int | None = None,
    ) -> CheckerboardObservation:
        del precise
        gray = self._gray(frame)
        original_size = (gray.shape[1], gray.shape[0])
        scale = 1.0
        if max_width and gray.shape[1] > max_width:
            scale = gray.shape[1] / float(max_width)
            gray = cv2.resize(gray, (max_width, max(1, int(round(gray.shape[0] / scale)))), interpolation=cv2.INTER_AREA)
        low, high = np.percentile(gray, (2.0, 98.0))
        saturated = float(np.count_nonzero(gray >= 250) / gray.size)
        if self._detector is not None:
            corners, ids, _ = self._detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.parameters)
        if ids is None or not len(ids):
            return CheckerboardObservation(False, None, 0.0, original_size, "aruco_not_found", float(high - low), saturated)
        pixels: list[np.ndarray] = []
        objects: list[np.ndarray] = []
        point_ids: list[int] = []
        detected_marker_ids: list[int] = []
        for marker_corners, marker_id_value in zip(corners, ids.reshape(-1)):
            marker_id = int(marker_id_value)
            try:
                object_corners = self.spec.marker_object_points_m(marker_id)
            except KeyError:
                continue
            pixels.append(np.asarray(marker_corners, dtype=np.float32).reshape(4, 2) * scale)
            objects.append(object_corners)
            point_ids.extend(marker_id * 4 + corner for corner in range(4))
            detected_marker_ids.append(marker_id)
        if not pixels:
            return CheckerboardObservation(False, None, 0.0, original_size, "profile_markers_not_found", float(high - low), saturated)
        image_points = np.concatenate(pixels, axis=0)
        hull = cv2.convexHull(image_points)
        minimum_corners = 8 if self.spec.marker_count > 1 else 4
        found = len(image_points) >= minimum_corners
        return CheckerboardObservation(
            found,
            image_points,
            float(cv2.contourArea(hull)),
            original_size,
            "detected" if found else "insufficient_aruco_markers",
            float(high - low),
            saturated,
            np.concatenate(objects, axis=0),
            np.asarray(point_ids, dtype=np.int32),
            tuple(detected_marker_ids),
        )

    def refine_from_observation(self, frame: np.ndarray, observation: CheckerboardObservation) -> CheckerboardObservation:
        del observation
        return self.detect(frame, precise=True, max_width=None)


def shared_observation_points(
    left: CheckerboardObservation,
    right: CheckerboardObservation,
    default_object_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if left.corners_px is None or right.corners_px is None:
        return None
    left_ids = left.point_ids
    right_ids = right.point_ids
    if left_ids is None and right_ids is None:
        if len(left.corners_px) != len(right.corners_px):
            return None
        return default_object_points.copy(), left.corners_px.astype(np.float32), right.corners_px.astype(np.float32)
    if left_ids is None or right_ids is None or left.object_points_m is None:
        return None
    common = sorted(set(int(value) for value in left_ids) & set(int(value) for value in right_ids))
    if len(common) < 4:
        return None
    left_lookup = {int(value): index for index, value in enumerate(left_ids)}
    right_lookup = {int(value): index for index, value in enumerate(right_ids)}
    left_indices = [left_lookup[value] for value in common]
    right_indices = [right_lookup[value] for value in common]
    return (
        left.object_points_m[left_indices].astype(np.float32),
        left.corners_px[left_indices].astype(np.float32),
        right.corners_px[right_indices].astype(np.float32),
    )
