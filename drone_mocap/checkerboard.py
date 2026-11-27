from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CheckerboardSpec:
    columns_inner_corners: int
    rows_inner_corners: int
    square_spacing: float
    spacing_unit: str = "mm"

    @property
    def pattern_size(self) -> tuple[int, int]:
        return self.columns_inner_corners, self.rows_inner_corners

    @property
    def spacing_m(self) -> float:
        unit_scale = {"m": 1.0, "cm": 0.01, "mm": 0.001}
        try:
            return self.square_spacing * unit_scale[self.spacing_unit.lower()]
        except KeyError as exc:
            raise ValueError("spacing_unit must be m, cm, or mm") from exc

    def object_points_centered_m(self) -> np.ndarray:
        columns, rows = self.pattern_size
        grid = np.zeros((columns * rows, 3), dtype=np.float32)
        grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
        grid[:, :2] -= np.array([(columns - 1) / 2.0, (rows - 1) / 2.0], dtype=np.float32)
        grid[:, :2] *= self.spacing_m
        return grid


@dataclass(frozen=True)
class CheckerboardObservation:
    found: bool
    corners_px: np.ndarray | None
    area_px: float
    image_size: tuple[int, int]
    reason: str = "board_not_found"
    contrast_span: float = 0.0
    saturated_fraction: float = 0.0
    object_points_m: np.ndarray | None = None
    point_ids: np.ndarray | None = None
    marker_ids: tuple[int, ...] = ()


class CheckerboardDetector:
    def __init__(self, spec: CheckerboardSpec):
        self.spec = spec

    @staticmethod
    def corner_window(points: np.ndarray) -> tuple[int, int]:
        """Do not blend adjacent corners when a distant board has tiny cells."""
        points = points.reshape(-1, 2)
        if len(points) < 2:
            return (3, 3)
        distance = np.linalg.norm(points[:, None] - points[None, :], axis=2)
        np.fill_diagonal(distance, np.inf)
        spacing = float(np.percentile(distance.min(axis=1), 20))
        radius = max(1, min(7, int(spacing * 0.3)))
        return (radius, radius)

    @staticmethod
    def local_contrast(gray: np.ndarray) -> float:
        # Global 2/98 percentiles erase a small tablet board occupying <2% of
        # the view. Keep the flat-frame guard but test local 32px tiles too.
        height, width = gray.shape
        tile = min(32, height, width)
        if tile < 2:
            return 0.0
        region = gray[:height//tile*tile, :width//tile*tile]
        tiles = region.reshape(height//tile, tile, width//tile, tile).transpose(0,2,1,3).reshape(-1,tile*tile)
        limits = np.percentile(tiles, (5,95), axis=1)
        return float(np.max(limits[1]-limits[0]))

    @staticmethod
    def contains_project_apriltag(frame: np.ndarray, minimum_markers: int = 2) -> bool:
        """Reject the printed 36h11 grid before accepting it as a checkerboard.

        The board has repeated high-contrast cells that can occasionally satisfy
        OpenCV's 8x3 chessboard search. This guard runs only after a chessboard
        candidate exists, so normal no-target processing keeps its fast path.
        """
        if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
            return False
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = np.ascontiguousarray(gray.astype(np.uint8, copy=False))
        if gray.shape[1] > 1280:
            scale = 1280 / float(gray.shape[1])
            gray = cv2.resize(gray, (1280, max(1, int(round(gray.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        params = cv2.aruco.DetectorParameters() if hasattr(cv2.aruco, "DetectorParameters") else cv2.aruco.DetectorParameters_create()
        params.detectInvertedMarker = True
        params.markerBorderBits = 2
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        if hasattr(cv2.aruco, "ArucoDetector"):
            _corners, ids, _rejected = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(gray)
        else:
            _corners, ids, _rejected = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
        if ids is None:
            return False
        valid = np.asarray(ids).reshape(-1)
        return int(np.count_nonzero((valid >= 0) & (valid <= 35))) >= minimum_markers

    def detect(
        self,
        frame: np.ndarray,
        precise: bool = True,
        max_width: int | None = None,
    ) -> CheckerboardObservation:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = np.ascontiguousarray(gray.astype(np.uint8, copy=False))
        original_size = (gray.shape[1], gray.shape[0])
        coordinate_scale = 1.0
        if max_width and gray.shape[1] > max_width:
            coordinate_scale = gray.shape[1] / float(max_width)
            resized_height = max(1, int(round(gray.shape[0] / coordinate_scale)))
            gray = cv2.resize(gray, (max_width, resized_height), interpolation=cv2.INTER_AREA)
        low, high = np.percentile(gray, (2.0, 98.0))
        contrast_span = float(high - low)
        saturated_fraction = float(np.count_nonzero(gray >= 250) / gray.size)

        # Do not send an almost-flat image into OpenCV's combinatorial board
        # search. On Jetson this no-board case can otherwise take tens of
        # seconds even with CALIB_CB_FAST_CHECK.
        local_span = self.local_contrast(gray) if contrast_span < 25.0 else contrast_span
        if contrast_span < 25.0 and local_span < 12.0:
            return CheckerboardObservation(
                False,
                None,
                0.0,
                original_size,
                "low_contrast",
                contrast_span,
                saturated_fraction,
            )

        # OV9281 is monochrome and often sees very uneven visible/IR lighting.
        # Try the untouched sensor image first, then a locally normalized image.
        candidates = [gray]
        if contrast_span < 210.0 or saturated_fraction > 0.03:
            candidates.append(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray))

        found = False
        corners = None
        # Fast classic search first so a missing board cannot stall the live view.
        classic_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
        for candidate in candidates:
            found, corners = cv2.findChessboardCorners(candidate, self.spec.pattern_size, classic_flags)
            if found:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
                corners = cv2.cornerSubPix(candidate, corners, self.corner_window(corners), (-1, -1), criteria)
                break
        # The SB fallback is more tolerant, but deliberately avoids EXHAUSTIVE /
        # ACCURACY flags because those made four no-board searches look frozen.
        if precise and not found and hasattr(cv2, "findChessboardCornersSB"):
            sb_flags = cv2.CALIB_CB_NORMALIZE_IMAGE
            for candidate in candidates:
                found, corners = cv2.findChessboardCornersSB(candidate, self.spec.pattern_size, sb_flags)
                if found:
                    break
        if not found or corners is None:
            if contrast_span < 25.0 and local_span < 12.0:
                reason = "low_contrast"
            elif saturated_fraction > 0.30:
                reason = "overexposed"
            else:
                reason = "board_not_found"
            return CheckerboardObservation(
                False,
                None,
                0.0,
                original_size,
                reason,
                contrast_span,
                saturated_fraction,
            )
        if self.contains_project_apriltag(frame):
            return CheckerboardObservation(
                False,
                None,
                0.0,
                original_size,
                "apriltag_board_not_checkerboard",
                contrast_span,
                saturated_fraction,
            )
        points = corners.reshape(-1, 2).astype(np.float32) * coordinate_scale
        hull = cv2.convexHull(points)
        area = float(cv2.contourArea(hull))
        return CheckerboardObservation(
            True,
            points,
            area,
            original_size,
            "detected",
            contrast_span,
            saturated_fraction,
        )

    def refine_from_observation(
        self,
        frame: np.ndarray,
        observation: CheckerboardObservation,
    ) -> CheckerboardObservation:
        """Refine known full-image corner seeds without searching for the board again."""
        if not observation.found or observation.corners_px is None:
            return observation
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = np.ascontiguousarray(gray.astype(np.uint8, copy=False))
        corners = np.ascontiguousarray(observation.corners_px.reshape(-1, 1, 2).astype(np.float32))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        refined = cv2.cornerSubPix(gray, corners, self.corner_window(corners), (-1, -1), criteria).reshape(-1, 2)
        hull = cv2.convexHull(refined)
        return CheckerboardObservation(
            True,
            refined,
            float(cv2.contourArea(hull)),
            (gray.shape[1], gray.shape[0]),
            "detected_refined",
            observation.contrast_span,
            observation.saturated_fraction,
        )
