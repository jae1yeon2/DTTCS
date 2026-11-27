"""Bounded background cold-start search; never publishes a stale pose."""
from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .checkerboard import CheckerboardDetector, CheckerboardObservation, CheckerboardSpec


@dataclass
class AcquisitionResult:
    observation: CheckerboardObservation
    gray: np.ndarray
    submitted_s: float
    elapsed_ms: float
    stage: str
    point_indices: np.ndarray | None = None


def search_board(gray: np.ndarray, spec: CheckerboardSpec, include_full_fallback: bool = True) -> tuple[CheckerboardObservation, str]:
    detector = CheckerboardDetector(spec)
    height, width = gray.shape
    thumb_width = min(640, width)
    thumb = cv2.resize(gray, (thumb_width, max(1, round(height*thumb_width/width))), interpolation=cv2.INTER_AREA)
    # Start with geometric localization, not a full-frame checkerboard call. In the
    # latest recording the bright window makes a negative 640 classic call
    # cost 200-440 ms and a negative 384 SB call up to 1.8 seconds. The target
    # grid is a compact corner-dense region, so search it before any global
    # fallback. No display or carrier boundary is required.
    last = CheckerboardObservation(False, None, 0.0, (width, height), "board_not_found")

    # Checker-like corner/edge clusters yield native-pixel ROIs.
    # SB is allowed only inside a region with enough corner structure for the
    # requested grid; this keeps the no-board path strictly bounded.
    scale = width / thumb_width
    proposals: list[tuple[float, tuple[int, int, int, int], int]] = []

    def add_proposal(x: int, y: int, w: int, h: int, source_bias: float = 0.0) -> None:
        area = w * h
        fraction = area / float(thumb.size)
        if not (18 <= w and 10 <= h and 0.45 < w / max(1, h) < 6.0 and 0.0008 < fraction < 0.28):
            return
        pad = max(6, round(min(w, h) * 0.22))
        tx0, ty0 = max(0, x - pad), max(0, y - pad)
        tx1, ty1 = min(thumb.shape[1], x + w + pad), min(thumb.shape[0], y + h + pad)
        roi = thumb[ty0:ty1, tx0:tx1]
        corners = cv2.goodFeaturesToTrack(roi, maxCorners=64, qualityLevel=0.025, minDistance=3, blockSize=3)
        corner_count = 0 if corners is None else len(corners)
        # The 8x3 inner grid has 24 junctions. Perspective/blur may hide some,
        # but a plain lamp or window border must not enter the costly SB path.
        if corner_count < max(6, (spec.columns_inner_corners + spec.rows_inner_corners) // 2):
            return
        bbox = (
            max(0, int(tx0 * scale)),
            max(0, int(ty0 * scale)),
            min(width, int(np.ceil(tx1 * scale))),
            min(height, int(np.ceil(ty1 * scale))),
        )
        if any(abs(bbox[0] - old[1][0]) + abs(bbox[1] - old[1][1]) + abs(bbox[2] - old[1][2]) < 32 for old in proposals):
            return
        score = corner_count * 100000.0 + source_bias + area
        proposals.append((score, bbox, corner_count))

    # High-luminance connected components are only generic ROI proposals. The
    # corner-density gate prevents a plain lamp/window from entering SB.
    for threshold in (180, 225):
        mask = cv2.inRange(thumb, threshold, 255)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            add_proposal(*cv2.boundingRect(contour), source_bias=2000.0)

    # A displayed board can be dark, dim, or have no bright screen margin.
    # Merge its dense vertical/horizontal grid edges into a compact ROI.
    normalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(thumb)
    edges = cv2.Canny(normalized, 35, 110)
    merged = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 7)), iterations=2)
    merged = cv2.dilate(merged, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=1)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        add_proposal(*cv2.boundingRect(contour), source_bias=1000.0)

    # Geometry-only proposal: connect dense Shi-Tomasi junction clouds. This
    # works when the target has no bright outer screen and is also the useful
    # precursor for a future LED-constellation detector.
    junctions = cv2.goodFeaturesToTrack(thumb, maxCorners=320, qualityLevel=0.018, minDistance=2, blockSize=3)
    if junctions is not None:
        junction_mask = np.zeros_like(thumb)
        for px, py in junctions.reshape(-1, 2).astype(int):
            junction_mask[max(0, py-1):py+2, max(0, px-1):px+2] = 255
        junction_mask = cv2.dilate(junction_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 11)), iterations=1)
        junction_mask = cv2.morphologyEx(junction_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 7)), iterations=2)
        contours, _ = cv2.findContours(junction_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            add_proposal(*cv2.boundingRect(contour), source_bias=3000.0)

    for _, (x0, y0, x1, y1), corner_count in sorted(proposals, reverse=True)[:3]:
        crop = gray[y0:y1,x0:x1]
        observation = detector.detect(crop, precise=False, max_width=480)
        if not observation.found and corner_count >= 12:
            observation = detector.detect(crop, precise=True, max_width=480)
        if observation.found:
            full = CheckerboardObservation(True,observation.corners_px+[x0,y0],observation.area_px,(width,height),'acquired',observation.contrast_span,observation.saturated_fraction)
            return detector.refine_from_observation(gray, full), "texture-roi-sb"

    # A cheap global classic scan catches easy views not isolated by proposals.
    # Never run whole-frame SB here: the latest real images measured 0.88-1.78
    # seconds on its negative/tilted cases.
    last = detector.detect(gray, precise=False, max_width=384)
    if last.found:
        return detector.refine_from_observation(gray, last), "full-384-classic"
    # Periodic 640 classic is the final distant-board fallback.
    if include_full_fallback and width > 384:
        last = detector.detect(gray, precise=False, max_width=640)
        if last.found:
            return detector.refine_from_observation(gray, last), "full-640-classic"
    return last, "bounded-no-board"


class BoardAcquisition:
    def __init__(self, spec: CheckerboardSpec, workers: int = 4, retry_s: float = .15, stationary_retry_s: float = 2.0, scene_change_threshold: float = 1.2, history_frames: int = 128, history_width: int = 640):
        self.spec = spec
        self.retry_s = retry_s
        self.stationary_retry_s = max(self.retry_s, float(stationary_retry_s))
        self.scene_change_threshold = float(scene_change_threshold)
        self._worker_count = max(1, min(4, workers))
        self._pool = ThreadPoolExecutor(max_workers=self._worker_count,thread_name_prefix='board-acquire')
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(4)
        self._jobs = {}
        self._next = {}
        self._last_completed: dict[str, dict] = {}
        self._attempts: dict[str, int] = {}
        self._signatures: dict[str, np.ndarray] = {}
        self._last_submit: dict[str, float] = {}
        self._stationary_skips: dict[str, int] = {}
        self._history_frames = max(16, int(history_frames))
        self._history_width = max(320, int(history_width))
        self._history: dict[str, deque] = {}
        self._latest_full: dict[str, tuple[float, np.ndarray]] = {}

    @staticmethod
    def _scene_signature(gray: np.ndarray) -> np.ndarray:
        return cv2.resize(gray, (64, 40), interpolation=cv2.INTER_AREA)

    def _scene_changed(self, camera_id: str, signature: np.ndarray) -> tuple[bool, float]:
        previous = self._signatures.get(camera_id)
        if previous is None:
            return True, 255.0
        current_float = signature.astype(np.float32)
        previous_float = previous.astype(np.float32)
        current_float = (current_float - current_float.mean()) / (current_float.std() + 1.0)
        previous_float = (previous_float - previous_float.mean()) / (previous_float.std() + 1.0)
        # Remove whole-frame exposure flicker; a board entering the frame still
        # changes the strongest local 5% of normalized thumbnail pixels.
        difference = np.abs(current_float - previous_float).reshape(-1)
        count = max(8, difference.size // 20)
        top_mean = float(np.partition(difference, -count)[-count:].mean())
        return top_mean >= self.scene_change_threshold, top_mean

    @staticmethod
    def _track_step(previous: np.ndarray, current: np.ndarray, points: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        previous_points = points.reshape(-1, 1, 2).astype(np.float32, copy=False)
        forward, forward_status, forward_error = cv2.calcOpticalFlowPyrLK(
            previous, current, previous_points, None,
            winSize=(15, 15), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        )
        if forward is None or forward_status is None:
            return None, None
        backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            current, previous, forward, None,
            winSize=(15, 15), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        )
        if backward is None or backward_status is None:
            return None, None
        forward_flat = forward.reshape(-1, 2)
        valid = forward_status.reshape(-1).astype(bool) & backward_status.reshape(-1).astype(bool)
        if forward_error is not None:
            valid &= forward_error.reshape(-1) <= 35.0
        valid &= np.linalg.norm(previous_points.reshape(-1, 2) - backward.reshape(-1, 2), axis=1) <= 2.0
        valid_indices = np.flatnonzero(valid)
        if len(valid_indices) >= 4:
            _, inliers = cv2.findHomography(
                previous_points.reshape(-1, 2)[valid_indices],
                forward_flat[valid_indices],
                cv2.RANSAC,
                4.0,
            )
            if inliers is not None:
                keep = np.zeros_like(valid)
                keep[valid_indices[inliers.reshape(-1).astype(bool)]] = True
                valid = keep
        if np.count_nonzero(valid) < 8:
            return None, None
        return forward_flat[valid].astype(np.float32), indices[valid]

    def _catch_up(self, camera_id: str, observation: CheckerboardObservation, gray: np.ndarray, submitted_s: float) -> tuple[CheckerboardObservation, np.ndarray, float, np.ndarray | None]:
        full_height, full_width = gray.shape
        scale = min(1.0, self._history_width / float(full_width))
        size = (max(1, round(full_width * scale)), max(1, round(full_height * scale)))
        previous = cv2.resize(gray, size, interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
        points = observation.corners_px.astype(np.float32) * scale
        indices = np.arange(len(points), dtype=np.int32)
        last_stamp = submitted_s
        latest_full = gray
        caught_any = False

        # Detection may take many source frames. Catch up in the worker and
        # take another snapshot if frames arrived during the first pass.
        for _ in range(3):
            with self._lock:
                steps = [(stamp, image) for stamp, image in self._history.get(camera_id, ()) if stamp > last_stamp]
                latest = self._latest_full.get(camera_id)
            if not steps:
                break
            for stamp, current in steps:
                tracked, tracked_indices = self._track_step(previous, current, points, indices)
                if tracked is None or tracked_indices is None:
                    failed = CheckerboardObservation(False, None, 0.0, (full_width, full_height), "acquisition_catchup_failed")
                    return failed, gray, submitted_s, None
                previous, points, indices, last_stamp = current, tracked, tracked_indices, stamp
                caught_any = True
            if latest is not None and abs(latest[0] - last_stamp) < 1e-6:
                latest_full = latest[1]

        if not caught_any:
            return observation, gray, submitted_s, indices
        full_points = points / scale
        hull = cv2.convexHull(full_points)
        refreshed = CheckerboardObservation(
            True,
            full_points,
            float(cv2.contourArea(hull)),
            (full_width, full_height),
            "async_lk_catchup",
            observation.contrast_span,
            observation.saturated_fraction,
        )
        return refreshed, latest_full, last_stamp, indices

    def _search(self, camera_id: str, gray: np.ndarray, submitted_s: float, include_full_fallback: bool, roi_bbox: tuple[int, int, int, int] | None = None) -> AcquisitionResult:
        started = time.perf_counter()
        if roi_bbox is None:
            observation, stage = search_board(gray, self.spec, include_full_fallback=include_full_fallback)
        else:
            x0, y0, x1, y1 = roi_bbox
            crop = gray[y0:y1, x0:x1]
            detector = CheckerboardDetector(self.spec)
            observation = detector.detect(crop, precise=False, max_width=480)
            if not observation.found:
                observation = detector.detect(crop, precise=True, max_width=480)
            if observation.found and observation.corners_px is not None:
                full = CheckerboardObservation(
                    True,
                    observation.corners_px + np.asarray([x0, y0], dtype=np.float32),
                    observation.area_px,
                    (gray.shape[1], gray.shape[0]),
                    "acquired_roi",
                    observation.contrast_span,
                    observation.saturated_fraction,
                )
                observation = detector.refine_from_observation(gray, full)
            stage = "recovery-roi-background"
        indices = None
        if observation.found and observation.corners_px is not None:
            observation, gray, submitted_s, indices = self._catch_up(camera_id, observation, gray, submitted_s)
            if observation.found and observation.reason == "async_lk_catchup":
                stage = "async-detect-lk-catchup"
        return AcquisitionResult(observation,gray,submitted_s,(time.perf_counter()-started)*1000,stage,indices)

    def poll(self, camera_id: str, gray: np.ndarray, roi_bbox: tuple[int, int, int, int] | None = None) -> AcquisitionResult | None:
        now = time.monotonic()
        scale = min(1.0, self._history_width / float(gray.shape[1]))
        history_gray = cv2.resize(
            gray,
            (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        ) if scale < 1.0 else gray
        with self._lock:
            history = self._history.setdefault(camera_id, deque(maxlen=self._history_frames))
            history.append((now, history_gray))
            self._latest_full[camera_id] = (now, gray)
            future = self._jobs.get(camera_id)
            if future is not None:
                if not future.done():
                    return None
                del self._jobs[camera_id]
                self._next[camera_id] = time.monotonic()+self.retry_s
                result = future.result()
                self._last_completed[camera_id] = {
                    "elapsed_ms": round(result.elapsed_ms, 1),
                    "stage": result.stage,
                    "found": result.observation.found,
                    "reason": result.observation.reason,
                    "completed_s": time.monotonic(),
                }
                return result
            if now < self._next.get(camera_id,0) or not self._slots.acquire(blocking=False):
                return None
            signature = self._scene_signature(gray)
            changed, change_score = self._scene_changed(camera_id, signature)
            if not changed and now - self._last_submit.get(camera_id, 0.0) < self.stationary_retry_s:
                self._stationary_skips[camera_id] = self._stationary_skips.get(camera_id, 0) + 1
                self._slots.release()
                return None
            try:
                # Published frames are immutable; retain at most one per camera.
                attempt = self._attempts.get(camera_id, 0) + 1
                self._attempts[camera_id] = attempt
                # Texture ROI + compact SB runs frequently. The slower native
                # low-contrast fallback runs immediately, then once per eight
                # attempts so a missing board does not monopolize all cores.
                include_full_fallback = attempt % 8 == 0
                future = self._pool.submit(self._search, camera_id, gray, now, include_full_fallback, roi_bbox)
                future._acquisition_submitted_s = now
                future._acquisition_scene_change = round(change_score, 2)
                self._jobs[camera_id] = future
                self._signatures[camera_id] = signature
                self._last_submit[camera_id] = now
                future.add_done_callback(lambda _f: self._slots.release())
            except Exception:
                self._slots.release()
                raise
            return None

    def reset(self, camera_id: str | None = None) -> None:
        with self._lock:
            if camera_id is None:
                self._next.clear()
                self._attempts.clear()
                self._signatures.clear()
                self._last_submit.clear()
                self._stationary_skips.clear()
                self._history.clear()
                self._latest_full.clear()
            ids = list(self._jobs) if camera_id is None else [camera_id]
            for key in ids:
                future = self._jobs.pop(key,None)
                if future: future.cancel()
                self._next.pop(key,None)
                self._attempts.pop(key,None)
                self._signatures.pop(key,None)
                self._last_submit.pop(key,None)
                self._stationary_skips.pop(key,None)
                self._history.pop(key,None)
                self._latest_full.pop(key,None)

    def close(self) -> None:
        self._pool.shutdown(wait=False,cancel_futures=True)

    def status(self) -> dict:
        now = time.monotonic()
        with self._lock:
            pending = {
                camera_id: {
                    "done": future.done(),
                    "age_ms": round((now - getattr(future, "_acquisition_submitted_s", now)) * 1000.0, 1),
                    "scene_change_score": getattr(future, "_acquisition_scene_change", None),
                }
                for camera_id, future in self._jobs.items()
            }
            completed = {
                camera_id: {
                    **item,
                    "completed_age_ms": round((now - item["completed_s"]) * 1000.0, 1),
                }
                for camera_id, item in self._last_completed.items()
            }
            attempts = dict(self._attempts)
            stationary_skips = dict(self._stationary_skips)
        return {"workers": self._worker_count, "pending": pending, "last_completed": completed, "attempts": attempts, "stationary_skips": stationary_skips, "stationary_retry_s": self.stationary_retry_s, "scene_change_threshold": self.scene_change_threshold, "catchup_history_frames": self._history_frames, "catchup_history_width": self._history_width}
