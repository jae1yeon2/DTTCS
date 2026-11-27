from __future__ import annotations

import math
import threading
from collections import defaultdict, deque
from contextlib import contextmanager
from statistics import mean, median
from time import perf_counter

import numpy as np


class StageProfiler:
    """Small bounded profiler suitable for the live status API.

    Samples stay in memory only. A long benchmark can request a larger window,
    while the service uses a bounded rolling window to avoid unbounded growth.
    """

    def __init__(self, max_samples: int = 1000, warmup_samples: int = 50):
        self.max_samples = max(1, int(max_samples))
        self.warmup_samples = max(0, int(warmup_samples))
        self._samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=self.max_samples + self.warmup_samples))
        self._lock = threading.Lock()

    def add_ms(self, stage: str, elapsed_ms: float) -> None:
        if math.isfinite(elapsed_ms) and elapsed_ms >= 0:
            with self._lock:
                self._samples[str(stage)].append(float(elapsed_ms))

    @contextmanager
    def measure(self, stage: str):
        started = perf_counter()
        try:
            yield
        finally:
            self.add_ms(stage, (perf_counter() - started) * 1000.0)

    def summary(self) -> dict[str, dict]:
        with self._lock:
            snapshot = {key: list(values) for key, values in self._samples.items()}
        result = {}
        for stage, raw in snapshot.items():
            values = raw[self.warmup_samples :] if len(raw) > self.warmup_samples else []
            if not values:
                result[stage] = {"count": 0, "warming_up": len(raw), "warmup_target": self.warmup_samples}
                continue
            array = np.asarray(values, dtype=np.float64)
            result[stage] = {
                "count": len(values),
                "mean_ms": round(mean(values), 4),
                "median_ms": round(median(values), 4),
                "p95_ms": round(float(np.percentile(array, 95)), 4),
                "p99_ms": round(float(np.percentile(array, 99)), 4),
                "min_ms": round(float(array.min()), 4),
                "max_ms": round(float(array.max()), 4),
            }
        return result

    def raw_snapshot(self, *, include_warmup: bool = False) -> dict[str, list[float]]:
        """Return a detached copy suitable for an experiment artifact.

        The live profiler stays bounded.  Persisting is deliberately performed
        by the recording/session owner so the tracking loop never does file I/O.
        """
        with self._lock:
            snapshot = {key: list(values) for key, values in self._samples.items()}
        if include_warmup:
            return snapshot
        return {
            key: values[self.warmup_samples :] if len(values) > self.warmup_samples else []
            for key, values in snapshot.items()
        }

    def export(self) -> dict:
        return {
            "warmup_samples": self.warmup_samples,
            "max_samples": self.max_samples,
            "summary": self.summary(),
            "samples_ms": self.raw_snapshot(),
        }

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
