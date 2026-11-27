"""Best-effort, non-blocking display feed for one-shot flight visualization.

This feed is never an input to the flight controller or its safety decisions.
The authoritative CSV and safety trace are still persisted by the flight CLI.
"""
from __future__ import annotations

import json
import queue
import threading
from pathlib import Path


class FlightLiveFeed:
    def __init__(self, path: Path, *, capacity: int = 1024):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=False)
        self._pending: queue.Queue[dict | None] = queue.Queue(maxsize=capacity)
        self.dropped = 0
        self.error: str | None = None
        self._thread = threading.Thread(target=self._write, name="flight-display-feed", daemon=True)
        self._thread.start()

    def publish(self, event: dict) -> None:
        try:
            self._pending.put_nowait(event)
        except queue.Full:
            self.dropped += 1

    def _write(self) -> None:
        try:
            with self.path.open("a", encoding="utf-8", buffering=1) as handle:
                while True:
                    event = self._pending.get()
                    if event is None:
                        break
                    handle.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")
        except (OSError, TypeError, ValueError) as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        # Drain only a bounded queue. This display artifact cannot delay LAND/STOP.
        try:
            self._pending.put_nowait(None)
        except queue.Full:
            self.dropped += 1
        self._thread.join(timeout=0.5)
