"""Teleop session recorder: one JSON line per event, all on the server's monotonic clock.

Row kinds (every row has "t" = seconds since the recorder started, from time.monotonic()):
    header   first line: settings, wall-clock anchor, the monotonic origin
    pose     a controller message as it arrived (raw 6 DoF + the app's own timestamp "tq", ms)
    engage   the mapping anchor taken when the clutch closed (or precision changed)
    release  the clutch opened / data went stale / home started
    tick     one control tick while engaged: hand, mapped hand, target, commanded and measured joints
    cmd      one serial write to the arm (angles exactly as sent); "src_t" = the tick that made it
    fb       one feedback reply from the arm; "t_req" = when the poll went out, "t" = when it arrived

The writer runs on its own thread behind a queue, so the 100 Hz control loop never waits on the
disk. Logging is a no-op until `start()` is called.
"""

from __future__ import annotations

import atexit
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

_active: "Recorder | None" = None


def active() -> "Recorder | None":
    return _active


def start(directory: str | Path, header: dict) -> "Recorder":
    global _active
    if _active is None:
        _active = Recorder(Path(directory), header)
        atexit.register(_active.close)
    return _active


def r(value, digits: int = 5):
    """JSON-friendly rounded copy of a number / numpy array / list."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return np.round(value, digits).tolist()
    if isinstance(value, (list, tuple)):
        return [r(v, digits) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


class Recorder:
    def __init__(self, directory: Path, header: dict):
        directory.mkdir(parents=True, exist_ok=True)
        self.t0 = time.monotonic()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = directory / f"teleop_{stamp}.jsonl"
        self._file = open(self.path, "w", buffering=1 << 16)
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._closed = threading.Event()
        self.dropped = 0
        self.rows = 0
        head = {"kind": "header", "t": 0.0, "wall_time": time.time(),
                "wall_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mono_origin": self.t0, **header}
        self._queue.put(head)
        self._thread = threading.Thread(target=self._run, name="m3-recorder", daemon=True)
        self._thread.start()

    def rel(self, t_mono: float) -> float:
        """A time.monotonic() value as seconds since the recorder started."""
        return round(t_mono - self.t0, 4)

    def log(self, kind: str, t_mono: float | None = None, **fields) -> None:
        if self._closed.is_set():
            return
        t = self.rel(time.monotonic() if t_mono is None else t_mono)
        self._queue.put({"kind": kind, "t": t, **fields})

    def _run(self) -> None:
        last_flush = time.monotonic()
        while True:
            try:
                row = self._queue.get(timeout=0.25)
            except queue.Empty:
                row = None
            if row is not None:
                try:
                    self._file.write(json.dumps(row, separators=(",", ":")) + "\n")
                    self.rows += 1
                except Exception:   # a bad value must not kill the recorder
                    self.dropped += 1
            now = time.monotonic()
            if now - last_flush > 0.5:
                self._file.flush()
                last_flush = now
            if self._closed.is_set() and self._queue.empty():
                break
        self._file.flush()
        self._file.close()

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._thread.join(timeout=2.0)
