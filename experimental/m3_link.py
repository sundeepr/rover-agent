"""Serial link to one RoArm-M3: wire format and a worker thread that owns the port.

Wire format (reverse-engineered from Waveshare's roarm_sdk 'roarm_m3' paths and the
vendored lerobot_robot_roarm_m3 follower; NOT verified against hardware by this module):

    {"T":122,"b":deg,"s":deg,"e":deg,"t":deg,"r":deg,"h":deg,"spd":..,"acc":..}   all joints
    {"T":121,"joint":6,"angle":deg,"spd":..,"acc":..}                              gripper only
    {"T":105}                                                                      ask for feedback
    -> {"T":1051,"x":mm?,"y":..,"z":..,"b":rad,"s":rad,"e":rad,"t":rad,"r":rad,"g":rad,...}
    {"T":605,"cmd":0}    stop the firmware's continuous feedback flow (else reads go stale)
    {"T":210,"cmd":1}    torque on

Why the gripper is written twice: per the vendored follower's notes, T:122 zeroes the gripper's
goal torque, so while the gripper is holding something it is re-issued with T:121 right after
each T:122.

One thread owns all serial I/O so reads and writes never interleave. Writes at 115200 baud
take ~10 ms per command, so everything here is rate-limited and "latest target wins".
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

import m3_recorder

# SDK-equivalent defaults: roarm_sdk converts speed 500 / acc 50 to these wire values.
DEFAULT_SPD_WIRE = 500 * 180 / 2048
DEFAULT_ACC_WIRE = 50 * 180 / (254 * 100)


def _fmt(value: float, resolution: str) -> float | int:
    if resolution == "int":
        return int(value)          # proven path in the vendored follower (truncation)
    if resolution == "round":
        return int(round(value))
    return round(float(value), 3)  # "float": needs the firmware to accept decimals


def encode_t122(q_deg, h_wire_deg: float, spd: float = DEFAULT_SPD_WIRE,
                acc: float = DEFAULT_ACC_WIRE, resolution: str = "float") -> bytes:
    b, s, e, t, r = (_fmt(v, resolution) for v in q_deg)
    msg = {"T": 122, "b": b, "s": s, "e": e, "t": t, "r": r,
           "h": _fmt(h_wire_deg, resolution), "spd": round(spd, 4), "acc": round(acc, 4)}
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode()


def encode_t121_gripper(h_wire_deg: float, spd: float = DEFAULT_SPD_WIRE,
                        acc: float = DEFAULT_ACC_WIRE, resolution: str = "float") -> bytes:
    msg = {"T": 121, "joint": 6, "angle": _fmt(h_wire_deg, resolution),
           "spd": round(spd, 4), "acc": round(acc, 4)}
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode()


@dataclass
class Feedback:
    q_rad: np.ndarray            # base, shoulder, elbow, wrist tilt, wrist roll (firmware convention)
    gripper_rad: float
    xyz_mm: np.ndarray | None
    t_mono: float
    extra: dict | None = None    # any other numeric fields in the reply (torB/torS/... servo effort)


def parse_feedback_line(line: bytes | str, now: float | None = None) -> Feedback | None:
    try:
        data = json.loads(line)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict) or data.get("T") != 1051:
        return None
    try:
        q = np.array([float(data[k]) for k in ("b", "s", "e", "t", "r")])
        g = float(data.get("g", 0.0))
        xyz = np.array([float(data[k]) for k in ("x", "y", "z")]) if all(k in data for k in "xyz") else None
    except (KeyError, TypeError, ValueError):
        return None
    known = {"T", "b", "s", "e", "t", "r", "g", "x", "y", "z", "tit"}
    extra = {k: v for k, v in data.items()
             if k not in known and isinstance(v, (int, float)) and not isinstance(v, bool)}
    return Feedback(q, g, xyz, time.monotonic() if now is None else now, extra or None)


@dataclass
class LinkStats:
    commands_sent: int = 0
    feedback_ok: int = 0
    feedback_missed: int = 0
    write_ms_avg: float = 0.0
    last_error: str = ""


@dataclass
class _Target:
    q_rad: np.ndarray
    gripper_wire_deg: float | None
    gripper_active: bool
    stamp: float = 0.0


class M3SerialLink:
    """Owns one serial port; sends the latest target at `send_hz`, polls feedback at `feedback_hz`.

    A T:105 reply takes about 50 ms at 115200 baud, so polling never waits for it: the request goes
    out, commands keep flowing, and the reply is picked up when it arrives. At most one request is
    outstanding; it is counted as missed after `feedback_timeout_s`."""

    def __init__(self, ser, name: str = "arm", send_hz: float = 30.0, feedback_hz: float = 15.0,
                 spd: float = DEFAULT_SPD_WIRE, acc: float = DEFAULT_ACC_WIRE,
                 resolution: str = "float", enable_torque: bool = True,
                 feedback_timeout_s: float = 0.3, gripper_wire: str = "same"):
        self.ser, self.name = ser, name
        self.send_period = 1.0 / send_hz
        self.feedback_period = 1.0 / feedback_hz if feedback_hz > 0 else float("inf")
        self.spd, self.acc, self.resolution = spd, acc, resolution
        self.enable_torque = enable_torque
        self.feedback_timeout_s = feedback_timeout_s
        # 'same': the gripper angle in T:1051 feedback ("g") is in the same convention as the
        # "h" written with T:122. 'inverted': h = 180 - g (what the SDK's angular_direct mode
        # implies). Unknown until m3_link_test.py's gripper probe has been run on the arm.
        self.gripper_wire = gripper_wire
        self.stats = LinkStats()
        self._lock = threading.Lock()
        self._target: _Target | None = None
        self._sent_stamp = -1.0
        self._feedback: Feedback | None = None
        self._last_cmd: tuple[list[float], float, float] | None = None
        self._h_hold = 0.0            # last known gripper wire angle (deg), used when not commanded
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._rx = bytearray()
        self._fb_requested: float | None = None   # time of the unanswered T:105

    # ---- public -----------------------------------------------------------------
    def start(self) -> None:
        self._write(b'{"T":605,"cmd":0}\n')
        time.sleep(0.1)
        try:
            self.ser.reset_input_buffer()
        except Exception:
            pass
        if self.enable_torque:
            self._write(b'{"T":210,"cmd":1}\n')
        self._thread = threading.Thread(target=self._run, name=f"m3-link-{self.name}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def set_target(self, q_rad_fw, gripper_wire_deg: float | None = None,
                   gripper_active: bool = False) -> None:
        with self._lock:
            self._target = _Target(np.asarray(q_rad_fw, float).copy(), gripper_wire_deg,
                                   gripper_active, time.monotonic())

    def feedback(self) -> Feedback | None:
        with self._lock:
            return self._feedback

    def last_command(self) -> tuple[list[float], float, float] | None:
        """(5 joint degrees, gripper wire degrees, monotonic time) last written to the arm."""
        with self._lock:
            return self._last_cmd

    # ---- thread -------------------------------------------------------------------
    def _write(self, payload: bytes) -> bool:
        t0 = time.perf_counter()
        try:
            self.ser.write(payload)
            dt = (time.perf_counter() - t0) * 1000.0
            self.stats.write_ms_avg += 0.1 * (dt - self.stats.write_ms_avg)
            return True
        except Exception as error:  # serial removed, etc.
            self.stats.last_error = f"write: {error}"
            return False

    def _request_feedback(self) -> None:
        if self._write(b'{"T":105}\n'):
            self._fb_requested = time.monotonic()

    def _read_feedback(self) -> None:
        """Take in whatever has arrived. Never blocks."""
        try:
            waiting = self.ser.in_waiting
            chunk = self.ser.read(waiting) if waiting else b""
        except Exception as error:
            self.stats.last_error = f"read: {error}"
            return
        if chunk:
            self._rx += chunk
            while b"\n" in self._rx:
                line, _, rest = bytes(self._rx).partition(b"\n")
                self._rx = bytearray(rest)
                fb = parse_feedback_line(line.strip())
                if fb is not None:
                    self._accept_feedback(fb)
        if len(self._rx) > 8192:
            self._rx.clear()

    def _accept_feedback(self, fb: Feedback) -> None:
        t_req, self._fb_requested = self._fb_requested, None
        with self._lock:
            self._feedback = fb
            g_deg = math.degrees(fb.gripper_rad)
            self._h_hold = 180.0 - g_deg if self.gripper_wire == "inverted" else g_deg
        self.stats.feedback_ok += 1
        rec = m3_recorder.active()
        if rec is not None:
            rec.log("fb", t_mono=fb.t_mono, arm=self.name,
                    t_req=None if t_req is None else rec.rel(t_req),
                    q=m3_recorder.r(fb.q_rad), g=m3_recorder.r(fb.gripper_rad),
                    xyz_mm=m3_recorder.r(fb.xyz_mm, 2), extra=fb.extra)

    def _run(self) -> None:
        next_send = next_fb = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now >= next_send:
                next_send = max(next_send + self.send_period, now - self.send_period)
                with self._lock:
                    target = self._target
                    fresh = target is not None and target.stamp != self._sent_stamp
                    h = self._h_hold
                if target is not None and fresh:
                    q_deg = np.degrees(target.q_rad)
                    if target.gripper_wire_deg is not None:
                        h = target.gripper_wire_deg
                    t_w = time.monotonic()
                    if self._write(encode_t122(q_deg, h, self.spd, self.acc, self.resolution)):
                        self.stats.commands_sent += 1
                        self._sent_stamp = target.stamp
                        with self._lock:
                            self._last_cmd = ([float(v) for v in q_deg], float(h), t_w)
                        rec = m3_recorder.active()
                        if rec is not None:
                            rec.log("cmd", t_mono=t_w, arm=self.name, type="T122",
                                    src_t=rec.rel(target.stamp), q_deg=m3_recorder.r(q_deg, 3),
                                    h=m3_recorder.r(h, 2), spd=self.spd, acc=self.acc,
                                    write_ms=m3_recorder.r(self.stats.write_ms_avg, 2))
                        if target.gripper_active and target.gripper_wire_deg is not None:
                            self._write(encode_t121_gripper(h, self.spd, self.acc, self.resolution))
                            if rec is not None:
                                rec.log("cmd", arm=self.name, type="T121", src_t=rec.rel(target.stamp),
                                        h=m3_recorder.r(h, 2))
            self._read_feedback()
            if self._fb_requested is not None and now - self._fb_requested > self.feedback_timeout_s:
                self._fb_requested = None
                self.stats.feedback_missed += 1
            if self._fb_requested is None and now >= next_fb and self.feedback_period != float("inf"):
                next_fb = max(next_fb + self.feedback_period, now)
                self._request_feedback()
            time.sleep(0.001)
