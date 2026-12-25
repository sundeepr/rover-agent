"""One RoArm-M3 as the socket server sees it: serial link + VR controller + control thread.

The thread runs the controller at `control_hz` (default 100) and hands the latest joint
target to the link, which sends it at its own, slower, rate. Everything touching the
serial port happens in the link's thread.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import numpy as np

from m3_kinematics import HOME_Q_RAD
from m3_link import DEFAULT_ACC_WIRE, DEFAULT_SPD_WIRE, M3SerialLink
from m3_teleop import M3ArmTeleop, M3TeleopConfig


# The firmware's x/y/z vs the model's tool point, fitted from two real poses (residual 0.03 mm;
# see m3_link_test.py --pose-fit): firmware z is measured from the shoulder axis (123.1 mm above
# the model origin) and its point lies (0, 43.4, 6.3) mm from the model's tool point, expressed in
# the tool frame. Joint signs and zeros needed no correction.
FW_ORIGIN_OFFSET_M = np.array([0.0, 0.0, -0.12225])
FW_TOOL_OFFSET_M = np.array([0.0, 0.0434, 0.0071])


@dataclass
class M3ArmOptions:
    control_hz: float = 100.0
    send_hz: float = 30.0
    feedback_hz: float = 15.0
    spd: float = DEFAULT_SPD_WIRE
    acc: float = DEFAULT_ACC_WIRE
    resolution: str = "float"          # "float" | "round" | "int"
    gripper_wire: str = "same"         # "same" | "inverted"; see m3_link.M3SerialLink
    startup_feedback_timeout_s: float = 3.0
    resync_after_idle_s: float = 0.5   # adopt real joint angles only after the arm settled
    home_on_start: bool = False        # move to the home pose as soon as the arm is connected
    home_on_start_s: float = 5.0       # slower than the headset's home: the arm may start anywhere


class M3Arm:
    def __init__(self, name: str, ser, teleop_cfg: M3TeleopConfig | None = None,
                 opts: M3ArmOptions | None = None):
        self.name = name
        self.opts = opts or M3ArmOptions()
        self.teleop_cfg = teleop_cfg or M3TeleopConfig()
        self.link = M3SerialLink(
            ser, name=name, send_hz=self.opts.send_hz, feedback_hz=self.opts.feedback_hz,
            spd=self.opts.spd, acc=self.opts.acc, resolution=self.opts.resolution,
            gripper_wire=self.opts.gripper_wire)
        self.teleop: M3ArmTeleop | None = None
        self.home_xyz_mm = np.zeros(3)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._last_change = 0.0
        self._last_fb_stamp = 0.0
        self.last_error = ""

    # ---- lifecycle ----------------------------------------------------------------
    def start(self) -> None:
        self.link.start()
        deadline = time.monotonic() + self.opts.startup_feedback_timeout_s
        fb = None
        while fb is None and time.monotonic() < deadline:
            fb = self.link.feedback()
            time.sleep(0.05)
        if fb is None:
            self.link.stop()
            raise RuntimeError(f"{self.name}: no T:1051 feedback within "
                               f"{self.opts.startup_feedback_timeout_s}s; is this an M3 on this port?")
        self.teleop = M3ArmTeleop(cfg=self.teleop_cfg, q_init_fw=fb.q_rad)
        self.teleop.name = self.name
        model_xyz, _ = self.teleop.tool_pose()
        self.home_xyz_mm = fb.xyz_mm.copy() if fb.xyz_mm is not None else self._fw_from_model(self.teleop.q) * 1000.0
        self._last_fb_stamp = fb.t_mono
        if self.opts.home_on_start:
            print(f"[m3] {self.name}: MOVING to the home pose over {self.opts.home_on_start_s:g} s")
            self.teleop.request_home(duration_s=self.opts.home_on_start_s)
        self._thread = threading.Thread(target=self._run, name=f"m3-arm-{self.name}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.link.stop()

    # ---- firmware x/y/z <-> model tool point ----------------------------------------------
    def _fw_from_model(self, q_sim: np.ndarray) -> np.ndarray:
        """Firmware-style x/y/z (m) for a model pose: its z origin sits at the shoulder axis and its
        point is FW_TOOL_OFFSET_M along the tool from the model's tool point."""
        p, rot = self.teleop.kin.fk_matrix(q_sim)
        return p + rot @ FW_TOOL_OFFSET_M + FW_ORIGIN_OFFSET_M

    def _model_goal_from_fw(self, xyz_fw_mm) -> np.ndarray:
        """Model tool-point goal that puts the firmware's point at `xyz_fw_mm`. Uses the current
        tool orientation for the (small) tool-frame offset."""
        _, rot = self.teleop.kin.fk_matrix(self.teleop.q)
        return np.asarray(xyz_fw_mm, float) / 1000.0 - FW_ORIGIN_OFFSET_M - rot @ FW_TOOL_OFFSET_M

    # ---- inputs (from the asyncio thread) --------------------------------------------
    def on_quest_pose(self, msg: dict) -> None:
        if self.teleop is not None:
            self.teleop.on_message(msg)

    def set_cup_rate(self, rate: float) -> None:
        if self.teleop is not None:
            self.teleop.set_cup_rate(rate)

    def set_xyz_goal_mm(self, xyz_fw_mm) -> None:
        """Legacy delta path: a position goal in the firmware's x/y/z frame (mm)."""
        if self.teleop is not None:
            self.teleop.set_position_goal(self._model_goal_from_fw(xyz_fw_mm))

    def request_home(self) -> None:
        if self.teleop is not None:
            self.teleop.request_home()

    def set_gripper_closed(self, closed: bool) -> None:
        if self.teleop is not None:
            self.teleop.grip_button(closed)

    def set_joint_goal_deg(self, q_deg, gripper_deg: float | None = None,
                           max_speed_deg_s: float | None = None) -> str:
        if self.teleop is None:
            return "arm not ready"
        return self.teleop.set_joint_goal(np.radians(np.asarray(q_deg, float)), gripper_deg,
                                          None if max_speed_deg_s is None else math.radians(max_speed_deg_s))

    @staticmethod
    def telemetry(fb) -> dict | None:
        """What stock firmware sends besides positions. `load_pct` is the servo's drive effort
        (signed, percent of maximum), not a current or temperature: the firmware sends neither.
        The shoulder value is the driving servo minus the driven one, and stock firmware does not
        re-read the driven servo while running, so treat it as approximate."""
        extra = None if fb is None else fb.extra
        if not extra:
            return None
        joints = (("base", "B"), ("shoulder", "S"), ("elbow", "E"),
                  ("wrist_tilt", "T"), ("wrist_roll", "R"), ("gripper", "G"))
        volts = extra.get("v")
        return {
            "load_pct": {n: extra[f"t{k}"] / 10.0 for n, k in joints if f"t{k}" in extra},
            "torque_on": {n: bool(extra[f"torswitch{k}"]) for n, k in joints if f"torswitch{k}" in extra},
            "supply_v": None if volts is None else volts / 100.0,
        }

    def joint_snapshot(self) -> dict:
        """Last commanded (action) and last measured (observation) joints, degrees, 6 values each:
        base, shoulder, elbow, wrist tilt, wrist roll, gripper. Times are time.monotonic()."""
        cmd, fb = self.link.last_command(), self.link.feedback()
        return {
            "action_deg": None if cmd is None else [round(v, 3) for v in cmd[0] + [cmd[1]]],
            "action_t": None if cmd is None else cmd[2],
            "obs_deg": None if fb is None else
                [round(float(v), 3) for v in np.degrees(np.append(fb.q_rad, fb.gripper_rad))],
            "obs_t": None if fb is None else fb.t_mono,
            "telemetry": self.telemetry(fb),  # from the same reply as obs_deg
            "engaged": bool(self.teleop and self.teleop._engaged),
        }

    @property
    def edge_debug(self) -> dict:
        return dict(self.teleop.edge_debug) if self.teleop else {}

    @property
    def at_edge(self) -> bool:
        return bool(self.teleop and self.teleop.at_edge)

    def status(self) -> dict:
        fb = self.link.feedback()
        return {
            "sent": self.link.stats.commands_sent,
            "fb_ok": self.link.stats.feedback_ok,
            "fb_missed": self.link.stats.feedback_missed,
            "write_ms": round(self.link.stats.write_ms_avg, 1),
            "fb_age_s": None if fb is None else round(time.monotonic() - fb.t_mono, 2),
            "engaged": bool(self.teleop and self.teleop._engaged),
            "edge": bool(self.teleop and self.teleop.at_edge),
            "last_error": self.link.stats.last_error or self.last_error,
        }

    # ---- control thread -------------------------------------------------------------
    def _run(self) -> None:
        period = 1.0 / self.opts.control_hz
        last = time.monotonic()
        next_tick = last
        while not self._stop.is_set():
            now = time.monotonic()
            if now < next_tick:
                time.sleep(min(next_tick - now, 0.002))
                continue
            next_tick = max(next_tick + period, now - period)
            dt = min(now - last, 0.05)
            last = now
            try:
                fb_now = self.link.feedback()
                if fb_now is not None:
                    self.teleop.set_measured(fb_now.q_rad, fb_now.t_mono)
                out = self.teleop.tick(now, dt)
                if out.changed:
                    self.link.set_target(out.q_fw_rad, out.gripper_wire_deg, out.gripper_active)
                    self._last_change = now
                elif now - self._last_change > self.opts.resync_after_idle_s:
                    fb = self.link.feedback()
                    if fb is not None and fb.t_mono != self._last_fb_stamp:
                        self._last_fb_stamp = fb.t_mono
                        self.teleop.sync_from_feedback(fb.q_rad)
            except Exception as error:   # never let the control thread die silently
                self.last_error = f"control: {error!r}"
                time.sleep(0.05)
