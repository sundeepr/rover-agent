"""Quest controller pose -> RoArm-M3 joint targets (pure logic, no I/O).

Adapted from the control flow of vr-teleop-kit (Apache-2.0,
https://github.com/Dream-Machines-Robotics/vr-teleop-kit, see third_party/vr_teleop_kit/NOTICE.md):
clutch-relative mapping with a reach limit, a per-engage yaw correction from the headset,
a precision modifier, a staleness guard, and a go-home ramp. The mapping math itself is the
vendored, unmodified `ClutchPoseMapper`.

Message (one per Quest frame, per hand), JSON from the Quest app:

    {"type":"quest_pose","arm":"right","seq":12,"time_ms":123456,
     "engaged":true,            # clutch held (the app decides which button this is)
     "precision":false,         # fine-motion modifier
     "pos":[x,y,z],             # controller position, Quest/OpenXR LOCAL space, metres
     "quat":[x,y,z,w],          # controller orientation (OpenXR order)
     "viewer_quat":[x,y,z,w],   # headset orientation; only its yaw is used
     "gripper":0.0,             # 0 open .. 1 closed, only applied while engaged
     "home":false}              # rising edge starts the go-home ramp

Coordinate convention: Quest world is y-up, -z forward (same as WebXR). `r_calib` rotates
Quest world vectors into the arm base frame; the default assumes the operator faces the
front of the arm (arm +x forward, +y left, +z up).

UNVERIFIED AGAINST HARDWARE. Everything here runs offline against the kinematic model only.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from third_party.vr_teleop_kit.pose_mapping import (  # noqa: E402
    ClutchPoseMapper, quat_conj, quat_mul, quat_to_rotvec, rotvec_to_quat)

import m3_recorder  # noqa: E402
from m3_kinematics import HOME_Q_RAD, IkConfig, M3Kinematics, N_JOINTS  # noqa: E402

# Quest world (x right, y up, z back) -> arm base (x forward, y left, z up).
DEFAULT_R_CALIB = [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def yaw_from_quat_xyzw(q) -> float:
    """Yaw about world-up (+y) from an (x, y, z, w) quaternion."""
    x, y, z, w = (float(v) for v in q)
    return math.atan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (y * y + z * z))


def r4(v: float) -> float:
    return round(float(v), 4)


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@dataclass
class M3TeleopConfig:
    r_calib: list = field(default_factory=lambda: [row[:] for row in DEFAULT_R_CALIB])
    home_q_rad: list | None = None      # go-home pose; None = HOME_Q_RAD (made for an upright arm)
    scale: float = 1.5
    scale_rotation: float = 1.5
    precision_factor: float = 0.3
    use_orientation: bool = True
    # Learning stages, each unlocking more of the controller:
    #   1  position only, slow (stage_scale1), wrist held fixed
    #   2  position only, full speed, wrist held fixed
    #   3  + wrist pitch follows your hand's pitch (roll stays held)
    #   4  + wrist roll follows your hand's roll about the tool axis
    #   5  full orientation tracking (everything the hand does, incl. unreachable parts)
    stage: int = 4
    # "At the edge of the workspace": the target is out of reach (position error that the arm
    # is not closing) for edge_on_ticks in a row; cleared after edge_off_ticks of normal motion.
    edge_err_m: float = 0.010
    edge_stall_rad: float = 0.0015     # joint motion per 10 ms tick below which the arm is "stalled"
    edge_use_limit: bool = False       # also count "a joint is clipped at its limit" as stalled
    edge_on_ticks: int = 5
    edge_off_ticks: int = 8
    # Physical block: the arm's measured tool is this far behind where it was told to go while it
    # is (nearly) not moving -> it hit something the model does not know about (joint limit, table).
    block_lead_m: float = 0.030
    block_speed_rad_s: float = 0.03
    block_on_ticks: int = 80           # 0.8 s truly stationary: a slow-starting arm never does this
    stage1_scale: float = 0.5
    pos_reach_limit: float | None = 0.06      # m the target may run ahead of the ARM'S MEASURED position
    rot_reach_limit: float | None = 0.4       # rad
    # Stages 3-4: wrist tilt/roll copy your hand's pitch/roll about the same axes (engage angle +
    # hand rotation), with no "keep the gripper pointing the same way" hold. False = the older
    # world-orientation hold through the IK.
    wrist_direct: bool = True
    measured_max_age_s: float = 0.3           # older feedback than this is ignored
    pose_filter_alpha: float = 0.6            # 1.0 = no filtering
    stale_s: float = 0.25                     # no message for this long -> hold and re-anchor
    home_ramp_s: float = 2.5
    joint_speed_cap_rad_s: float = math.radians(30.0)   # external joint goals only (replay/policy)
    joint_goal_timeout_s: float = 0.5                   # no new goal for this long -> hold
    # Gripper wire angles (degrees, firmware convention) for open and closed. Unknown for
    # your gripper until measured, so the gripper is left alone while these are None.
    gripper_open_wire_deg: float | None = None
    gripper_closed_wire_deg: float | None = None
    grip_press_wire_deg: float | None = None  # grip button pressed -> go to this angle (None = the closed end)
    cup_speed_per_s: float = 0.5              # thumbstick: fraction of the open-closed range per second at full push
    cup_stick_timeout_s: float = 0.3          # no stick message for this long -> the stick counts as released
    ik: IkConfig = field(default_factory=IkConfig)


@dataclass
class TickOutput:
    q_fw_rad: np.ndarray                      # joint targets, firmware convention
    gripper_wire_deg: float | None
    gripper_active: bool
    engaged: bool
    changed: bool                             # anything worth sending this tick
    info: dict = field(default_factory=dict)


class M3ArmTeleop:
    def __init__(self, kin: M3Kinematics | None = None, cfg: M3TeleopConfig | None = None,
                 q_init_fw: np.ndarray | None = None):
        self.cfg = cfg or M3TeleopConfig()
        self.kin = kin or M3Kinematics(cfg=self.cfg.ik)
        self.r_calib = np.asarray(self.cfg.r_calib, float)
        self.mapper = ClutchPoseMapper(
            R=self.r_calib.copy(), scale=self.cfg.scale, scale_rotation=self.cfg.scale_rotation,
            rot_reach_limit=self.cfg.rot_reach_limit, pos_reach_limit=self.cfg.pos_reach_limit)
        q0 = self.home_q() if q_init_fw is None else np.asarray(q_init_fw, float)
        self.q = self.kin.from_firmware(q0)          # sim convention, rad
        self.name = ""                                 # set by M3Arm; only used to label recordings
        self._seg = 0                                   # engage counter (recording)
        self._t_now = 0.0
        self._lock = threading.Lock()
        self._msg: dict | None = None
        self._msg_time = 0.0
        self._pos_f: np.ndarray | None = None
        self._quat_f: np.ndarray | None = None
        self._engaged = False
        self._precision = False
        self._q_lock = np.array([1.0, 0.0, 0.0, 0.0])    # wrist orientation captured at engage
        self._base0 = 0.0                                 # base angle at engage
        self._edge = False
        self._edge_count = 0
        self._q_meas: np.ndarray | None = None            # measured joints, sim convention
        self._q_meas_time = 0.0
        self._meas_speed = 0.0                            # rad/s between the last two samples
        self._block_count = 0
        self.edge_debug: dict = {}
        self._home_prev = False
        self._ramp: tuple[np.ndarray, float, float] | None = None   # (start q, start time, seconds)
        self._stale = False
        self._gripper_closure = 0.0
        self._cup_rate = 0.0                                 # thumbstick, -1..1
        self._grip_held = False
        self._cup_rate_time = 0.0
        self._last_sent_q: np.ndarray | None = None
        self._last_sent_grip: float | None = None
        self._pos_goal: np.ndarray | None = None             # legacy position-only goal (m)
        self.last_info: dict = {}
        self._joint_goal_cap: float | None = None
        self._joint_goal: tuple[np.ndarray, float | None, float] | None = None  # (q_fw, closure, time)

    # ---- inputs (any thread) ------------------------------------------------------
    def on_message(self, msg: dict, now: float | None = None) -> None:
        with self._lock:
            self._msg = msg
            self._msg_time = time.monotonic() if now is None else now
        rec = m3_recorder.active()
        if rec is not None:
            rec.log("pose", arm=self.name, seq=msg.get("seq"), tq=msg.get("time_ms"),
                    engaged=bool(msg.get("engaged", False)), precision=bool(msg.get("precision", False)),
                    home=bool(msg.get("home", False)), pos=m3_recorder.r(msg.get("pos")),
                    quat=m3_recorder.r(msg.get("quat")), viewer_quat=m3_recorder.r(msg.get("viewer_quat")))

    def sync_from_feedback(self, q_fw_rad: np.ndarray, force: bool = False) -> None:
        """Adopt the arm's real joint angles. Ignored while the operator is driving.

        Adopting them is not a command, so it does not mark the output as changed."""
        with self._lock:
            if force or (not self._engaged and self._ramp is None and self._pos_goal is None
                         and self._joint_goal is None):
                self.q = self.kin.from_firmware(q_fw_rad)
                self._last_sent_q = np.asarray(q_fw_rad, float).copy()

    def set_measured(self, q_fw_rad: np.ndarray, t_mono: float) -> None:
        """Latest joint feedback from the real arm. The reach limit is measured against where the
        arm actually is, so the target can only run a short way ahead of it (a tight link)."""
        q = self.kin.from_firmware(np.asarray(q_fw_rad, float))
        with self._lock:
            if self._q_meas is not None and t_mono > self._q_meas_time:
                self._meas_speed = float(np.linalg.norm(q - self._q_meas)) / (t_mono - self._q_meas_time)
            self._q_meas, self._q_meas_time = q, t_mono

    def home_q(self) -> np.ndarray:
        return HOME_Q_RAD if self.cfg.home_q_rad is None else np.asarray(self.cfg.home_q_rad, float)

    def request_home(self, now: float | None = None, duration_s: float | None = None) -> None:
        """Start the go-home ramp (also used by the legacy 'recenter' message)."""
        with self._lock:
            self._ramp = (self.q.copy(), time.monotonic() if now is None else now,
                          self.cfg.home_ramp_s if duration_s is None else duration_s)
            self._pos_goal = None
            self._pos_f = self._quat_f = None
            self._gripper_closure = 0.0          # home also opens the gripper to its open end

    def grip_button(self, pressed: bool) -> None:
        """Grip button. Pressed: go to grip_press_wire_deg and let the thumbstick adjust from there
        while it stays held. Released: the gripper stays where it is (the home button opens it)."""
        with self._lock:
            self._grip_held = bool(pressed)
            if not pressed:
                return
            lo, hi, g = self.cfg.gripper_open_wire_deg, self.cfg.gripper_closed_wire_deg, self.cfg.grip_press_wire_deg
            if g is not None and lo is not None and hi is not None and hi != lo:
                self._gripper_closure = float(np.clip((g - lo) / (hi - lo), 0.0, 1.0))
            else:
                self._gripper_closure = 1.0

    def set_gripper_closure(self, closure: float) -> None:
        """Legacy gripper_state path: 0 open .. 1 closed, outside the engage gating."""
        with self._lock:
            self._gripper_closure = float(np.clip(closure, 0.0, 1.0))

    def set_cup_rate(self, rate: float) -> None:
        """Thumbstick (-1..1): while the grip button is held, the gripper angle changes while it is pushed and stays put when released."""
        with self._lock:
            if not self._grip_held:               # the stick only counts while the grip button is held
                self._cup_rate = 0.0
                return
            self._cup_rate = float(np.clip(rate, -1.0, 1.0))
            self._cup_rate_time = time.monotonic()

    def set_position_goal(self, pos_m_armbase: np.ndarray | None) -> None:
        """Legacy path: drive the tool point to an xyz goal (no orientation)."""
        with self._lock:
            self._pos_goal = None if pos_m_armbase is None else np.asarray(pos_m_armbase, float).copy()

    def set_joint_goal(self, q_fw_rad, gripper_wire_deg: float | None = None,
                       max_speed_rad_s: float | None = None) -> str:
        """Joint-space goal (replay/policy). Returns "" if accepted, else why not.

        The operator always wins: refused while the clutch is held or the arm is homing."""
        with self._lock:
            if self._engaged or self._ramp is not None:
                return "operator is driving"
            closure = None
            lo, hi = self.cfg.gripper_open_wire_deg, self.cfg.gripper_closed_wire_deg
            if gripper_wire_deg is not None and lo is not None and hi is not None and hi != lo:
                closure = float(np.clip((gripper_wire_deg - lo) / (hi - lo), 0.0, 1.0))
            self._pos_goal = None
            self._joint_goal = (np.asarray(q_fw_rad, float).copy(), closure, time.monotonic())
            self._joint_goal_cap = max_speed_rad_s      # None = the usual cap for external goals
            return ""

    def _step_joint_goal(self, now: float, dt: float) -> None:
        q_fw, closure, stamp = self._joint_goal
        if self._engaged or self._ramp is not None or now - stamp > self.cfg.joint_goal_timeout_s:
            self._joint_goal = None
            return
        want = np.clip(self.kin.from_firmware(q_fw), self.kin.limits[:, 0], self.kin.limits[:, 1])
        cap = (self._joint_goal_cap or self.cfg.joint_speed_cap_rad_s) * dt
        self.q = self.q + np.clip(want - self.q, -cap, cap)
        if closure is not None:
            self._gripper_closure = closure

    # ---- helpers ----------------------------------------------------------------
    def tool_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.kin.fk(self.q)

    def _anchor(self, pos: np.ndarray, quat_wxyz: np.ndarray, yaw: float | None) -> None:
        ee_pos, ee_quat = self.kin.fk(self.q)
        if yaw is not None:
            self.mapper.set_R(self.r_calib @ rot_y(-yaw))
        self.mapper.engage(pos, quat_wxyz, ee_pos, ee_quat, pivot_armbase=None)
        self._q_lock = ee_quat.copy()
        self._wrist0 = self.q[3:].copy()
        self._base0 = float(self.q[0])
        self._engaged = True
        self._seg += 1
        rec = m3_recorder.active()
        if rec is not None:
            rec.log("engage", t_mono=self._t_now or None, arm=self.name, seg=self._seg,
                    ctrl_pos=m3_recorder.r(pos), ctrl_quat=m3_recorder.r(quat_wxyz),
                    ee_pos=m3_recorder.r(ee_pos), ee_quat=m3_recorder.r(ee_quat),
                    R=m3_recorder.r(self.mapper.R), scale=self.mapper.scale,
                    scale_rot=self.mapper.scale_rotation, yaw=m3_recorder.r(yaw),
                    precision=self._precision, stage=self.cfg.stage,
                    q=m3_recorder.r(self.kin.to_firmware(self.q)))

    def _log_release(self, reason: str) -> None:
        rec = m3_recorder.active()
        if rec is not None and self._engaged:
            rec.log("release", t_mono=self._t_now or None, arm=self.name, seg=self._seg, reason=reason)

    @property
    def at_edge(self) -> bool:
        return self._edge

    def _update_edge(self, res, q_before: np.ndarray, dt_scale: float, now: float) -> None:
        stalled = float(np.linalg.norm(res.q - q_before)) < self.cfg.edge_stall_rad * dt_scale
        blocked = res.pos_error_m > self.cfg.edge_err_m and (
            stalled or (self.cfg.edge_use_limit and res.at_limit))
        # Physical block, from feedback: commanded tool far ahead of the measured tool, not moving.
        lead = 0.0
        if self._q_meas is not None and now - self._q_meas_time < self.cfg.measured_max_age_s:
            lead = float(np.linalg.norm(self.kin.fk(res.q)[0] - self.kin.fk(self._q_meas)[0]))
            if lead > self.cfg.block_lead_m and self._meas_speed < self.cfg.block_speed_rad_s:
                self._block_count += 1
            else:
                self._block_count = 0
        else:
            self._block_count = 0
        physical = self._block_count >= self.cfg.block_on_ticks
        self.edge_debug = {"err_mm": round(res.pos_error_m * 1000, 1), "stalled": stalled,
                           "at_limit": res.at_limit, "lead_mm": round(lead * 1000, 1),
                           "meas_rad_s": round(self._meas_speed, 3), "physical": physical}
        blocked = blocked or physical
        if blocked == self._edge:
            self._edge_count = 0
            return
        self._edge_count += 1
        if self._edge_count >= (self.cfg.edge_off_ticks if self._edge else self.cfg.edge_on_ticks):
            self._edge, self._edge_count = blocked, 0

    def _staged_orientation(self, t_quat: np.ndarray) -> np.ndarray | None:
        """Orientation target for the current learning stage.

        The wrist is held at its engage orientation (turned with the base, so moving sideways
        does not twist the tool). Stages 3 and 4 then add only the parts of your hand rotation
        the 5-DoF wrist can actually do: pitch about the arm's tilt axis and roll about the
        tool axis. Everything else (the part the base handles, or no joint can do) is dropped."""
        stage = self.cfg.stage
        if stage >= 5:
            return t_quat
        q_hold = quat_mul(np.array([math.cos((self.q[0] - self._base0) / 2), 0.0, 0.0,
                                    math.sin((self.q[0] - self._base0) / 2)]), self._q_lock)
        if stage <= 2:
            return q_hold
        pos, rot = self.kin.fk_matrix(self.q)
        delta = quat_to_rotvec(quat_mul(t_quat, quat_conj(q_hold)))
        radial = np.array([pos[0], pos[1], 0.0])
        n = float(np.linalg.norm(radial))
        out = np.zeros(3)
        if n > 0.02:
            pitch_axis = np.cross([0.0, 0.0, 1.0], radial / n)
            out += float(delta @ pitch_axis) * pitch_axis
        if stage >= 4:
            roll_axis = rot[:, 1]
            out += float(delta @ roll_axis) * roll_axis
        return quat_mul(rotvec_to_quat(out), q_hold)

    def _wrist_direct(self, t_quat: np.ndarray, dt_scale: float) -> None:
        """Wrist joints follow your hand directly: engage angle + the hand's rotation about each
        wrist joint's axis. Reversing your hand returns the wrist by exactly the same amount."""
        q_hold = quat_mul(np.array([math.cos((self.q[0] - self._base0) / 2), 0.0, 0.0,
                                    math.sin((self.q[0] - self._base0) / 2)]), self._q_lock)
        delta = quat_to_rotvec(quat_mul(t_quat, quat_conj(q_hold)))
        q_axes = self.q.copy()
        q_axes[3:] = self._wrist0                    # axes at the engage wrist, so they do not chase the wrist
        _, jr = self.kin._jacobians(q_axes)
        want = self._wrist0 + np.array([float(delta @ jr[:, 3]), float(delta @ jr[:, 4])])
        want = np.clip(want, self.kin.limits[3:, 0], self.kin.limits[3:, 1])
        cap = self.cfg.ik.max_dq_rad_wrist * dt_scale
        self.q[3:] = self.q[3:] + np.clip(want - self.q[3:], -cap, cap)

    def _filter(self, pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = self.cfg.pose_filter_alpha
        if self._pos_f is None or self._quat_f is None:
            self._pos_f, self._quat_f = pos.copy(), quat.copy()
        else:
            self._pos_f = (1 - a) * self._pos_f + a * pos
            q_in = quat if float(np.dot(self._quat_f, quat)) >= 0.0 else -quat
            qf = (1 - a) * self._quat_f + a * q_in
            self._quat_f = qf / np.linalg.norm(qf)
        return self._pos_f, self._quat_f

    def _log_tick(self, rec, now, dt, pos_f, quat_f, ee_ref, fresh, t_pos, t_quat, goal_quat, res) -> None:
        m = self.mapper
        hand_map = m._ee_engage_pos + m.R @ (m.scale * (pos_f - m._ctrl_engage_pos))   # no clamp
        cmd_pos, cmd_quat = self.kin.fk(self.q)
        q_meas = None
        meas_pos = None
        if self._q_meas is not None:
            q_meas = self.kin.to_firmware(self._q_meas)
            meas_pos = self.kin.fk(self._q_meas)[0]
        rec.log("tick", t_mono=now, arm=self.name, seg=self._seg, dt=r4(dt),
                hand=m3_recorder.r(pos_f), hand_quat=m3_recorder.r(quat_f),
                hand_map=m3_recorder.r(hand_map), target=m3_recorder.r(t_pos),
                target_quat=m3_recorder.r(t_quat), goal_quat=m3_recorder.r(goal_quat),
                ref=m3_recorder.r(ee_ref), ref_src="meas" if fresh else "cmd",
                q_cmd=m3_recorder.r(self.kin.to_firmware(self.q)), cmd=m3_recorder.r(cmd_pos),
                cmd_quat=m3_recorder.r(cmd_quat), q_meas=m3_recorder.r(q_meas),
                meas=m3_recorder.r(meas_pos),
                fb_age=None if self._q_meas is None else r4(now - self._q_meas_time),
                pos_err=r4(res.pos_error_m), rot_err=r4(res.rot_error_rad),
                sing=r4(res.singularity), at_limit=bool(res.at_limit), edge=bool(self._edge),
                precision=self._precision)

    def _gripper_output(self) -> tuple[float | None, bool]:
        lo, hi = self.cfg.gripper_open_wire_deg, self.cfg.gripper_closed_wire_deg
        if lo is None or hi is None:
            return None, False
        return lo + self._gripper_closure * (hi - lo), self._gripper_closure > 0.5

    # ---- control tick -----------------------------------------------------------
    def tick(self, now: float | None = None, dt: float = 0.01) -> TickOutput:
        now = time.monotonic() if now is None else now
        dt_scale = max(0.2, min(dt / 0.01, 5.0))
        self._t_now = now
        with self._lock:
            msg, msg_time = self._msg, self._msg_time
            info: dict = {}
            if self._cup_rate != 0.0:
                if now - self._cup_rate_time > self.cfg.cup_stick_timeout_s:
                    self._cup_rate = 0.0
                else:
                    self._gripper_closure = float(np.clip(
                        self._gripper_closure + self._cup_rate * self.cfg.cup_speed_per_s * dt, 0.0, 1.0))

            # Go-home ramp owns the joints while it runs.
            if self._ramp is not None:
                q0, t0, duration = self._ramp
                s = min((now - t0) / duration, 1.0)
                s = s * s * (3 - 2 * s)  # smoothstep
                self.q = q0 + s * (self.kin.from_firmware(self.home_q()) - q0)
                if s >= 1.0:
                    self._ramp = None
                    self._log_release("home done")
                    self._engaged = False
                    self.mapper.disengage()
                info["ramp"] = s
                return self._output(info)

            stale = msg is None or (now - msg_time) > self.cfg.stale_s
            if stale and msg is not None and not self._stale:
                info["stale"] = True
            self._stale = stale

            if msg is not None and not stale:
                engaged_req = bool(msg.get("engaged", False))
                pos = np.asarray(msg["pos"], float)
                qx, qy, qz, qw = (float(v) for v in msg["quat"])
                quat = np.array([qw, qx, qy, qz])
                vq = msg.get("viewer_quat")
                yaw = yaw_from_quat_xyzw(vq) if vq is not None else None

                home = bool(msg.get("home", False))
                if home and not self._home_prev:
                    self._ramp = (self.q.copy(), now, self.cfg.home_ramp_s)
                    self._gripper_closure = 0.0      # home also opens the gripper
                    self._home_prev = home
                    self._pos_f = self._quat_f = None
                    return self._output({"ramp": 0.0})
                self._home_prev = home

                if engaged_req:
                    self._pos_goal = None      # pose control supersedes the legacy delta goal
                    pos_f, quat_f = self._filter(pos, quat)
                    precision = bool(msg.get("precision", False))
                    if not self._engaged or (precision != self._precision):
                        self._precision = precision
                        k = self.cfg.precision_factor if precision else 1.0
                        if self.cfg.stage <= 1:
                            k *= self.cfg.stage1_scale
                        self.mapper.scale = self.cfg.scale * k
                        self.mapper.scale_rotation = self.cfg.scale_rotation * k
                        self._anchor(pos_f, quat_f, yaw)
                    fresh = (self._q_meas is not None
                             and now - self._q_meas_time < self.cfg.measured_max_age_s)
                    ee_pos, ee_quat = self.kin.fk(self._q_meas if fresh else self.q)
                    target = self.mapper.target(pos_f, quat_f, ee_pos, ee_quat)
                    if target is not None:
                        t_pos, t_quat = target
                        goal_quat = self._staged_orientation(t_quat) if self.cfg.use_orientation else None
                        q_before = self.q.copy()
                        if (self.cfg.use_orientation and self.cfg.wrist_direct
                                and self.cfg.stage in (3, 4)):
                            if self.cfg.stage == 3:     # pitch only: roll stays at the engage angle
                                self._wrist_direct(t_quat, dt_scale)
                                self.q[4] = self._wrist0[1]
                            else:
                                self._wrist_direct(t_quat, dt_scale)
                            goal_quat = None            # wrist already set; the IK solves position only
                        res = self.kin.step(self.q, t_pos, goal_quat, dt_scale=dt_scale)
                        self.q = res.q
                        self._update_edge(res, q_before, dt_scale, now)
                        info.update(pos_err_mm=res.pos_error_m * 1000, rot_err=res.rot_error_rad,
                                    sing=res.singularity, at_limit=res.at_limit)
                        rec = m3_recorder.active()
                        if rec is not None:
                            self._log_tick(rec, now, dt, pos_f, quat_f, ee_pos, fresh, t_pos, t_quat,
                                           goal_quat, res)
                    g = msg.get("gripper")
                    if g is not None:
                        self._gripper_closure = float(np.clip(g, 0.0, 1.0))
                else:
                    if self._engaged:
                        self._log_release("trigger released")
                        self.mapper.disengage()
                        self._engaged = False
                    self._edge, self._edge_count = False, 0
                    self._pos_f = self._quat_f = None   # fresh pose on the next engage
            else:
                # Stale or no data: stop following, and re-anchor when data returns.
                self._edge, self._edge_count = False, 0
                if self._engaged:
                    self._log_release("stale")
                    self.mapper.disengage()
                    self._engaged = False
                self._pos_f = self._quat_f = None

            if not self._engaged and self._pos_goal is not None:
                res = self.kin.step(self.q, self._pos_goal, None, dt_scale=dt_scale)
                self.q = res.q
                info.update(pos_err_mm=res.pos_error_m * 1000, at_limit=res.at_limit)

            if self._joint_goal is not None:
                self._step_joint_goal(now, dt)

            return self._output(info)

    def _output(self, info: dict) -> TickOutput:
        q_fw = self.kin.to_firmware(self.q)
        grip_deg, grip_active = self._gripper_output()
        changed = (self._last_sent_q is None
                   or float(np.max(np.abs(q_fw - self._last_sent_q))) > 2e-4
                   or self._last_sent_grip != self._gripper_closure)
        if changed:
            self._last_sent_q = q_fw.copy()
            self._last_sent_grip = self._gripper_closure
        self.last_info = info
        return TickOutput(q_fw, grip_deg, grip_active, self._engaged, changed, info)
