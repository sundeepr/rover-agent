#!/usr/bin/env python3
"""
RoArm teleop socket server.

Supported client payload:
  {
    "type": "teleop_delta",
    "seq": 12,
    "time_ms": 123456789,
    "control_active": true,
    "recenter": false,
    "mode": "xyz",
    "delta": {"x": 0.01, "y": -0.02, "z": 0.00}
  }

The server owns:
  - persistent EE target state
  - workspace clamping
  - serial command emission
  - clamp logging
"""

import argparse
import asyncio
import collections
import dataclasses
import json
import math
import ssl
import sys
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import m3_approach
import m3_joint_port
import m3_recorder
from m3_arm import M3Arm, M3ArmOptions
from m3_kinematics import IkConfig
from m3_mount import calibration_for_mount
from m3_teleop import DEFAULT_R_CALIB, M3TeleopConfig

import serial
import websockets

ROVER_AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(ROVER_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(ROVER_AGENT_ROOT))

from atlas_controller import AtlasController
from control_server import _joy_to_drive


SERIAL_PORT = "/dev/ttyUSB0"
BAUD_RATE = 115200
LISTEN_HOST = "0.0.0.0"
LISTEN_PORT = 9876
VERBOSE_STREAM_LOGS = False
APPROACH = None            # m3_approach.ApproachController, set in main()
APPROACH_PRESSED: dict = {}
DROPOFF_PRESSED: dict = {}

GRIPPER_OPEN_RAD = 2.715
GRIPPER_CLOSED_RAD = math.pi
GRIPPER_SPD = 0
GRIPPER_ACC = 10

HOME_X_MM = 40.0
HOME_Y_MM = 0.0
HOME_Z_MM = 150.0
HOME_T_RAD = GRIPPER_OPEN_RAD
MM_PER_METER = 1500.0
MOTION_SCALE = 0.4

# RoArm-M2 geometry and angular offsets from Waveshare's RoArm-M2_config.h.
ARM_L1_LENGTH_MM = 126.06
ARM_L2_LENGTH_MM_A = 236.82
ARM_L2_LENGTH_MM_B = 30.00
ARM_L3_LENGTH_MM_A = 280.15
ARM_L3_LENGTH_MM_B = 1.73
ARM_L2_LENGTH_MM = math.hypot(ARM_L2_LENGTH_MM_A, ARM_L2_LENGTH_MM_B)
ARM_L3_LENGTH_MM = math.hypot(ARM_L3_LENGTH_MM_A, ARM_L3_LENGTH_MM_B)
T2_RAD = math.atan2(ARM_L2_LENGTH_MM_B, ARM_L2_LENGTH_MM_A)
T3_RAD = math.atan2(ARM_L3_LENGTH_MM_B, ARM_L3_LENGTH_MM_A)
BASE_MIN_RAD = -3.14
BASE_MAX_RAD = 3.14
SHOULDER_MIN_RAD = -1.57
SHOULDER_MAX_RAD = 1.57
ELBOW_MIN_RAD = -0.78539815
ELBOW_MAX_RAD = 3.14
JOINT_SPD = 0
JOINT_ACC = 10

MIN_X_MM = 0.0
MAX_X_MM = 490.0
MIN_Y_MM = -490.0
MAX_Y_MM = 490.0
MIN_Z_MM = -490.0
MAX_Z_MM = 490.0
MIN_RADIAL_MM = 40.0

INPUT_MOVE_EPS_M = 1e-4
TARGET_EPS_MM = 0.5
RECLUTCH_HOLDOFF_S = 0.05
MOVE_FEEDBACK_TIMEOUT_S = 2.0
EMA_ALPHA = 0.5               # 1.0 = no smoothing; lower = smoother but laggier (--ema-alpha)
MAX_STEP_MM = 80.0            # max target travel per teleop message (--max-step-mm); 0 disables
DASHBOARD_MIN_INTERVAL_S = 0.2
REACH_MARGIN = 0.985          # stay slightly inside the fully-extended limit
PROJECT_BISECT_ITERATIONS = 14

HOME_JOINT_SPEED = 600
HOME_FEEDBACK_TIMEOUT_S = 8.0
FEEDBACK_COMMAND = {"T": 105}
FEEDBACK_TIMEOUT_S = 0.5
ROVER_MAX_VEL_MM_S = 80
ROVER_WATCHDOG_S = 0.3
ROVER_SERIAL_REFRESH_S = 0.9
ROVER_GRIP_AUX_PCT = 50
COMMAND_LOG_FILE = None


def log_received_command(raw: str, addr) -> None:
    if COMMAND_LOG_FILE is None:
        return
    entry = {
        "received_at": datetime.now(timezone.utc).isoformat(),
        "client": str(addr),
        "raw": raw,
    }
    COMMAND_LOG_FILE.write(json.dumps(entry, separators=(",", ":")) + "\n")
    COMMAND_LOG_FILE.flush()


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(value, hi))


@dataclass
class EeTarget:
    x: float
    y: float
    z: float
    t: float = HOME_T_RAD


@dataclass
class JointTarget:
    base: float
    shoulder: float
    elbow: float
    hand: float


class KinematicsError(ValueError):
    pass


class RoverDriveState:
    def __init__(self) -> None:
        self.last_command_time = 0.0
        self.active = False
        self.commands_received = 0
        self.fwd = 0
        self.turn = 0
        self.aux_pct = 0
        self.spray_active = False
        self.last_spray_time = 0.0
        self.last_serial_send_time = 0.0


class TeleopState:
    def __init__(self, arm_name: str, profile: "ArmProfile") -> None:
        self.arm_name = arm_name
        self.profile = profile
        hx, hy, hz = profile.home
        self.target = EeTarget(hx, hy, hz, profile.home_t)
        self.control_anchor_target = EeTarget(hx, hy, hz, profile.home_t)
        self.control_active = False
        self.gripper_closed = None
        self.m3: M3Arm | None = None     # joint-level runner that owns the serial port (M3 only)
        self.move_task = None
        self.move_failed = False
        self.move_request_id = None
        self.move_reply = None
        self.move_result = None
        self.control_resume_time = 0.0
        self.mode = "xyz"
        self.last_delta = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.filtered_delta = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.last_seq = 0
        self.messages_received = 0
        self.commands_sent = 0
        self.clamp_events = 0
        self.history_x = collections.deque(maxlen=40)
        self.history_y = collections.deque(maxlen=40)
        self.history_z = collections.deque(maxlen=40)


def stop_rover(
        rover_ctrl: AtlasController | None,
        rover_state: RoverDriveState,
        source: str) -> None:
    try:
        if source != "release" and rover_state.aux_pct != 0 and rover_ctrl is not None:
            rover_ctrl.set_aux(0)
            rover_state.aux_pct = 0
        if (rover_state.active or source != "release") and rover_ctrl is not None:
            rover_ctrl.stop()
            rover_state.last_serial_send_time = time.monotonic()
    except Exception as error:
        print(f"[!] rover stop failed source={source}: {error}")
    finally:
        rover_state.active = False
        rover_state.fwd = 0
        rover_state.turn = 0
        if source != "release":
            rover_state.spray_active = False
    print(f"[rover] stop source={source}")


def stop_spray(
        rover_ctrl: AtlasController | None,
        rover_state: RoverDriveState,
        source: str) -> None:
    try:
        if rover_ctrl is not None:
            rover_ctrl.set_aux(0)
            velocity, radius = _joy_to_drive(
                rover_state.fwd,
                rover_state.turn,
                ROVER_MAX_VEL_MM_S,
            )
            rover_ctrl.drive_raw(velocity, radius)
            rover_state.last_serial_send_time = time.monotonic()
    except Exception as error:
        print(f"[!] rover spray stop failed source={source}: {error}")
    finally:
        rover_state.aux_pct = 0
        rover_state.spray_active = False
    print(f"[rover] spray=off source={source}")


def same_target(a: EeTarget, b: EeTarget) -> bool:
    return (
        abs(a.x - b.x) < TARGET_EPS_MM and
        abs(a.y - b.y) < TARGET_EPS_MM and
        abs(a.z - b.z) < TARGET_EPS_MM and
        abs(a.t - b.t) < 1e-3
    )


def checked_acos(value: float, label: str) -> float:
    if value < -1.000001 or value > 1.000001:
        raise KinematicsError(f"unreachable target ({label}={value:.6f})")
    return math.acos(clamp(value, -1.0, 1.0))


def solve_planar_ik(radial_mm: float, z_mm: float) -> tuple[float, float]:
    """Port of Waveshare simpleLinkageIkRad for EEMode 0."""
    if radial_mm <= 1e-6:
        raise KinematicsError("target lies on the base axis")

    if abs(z_mm) < 1e-6:
        psi = checked_acos(
            (ARM_L2_LENGTH_MM**2 + radial_mm**2 - ARM_L3_LENGTH_MM**2) /
            (2.0 * ARM_L2_LENGTH_MM * radial_mm),
            "psi",
        ) + T2_RAD
        shoulder = math.pi / 2.0 - psi
        omega = checked_acos(
            (radial_mm**2 + ARM_L3_LENGTH_MM**2 - ARM_L2_LENGTH_MM**2) /
            (2.0 * radial_mm * ARM_L3_LENGTH_MM),
            "omega",
        )
    else:
        reach_squared = radial_mm**2 + z_mm**2
        reach = math.sqrt(reach_squared)
        elevation = math.atan2(z_mm, radial_mm)
        psi = checked_acos(
            (ARM_L2_LENGTH_MM**2 + reach_squared - ARM_L3_LENGTH_MM**2) /
            (2.0 * ARM_L2_LENGTH_MM * reach),
            "psi",
        ) + T2_RAD
        shoulder = math.pi / 2.0 - elevation - psi
        omega = checked_acos(
            (ARM_L3_LENGTH_MM**2 + reach_squared - ARM_L2_LENGTH_MM**2) /
            (2.0 * reach * ARM_L3_LENGTH_MM),
            "omega",
        )

    elbow = psi + omega - T3_RAD
    return shoulder, elbow


def solve_ik(target: EeTarget) -> JointTarget:
    """Cartesian -> polar -> Waveshare planar IK decomposition."""
    radial = math.hypot(target.x, target.y)
    base = math.atan2(target.y, target.x)
    shoulder, elbow = solve_planar_ik(radial, target.z)

    joint_values = (
        ("base", base, BASE_MIN_RAD, BASE_MAX_RAD),
        ("shoulder", shoulder, SHOULDER_MIN_RAD, SHOULDER_MAX_RAD),
        ("elbow", elbow, ELBOW_MIN_RAD, ELBOW_MAX_RAD),
    )
    for name, value, minimum, maximum in joint_values:
        if value < minimum or value > maximum:
            raise KinematicsError(
                f"{name}={value:.6f} outside [{minimum:.6f}, {maximum:.6f}]"
            )

    return JointTarget(base=base, shoulder=shoulder, elbow=elbow, hand=target.t)


def compute_fk(joints: JointTarget) -> EeTarget:
    """Port of Waveshare RoArmM2_computePosbyJointRad for EEMode 0."""
    link2_angle = math.pi / 2.0 - (joints.shoulder + T2_RAD)
    link3_angle = math.pi / 2.0 - (joints.elbow + joints.shoulder)
    radial = (
        ARM_L2_LENGTH_MM * math.cos(link2_angle) +
        ARM_L3_LENGTH_MM * math.cos(link3_angle)
    )
    z = (
        ARM_L2_LENGTH_MM * math.sin(link2_angle) +
        ARM_L3_LENGTH_MM * math.sin(link3_angle)
    )
    return EeTarget(
        x=radial * math.cos(joints.base),
        y=radial * math.sin(joints.base),
        z=z,
        t=joints.hand,
    )


def joint_command(target: EeTarget) -> str:
    joints = solve_ik(target)
    return json.dumps({
        "T": 102,
        "base": round(joints.base, 6),
        "shoulder": round(joints.shoulder, 6),
        "elbow": round(joints.elbow, 6),
        "hand": round(joints.hand, 6),
        "spd": JOINT_SPD,
        "acc": JOINT_ACC,
    })


def gripper_command(closed: bool) -> str:
    return json.dumps({
        "T": 106,
        "cmd": GRIPPER_CLOSED_RAD if closed else GRIPPER_OPEN_RAD,
        "spd": GRIPPER_SPD,
        "acc": GRIPPER_ACC,
    })


# ---------------------------------------------------------------------------
# Arm model profiles
# ---------------------------------------------------------------------------
# Everything that differs between arm models lives here. The teleop logic only
# talks to a profile, never to the M2 constants above directly.
#   target.t is always "gripper angle" in the server's EeTarget, for every model.

@dataclass(frozen=True)
class ArmProfile:
    name: str
    dof: int
    home: tuple[float, float, float]          # EE home (mm); firmware home if None-like
    home_t: float                             # gripper angle at home (rad)
    home_from_firmware: bool                  # True: send T:100 and adopt feedback as home
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]
    min_radial: float
    gripper_open: float
    gripper_closed: float
    feedback_gripper_key: str                 # key of the gripper angle in T:1051 feedback
    move_command: Callable[[EeTarget, "ArmProfile"], str]
    check_target: Callable[[EeTarget], None]  # raises KinematicsError if unreachable
    gripper_command: Callable[[bool, EeTarget, "ArmProfile"], str]
    reach_mm: tuple[float, float] | None = None  # (min, max) distance from the shoulder pivot in the (radial, z) plane
    wrist_pitch: float = 0.0                  # held constant until orientation control exists
    wrist_roll: float = 0.0
    verified: bool = True


def m2_move_command(target: EeTarget, profile: ArmProfile) -> str:
    return joint_command(target)


def m2_check_target(target: EeTarget) -> None:
    solve_ik(target)


def m2_gripper_command(closed: bool, target: EeTarget, profile: ArmProfile) -> str:
    return gripper_command(closed)


def m3_move_command(target: EeTarget, profile: ArmProfile) -> str:
    # The M3 is driven joint-by-joint by m3_arm.M3Arm (IK runs on this server and joint
    # angles go out as T:122). Nothing should ask the profile for a Cartesian command.
    raise KinematicsError("M3 is driven by the joint-level runner, not Cartesian commands")


def m3_check_target(target: EeTarget) -> None:
    # No reach shell is modelled for the M3 here; its IK clamps at the joint limits.
    return None


def m3_gripper_command(closed: bool, target: EeTarget, profile: ArmProfile) -> str:
    raise KinematicsError("M3 gripper is driven by the joint-level runner")


ARM_PROFILES: dict[str, ArmProfile] = {
    "m2": ArmProfile(
        name="m2", dof=4,
        home=(HOME_X_MM, HOME_Y_MM, HOME_Z_MM), home_t=HOME_T_RAD,
        home_from_firmware=False,
        min_xyz=(MIN_X_MM, MIN_Y_MM, MIN_Z_MM),
        max_xyz=(MAX_X_MM, MAX_Y_MM, MAX_Z_MM),
        min_radial=MIN_RADIAL_MM,
        gripper_open=GRIPPER_OPEN_RAD, gripper_closed=GRIPPER_CLOSED_RAD,
        feedback_gripper_key="t",
        move_command=m2_move_command, check_target=m2_check_target,
        gripper_command=m2_gripper_command,
        reach_mm=(abs(ARM_L2_LENGTH_MM - ARM_L3_LENGTH_MM) / REACH_MARGIN,
                  (ARM_L2_LENGTH_MM + ARM_L3_LENGTH_MM) * REACH_MARGIN),
    ),
    # UNVERIFIED against M3 hardware. The M3 does not use the Cartesian fields below for
    # motion: m3_arm.M3Arm runs IK (m3_kinematics) and sends joint angles. Only the
    # workspace box (used by the legacy teleop_delta path) and home matter here; home is
    # read from the arm's own feedback at startup. Override fields with --arm-config.
    "m3": ArmProfile(
        name="m3", dof=6,
        home=(0.0, 0.0, 0.0), home_t=0.0,
        home_from_firmware=True,
        min_xyz=(-700.0, -700.0, -400.0),
        max_xyz=(700.0, 700.0, 700.0),
        min_radial=40.0,
        gripper_open=0.0, gripper_closed=math.pi / 2.0,
        feedback_gripper_key="g",
        move_command=m3_move_command, check_target=m3_check_target,
        gripper_command=m3_gripper_command,
        verified=False,
    ),
}


def load_arm_profile(model: str, config_path: str | None) -> ArmProfile:
    profile = ARM_PROFILES[model]
    if config_path:
        overrides = json.loads(Path(config_path).read_text()).get(model, {})
        allowed = {f.name for f in dataclasses.fields(ArmProfile)} - {
            "name", "move_command", "check_target", "gripper_command"}
        unknown = set(overrides) - allowed
        if unknown:
            raise ValueError(f"unknown arm-config fields for {model}: {sorted(unknown)}")
        for key in ("home", "min_xyz", "max_xyz", "reach_mm"):
            if key in overrides:
                overrides[key] = tuple(float(v) for v in overrides[key])
        profile = dataclasses.replace(profile, **overrides)
    return profile


def send_json(ser: serial.Serial, payload: dict) -> None:
    ser.write((json.dumps(payload) + "\n").encode())


def request_feedback(ser: serial.Serial) -> dict | None:
    send_json(ser, FEEDBACK_COMMAND)
    deadline = time.time() + FEEDBACK_TIMEOUT_S
    buf = b""
    while time.time() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(data, dict) and data.get("T") == 1051:
                    return data
    return None


def extract_target_from_feedback(feedback: dict | None, profile: ArmProfile) -> EeTarget | None:
    if not isinstance(feedback, dict):
        return None
    try:
        x = float(feedback["x"])
        y = float(feedback["y"])
        z = float(feedback["z"])
    except (KeyError, TypeError, ValueError):
        return None
    try:
        t = float(feedback.get(profile.feedback_gripper_key, profile.home_t))
    except (TypeError, ValueError):
        t = profile.home_t
    return EeTarget(
        x=clamp(x, profile.min_xyz[0], profile.max_xyz[0]),
        y=clamp(y, profile.min_xyz[1], profile.max_xyz[1]),
        z=clamp(z, profile.min_xyz[2], profile.max_xyz[2]),
        t=t,
    )


def log_clamp(payload: dict, previous_target: EeTarget, new_target: EeTarget, mode: str) -> None:
    print(
        "[clamp]",
        json.dumps({
            "seq": payload.get("seq"),
            "mode": mode,
            "delta": payload.get("delta"),
            "previous_target": previous_target.__dict__,
            "new_target": new_target.__dict__,
        }),
    )


def log_ik_rejection(payload: dict, target: EeTarget, error: KinematicsError) -> None:
    print(
        "[ik_rejected]",
        json.dumps({
            "seq": payload.get("seq"),
            "target": target.__dict__,
            "reason": str(error),
        }),
    )


def project_to_reachable(requested: EeTarget, last_good: EeTarget, profile: ArmProfile) -> tuple[EeTarget, bool]:
    """Return the nearest reachable target to `requested`, never raising.

    1. Pull the point back into the arm's reach shell in the (radial, z) plane, keeping its
       direction, so a hand pushed past the limit slides along the boundary.
    2. If joint limits still reject it, walk back along the segment toward the last
       known-good target (bisection), so the arm stops at the edge instead of freezing.
    """
    target = EeTarget(requested.x, requested.y, requested.z, requested.t)
    adjusted = False
    if profile.reach_mm is not None:
        lo, hi = profile.reach_mm
        radial = math.hypot(target.x, target.y)
        dist = math.hypot(radial, target.z)
        if dist > 1e-6 and not lo <= dist <= hi:
            scale = clamp(dist, lo, hi) / dist
            if radial > 1e-6:
                bx, by = target.x / radial, target.y / radial
                new_radial = radial * scale
                target.x, target.y = bx * new_radial, by * new_radial
            target.z *= scale
            adjusted = True
    try:
        profile.check_target(target)
        return target, adjusted
    except KinematicsError:
        pass
    good, bad = last_good, target
    for _ in range(PROJECT_BISECT_ITERATIONS):
        mid = EeTarget(
            (good.x + bad.x) / 2.0, (good.y + bad.y) / 2.0, (good.z + bad.z) / 2.0, target.t)
        try:
            profile.check_target(mid)
            good = mid
        except KinematicsError:
            bad = mid
    return EeTarget(good.x, good.y, good.z, target.t), True


def limit_step(target: EeTarget, previous: EeTarget, max_step_mm: float) -> EeTarget:
    """Cap how far the target may move in one update (tracking glitches, big hand jumps)."""
    if max_step_mm <= 0:
        return target
    dx, dy, dz = target.x - previous.x, target.y - previous.y, target.z - previous.z
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist <= max_step_mm:
        return target
    k = max_step_mm / dist
    return EeTarget(previous.x + dx * k, previous.y + dy * k, previous.z + dz * k, target.t)


def apply_mode(anchor: EeTarget, delta: dict, mode: str, profile: ArmProfile) -> tuple[EeTarget, bool]:
    dx = float(delta.get("x", 0.0))
    dy = float(delta.get("y", 0.0))
    dz = float(delta.get("z", 0.0))

    requested_target = EeTarget(anchor.x, anchor.y, anchor.z, anchor.t)
    clamped = False

    if mode in ("xyz", "xyz_rate", "x-only"):
        requested_x = anchor.x + dx * MM_PER_METER * MOTION_SCALE
        target_x = clamp(requested_x, profile.min_xyz[0], profile.max_xyz[0])
        clamped |= abs(target_x - requested_x) > 1e-6
        requested_target.x = target_x
    if mode in ("xyz", "xyz_rate", "y-only"):
        requested_y = anchor.y + dy * MM_PER_METER * MOTION_SCALE
        target_y = clamp(requested_y, profile.min_xyz[1], profile.max_xyz[1])
        clamped |= abs(target_y - requested_y) > 1e-6
        requested_target.y = target_y
    if mode in ("xyz", "xyz_rate", "z-only"):
        requested_z = anchor.z + dz * MM_PER_METER * MOTION_SCALE
        target_z = clamp(requested_z, profile.min_xyz[2], profile.max_xyz[2])
        clamped |= abs(target_z - requested_z) > 1e-6
        requested_target.z = target_z

    radial = math.hypot(requested_target.x, requested_target.y)
    if radial < profile.min_radial:
        if radial < 1e-6:
            requested_target.x = profile.min_radial
            requested_target.y = 0.0
        else:
            scale = profile.min_radial / radial
            requested_target.x *= scale
            requested_target.y *= scale
        clamped = True

    return requested_target, clamped


def controller_moved(delta: dict) -> bool:
    return any(abs(float(delta.get(axis, 0.0))) >= INPUT_MOVE_EPS_M for axis in ("x", "y", "z"))


def home_target_from_payload(payload: dict, hand_angle: float, profile: ArmProfile) -> EeTarget:
    home = payload.get("home")
    if not isinstance(home, dict):
        return EeTarget(*profile.home, hand_angle)

    try:
        values = [float(home[axis]) for axis in ("x", "y", "z")]
    except (KeyError, TypeError, ValueError):
        print(f"[!] invalid home target; using server default: {home!r}")
        return EeTarget(*profile.home, hand_angle)

    if not all(math.isfinite(value) for value in values):
        print(f"[!] non-finite home target; using server default: {home!r}")
        return EeTarget(*profile.home, hand_angle)

    return EeTarget(
        clamp(values[0], profile.min_xyz[0], profile.max_xyz[0]),
        clamp(values[1], profile.min_xyz[1], profile.max_xyz[1]),
        clamp(values[2], profile.min_xyz[2], profile.max_xyz[2]),
        hand_angle,
    )


def axis_bar(value: float, minimum: float, maximum: float, width: int = 24) -> str:
    if maximum <= minimum:
        return "-" * width
    ratio = (value - minimum) / (maximum - minimum)
    ratio = clamp(ratio, 0.0, 1.0)
    filled = int(round(ratio * width))
    filled = max(0, min(width, filled))
    return "█" * filled + "-" * (width - filled)


def sparkline(values: collections.deque[float], minimum: float, maximum: float) -> str:
    if not values:
        return ""
    glyphs = "▁▂▃▄▅▆▇█"
    span = maximum - minimum
    if span <= 0.0:
        return glyphs[0] * len(values)
    chars = []
    for value in values:
        ratio = clamp((value - minimum) / span, 0.0, 1.0)
        index = min(len(glyphs) - 1, int(round(ratio * (len(glyphs) - 1))))
        chars.append(glyphs[index])
    return "".join(chars)


def render_dashboard(state: TeleopState) -> None:
    now = time.monotonic()
    if now - getattr(state, "last_dashboard_time", 0.0) < DASHBOARD_MIN_INTERVAL_S:
        return
    state.last_dashboard_time = now
    lines = [
        "\x1b[2J\x1b[H",
        f"RoArm Teleop Dashboard [{state.arm_name}]",
        f"seq={state.last_seq}  mode={state.mode}  control_active={state.control_active}",
        f"messages={state.messages_received}  sent={state.commands_sent}  clamps={state.clamp_events}",
        f"gripper={'unknown' if state.gripper_closed is None else ('closed' if state.gripper_closed else 'open')}",
        "",
        "Current target",
        f"  X {state.target.x:8.2f} |{axis_bar(state.target.x, state.profile.min_xyz[0], state.profile.max_xyz[0])}|",
        f"  Y {state.target.y:8.2f} |{axis_bar(state.target.y, state.profile.min_xyz[1], state.profile.max_xyz[1])}|",
        f"  Z {state.target.z:8.2f} |{axis_bar(state.target.z, state.profile.min_xyz[2], state.profile.max_xyz[2])}|",
        "",
        "Clutch anchor",
        f"  X {state.control_anchor_target.x:8.2f} |{axis_bar(state.control_anchor_target.x, state.profile.min_xyz[0], state.profile.max_xyz[0])}|",
        f"  Y {state.control_anchor_target.y:8.2f} |{axis_bar(state.control_anchor_target.y, state.profile.min_xyz[1], state.profile.max_xyz[1])}|",
        f"  Z {state.control_anchor_target.z:8.2f} |{axis_bar(state.control_anchor_target.z, state.profile.min_xyz[2], state.profile.max_xyz[2])}|",
        "",
        f"Raw delta:      x={state.last_delta['x']:+.5f}  y={state.last_delta['y']:+.5f}  z={state.last_delta['z']:+.5f}",
        f"Filtered delta: x={state.filtered_delta['x']:+.5f}  y={state.filtered_delta['y']:+.5f}  z={state.filtered_delta['z']:+.5f}",
        "",
        "History",
        f"  X {sparkline(state.history_x, state.profile.min_xyz[0], state.profile.max_xyz[0])}",
        f"  Y {sparkline(state.history_y, state.profile.min_xyz[1], state.profile.max_xyz[1])}",
        f"  Z {sparkline(state.history_z, state.profile.min_xyz[2], state.profile.max_xyz[2])}",
        "",
    ]
    print("\n".join(lines), end="", flush=True)


def append_history(state: TeleopState) -> None:
    state.history_x.append(state.target.x)
    state.history_y.append(state.target.y)
    state.history_z.append(state.target.z)


def reset_delta_filter(state: TeleopState) -> None:
    state.filtered_delta = {"x": 0.0, "y": 0.0, "z": 0.0}


def apply_ema_filter(state: TeleopState, delta: dict) -> dict:
    dx = float(delta.get("x", 0.0))
    dy = float(delta.get("y", 0.0))
    dz = float(delta.get("z", 0.0))
    filtered = {
        "x": state.filtered_delta["x"] + EMA_ALPHA * (dx - state.filtered_delta["x"]),
        "y": state.filtered_delta["y"] + EMA_ALPHA * (dy - state.filtered_delta["y"]),
        "z": state.filtered_delta["z"] + EMA_ALPHA * (dz - state.filtered_delta["z"]),
    }
    state.filtered_delta = filtered
    return filtered


def handle_spray_message(
        payload: dict,
        rover_ctrl: AtlasController | None,
        rover_state: RoverDriveState) -> None:
    active = payload.get("active")
    if not isinstance(active, bool):
        print(f"[!] invalid spray state: {active!r}")
        return

    rover_state.last_spray_time = time.monotonic()
    if active == rover_state.spray_active:
        return
    aux_pct = ROVER_GRIP_AUX_PCT if active else 0
    if rover_ctrl is None:
        print("[!] spray_state received but --rover-serial is not configured")
        return
    try:
        rover_ctrl.set_aux(aux_pct)
        velocity, radius = _joy_to_drive(
            rover_state.fwd,
            rover_state.turn,
            ROVER_MAX_VEL_MM_S,
        )
        rover_ctrl.drive_raw(velocity, radius)
        rover_state.last_serial_send_time = time.monotonic()
        if active != rover_state.spray_active:
            print(f"[rover] spray={'on' if active else 'off'} aux={aux_pct}%")
        rover_state.aux_pct = aux_pct
        rover_state.spray_active = active
    except Exception as error:
        rover_state.spray_active = False
        print(f"[!] rover spray command failed: {error}")


def handle_gripper_message(
        payload: dict,
        state: TeleopState,
        ser: serial.Serial) -> None:
    closed = payload.get("closed")
    if not isinstance(closed, bool):
        print(f"[!] invalid gripper state: {closed!r}")
        return
    if state.gripper_closed == closed:
        return
    if state.m3 is not None:
        state.m3.set_gripper_closed(closed)
        state.gripper_closed = closed
        state.commands_sent += 1
        print(f"[gripper] arm={state.arm_name} closed={closed} (m3 runner)")
        return

    command = state.profile.gripper_command(closed, state.target, state.profile)
    try:
        ser.write((command + "\n").encode())
    except (OSError, serial.SerialException) as error:
        print(f"[!] {state.arm_name} gripper command failed: {error}")
        return

    state.gripper_closed = closed
    state.target.t = state.profile.gripper_closed if closed else state.profile.gripper_open
    state.control_anchor_target.t = state.target.t
    state.commands_sent += 1
    print(f"[gripper] arm={state.arm_name} closed={closed} command={command}")


def finish_relative_move(state: TeleopState) -> None:
    state.move_task = None
    state.control_active = False
    state.control_anchor_target = EeTarget(**state.target.__dict__)
    reset_delta_filter(state)


def move_reply(state: TeleopState, status: str, reason: str = "") -> None:
    result = {"type": "arm_move_result", "arm": state.arm_name,
              "request_id": state.move_request_id, "status": status, "reason": reason}
    state.move_result = result
    if state.move_reply is not None:
        try:
            state.move_reply(result)
        except (OSError, RuntimeError) as error:
            print(f"[relative_move] reply unavailable: {error}")


def cancel_relative_move(state: TeleopState) -> None:
    if state.move_task is not None:
        state.move_task.cancel()
        move_reply(state, "cancelled")
        finish_relative_move(state)


async def execute_relative_move(state: TeleopState, ser: serial.Serial,
                                path: list[EeTarget], duration: float) -> None:
    try:
        for target in path:
            ser.write((state.profile.move_command(target, state.profile) + "\n").encode())
            state.target = target
            state.commands_sent += 1
            await asyncio.sleep(duration / len(path))
        deadline = time.monotonic() + MOVE_FEEDBACK_TIMEOUT_S
        while time.monotonic() < deadline:
            actual = extract_target_from_feedback(request_feedback(ser), state.profile)
            if actual is not None and all(
                    abs(getattr(actual, axis) - getattr(state.target, axis)) <= 3.0
                    for axis in ("x", "y", "z")):
                move_reply(state, "completed")
                return
            await asyncio.sleep(0.05)
        state.move_failed = True
        move_reply(state, "failed", "feedback timeout")
    except asyncio.CancelledError:
        raise
    except Exception as error:
        state.move_failed = True
        move_reply(state, "failed", str(error))
    finally:
        if state.move_task is asyncio.current_task():
            finish_relative_move(state)


def handle_relative_move(payload: dict, state: TeleopState, ser: serial.Serial, reply=None) -> None:
    request_id = payload.get("request_id")
    def reject(reason):
        if reply is not None:
            reply({"type": "arm_move_result", "arm": state.arm_name,
                   "request_id": request_id, "status": "rejected", "reason": reason})
    if state.m3 is not None:
        reject("relative moves are not supported on the m3 yet")
        return
    if not isinstance(request_id, str) or not request_id or len(request_id) > 100:
        reject("request_id required")
        return
    if request_id == state.move_request_id:
        if reply is not None and state.move_result is not None:
            reply(state.move_result)
        return
    if state.move_task is not None or state.move_failed:
        reject("arm busy or awaiting control release")
        return
    try:
        delta = payload["delta_mm"]
        values = [float(delta[axis]) for axis in ("x", "y", "z")]
        duration = float(payload.get("duration_ms", 300)) / 1000
        if not all(math.isfinite(v) for v in values + [duration]) or not 0.1 <= duration <= 5:
            raise ValueError("invalid delta or duration")
        if math.sqrt(sum(v*v for v in values)) > 100:
            raise ValueError("relative move exceeds 100 mm")
        start = state.target
        path = [EeTarget(start.x + values[0]*i/15, start.y + values[1]*i/15,
                         start.z + values[2]*i/15, start.t) for i in range(1, 16)]
        for target in path:
            lo, hi = state.profile.min_xyz, state.profile.max_xyz
            if not (lo[0] <= target.x <= hi[0] and
                    lo[1] <= target.y <= hi[1] and
                    lo[2] <= target.z <= hi[2] and
                    math.hypot(target.x, target.y) >= state.profile.min_radial):
                raise ValueError("move exceeds workspace")
            state.profile.check_target(target)
    except (KeyError, TypeError, ValueError) as error:
        reject(str(error))
        return
    state.move_request_id = request_id
    state.move_reply = reply
    move_reply(state, "accepted")
    state.move_task = asyncio.create_task(execute_relative_move(state, ser, path, duration))


def handle_rover_drive_message(
        payload: dict,
        rover_ctrl: AtlasController | None,
        rover_state: RoverDriveState) -> None:
    try:
        fwd = int(clamp(int(payload.get("fwd", 0)), -100, 100))
        turn = int(clamp(int(payload.get("turn", 0)), -100, 100))
    except (TypeError, ValueError):
        print(f"[!] invalid rover drive payload: {payload!r}")
        return

    rover_state.commands_received += 1
    rover_state.last_command_time = time.monotonic()
    command_changed = fwd != rover_state.fwd or turn != rover_state.turn
    rover_state.fwd = fwd
    rover_state.turn = turn

    if rover_ctrl is None:
        print("[!] rover_drive received but --rover-serial is not configured")
        return

    try:
        if fwd == 0 and turn == 0:
            stop_rover(rover_ctrl, rover_state, "release")
            return

        if rover_state.active and not command_changed:
            return

        velocity, radius = _joy_to_drive(fwd, turn, ROVER_MAX_VEL_MM_S)
        rover_ctrl.drive_raw(velocity, radius)
        rover_state.last_serial_send_time = time.monotonic()
        rover_state.active = True
        if VERBOSE_STREAM_LOGS:
            print(
                f"[rover] fwd={fwd} turn={turn} velocity={velocity} radius={radius}"
            )
    except Exception as error:
        rover_state.active = False
        print(f"[!] rover command failed: {error}")


def handle_teleop_message(payload: dict, state: TeleopState, ser: serial.Serial) -> None:
    state.messages_received += 1
    if state.move_task is not None:
        return
    if state.move_failed:
        if payload.get("control_active", False):
            return
        state.move_failed = False
    delta = payload.get("delta", {})
    moved = controller_moved(delta)
    state.last_seq = int(payload.get("seq", state.last_seq))
    state.mode = str(payload.get("mode", state.mode))
    state.last_delta = {
        "x": float(delta.get("x", 0.0)),
        "y": float(delta.get("y", 0.0)),
        "z": float(delta.get("z", 0.0)),
    }

    if payload.get("recenter"):
        current_hand_angle = state.profile.home_t
        state.target = home_target_from_payload(payload, current_hand_angle, state.profile)
        state.control_anchor_target = EeTarget(
            state.target.x,
            state.target.y,
            state.target.z,
            current_hand_angle,
        )
        reset_delta_filter(state)
        if state.m3 is not None:
            state.m3.request_home()
            state.target = EeTarget(*(float(v) for v in state.m3.home_xyz_mm), current_hand_angle)
            state.control_anchor_target = EeTarget(
                state.target.x, state.target.y, state.target.z, current_hand_angle)
            state.commands_sent += 1
            return
        try:
            command = state.profile.move_command(state.target, state.profile)
        except KinematicsError as error:
            log_ik_rejection(payload, state.target, error)
            return
        ser.write((command + "\n").encode())
        state.commands_sent += 1
        state.gripper_closed = False
        if VERBOSE_STREAM_LOGS:
            print(f"[arm] recenter sent seq={payload.get('seq')} target={state.target.__dict__}")
        append_history(state)
        render_dashboard(state)
        return

    requested_control_active = bool(payload.get("control_active", False))
    if requested_control_active and not state.control_active:
        state.control_anchor_target = EeTarget(state.target.x, state.target.y, state.target.z, state.target.t)
        state.control_resume_time = time.monotonic() + RECLUTCH_HOLDOFF_S
        reset_delta_filter(state)
        if VERBOSE_STREAM_LOGS:
            print(f"[teleop] control engaged seq={payload.get('seq')} anchor_target={state.control_anchor_target.__dict__}")
    elif not requested_control_active and state.control_active:
        if VERBOSE_STREAM_LOGS:
            print(f"[teleop] control released seq={payload.get('seq')} target={state.target.__dict__}")
        state.control_anchor_target = EeTarget(state.target.x, state.target.y, state.target.z, state.target.t)
        state.control_resume_time = 0.0
        reset_delta_filter(state)

    state.control_active = requested_control_active
    if not state.control_active or not moved:
        append_history(state)
        render_dashboard(state)
        return

    filtered_delta = apply_ema_filter(state, delta)

    if time.monotonic() < state.control_resume_time:
        append_history(state)
        render_dashboard(state)
        return

    previous_target = EeTarget(state.target.x, state.target.y, state.target.z, state.target.t)
    mode = str(payload.get("mode", "xyz"))
    new_target, clamped = apply_mode(state.control_anchor_target, filtered_delta, mode, state.profile)
    if clamped:
        state.clamp_events += 1
        log_clamp(payload, previous_target, new_target, str(payload.get("mode", "xyz")))

    new_target, projected = project_to_reachable(new_target, previous_target, state.profile)
    if projected:
        state.clamp_events += 1
    new_target = limit_step(new_target, previous_target, MAX_STEP_MM)

    if same_target(previous_target, new_target):
        return

    if state.m3 is not None:
        state.m3.set_xyz_goal_mm((new_target.x, new_target.y, new_target.z))
        state.commands_sent += 1
        state.target = new_target
        append_history(state)
        render_dashboard(state)
        return

    try:
        command = state.profile.move_command(new_target, state.profile)
    except KinematicsError as error:
        state.clamp_events += 1
        log_ik_rejection(payload, new_target, error)
        return
    ser.write((command + "\n").encode())
    state.commands_sent += 1
    state.target = new_target
    if VERBOSE_STREAM_LOGS:
        print(f"[arm] seq={payload.get('seq')} target={new_target.__dict__} command={command}")
    append_history(state)
    render_dashboard(state)


def relay_command(
        raw: str,
        addr,
        serial_ports: dict[str, serial.Serial],
        states: dict[str, TeleopState],
        rover_ctrl: AtlasController | None,
        rover_state: RoverDriveState,
        reply=None) -> None:
    log_received_command(raw, addr)
    if VERBOSE_STREAM_LOGS:
        print(f"[>] data received from {addr}: {raw!r}")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[!] invalid JSON from {addr}: {e}")
        return

    payload_type = payload.get("type")
    if payload_type == "rover_drive":
        handle_rover_drive_message(payload, rover_ctrl, rover_state)
        return
    if payload_type == "spray_state":
        handle_spray_message(payload, rover_ctrl, rover_state)
        return

    arm_name = str(payload.get("arm", "right")).lower()
    ser = serial_ports.get(arm_name)
    state = states.get(arm_name)
    if ser is None or state is None:
        print(f"[!] arm {arm_name!r} is not configured")
        return

    if payload_type == "arm_move_relative":
        handle_relative_move(payload, state, ser, reply)
    elif payload_type == "arm_move_cancel":
        if payload.get("request_id") == state.move_request_id:
            cancel_relative_move(state)
    elif payload_type == "gripper_state":
        handle_gripper_message(payload, state, ser)
    elif payload_type == "cup":
        if state.m3 is not None:
            # The app reports the stick as pushed right = positive; pushing right opens the cup
            # (lower angle) and left closes it, so flip the sign here.
            state.m3.set_cup_rate(-float(payload.get("x", 0.0)))
    elif payload_type == "teleop_delta":
        handle_teleop_message(payload, state, ser)
    elif payload_type == "quest_pose":
        if state.m3 is None:
            print(f"[!] quest_pose needs an m3 arm; {arm_name!r} is {state.profile.name}")
        else:
            state.m3.on_quest_pose(payload)
            pressed = bool(payload.get("approach", False))
            if pressed and not APPROACH_PRESSED.get(arm_name) and APPROACH is not None:
                if time.monotonic() - APPROACH.last_trigger > 1.0:      # the other hand's copy of one press
                    print(f"[approach] button pressed ({arm_name})")
                    if not APPROACH.enabled:
                        print("[approach] ignored: server not started with --approach")
                    elif APPROACH.trigger() is None:
                        print("[approach] ignored (already moving)")
            APPROACH_PRESSED[arm_name] = pressed
            drop = bool(payload.get("dropoff", False))
            if drop and not DROPOFF_PRESSED.get(arm_name) and APPROACH is not None:
                if time.monotonic() - APPROACH.last_trigger > 1.0:
                    print(f"[dropoff] button pressed ({arm_name})")
                    if not APPROACH.enabled:
                        print("[dropoff] ignored: server not started with --approach")
                    elif APPROACH.trigger_dropoff() is None:
                        print("[dropoff] ignored (already moving)")
            DROPOFF_PRESSED[arm_name] = drop
    else:
        print(f"[!] unsupported payload type from {addr}: {payload_type!r}")


async def push_arm_status(writer: asyncio.StreamWriter, states: dict[str, TeleopState]) -> None:
    """Tell the headset when an arm is at the edge of its workspace (it buzzes that controller)."""
    last: dict[str, bool] = {}
    last_sent = 0.0
    while True:
        await asyncio.sleep(0.03)
        now = time.monotonic()
        for name, st in states.items():
            if st.m3 is None:
                continue
            edge = bool(st.m3.at_edge)
            if edge != last.get(name, False) or (edge and now - last_sent > 1.0):
                writer.write((json.dumps({"type": "arm_status", "arm": name, "edge": edge}) + "\n").encode())
                if edge != last.get(name, False):
                    print(f"[edge] {name} {'ON ' if edge else 'off'} {st.m3.edge_debug}")
                last[name] = edge
                last_sent = now


async def handle_raw_client(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        serial_ports: dict[str, serial.Serial],
        states: dict[str, TeleopState],
        rover_ctrl: AtlasController | None,
        rover_state: RoverDriveState) -> None:
    addr = writer.get_extra_info("peername")
    print(f"[+] new connection from {addr}")
    status_task = asyncio.create_task(push_arm_status(writer, states))
    try:
        while True:
            line = await reader.readline()
            if not line:
                break
            relay_command(
                line.decode().strip(),
                addr,
                serial_ports,
                states,
                rover_ctrl,
                rover_state,
                lambda result: writer.write((json.dumps(result) + "\n").encode()),
            )
    except (ConnectionResetError, asyncio.IncompleteReadError):
        pass
    finally:
        status_task.cancel()
        for state in states.values():
            cancel_relative_move(state)
        if rover_state.active or rover_state.spray_active or rover_state.aux_pct != 0:
            stop_rover(rover_ctrl, rover_state, "disconnect")
        writer.close()
        print(f"[-] disconnected {addr}")


async def run_raw(
        host: str,
        port: int,
        serial_ports: dict[str, serial.Serial],
        states: dict[str, TeleopState],
        rover_ctrl: AtlasController | None,
        rover_state: RoverDriveState) -> None:
    print(f"Raw TCP server listening on {host}:{port}")
    server = await asyncio.start_server(
        lambda r, w: handle_raw_client(
            r, w, serial_ports, states, rover_ctrl, rover_state
        ), host, port
    )
    watchdog_task = asyncio.create_task(rover_watchdog(rover_ctrl, rover_state))
    try:
        async with server:
            await server.serve_forever()
    finally:
        watchdog_task.cancel()


async def handle_ws_client(
        ws,
        serial_ports: dict[str, serial.Serial],
        states: dict[str, TeleopState],
        rover_ctrl: AtlasController | None,
        rover_state: RoverDriveState) -> None:
    addr = ws.remote_address
    print(f"[+] new connection from {addr}")
    try:
        async for message in ws:
            relay_command(
                message, addr, serial_ports, states, rover_ctrl, rover_state,
                lambda result: asyncio.create_task(ws.send(json.dumps(result)))
            )
    except websockets.ConnectionClosed:
        pass
    finally:
        for state in states.values():
            cancel_relative_move(state)
        if rover_state.active or rover_state.spray_active or rover_state.aux_pct != 0:
            stop_rover(rover_ctrl, rover_state, "disconnect")
        print(f"[-] disconnected {addr}")


async def run_ws(
        host: str,
        port: int,
        serial_ports: dict[str, serial.Serial],
        states: dict[str, TeleopState],
        rover_ctrl: AtlasController | None,
        rover_state: RoverDriveState,
        ssl_ctx=None) -> None:
    scheme = "wss" if ssl_ctx else "ws"
    print(f"WebSocket server listening on {scheme}://{host}:{port}")
    watchdog_task = asyncio.create_task(rover_watchdog(rover_ctrl, rover_state))
    try:
        async with websockets.serve(
                lambda ws: handle_ws_client(
                    ws, serial_ports, states, rover_ctrl, rover_state
                ),
                host,
                port,
                ssl=ssl_ctx):
            await asyncio.Future()
    finally:
        watchdog_task.cancel()


async def rover_watchdog(
        rover_ctrl: AtlasController | None,
        rover_state: RoverDriveState) -> None:
    while True:
        await asyncio.sleep(0.05)
        if (
            rover_state.active and
            time.monotonic() - rover_state.last_command_time > ROVER_WATCHDOG_S
        ):
            stop_rover(rover_ctrl, rover_state, "watchdog")
        elif (
            rover_state.spray_active and
            time.monotonic() - rover_state.last_spray_time > ROVER_WATCHDOG_S
        ):
            stop_spray(rover_ctrl, rover_state, "watchdog")
        elif (
            rover_ctrl is not None and
            (rover_state.active or rover_state.aux_pct != 0) and
            time.monotonic() - rover_state.last_serial_send_time >= ROVER_SERIAL_REFRESH_S
        ):
            try:
                velocity, radius = _joy_to_drive(
                    rover_state.fwd,
                    rover_state.turn,
                    ROVER_MAX_VEL_MM_S,
                )
                rover_ctrl.drive_raw(velocity, radius)
                rover_state.last_serial_send_time = time.monotonic()
            except Exception as error:
                print(f"[!] rover serial refresh failed: {error}")


def initialize_m3_arm(name: str, ser: serial.Serial, profile: ArmProfile,
                      teleop_cfg: M3TeleopConfig, opts: M3ArmOptions) -> TeleopState:
    """Start the joint-level runner; it takes over the serial port from here on."""
    arm = M3Arm(name, ser, teleop_cfg, opts)
    arm.start()
    hx, hy, hz = (float(v) for v in arm.home_xyz_mm)
    profile = dataclasses.replace(profile, home=(hx, hy, hz))
    state = TeleopState(name, profile)
    state.m3 = arm
    state.gripper_closed = False
    print(f"[init] {name} m3 ready: start pose xyz=({hx:.0f}, {hy:.0f}, {hz:.0f}) mm, "
          f"send {opts.send_hz:.0f} Hz, feedback {opts.feedback_hz:.0f} Hz, angles={opts.resolution}")
    return state


def initialize_arm(name: str, ser: serial.Serial, profile: ArmProfile) -> TeleopState:
    if profile.home_from_firmware:
        return initialize_arm_from_firmware_home(name, ser, profile)
    state = TeleopState(name, profile)
    # T:100 uses the firmware's fixed joint home, not our configured XYZ home.
    command = json.loads(profile.move_command(state.target, profile))
    command["spd"] = HOME_JOINT_SPEED
    send_json(ser, command)
    state.commands_sent += 1
    deadline = time.monotonic() + HOME_FEEDBACK_TIMEOUT_S
    last_feedback = None
    while time.monotonic() < deadline:
        feedback_target = extract_target_from_feedback(request_feedback(ser), profile)
        if feedback_target is not None:
            last_feedback = feedback_target
        if feedback_target is not None and all(
                abs(getattr(feedback_target, axis) - getattr(state.target, axis)) <= 3.0
                for axis in ("x", "y", "z")):
            state.gripper_closed = False
            print(f"[init] {name} arm home reached target={state.target.__dict__}")
            append_history(state)
            render_dashboard(state)
            return state
        time.sleep(0.05)
    requested_home = state.target
    if last_feedback is not None:
        state.target = last_feedback
        state.control_anchor_target = EeTarget(**last_feedback.__dict__)
        print(f"[init] {name} home not confirmed within {HOME_FEEDBACK_TIMEOUT_S}s; "
              f"requested={requested_home.__dict__} feedback={last_feedback.__dict__}; "
              "keeping arm connected and anchoring control to feedback")
    else:
        print(f"[init] {name} home feedback unavailable after {HOME_FEEDBACK_TIMEOUT_S}s; "
              f"keeping arm connected with unconfirmed target={requested_home.__dict__}")
    state.gripper_closed = False
    append_history(state)
    render_dashboard(state)
    return state


def initialize_arm_from_firmware_home(name: str, ser: serial.Serial, profile: ArmProfile) -> TeleopState:
    """Models whose XYZ home we do not know: use the firmware's own home pose."""
    send_json(ser, {"T": 100})
    time.sleep(HOME_FEEDBACK_TIMEOUT_S / 2)
    deadline = time.monotonic() + HOME_FEEDBACK_TIMEOUT_S
    feedback = None
    while feedback is None and time.monotonic() < deadline:
        feedback = extract_target_from_feedback(request_feedback(ser), profile)
    if feedback is None:
        raise RuntimeError(f"{name}: no feedback after firmware home; cannot determine {profile.name} home pose")
    profile = dataclasses.replace(profile, home=(feedback.x, feedback.y, feedback.z), home_t=feedback.t)
    state = TeleopState(name, profile)
    state.gripper_closed = False
    print(f"[init] {name} {profile.name} firmware home={profile.home} gripper={profile.home_t}")
    append_history(state)
    render_dashboard(state)
    return state


def main():
    global COMMAND_LOG_FILE, EMA_ALPHA, MAX_STEP_MM, JOINT_SPD, JOINT_ACC
    parser = argparse.ArgumentParser(description="RoArm teleop socket server")
    parser.add_argument("--socket-type", choices=["raw", "ws", "wss"], default="ws")
    parser.add_argument("--port", type=int, default=LISTEN_PORT)
    parser.add_argument(
        "--serial",
        dest="right_serial",
        type=str,
        default=None,
        help="right-arm serial device; omit for rover-only operation",
    )
    parser.add_argument(
        "--left-serial",
        type=str,
        default=None,
        help="left-arm serial device; omit for right-arm-only operation",
    )
    parser.add_argument("--baud", type=int, default=BAUD_RATE)
    parser.add_argument("--ema-alpha", type=float, default=EMA_ALPHA,
                        help="teleop delta smoothing, 0<a<=1 (1 = off)")
    parser.add_argument("--max-step-mm", type=float, default=MAX_STEP_MM,
                        help="max target travel per teleop message, 0 = unlimited")
    parser.add_argument("--joint-spd", type=int, default=JOINT_SPD)
    parser.add_argument("--joint-acc", type=int, default=JOINT_ACC,
                        help="firmware acceleration for joint moves (0 = max)")
    parser.add_argument("--arm-model", choices=sorted(ARM_PROFILES), default="m2",
                        help="arm model for both arms unless overridden below")
    parser.add_argument("--right-arm-model", choices=sorted(ARM_PROFILES), default=None)
    parser.add_argument("--left-arm-model", choices=sorted(ARM_PROFILES), default=None)
    g = parser.add_argument_group("RoArm-M3 VR teleop (used with --arm-model m3 / --*-arm-model m3)")
    g.add_argument("--m3-send-hz", type=float, default=30.0, help="joint command rate to the arm")
    g.add_argument("--m3-feedback-hz", type=float, default=15.0,
                   help="T:105 poll rate (0 = off); the arm answers in ~50 ms, so at most ~19")
    g.add_argument("--m3-mount-pitch-deg", type=float, default=0.0,
                   help="how the arm bases are mounted: 0 = flat on the table, 90 = rolled forward so the "
                        "arm's front points down (arms hanging from a bar). Both arms; see m3_mount.py")
    g.add_argument("--m3-base-height-mm", type=float, default=0.0,
                   help="height of the base plate centre above the table (used by --approach)")
    g.add_argument("--m3-base-x-mm", type=float, default=0.0,
                   help="how far FORWARD of the table-frame origin (where the calibration marks were measured "
                        "from) the bases are; negative if they are behind it (used by --approach)")
    g.add_argument("--m3-home-deg", default=None, metavar="B,S,E,T,R",
                   help="go-home pose, degrees (default: the folded pose, made for an upright arm)")
    g.add_argument("--approach-max-tilt-deg", type=float, default=None,
                   help="how far from straight down the gripper may be at the end (default 10, "
                        "or 35 when the bases are tilted)")
    g.add_argument("--approach", action="store_true",
                   help="let the headset's approach buttons (right B + left Y together) move both arms "
                        "above the tomato the detector reports. Needs --joint-port and two M3 arms")
    g.add_argument("--approach-spacing-mm", type=float, default=390.0, help="base to base distance")
    g.add_argument("--approach-hover-mm", type=float, default=125.0, help="tool tip height above the tomato")
    g.add_argument("--approach-forward-mm", type=float, default=0.0,
                   help="shift the hover point this far forward (table x) of the detected tomato")
    g.add_argument("--basket-forward-mm", type=float, default=450.0,
                   help="basket distance straight ahead of the right arm's base (used by the drop-off)")
    g.add_argument("--basket-side-mm", type=float, default=0.0,
                   help="basket offset to the left of the right arm's base (negative = right)")
    g.add_argument("--basket-z-mm", type=float, default=150.0, help="top of the basket's rim above the table")
    g.add_argument("--basket-clearance-mm", type=float, default=100.0,
                   help="the cup's tool point stops this far above the rim")
    g.add_argument("--approach-speed-dps", type=float, default=42.0,
                   help="joint speed cap for the approach and the basket drop-off (default 42 deg/s; "
                        "the wire speed limit is about 44, so raise --m3-spd as well to go faster)")
    g.add_argument("--dropoff-speed-dps", type=float, default=60.0,
                   help="joint speed cap for the basket drop-off (default 60 deg/s; the arm's wire speed is "
                        "raised to match only while it moves)")
    g.add_argument("--approach-side-mm", type=float, default=50.0,
                   help="each arm stops this far to its own side of the tomato")
    g.add_argument("--m3-no-home-on-start", action="store_true",
                   help="leave the arms where they are at startup (default: they move to the home pose)")
    g.add_argument("--m3-spd", type=float, default=None, help="wire speed (default = SDK 500)")
    g.add_argument("--m3-acc", type=float, default=None, help="wire acceleration (default = SDK 50)")
    g.add_argument("--m3-angle-format", choices=["float", "round", "int"], default="float",
                   help="how joint degrees are written; 'int' is the proven 1-degree path")
    g.add_argument("--m3-gripper-wire", choices=["same", "inverted"], default="same",
                   help="gripper feedback vs command convention; find it with m3_link_test.py")
    g.add_argument("--m3-scale", type=float, default=1.5, help="hand-to-arm motion gain")
    g.add_argument("--m3-precision", type=float, default=0.3, help="gain multiplier while precision is held")
    g.add_argument("--m3-coupled-ik", action="store_true",
                   help="use the older coupled IK (wrist helps position) instead of the decoupled one "
                        "(base/shoulder/elbow own position, wrist owns orientation)")
    g.add_argument("--m3-wrist-hold", action="store_true",
                   help="stages 3-4: keep the gripper's world orientation through the IK (older) "
                        "instead of the wrist copying your hand's pitch/roll directly")
    g.add_argument("--m3-rot-limit", type=float, default=1.5,
                   help="rad the orientation target may run ahead of the arm's measured orientation")
    g.add_argument("--m3-record-dir", type=Path, default=Path(__file__).resolve().parent / "teleop_logs",
                   help="where teleop session recordings (controller 6 DoF, arm commands, feedback) go")
    g.add_argument("--m3-no-record", action="store_true", help="do not record the teleop session")
    g.add_argument("--m3-no-orientation", action="store_true", help="position only, ignore controller rotation")
    g.add_argument("--m3-link-limit", type=float, default=0.06,
                   help="how far (m) your hand may run ahead of the arm before the clutch slips. "
                        "Smaller = the arm stops sooner when you stop, but fast flicks lose travel")
    g.add_argument("--m3-stage", type=int, choices=[1, 2, 3, 4, 5], default=1,
                   help="learning stage: 1 position only, slow; 2 position only; 3 + wrist pitch; "
                        "4 + wrist roll; 5 full orientation tracking")
    g.add_argument("--m3-gripper-open-deg", type=float, default=165.0,
                   help="firmware gripper angle when open, for both arms unless a per-arm option "
                        "overrides it (default 165; a negative open or closed value leaves that "
                        "arm's gripper alone)")
    g.add_argument("--m3-gripper-closed-deg", type=float, default=195.0,
                   help="firmware gripper angle when closed, for both arms unless a per-arm "
                        "option overrides it (default 195)")
    g.add_argument("--m3-grip-deg", type=float, default=178.0,
                   help="gripper angle the grip button goes to when pressed (release opens it); the "
                        "thumbstick adjusts from there. A negative value = go to the closed end (default 178)")
    g.add_argument("--m3-cup-speed", type=float, default=0.5,
                   help="thumbstick left/right changes the gripper angle by this fraction of its range "
                        "per second at full push (default 0.5, so about 2 s end to end)")
    for side in ("right", "left"):
        g.add_argument(f"--m3-{side}-gripper-open-deg", type=float, default=None,
                       help=f"{side} arm only: open angle (overrides --m3-gripper-open-deg)")
        g.add_argument(f"--m3-{side}-gripper-closed-deg", type=float, default=None,
                       help=f"{side} arm only: closed angle (overrides --m3-gripper-closed-deg)")
    parser.add_argument("--arm-config", type=str, default=None,
                        help="JSON file of per-model profile overrides, e.g. {\"m3\": {\"min_radial\": 60}}")
    parser.add_argument(
        "--rover-serial",
        type=str,
        default=None,
        help="Atlas rover serial device; omit to disable rover driving",
    )
    parser.add_argument("--rover-baud", type=int, default=115200)
    parser.add_argument(
        "--command-log",
        type=Path,
        default=Path("logs/roarm_socket_commands.jsonl"),
        help="append every received command to this JSONL file",
    )
    parser.add_argument("--joint-port", type=int, default=0,
                        help="localhost port publishing joint state for recording (0 = off)")
    parser.add_argument("--joint-hz", type=float, default=30.0, help="joint state publish rate")
    parser.add_argument("--joint-commands", action="store_true",
                        help="LIVE: move the arms from joint targets on --joint-port (replay/policy)")
    parser.add_argument("--cert", type=str, default=None)
    parser.add_argument("--key", type=str, default=None)
    args = parser.parse_args()
    if not 0.0 < args.ema_alpha <= 1.0:
        parser.error("--ema-alpha must be in (0, 1]")
    EMA_ALPHA, MAX_STEP_MM = args.ema_alpha, args.max_step_mm
    JOINT_SPD, JOINT_ACC = args.joint_spd, args.joint_acc
    if "m3" in (args.arm_model, args.right_arm_model, args.left_arm_model) and not args.m3_no_record:
        rec = m3_recorder.start(args.m3_record_dir, {
            "argv": sys.argv[1:], "scale": args.m3_scale, "precision_factor": args.m3_precision,
            "stage": args.m3_stage, "link_limit": args.m3_link_limit,
            "decoupled_ik": not args.m3_coupled_ik, "send_hz": args.m3_send_hz,
            "feedback_hz": args.m3_feedback_hz, "no_orientation": args.m3_no_orientation,
            "note": "all t values: seconds on the server's monotonic clock since mono_origin"})
        print(f"[rec] recording teleop session to {rec.path}")

    args.command_log.parent.mkdir(parents=True, exist_ok=True)
    COMMAND_LOG_FILE = args.command_log.open("a", encoding="utf-8")
    print(f"Logging received commands to {args.command_log}")

    if args.socket_type == "wss":
        if not (args.cert and args.key):
            parser.error("--cert and --key are required for --socket-type wss")
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(args.cert, args.key)
    else:
        if args.cert or args.key:
            parser.error("--cert / --key are only used with --socket-type wss")
        ssl_ctx = None

    serial_paths = {}
    if args.right_serial:
        serial_paths["right"] = args.right_serial
    if args.left_serial:
        serial_paths["left"] = args.left_serial

    serial_ports = {}
    for name, path in serial_paths.items():
        print(f"Opening {name} arm serial {path} @ {args.baud}")
        try:
            serial_ports[name] = serial.Serial(path, args.baud, timeout=0.05)
        except (OSError, serial.SerialException) as error:
            print(f"[!] {name} arm unavailable on {path}: {error}")

    def gripper_angles(side: str) -> tuple[float | None, float | None]:
        """Per-arm open/closed gripper angles; a negative value leaves that gripper alone."""
        opened = getattr(args, f"m3_{side}_gripper_open_deg")
        closed = getattr(args, f"m3_{side}_gripper_closed_deg")
        opened = args.m3_gripper_open_deg if opened is None else opened
        closed = args.m3_gripper_closed_deg if closed is None else closed
        result = (opened, closed) if opened >= 0 and closed >= 0 else (None, None)
        print(f"[gripper] {side} arm: open {result[0]} deg, closed {result[1]} deg, grip button -> "
              f"{args.m3_grip_deg if args.m3_grip_deg >= 0 else 'closed end'} deg")
        return result

    mounted = abs(args.m3_mount_pitch_deg) > 1e-6
    mount_calibration = (calibration_for_mount(DEFAULT_R_CALIB, args.m3_mount_pitch_deg)
                         if mounted else [row[:] for row in DEFAULT_R_CALIB])
    home_q_rad = (None if args.m3_home_deg is None
                  else [math.radians(float(v)) for v in args.m3_home_deg.split(",")])
    if home_q_rad is not None and len(home_q_rad) != 5:
        sys.exit("--m3-home-deg needs 5 numbers: base,shoulder,elbow,wrist_tilt,wrist_roll")
    if mounted:
        print(f"[mount] arm bases tilted {args.m3_mount_pitch_deg:g} deg, {args.m3_base_height_mm:g} mm above the table, "
              f"{args.m3_base_x_mm:g} mm forward of the table origin. "
              "Check VR direction mapping with the arms powered and a hand on the switch.")
        if args.m3_home_deg is None:
            print("[mount] home is the default folded pose (shoulder -90, elbow 180): the arms will move "
                  "there at startup. Pass --m3-no-home-on-start to leave them where they are.")
    states = {}
    if serial_ports:
        time.sleep(2)
    for name, ser in list(serial_ports.items()):
        try:
            model = (args.right_arm_model if name == "right" else args.left_arm_model) or args.arm_model
            profile = load_arm_profile(model, args.arm_config)
            if not profile.verified:
                print(f"[!] {name}: profile {model} is UNVERIFIED against hardware; "
                      "check its limits and command layout before driving the arm")
            if profile.name == "m3":
                from m3_link import DEFAULT_ACC_WIRE, DEFAULT_SPD_WIRE
                grip_range = gripper_angles(name)
                states[name] = initialize_m3_arm(
                    name, ser, profile,
                    M3TeleopConfig(
                        r_calib=mount_calibration, home_q_rad=home_q_rad,
                        scale=args.m3_scale, precision_factor=args.m3_precision,
                        use_orientation=not args.m3_no_orientation, stage=args.m3_stage,
                        pos_reach_limit=args.m3_link_limit,
                        rot_reach_limit=args.m3_rot_limit, wrist_direct=not args.m3_wrist_hold,
                        ik=IkConfig(decoupled=not args.m3_coupled_ik),
                        cup_speed_per_s=args.m3_cup_speed,
                        grip_press_wire_deg=args.m3_grip_deg if args.m3_grip_deg >= 0 else None,
                        gripper_open_wire_deg=grip_range[0],
                        gripper_closed_wire_deg=grip_range[1]),
                    M3ArmOptions(
                        send_hz=args.m3_send_hz, feedback_hz=args.m3_feedback_hz,
                        home_on_start=not args.m3_no_home_on_start,
                        spd=args.m3_spd if args.m3_spd is not None else DEFAULT_SPD_WIRE,
                        acc=args.m3_acc if args.m3_acc is not None else DEFAULT_ACC_WIRE,
                        resolution=args.m3_angle_format, gripper_wire=args.m3_gripper_wire))
            else:
                states[name] = initialize_arm(name, ser, profile)
        except Exception as error:
            print(f"[!] {name} arm initialization failed: {error}")
            try:
                ser.close()
            except Exception:
                pass
            del serial_ports[name]
    if not serial_ports:
        print("[init] no robot arms connected; continuing in rover-only mode")
    rover_context = None
    rover_ctrl = None
    rover_state = RoverDriveState()
    if args.rover_serial:
        rover_context = AtlasController(
            port=args.rover_serial,
            baud=args.rover_baud,
        ).connect()
        rover_ctrl = rover_context.__enter__()

    global APPROACH
    if all(name in states and states[name].m3 is not None for name in ("left", "right")):
        APPROACH = m3_approach.ApproachController(states, m3_approach.ApproachConfig(
            spacing_mm=args.approach_spacing_mm, hover_mm=args.approach_hover_mm, forward_mm=args.approach_forward_mm,
            right_gripper_wire_deg=(args.m3_grip_deg if args.m3_grip_deg >= 0
                                    else gripper_angles("right")[1]),
            side_mm=args.approach_side_mm, speed_dps=args.approach_speed_dps, dropoff_speed_dps=args.dropoff_speed_dps,
            mount_pitch_deg=args.m3_mount_pitch_deg,
            basket_forward_mm=args.basket_forward_mm, basket_side_mm=args.basket_side_mm,
            basket_z_mm=args.basket_z_mm, basket_clearance_mm=args.basket_clearance_mm,
            base_height_mm=args.m3_base_height_mm, base_x_mm=args.m3_base_x_mm,
            max_tilt_deg=(args.approach_max_tilt_deg if args.approach_max_tilt_deg is not None
                          else (35.0 if mounted else 10.0))))
        APPROACH.enabled = args.approach
        print(f"[approach] {'ENABLED: buttons will move both arms' if args.approach else 'planning only (dry runs); start with --approach to move'}")
    elif args.approach:
        print("[!] --approach needs both the left and the right M3 arm; it is off")

    async def serve_all():
        if args.socket_type == "raw":
            main_server = run_raw(
                LISTEN_HOST, args.port, serial_ports, states, rover_ctrl, rover_state)
        else:
            main_server = run_ws(
                LISTEN_HOST, args.port, serial_ports, states, rover_ctrl, rover_state, ssl_ctx)
        if args.joint_port:
            await asyncio.gather(main_server, m3_joint_port.serve(
                args.joint_port, states, args.joint_hz, args.joint_commands, APPROACH))
        else:
            await main_server

    try:
        asyncio.run(serve_all())
    except KeyboardInterrupt:
        print("\nShutting down.")
        for name, state in states.items():
            print(
                f"Summary [{name}]: received={state.messages_received} "
                f"sent={state.commands_sent} clamps={state.clamp_events}"
            )
    finally:
        if rover_context is not None:
            rover_context.__exit__(None, None, None)
        for state in states.values():
            if state.m3 is not None:
                state.m3.stop()
        for ser in serial_ports.values():
            ser.close()
        if COMMAND_LOG_FILE is not None:
            COMMAND_LOG_FILE.close()
            COMMAND_LOG_FILE = None


if __name__ == "__main__":
    main()
