"""Move both RoArm-M3 arms to hover over a spot on the table, on a headset button press.

A separate process (the tomato detector in roarm-imitation-learning) tells the server where the
tomato is, in table coordinates. When the operator presses the approach buttons, each arm moves
to a point above the tomato, gripper pointing down, and stops. The operator then takes over with
the clutch as usual (a clutch squeeze also aborts the move).

Table frame, millimetres: x forward (the way the arms face), y left, z up, with its origin on the
table at the point the calibration marks were measured from. The bases are `spacing_mm` apart
(left at +y, centred on y = 0), `base_x_mm` forward of the origin, `base_height_mm` above the table,
each turned by `mount_pitch_deg` (see m3_mount.py: 0 = flat on the table, 90 = rolled forward so the
arm's front points down at the table).

What it checks before moving (all with the server's own arm model):
  * the spot is reachable by BOTH arms with the gripper within `max_tilt_deg` of straight down,
  * the joint-space path stays above `min_height_mm` (tool tip and wrist) and the two arms'
    tips and wrists stay `min_gap_mm` apart,
and refuses otherwise. It does NOT check for objects on the table: the operator watches the move.

Joint goals go through M3ArmTeleop.set_joint_goal, so the existing joint speed cap applies and any
clutch squeeze wins.
"""

from __future__ import annotations

import asyncio
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import mujoco
import numpy as np

from m3_kinematics import HOME_Q_RAD, M3Kinematics
from m3_mount import mount_matrix

ARMS = ("left", "right")
DEG = math.pi / 180.0

# Tool frame at the arm's zero pose: y axis is the way the gripper points. "Straight down" with the
# gripper's x axis along the arm's left: columns x=(0,1,0) y=(0,0,-1) z=(-1,0,0).
_DOWN = np.column_stack(((0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)))


@dataclass
class ApproachConfig:
    spacing_mm: float = 390.0       # base to base
    mount_pitch_deg: float = 0.0    # 0 flat on the table, 90 rolled forward (arm front points down)
    base_height_mm: float = 0.0     # base plate centre above the table
    base_x_mm: float = 0.0          # how far forward of the table-frame origin the bases are
    hover_mm: float = 125.0         # tool tip height above the tomato's centre
    forward_mm: float = 0.0         # shift the hover point this far forward of the tomato (table x)
    side_mm: float = 50.0           # each arm stops this far to its own side of the tomato
    tomato_z_mm: float = 25.0       # tomato centre above the table
    min_height_mm: float = 30.0     # lowest the tool tip or wrist may be on the way
    min_gap_mm: float = 80.0        # closest the two arms' tips (or wrists) may come
    keep_roll_arms: tuple = ("left", "right")   # these arms keep the wrist roll at roll_default_deg
    roll_default_deg: float = 0.0
    max_roll_dev_deg: float = 8.0
    max_tilt_deg: float = 10.0      # gripper may be this far from straight down at the end
    basket_forward_mm: float = 450.0   # basket, straight ahead of the right arm's base (table x)
    basket_side_mm: float = 0.0        # ... plus this far to the left of the right base (table y)
    basket_z_mm: float = 150.0         # top of the basket's rim above the table
    basket_clearance_mm: float = 100.0 # the cup's tool point stops this far above the rim
    carry_tilt_deg: float | None = -60.0  # wrist tilt held at this angle (absolute) over the basket; None = hold the cup attitude
    carry_roll_deg: float = 90.0       # wrist roll turned this much (from where it is) before the carry
    dump_roll_deg: float = -120.0      # then turned this much more over the basket to tip the cup
    right_gripper_wire_deg: float | None = None   # right gripper angle during the approach (None = open)
    max_target_age_s: float = 2.0   # detector report must be this fresh
    speed_dps: float = 42.0         # joint speed cap for the approach and drop-off (deg/s); the arm's own
                                    # wire speed limit is about 44, above that --m3-spd must be raised too
    dropoff_speed_dps: float = 60.0  # joint speed cap for the basket drop-off (the wire speed is raised to match)
    speed_fraction: float = 0.6     # average speed as a fraction of the joint cap
    min_leg_s: float = 1.5
    seeds: tuple = field(default_factory=lambda: tuple(
        (s, e, t) for s in (-20, 20, 50, -60) for e in (80, 40, 120) for t in (45, 0, 80)))


@dataclass
class Plan:
    ok: bool
    reason: str = ""
    legs: list = field(default_factory=list)       # [(q_start{arm}, q_end{arm}, seconds)], radians
    end_tool_mm: dict = field(default_factory=dict)  # arm -> tool tip in the table frame
    tilt_deg: dict = field(default_factory=dict)
    total_s: float = 0.0


def base_offset_mm(arm: str, cfg: ApproachConfig) -> np.ndarray:
    """Where the arm's base origin is in the table frame."""
    return np.array([cfg.base_x_mm, cfg.spacing_mm / 2 if arm == "left" else -cfg.spacing_mm / 2,
                     cfg.base_height_mm])


def arm_to_table(arm: str, arm_mm, cfg: ApproachConfig) -> np.ndarray:
    return base_offset_mm(arm, cfg) + mount_matrix(cfg.mount_pitch_deg) @ np.asarray(arm_mm, float)


def table_to_arm(arm: str, table_mm, cfg: ApproachConfig) -> np.ndarray:
    return mount_matrix(cfg.mount_pitch_deg).T @ (np.asarray(table_mm, float) - base_offset_mm(arm, cfg))


def smoothstep(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


def _tilt_from_down_deg(kin: M3Kinematics, q, cfg: ApproachConfig) -> float:
    """Angle between the way the gripper points and straight down in the room."""
    _, rot = kin.fk_matrix(q)
    down_in_arm = mount_matrix(cfg.mount_pitch_deg).T @ np.array([0.0, 0.0, -1.0])
    return math.degrees(math.acos(float(np.clip(rot[:, 1] @ down_in_arm, -1.0, 1.0))))


def solve_hover(kin: M3Kinematics, target_arm_mm, cfg: ApproachConfig, keep_roll: bool = False):
    """Joint angles (sim convention, rad) putting the tool tip at target_arm_mm (arm base frame),
    gripper pointing straight down in the room, or (None, reason)."""
    x, y, z = target_arm_mm
    if math.hypot(x, y) < 100.0 and abs(z) < 100.0:
        return None, "too close to the arm base"
    mount = mount_matrix(cfg.mount_pitch_deg)
    base_yaw = math.atan2(y, x)           # base joint angle that faces the target, in the arm frame
    upright = abs(cfg.mount_pitch_deg) < 1e-6
    # The gripper's turn about its own pointing direction is set by the wrist roll and cannot be
    # chosen freely with 5 joints, so try several and keep the best.
    turns = [base_yaw] if upright else [0.0, 45 * DEG, -45 * DEG, 90 * DEG, -90 * DEG, 135 * DEG, -135 * DEG, math.pi]
    goal = np.asarray(target_arm_mm, float) / 1000.0
    roll0 = cfg.roll_default_deg * DEG

    def roll_dev(q) -> float:
        return abs((q[4] - roll0 + math.pi) % (2.0 * math.pi) - math.pi)

    def attempt(turn, q0):
        c, s = math.cos(turn), math.sin(turn)
        rot_world = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ _DOWN
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (mount.T @ rot_world).flatten())
        result = kin.solve(q0, goal, quat, iters=300, tol_m=5e-4)
        err_mm = result.pos_error_m * 1000.0
        tilt_err = _tilt_from_down_deg(kin, result.q, cfg)
        roll_err = math.degrees(roll_dev(result.q)) if keep_roll else 0.0
        # a wrist roll away from its default counts heavily, so such solutions only win as a last resort
        return (err_mm + tilt_err + 2.0 * roll_err, result, err_mm, tilt_err, roll_err, turn)

    def good(c):
        return c[2] < 1.0 and c[3] < 3.0 and not c[1].at_limit and (not keep_roll or c[4] < 3.0)

    best = None
    for turn in turns:
        for sh, el, tilt in cfg.seeds:
            c = attempt(turn, np.array([base_yaw, sh * DEG, el * DEG, tilt * DEG, roll0]))
            if best is None or c[0] < best[0]:
                best = c
            if good(c):
                break
        else:
            continue
        break
    # Turning the gripper about its pointing direction moves the wrist roll by the same amount, so
    # walk the requested turn until the roll is back at its default.
    if keep_roll and best is not None and not good(best):
        for _ in range(3):
            if best[4] < 3.0:
                break
            off = best[1].q[4] - roll0
            for sign in (1.0, -1.0):
                c = attempt(best[5] + sign * off, best[1].q)
                if c[0] < best[0]:
                    best = c
    _, result, err_mm, tilt_err, roll_err, _ = best
    if err_mm > 3.0:
        return None, f"out of reach ({err_mm:.0f} mm short)"
    if tilt_err > cfg.max_tilt_deg or result.at_limit:
        return None, f"cannot point the gripper down there (off by {tilt_err:.0f} deg)"
    if keep_roll and roll_err > cfg.max_roll_dev_deg:
        return None, f"cannot keep the wrist roll at its default there (off by {roll_err:.0f} deg)"
    return result.q, ""


def _check_path(kin: M3Kinematics, legs, cfg: ApproachConfig) -> str:
    """"" if every sampled pose is clear, else why not. Joint-space interpolation, both arms at once."""
    for q_start, q_end, _seconds in legs:
        for s in np.linspace(0.0, 1.0, 21):
            tips, wrists = {}, {}
            for arm in ARMS:
                q = q_start[arm] + s * (q_end[arm] - q_start[arm])
                tip, _ = kin.fk(q)
                tips[arm] = arm_to_table(arm, tip * 1000.0, cfg)
                wrists[arm] = arm_to_table(arm, kin.wrist_pos(q) * 1000.0, cfg)
                low = min(tips[arm][2], wrists[arm][2])
                if low < cfg.min_height_mm:
                    return f"{arm} arm would go down to {low:.0f} mm on the way"
            for what, points in (("grippers", tips), ("wrists", wrists)):
                gap = float(np.linalg.norm(points["left"] - points["right"]))
                if gap < cfg.min_gap_mm:
                    return f"the {what} would come within {gap:.0f} mm of each other"
    return ""


def _leg_seconds(q_start, q_end, cfg: ApproachConfig, cap_rad_s: float) -> float:
    worst = max(float(np.max(np.abs(q_end[a] - q_start[a]))) for a in ARMS)
    return max(cfg.min_leg_s, worst / (cap_rad_s * cfg.speed_fraction))


def hover_solutions(kin: M3Kinematics, tomato_mm, cfg: ApproachConfig):
    """The slow part of planning: per arm, (q_hover, tool point in the table frame, tilt) or a reason."""
    tx, ty = float(tomato_mm[0]) + cfg.forward_mm, float(tomato_mm[1])
    z = cfg.tomato_z_mm + cfg.hover_mm
    out = {}
    for arm in ARMS:
        world = np.array([tx, ty + (cfg.side_mm if arm == "left" else -cfg.side_mm), z])
        target = table_to_arm(arm, world, cfg)
        q, why = solve_hover(kin, target, cfg, keep_roll=arm in cfg.keep_roll_arms)
        if q is None:
            return None, f"{arm} arm: {why} (target {target[0]:.0f}, {target[1]:.0f}, {target[2]:.0f} mm in its frame)"
        out[arm] = (q, world, _tilt_from_down_deg(kin, q, cfg))
    return out, ""


_worker_kin = None


def _hover_in_worker(tomato_mm, cfg):
    """Runs in a separate process, so the solver does not fight the arm control threads for the GIL."""
    global _worker_kin
    if _worker_kin is None:
        _worker_kin = M3Kinematics()
    return hover_solutions(_worker_kin, tomato_mm, cfg)


def plan_approach(kin: M3Kinematics, q_now: dict, tomato_mm, cfg: ApproachConfig,
                  cap_rad_s: float = 30.0 * DEG, hover=None) -> Plan:
    """q_now: arm -> 5 joint angles (sim convention, rad). tomato_mm: x, y in the table frame."""
    if hover is None:
        hover, why = hover_solutions(kin, tomato_mm, cfg)
        if hover is None:
            return Plan(False, why)
    q_hover = {a: hover[a][0] for a in ARMS}
    end_tool = {a: hover[a][1] for a in ARMS}
    tilt = {a: hover[a][2] for a in ARMS}

    q_start = {a: np.asarray(q_now[a], float) for a in ARMS}
    candidates = [[(q_start, q_hover)]]
    # Via an upright pose, for when going straight would dip: lift first, then come down.
    q_up = {a: np.array([q_hover[a][0], 0.0, 90.0 * DEG, 30.0 * DEG, 0.0]) for a in ARMS}
    candidates.append([(q_start, q_up), (q_up, q_hover)])
    problem = ""
    for steps in candidates:
        legs = [(a, b, _leg_seconds(a, b, cfg, cap_rad_s)) for a, b in steps]
        problem = _check_path(kin, legs, cfg)
        if not problem:
            return Plan(True, "", legs, end_tool, tilt, sum(t for _, _, t in legs))
    return Plan(False, f"path not clear: {problem}")


def _solve_arm_joints(kin: M3Kinematics, goal_m, tilt: float, roll: float, base_yaw: float, seeds):
    """Base, shoulder and elbow that put the tool point at goal_m with the wrist tilt and roll fixed.
    Returns (q, error_mm) for the best of several starts (damped Newton, numeric Jacobian)."""
    lo, hi = kin.limits[:, 0], kin.limits[:, 1]
    best = None
    for sh, el in seeds:
        q = np.array([base_yaw, sh * DEG, el * DEG, tilt, roll])
        for _ in range(80):
            pos, _quat = kin.fk(q)
            err = goal_m - pos
            if np.linalg.norm(err) < 2e-4:
                break
            jac = np.zeros((3, 3))
            for j in range(3):
                dq = q.copy()
                dq[j] += 1e-4
                jac[:, j] = (kin.fk(dq)[0] - pos) / 1e-4
            step = np.linalg.solve(jac.T @ jac + 1e-4 * np.eye(3), jac.T @ err)
            q[:3] = np.clip(q[:3] + np.clip(step, -0.15, 0.15), lo[:3], hi[:3])
        error_mm = float(np.linalg.norm(goal_m - kin.fk(q)[0])) * 1000.0
        if best is None or error_mm < best[1]:
            best = (q.copy(), error_mm)
        if error_mm < 1.0:
            break
    return best


def plan_dropoff(kin: M3Kinematics, q_now: dict, cfg: ApproachConfig, cap_rad_s: float = 30.0 * DEG) -> Plan:
    """Right arm only: carry the cup over the basket while rolling the wrist (the cup ends up in the
    attitude of the rolled pose), then roll the wrist more to tip it out. The left arm stays where it is."""
    arm = "right"
    q0 = np.asarray(q_now[arm], float)
    lo, hi = kin.limits[4]
    roll_a = q0[4] + cfg.carry_roll_deg * DEG
    roll_c = roll_a + cfg.dump_roll_deg * DEG
    for name, value in (("carry", roll_a), ("dump", roll_c)):
        if value < lo - 1e-6 or value > hi + 1e-6:
            return Plan(False, f"the wrist roll for the {name} would be {math.degrees(value):.0f} deg, outside "
                               f"its limits ({math.degrees(lo):.0f} to {math.degrees(hi):.0f}); "
                               "go home first so the roll starts at its default")
    q_a = q0.copy()
    q_a[4] = roll_a
    _, quat_hold = kin.fk(q_a)                      # keep the cup's attitude while it travels
    world = np.array([cfg.base_x_mm + cfg.basket_forward_mm,
                      -cfg.spacing_mm / 2 + cfg.basket_side_mm,
                      cfg.basket_z_mm + cfg.basket_clearance_mm])
    target = table_to_arm(arm, world, cfg)
    goal = target / 1000.0
    base_yaw = math.atan2(target[1], target[0])
    if cfg.carry_tilt_deg is not None:
        tilt = cfg.carry_tilt_deg * DEG
        if not (kin.limits[3][0] - 1e-6 <= tilt <= kin.limits[3][1] + 1e-6):
            return Plan(False, f"a wrist tilt of {cfg.carry_tilt_deg:.0f} deg is outside its limits")
        q_arm, err = _solve_arm_joints(kin, goal, tilt, roll_a, base_yaw,
                                       ((q_a[1] / DEG, q_a[2] / DEG), (-20, 80), (20, 40), (50, 120), (-60, 80), (0, 100)))
        if err > 3.0:
            return Plan(False, f"the basket is out of reach with the wrist tilted {cfg.carry_tilt_deg:.0f} deg "
                               f"({err:.0f} mm short; target {target[0]:.0f}, {target[1]:.0f}, {target[2]:.0f} mm "
                               "in the right arm's frame)")
        q_b = q_arm
        tilt_off = 0.0
    else:
        best = None
        for sh, el in ((q_a[1] / DEG, q_a[2] / DEG), (-20, 80), (20, 40), (50, 120), (-60, 80), (0, 100)):
            start = np.array([base_yaw, sh * DEG, el * DEG, q_a[3], roll_a])
            result = kin.solve(start, goal, quat_hold, iters=400, tol_m=5e-4)
            err = result.pos_error_m * 1000.0
            tilt_off = math.degrees(result.rot_error_rad)
            score = err + 0.2 * tilt_off + (50.0 if result.at_limit else 0.0)
            if best is None or score < best[0]:
                best = (score, result, err, tilt_off)
            if err < 1.0 and not result.at_limit:
                break
        _, result, err, tilt_off = best
        if err > 3.0:
            return Plan(False, f"the basket is out of reach ({err:.0f} mm short; target {target[0]:.0f}, "
                               f"{target[1]:.0f}, {target[2]:.0f} mm in the right arm's frame)")
        if result.at_limit:
            return Plan(False, "reaching the basket would push a joint to its limit")
        q_b = result.q.copy()
    q_b[4] = roll_a                                  # the carry roll stays until the basket
    q_c = q_b.copy()
    q_c[4] = roll_c
    left = np.asarray(q_now["left"], float)
    legs = []
    # The carry roll happens during the move to the basket, not before it; then the dump roll.
    for qs, qe in ((q0, q_b), (q_b, q_c)):
        worst = float(np.max(np.abs(qe - qs)))
        legs.append(({"left": left, "right": qs}, {"left": left, "right": qe},
                     max(cfg.min_leg_s, worst / (cap_rad_s * cfg.speed_fraction))))
    problem = _check_path(kin, legs, cfg)
    if problem:
        return Plan(False, f"path not clear: {problem}")
    return Plan(True, "", legs, {arm: world}, {arm: tilt_off}, sum(t for _, _, t in legs))


class _WireSpeed:
    """Raise the serial link's firmware speed to match the move for its duration, then put it back."""

    def __init__(self, arms, dps: float):
        self.links = [getattr(m, "link", None) for m in arms]
        self.want = dps * 1.1
        self.old = []

    def __enter__(self):
        for link in self.links:
            self.old.append(None if link is None else link.spd)
            if link is not None and link.spd < self.want:
                link.spd = self.want
        return self

    def __exit__(self, *exc):
        for link, old in zip(self.links, self.old):
            if link is not None and old is not None:
                link.spd = old


class ApproachController:
    """Holds the latest tomato report and runs one approach at a time."""

    def __init__(self, states: dict, cfg: ApproachConfig | None = None):
        self.states = states
        self.cfg = cfg or ApproachConfig()
        self.kin = M3Kinematics()          # planning only; the arms have their own instances
        self.target: tuple[float, float, float] | None = None  # x, y, monotonic time
        self.busy = False
        self.enabled = False               # live moves (button or joint port); set by --approach
        self.last_trigger = 0.0
        self._hover_cache = None           # (key, solutions-or-None, reason)
        self._warming = False
        self._pool = None

    # ---- inputs ---------------------------------------------------------------
    def set_target(self, x_mm: float, y_mm: float) -> None:
        now = time.monotonic()
        if self.target is None or now - self.target[2] > 5.0:   # first report, or after a gap
            print(f"[approach] detector reporting a tomato at ({float(x_mm):.0f}, {float(y_mm):.0f}) mm")
        self.target = (float(x_mm), float(y_mm), now)
        self._warm_up()

    def _cached_hover(self, x, y):
        """(found, solutions) if a pre-plan within 6 mm of (x, y) exists."""
        c = self._hover_cache
        if c is not None and math.hypot(c[0][0] - x, c[0][1] - y) <= 6.0:
            return True, c[1], c[2]
        return False, None, ""

    def _planner_pool(self):
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
        return self._pool

    def _warm_up(self) -> None:
        """Solve the hover poses in the background while the operator waits, so the button is instant."""
        if self.busy or self._warming or self.target is None:
            return
        x, y = self.target[:2]
        if self._cached_hover(x, y)[0]:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._warming = True

        async def work():
            try:
                t0 = time.monotonic()
                sol, why = await loop.run_in_executor(self._planner_pool(), _hover_in_worker, (x, y), self.cfg)
                self._hover_cache = ((x, y), sol, why)
                print(f"[approach] pre-planned ({x:.0f}, {y:.0f}) mm in {time.monotonic() - t0:.1f} s"
                      + ("" if sol else f": {why}"))
            except Exception as exc:  # the process pool can fail; planning at the press still works
                print(f"[approach] pre-planning failed: {exc!r}")
                self._pool = None
                self._hover_cache = ((x, y), None, f"pre-plan error {exc!r}")
            finally:
                self._warming = False

        loop.create_task(work())

    def trigger(self, dry_run: bool = False) -> asyncio.Task | None:
        """Start an approach (button edge). Ignored while one is running or just started, and a
        live one is ignored unless the server was started with --approach."""
        now = time.monotonic()
        if self.busy or (not dry_run and (now - self.last_trigger < 2.0 or not self.enabled)):
            return None
        if not dry_run:
            self.last_trigger = now
        return asyncio.get_running_loop().create_task(self.run(dry_run))

    def trigger_dropoff(self, dry_run: bool = False) -> asyncio.Task | None:
        """Start the basket drop-off (button edge); same rules as trigger()."""
        now = time.monotonic()
        if self.busy or (not dry_run and (now - self.last_trigger < 2.0 or not self.enabled)):
            return None
        if not dry_run:
            self.last_trigger = now
        return asyncio.get_running_loop().create_task(self.run(dry_run, dropoff=True))

    # ---- the move ---------------------------------------------------------------
    def _arm(self, name):
        state = self.states.get(name)
        return None if state is None else state.m3

    async def run(self, dry_run: bool = False, dropoff: bool = False) -> dict:
        self.busy = True
        try:
            result = await (self._run_dropoff(dry_run) if dropoff else self._run(dry_run))
        finally:
            self.busy = False
        print(f"[approach] {result['message']}")
        return result

    async def _run(self, dry_run: bool) -> dict:
        def fail(message):
            return {"ok": False, "message": message}

        arms = {a: self._arm(a) for a in ARMS}
        if any(m is None or m.teleop is None for m in arms.values()):
            return fail("both M3 arms must be connected")
        if self.target is None:
            return fail("no tomato position from the detector yet (is it running, calibrated, steady, and "
                        "connected to this server's joint port?)")
        age = time.monotonic() - self.target[2]
        if age > self.cfg.max_target_age_s:
            return fail(f"the detector's last tomato position is {age:.0f} s old: it lost the tomato or "
                        "stopped sending (steady detection needed)")
        tomato = self.target[:2]
        q_now = {}
        for a, m in arms.items():
            with m.teleop._lock:
                if m.teleop._engaged or m.teleop._ramp is not None:
                    return fail(f"the {a} arm is being driven (clutch held, or homing)")
                q_now[a] = m.teleop.q.copy()

        cap = self.cfg.speed_dps * DEG
        loop = asyncio.get_running_loop()
        found, hover, why = self._cached_hover(*tomato)
        t0 = time.monotonic()
        if found and hover is None and not why.startswith("pre-plan error"):
            return fail(f"not moving: {why}")
        if hover is None:
            try:
                hover, why = await loop.run_in_executor(self._planner_pool(), _hover_in_worker, tomato, self.cfg)
            except Exception as exc:
                self._pool = None
                hover, why = await loop.run_in_executor(None, hover_solutions, self.kin, tomato, self.cfg)
            if hover is None:
                return fail(f"not moving: {why}")
        plan = await loop.run_in_executor(None, lambda: plan_approach(self.kin, q_now, tomato, self.cfg, cap, hover))
        print(f"[approach] planned in {time.monotonic() - t0:.2f} s" + (" (pre-planned hover)" if found else ""))
        if not plan.ok:
            return fail(f"not moving: {plan.reason}")
        summary = (f"tomato at ({tomato[0]:.0f}, {tomato[1]:.0f}) mm; grippers to "
                   + ", ".join(f"{a} ({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f})" for a, p in plan.end_tool_mm.items())
                   + f"; {plan.total_s:.1f} s")
        if dry_run:
            return {"ok": True, "dry_run": True, "message": "DRY RUN, nothing moved: " + summary}

        print(f"[approach] MOVING: {summary}")
        open_deg = arms["left"].teleop.cfg.gripper_open_wire_deg
        with _WireSpeed(list(arms.values()), self.cfg.speed_dps):
            for q_start, q_end, seconds in plan.legs:
                started = time.monotonic()
                while True:
                    s = smoothstep((time.monotonic() - started) / seconds)
                    for a, m in arms.items():
                        q = q_start[a] + s * (q_end[a] - q_start[a])
                        grip = (self.cfg.right_gripper_wire_deg
                                if a == "right" and self.cfg.right_gripper_wire_deg is not None else open_deg)
                        refused = m.set_joint_goal_deg(np.degrees(m.teleop.kin.to_firmware(q)), grip,
                                                       self.cfg.speed_dps)
                        if refused:
                            return fail(f"stopped: {a} arm: {refused}")
                    if s >= 1.0:
                        break
                    await asyncio.sleep(0.05)
        return {"ok": True, "message": "arrived; the arms are yours (squeeze a trigger to take over)"}

    async def _run_dropoff(self, dry_run: bool) -> dict:
        def fail(message):
            return {"ok": False, "message": message}

        arms = {a: self._arm(a) for a in ARMS}
        if any(m is None or m.teleop is None for m in arms.values()):
            return fail("both M3 arms must be connected")
        q_now = {}
        for a, m in arms.items():
            with m.teleop._lock:
                if m.teleop._engaged or m.teleop._ramp is not None:
                    return fail(f"the {a} arm is being driven (clutch held, or homing)")
                q_now[a] = m.teleop.q.copy()
        cap = self.cfg.dropoff_speed_dps * DEG
        loop = asyncio.get_running_loop()
        plan = await loop.run_in_executor(None, plan_dropoff, self.kin, q_now, self.cfg, cap)
        if not plan.ok:
            return fail(f"drop-off not moving: {plan.reason}")
        w = plan.end_tool_mm["right"]
        wrist = (f"wrist tilt {self.cfg.carry_tilt_deg:.0f} deg" if self.cfg.carry_tilt_deg is not None
                 else f"cup attitude held (off by {plan.tilt_deg['right']:.0f} deg)")
        summary = (f"right arm: {wrist}, roll {self.cfg.carry_roll_deg:+.0f} deg while carrying to the basket "
                   f"({w[0]:.0f}, {w[1]:.0f}, {w[2]:.0f} mm in the table frame), then roll "
                   f"{self.cfg.dump_roll_deg:+.0f} deg to tip; {plan.total_s:.1f} s")
        if dry_run:
            return {"ok": True, "dry_run": True, "message": "DRY RUN, nothing moved: " + summary}
        print(f"[dropoff] MOVING: {summary}")
        m = arms["right"]
        with _WireSpeed([m], self.cfg.dropoff_speed_dps):
            for q_start, q_end, seconds in plan.legs:
                started = time.monotonic()
                while True:
                    s = smoothstep((time.monotonic() - started) / seconds)
                    q = q_start["right"] + s * (q_end["right"] - q_start["right"])
                    # no gripper angle: the cup keeps whatever angle it has (the tomato is in it)
                    refused = m.set_joint_goal_deg(np.degrees(m.teleop.kin.to_firmware(q)), None,
                                                   self.cfg.dropoff_speed_dps)
                    if refused:
                        return fail(f"drop-off stopped: right arm: {refused}")
                    if s >= 1.0:
                        break
                    await asyncio.sleep(0.05)
        return {"ok": True, "message": "tomato dropped; the arm is yours (right A sends it home and opens the cup)"}
