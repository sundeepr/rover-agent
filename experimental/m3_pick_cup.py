#!/usr/bin/env python3
"""
m3_pick_cup.py — two RoArm-M3 arms collect objects into a cup held by the right arm.

For each object (X, Y):
  1. RIGHT arm rolls the cup 90 deg and puts it down just to the RIGHT of the object.
  2. LEFT arm goes to the LEFT of the object, lowers its (closed-gripper) pusher and
     sweeps the object sideways into the cup.
  3. LEFT arm lifts away; RIGHT arm lifts the cup and rolls it back to 0 deg.

This mirrors the end of teleop_20261213_214704.jsonl (t = 515-590 s): cup rolled to about
-95 deg with wrist tilt about 70 deg at z about -30 mm, left pusher closed (180 deg) at
z about -104 mm, then the cup lifted about 150 mm and rolled back to 0.

Coordinates
-----------
Object X, Y are millimetres in the RIGHT arm's base frame, in the same convention as the
firmware's T:1051 x/y/z (X forward, Y to the left, Z up from the shoulder axis). The left
arm's frame is assumed parallel to the right one, shifted by --left-base-x/--left-base-y
(where the left arm's base sits in the right arm's frame). The DEFAULTS FOR THAT OFFSET AND
FOR THE OBJECT/CUP/PUSHER SPACING ARE ESTIMATES, not measurements: check them with the
dry-run and a slow first run.

Safe by default: without --go nothing is sent; the script prints the plan (both arms'
coordinates, joint angles, reachability) and exits. Stop the teleop server first, since
only one program can own each serial port.

    # Plan only:
    python experimental/m3_pick_cup.py --objects "350,0 330,40"

    # Run it (slowly the first time):
    python experimental/m3_pick_cup.py --objects "350,0" --go --speed-deg-s 20 \\
        --right-serial /dev/serial/by-id/<right> --left-serial /dev/serial/by-id/<left>
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m3_arm import FW_ORIGIN_OFFSET_M, FW_TOOL_OFFSET_M          # noqa: E402
from m3_kinematics import HOME_Q_RAD, M3Kinematics                # noqa: E402

JOINTS = ("base", "shoulder", "elbow", "tilt", "roll")


# ---------------------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------------------
class ArmModel:
    """Position IK in the firmware's x/y/z frame, with the wrist tilt and roll chosen by us."""

    def __init__(self) -> None:
        self.kin = M3Kinematics()

    def fw_xyz_mm(self, q) -> np.ndarray:
        p, rot = self.kin.fk_matrix(np.asarray(q, float))
        return (p + rot @ FW_TOOL_OFFSET_M + FW_ORIGIN_OFFSET_M) * 1000.0

    def solve(self, q0, xyz_mm, tilt_deg: float, roll_deg: float):
        """Return (q, error_mm, at_limit) putting the firmware point at xyz_mm with the given
        wrist angles. base/shoulder/elbow are solved; the wrist joints are set directly."""
        lim = self.kin.limits
        q = np.array(q0, float)
        q[3] = math.radians(tilt_deg)
        q[4] = math.radians(roll_deg)
        q = np.clip(q, lim[:, 0], lim[:, 1])
        goal = np.asarray(xyz_mm, float) / 1000.0
        res = None
        for _ in range(4):                      # the tool offset depends on the pose
            _, rot = self.kin.fk_matrix(q)
            model_goal = goal - FW_ORIGIN_OFFSET_M - rot @ FW_TOOL_OFFSET_M
            res = self.kin.solve(q, model_goal, None, iters=250, tol_m=1e-4)
            q = res.q
        err = float(np.linalg.norm(self.fw_xyz_mm(q) - np.asarray(xyz_mm, float)))
        return q, err, bool(res.at_limit)


# ---------------------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------------------
@dataclass
class Step:
    arm: str
    label: str
    qs: list                    # list of joint vectors (rad, firmware convention)
    seconds: list               # time to reach each vector from the previous one
    xyz: list = field(default_factory=list)   # arm-frame xyz (mm) of each vector, for display
    gripper_deg: float | None = None


class Planner:
    def __init__(self, args, model: ArmModel, q_start: dict):
        self.a, self.model = args, model
        self.q = {k: np.array(v, float) for k, v in q_start.items()}
        self.steps: list[Step] = []
        self.problems: list[str] = []
        self.left_off = np.array([args.left_base_x, args.left_base_y, 0.0])

    # ---- frames ---------------------------------------------------------------------
    def to_arm(self, arm: str, p_right_frame) -> np.ndarray:
        p = np.asarray(p_right_frame, float)
        return p - self.left_off if arm == "left" else p

    # ---- primitives -----------------------------------------------------------------
    def _seconds(self, q_from, q_to, min_s=0.4) -> float:
        d = float(np.max(np.abs(np.degrees(np.asarray(q_to) - np.asarray(q_from)))))
        return max(min_s, d / self.a.speed_deg_s)

    def go(self, arm, label, p_right_frame, tilt, roll, gripper=None) -> None:
        """Move the tool to a point (given in the RIGHT arm's frame), joint-space interpolated."""
        xyz = self.to_arm(arm, p_right_frame)
        q, err, at_limit = self.model.solve(self.q[arm], xyz, tilt, roll)
        if err > self.a.max_ik_error_mm or at_limit:
            self.problems.append(f"{arm}: '{label}' xyz={np.round(xyz, 0).tolist()} "
                                 f"IK error {err:.1f} mm{' (joint limit)' if at_limit else ''}")
        self.steps.append(Step(arm, label, [q], [self._seconds(self.q[arm], q)],
                               [xyz.copy()], gripper))
        self.q[arm] = q

    def line(self, arm, label, p0, p1, tilt, roll, gripper=None) -> None:
        """Straight line in Cartesian space, one IK point every --path-step-mm."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / self.a.path_step_mm)))
        qs, secs, xyzs = [], [], []
        q_prev = self.q[arm]
        for i in range(1, n + 1):
            xyz = self.to_arm(arm, p0 + (p1 - p0) * i / n)
            q, err, at_limit = self.model.solve(q_prev, xyz, tilt, roll)
            if err > self.a.max_ik_error_mm or at_limit:
                self.problems.append(f"{arm}: '{label}' point {i}/{n} xyz="
                                     f"{np.round(xyz, 0).tolist()} IK error {err:.1f} mm"
                                     f"{' (joint limit)' if at_limit else ''}")
            qs.append(q)
            secs.append(self._seconds(q_prev, q, min_s=0.05))
            xyzs.append(xyz)
            q_prev = q
        self.steps.append(Step(arm, label, qs, secs, xyzs, gripper))
        self.q[arm] = q_prev

    def rotate(self, arm, label, tilt, roll) -> None:
        """Change only the wrist angles, tool point held where it is."""
        xyz = self.model.fw_xyz_mm(self.q[arm])
        q, err, at_limit = self.model.solve(self.q[arm], xyz, tilt, roll)
        if err > self.a.max_ik_error_mm or at_limit:
            self.problems.append(f"{arm}: '{label}' IK error {err:.1f} mm"
                                 f"{' (joint limit)' if at_limit else ''}")
        self.steps.append(Step(arm, label, [q], [self._seconds(self.q[arm], q, min_s=0.8)],
                               [xyz], None))
        self.q[arm] = q

    def home(self, arm, label="home") -> None:
        q = HOME_Q_RAD.copy()
        self.steps.append(Step(arm, label, [q], [self._seconds(self.q[arm], q, 1.0)],
                               [self.model.fw_xyz_mm(q)], None))
        self.q[arm] = q

    # ---- one object -----------------------------------------------------------------
    def pick(self, idx: int, ox: float, oy: float) -> None:
        a = self.a
        tag = f"obj{idx}"
        # Cup to the RIGHT of the object (smaller Y), pusher to its LEFT (larger Y).
        cup = np.array([ox + a.cup_dx, oy - a.cup_side_mm, a.cup_z])
        push_start = np.array([ox, oy + a.push_side_mm, a.push_z])
        push_end = np.array([ox + a.cup_dx, cup[1], a.push_z])

        # 1. Right arm: rise, roll the cup 90 deg in the air, move over the spot, set it down.
        cur = self.model.fw_xyz_mm(self.q["right"])
        self.go("right", f"{tag} R: rise to hover", [cur[0], cur[1], a.hover_z],
                a.cup_tilt_deg, 0.0)
        self.rotate("right", f"{tag} R: roll cup to {a.cup_roll_deg:g} deg",
                    a.cup_tilt_deg, a.cup_roll_deg)
        self.go("right", f"{tag} R: over cup spot", [cup[0], cup[1], a.hover_z],
                a.cup_tilt_deg, a.cup_roll_deg)
        self.line("right", f"{tag} R: lower cup beside object", [cup[0], cup[1], a.hover_z],
                  cup, a.cup_tilt_deg, a.cup_roll_deg)

        # 2. Left arm: over the left side of the object, lower, sweep into the cup, lift.
        self.go("left", f"{tag} L: hover left of object", [push_start[0], push_start[1], a.hover_z],
                a.push_tilt_deg, a.push_roll_deg, gripper=a.left_gripper_closed_deg)
        self.line("left", f"{tag} L: lower pusher", [push_start[0], push_start[1], a.hover_z],
                  push_start, a.push_tilt_deg, a.push_roll_deg)
        self.line("left", f"{tag} L: push object into cup", push_start, push_end,
                  a.push_tilt_deg, a.push_roll_deg)
        self.line("left", f"{tag} L: lift away", push_end,
                  [push_end[0], push_end[1], a.hover_z], a.push_tilt_deg, a.push_roll_deg)
        self.home("left", f"{tag} L: home")

        # 3. Right arm: lift the cup, roll it back to 0.
        self.line("right", f"{tag} R: lift cup", cup, [cup[0], cup[1], cup[2] + a.lift_mm],
                  a.cup_tilt_deg, a.cup_roll_deg)
        self.rotate("right", f"{tag} R: roll cup back to 0 deg", a.cup_tilt_deg, 0.0)

    def print_plan(self) -> None:
        total = 0.0
        for i, s in enumerate(self.steps, 1):
            t = sum(s.seconds)
            total += t
            q_end = np.degrees(s.qs[-1])
            xyz = s.xyz[-1]
            print(f"{i:3d}. {s.arm:5s} {s.label:36s} {t:5.1f}s  "
                  f"xyz=({xyz[0]:6.0f},{xyz[1]:6.0f},{xyz[2]:6.0f})  "
                  f"q=[{', '.join(f'{v:6.1f}' for v in q_end)}]")
        print(f"\nEstimated time: {total:.0f} s for {len(self.steps)} steps.")
        if self.problems:
            print("\nREACH / LIMIT PROBLEMS (fix object positions or geometry before --go):")
            for p in self.problems:
                print("  -", p)
        else:
            print("All waypoints reachable within limits.")


# ---------------------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------------------
class Arm:
    def __init__(self, name: str, port: str, args) -> None:
        import serial
        from m3_link import M3SerialLink
        self.name, self.args = name, args
        ser = serial.Serial(port, 115200, timeout=0.05)
        time.sleep(2)
        self.link = M3SerialLink(ser, name=name, send_hz=args.send_hz, feedback_hz=8.0,
                                 spd=args.spd, acc=args.acc, resolution="float",
                                 feedback_timeout_s=args.feedback_timeout_s)
        self.link.start()
        deadline = time.monotonic() + 5.0
        fb = None
        while fb is None and time.monotonic() < deadline:
            fb = self.link.feedback()
            time.sleep(0.05)
        if fb is None:
            self.link.stop()
            raise RuntimeError(f"{name}: no feedback from {port}")
        self.q = np.array(fb.q_rad, float)
        self.gripper = None

    def stop(self) -> None:
        self.link.stop()

    def _send(self, q) -> None:
        self.link.set_target(q, self.gripper, False)

    def execute(self, step: Step) -> None:
        if step.gripper_deg is not None:
            self.gripper = step.gripper_deg
        period = 1.0 / self.args.send_hz
        q0 = self.q.copy()
        for q1, secs in zip(step.qs, step.seconds):
            n = max(1, int(round(secs / period)))
            for i in range(1, n + 1):
                u = i / n
                u = u * u * (3 - 2 * u) if len(step.qs) == 1 else u   # ease single moves only
                self._send(q0 + (q1 - q0) * u)
                time.sleep(period)
            q0 = np.asarray(q1, float)
        self.q = q0
        self._settle(step)

    def _settle(self, step: Step) -> None:
        tol = math.radians(self.args.settle_tol_deg)
        t0 = time.monotonic()
        last = None
        while time.monotonic() - t0 < self.args.settle_timeout_s:
            self._send(self.q)
            fb = self.link.feedback()
            if fb is not None and fb.t_mono > t0:
                last = fb
                if np.all(np.abs(np.asarray(fb.q_rad) - self.q) <= tol):
                    return
            time.sleep(0.05)
        err = "no feedback" if last is None else np.round(
            np.degrees(np.asarray(last.q_rad) - self.q), 1).tolist()
        raise RuntimeError(f"{self.name} did not reach '{step.label}' within "
                           f"{self.args.settle_timeout_s:g}s (joint error deg: {err})")


# ---------------------------------------------------------------------------------------
def parse_objects(text: str) -> list[tuple[float, float]]:
    out = []
    for token in text.replace(";", " ").split():
        try:
            x, y = (float(v) for v in token.split(","))
        except ValueError:
            sys.exit(f"Bad object '{token}': use X,Y in mm, e.g. --objects \"350,0 330,40\"")
        out.append((x, y))
    if not out:
        sys.exit("--objects is empty")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--objects", required=True,
                   help='object X,Y in mm in the RIGHT arm frame, space separated: "350,0 330,40"')
    p.add_argument("--go", action="store_true", help="actually move the arms (default: plan only)")
    p.add_argument("--right-serial", default="/dev/ttyUSB1")
    p.add_argument("--left-serial", default="/dev/ttyUSB0")

    g = p.add_argument_group("frame (ESTIMATES; calibrate)")
    g.add_argument("--left-base-x", type=float, default=71.0,
                   help="left arm base X in the right arm frame, mm (default 71)")
    g.add_argument("--left-base-y", type=float, default=322.0,
                   help="left arm base Y in the right arm frame, mm (default 322)")

    g = p.add_argument_group("heights and angles (from teleop_20261213_214704)")
    g.add_argument("--hover-z", type=float, default=60.0, help="travel height, mm (default 60)")
    g.add_argument("--cup-z", type=float, default=-30.0, help="cup height when set down (default -30)")
    g.add_argument("--push-z", type=float, default=-100.0, help="pusher height (default -100)")
    g.add_argument("--lift-mm", type=float, default=150.0, help="cup lift after pushing (default 150)")
    g.add_argument("--cup-tilt-deg", type=float, default=69.0)
    g.add_argument("--cup-roll-deg", type=float, default=-90.0,
                   help="roll that tips the cup on its side (log: -95; default -90)")
    g.add_argument("--push-tilt-deg", type=float, default=55.0)
    g.add_argument("--push-roll-deg", type=float, default=10.0)
    g.add_argument("--left-gripper-closed-deg", type=float, default=180.0,
                   help="left gripper angle used as the pusher (default 180)")

    g = p.add_argument_group("spacing around the object (ESTIMATES; calibrate)")
    g.add_argument("--cup-side-mm", type=float, default=60.0,
                   help="cup centre this far to the right (-Y) of the object (default 60)")
    g.add_argument("--cup-dx", type=float, default=0.0, help="cup X offset from the object (default 0)")
    g.add_argument("--push-side-mm", type=float, default=50.0,
                   help="pusher starts this far to the left (+Y) of the object (default 50)")

    g = p.add_argument_group("motion")
    g.add_argument("--speed-deg-s", type=float, default=30.0, help="joint speed (default 30)")
    g.add_argument("--path-step-mm", type=float, default=15.0)
    g.add_argument("--max-ik-error-mm", type=float, default=6.0)
    g.add_argument("--send-hz", type=float, default=40.0)
    g.add_argument("--spd", type=float, default=100.0, help="wire speed (default 100)")
    g.add_argument("--acc", type=float, default=0.0, help="wire acc (default 0)")
    g.add_argument("--settle-tol-deg", type=float, default=4.0)
    g.add_argument("--settle-timeout-s", type=float, default=6.0)
    g.add_argument("--feedback-timeout-s", type=float, default=0.3)
    return p


def main() -> None:
    args = build_parser().parse_args()
    objects = parse_objects(args.objects)
    model = ArmModel()

    arms: dict[str, Arm] = {}
    q_start = {"right": HOME_Q_RAD.copy(), "left": HOME_Q_RAD.copy()}
    if args.go:
        try:
            arms["right"] = Arm("right", args.right_serial, args)
            arms["left"] = Arm("left", args.left_serial, args)
        except Exception as error:
            for a in arms.values():
                a.stop()
            sys.exit(f"Cannot start arms: {error}")
        q_start = {k: a.q.copy() for k, a in arms.items()}
        for k, a in arms.items():
            print(f"{k} arm start xyz ~ {np.round(model.fw_xyz_mm(a.q), 0).tolist()} mm")

    planner = Planner(args, model, q_start)
    for i, (x, y) in enumerate(objects, 1):
        planner.pick(i, x, y)
    planner.print_plan()

    if not args.go:
        print("\nPlan only. Add --go to move the arms.")
        return
    if planner.problems:
        for a in arms.values():
            a.stop()
        sys.exit("Refusing to run with reach/limit problems.")

    input("\nBoth arms will move. Clear the workspace; press Enter to start, Ctrl-C to abort... ")
    try:
        for i, step in enumerate(planner.steps, 1):
            print(f"[{i}/{len(planner.steps)}] {step.arm}: {step.label}")
            arms[step.arm].execute(step)
        print("Done.")
    except KeyboardInterrupt:
        print("\nInterrupted; arms left where they are.")
    except RuntimeError as error:
        print(f"\nSTOPPED: {error}")
    finally:
        for a in arms.values():
            a.stop()


if __name__ == "__main__":
    main()
