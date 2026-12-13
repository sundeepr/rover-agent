#!/usr/bin/env python3
"""
arm_wrist_test.py — exercise the RoArm-M3 wrist tilt, wrist roll (and optionally
the gripper) one joint at a time, and report whether each one actually moves.

arm_trace_y_line.py cannot test the wrist: it sends a fixed wrist angle (t=0) and
only moves base/shoulder/elbow. This script sends the same T:122 command the
teleop server uses, holding every other joint at its current angle and moving one
joint by +/- --amp degrees, then reads feedback (T:105 -> T:1051) to see whether the
measured angle followed.

Per joint it prints: reply latency, the measured angle after each move, whether it
reached the target, and the servo's extra feedback (torque flag, load, voltage).

Stop the teleop server first (only one program can own the serial port).

    python experimental/arm_wrist_test.py --port /dev/serial/by-id/...
    python experimental/arm_wrist_test.py --port /dev/ttyUSB1 --amp 20 --gripper

Moves are slow (spd/acc defaults are gentle). Keep the workspace around the arm
clear; Ctrl-C leaves the arm where it is.
"""

import argparse
import json
import math
import statistics
import sys
import time

JOINTS = ["b", "s", "e", "t", "r"]            # base, shoulder, elbow, wrist tilt, wrist roll
NAMES = {"t": "wrist tilt", "r": "wrist roll", "g": "gripper"}


class Arm:
    def __init__(self, port, spd, acc):
        import serial
        self.ser = serial.Serial(port, 115200, timeout=0.05)
        self.spd, self.acc = spd, acc
        self.rx = b""

    def write(self, obj):
        self.ser.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())
        self.ser.flush()

    def feedback(self, timeout=1.5):
        """Ask for feedback; return (reply_dict or None, latency_seconds)."""
        t0 = time.monotonic()
        self.write({"T": 105})
        while time.monotonic() - t0 < timeout:
            self.rx += self.ser.read(self.ser.in_waiting or 1)
            while b"\n" in self.rx:
                line, _, self.rx = self.rx.partition(b"\n")
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if isinstance(d, dict) and d.get("T") == 1051:
                    return d, time.monotonic() - t0
        return None, time.monotonic() - t0

    def command(self, deg, h):
        self.write({"T": 122, "b": deg["b"], "s": deg["s"], "e": deg["e"], "t": deg["t"],
                    "r": deg["r"], "h": h, "spd": self.spd, "acc": self.acc})


def degs(fb):
    return {k: math.degrees(float(fb[k])) for k in JOINTS}


def extras(fb):
    keep = {k: v for k, v in fb.items()
            if k not in {"T", "b", "s", "e", "t", "r", "g", "x", "y", "z", "tit"}}
    return keep


def fmt_extras(fb, key):
    """Pick the torque/load fields that belong to this joint (tB,tS,tE,tT,tR,tG)."""
    names = {"t": ("tT", "torswitchT"), "r": ("tR", "torswitchR"), "g": ("tG", "torswitchG")}[key]
    return {n: fb.get(n) for n in names if n in fb}


def baseline(arm, n):
    print(f"Baseline: {n} feedback requests")
    lat, bad = [], 0
    for _ in range(n):
        fb, dt = arm.feedback()
        if fb is None:
            bad += 1
        else:
            lat.append(dt)
        time.sleep(0.1)
    if lat:
        print(f"  replies {len(lat)}/{n}  latency median {statistics.median(lat)*1000:.0f} ms"
              f"  max {max(lat)*1000:.0f} ms")
    else:
        print(f"  NO replies in {n} tries")
    if bad:
        print(f"  {bad} request(s) got no reply")
    return len(lat) > 0


def wait_reach(arm, key, target_deg, tol, timeout):
    """Poll feedback until the joint is within tol of target. Return (reached, last_fb, t)."""
    t0 = time.monotonic()
    last = None
    while time.monotonic() - t0 < timeout:
        fb, _ = arm.feedback(timeout=1.0)
        if fb is None:
            continue
        last = fb
        cur = math.degrees(float(fb[key]))
        if abs(cur - target_deg) <= tol:
            return True, fb, time.monotonic() - t0
        time.sleep(0.05)
    return False, last, time.monotonic() - t0


def test_joint(arm, key, amp, tol, timeout, hold_h, gripper_wire):
    label = NAMES[key]
    print(f"\n=== {label} ===")
    fb0, _ = arm.feedback()
    if fb0 is None:
        print("  no feedback — cannot test this joint")
        return False
    start = (math.degrees(float(fb0["g"])) if key == "g" else degs(fb0)[key])
    print(f"  start angle {start:7.2f} deg   extras {fmt_extras(fb0, key)}")

    ok = True
    for step, target in (("+", start + amp), ("-", start - amp), ("0", start)):
        cmd = degs(fb0)
        h = hold_h
        if key == "g":
            h = (180.0 - target) if gripper_wire == "inverted" else target
        else:
            cmd[key] = target
        arm.command(cmd, h)
        t_cmd = time.monotonic()
        reached, fb, dt = wait_reach(arm, key, target, tol, timeout)
        cur = None if fb is None else (math.degrees(float(fb["g"])) if key == "g"
                                       else math.degrees(float(fb[key])))
        status = "OK  " if reached else "FAIL"
        cur_s = "   n/a " if cur is None else f"{cur:7.2f}"
        print(f"  move {step}{amp:g}: target {target:7.2f}  measured {cur_s}  "
              f"{status} ({dt:.1f}s)  {fmt_extras(fb, key) if fb else ''}")
        ok &= reached
        # re-read other joints so we don't drag them back to stale values
        fb_now, _ = arm.feedback()
        if fb_now:
            fb0 = fb_now
    return ok


def main():
    ap = argparse.ArgumentParser(description="Test RoArm-M3 wrist tilt / roll (and gripper)")
    ap.add_argument("--port", required=True)
    ap.add_argument("--amp", type=float, default=15.0, help="move +/- this many degrees (default 15)")
    ap.add_argument("--tol", type=float, default=3.0, help="degrees counted as 'reached' (default 3)")
    ap.add_argument("--timeout", type=float, default=4.0, help="seconds to wait per move (default 4)")
    ap.add_argument("--spd", type=float, default=30.0, help="wire speed (default 30, gentle)")
    ap.add_argument("--acc", type=float, default=0.3, help="wire acc (default 0.3)")
    ap.add_argument("--gripper", action="store_true", help="also test the gripper")
    ap.add_argument("--gripper-wire", choices=["same", "inverted"], default="same",
                    help="gripper command convention; see m3_link.py (default same)")
    args = ap.parse_args()

    try:
        arm = Arm(args.port, args.spd, args.acc)
    except Exception as e:
        sys.exit(f"Cannot open {args.port}: {e}")
    time.sleep(2)                       # ESP32 may reset when the port opens
    arm.write({"T": 605, "cmd": 0})     # stop the firmware's own feedback stream
    time.sleep(0.2)
    arm.ser.reset_input_buffer()
    arm.write({"T": 210, "cmd": 1})     # torque on
    time.sleep(0.3)

    if not baseline(arm, 10):
        sys.exit("Arm never answered — fix communication first.")

    fb, _ = arm.feedback()
    print("\nFull feedback sample:")
    print("  " + json.dumps(fb))
    hold_h = math.degrees(float(fb["g"]))
    if args.gripper_wire == "inverted":
        hold_h = 180.0 - hold_h

    results = {}
    try:
        for key in ("t", "r") + (("g",) if args.gripper else ()):
            results[key] = test_joint(arm, key, args.amp, args.tol, args.timeout,
                                      hold_h, args.gripper_wire)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        arm.ser.close()

    print("\n=== Summary ===")
    for k, ok in results.items():
        print(f"  {NAMES[k]:11s}: {'moves' if ok else 'DID NOT FOLLOW'}")


if __name__ == "__main__":
    main()
