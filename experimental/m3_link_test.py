#!/usr/bin/env python3
"""Measure what one RoArm-M3 can actually do over its serial cable. Run this ON the machine
the arm is plugged into, with the socket server STOPPED (only one program may own the port).

    python m3_link_test.py --port /dev/ttyUSB0                 # safe default: reads + holds position
    python m3_link_test.py --port /dev/ttyUSB0 --baud 230400   # after a firmware baud change
    python m3_link_test.py --port /dev/ttyUSB0 --pose-fit      # hand-pose the arm (torque off)

What it does, in order:
  1. Link:      stops the firmware's feedback flood, then times T:105 round trips.
  2. Pose:      prints joint angles and the firmware's x/y/z next to the model's forward
                kinematics (a first look at whether zero/sign conventions agree).
  3. Gripper:   holds the pose once with the gripper angle copied straight from feedback and
                reports whether the gripper moved (tells us the wire convention).
  4. Float:     asks wrist roll for +0.6 deg and back, to see whether decimals are honoured.
  5. Rates:     re-sends the CURRENT pose (T:122, no motion) at rising rates and reports the
                command rate achieved, write time, and whether feedback still answers.
  6. Pose fit:  (--pose-fit) torque off, you move the arm by hand through several poses,
                then it fits the model against the firmware's x/y/z and tests joint sign flips.

Steps 3-5 send commands but never ask for a different pose, except the +-0.6 deg roll in 4.
KEEP HANDS AND OBJECTS CLEAR OF THE ARM AND GRIPPER. If anything looks wrong, Ctrl-C: the
arm holds wherever it is.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import serial

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3_kinematics import M3Kinematics  # noqa: E402
from m3_link import DEFAULT_ACC_WIRE, DEFAULT_SPD_WIRE, encode_t122, parse_feedback_line  # noqa: E402


class Port:
    def __init__(self, path: str, baud: int):
        self.ser = serial.Serial(path, baud, timeout=0.02)
        self.baud = baud
        self.buf = bytearray()

    def send(self, payload: bytes) -> float:
        t0 = time.perf_counter()
        self.ser.write(payload)
        return (time.perf_counter() - t0) * 1000.0

    def flush_rx(self) -> None:
        self.ser.reset_input_buffer()
        self.buf.clear()

    def feedback(self, timeout: float = 0.25):
        """Request T:105 and wait for a T:1051 frame. Returns (Feedback|None, latency_ms)."""
        self.send(b'{"T":105}\n')
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            n = self.ser.in_waiting
            if n:
                self.buf += self.ser.read(n)
                while b"\n" in self.buf:
                    line, _, rest = bytes(self.buf).partition(b"\n")
                    self.buf = bytearray(rest)
                    fb = parse_feedback_line(line.strip())
                    if fb is not None:
                        return fb, (time.perf_counter() - t0) * 1000.0
            else:
                time.sleep(0.0005)
        return None, timeout * 1000.0

    def need_feedback(self, tries: int = 4):
        """Like feedback(), but retries and raises instead of returning None."""
        for _ in range(tries):
            fb, _ = self.feedback()
            if fb is not None:
                return fb
        raise LinkLost(f"no T:1051 feedback after {tries} requests")


class LinkLost(RuntimeError):
    pass


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))]


def step_link(port: Port, n: int) -> bool:
    print("\n[1] Link: stopping the feedback stream, timing T:105 round trips")
    port.send(b'{"T":605,"cmd":0}\n')
    time.sleep(0.15)
    port.flush_rx()
    lat, ok = [], 0
    t0 = time.perf_counter()
    for _ in range(n):
        fb, ms = port.feedback()
        if fb is not None:
            ok += 1
            lat.append(ms)
    wall = time.perf_counter() - t0
    if not lat:
        print("    NO FEEDBACK. Wrong port/baud, arm unpowered, or not an M3. Nothing else will work.")
        return False
    print(f"    answered {ok}/{n}   achievable read rate {ok / wall:.1f} Hz   "
          f"latency ms: median {statistics.median(lat):.1f}  p95 {pct(lat, 0.95):.1f}  max {max(lat):.1f}")
    return True


def step_pose(port: Port, kin: M3Kinematics):
    print("\n[2] Pose: joints vs model")
    fb = port.need_feedback()
    q = fb.q_rad
    print("    joints (deg): " + "  ".join(f"{math.degrees(v):7.2f}" for v in q)
          + f"   gripper g={math.degrees(fb.gripper_rad):.1f} deg")
    pos, _ = kin.fk(kin.from_firmware(q))
    print(f"    model tool point (mm): {np.round(pos * 1000, 1).tolist()}")
    if fb.xyz_mm is not None:
        print(f"    firmware x/y/z   (mm): {np.round(fb.xyz_mm, 1).tolist()}")
        print("    These need not be equal (different origin/tool point). Use --pose-fit to check the")
        print("    joint conventions properly. What matters: do they MOVE the same way?")
    return fb


def hold_command(fb, h_wire_deg: float) -> bytes:
    return encode_t122(np.degrees(fb.q_rad), h_wire_deg, DEFAULT_SPD_WIRE, DEFAULT_ACC_WIRE, "float")


def step_gripper(port: Port, fb0):
    print("\n[3] Gripper probe: hold the pose, gripper angle copied straight from feedback")
    g0 = math.degrees(fb0.gripper_rad)
    port.send(hold_command(fb0, g0))
    time.sleep(0.8)
    fb1 = port.need_feedback()
    g1 = math.degrees(fb1.gripper_rad)
    moved = abs(g1 - g0) > 5.0
    print(f"    gripper before {g0:.1f} deg, after {g1:.1f} deg  ->  "
          + ("MOVED: feedback and command conventions DIFFER. Use --m3-gripper-wire inverted."
             if moved else "unchanged: feedback and command use the SAME convention (--m3-gripper-wire same)."))
    if moved:   # put it back with the opposite convention
        port.send(hold_command(fb1, 180.0 - g0))
        time.sleep(0.8)
    return fb1 if not moved else port.need_feedback()


def step_float(port: Port, fb0, gripper_h: float):
    print("\n[4] Decimal degrees: wrist roll +0.6 deg and back")
    q = np.degrees(fb0.q_rad)
    q_up = q.copy(); q_up[4] += 0.6
    port.send(encode_t122(q_up, gripper_h, DEFAULT_SPD_WIRE, DEFAULT_ACC_WIRE, "float"))
    time.sleep(0.8)
    fb = port.need_feedback()
    moved = math.degrees(fb.q_rad[4]) - q[4]
    port.send(encode_t122(q, gripper_h, DEFAULT_SPD_WIRE, DEFAULT_ACC_WIRE, "float"))
    time.sleep(0.8)
    verdict = ("decimals look HONOURED (--m3-angle-format float)" if 0.35 < moved < 0.85 else
               "no movement: the firmware may IGNORE decimals or the move was below one servo step" if abs(moved) < 0.15 else
               "moved by about a whole degree: decimals look TRUNCATED/ROUNDED (use --m3-angle-format int)")
    print(f"    asked +0.60, roll moved {moved:+.2f} deg  ->  {verdict}")


def step_rates(port: Port, fb0, gripper_h: float, rates, seconds: float):
    print("\n[5] Command rate: re-sending the current pose (no motion), feedback polled at 8 Hz")
    print("    NOTE: 'achieved' only shows the host wrote the bytes; a write returns at once into the OS")
    print("    buffer. The honest signs of saturation are feedback replies going missing and line use.")
    print("    target Hz  achieved Hz  write ms (avg)  feedback ok  line use")
    cmd = hold_command(fb0, gripper_h)
    best = 0
    for hz in rates:
        period, sent, writes, fb_ok, fb_try = 1.0 / hz, 0, [], 0, 0
        port.flush_rx()
        t_end = time.perf_counter() + seconds
        next_send, next_fb = time.perf_counter(), time.perf_counter()
        t0 = time.perf_counter()
        while time.perf_counter() < t_end:
            now = time.perf_counter()
            if now >= next_send:
                next_send += period
                writes.append(port.send(cmd)); sent += 1
            if now >= next_fb:
                next_fb = now + 0.125
                fb_try += 1
                fb_ok += port.feedback(timeout=0.06)[0] is not None
            else:
                time.sleep(0.0005)
        wall = time.perf_counter() - t0
        achieved = sent / wall
        util = hz * len(cmd) / (port.baud / 10.0) * 100.0
        good = achieved >= 0.9 * hz and fb_ok >= 0.9 * fb_try
        best = hz if good else best
        print(f"    {hz:8.0f}  {achieved:11.1f}  {statistics.mean(writes):14.1f}  {fb_ok}/{fb_try:<5} line {util:3.0f}%"
              + ("" if good else "   <- falling behind"))
    print(f"    highest comfortable rate: about {best:.0f} Hz" if best else
          "    could not sustain even the lowest rate")
    return best


def step_pose_fit(port: Port, kin: M3Kinematics, seconds: float):
    print(f"\n[6] Pose fit: torque OFF for {seconds:.0f} s. SUPPORT THE ARM and move it by hand through")
    print("    many different poses (vary every joint). Torque comes back on afterwards.")
    input("    Press Enter when you are holding the arm... ")
    port.send(b'{"T":210,"cmd":0}\n')
    samples = []
    t_end = time.time() + seconds
    try:
        while time.time() < t_end:
            fb, _ = port.feedback()
            if fb is not None and fb.xyz_mm is not None:
                samples.append((fb.q_rad.copy(), fb.xyz_mm.copy()))
            time.sleep(0.05)
    finally:
        port.send(b'{"T":210,"cmd":1}\n')
    if len(samples) < 20:
        print("    too few samples"); return
    Q = np.array([s[0] for s in samples]); X = np.array([s[1] for s in samples]) / 1000.0
    out = Path(f"pose_fit_samples_{Path(port.ser.port).name}.json")
    out.write_text(json.dumps({"q_rad": Q.tolist(), "fw_xyz_m": X.tolist()}))
    print(f"    {len(samples)} samples (saved to {out}); joint spread (deg): "
          + ", ".join(f"{math.degrees(np.ptp(Q[:, j])):.0f}" for j in range(5)))
    # The firmware's x/y/z is a different tool point from the model's, and its z origin may
    # differ, so for every sign combination solve  X = p(q) + R(q) d + c  for the tool-frame
    # offset d and the world offset c (a linear least-squares problem).
    results = []
    for signs in itertools.product((1, -1), repeat=5):
        P, Rm = [], []
        for q in Q:
            p_, r_ = kin.fk_matrix(q * np.array(signs))
            P.append(p_); Rm.append(r_)
        P = np.array(P)
        A = np.vstack([np.hstack([r_, np.eye(3)]) for r_ in Rm])
        for axes in itertools.product((1, -1), repeat=3):
            b = ((X * np.array(axes)) - P).reshape(-1)
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
            rms = float(np.sqrt(((A @ sol - b) ** 2).reshape(-1, 3).sum(axis=1).mean()))
            results.append((rms, signs, axes, sol[:3], sol[3:]))
    results.sort(key=lambda r: r[0])
    for rms, signs, axes, d, c in results[:4]:
        print(f"    joint signs {list(signs)}  fw xyz signs {list(axes)}  rms {rms * 1000:6.2f} mm  "
              f"tool offset {np.round(d * 1000, 1).tolist()}  origin offset {np.round(c * 1000, 1).tolist()} mm")
    best = results[0]
    # Flipping the base, the roll and the firmware y axis together is the same arm seen in a mirror,
    # so that twin always fits equally well; compare against the best genuinely different answer.
    mirror = ((-best[1][0], *best[1][1:4], -best[1][4]), (best[2][0], -best[2][1], best[2][2]))
    runner_up = next((r for r in results[1:] if (r[1], r[2]) not in {(best[1], best[2]), mirror}), None)
    print(f"    -> best: joint signs {list(best[1])}, firmware xyz signs {list(best[2])}, rms {best[0] * 1000:.2f} mm"
          + (f"; next-best differs by {(runner_up[0] - best[0]) * 1000:.2f} mm" if runner_up else ""))
    if best[0] < 0.003 and best[1] == (1, 1, 1, 1, 1) and best[2] == (1, 1, 1):
        print("       CLEAN FIT: the model matches this arm (signs +1, no zero offsets).")
    elif best[0] < 0.003:
        print("       Clean fit, but with sign changes. Send this output to the developer.")
    else:
        print("       No clean fit (>3 mm): joint zero offsets probably differ. Send this output and the saved file.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--reads", type=int, default=60)
    ap.add_argument("--rates", type=float, nargs="+", default=[10, 20, 30, 40, 60, 80])
    ap.add_argument("--seconds", type=float, default=3.0, help="per rate step")
    ap.add_argument("--no-motion", action="store_true", help="only steps 1-2")
    ap.add_argument("--pose-fit", action="store_true", help="step 6: torque off, hand-pose the arm")
    ap.add_argument("--pose-fit-seconds", type=float, default=25.0)
    ap.add_argument("--gripper-wire", choices=["same", "inverted"], default="same",
                    help="gripper convention for steps 4-5 (step 3 tells you which)")
    args = ap.parse_args()

    port = Port(args.port, args.baud)
    kin = M3Kinematics()
    print(f"Port {args.port} @ {args.baud} baud. Approx. bytes/s on the wire: {args.baud / 10:.0f}; "
          f"one T:122 command is ~{len(hold_command(type('F', (), {'q_rad': np.zeros(5)})(), 0.0))} bytes "
          f"= ~{len(hold_command(type('F', (), {'q_rad': np.zeros(5)})(), 0.0)) / (args.baud / 10) * 1000:.1f} ms.")
    try:
        if not step_link(port, args.reads):
            return
        fb = step_pose(port, kin)
        if not args.no_motion:
            input("\nSteps 3-5 will send hold/tiny-move commands. Clear the arm and gripper, then press Enter... ")
            fb = step_gripper(port, fb)
            g = math.degrees(fb.gripper_rad)
            h = 180.0 - g if args.gripper_wire == "inverted" else g
            step_float(port, fb, h)
            fb = port.need_feedback()
            best = step_rates(port, fb, h, args.rates, args.seconds)
            print("\nSummary: suggested server flags: "
                  f"--m3-send-hz {max(10, int(best * 0.8)) if best else 10} --m3-feedback-hz 8"
                  f"   (gripper: --m3-gripper-wire {args.gripper_wire})")
        if args.pose_fit:
            step_pose_fit(port, kin, args.pose_fit_seconds)
    except LinkLost as error:
        print(f"\nLink lost: {error}. The arm keeps its last commanded pose.")
        print("Check the cable and power, and that the socket server is not running on this port.")
    except KeyboardInterrupt:
        print("\nInterrupted; the arm keeps its last commanded pose.")
    finally:
        port.ser.close()


if __name__ == "__main__":
    main()
