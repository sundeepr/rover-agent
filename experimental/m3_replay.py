#!/usr/bin/env python3
"""Turn a teleop recording (m3_recorder JSONL) into a single self-contained HTML replay.

    python experimental/m3_replay.py experimental/teleop_logs/teleop_20261211_154855.jsonl
    -> experimental/teleop_logs/teleop_20261211_154855.html   (open it in any browser)

What the page shows, all on the server's clock:
  * your hand (Quest frame) as a trail from the engage point, plus the controller's rotation
  * the arm in its own frame (top / side / front): the hand mapped into arm coordinates (no
    clamp), the target after the mapper, the commanded tool, the arm's measured tool, and the arm
    drawn from the commanded joints (solid) and the measured joints (dashed)
  * time plots: joints (commanded / sent / measured), tool x y z, hand x y z and rotation, timing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3_kinematics import M3Kinematics  # noqa: E402


def _chain(kin: M3Kinematics, q_fw) -> list[float]:
    """Joint origins + tool point in the arm base frame: base, shoulder, elbow, wrist, tool."""
    kin._set(kin.from_firmware(np.asarray(q_fw, float)))
    d, m = kin.data, kin.model
    pts = [np.zeros(3)]
    for name in ("link1", "link2", "link3", "link4"):
        pts.append(d.xpos[m.body(name).id].copy())
    pts.append(d.site_xpos[kin._tcp].copy())
    return [round(float(v), 4) for p in pts for v in p]


def _rows(path: Path):
    header, rows = {}, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue          # a half-written last line
            if row.get("kind") == "header":
                header = row
            else:
                rows.append(row)
    return header, rows


def build(path: Path, max_ticks: int) -> dict:
    header, rows = _rows(path)
    kin = M3Kinematics()
    arms: dict[str, dict] = {}
    for row in rows:
        arm = row.get("arm")
        if arm is None:
            continue
        a = arms.setdefault(arm, {"tick": [], "engage": [], "release": [], "pose": [], "cmd": [], "fb": []})
        kind = row["kind"]
        if kind in a:
            a[kind].append(row)

    out = {"header": {k: v for k, v in header.items() if k not in ("mono_origin",)}, "arms": {}}
    t_end = max((r["t"] for r in rows), default=0.0)
    out["t_end"] = t_end
    for arm, a in arms.items():
        ticks = a["tick"]
        if not ticks:
            continue          # this arm was never engaged
        stride = max(1, int(np.ceil(len(ticks) / max_ticks)))
        ticks = ticks[::stride]
        tk = {k: [] for k in ("t", "seg", "hand", "hq", "hmap", "tgt", "cmd", "meas", "qc", "qm",
                              "chc", "chm", "err", "age", "lim", "edge", "prec", "ref")}
        for r in ticks:
            tk["t"].append(r["t"]); tk["seg"].append(r["seg"])
            tk["hand"].append(r["hand"]); tk["hq"].append(r["hand_quat"])
            tk["hmap"].append(r["hand_map"]); tk["tgt"].append(r["target"])
            tk["cmd"].append(r["cmd"]); tk["meas"].append(r.get("meas"))
            tk["qc"].append(r["q_cmd"]); tk["qm"].append(r.get("q_meas"))
            tk["chc"].append(_chain(kin, r["q_cmd"]))
            tk["chm"].append(_chain(kin, r["q_meas"]) if r.get("q_meas") else None)
            tk["err"].append(r["pos_err"]); tk["age"].append(r.get("fb_age"))
            tk["lim"].append(int(r["at_limit"])); tk["edge"].append(int(r["edge"]))
            tk["prec"].append(int(r.get("precision", False))); tk["ref"].append(r["ref_src"])

        # Quest -> server latency: (server receive - app time) minus its running minimum, per 5 s block.
        poses = a["pose"]
        lat = []
        if poses:
            off = np.array([p["t"] - p["tq"] / 1000.0 for p in poses if p.get("tq") is not None])
            tt = np.array([p["t"] for p in poses if p.get("tq") is not None])
            blocks = (tt // 5).astype(int)
            mins = {b: off[blocks == b].min() for b in np.unique(blocks)}
            lat = [[round(float(t), 3), round(float((o - mins[b]) * 1000), 2)] for t, o, b in zip(tt, off, blocks)][::3]
        engage = [{"t": e["t"], "seg": e["seg"], "ctrl_pos": e["ctrl_pos"], "ctrl_quat": e["ctrl_quat"],
                   "scale": e["scale"], "stage": e.get("stage"), "precision": e.get("precision")}
                  for e in a["engage"]]
        out["arms"][arm] = {
            "ticks": tk, "engage": engage, "release": [{"t": e["t"], "seg": e["seg"], "reason": e["reason"]}
                                                        for e in a["release"]],
            "lat": lat,
            "cmd": [[c["t"], c["q_deg"], round(c["t"] - c["src_t"], 4), c.get("write_ms")]
                    for c in a["cmd"] if c.get("type") == "T122"],
            "fb": [[f["t"], f["q"], round(f["t"] - f["t_req"], 4)] for f in a["fb"]],
            "poses": len(poses), "stride": stride,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=None)
    ap.add_argument("--max-ticks", type=int, default=14000, help="per arm; longer sessions are thinned")
    args = ap.parse_args()
    data = build(args.log, args.max_ticks)
    if not data["arms"]:
        sys.exit("no arm data in that recording")
    out = args.out or args.log.with_suffix(".html")
    html = (Path(__file__).with_name("m3_replay.html")).read_text().replace(
        "__DATA__", json.dumps(data, separators=(",", ":")))
    out.write_text(html)
    n = {k: len(v["ticks"]["t"]) for k, v in data["arms"].items()}
    print(f"wrote {out}  ({out.stat().st_size / 1e6:.1f} MB; ticks per arm: {n})")


if __name__ == "__main__":
    main()
