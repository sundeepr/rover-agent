"""Local joint port: publishes both arms' joints and (optionally) accepts joint targets.

For the dataset recorder, replay and policy eval. Bound to 127.0.0.1 only; the headset port is
unchanged. JSON lines.

Out, at `hz`:  {"type":"joint_state","t":mono,"wall":unix,"arms":{"left":{...},"right":{...}}}
               (per arm: see M3Arm.joint_snapshot; includes servo load and supply voltage)
In:            {"type":"joint_target","arm":"left","q_deg":[b,s,e,t,r],"gripper_deg":h}
               -> {"type":"joint_target_rejected","arm":..,"reason":..} when not applied
               {"type":"tomato_position","x_mm":..,"y_mm":..}   table frame, see m3_approach.py
               {"type":"dropoff","dry_run":true}  same for the basket drop-off (right arm); replies approach_result
               {"type":"approach","dry_run":true}  plan only; replies {"type":"approach_result",...}
                 (a live approach, dry_run false, also works but only with --approach)
Targets are applied only if the server was started with --joint-commands. Send them
continuously: the arm holds if none arrives for 0.5 s.
"""

from __future__ import annotations

import asyncio
import json
import math
import time


def _apply(payload: dict, states: dict, commands: bool) -> str:
    if payload.get("type") != "joint_target":
        return "unsupported type"
    state = states.get(payload.get("arm"))
    if state is None or state.m3 is None:
        return "no such m3 arm"
    try:
        q = [float(v) for v in payload["q_deg"]]
        h = payload.get("gripper_deg")
        h = None if h is None else float(h)
    except (KeyError, TypeError, ValueError):
        return "bad q_deg / gripper_deg"
    if len(q) != 5 or not all(math.isfinite(v) for v in q + ([] if h is None else [h])):
        return "need 5 finite joint angles"
    if not commands:
        return "dry run: server started without --joint-commands"
    return state.m3.set_joint_goal_deg(q, h)


async def _approach(controller, payload: dict, writer) -> None:
    dry_run = bool(payload.get("dry_run", True))
    task = (controller.trigger_dropoff(dry_run) if payload.get("type") == "dropoff"
            else controller.trigger(dry_run))
    if task is None:
        result = {"ok": False, "message": "not started: busy, just started, or live approach not enabled (--approach)"}
    else:
        result = await task
    if not writer.is_closing():
        writer.write((json.dumps(dict(result, type="approach_result")) + "\n").encode())


async def serve(port: int, states: dict, hz: float = 30.0, commands: bool = False,
                approach=None) -> None:
    async def publish(writer):
        while not writer.is_closing():
            row = {"type": "joint_state", "t": time.monotonic(), "wall": time.time(),
                   "arms": {n: s.m3.joint_snapshot() for n, s in states.items() if s.m3 is not None}}
            writer.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
            try:
                await writer.drain()
            except ConnectionError:
                return
            await asyncio.sleep(1.0 / hz)

    async def client(reader, writer):
        task = asyncio.create_task(publish(writer))
        try:
            while (line := await reader.readline()) and not writer.is_closing():
                try:
                    payload = json.loads(line)
                    if approach is not None and payload.get("type") in ("tomato_position", "approach", "dropoff"):
                        if payload["type"] == "tomato_position":
                            approach.set_target(payload["x_mm"], payload["y_mm"])
                        else:
                            asyncio.create_task(_approach(approach, payload, writer))
                        continue
                    reason = _apply(payload, states, commands)
                except (ValueError, AttributeError, TypeError):
                    payload, reason = {}, "invalid JSON message"
                if reason:
                    writer.write((json.dumps({"type": "joint_target_rejected",
                                              "arm": payload.get("arm"), "reason": reason}) + "\n").encode())
        except ConnectionError:
            pass
        finally:
            task.cancel()
            writer.close()

    server = await asyncio.start_server(client, "127.0.0.1", port)
    print(f"Joint port on 127.0.0.1:{port} (commands {'LIVE' if commands else 'dry run'})")
    async with server:
        await server.serve_forever()
