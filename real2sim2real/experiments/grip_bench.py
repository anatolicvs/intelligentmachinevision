"""Grip bench of the TidyBot with the 2F-85 gripper: how much load it holds by the friction of its pads,
and how fast a held object creeps.

    python -m real2sim2real.experiments.grip_bench --robot-dir SCENE/robot/robot.tidybot --seeds 0 1 2 --out grip.json

It writes the file of --out. The stored one is results/tidybot_grip_bench.json.
For each seed the scripted expert grasps and lifts the target. Then, with the gripper target unchanged:
1. Creep: how far the target moves in the frame of the grip site during a still hold of 2 s.
2. Holding load: a load pulls the target down, 1 N more every 25 physics steps, until the target moves 3 mm
   in the grip frame. This step writes xfrc_applied and calls mj_step directly: it is a measurement,
   not part of a demonstration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..robots import tidybot as T

SLIP_LIMIT_M = 0.003


def bench(env: T.TidyBotEnv, seed: int, hold_s: float = 2.0, max_load_n: float = 300.0) -> dict:
    import mujoco
    env.reset(seed)
    r = T.Expert(env).run(stop_after="lift")
    t = env.task.target
    b = env.body[t]
    site = env.m.site(T.PREFIX + "grip_site").id
    m, d = env.m, env.d

    def in_grip():
        return d.site_xmat[site].reshape(3, 3).T @ (env.object_center(t) - d.site_xpos[site])
    out = {"seed": seed, "tilt_deg": r.get("tilt_deg"), "lifted": r.get("lifted")}
    if not r.get("lifted"):
        return out
    hold = env._last.copy()
    p0 = in_grip()
    for _ in range(int(hold_s * T.CONTROL_HZ)):
        env.step(hold)
    out["creep_mm_per_s"] = float(1000 * np.linalg.norm(in_grip() - p0) / hold_s)
    f, *_ = env.pad_force(t)
    fing = m.actuator(T.PREFIX + T.GRIPPER).id
    out.update(pad_normal_N=float(f), finger_actuator_force=float(d.actuator_force[fing]),
               finger_forcerange=m.actuator_forcerange[fing].tolist(), gripper_ctrl=float(hold[-1]),
               mass_kg=float(m.body_subtreemass[b]))
    # Bench load (measurement only): pull the target down until it slips in the hand.
    p0 = in_grip()
    weight = float(m.body_subtreemass[b] * -m.opt.gravity[2])
    load = 0.0
    while load < max_load_n:
        load += 1.0
        d.xfrc_applied[b, 2] = -load
        mujoco.mj_step(m, d, 25)
        if np.linalg.norm(in_grip() - p0) > SLIP_LIMIT_M:
            break
    d.xfrc_applied[b] = 0.0
    out.update(slip_load_N=load, held_total_N=load - 1.0 + weight, weight_N=weight,
               safety_factor=(load - 1.0 + weight) / weight)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-dir", required=True, type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    task = T.Task.from_json(json.loads((a.robot_dir / "task.json").read_text()))
    env = T.TidyBotEnv(a.robot_dir / task.raw["scene_xml"], task)
    rows = [bench(env, s) for s in a.seeds]
    held = [r for r in rows if "slip_load_N" in r]
    summary = {"robot_dir": a.robot_dir.name, "pads": task.raw.get("pads"), "rows": rows,
               "held_total_N_min": min((r["held_total_N"] for r in held), default=None),
               "safety_factor_min": min((r["safety_factor"] for r in held), default=None),
               "creep_mm_per_s_max": max((r["creep_mm_per_s"] for r in held), default=None)}
    a.out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
