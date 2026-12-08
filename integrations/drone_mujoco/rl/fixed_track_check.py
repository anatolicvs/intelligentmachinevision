"""Why do the stage B policies crash on the fixed track of stage A? Two measurements.

1. crash_report: fly one episode of the protocol nominal_fixed_v1 (evaluate.py) and report the touched geoms, the
   position relative to the last gate (gate frame: normal, lateral, up) and the angle of the velocity to the gate
   normal at the end of the episode.
2. approach_angles: the horizontal angle between the line from the previous gate (or the start) to a gate and the
   normal of that gate, for the fixed track and for N random rotated tracks.

    python -m integrations.drone_mujoco.rl.fixed_track_check --policy RUN/AB_s0/final.pt RUN/A_s0/final.pt \
        --out integrations/drone_mujoco/rl/results/fixed_track_check.json
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from integrations.drone_mujoco.rl.evaluate import NOMINAL_PROTOCOL, make_policy
from integrations.drone_mujoco.scene import course as C


def approach_angles(layout: list[dict]) -> list[float]:
    """Degrees between the horizontal approach line to each gate and the gate normal (0 = straight through)."""
    points = [np.array(C.GATE_SPEC["start_pos"], dtype=float)] + [np.array(g["pos"], dtype=float) for g in layout]
    out = []
    for k, gate in enumerate(layout):
        d = points[k + 1] - points[k]
        d[2] = 0.0
        d /= np.linalg.norm(d)
        yaw = math.radians(gate["yaw_deg"])
        normal = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        out.append(math.degrees(math.acos(min(1.0, abs(float(d @ normal))))))
    return out


def random_track_share(n: int = 20_000, thresholds=(45, 60, 70, 76)) -> dict:
    """Share of random rotated tracks (seeds 0..n-1) with an approach angle of at least each threshold."""
    angles = np.array([approach_angles(C.gate_layout("random", True, s)) for s in range(n)])
    return {
        "n_tracks": n,
        "max_deg": float(angles.max()),
        "share_any_gate": {str(t): float((angles.max(1) >= t).mean()) for t in thresholds},
        "share_last_gate": {str(t): float((angles[:, -1] >= t).mean()) for t in thresholds},
    }


def crash_report(spec: str) -> dict:
    """One episode of nominal_fixed_v1, as evaluate.run_shard flies it; the state at its end."""
    import mujoco

    from integrations.drone_mujoco.rl.x2_gate_env import BatchX2GateEnv, eval_config

    p = NOMINAL_PROTOCOL
    env = BatchX2GateEnv(1, eval_config(p["condition"]), seed=p["noise_seed"], auto_reset=False)
    cond = env.sample_condition(np.random.default_rng(p["condition_seed"]))
    env.force_next(0, layout=C.gate_layout("fixed", p["rotated"]), condition=cond)
    obs = env.reset(seed=p["noise_seed"])
    act, reset = make_policy(spec, 1)
    reset()
    while True:
        obs, _, term, trunc, info = env.step(act(obs))
        if term[0] or trunc[0]:
            break
    m, d = env.models[0], env.datas[0]
    gate = int(info["gates"][0])
    k = min(gate, 2)  # the gate the drone flew to (2 = blue, the last gate)
    pos, rot = env.tgt_pos[0, k], env.tgt_R[0, k]
    rel = d.qpos[:3] - pos
    v = np.array(d.qvel[:3])
    speed = float(np.linalg.norm(v))

    def name(g):
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g))

    return {
        "policy": f"{os.path.basename(os.path.dirname(spec))}/{os.path.basename(spec)}" if os.sep in spec else spec,
        "success": bool(info["success"][0]),
        "crash": str(info["crash_kind"][0]),
        "gates": gate,
        "time_s": round(float(info["time_s"][0]), 3),
        "contacts": [[name(c.geom1), name(c.geom2)] for c in d.contact[: d.ncon]],
        "next_gate": C.GATE_NAMES[k],
        "position_in_gate_frame_m": [round(float(rel @ rot[:, j]), 3) for j in range(3)],
        "speed_ms": round(speed, 3),
        "velocity_angle_to_normal_deg": round(math.degrees(math.acos(np.clip(abs(v @ rot[:, 0]) / speed, 0, 1))), 1)
        if speed > 0
        else None,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", nargs="+", required=True)
    ap.add_argument("--n-tracks", type=int, default=20_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = {
        "fixed_track_approach_deg": [round(a, 1) for a in approach_angles(C.gate_layout("fixed", True))],
        "random_tracks": random_track_share(args.n_tracks),
        "episodes": [crash_report(spec) for spec in args.policy],
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "episodes"}))
    for e in out["episodes"]:
        print(e)


if __name__ == "__main__":
    main()
