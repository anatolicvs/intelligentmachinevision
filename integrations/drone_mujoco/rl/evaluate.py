"""Held-out evaluation of gate-course policies (PID or PPO checkpoint).

The protocol below was fixed before any trained policy was evaluated (file history of this lesson).
Each episode i has its own track and condition, drawn from seeds that training never uses:
  track      gate_layout("random", rotated=True, seed=LAYOUT_SEED + i)
  condition  stage "randomized" ranges, numpy generator seeded with CONDITION_SEED + i
  noise      the episodes run in fixed shards of 16; shard s seeds sensor and wind noise with NOISE_SEED + s
Every policy starts at the start pose with zero velocity and acts with its deterministic action
(PPO: the mean of the Gaussian). An episode ends on a crash, at the finish, or after 15 s.

Metrics: full-course success (all three gates and the finish, no crash), gates passed (0 to 3),
crash rate, lap time of the successful episodes. Rates get 95 % Wilson intervals; means get 95 %
percentile bootstrap intervals (10 000 resamples, seed 0).

    python -m integrations.drone_mujoco.rl.evaluate --policy pid --out results/eval_pid.json
    python -m integrations.drone_mujoco.rl.evaluate --policy RUN/final.pt --out results/eval_x.json
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time

import numpy as np

PROTOCOL = {
    "name": "heldout_v1",
    "n_episodes": 256,
    "shard_size": 16,
    "condition": "randomized",
    "track": "random",
    "rotated": True,
    "layout_seed": 10_000_000,
    "condition_seed": 20_000_000,
    "noise_seed": 30_000_000,
    "episode_s": 15.0,
    "start": "start pose (0, 0, 1), zero velocity, nose along -x",
    "action": "deterministic",
}
NOMINAL_PROTOCOL = {
    "name": "nominal_fixed_v1",
    "n_episodes": 1,  # no noise and a fixed track: the episode is deterministic
    "shard_size": 1,
    "condition": "nominal",
    "track": "fixed",
    "rotated": True,
    "layout_seed": 0,
    "condition_seed": 0,
    "noise_seed": 40_000_000,
    "episode_s": 15.0,
    "start": "start pose (0, 0, 1), zero velocity, nose along -x",
    "action": "deterministic",
}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a rate k / n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(values, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def make_policy(spec: str, n: int):
    """'pid', 'hover', a PPO checkpoint (.pt), an export (.onnx or .safetensors) -> (act(obs) -> action, reset(idx))."""
    if spec == "pid":
        from integrations.drone_mujoco.rl.pid_baseline import CascadePID

        pid = CascadePID(n)
        return pid.act, pid.reset
    if spec == "hover":
        return (lambda obs: np.zeros((len(obs), 4))), (lambda idx=None: None)
    if spec.endswith((".onnx", ".safetensors")):
        from integrations.drone_mujoco.rl.export import NumpyPolicy, OnnxPolicy

        act = OnnxPolicy(spec) if spec.endswith(".onnx") else NumpyPolicy(spec)
        return act, (lambda idx=None: None)
    from integrations.drone_mujoco.rl.ppo import load_policy

    act, _ = load_policy(spec)
    return act, (lambda idx=None: None)


def run_shard(args) -> list[dict]:
    spec, protocol, shard = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    from integrations.drone_mujoco.rl.x2_gate_env import BatchX2GateEnv, eval_config
    from integrations.drone_mujoco.scene import course as C

    size = protocol["shard_size"]
    ids = list(range(shard * size, min((shard + 1) * size, protocol["n_episodes"])))
    cfg = eval_config(protocol["condition"])
    env = BatchX2GateEnv(len(ids), cfg, seed=protocol["noise_seed"] + shard, auto_reset=False)
    for k, i in enumerate(ids):
        if protocol["track"] == "fixed":
            layout = C.gate_layout("fixed", protocol["rotated"])
        else:
            layout = C.gate_layout("random", protocol["rotated"], protocol["layout_seed"] + i)
        cond = env.sample_condition(np.random.default_rng(protocol["condition_seed"] + i))
        env.force_next(k, layout=layout, condition=cond)
    obs = env.reset(seed=protocol["noise_seed"] + shard)
    act, reset = make_policy(spec, len(ids))
    reset()
    done = np.zeros(len(ids), dtype=bool)
    records: list = [None] * len(ids)
    while not done.all():
        a = act(obs)
        obs, _, term, trunc, info = env.step(a)
        for k in np.flatnonzero((term | trunc) & ~done):
            cond = env.conditions[k]
            records[k] = {
                "episode": ids[k],
                "success": bool(info["success"][k]),
                "gates": int(info["gates"][k]),
                "crash": str(info["crash_kind"][k]),
                "timeout": bool(trunc[k]),
                "time_s": float(info["time_s"][k]),
                "return": float(info["episode_return"][k]),
                "mean_wind_ms": float(np.linalg.norm(cond["mean_wind"][:2])),
                "w20_ms": float(cond["w20"]),
                "mass_scale": float(cond["mass_scale"]),
                "latency_s": float(cond["latency_s"]),
                "motor_tau": float(cond["motor_tau"]),
            }
        done |= term | trunc
    return records


def summarize(records: list[dict]) -> dict:
    n = len(records)
    succ = sum(r["success"] for r in records)
    crash = sum(r["crash"] != "" for r in records)
    gates = [r["gates"] for r in records]
    laps = [r["time_s"] for r in records if r["success"]]
    kinds: dict = {}
    for r in records:
        key = r["crash"] or ("timeout" if r["timeout"] else "finish")
        kinds[key] = kinds.get(key, 0) + 1
    return {
        "n": n,
        "success_rate": succ / n,
        "success_ci95": wilson(succ, n),
        "crash_rate": crash / n,
        "crash_ci95": wilson(crash, n),
        "gates_mean": float(np.mean(gates)),
        "gates_ci95": bootstrap_ci(gates),
        "lap_time_mean_s": float(np.mean(laps)) if laps else None,
        "lap_time_ci95": bootstrap_ci(laps) if laps else None,
        "outcomes": kinds,
    }


def evaluate(spec: str, protocol: dict = PROTOCOL, n_procs: int | None = None) -> dict:
    n_shards = math.ceil(protocol["n_episodes"] / protocol["shard_size"])
    n_procs = min(n_procs or os.cpu_count() or 1, n_shards)
    t0 = time.time()
    jobs = [(spec, protocol, s) for s in range(n_shards)]
    if n_procs > 1:
        with mp.get_context("spawn").Pool(n_procs) as pool:
            shards = pool.map(run_shard, jobs)
    else:
        shards = [run_shard(j) for j in jobs]
    records = [r for s in shards for r in s]
    return {
        "policy": spec,
        "protocol": protocol,
        "summary": summarize(records),
        "episodes": records,
        "wall_s": round(time.time() - t0, 1),
        "processes": n_procs,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="pid, hover, a checkpoint (.pt) or an export (.onnx, .safetensors)")
    ap.add_argument("--protocol", choices=["heldout", "nominal"], default="heldout")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    proto = PROTOCOL if args.protocol == "heldout" else NOMINAL_PROTOCOL
    res = evaluate(args.policy, proto, args.procs)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    s = res["summary"]
    print(
        f"{args.policy} [{proto['name']}] n={s['n']} success={s['success_rate']:.3f} {s['success_ci95']} "
        f"crash={s['crash_rate']:.3f} gates={s['gates_mean']:.2f} lap={s['lap_time_mean_s']} wall={res['wall_s']}s"
    )


if __name__ == "__main__":
    main()
