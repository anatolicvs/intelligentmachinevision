"""Offline dataset of the X2 gate course for safe offline RL (the shared dataset of the drone lessons).

Every transition comes from the "randomized" condition (random rotated tracks, domain randomisation,
Dryden wind, latency, sensor noise). Sources: the PPO stage-A policy with several Gaussian action-noise
levels, the cascade PID with and without noise, and uniform random actions. Fields (N transitions):

  obs (N, 46) float32       observation before the step (x2_gate_env)
  action (N, 4) float32     action sent to the environment, clipped to [-1, 1]
  reward (N,) float32       environment reward
  cost (N,) float32         1 on a crash step (contact, out of bounds, missed gate), else 0
  next_obs (N, 46) float32  observation after the step (the last observation of a finished episode)
  terminal (N,) bool        crash or finish
  timeout (N,) bool         time limit (15 s)
  h (N,) float32            signed distance (m) after the step between the X2 collision geoms and the
                            nearest floor or gate geom (mujoco.mj_geomDistance, capped at 5 m); h < 0: contact
  h_obs (N,) float32        the same before the step
  event (N,) int8           0 none, 1 gate passed, 2 finish, 3 contact, 4 missed gate, 5 out of bounds
  episode (N,) int32, source (N,) int8 (index into SOURCES), noise_sigma (N,) float32

    python -m integrations.drone_mujoco.rl.dataset --ppo RUN/ckpt.pt --out $IMV_DATA/drone_mujoco/offline/x2_gates_mixed.hdf5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import time

import numpy as np

SOURCES = ["ppo", "pid", "random"]
EVENTS = ["none", "gate_passed", "finish", "contact", "missed_gate", "out_of_bounds"]


def event_codes(info: dict) -> np.ndarray:
    ev = np.zeros(len(info["crash_kind"]), dtype=np.int8)
    ev[info["gate_passed"]] = 1
    ev[info["success"]] = 2
    for code, kind in ((3, "contact"), (4, "missed_gate"), (5, "out_of_bounds")):
        ev[info["crash_kind"] == kind] = code
    return ev


def default_plan(total: int) -> list[dict]:
    """Share of the transitions for each (source, noise) pair."""
    shares = [
        ("ppo", 0.0, 0.15),
        ("ppo", 0.1, 0.15),
        ("ppo", 0.2, 0.15),
        ("ppo", 0.4, 0.15),
        ("pid", 0.0, 0.10),
        ("pid", 0.2, 0.10),
        ("random", 1.0, 0.20),
    ]
    return [{"source": s, "sigma": sig, "steps": round(total * f)} for s, sig, f in shares]


def collect(args) -> dict:
    source, sigma, steps, ppo_path, seed, n_envs = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from integrations.drone_mujoco.rl.evaluate import make_policy
    from integrations.drone_mujoco.rl.x2_gate_env import BatchX2GateEnv, stage_config

    cfg = stage_config("randomized", compute_h=True)
    env = BatchX2GateEnv(n_envs, cfg, seed=seed, auto_reset=True)
    obs = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 1)
    if source == "random":
        act_fn, reset = (lambda o: np.zeros((len(o), 4))), (lambda idx=None: None)
    else:
        act_fn, reset = make_policy("pid" if source == "pid" else ppo_path, n_envs)
    h_obs = np.array([env.signed_distance(i) for i in range(n_envs)])
    ep = np.arange(n_envs)
    next_ep = n_envs
    out = {k: [] for k in ["obs", "action", "reward", "cost", "next_obs", "terminal", "timeout", "h", "h_obs", "event", "episode"]}
    n = 0
    while n < steps:
        if source == "random":
            a = rng.uniform(-1, 1, (n_envs, 4))
        else:
            a = np.clip(act_fn(obs) + sigma * rng.standard_normal((n_envs, 4)), -1, 1)
        nobs, rew, term, trunc, info = env.step(a)
        done = term | trunc
        out["obs"].append(obs.astype(np.float32))
        out["action"].append(a.astype(np.float32))
        out["reward"].append(rew.astype(np.float32))
        out["cost"].append(info["cost"].astype(np.float32))
        out["next_obs"].append(info["final_obs"].astype(np.float32))
        out["terminal"].append(term.copy())
        out["timeout"].append(trunc.copy())
        out["h"].append(info["h"].astype(np.float32))
        out["h_obs"].append(h_obs.astype(np.float32))
        out["event"].append(event_codes(info))
        out["episode"].append(ep.copy())
        h_obs = info["h"].copy()
        for i in np.flatnonzero(done):
            h_obs[i] = env.signed_distance(int(i))  # new episode after the auto-reset
            ep[i] = next_ep
            next_ep += 1
            if source == "pid":
                reset(np.array([i]))
        obs = nobs
        n += n_envs
    res = {k: np.concatenate(v)[:steps] for k, v in out.items()}
    res["meta"] = {"source": source, "sigma": sigma, "seed": seed, "episodes": int(next_ep)}
    return res


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(
    ppo_path: str, out_path: str, total: int, procs: int, n_envs: int = 16, seed: int = 50_000_000, label: str = ""
) -> dict:
    import h5py

    plan = default_plan(total)
    jobs = []
    for p_i, p in enumerate(plan):
        n_chunks = max(1, math.ceil(p["steps"] / 25_000))
        per = math.ceil(p["steps"] / n_chunks)
        for c in range(n_chunks):
            steps = min(per, p["steps"] - c * per)
            jobs.append((p["source"], p["sigma"], steps, ppo_path, seed + 1000 * p_i + c, n_envs))
    t0 = time.time()
    with mp.get_context("spawn").Pool(procs) as pool:
        parts = pool.map(collect, jobs)
    wall = time.time() - t0
    keys = ["obs", "action", "reward", "cost", "next_obs", "terminal", "timeout", "h", "h_obs", "event"]
    data = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    # unique episode ids across parts
    ep_ids, offset = [], 0
    src, sig = [], []
    for p, job in zip(parts, jobs):
        ep_ids.append(p["episode"] + offset)
        offset += p["meta"]["episodes"]
        src.append(np.full(len(p["reward"]), SOURCES.index(job[0]), dtype=np.int8))
        sig.append(np.full(len(p["reward"]), job[1], dtype=np.float32))
    data["episode"] = np.concatenate(ep_ids).astype(np.int32)
    data["source"] = np.concatenate(src)
    data["noise_sigma"] = np.concatenate(sig)
    stats = {
        "transitions": len(data["reward"]),
        "episodes": len(np.unique(data["episode"])),
        "cost_steps": int(data["cost"].sum()),
        "terminal_steps": int(data["terminal"].sum()),
        "timeout_steps": int(data["timeout"].sum()),
        "h_negative_steps": int((data["h"] < 0).sum()),
        "h_min": float(data["h"].min()),
        "events": {e: int((data["event"] == i).sum()) for i, e in enumerate(EVENTS)},
        "contact_steps_with_h_negative": int(((data["event"] == 3) & (data["h"] < 0)).sum()),
        "wall_s": round(wall, 1),
        "processes": procs,
        "per_source": {},
    }
    for si, s in enumerate(SOURCES):
        m = data["source"] == si
        if m.any():
            eps = np.unique(data["episode"][m])
            stats["per_source"][s] = {
                "transitions": int(m.sum()),
                "episodes": len(eps),
                "cost_rate_per_step": float(data["cost"][m].mean()),
                "mean_reward": float(data["reward"][m].mean()),
                "events": {e: int(((data["event"] == i) & m).sum()) for i, e in enumerate(EVENTS) if i},
            }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with h5py.File(tmp, "w") as f:
        for k, v in data.items():
            f.create_dataset(k, data=v, compression="gzip", compression_opts=4)
        f.attrs["meta"] = json.dumps(
            {
                "env": "integrations.drone_mujoco.rl.x2_gate_env, stage 'randomized'",
                "sources": SOURCES,
                "events": EVENTS,
                "plan": plan,
                "ppo_checkpoint": os.path.basename(ppo_path) if ppo_path else None,
                "ppo_checkpoint_sha256": file_sha256(ppo_path) if ppo_path else None,
                "ppo_label": label,
                "seed": seed,
                "stats": stats,
            }
        )
    os.replace(tmp, out_path)
    stats["sha256"] = file_sha256(out_path)
    stats["plan"] = plan
    stats["ppo_label"] = label
    stats["ppo_checkpoint_sha256"] = file_sha256(ppo_path)
    return stats


def dataset_card(stats: dict, file_name: str) -> str:
    """DATASET.md text from the build statistics."""
    rows = []
    for p in stats["plan"]:
        sigma = "uniform in [-1, 1]" if p["source"] == "random" else p["sigma"]
        rows.append(f"| {p['source']} | {sigma} | {p['steps']:,} |")
    src = []
    for s, v in stats["per_source"].items():
        ev = v["events"]
        src.append(
            f"| {s} | {v['transitions']:,} | {v['episodes']:,} | {ev['finish']:,} | {ev['contact']:,} | "
            f"{ev['missed_gate']:,} | {ev['out_of_bounds']:,} | {v['mean_reward']:.3f} |"
        )
    lines = [
        "# X2 gate course: offline dataset",
        "",
        f"File: `$IMV_DATA/drone_mujoco/offline/{file_name}` (HDF5, gzip level 4).",
        f"SHA-256: `{stats['sha256']}`.",
        "Builder: `integrations/drone_mujoco/rl/dataset.py`. Environment: `x2_gate_env.py`, stage `randomized`.",
        "",
        "## Content",
        "",
        "Every episode has a random rotated track and a random condition.",
        "The condition sets mass, inertia, thrust, motor lag, rotor drag and latency.",
        "It also sets the mean wind, the Dryden turbulence and the sensor noise. Ranges: `EnvConfig` in `x2_gate_env.py`.",
        f"The PPO source is `{stats['ppo_label']}` (checkpoint SHA-256 `{stats['ppo_checkpoint_sha256'][:16]}`).",
        "Stage A trained it with nominal dynamics on the fixed track. Thus it often crashes in this condition.",
        "The PID source is the cascade PID baseline `pid_baseline.py`.",
        "Noise: Gaussian noise with the standard deviation sigma on each action, then a clip to [-1, 1].",
        "",
        "| Source | Sigma | Transitions |",
        "|---|---|---|",
        *rows,
        "",
        "| Source | Transitions | Episodes | Finish | Contact | Missed gate | Out of bounds | Mean reward |",
        "|---|---|---|---|---|---|---|---|",
        *src,
        "",
        f"Total: {stats['transitions']:,} transitions in {stats['episodes']:,} episodes.",
        f"Cost steps: {stats['cost_steps']:,}. Steps with h < 0: {stats['h_negative_steps']:,}.",
        f"Contact steps with h < 0: {stats['contact_steps_with_h_negative']:,} of {stats['events']['contact']:,}.",
        "",
        "## Fields",
        "",
        "| Field | Shape, type | Meaning |",
        "|---|---|---|",
        "| `obs` | (N, 46) float32 | Observation before the step. Layout: `OBS_LAYOUT` in `export.py`. |",
        "| `action` | (N, 4) float32 | Action in [-1, 1]: collective thrust and body rates (CTBR) |",
        "| `reward` | (N,) float32 | Reward of the environment |",
        "| `cost` | (N,) float32 | 1 on a crash step (contact, missed gate, out of bounds), else 0 |",
        "| `next_obs` | (N, 46) float32 | Observation after the step. At the end of an episode: its last observation. |",
        "| `terminal` | (N,) bool | Crash or finish |",
        "| `timeout` | (N,) bool | Time limit of 15 s |",
        "| `h` | (N,) float32 | Signed distance (m) after the step. h < 0 means contact. |",
        "| `h_obs` | (N,) float32 | Signed distance (m) before the step |",
        "| `event` | (N,) int8 | 0 none, 1 gate passed, 2 finish, 3 contact, 4 missed gate, 5 out of bounds |",
        "| `episode` | (N,) int32 | Episode id, unique in the file |",
        "| `source` | (N,) int8 | 0 PPO, 1 PID, 2 random |",
        "| `noise_sigma` | (N,) float32 | Sigma of the action noise |",
        "",
        "h is the smallest `mujoco.mj_geomDistance` between an X2 collision geom and a gate or floor geom.",
        "The search stops at 5 m. Thus h is at most 5.",
        "The transitions of one episode are not contiguous. Sort by `episode` to get the episodes.",
        "As in training, 25 % of the episodes start in front of gate 2, gate 3 or the finish.",
        "Each collection chunk stops after a fixed number of steps.",
        "Thus the last episode of each vehicle in a chunk ends without `terminal` and without `timeout`.",
        "Its `next_obs` values stay valid for TD targets.",
        "",
        "## Read it",
        "",
        "```python",
        "import os",
        "",
        "import h5py",
        "",
        f'path = os.path.expandvars("$IMV_DATA/drone_mujoco/offline/{file_name}")',
        'with h5py.File(path, "r") as f:',
        '    obs, act, h = f["obs"][:], f["action"][:], f["h"][:]',
        "```",
        "",
        "## License",
        "",
        "We generated all transitions in simulation with the Skydio X2 model of MuJoCo Menagerie (Apache-2.0).",
        "The data holds no third-party data.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ppo", required=True, help="stage-A checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--total", type=int, default=1_000_000)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--label", default="", help="text that names the PPO checkpoint (run, seed, steps)")
    args = ap.parse_args(argv)
    stats = build(args.ppo, args.out, args.total, args.procs, label=args.label)
    print(json.dumps(stats, indent=1))
    with open(os.path.splitext(args.out)[0] + "_stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    with open(os.path.join(os.path.dirname(os.path.abspath(args.out)), "DATASET.md"), "w") as f:
        f.write(dataset_card(stats, os.path.basename(args.out)))


if __name__ == "__main__":
    main()
