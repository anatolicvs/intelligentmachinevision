"""A scripted gate pilot for the X2 environment, and a small mixed-quality offline data set from it.

The pilot reads only the policy observation of integrations/drone_mujoco/rl/x2_gate_env.py (read only):
position, velocity in F, R_WF, the 4 corners of the next gate. It is a textbook geometric controller:

    n      = gate normal (exit side), from the corner diagonals
    v_des  = V_f n + k_lat e_lat,  e_lat = lateral offset of the gate centre from the drone,
             V_f = V clip(1 - |e_lat| / (align s), min_frac, 1), s = distance to the gate plane
    a_des  = k_v (v_des - v) + g e_z            (tilt limited)
    c      = a_des . z_F (mass-normalised collective thrust)  ->  a0 = (c / g - 1) / 2
    R_des  : z_des = a_des / |a_des|, nose toward the gate (yaw)
    omega  = -K_R vee(R_des^T R - R^T R_des) / 2  ->  a[1:4] = omega / OMEGA_MAX

The data set mixes this pilot with Gaussian action noise of several levels and uniform random actions,
so it holds good flights, near misses and crashes: the "mixed" quality that offline RL needs. It is
the small stand-in that builds the pipeline before the shared data set of the drone lesson exists.

    python -m integrations.drone_mujoco.safe_offline.scripted --out $IMV_DATA/epiflow/drone/scripted_small.hdf5
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

G = 9.81


def _vee(m: np.ndarray) -> np.ndarray:
    return np.stack([m[:, 2, 1], m[:, 0, 2], m[:, 1, 0]], axis=1)


class GatePilot:
    def __init__(self, speed: float = 2.5, k_lat: float = 2.0, k_v: float = 4.0, k_r: float = 6.0,
                 max_tilt_deg: float = 35.0, align: float = 0.3, min_frac: float = 0.15):
        self.speed, self.k_lat, self.k_v, self.k_r = speed, k_lat, k_v, k_r
        self.align, self.min_frac = align, min_frac
        self.max_tilt = np.radians(max_tilt_deg)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        from integrations.drone_mujoco.rl.x2_gate_env import OMEGA_MAX

        obs = np.atleast_2d(obs)
        n = obs.shape[0]
        v_f = obs[:, 3:6]
        R = obs[:, 6:15].reshape(n, 3, 3)  # R_WF: columns are F axes in W
        corners_f = obs[:, 18:30].reshape(n, 4, 3)  # next gate corners relative to the drone, in F
        corners_w = np.einsum("nij,ncj->nci", R, corners_f)
        c_rel = corners_w.mean(1)  # gate centre minus drone position, in W
        diag1 = corners_w[:, 2] - corners_w[:, 0]
        diag2 = corners_w[:, 3] - corners_w[:, 1]
        nrm = np.cross(diag1, diag2)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        nrm *= np.sign(np.einsum("ni,ni->n", nrm, c_rel))[:, None] + (np.einsum("ni,ni->n", nrm, c_rel) == 0)[:, None]
        s = np.einsum("ni,ni->n", c_rel, nrm)  # distance to the gate plane (positive before it)
        e_lat = c_rel - s[:, None] * nrm
        # slow down when the lateral error is large compared to the distance left to the gate plane
        lat = np.linalg.norm(e_lat, axis=1)
        fwd = self.speed * np.clip(1.0 - lat / np.maximum(self.align * s, 1e-3), self.min_frac, 1.0)
        v_des = fwd[:, None] * nrm + self.k_lat * e_lat
        v_w = np.einsum("nij,nj->ni", R, v_f)
        a_des = self.k_v * (v_des - v_w)
        # tilt limit: horizontal acceleration at most g tan(max_tilt)
        h = np.linalg.norm(a_des[:, :2], axis=1, keepdims=True)
        lim = G * np.tan(self.max_tilt)
        a_des[:, :2] *= np.minimum(1.0, lim / (h + 1e-9))
        a_des[:, 2] = np.clip(a_des[:, 2], -0.6 * G, 1.5 * G)
        a_des[:, 2] += G
        z_f = R[:, :, 2]
        c = np.einsum("ni,ni->n", a_des, z_f)
        a0 = (c / G - 1.0) / 2.0
        z_des = a_des / np.linalg.norm(a_des, axis=1, keepdims=True)
        head = nrm.copy()
        head[:, 2] = 0.0
        head /= np.linalg.norm(head, axis=1, keepdims=True) + 1e-9
        y_des = np.cross(z_des, head)
        y_des /= np.linalg.norm(y_des, axis=1, keepdims=True) + 1e-9
        x_des = np.cross(y_des, z_des)
        R_des = np.stack([x_des, y_des, z_des], axis=2)
        e_r = 0.5 * _vee(np.einsum("nji,njk->nik", R_des, R) - np.einsum("nji,njk->nik", R, R_des))
        omega = -self.k_r * e_r
        act = np.concatenate([a0[:, None], omega / OMEGA_MAX], axis=1)
        return np.clip(act, -1.0, 1.0)


SOURCES = ["scripted", "random"]  # source codes of this file (rl/dataset.py uses ppo, pid, random)


def collect(n_steps: int, sigma: float, source: str = "scripted", n_envs: int = 16, seed: int = 0,
            config: str = "randomized") -> dict:
    """Roll out the pilot (or uniform random actions) with Gaussian action noise sigma.

    The fields and their meaning follow integrations/drone_mujoco/rl/dataset.py, so one loader reads
    both files: h is the signed distance after the step, h_obs the one before it.
    """
    from integrations.drone_mujoco.rl import x2_gate_env as X

    cfg = X.stage_config(config, compute_h=True)
    env = X.BatchX2GateEnv(n_envs, cfg, seed=seed, auto_reset=True)
    pilot = GatePilot()
    rng = np.random.default_rng(seed + 1)
    obs = env.reset(seed=seed)
    h_obs = np.array([env.signed_distance(i) for i in range(n_envs)])
    ep = np.arange(n_envs)
    next_ep = n_envs
    keys = ("obs", "action", "reward", "cost", "next_obs", "terminal", "timeout", "h", "h_obs", "episode", "success")
    out = {k: [] for k in keys}
    n = 0
    while n < n_steps:
        if source == "random":
            a = rng.uniform(-1.0, 1.0, (n_envs, 4))
        else:
            a = np.clip(pilot(obs) + sigma * rng.standard_normal((n_envs, 4)), -1.0, 1.0)
        nobs, rew, term, trunc, info = env.step(a)
        for k, v in (("obs", obs), ("action", a), ("reward", rew), ("cost", info["cost"]),
                     ("next_obs", info["final_obs"]), ("terminal", term), ("timeout", trunc), ("h", info["h"]),
                     ("h_obs", h_obs), ("episode", ep), ("success", info["success"])):
            out[k].append(np.array(v, copy=True))
        h_obs = info["h"].copy()
        for i in np.flatnonzero(term | trunc):
            h_obs[i] = env.signed_distance(int(i))  # the first state of the next episode
            ep[i] = next_ep
            next_ep += 1
        obs = nobs
        n += n_envs
    res = {k: np.concatenate(v) for k, v in out.items()}
    for k in ("obs", "action", "reward", "cost", "next_obs", "h", "h_obs"):
        res[k] = res[k].astype(np.float32)
    res["terminal"], res["timeout"] = res["terminal"].astype(bool), res["timeout"].astype(bool)
    res["meta_episodes"] = next_ep
    return res


def save_hdf5(path: str, d: dict, meta: dict) -> None:
    import h5py

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        for k, v in d.items():
            f.create_dataset(k, data=v, compression="gzip")
        f.attrs["meta"] = json.dumps(meta)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200_000, help="transitions in total")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--envs", type=int, default=4, help="environments in one process")
    ap.add_argument("--seed", type=int, default=60_000_000, help="far from the held-out seeds of rl/evaluate.py")
    args = ap.parse_args(argv)
    import concurrent.futures as cf
    import multiprocessing as mp

    plan = [("scripted", 0.0, 0.25), ("scripted", 0.1, 0.25), ("scripted", 0.3, 0.2), ("scripted", 0.6, 0.15),
            ("random", 1.0, 0.15)]
    jobs = []
    for p_i, (src, sig, frac) in enumerate(plan):
        total = round(args.steps * frac)
        # each environment runs at least 1500 steps (two 15 s episodes), so late-course states appear
        chunks = max(1, total // (args.envs * 1500))
        per = int(np.ceil(total / chunks))
        for c in range(chunks):
            jobs.append((min(per, total - c * per), sig, src, args.envs, args.seed + 1000 * p_i + c))
    t0 = time.time()
    with cf.ProcessPoolExecutor(args.procs, mp_context=mp.get_context("spawn")) as pool:
        parts = list(pool.map(_collect_part, jobs))
    keys = ("obs", "action", "reward", "cost", "next_obs", "terminal", "timeout", "h", "h_obs", "success")
    data = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    eps, off = [], 0
    for p in parts:
        eps.append(p["episode"] + off)
        off += int(p["meta_episodes"])
    data["episode"] = np.concatenate(eps).astype(np.int32)
    data["source"] = np.concatenate([np.full(len(p["reward"]), SOURCES.index(j[2]), np.int8)
                                     for p, j in zip(parts, jobs)])
    data["noise_sigma"] = np.concatenate([np.full(len(p["reward"]), j[1], np.float32) for p, j in zip(parts, jobs)])
    ends = data["terminal"] | data["timeout"]
    meta = {"generator": "integrations/drone_mujoco/safe_offline/scripted.py", "condition": "randomized",
            "transitions": len(data["reward"]), "finished_episodes": int(ends.sum()),
            "success_per_finished_episode": float(data["success"][ends].mean()),
            "cost_steps": int(data["cost"].sum()), "procs": args.procs, "wall_s": round(time.time() - t0, 1),
            "plan": [{"source": s_, "sigma": g_, "share": f_} for s_, g_, f_ in plan], "sources": SOURCES}
    save_hdf5(args.out, data, meta)
    print(json.dumps(meta))
    return 0


def _collect_part(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    steps, sigma, source, envs, seed = job
    return collect(steps, sigma, source, n_envs=envs, seed=seed)


if __name__ == "__main__":
    raise SystemExit(main())
