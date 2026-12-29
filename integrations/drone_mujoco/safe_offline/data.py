"""Read an X2 gate offline data set (schema of integrations/drone_mujoco/rl/dataset.py) for EpiFlow.

The constraint function l (Section 3 of the EpiFlow paper: the state is safe while l(x) >= 0):

    l(x)  = clip(h_obs, L_FAIL, L_CAP)    h_obs: signed distance (m) from the X2 collision geoms to the
                                          nearest floor or gate geom before the step
    l(x') = L_FAIL                        after a crash step (contact, out of bounds, missed gate)
    l(x') = clip(h, L_FAIL, L_CAP)        after the finish

A terminal transition has no successor value, so the loader folds the last state into the label:

    ell = min{ l(x), gamma l(x') }   (terminal)        ell = l(x)   (all other transitions)

With this label the terminal targets of epiflow.py, min{ell, r - z} (Eq. 8) and ell (Eq. 32), equal the
exact values min{l(x), gamma min{l(x'), -z'}} and min{l(x), gamma l(x')} of a one-step tail. A time
limit (timeout) is not terminal: the targets bootstrap through it.

The range of z is the range of the discounted return-to-go in the data. The rule of the upstream code,
[min r, max r] / (1 - gamma), gives [-500, ...] here because the crash penalty (-5) is a one-time reward,
and a loose range wastes the resolution of the bisection.
"""
from __future__ import annotations

import json

import numpy as np

L_FAIL = -0.5  # m, value of a failure state
L_CAP = 1.0  # m, distances above this are "far": the safety value saturates there


def discounted_return_to_go(rew: np.ndarray, episode: np.ndarray, gamma: float) -> np.ndarray:
    """G_t = r_t + gamma G_{t+1} inside each episode.

    The files store the rows of parallel environments interleaved (one batch step after the other), so
    the rows of one episode are in time order but not next to each other: sort by episode (stable) first.
    """
    order = np.argsort(episode, kind="stable")
    r, e = rew[order].astype(np.float64), episode[order]
    g = np.zeros(len(r), dtype=np.float64)
    nxt = 0.0
    for t in range(len(r) - 1, -1, -1):
        if t == len(r) - 1 or e[t + 1] != e[t]:
            nxt = 0.0
        nxt = r[t] + gamma * nxt
        g[t] = nxt
    out = np.empty_like(g)
    out[order] = g
    return out


def load(path: str, gamma: float = 0.99, max_rows: int | None = None) -> dict:
    import h5py

    with h5py.File(path, "r") as f:
        d = {k: f[k][:max_rows] for k in f}
        meta = json.loads(f.attrs["meta"]) if "meta" in f.attrs else {}
    cost = d["cost"].astype(np.float32)
    term = d["terminal"].astype(bool)
    l_x = np.clip(d["h_obs"], L_FAIL, L_CAP).astype(np.float32)
    l_next = np.where(cost > 0, L_FAIL, np.clip(d["h"], L_FAIL, L_CAP)).astype(np.float32)
    ell = np.where(term, np.minimum(l_x, gamma * l_next), l_x).astype(np.float32)
    obs = d["obs"].astype(np.float32)
    rtg = discounted_return_to_go(d["reward"].astype(np.float64), d["episode"], gamma)
    return {
        "obs": obs,
        "act": np.clip(d["action"], -1.0, 1.0).astype(np.float32),
        "rew": d["reward"].astype(np.float32),
        "ell": ell,
        "next_obs": d["next_obs"].astype(np.float32),
        "terminal": term.astype(np.float32),
        "cost": cost,
        "episode": d["episode"],
        "obs_mean": obs.mean(0),
        "obs_std": obs.std(0) + 1e-3,
        "z_range": (float(rtg.min()), float(rtg.max())),
        "meta": meta,
        "stats": {
            "transitions": len(obs),
            "episodes": len(np.unique(d["episode"])),
            "terminal": int(term.sum()),
            "cost_steps": int(cost.sum()),
            "unsafe_ell_share": float(np.mean(ell < 0)),
            "return_to_go_range": [float(rtg.min()), float(rtg.max())],
        },
    }


ARRAYS = ("obs", "act", "rew", "ell", "next_obs", "terminal")
