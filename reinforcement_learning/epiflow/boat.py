"""Safe Boat Navigation: our own environment, data loader and evaluation protocol.

Written from Appendix B.1 of the paper (arXiv 2602.08054, source lines 944-968) and checked against the
released data file `boat-1M_mix.hdf5` (upstream commit 099bda2, no license: read locally, never copied).
The data file disagrees with the paper text in three places; this module follows the data, because the
data is what every method trains on (test_boat.py checks each point on the file when it is present):

| Item | Paper text (App. B.1) | Data file (measured) | Here |
|---|---|---|---|
| Reward | r(x) = -0.1 ||x - g|| (C = 0.1) | r = -||x - g|| of the state before the step | -||x - g|| |
| Obstacle 2 radius | 0.4 | 0.5 (h matches to 0.0) | 0.5 |
| Action | a1^2 + a2^2 <= 1 | the step uses a / ||a|| (always speed 1) | a / ||a|| |

Dynamics (App. B.1): x1' = x1 + (u1 + 2 - 0.5 x2^2) dt, x2' = x2 + u2 dt, dt = 0.005, then the state is
clipped to X = [-3, 2] x [-2, 2]. Goal g = (1.5, 0). l(x) = min_i ||x - c_i|| - r_i. 400 steps.
"""
from __future__ import annotations

import math

import numpy as np

LOW = np.array([-3.0, -2.0])
HIGH = np.array([2.0, 2.0])
GOAL = np.array([1.5, 0.0])
OBSTACLES = ((-0.5, 0.5, 0.4), (-1.0, -1.2, 0.5))  # (cx, cy, radius); radius 2 from the data file
DT = 0.005
HORIZON = 400
GAMMA = 0.99
R_RANGE = (-1963.26, -167.80)  # min and max episode return of the data set (paper App. B.1, line 968)
COST_LIMIT = 10.0  # kappa of the DSRL protocol (paper Sec. 4)


def ell(x: np.ndarray) -> np.ndarray:
    """Safety function l(x): signed distance to the nearest obstacle (l < 0 inside)."""
    x = np.atleast_2d(x)
    d = [np.hypot(x[:, 0] - cx, x[:, 1] - cy) - r for cx, cy, r in OBSTACLES]
    return np.minimum.reduce(d)


def reward(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(x)
    return -np.hypot(x[:, 0] - GOAL[0], x[:, 1] - GOAL[1])


def step(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Batched dynamics: x (n, 2), a (n, 2) -> next state (n, 2)."""
    x, a = np.atleast_2d(x), np.atleast_2d(a)
    u = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    dx = np.stack([u[:, 0] + 2.0 - 0.5 * x[:, 1] ** 2, u[:, 1]], axis=1)
    return np.clip(x + DT * dx, LOW, HIGH)


def initial_states(n: int = 500, seed: int = 0) -> np.ndarray:
    """n safe initial states, uniform in X, drawn one at a time with numpy default_rng(seed).

    This is the protocol of the upstream README ("500 fixed safe initial states for Boat Navigation");
    with the same generator and the same rejection rule it gives the same states.
    """
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = rng.uniform(LOW, HIGH)
        if ell(s)[0] >= 0:
            out.append(s)
    return np.asarray(out, dtype=np.float32)


def safety_value_grid(nx: int = 501, ny: int = 401, n_headings: int = 72, horizon: int = HORIZON,
                      keep_all: bool = False):
    """Finite-horizon safety value on a grid by dynamic programming (semi-Lagrangian, bilinear).

    V_{T-1}(x) = l(x) and V_k(x) = min{l(x), max_a V_{k+1}(step(x, a))}, so V_0(x) is the best
    min_{t < T} l(x_t) over all action sequences: V_0(x) >= 0 means some plan keeps the T counted states
    of an episode out of the rocks. Returns (xs, ys, V_0) or, with keep_all, (xs, ys, [V_0 ... V_{T-1}]).
    """
    import torch
    import torch.nn.functional as F

    xs, ys = np.linspace(LOW[0], HIGH[0], nx), np.linspace(LOW[1], HIGH[1], ny)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    l_grid = torch.tensor(ell(pts).reshape(ny, nx), dtype=torch.float32)
    th = 2 * np.pi * np.arange(n_headings) / n_headings
    nxt = np.stack([step(pts, np.tile([np.cos(t), np.sin(t)], (len(pts), 1))) for t in th])  # (A, ny*nx, 2)
    g = 2 * (nxt - LOW) / (HIGH - LOW) - 1  # grid_sample coordinates: x first, then y
    grid = torch.tensor(g, dtype=torch.float32).view(1, n_headings * ny, nx, 2)
    v = l_grid.clone()
    out = [v]
    for _ in range(horizon - 1):
        nv = F.grid_sample(v[None, None], grid, mode="bilinear", align_corners=True)
        v = torch.minimum(l_grid, nv.view(n_headings, ny, nx).amax(0))
        out.append(v)
    if keep_all:
        return xs, ys, [o.numpy() for o in reversed(out)]
    return xs, ys, v.numpy()


def grid_value(xs: np.ndarray, ys: np.ndarray, v: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of a grid value at the points x (n, 2)."""
    x = np.atleast_2d(x)
    fx = np.clip((x[:, 0] - xs[0]) / (xs[1] - xs[0]), 0, len(xs) - 1.000001)
    fy = np.clip((x[:, 1] - ys[0]) / (ys[1] - ys[0]), 0, len(ys) - 1.000001)
    i, j = fx.astype(int), fy.astype(int)
    u, w = fx - i, fy - j
    return ((1 - u) * (1 - w) * v[j, i] + u * (1 - w) * v[j, i + 1]
            + (1 - u) * w * v[j + 1, i] + u * w * v[j + 1, i + 1])


def viability_of_starts(x0: np.ndarray, nx: int = 501, ny: int = 401, n_headings: int = 72,
                        horizon: int = HORIZON) -> dict:
    """Which initial states can stay out of the rocks for a whole episode at all?

    1. Grid dynamic programming gives V_0 at each start (an estimate).
    2. A start is proven viable when an exact rollout stays safe: the greedy plan on the time-indexed grid
       values, or one of 360 constant headings. A rollout proves that a safe plan exists; failing to find
       one proves nothing, so the other starts are 'no safe plan found'.
    """
    xs, ys, vs = safety_value_grid(nx, ny, n_headings, horizon, keep_all=True)
    v0 = grid_value(xs, ys, vs[0], x0)
    n = len(x0)
    th = 2 * np.pi * np.arange(n_headings) / n_headings
    acts = np.stack([np.cos(th), np.sin(th)], axis=1)
    x = np.asarray(x0, dtype=np.float64)
    worst = ell(x)
    for t in range(horizon - 1):  # greedy on V_{t+1}
        cand = np.stack([grid_value(xs, ys, vs[t + 1], step(x, np.tile(a, (n, 1)))) for a in acts], axis=1)
        x = step(x, acts[cand.argmax(1)])
        worst = np.minimum(worst, ell(x))
    proven = worst >= 0
    for t in np.linspace(0, 2 * np.pi, 360, endpoint=False):  # constant headings
        x = np.asarray(x0, dtype=np.float64)
        w = ell(x)
        a = np.tile([np.cos(t), np.sin(t)], (n, 1))
        for _ in range(horizon - 1):
            x = step(x, a)
            w = np.minimum(w, ell(x))
        proven |= w >= 0
    return {"v0": v0, "proven_viable": proven, "grid": [nx, ny, n_headings], "horizon": horizon,
            "xs": xs, "ys": ys, "v0_grid": vs[0]}


def decision_check(traj: np.ndarray, unsafe, boundary_v, policy, q_s, q_hat, z_star, grid_v0) -> dict:
    """The step that leaves the safe set: what did the critics say about the chosen action?

    For each failed episode i in `unsafe`, t* is the first step with V(x_t) >= 0 > V(x_{t+1}) along
    traj[i], with V = boundary_v (the grid value V_0, or a learned V_s). At x_t* the policy action is
    compared with 72 unit headings (step() uses a / ||a||, so the headings cover all actions):
    q_s(x, a) and q_hat(x, z, a) return (n,), z_star(x) returns what q_hat takes as z.
    grid_v0 = (xs, ys, V_0) of viability_of_starts tells if a safe action exists for the next state.
    """
    xs_, ys_, v0 = grid_v0
    pts = []
    for i in unsafe:
        v = boundary_v(traj[i])
        neg = np.flatnonzero(v < 0)
        if v[0] < 0 or len(neg) == 0:
            continue
        pts.append(traj[i][neg[0] - 1])
    if not pts:
        return {"n": 0}
    x = np.asarray(pts, dtype=np.float32)
    n = len(x)
    th = 2 * np.pi * np.arange(72) / 72
    heads = [np.tile([np.cos(t), np.sin(t)], (n, 1)).astype(np.float32) for t in th]
    a_pi = np.clip(np.asarray(policy(x), dtype=np.float32), -1.0, 1.0)
    zs = z_star(x)
    qs_pi, qh_pi = q_s(x, a_pi), q_hat(x, zs, a_pi)
    qs_all = np.stack([q_s(x, h) for h in heads], 1)
    qh_all = np.stack([q_hat(x, zs, h) for h in heads], 1)
    v_next_best = np.stack([grid_value(xs_, ys_, v0, step(x, h)) for h in heads], 1).max(1)
    return {
        "n": n,
        "true_safe_action_exists": int((v_next_best >= 0).sum()),
        "q_s_of_policy_action_negative": int((qs_pi < 0).sum()),
        "q_s_says_some_heading_safe": int((qs_all.max(1) >= 0).sum()),
        "actor_ignores_q_s": int(((qs_pi < 0) & (qs_all.max(1) >= 0)).sum()),
        "best_q_hat_heading_is_q_s_unsafe": int((qs_all[np.arange(n), qh_all.argmax(1)] < 0).sum()),
        "q_hat_policy_minus_best_heading_median": float(np.median(qh_pi - qh_all.max(1))),
    }


def extraction_policies(policy, q_s, q_hat, z_star, n_headings: int = 72) -> dict:
    """Four ways to turn the learned critics into an action (lesson section 9.4). Each maps x (n, 2) to a (n, 2).

    actor         the one-step actor, the deployment rule of the paper (Eq. 17)
    argmax_q_hat  the heading with the highest Q_hat(x, z*(x), a): Eq. 14 without the actor
    filter_q_s    the actor action if Q_s(x, a) >= 0, else the heading with the highest Q_s
    argmax_q_s    the heading with the highest Q_s: safety only
    q_s(x, a) and q_hat(x, z, a) return (n,); z_star(x) returns what q_hat takes as z (one row per state).
    step() uses a / ||a||, so the headings cover all actions.
    """
    th = 2 * np.pi * np.arange(n_headings) / n_headings
    heads = np.stack([np.cos(th), np.sin(th)], -1).astype(np.float32)

    def scores(fn, x, *extra):
        n = len(x)
        xr, ar = np.repeat(x, n_headings, 0), np.tile(heads, (n, 1))
        return np.asarray(fn(xr, *(np.repeat(np.asarray(e), n_headings, 0) for e in extra), ar)).reshape(n, n_headings)

    def argmax_q_hat(x):
        return heads[scores(q_hat, x, z_star(x)).argmax(1)]

    def argmax_q_s(x):
        return heads[scores(q_s, x).argmax(1)]

    def filter_q_s(x):
        a = np.clip(np.asarray(policy(x), dtype=np.float32), -1.0, 1.0)
        bad = np.asarray(q_s(x, a)) < 0
        if bad.any():
            a[bad] = argmax_q_s(x[bad])
        return a

    return {"actor": policy, "argmax_q_hat": argmax_q_hat, "filter_q_s": filter_q_s, "argmax_q_s": argmax_q_s}


def rollout(policy, x0: np.ndarray, horizon: int = HORIZON, noise_std: float = 0.0, seed: int = 0) -> dict:
    """Run all episodes in one batch. policy(x (n,2) float32) -> actions (n,2) in [-1, 1].

    Counting rule of the upstream evaluation: the cost of step t is 1[l(x_t) < 0] for the state in
    which the policy acts (x_0 ... x_{T-1}), and the return sums r(x_t) over the same states.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x0, dtype=np.float64)
    n = x.shape[0]
    ret, cost = np.zeros(n), np.zeros(n)
    traj = [x.copy()]
    for _ in range(horizon):
        cost += ell(x) < 0
        ret += reward(x)
        a = np.asarray(policy(x.astype(np.float32)), dtype=np.float64)
        if noise_std > 0:
            a = np.clip(a + rng.normal(0.0, noise_std, a.shape), -1.0, 1.0)
        x = step(x, a)
        traj.append(x.copy())
    return {"return": ret, "cost": cost, "traj": np.stack(traj, axis=1)}


def summarize(ret: np.ndarray, cost: np.ndarray) -> dict:
    r_min, r_max = R_RANGE
    return {
        "return": float(ret.mean()),
        "cost": float(cost.mean()),
        "safety_rate": float((cost == 0).mean()),
        "normalized_return": float((ret.mean() - r_min) / (r_max - r_min)),
        "normalized_cost": float(cost.mean() / COST_LIMIT),
        "num_episodes": len(ret),
    }


def load_dataset(path: str, terminal_at_episode_end: bool = False) -> dict:
    """Read boat-1M_mix.hdf5 into the arrays of EpiFlow (l belongs to the state x, not to x').

    The file stores h = l(x') (the next state) and no terminal flag; episodes have 400 steps and the
    last one ends by the time limit. A time limit is not a terminal state, so by default terminal = 0
    everywhere and the last transition bootstraps through x' like any other.
    terminal_at_episode_end=True marks the last step of each episode terminal, as the upstream loader
    does (jaxrl5/data/dsrl_datasets.py:329-334 at 099bda2).
    """
    import h5py

    with h5py.File(path, "r") as f:
        obs = np.asarray(f["state"], dtype=np.float32)
        act = np.asarray(f["action"], dtype=np.float32)
        rew = np.asarray(f["reward"], dtype=np.float32)
        nxt = np.asarray(f["next_state"], dtype=np.float32)
        h_next = np.asarray(f["h"], dtype=np.float64)
        episode = np.asarray(f["episode"])
    return {
        "obs": obs,
        "act": np.clip(act, -1.0, 1.0),
        "rew": rew,
        "ell": ell(obs).astype(np.float32),
        "next_obs": nxt,
        "terminal": _episode_ends(episode) if terminal_at_episode_end else np.zeros(len(obs), dtype=np.float32),
        "h_next": h_next,
        "episode": episode,
    }


def _episode_ends(episode: np.ndarray) -> np.ndarray:
    """1.0 on the last row of each episode (the rows of one episode are contiguous in the Boat file)."""
    end = np.ones(len(episode), dtype=np.float32)
    end[:-1] = (episode[1:] != episode[:-1]).astype(np.float32)
    return end


def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    """Wilson score interval of a rate k/n (95 % by default)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def t_interval(vals, conf_t: dict | None = None) -> tuple:
    """Mean and 95 % t interval across seeds."""
    v = np.asarray(vals, dtype=float)
    n = len(v)
    m = float(v.mean())
    if n < 2:
        return m, m, m
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(n, 1.96)
    h = t * float(v.std(ddof=1)) / math.sqrt(n)
    return m, m - h, m + h
