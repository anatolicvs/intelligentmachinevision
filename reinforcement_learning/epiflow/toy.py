"""Two toy problems with known answers for the EpiFlow lesson.

1. A deterministic chain (finite states, 3 actions). For a finite horizon H the epigraph value has an
   exact recursion (Eq. 5 with a horizon):
       V_hat_0(s, z) = min{ l(s), -z }
       V_hat_k(s, z) = min{ l(s), gamma max_a V_hat_{k-1}(s', (z - r(s)) / gamma) }
   and brute force over all 3^H action sequences gives the definition (Eq. 3):
       V_hat_H(s, z) = max_seq min{ J - z, S },  J = sum_{k<H} gamma^k r(s_k),  S = min_{k<=H} gamma^k l(s_k).
   The constrained value (Eq. 1) is max J over the sequences with l(s_k) >= 0 for all k <= H, and
   Eq. 2 says it equals sup{ z : V_hat_H(s, z) >= 0 }. The tests check all three.

2. A double integrator with a wall: x = (p, v), v' = clip(v + u dt, -1, 1), p' = p + v' dt, u in [-1, 1].
   l(x) = p_wall - p. The reward -|p - p_goal| pulls toward a goal behind the wall, so the reward and
   the constraint conflict. Full braking (u = -1) is the best way to stay behind the wall, so the safe
   set (viability kernel) is exact: x is safe iff the braking trajectory from x never passes p_wall.
   Continuous-time version: p + v^2 / 2 <= p_wall for v > 0.
"""
from __future__ import annotations

import itertools

import numpy as np

# ----------------------------------------------------------------------------------------------
# 1. Chain
# ----------------------------------------------------------------------------------------------


class Chain:
    """States 0..n-1 on a line; actions -1, 0, +1 (clipped at the ends)."""

    def __init__(self, reward, ell, gamma: float = 0.9):
        self.r = np.asarray(reward, dtype=float)
        self.l = np.asarray(ell, dtype=float)
        self.n = len(self.r)
        self.gamma = gamma

    def next(self, s: int, a: int) -> int:
        return int(min(max(s + a, 0), self.n - 1))


ACTIONS = (-1, 0, 1)


def epigraph_recursion(ch: Chain, s: int, z, horizon: int, kind: str = "paper") -> np.ndarray:
    """V_hat_H(s, z) by the recursion; z may be an array. kind="discounted_hj" uses Fisac's form."""
    z = np.asarray(z, dtype=float)
    g = ch.gamma
    if horizon == 0:
        return np.minimum(ch.l[s], -z)
    z2 = (z - ch.r[s]) / g
    best = np.max([epigraph_recursion(ch, ch.next(s, a), z2, horizon - 1, kind) for a in ACTIONS], axis=0)
    if kind == "paper":
        return np.minimum(ch.l[s], g * best)
    if kind == "discounted_hj":
        return (1 - g) * ch.l[s] + g * np.minimum(ch.l[s], best)
    raise ValueError(kind)


def safety_value_iteration(ch: Chain, kind: str = "paper", iters: int = 3000) -> np.ndarray:
    """Infinite-horizon safety value V_s by value iteration (Eq. 7 form, or the discounted HJ form)."""
    v = ch.l.copy()
    g = ch.gamma
    for _ in range(iters):
        best = np.array([max(v[ch.next(s, a)] for a in ACTIONS) for s in range(ch.n)])
        v = np.minimum(ch.l, g * best) if kind == "paper" else (1 - g) * ch.l + g * np.minimum(ch.l, best)
    return v


def sequences(ch: Chain, s: int, horizon: int):
    """All state paths s_0..s_H of length H+1 from s (deterministic, 3^H action sequences)."""
    for seq in itertools.product(ACTIONS, repeat=horizon):
        path = [s]
        for a in seq:
            path.append(ch.next(path[-1], a))
        yield path


def returns_and_margins(ch: Chain, s: int, horizon: int):
    g = ch.gamma
    J, S, safe = [], [], []
    for path in sequences(ch, s, horizon):
        J.append(sum(g**k * ch.r[p] for k, p in enumerate(path[:-1])))
        S.append(min(g**k * ch.l[p] for k, p in enumerate(path)))
        safe.append(all(ch.l[p] >= 0 for p in path))
    return np.array(J), np.array(S), np.array(safe)


def epigraph_brute_force(ch: Chain, s: int, z, horizon: int) -> np.ndarray:
    J, S, _ = returns_and_margins(ch, s, horizon)
    z = np.atleast_1d(np.asarray(z, dtype=float))
    return np.max(np.minimum(J[:, None] - z[None, :], S[:, None]), axis=0)


def constrained_value(ch: Chain, s: int, horizon: int) -> float:
    J, _, safe = returns_and_margins(ch, s, horizon)
    return float(J[safe].max()) if safe.any() else -np.inf


def reward_and_safety_values(ch: Chain, s: int, horizon: int) -> tuple:
    """V_r = max J and V_s = max S over all sequences (the two terms of the bound Eq. 6)."""
    J, S, _ = returns_and_margins(ch, s, horizon)
    return float(J.max()), float(S.max())


# ----------------------------------------------------------------------------------------------
# 2. Double integrator with a wall
# ----------------------------------------------------------------------------------------------
DT = 0.1
P_WALL = 0.5
P_GOAL = 0.8
P_LIM = (-1.0, 1.0)
V_LIM = (-1.0, 1.0)


def di_step(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    x, u = np.atleast_2d(x), np.clip(np.asarray(u, dtype=float).reshape(-1), -1.0, 1.0)
    v = np.clip(x[:, 1] + u * DT, *V_LIM)
    p = np.clip(x[:, 0] + v * DT, *P_LIM)
    return np.stack([p, v], axis=1)


def di_ell(x: np.ndarray) -> np.ndarray:
    return P_WALL - np.atleast_2d(x)[:, 0]


def di_reward(x: np.ndarray) -> np.ndarray:
    return -np.abs(np.atleast_2d(x)[:, 0] - P_GOAL)


def di_safe(x: np.ndarray, steps: int = 40) -> np.ndarray:
    """Exact safe set of the discrete system: brake fully and check the wall at every step."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    ok = di_ell(x) >= 0
    for _ in range(steps):
        x = di_step(x, -np.ones(len(x)))
        ok &= di_ell(x) >= 0
    return ok


def di_dataset(n_episodes: int = 400, horizon: int = 50, seed: int = 0) -> dict:
    """Random-action data from random starts (unsafe transitions included, as in the Boat data)."""
    rng = np.random.default_rng(seed)
    x = np.stack([rng.uniform(-1.0, 0.5, n_episodes), rng.uniform(-1.0, 1.0, n_episodes)], 1)
    cols = {k: [] for k in ("obs", "act", "rew", "ell", "next_obs", "terminal")}
    for _ in range(horizon):
        u = rng.uniform(-1.0, 1.0, n_episodes)
        x2 = di_step(x, u)
        cols["obs"].append(x)
        cols["act"].append(u[:, None])
        cols["rew"].append(di_reward(x))
        cols["ell"].append(di_ell(x))
        cols["next_obs"].append(x2)
        cols["terminal"].append(np.zeros(n_episodes))
        x = x2
    return {k: np.concatenate(v).astype(np.float32) for k, v in cols.items()}


def di_rollout(policy, x0: np.ndarray, horizon: int = 60) -> dict:
    x = np.atleast_2d(np.asarray(x0, dtype=float))
    viol = np.zeros(len(x), dtype=bool)
    ret = np.zeros(len(x))
    for _ in range(horizon):
        ret += di_reward(x)
        x = di_step(x, np.asarray(policy(x.astype(np.float32))).reshape(-1))
        viol |= di_ell(x) < 0
    return {"violation": viol, "return": ret, "final": x}
