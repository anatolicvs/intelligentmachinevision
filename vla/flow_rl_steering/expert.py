# SPDX-License-Identifier: Apache-2.0
"""A scripted expert with noise, and the demonstrations that the base policy imitates.

The expert passes the box above or below (a coin flip per episode, so the data has two modes).
It drives to two corner waypoints at clearance c = RADIUS + margin from the box, then to the goal:
    c1 = (-(HALF_X + c), side (HALF_Y + c)),   c2 = (HALF_X + c, side (HALF_Y + c)),   goal.
Each episode draws a margin and a cruise speed; each control step adds Gaussian command noise.
Two styles of imperfect data (STYLES), both with about half of the episodes successful:
    narrow  the errors are per episode (margin below zero, low speed) and the noise is small (0.05 m/s):
            at a given state the chunks of the data differ little.
    wide    the margin is safe, but each command carries noise of 0.6 m/s: the chunks differ a lot.
"""
from __future__ import annotations

import numpy as np

from .env import HALF_X, HALF_Y, RADIUS, NavBatch

# margin: m, clearance beyond the sphere radius; speed: m/s, cruise speed;
# noise: m/s, standard deviation of the command noise at each control step
STYLES = {"narrow": {"noise": 0.05, "margin": (-0.08, 0.10), "speed": (0.3, 1.0)},
          "wide": {"noise": 0.6, "margin": (0.0, 0.10), "speed": (0.45, 1.0)}}


def expert_command(p: np.ndarray, goal: np.ndarray, side: np.ndarray, margin: np.ndarray,
                   speed: np.ndarray, half_y: float = HALF_Y["nominal"]) -> np.ndarray:
    """Noise-free velocity command (B, 2) toward the current waypoint. All inputs have the batch first."""
    c = RADIUS + margin
    x1, x2 = -(HALF_X + c), HALF_X + c
    y_pass = side * (half_y + c)
    target = np.where((p[:, 0] < x1)[:, None], np.stack((x1, y_pass), 1),
                      np.where((p[:, 0] < x2)[:, None], np.stack((x2, y_pass), 1), goal))
    delta = target - p
    dist = np.linalg.norm(delta, axis=1, keepdims=True)
    slow = np.where((p[:, 0] >= x2)[:, None], np.minimum(1.0, dist / 0.15), 1.0)  # slow down only at the goal
    return np.clip(speed[:, None] * slow * delta / np.maximum(dist, 1e-9), -1.0, 1.0)


def collect(episodes: int, seed: int, style: str = "narrow", batch: int = 1024, **override) -> dict:
    """Runs the noisy expert in the nominal scene. Returns the steps of all episodes, failures included.
    `override` replaces entries of STYLES[style] (noise, margin, speed).

    obs (N, 6), act (N, 2), episode (N,) index, step (N,) index in the episode, and for each episode
    success, collision and length.
    """
    par = {**STYLES[style], **override}
    rng = np.random.default_rng(seed)
    obs_l, act_l, ep_l, step_l = [], [], [], []
    succ, coll, length = [], [], []
    for first in range(0, episodes, batch):
        n = min(batch, episodes - first)
        env = NavBatch(n, "nominal")
        obs = env.reset(rng.integers(0, 2**31, size=n))
        side = np.where(rng.random(n) < 0.5, 1.0, -1.0)
        margin = rng.uniform(*par["margin"], size=n)
        speed = rng.uniform(*par["speed"], size=n)
        ep_s, ep_c = np.zeros(n, bool), np.zeros(n, bool)
        while not env.done.all():
            active = ~env.done
            cmd = expert_command(obs[:, :2].astype(float), env.goal, side, margin, speed)
            cmd = np.clip(cmd + par["noise"] * rng.standard_normal(cmd.shape), -1.0, 1.0)
            idx = np.flatnonzero(active)
            obs_l.append(obs[idx]), act_l.append(cmd[idx].astype(np.float32))
            ep_l.append(first + idx), step_l.append(env.t[idx].copy())
            res = env.step_chunk(cmd[:, None, :])
            ep_s |= res.success
            ep_c |= res.collision
            obs = res.obs
        succ.append(ep_s), coll.append(ep_c), length.append(env.t.copy())
    out = {"obs": np.concatenate(obs_l), "act": np.concatenate(act_l), "episode": np.concatenate(ep_l),
           "step": np.concatenate(step_l), "success": np.concatenate(succ), "collision": np.concatenate(coll),
           "length": np.concatenate(length)}
    order = np.lexsort((out["step"], out["episode"]))
    for k in ("obs", "act", "episode", "step"):
        out[k] = out[k][order]
    return out


def chunks(demos: dict, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Training pairs (observation, next `horizon` commands). Past the end of an episode the last command repeats."""
    obs, act, ep = demos["obs"], demos["act"], demos["episode"]
    n = len(obs)
    idx = np.arange(n)[:, None] + np.arange(horizon)[None, :]
    last = np.zeros(n, dtype=int)
    ends = np.flatnonzero(np.r_[ep[1:] != ep[:-1], True])        # last row of each episode
    starts = np.r_[0, ends[:-1] + 1]
    for s, e in zip(starts, ends):
        last[s:e + 1] = e
    idx = np.minimum(idx, last[:, None])
    return obs, act[idx].reshape(n, horizon * act.shape[1])
