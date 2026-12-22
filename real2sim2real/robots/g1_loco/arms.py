"""Random smooth arm and hand targets, and random commands (NumPy version for the CPU player and the evaluation).

The training task in env.py draws from the same distributions with JAX. A segment lasts 1 to 3 s.
In a segment the target moves from the start pose to a goal pose with the smoothstep 3s^2 - 2s^3,
so the target velocity is zero at both ends. A goal pose is default + a * (u - default) for each arm,
with u uniform inside 95 % of the joint range and an amplitude a uniform in [0, 1].
With probability P_DEFAULT a goal is the default pose.
"""
from __future__ import annotations

import numpy as np

from . import layout as L

SEGMENT_S = (1.0, 3.0)
P_DEFAULT = 0.2
RANGE_SHRINK = 0.95


def smoothstep(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def soft_range(rng_lo_hi: np.ndarray, shrink: float = RANGE_SHRINK) -> np.ndarray:
    c = rng_lo_hi.mean(axis=1)
    h = 0.5 * (rng_lo_hi[:, 1] - rng_lo_hi[:, 0]) * shrink
    return np.stack([c - h, c + h], axis=1)


class TargetSequence:
    """Smooth random targets for one joint group with two halves (left, right)."""

    def __init__(self, default: np.ndarray, joint_range: np.ndarray, rng: np.random.Generator):
        self.default = np.asarray(default, dtype=np.float64)
        self.lim = soft_range(np.asarray(joint_range, dtype=np.float64))
        self.rng = rng
        self.start = self.default.copy()
        self.goal = self._sample_goal()
        self.t, self.T = 0.0, self._sample_T()

    def _sample_T(self) -> float:
        return float(self.rng.uniform(*SEGMENT_S))

    def _sample_goal(self) -> np.ndarray:
        if self.rng.uniform() < P_DEFAULT:
            return self.default.copy()
        u = self.rng.uniform(self.lim[:, 0], self.lim[:, 1])
        n = self.default.size // 2
        amp = np.repeat(self.rng.uniform(0.0, 1.0, size=2), n)
        return self.default + amp * (u - self.default)

    def current(self) -> np.ndarray:
        return self.start + (self.goal - self.start) * smoothstep(self.t / self.T)

    def advance(self, dt: float) -> None:
        self.t += dt
        if self.t >= self.T:
            self.start, self.goal = self.goal, self._sample_goal()
            self.t, self.T = 0.0, self._sample_T()


def sample_command(rng: np.random.Generator, p_stand: float = 0.2, p_zero_vy: float = 0.3,
                   p_zero_yaw: float = 0.3) -> np.ndarray:
    """A random (vx, vy, yaw rate) in the indoor range; zero means stand still."""
    if rng.uniform() < p_stand:
        return np.zeros(3)
    c = rng.uniform(L.CMD_LOW, L.CMD_HIGH)
    if rng.uniform() < p_zero_vy:
        c[1] = 0.0
    if rng.uniform() < p_zero_yaw:
        c[2] = 0.0
    return np.zeros(3) if L.is_stand(c) else c
