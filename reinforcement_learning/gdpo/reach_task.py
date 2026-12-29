"""A planar two-link arm that reaches a target, with three rewards of different scales (ours, NumPy).

The task of the CPU experiment of the GDPO lesson. One group = one start pose and one target. The policy runs G
times from the same start: G rollouts. Each rollout gets three rewards:

  success  1 if the hand ends within SUCCESS_RADIUS of the target, else 0               (binary, like "correct")
  limit    1 if no joint moves faster than SPEED_LIMIT in any step, else 0                 (binary, like "format")
  effort   -effort_scale * sum_t |dq_t / dt|^2 dt: joint-speed effort, a negative number  (continuous, its own scale)

Policy (Gaussian, closed loop): dq_t ~ N(k_t * J^+(q_t) e_t, sigma^2 I), with e_t = target - hand(q_t), J^+ the
damped pseudo-inverse of the arm Jacobian and k_t = sigmoid(theta_t), one gain for each of the T steps.
theta (T numbers) is the whole policy. Success wants large gains, the limit wants small early gains, the effort
wants small gains or none: the three rewards pull in different directions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

L1 = L2 = 0.5  # link lengths, m
T = 10  # steps of one rollout
DT = 0.1  # s per step
SIGMA = 0.03  # rad: exploration noise of each joint step
SUCCESS_RADIUS = 0.03  # m
SPEED_LIMIT = 3.0  # rad/s, so |dq| <= 0.3 rad per step
DAMPING = 0.05  # of the pseudo-inverse


def hand(q: np.ndarray) -> np.ndarray:
    """Forward kinematics: (..., 2) joint angles -> (..., 2) hand position."""
    a, b = q[..., 0], q[..., 0] + q[..., 1]
    return np.stack([L1 * np.cos(a) + L2 * np.cos(b), L1 * np.sin(a) + L2 * np.sin(b)], -1)


def jacobian(q: np.ndarray) -> np.ndarray:
    a, b = q[..., 0], q[..., 0] + q[..., 1]
    j = np.empty(q.shape[:-1] + (2, 2))
    j[..., 0, 0] = -L1 * np.sin(a) - L2 * np.sin(b)
    j[..., 0, 1] = -L2 * np.sin(b)
    j[..., 1, 0] = L1 * np.cos(a) + L2 * np.cos(b)
    j[..., 1, 1] = L2 * np.cos(b)
    return j


def damped_pinv_times(q: np.ndarray, e: np.ndarray) -> np.ndarray:
    """J^T (J J^T + damping^2 I)^-1 e for a batch."""
    j = jacobian(q)
    m = j @ np.swapaxes(j, -1, -2) + DAMPING**2 * np.eye(2)
    return np.einsum("...ji,...j->...i", j, np.linalg.solve(m, e[..., None])[..., 0])


def sample_starts(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """n start poses and n reachable targets (from random poses with a bent elbow)."""
    def pose(k):
        return np.stack([rng.uniform(-np.pi / 2, np.pi / 2, k), rng.uniform(0.4, 2.4, k)], -1)

    q0 = pose(n)
    target = hand(pose(n))
    return q0, target


@dataclass
class Rollouts:
    rewards: np.ndarray  # (B, G, 3): success, limit, effort (scaled)
    effort_raw: np.ndarray  # (B, G): sum |dq/dt|^2 dt, without the scale
    final_error: np.ndarray  # (B, G), m
    score: np.ndarray  # (B, G, T): d log pi / d theta_t of each rollout


def rollout(theta: np.ndarray, q0: np.ndarray, target: np.ndarray, group_size: int, rng: np.random.Generator,
            effort_scale: float = 1.0) -> Rollouts:
    """Run G rollouts from each of B starts. Returns rewards and the score function for the policy gradient."""
    b = len(q0)
    q = np.repeat(q0[:, None], group_size, 1)  # (B, G, 2)
    tgt = np.repeat(target[:, None], group_size, 1)
    k = 1.0 / (1.0 + np.exp(-theta))
    score = np.zeros((b, group_size, len(theta)))
    effort = np.zeros((b, group_size))
    max_speed = np.zeros((b, group_size))
    for t in range(len(theta)):
        direction = damped_pinv_times(q, tgt - hand(q))  # (B, G, 2)
        noise = rng.standard_normal(q.shape)
        dq = k[t] * direction + SIGMA * noise
        # d/d theta_t of log N(dq; k_t d, sigma^2 I) = (dq - k_t d) . d / sigma^2 * k_t (1 - k_t)
        score[..., t] = (noise * direction).sum(-1) / SIGMA * k[t] * (1 - k[t])
        effort += (dq**2).sum(-1) / DT
        max_speed = np.maximum(max_speed, np.abs(dq).max(-1) / DT)
        q = q + dq
    err = np.linalg.norm(hand(q) - tgt, axis=-1)
    rewards = np.stack([(err < SUCCESS_RADIUS).astype(float), (max_speed <= SPEED_LIMIT).astype(float),
                        -effort_scale * effort], -1)
    return Rollouts(rewards, effort, err, score)
