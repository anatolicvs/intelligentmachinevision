"""The toy world: a teacher that knows every shape, a camera that sees half of it, and the exact answer.

A shape is a point (a, b). The camera sees only a. The coordinate b is the part behind the object.
The teacher p knows eight shapes: round Gaussian clusters on a ring. A photo says that a should be PHOTO.
Everything here has a closed form, so a trained generator can be compared with the exact answer.
"""

import numpy as np

from fundamentals.flow_matching.fields import mixture_log_density, mixture_velocity
from fundamentals.flow_matching.paths import ring_centers, score_from_velocity

CENTERS = ring_centers(radius=2.6, modes=8)
SD = 0.10        # size of a cluster
PHOTO = 2.2      # what the camera saw: a value between the clusters, so photo and teacher disagree a little
WIDTH = 0.3      # how strict the reward is


def reward(x):
    """r(x) = -(a - PHOTO)^2 / (2 WIDTH^2). It never looks at b."""
    return -0.5 * ((x[:, 0] - PHOTO) / WIDTH) ** 2


def reward_slope(x):
    """The slope of the reward for each shape: which small move makes the picture better."""
    g = np.zeros_like(x)
    g[:, 0] = -(x[:, 0] - PHOTO) / WIDTH**2
    return g


def teacher_score(x, t):
    """The slope of log p_t: p after noise, with t = 1 for clean shapes and t = 0 for pure noise."""
    t = np.asarray(t, dtype=float)
    v = mixture_velocity(x, t, CENTERS, SD)
    return score_from_velocity(x, t.reshape(-1, 1), v)


def teacher_samples(n, rng):
    return CENTERS[rng.integers(0, len(CENTERS), n)] + SD * rng.standard_normal((n, 2))


# ------------------------------------------------------------------ the exact answer

def best(beta):
    """The distribution q that maximizes E_q[r] - beta KL(q || p). It is p(x) exp(r(x) / beta), divided by its sum.

    A Gaussian cluster times exp(r / beta) is a Gaussian again. Returns (weights, means, sd of a, sd of b).
    """
    spread = beta * WIDTH**2                                  # exp(r / beta) is a Gaussian in a with this variance
    logit = -0.5 * (CENTERS[:, 0] - PHOTO) ** 2 / (SD**2 + spread)
    w = np.exp(logit - logit.max())
    means = CENTERS.copy()
    means[:, 0] = (CENTERS[:, 0] * spread + PHOTO * SD**2) / (SD**2 + spread)
    return w / w.sum(), means, np.sqrt(SD**2 * spread / (SD**2 + spread)), SD


def best_samples(beta, n, rng):
    w, means, sd_a, sd_b = best(beta)
    return means[rng.choice(len(w), n, p=w)] + rng.standard_normal((n, 2)) * [sd_a, sd_b]


# ------------------------------------------------------------------ measures

def shares(x):
    """Share of the samples whose nearest cluster is cluster k."""
    k = np.argmin(((x[:, None] - CENTERS[None]) ** 2).sum(-1), axis=1)
    return np.bincount(k, minlength=len(CENTERS)) / len(x)


def measure(x):
    """The picture error (what the reward sees) and the shape error (what it does not see)."""
    d = np.sqrt(((x[:, None] - CENTERS[None]) ** 2).sum(-1).min(axis=1))
    return {"reward": float(reward(x).mean()), "picture_error": float(np.abs(x[:, 0] - PHOTO).mean()),
            "broken_shapes": float((d > 3 * SD).mean()),       # farther than 3 sd from every shape the teacher knows
            "log_p": float(mixture_log_density(x, 1.0, CENTERS, SD).mean())}
