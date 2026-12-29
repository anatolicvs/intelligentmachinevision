"""Sheet 04, sampling and the odometry motion model: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 04
Read README.md of this folder first. The functions match solution.py one to one.
Rule of Ex 1: the only random calls allowed are rng.random(...) and rng.uniform(...). A test checks it.
"""

from __future__ import annotations

import math
import timeit  # noqa: F401  (Ex 1d)

import numpy as np

ALPHA_SHEET = (0.1, 0.1, 0.01, 0.01)  # sheet04.pdf p2, Ex 2c: (alpha1, alpha2, alpha3, alpha4)
X_SHEET = (2.0, 4.0, 0.0)  # sheet04.pdf p2, Ex 2c: pose (x, y, theta) before the motion
U_SHEET = (math.pi / 2, 0.0, 1.0)  # sheet04.pdf p2, Ex 2c: odometry in the SHEET order (rot1, rot2, trans)
N_SHEET = 5000  # sheet04.pdf p2, Ex 2c
REJECTION_WIDTH = 5.0  # half width of the rejection box in standard deviations


# --- Ex 1: normal samples from uniform samples ----------------------------------------------------

def sample_normal_twelve(rng: np.random.Generator, mu: float, var: float, n: int = 1) -> np.ndarray:
    """Ex 1a: return n samples of N(mu, var) as an array of shape (n,).

    Use mu + 1/2 * (sum of 12 draws of U(-sigma, sigma)) with sigma = sqrt(var) (L06 p22).
    Note: var is the VARIANCE (the sheet asks for it), not the standard deviation.
    """
    raise NotImplementedError("sheet 04, Ex 1a: normal samples from the sum of 12 uniforms")


def sample_normal_rejection(rng: np.random.Generator, mu: float, var: float, n: int = 1) -> np.ndarray:
    """Ex 1b: return n samples of N(mu, var) by rejection sampling (L06 p42-43).

    Draw x uniform in [mu - REJECTION_WIDTH sigma, mu + REJECTION_WIDTH sigma] and y uniform in [0, f(mu)].
    Keep x when y <= f(x), with f the normal density. Repeat until you have n samples.
    For var == 0 return n copies of mu (the density has no finite maximum then).
    """
    raise NotImplementedError("sheet 04, Ex 1b: normal samples by rejection sampling")


def sample_normal_boxmuller(rng: np.random.Generator, mu: float, var: float, n: int = 1) -> np.ndarray:
    """Ex 1c: return n samples of N(mu, var) with x = cos(2 pi u1) sqrt(-2 log u2) (sheet04.pdf p1).

    Trap: rng.random() can return 0.0, and log(0) is -inf. Make u2 lie in (0, 1].
    """
    raise NotImplementedError("sheet 04, Ex 1c: normal samples by Box-Muller")


SAMPLERS = {
    "twelve_uniforms": sample_normal_twelve,
    "rejection": sample_normal_rejection,
    "box_muller": sample_normal_boxmuller,
}


def time_samplers(rng: np.random.Generator, n_calls: int = 1000, n_vector: int = 100_000,
                  repeat: int = 5) -> dict[str, dict[str, float]]:
    """Ex 1d: time each sampler with the module timeit.

    Return {name: {"per_call_us": ..., "vectorized_ns_per_sample": ...}} with these names:
    the three keys of SAMPLERS, "np.random.normal" and "Generator.normal" (rng.normal).
    per_call_us: microseconds for one call that draws 1 sample (average over n_calls calls).
    vectorized_ns_per_sample: nanoseconds per sample for one call that draws n_vector samples.
    Use timeit.repeat(..., repeat=repeat) and keep the minimum of the runs.
    """
    raise NotImplementedError("sheet 04, Ex 1d: time the samplers with timeit")


# --- Ex 2: the odometry motion model (L06 p11-13, p24) --------------------------------------------

def sample_motion_model(rng: np.random.Generator, x, u, alpha, sampler: str = "box_muller") -> np.ndarray:
    """Ex 2a: return one new pose for each pose in x (L06 p24).

    x: pose (3,) or poses (N, 3) as (x, y, theta). Return an array with the same shape as x.
    u = (rot1, rot2, trans): the order of the SHEET, not the order of the motion.
    alpha = (alpha1, alpha2, alpha3, alpha4). The noise of each part has a standard deviation, for example
    alpha1 |rot1| + alpha2 |trans| (L06 p24). Draw it with SAMPLERS[sampler]: pass the VARIANCE (std ** 2).
    """
    raise NotImplementedError("sheet 04, Ex 2a: sample the odometry motion model")


def evaluate_motion_model(rng: np.random.Generator, x=X_SHEET, u=U_SHEET, alpha=ALPHA_SHEET, n: int = N_SHEET,
                          sampler: str = "box_muller") -> np.ndarray:
    """Ex 2c: evaluate the motion model n times for the same x, u and alpha. Return the (n, 3) poses."""
    raise NotImplementedError("sheet 04, Ex 2c: 5000 samples of the motion model")


# --- Ex 3: the circle of the velocity model (pen and paper; L06 p29-35) ---------------------------

def circle_center_from_velocities(x, v: float, w: float) -> np.ndarray:
    """Ex 3a: return the center (x_c, y_c) of the circle that the robot drives with constant v and w != 0.

    Derive it on paper first (README, Ex 3). x = (x, y, theta).
    """
    raise NotImplementedError("sheet 04, Ex 3a: circle center from the velocities")


def mu_from_poses(x, x_next) -> float:
    """Ex 3c: return mu of the sheet from the start pose x = (x, y, theta) and the end position x_next[:2]."""
    raise NotImplementedError("sheet 04, Ex 3c: mu from the two poses")


def circle_center_from_poses(x, x_next) -> np.ndarray:
    """Ex 3b: return the center = midpoint of the chord + mu * (y - y', x' - x), with mu of Ex 3c."""
    raise NotImplementedError("sheet 04, Ex 3b: circle center from the two poses")
