"""Sheet 04, sampling and the odometry motion model: our reference solution.

Tasks in our words (sheet04.pdf p1-3, private copy):
  Ex 1   Three samplers of N(mu, sigma^2). Their inputs are the mean and the VARIANCE. Their only source of
         randomness is uniform samples. (a) Sum of 12 uniforms (L06 p22). (b) Rejection sampling (L06 p42-43).
         (c) Box-Muller: x = cos(2 pi u1) sqrt(-2 log u2). Time all three with timeit, and numpy.random.normal too.
  Ex 2   (a) The odometry motion model as a sampler (L06 p24): pose x_t, odometry u_t = (rot1, rot2, trans)
             in the order of the sheet, noise parameters alpha. Draw the noise with the samplers of Ex 1.
         (b) Call it again and again with the same inputs: what comes out?
         (c) 5000 samples for x_t = (2, 4, 0), u_t = (pi/2, 0, 1), alpha = (0.1, 0.1, 0.01, 0.01). Plot (x, y).
  Ex 3   Pen and paper, the velocity model (L06 p29-35). (a) The center of the circle from (v, w).
         (b) The center lies on the perpendicular bisector of the chord. (c) mu from the two poses.
         We write the three results as code, so that the tests can check the derivation on random arcs.

Reuse: Ex 3a and 3b call fundamentals/mcl/motion.py (`velocity_circle_center`, `circle_center_from_poses`).
The deep lesson fundamentals/mcl/README.md (stage 1 and 2) measures more: KS tests, tails, the pose density.

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import math
import timeit

import numpy as np

from fundamentals.mcl import motion as mcl_motion

ALPHA_SHEET = (0.1, 0.1, 0.01, 0.01)  # sheet04.pdf p2, Ex 2c: (alpha1, alpha2, alpha3, alpha4)
X_SHEET = (2.0, 4.0, 0.0)  # sheet04.pdf p2, Ex 2c: pose (x, y, theta) before the motion
U_SHEET = (math.pi / 2, 0.0, 1.0)  # sheet04.pdf p2, Ex 2c: odometry in the SHEET order (rot1, rot2, trans)
N_SHEET = 5000  # sheet04.pdf p2, Ex 2c
REJECTION_WIDTH = 5.0  # half width of the rejection box in standard deviations (solution 04 p1 uses 5 too)


# --- Ex 1: normal samples from uniform samples ----------------------------------------------------

def sample_normal_twelve(rng: np.random.Generator, mu: float, var: float, n: int = 1) -> np.ndarray:
    """Ex 1a: n samples of N(mu, var). mu + 1/2 * sum of 12 draws of U(-sigma, sigma), sigma = sqrt(var) (L06 p22).

    Each U(-sigma, sigma) has variance sigma^2 / 3. Twelve of them, times 1/4, have variance sigma^2.
    """
    sigma = math.sqrt(var)
    return mu + 0.5 * rng.uniform(-sigma, sigma, size=(n, 12)).sum(axis=1)


def sample_normal_rejection(rng: np.random.Generator, mu: float, var: float, n: int = 1) -> np.ndarray:
    """Ex 1b: n samples of N(mu, var) by rejection sampling (L06 p42-43).

    Draw x uniform in [mu - 5 sigma, mu + 5 sigma] and y uniform in [0, f(mu)]. Keep x when y <= f(x).
    The box cuts the tails beyond 5 sigma: they hold 5.7e-7 of the mass. One proposal in four is accepted.
    """
    if var == 0.0:
        return np.full(n, float(mu))
    sigma = math.sqrt(var)
    f_max = 1.0 / math.sqrt(2.0 * math.pi * var)
    out = np.empty(0)
    while out.size < n:
        m = 4 * (n - out.size) + 16  # about 4 proposals per accepted sample
        x = rng.uniform(mu - REJECTION_WIDTH * sigma, mu + REJECTION_WIDTH * sigma, m)
        y = rng.uniform(0.0, f_max, m)
        keep = y <= f_max * np.exp(-0.5 * (x - mu) ** 2 / var)
        out = np.concatenate([out, x[keep]])
    return out[:n]


def sample_normal_boxmuller(rng: np.random.Generator, mu: float, var: float, n: int = 1) -> np.ndarray:
    """Ex 1c: n samples of N(mu, var) by Box-Muller: x = cos(2 pi u1) sqrt(-2 log u2) is N(0, 1).

    rng.random() is in [0, 1). We use u2 = 1 - rng.random() in (0, 1], so that log(u2) is finite.
    """
    u1 = rng.random(n)
    u2 = 1.0 - rng.random(n)
    return mu + math.sqrt(var) * np.cos(2.0 * math.pi * u1) * np.sqrt(-2.0 * np.log(u2))


SAMPLERS = {
    "twelve_uniforms": sample_normal_twelve,
    "rejection": sample_normal_rejection,
    "box_muller": sample_normal_boxmuller,
}


def time_samplers(rng: np.random.Generator, n_calls: int = 1000, n_vector: int = 100_000,
                  repeat: int = 5) -> dict[str, dict[str, float]]:
    """Ex 1d: time each sampler with timeit, one sample per call and n_vector samples per call.

    Returns {name: {"per_call_us": ..., "vectorized_ns_per_sample": ...}} for the three samplers of Ex 1,
    for numpy.random.normal (the function that the sheet names) and for Generator.normal.
    We keep the minimum of `repeat` runs: other processes can only make a run slower.
    """
    funcs = {name: (lambda size, f=f: f(rng, 0.0, 1.0, size)) for name, f in SAMPLERS.items()}
    funcs["np.random.normal"] = lambda size: np.random.normal(0.0, 1.0, size)
    funcs["Generator.normal"] = lambda size: rng.normal(0.0, 1.0, size)
    out = {}
    for name, f in funcs.items():
        one = min(timeit.repeat(lambda f=f: f(1), number=n_calls, repeat=repeat)) / n_calls
        many = min(timeit.repeat(lambda f=f: f(n_vector), number=1, repeat=repeat)) / n_vector
        out[name] = {"per_call_us": one * 1e6, "vectorized_ns_per_sample": many * 1e9}
    return out


# --- Ex 2: the odometry motion model (L06 p11-13, p24) --------------------------------------------

def sample_motion_model(rng: np.random.Generator, x, u, alpha, sampler: str = "box_muller") -> np.ndarray:
    """Ex 2a: one new pose for each pose in x (L06 p24).

    x: pose (3,) or poses (N, 3) as (x, y, theta). u = (rot1, rot2, trans), the order of the sheet.
    alpha = (alpha1, alpha2, alpha3, alpha4). The noise of each part has a STANDARD DEVIATION linear in the
    motion (L06 p13). The samplers of Ex 1 take a variance, so we pass the square of that number.
    Returns the new pose(s) with the shape of x. Theta is not wrapped, as on L06 p24.
    """
    x = np.asarray(x, dtype=float)
    poses = np.atleast_2d(x)
    n = poses.shape[0]
    rot1, rot2, trans = (float(v) for v in u)
    a1, a2, a3, a4 = alpha
    std_rot1 = a1 * abs(rot1) + a2 * abs(trans)
    std_trans = a3 * abs(trans) + a4 * (abs(rot1) + abs(rot2))
    std_rot2 = a1 * abs(rot2) + a2 * abs(trans)
    draw = SAMPLERS[sampler]
    rot1_hat = rot1 + draw(rng, 0.0, std_rot1 ** 2, n)
    trans_hat = trans + draw(rng, 0.0, std_trans ** 2, n)
    rot2_hat = rot2 + draw(rng, 0.0, std_rot2 ** 2, n)
    heading = poses[:, 2] + rot1_hat
    out = np.column_stack([poses[:, 0] + trans_hat * np.cos(heading),
                           poses[:, 1] + trans_hat * np.sin(heading),
                           heading + rot2_hat])
    return out.reshape(x.shape)


def evaluate_motion_model(rng: np.random.Generator, x=X_SHEET, u=U_SHEET, alpha=ALPHA_SHEET, n: int = N_SHEET,
                          sampler: str = "box_muller") -> np.ndarray:
    """Ex 2c: evaluate the motion model n times for the same pose and odometry. Returns (n, 3) poses."""
    return sample_motion_model(rng, np.tile(np.asarray(x, dtype=float), (n, 1)), u, alpha, sampler)


# --- Ex 3: the circle of the velocity model (pen and paper; L06 p29-35) ---------------------------

def circle_center_from_velocities(x, v: float, w: float) -> np.ndarray:
    """Ex 3a: center (x - v/w sin theta, y + v/w cos theta) of the circle for constant (v, w), w != 0."""
    return mcl_motion.velocity_circle_center(np.asarray(x, dtype=float), v, w)


def mu_from_poses(x, x_next) -> float:
    """Ex 3c: mu = 1/2 [(x - x') cos th + (y - y') sin th] / [(y - y') cos th - (x - x') sin th].

    The denominator is 0 for a straight motion: the circle has no finite center then.
    """
    px, py, th = (float(v) for v in x)
    qx, qy = float(x_next[0]), float(x_next[1])
    c, s = math.cos(th), math.sin(th)
    return 0.5 * ((px - qx) * c + (py - qy) * s) / ((py - qy) * c - (px - qx) * s)


def circle_center_from_poses(x, x_next) -> np.ndarray:
    """Ex 3b: center = midpoint of the chord + mu (y - y', x' - x), with mu of Ex 3c. No velocities needed."""
    return mcl_motion.circle_center_from_poses(np.asarray(x, dtype=float), np.asarray(x_next, dtype=float))
