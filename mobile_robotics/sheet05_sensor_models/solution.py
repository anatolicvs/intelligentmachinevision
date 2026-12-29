"""Sheet 05, sensor models: our reference solution.

Tasks in our words (sheet05.pdf p1-2, private copy):
  Ex 1   Two cell towers at x0 = (12, 4) and x1 = (5, 7) measure the distance to a phone: d0 = 3.9, d1 = 4.5.
         The noise is Gaussian with the VARIANCES 1 (tower 0) and 1.5 (tower 1), independent.
         (a) Is the phone more likely at the university m0 = (10, 8) or at home m1 = (6, 3)?
         (b) Plot the likelihood p(z | m) over the places m in 3D, with m0, m1, x0, x1. Is it a probability density?
         (c) Prior: home 0.7, university 0.3, any other place 0. Compute the answer of (a) again.
  Ex 2   Pen and paper: a sensor measures the range and the bearing to a landmark with a known identity.
         Gaussian noise with the variances sigma_r^2 and sigma_theta^2, range and bearing independent.
         Design p(z | x, l) and explain it. We write the result as code, so that the tests can check it.

The deep lesson fundamentals/mcl/README.md (stage 4) covers the beam and likelihood-field models of a laser.
Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import math

import numpy as np

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
normal_pdf = helpers.normal_pdf  # density of N(0, var) at e; `var` is a VARIANCE

TOWERS = np.array([[12.0, 4.0], [5.0, 7.0]])  # x0, x1 (sheet05.pdf p1)
VARIANCES = np.array([1.0, 1.5])  # sigma0^2, sigma1^2 (sheet05.pdf p1)
DISTANCES = np.array([3.9, 4.5])  # d0, d1 (sheet05.pdf p1)
UNIVERSITY = np.array([10.0, 8.0])  # m0 (sheet05.pdf p1)
HOME = np.array([6.0, 3.0])  # m1 (sheet05.pdf p1)
PRIOR_HOME, PRIOR_UNIVERSITY = 0.7, 0.3  # sheet05.pdf p1, Ex 1c


# --- Ex 1: a distance-only sensor -----------------------------------------------------------------

def likelihood(m, towers=TOWERS, d=DISTANCES, var=VARIANCES) -> np.ndarray:
    """Ex 1a: p(z | m) = prod_i N(d_i; |m - x_i|, var_i) for the places m, shape (2,) or (..., 2).

    The towers measure independently, so the joint density is the product of one density per tower.
    Returns an array of shape m.shape[:-1] (a 0-d array for one place).
    """
    m = np.asarray(m, dtype=float)
    towers, d, var = np.asarray(towers, float), np.asarray(d, float), np.asarray(var, float)
    expected = np.linalg.norm(m[..., None, :] - towers, axis=-1)  # (..., number of towers)
    return np.prod(normal_pdf(d - expected, var), axis=-1)


def likelihood_grid(xs, ys) -> np.ndarray:
    """Ex 1b: the likelihood on the grid of places (xs[i], ys[j]). Returns Z with Z[j, i] = p(z | (xs[i], ys[j]))."""
    X, Y = np.meshgrid(np.asarray(xs, float), np.asarray(ys, float))  # indexing "xy": shape (len(ys), len(xs))
    return likelihood(np.stack([X, Y], axis=-1))


def posterior(likelihoods, prior) -> np.ndarray:
    """Ex 1c: Bayes rule over a finite set of places: p(m_i | z) = p(z | m_i) p(m_i) / sum_j p(z | m_j) p(m_j)."""
    joint = np.asarray(likelihoods, float) * np.asarray(prior, float)
    return joint / joint.sum()


# --- Ex 2: a range-bearing sensor (pen and paper, L07 p33-34) --------------------------------------

def expected_measurement(x, landmark) -> np.ndarray:
    """Ex 2: the noise-free reading (r_hat, b_hat) of `landmark` l = (l_x, l_y) from the pose x = (x, y, theta).

    r_hat = |l - (x, y)|, b_hat = atan2(l_y - y, l_x - x) - theta, wrapped to [-pi, pi). Broadcasts over leading axes.
    """
    x, lm = np.asarray(x, float), np.asarray(landmark, float)
    dx, dy = lm[..., 0] - x[..., 0], lm[..., 1] - x[..., 1]
    b = np.arctan2(dy, dx) - x[..., 2]
    return np.stack([np.hypot(dx, dy), (b + math.pi) % (2.0 * math.pi) - math.pi], axis=-1)


def range_bearing_likelihood(z, x, landmark, var_r: float, var_b: float) -> np.ndarray:
    """Ex 2: p(z | x, l) = N(z_r - r_hat; 0, var_r) * N(wrap(z_b - b_hat); 0, var_b).

    The range and the bearing are independent, so the density is a product. The bearing error is the
    shorter way around the circle (wrap to [-pi, pi)). z = (z_r, z_b) with shape (2,) or (..., 2).
    """
    z = np.asarray(z, float)
    h = expected_measurement(x, landmark)
    e_r = z[..., 0] - h[..., 0]
    e_b = (z[..., 1] - h[..., 1] + math.pi) % (2.0 * math.pi) - math.pi
    return normal_pdf(e_r, var_r) * normal_pdf(e_b, var_b)
