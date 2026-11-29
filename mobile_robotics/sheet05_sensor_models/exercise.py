"""Sheet 05, sensor models: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 05
Read README.md of this folder first. The functions match solution.py one to one.
"""

from __future__ import annotations

import math  # noqa: F401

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
    """Ex 1a: return p(z | m) = prod_i N(d_i; |m - x_i|, var_i) for the places m.

    m has shape (2,) for one place or (..., 2) for many places. Return an array of shape m.shape[:-1].
    Use normal_pdf(e, var): its second argument is a VARIANCE.
    """
    raise NotImplementedError("sheet 05, Ex 1a: the likelihood p(z | m) of the two towers")


def likelihood_grid(xs, ys) -> np.ndarray:
    """Ex 1b: return Z with Z[j, i] = p(z | (xs[i], ys[j])), shape (len(ys), len(xs)). Use likelihood()."""
    raise NotImplementedError("sheet 05, Ex 1b: the likelihood on a grid of places")


def posterior(likelihoods, prior) -> np.ndarray:
    """Ex 1c: return p(m_i | z) for a finite set of places, from p(z | m_i) and the prior p(m_i). Sum 1."""
    raise NotImplementedError("sheet 05, Ex 1c: Bayes rule with a prior")


# --- Ex 2: a range-bearing sensor (pen and paper, L07 p33-34) --------------------------------------

def expected_measurement(x, landmark) -> np.ndarray:
    """Ex 2: return the noise-free reading (r_hat, b_hat) of `landmark` l = (l_x, l_y) from pose x = (x, y, theta).

    The bearing is measured from the heading theta and lies in [-pi, pi). Shapes: x (..., 3), landmark (..., 2).
    """
    raise NotImplementedError("sheet 05, Ex 2: the expected range and bearing")


def range_bearing_likelihood(z, x, landmark, var_r: float, var_b: float) -> np.ndarray:
    """Ex 2: return p(z | x, l) for z = (z_r, z_b), shape (2,) or (..., 2). var_r, var_b are VARIANCES.

    Derive the model on paper first (README, Ex 2). Trap: a bearing error of 2 pi - 0.01 is an error of 0.01.
    """
    raise NotImplementedError("sheet 05, Ex 2: the range-bearing sensor model p(z | x, l)")
