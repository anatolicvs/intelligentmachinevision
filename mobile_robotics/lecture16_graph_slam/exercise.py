"""Lecture 16, graph-based SLAM: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 16
Read README.md of this folder first. The functions match solution.py one to one.

Conventions: a pose is x = (x, y, theta). The measurement z of an edge (i, j) is the pose of node j seen from
node i. The poses of a graph are an array of shape (n, 3). helpers.PoseGraph holds the edges as arrays:
graph.i, graph.j (m,), graph.z (m, 3), graph.info (m, 3, 3).
"""

from __future__ import annotations

import time  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402,F401
import scipy.sparse as sp  # noqa: E402,F401
import scipy.sparse.linalg as spla  # noqa: E402,F401

from mobile_robotics import course  # noqa: E402

helpers = course.sibling(__file__, "helpers")
PoseGraph = helpers.PoseGraph

KERNELS = ("l2", "huber", "cauchy", "gm")


# Task 1: the error of one edge and its Jacobians

def wrap_angle(a):
    """Task 1: return the angles a in [-pi, pi). It must work on a number and on an array."""
    raise NotImplementedError("lecture 16, Task 1: wrap angles into [-pi, pi)")


def edge_error(xi, xj, z):
    """Task 1: the error of edges with poses xi, xj and measurements z, all arrays of shape (..., 3).

    e[:2] = Rz^T (Ri^T (tj - ti) - tz)   and   e[2] = wrap(theta_j - theta_i - theta_z).
    Ri is the 2 x 2 rotation of theta_i, Rz the rotation of theta_z. Return shape (..., 3).
    Trap: wrap the angle error. A pose near +pi and one near -pi are close, not 2 pi apart.
    """
    raise NotImplementedError("lecture 16, Task 1: the error of an edge")


def edge_jacobians(xi, xj, z):
    """Task 1: return (A, B) with A = de/dxi and B = de/dxj, each of shape (..., 3, 3).

    Derive them from edge_error (README, Task 1). Test them against finite differences.
    """
    raise NotImplementedError("lecture 16, Task 1: the Jacobians of the error")


# Task 2: the sparse system, the gauge, one Gauss-Newton step

def edge_chi2(x, graph: PoseGraph) -> np.ndarray:
    """Task 2: return s_k = e_k^T Omega_k e_k for each edge k, shape (m,). x has shape (n, 3)."""
    raise NotImplementedError("lecture 16, Task 2: the squared error of each edge")


def build_system(x, graph: PoseGraph, weights=None):
    """Task 2: return (H, b) of the linearized problem at x.

    H: scipy.sparse matrix (3n x 3n), b: array (3n,). Edge k adds A^T W A to block (i, i), A^T W B to (i, j),
    B^T W A to (j, i), B^T W B to (j, j), A^T W e to b_i and B^T W e to b_j, with W = weights[k] * Omega_k.
    weights None means all 1. Trap: H gets several entries at one place; sum them (coo_matrix(...).tocsc() does).
    """
    raise NotImplementedError("lecture 16, Task 2: assemble H and b")


def solve_step(H, b, anchor: int = 0, damping: float = 0.0) -> np.ndarray:
    """Task 2: return dx (n, 3) that solves (H + damping * diag(H)) dx = -b with dx[anchor] = 0.

    Remove the 3 rows and the 3 columns of the anchor pose, solve the rest with scipy.sparse.linalg.spsolve,
    put zeros back at the anchor. Trap: without the anchor H is singular.
    """
    raise NotImplementedError("lecture 16, Task 2: solve for the increment with one pose fixed")


def apply_step(x, dx) -> np.ndarray:
    """Task 2: return x + dx (both (n, 3)) with the angles wrapped. Do not change x in place."""
    raise NotImplementedError("lecture 16, Task 2: add the increment")


def gauss_newton_step(x, graph: PoseGraph, anchor: int = 0, weights=None) -> np.ndarray:
    """Task 2: one Gauss-Newton step from x: build_system, solve_step, apply_step. Return the new poses."""
    raise NotImplementedError("lecture 16, Task 2: one Gauss-Newton step")


# Task 4: robust kernels (optimize uses them when kernel != "l2")

def robust_cost(s, kernel: str = "l2", delta: float = 1.0):
    """Task 4: rho(s) for an array of squared errors s >= 0.

    l2: s.  huber: s if s <= delta^2, else 2 delta sqrt(s) - delta^2.  cauchy: delta^2 log(1 + s / delta^2).
    gm (Geman-McClure): delta^2 s / (delta^2 + s). Raise ValueError for an unknown kernel.
    """
    raise NotImplementedError("lecture 16, Task 4: the robust cost rho(s)")


def robust_weight(s, kernel: str = "l2", delta: float = 1.0):
    """Task 4: the weight w = d rho / d s of each edge (an array like s). l2 gives all ones."""
    raise NotImplementedError("lecture 16, Task 4: the weights of reweighted least squares")


# Task 3: the loop

def optimize(graph: PoseGraph, x0=None, method: str = "gn", kernel: str = "l2", delta: float = 1.0,
             max_iters: int = 100, rel_tol: float = 1e-6, anchor: int = 0, damping0: float = 1e-4):
    """Task 3: minimize F(x) = sum_k rho(s_k) from x0 (default graph.poses). method "gn" or "lm".

    Return (x, log). log is a dict with these keys:
      "cost", "chi2"   lists: F and sum(s) at x0, then after each accepted step
      "iterations"     the number of linear solves
      "seconds"        the wall time
      "converged"      True if the stop rule fired: relative decrease of F in one accepted step <= rel_tol
      "stop"           "rel_tol", "max_iters", "diverged" (GN, non-finite F) or "damping" (LM, damping > 1e12)
    GN: one gauss_newton_step per iteration; accept every step.
    LM: dx = solve_step(H, b, anchor, damping); predicted = -(2 b.h + h.H h) with h = dx.ravel();
    gain = (F_old - F_new) / predicted. gain > 0: accept, damping *= max(1/3, 1 - (2 gain - 1)^3), nu = 2.
    Else: reject, damping *= nu, nu *= 2 (start with damping = damping0, nu = 2).
    Kernel != "l2": weights = robust_weight(s) at the current x (Task 4); F = sum(robust_cost(s)).
    """
    raise NotImplementedError("lecture 16, Task 3: the Gauss-Newton and Levenberg-Marquardt loops")


# Task 5: sparsity

def hessian_nnz(n_poses: int, i, j) -> int:
    """Task 5: predict the number of stored entries of H from the edges alone (no H needed)."""
    raise NotImplementedError("lecture 16, Task 5: predict the nonzeros of H")


def solve_dense(H, b, anchor: int = 0) -> np.ndarray:
    """Task 5: the same increment as solve_step (no damping), with H.toarray() and np.linalg.solve."""
    raise NotImplementedError("lecture 16, Task 5: the dense solve")


def factor_nnz(H, anchor: int = 0, ordering: str = "COLAMD") -> int:
    """Task 5: the nonzeros of L plus U of scipy.sparse.linalg.splu of the anchored H, for a column ordering.

    ordering is the permc_spec of splu: "NATURAL", "COLAMD" or "MMD_AT_PLUS_A".
    Use diag_pivot_thresh=0.0 and options={"SymmetricMode": True}: H is symmetric positive definite.
    """
    raise NotImplementedError("lecture 16, Task 5: the fill of the sparse factor")
