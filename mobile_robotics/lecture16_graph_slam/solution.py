"""Lecture 16, graph-based SLAM: our reference solution.

The course has no exercise sheet for this lecture. We wrote the tasks from the deck 16-graph-slam.pdf (private copy):
  Task 1   The error of one edge and its Jacobians (deck p21, p26).
  Task 2   The sparse system H, b over all edges; the gauge; one Gauss-Newton step (deck p27, p28).
  Task 3   The Gauss-Newton and Levenberg-Marquardt loops with a stop rule (deck p27).
  Task 4   Robust kernels (Huber, Cauchy, Geman-McClure) as iteratively reweighted least squares, against
           false loop closures.
  Task 5   Sparsity: the fill of H, dense against sparse solves, the fill of the factor (deck p30).

Conventions (ours): a pose is x = (x, y, theta). The measurement z of an edge (i, j) is the pose of node j seen
from node i. The error of an edge is the predicted pose of node j, seen from its measured pose,
e = t2v(Z^-1 (Xi^-1 Xj)), as in the g2o format (Grisetti et al. 2010, eq. 30).

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

from mobile_robotics import course  # noqa: E402

helpers = course.sibling(__file__, "helpers")
PoseGraph = helpers.PoseGraph

KERNELS = ("l2", "huber", "cauchy", "gm")


# ---------------------------------------------------------------------------------------------------------------
# Task 1: the error of one edge and its Jacobians
# ---------------------------------------------------------------------------------------------------------------

def wrap_angle(a):
    """Task 1: angles into [-pi, pi). Works on a number and on an array."""
    return (np.asarray(a, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def edge_error(xi, xj, z):
    """Task 1: the error e of edges with poses xi, xj and measurements z, arrays of shape (..., 3).

    e[:2] = Rz^T (Ri^T (tj - ti) - tz)      translation error, in the frame of the measured pose
    e[2]  = wrap(theta_j - theta_i - theta_z)
    """
    xi, xj, z = (np.asarray(v, dtype=float) for v in (xi, xj, z))
    ci, si = np.cos(xi[..., 2]), np.sin(xi[..., 2])
    cz, sz = np.cos(z[..., 2]), np.sin(z[..., 2])
    dx, dy = xj[..., 0] - xi[..., 0], xj[..., 1] - xi[..., 1]
    qx = ci * dx + si * dy - z[..., 0]                 # Ri^T (tj - ti) - tz
    qy = -si * dx + ci * dy - z[..., 1]
    return np.stack([cz * qx + sz * qy, -sz * qx + cz * qy,
                     wrap_angle(xj[..., 2] - xi[..., 2] - z[..., 2])], axis=-1)


def edge_jacobians(xi, xj, z):
    """Task 1: A = de/dxi and B = de/dxj, arrays of shape (..., 3, 3).

    A = [[-Rz^T Ri^T, Rz^T dRi^T/dtheta_i (tj - ti)], [0 0, -1]]
    B = [[ Rz^T Ri^T, 0],                              [0 0,  1]]
    """
    xi, xj, z = (np.asarray(v, dtype=float) for v in (xi, xj, z))
    ci, si = np.cos(xi[..., 2]), np.sin(xi[..., 2])
    cz, sz = np.cos(z[..., 2]), np.sin(z[..., 2])
    dx, dy = xj[..., 0] - xi[..., 0], xj[..., 1] - xi[..., 1]
    c, s = np.cos(xi[..., 2] + z[..., 2]), np.sin(xi[..., 2] + z[..., 2])    # Rz^T Ri^T = R(-(theta_i + theta_z))
    gx, gy = -si * dx + ci * dy, -ci * dx - si * dy                          # dRi^T/dtheta_i (tj - ti)
    shape = xi.shape[:-1] + (3, 3)
    a, b = np.zeros(shape), np.zeros(shape)
    a[..., 0, 0], a[..., 0, 1], a[..., 1, 0], a[..., 1, 1] = -c, -s, s, -c
    a[..., 0, 2], a[..., 1, 2] = cz * gx + sz * gy, -sz * gx + cz * gy
    a[..., 2, 2] = -1.0
    b[..., 0, 0], b[..., 0, 1], b[..., 1, 0], b[..., 1, 1] = c, s, -s, c
    b[..., 2, 2] = 1.0
    return a, b


# ---------------------------------------------------------------------------------------------------------------
# Task 2: the sparse system, the gauge, one Gauss-Newton step
# ---------------------------------------------------------------------------------------------------------------

def edge_chi2(x, graph: PoseGraph) -> np.ndarray:
    """Task 2: the squared error s_k = e_k^T Omega_k e_k of each edge (deck p26), shape (m,)."""
    x = np.asarray(x, dtype=float)
    e = edge_error(x[graph.i], x[graph.j], graph.z)
    return np.einsum("ma,mab,mb->m", e, graph.info, e)


def build_system(x, graph: PoseGraph, weights=None):
    """Task 2: H (3n x 3n, scipy.sparse CSC) and b (3n,) of the linearized problem at x.

    Edge k adds A^T W A to block (i, i), A^T W B to (i, j), B^T W A to (j, i), B^T W B to (j, j),
    A^T W e to b_i and B^T W e to b_j, with W = weights[k] * Omega_k (weights None: all 1).
    """
    x = np.asarray(x, dtype=float)
    n, m = len(x), graph.n_edges
    e = edge_error(x[graph.i], x[graph.j], graph.z)
    a, bj = edge_jacobians(x[graph.i], x[graph.j], graph.z)
    w = graph.info if weights is None else graph.info * np.asarray(weights, float)[:, None, None]
    wa = np.einsum("mab,mbc->mac", w, a)
    wb = np.einsum("mab,mbc->mac", w, bj)
    we = np.einsum("mab,mb->ma", w, e)
    blocks = [(graph.i, graph.i, np.einsum("mba,mbc->mac", a, wa)),
              (graph.i, graph.j, np.einsum("mba,mbc->mac", a, wb)),
              (graph.j, graph.i, np.einsum("mba,mbc->mac", bj, wa)),
              (graph.j, graph.j, np.einsum("mba,mbc->mac", bj, wb))]
    r3 = np.arange(3)
    rows = np.concatenate([np.broadcast_to(3 * p[:, None, None] + r3[None, :, None], (m, 3, 3)).ravel()
                           for p, _, _ in blocks])
    cols = np.concatenate([np.broadcast_to(3 * q[:, None, None] + r3[None, None, :], (m, 3, 3)).ravel()
                           for _, q, _ in blocks])
    vals = np.concatenate([v.ravel() for _, _, v in blocks])
    H = sp.coo_matrix((vals, (rows, cols)), shape=(3 * n, 3 * n)).tocsc()     # tocsc() sums duplicate entries
    b = np.zeros(3 * n)
    np.add.at(b, (3 * graph.i[:, None] + r3).ravel(), np.einsum("mba,mb->ma", a, we).ravel())
    np.add.at(b, (3 * graph.j[:, None] + r3).ravel(), np.einsum("mba,mb->ma", bj, we).ravel())
    return H, b


def _keep_mask(n3: int, anchor: int) -> np.ndarray:
    keep = np.ones(n3, dtype=bool)
    keep[3 * anchor:3 * anchor + 3] = False
    return keep


def solve_step(H, b, anchor: int = 0, damping: float = 0.0) -> np.ndarray:
    """Task 2: the increment dx (n, 3) that solves (H + damping * diag(H)) dx = -b with dx[anchor] = 0.

    The anchor removes the block row and the block column of one pose (Grisetti et al. 2010, p6).
    Without it H is singular: a rigid motion of all poses does not change any error.
    """
    keep = _keep_mask(H.shape[0], anchor)
    Hr = sp.csc_matrix(H)[keep][:, keep]
    if damping:
        Hr = Hr + damping * sp.diags(Hr.diagonal())
    dx = np.zeros(H.shape[0])
    dx[keep] = spla.spsolve(Hr.tocsc(), -np.asarray(b, float)[keep])
    return dx.reshape(-1, 3)


def apply_step(x, dx) -> np.ndarray:
    """Task 2: x + dx with the angles wrapped."""
    out = np.asarray(x, dtype=float) + np.asarray(dx, dtype=float).reshape(-1, 3)
    out[:, 2] = wrap_angle(out[:, 2])
    return out


def gauss_newton_step(x, graph: PoseGraph, anchor: int = 0, weights=None) -> np.ndarray:
    """Task 2: one Gauss-Newton step from x. Returns the new poses."""
    H, b = build_system(x, graph, weights)
    return apply_step(x, solve_step(H, b, anchor))


# ---------------------------------------------------------------------------------------------------------------
# Task 4: robust kernels (used by optimize when kernel != "l2")
# ---------------------------------------------------------------------------------------------------------------

def robust_cost(s, kernel: str = "l2", delta: float = 1.0):
    """Task 4: rho(s) of the squared error s >= 0. delta is the kernel width in units of sqrt(s).

    l2:     rho = s
    huber:  rho = s if s <= delta^2, else 2 delta sqrt(s) - delta^2
    cauchy: rho = delta^2 log(1 + s / delta^2)
    gm:     rho = delta^2 s / (delta^2 + s)            (Geman-McClure)
    """
    s = np.asarray(s, dtype=float)
    d2 = float(delta) ** 2
    if kernel == "l2":
        return s.copy()
    if kernel == "huber":
        return np.where(s <= d2, s, 2.0 * delta * np.sqrt(np.maximum(s, d2)) - d2)
    if kernel == "cauchy":
        return d2 * np.log1p(s / d2)
    if kernel == "gm":
        return d2 * s / (d2 + s)
    raise ValueError(f"unknown kernel {kernel!r}; known: {KERNELS}")


def robust_weight(s, kernel: str = "l2", delta: float = 1.0):
    """Task 4: the weight w = d rho / d s of each edge for iteratively reweighted least squares.

    For a large s: huber w ~ delta / sqrt(s), cauchy w ~ delta^2 / s, gm w ~ delta^4 / s^2.
    """
    s = np.asarray(s, dtype=float)
    d2 = float(delta) ** 2
    if kernel == "l2":
        return np.ones_like(s)
    if kernel == "huber":
        return np.where(s <= d2, 1.0, delta / np.sqrt(np.maximum(s, d2)))
    if kernel == "cauchy":
        return 1.0 / (1.0 + s / d2)
    if kernel == "gm":
        return (d2 / (d2 + s)) ** 2
    raise ValueError(f"unknown kernel {kernel!r}; known: {KERNELS}")


# ---------------------------------------------------------------------------------------------------------------
# Task 3: the loop
# ---------------------------------------------------------------------------------------------------------------

def optimize(graph: PoseGraph, x0=None, method: str = "gn", kernel: str = "l2", delta: float = 1.0,
             max_iters: int = 100, rel_tol: float = 1e-6, anchor: int = 0, damping0: float = 1e-4):
    """Task 3: minimize F(x) = sum_k rho(s_k) from x0 (default: graph.poses). method "gn" or "lm".

    GN: one gauss_newton_step per iteration; it accepts every step, also one that raises F.
    LM: the damped step (H + damping diag(H)) dx = -b. The gain = (actual decrease of F) / (decrease that the
    quadratic model predicts). gain > 0: accept, damping *= max(1/3, 1 - (2 gain - 1)^3), nu = 2.
    gain <= 0: reject, damping *= nu, nu *= 2 (Madsen, Nielsen, Tingleff 2004, Algorithm 3.16).
    Stop rule: the relative decrease of F in one accepted step is <= rel_tol (converged), or max_iters linear
    solves, or a non-finite F (GN), or a damping above 1e12 (LM).
    Returns (x, log): log["cost"] and log["chi2"] hold F and the plain chi2 after each accepted step (entry 0:
    at x0), log["iterations"] the number of linear solves, log["seconds"] the wall time, log["converged"],
    log["stop"] the reason.
    """
    if method not in ("gn", "lm"):
        raise ValueError("method must be 'gn' or 'lm'")
    x = np.asarray(graph.poses if x0 is None else x0, dtype=float).copy()

    def evaluate(poses):
        s = edge_chi2(poses, graph)
        cost = float(np.sum(s)) if kernel == "l2" else float(np.sum(robust_cost(s, kernel, delta)))
        return cost, s

    def weights_of(s):
        return None if kernel == "l2" else robust_weight(s, kernel, delta)

    t0 = time.perf_counter()
    cost, s = evaluate(x)
    log = {"method": method, "kernel": kernel, "delta": delta, "cost": [cost], "chi2": [float(np.sum(s))],
           "iterations": 0, "converged": False, "stop": "max_iters"}
    if method == "gn":
        while log["iterations"] < max_iters:
            x = gauss_newton_step(x, graph, anchor, weights_of(s))
            log["iterations"] += 1
            new_cost, s = evaluate(x)
            log["cost"].append(new_cost)
            log["chi2"].append(float(np.sum(s)))
            if not np.isfinite(new_cost):
                log["stop"] = "diverged"
                break
            if abs(cost - new_cost) <= rel_tol * cost:
                log["converged"], log["stop"] = True, "rel_tol"
                break
            cost = new_cost
    else:
        damping, nu = damping0, 2.0
        H, b = build_system(x, graph, weights_of(s))
        while log["iterations"] < max_iters:
            dx = solve_step(H, b, anchor, damping)
            log["iterations"] += 1
            h = dx.ravel()
            predicted = -(2.0 * (b @ h) + h @ (H @ h))      # decrease that the quadratic model promises
            trial = apply_step(x, dx)
            new_cost, new_s = evaluate(trial)
            gain = (cost - new_cost) / predicted if predicted > 0 else -1.0
            if gain > 0:                                  # accept: the cost fell
                done = (cost - new_cost) <= rel_tol * cost
                x, cost, s = trial, new_cost, new_s
                log["cost"].append(cost)
                log["chi2"].append(float(np.sum(s)))
                damping *= max(1.0 / 3.0, 1.0 - (2.0 * gain - 1.0) ** 3)
                nu = 2.0
                if done:
                    log["converged"], log["stop"] = True, "rel_tol"
                    break
                H, b = build_system(x, graph, weights_of(s))
            else:                                         # reject: stay, take a shorter step next time
                damping *= nu
                nu *= 2.0
                if damping > 1e12:
                    log["stop"] = "damping"
                    break
    log["seconds"] = time.perf_counter() - t0
    return x, log


# ---------------------------------------------------------------------------------------------------------------
# Task 5: sparsity
# ---------------------------------------------------------------------------------------------------------------

def hessian_nnz(n_poses: int, i, j) -> int:
    """Task 5: the number of stored entries of H: 9 per node with an edge, plus 2 x 9 per distinct node pair."""
    i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
    pairs = np.unique(np.stack([np.minimum(i, j), np.maximum(i, j)], axis=1)[i != j], axis=0)
    nodes = np.unique(np.concatenate([i, j]))
    return int(9 * (len(nodes) + 2 * len(pairs)))


def solve_dense(H, b, anchor: int = 0) -> np.ndarray:
    """Task 5: the same increment as solve_step, from a dense matrix and np.linalg.solve."""
    keep = _keep_mask(H.shape[0], anchor)
    dense = H.toarray() if sp.issparse(H) else np.asarray(H, dtype=float)
    dx = np.zeros(H.shape[0])
    dx[keep] = np.linalg.solve(dense[np.ix_(keep, keep)], -np.asarray(b, float)[keep])
    return dx.reshape(-1, 3)


def factor_nnz(H, anchor: int = 0, ordering: str = "COLAMD") -> int:
    """Task 5: the nonzeros of the sparse LU factors (L plus U) of the anchored H, for a column ordering.

    ordering: "NATURAL" (pose order), "COLAMD" or "MMD_AT_PLUS_A" (scipy.sparse.linalg.splu, permc_spec).
    """
    keep = _keep_mask(H.shape[0], anchor)
    Hr = sp.csc_matrix(H)[keep][:, keep].tocsc()
    lu = spla.splu(Hr, permc_spec=ordering, diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    return int(lu.L.nnz + lu.U.nnz)
