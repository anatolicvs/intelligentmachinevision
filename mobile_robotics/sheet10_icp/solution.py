"""Sheet 10, ICP: our reference solution.

Tasks in our words (sheet10.pdf p1, private copy):
  Ex 1   Essay: why robots need ICP, and one choice for each of the four ICP stages (deck 18-icp p15). See README.md.
  Ex 2   Closest-point matching: re-order the points of P so that they match the points of X. Test on the shuffled sets.
  Ex 3   Proof: if the centred sets are equal (X' = P'), the SVD solution gives R = I. See README.md; the tests check it.
Extension (ours, FACT_SHEET.md section 7.3): 2D ICP variants on simulated LiDAR scan pairs, and the reusable
`scan_match(reference, current, initial_pose)` for later lessons (grid-based SLAM, lecture 15).

Shapes: the sheet functions take point sets (2, N) or (3, N), one point per column, as the framework does.
`scan_match` and its parts take scans (N, 2), one point per row. A pose is (x, y, theta).

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")

REJECTIONS = ("none", "distance", "trimmed")
SAMPLINGS = ("all", "uniform", "normal_space")
METRICS = ("point_to_point", "point_to_line")


# ------------------------------------------------------------------------------------------ the sheet


def closest_point_matching(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Ex 2: re-order the columns of P so that column j of the result is the partner of X[:, j].

    Greedy over all pairs: take the closest pair of two unmatched points, fix it, repeat.
    The result is a permutation of the columns of P. A point of X can lose its nearest point of P to a
    closer pair; it then gets the nearest point that is still free.
    """
    X, P = np.asarray(X, float), np.asarray(P, float)
    if X.shape != P.shape:
        raise ValueError(f"a re-ordering needs sets of the same shape, not {X.shape} and {P.shape}")
    n = X.shape[1]
    d2 = np.sum((X[:, :, None] - P[:, None, :]) ** 2, axis=0)       # d2[j, i] = |X_j - P_i|^2
    rows, cols = np.unravel_index(np.argsort(d2, axis=None, kind="stable"), d2.shape)
    free_x, free_p = np.ones(n, bool), np.ones(n, bool)
    matched = np.empty_like(P)
    left = n
    for j, i in zip(rows, cols):
        if free_x[j] and free_p[i]:
            matched[:, j] = P[:, i]
            free_x[j] = free_p[i] = False
            left -= 1
            if left == 0:
                break
    return matched


def rigid_transform_svd(X: np.ndarray, P: np.ndarray, guard: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Ex 3 and deck 18-icp p8-10: the R, t that minimize sum_i |x_i - R p_i - t|^2 for paired columns.

    Centre both sets, W = sum_i x'_i p'_i^T = U S V^T, R = U V^T, t = mu_x - R mu_p.
    np.linalg.svd returns V^T as its third output, so R = U @ Vt.
    guard=True: if det(U V^T) = -1 (a reflection), flip the sign of the last singular direction.
    That gives the best proper rotation. guard=False is the formula of deck p10 as printed.
    """
    X, P = np.asarray(X, float), np.asarray(P, float)
    mu_x, mu_p = X.mean(axis=1), P.mean(axis=1)
    W = (X - mu_x[:, None]) @ (P - mu_p[:, None]).T
    U, _, Vt = np.linalg.svd(W)
    D = np.eye(X.shape[0])
    if guard and np.linalg.det(U @ Vt) < 0.0:
        D[-1, -1] = -1.0
    R = U @ D @ Vt
    return R, mu_x - R @ mu_p


def icp(X: np.ndarray, P: np.ndarray, do_matching: bool = True, iterations: int = 10):
    """Given (not a task): the ICP loop of the sheet with your two functions. Returns helpers.SheetICPResult."""
    return helpers.icp_sheet(X, P, closest_point_matching if do_matching else None, rigid_transform_svd, iterations)


# ------------------------------------------------------------------------------------------ extension


def point_to_line_step(src: np.ndarray, dst: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extension (deck 18-icp p30): one Gauss-Newton step of the point-to-line error.

    Pairs (src_i, dst_i) with the unit normal n_i of the line at dst_i. Error: sum_i (n_i . (R(a) src_i + t - dst_i))^2.
    Linearize R(a) src ~ src + a (-src_y, src_x) and solve the 3 x 3 least-squares problem.
    Returns the step (dx, dy, da) in the frame of dst, and J^T J.
    """
    src, dst, normals = (np.asarray(a, float) for a in (src, dst, normals))
    residual = np.sum(normals * (src - dst), axis=1)
    J = np.column_stack([normals[:, 0], normals[:, 1], normals[:, 1] * src[:, 0] - normals[:, 0] * src[:, 1]])
    step = np.linalg.lstsq(J, -residual, rcond=None)[0]
    return step, J.T @ J


def reject_pairs(distances: np.ndarray, method: str = "trimmed", max_distance: float = 0.5,
                 keep_fraction: float = 0.8) -> np.ndarray:
    """Extension (deck 18-icp p32-34): a boolean mask of the pairs to keep.

    none:      keep all pairs.
    distance:  keep the pairs with distance <= max_distance.
    trimmed:   sort by distance and keep the ceil(keep_fraction * N) best pairs (trimmed ICP).
    """
    distances = np.asarray(distances, float)
    if method == "none":
        return np.ones(distances.shape, bool)
    if method == "distance":
        return distances <= max_distance
    if method == "trimmed":
        keep = np.zeros(distances.shape, bool)
        keep[np.argsort(distances, kind="stable")[: int(math.ceil(keep_fraction * distances.size))]] = True
        return keep
    raise ValueError(f"method must be one of {REJECTIONS}, not {method!r}")


def select_points(normals: np.ndarray, n: int, method: str = "normal_space", bins: int = 18,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Extension (deck 18-icp p18-21): indices of n points to use. normals: (N, 2) unit normals.

    all:           all N indices.
    uniform:       n indices spread evenly over the scan order.
    normal_space:  put the points into `bins` bins of the normal angle modulo pi. Take one random point
                   from each non-empty bin in turn, until n points. Rare directions get as many points as common ones.
    """
    normals = np.asarray(normals, float)
    total = len(normals)
    if method == "all" or n >= total:
        return np.arange(total)
    if method == "uniform":
        return np.unique(np.round(np.linspace(0, total - 1, n)).astype(int))
    if method != "normal_space":
        raise ValueError(f"method must be one of {SAMPLINGS}, not {method!r}")
    rng = np.random.default_rng(0) if rng is None else rng
    angle = np.mod(np.arctan2(normals[:, 1], normals[:, 0]), np.pi)
    which = np.minimum((angle / np.pi * bins).astype(int), bins - 1)
    queues = [list(rng.permutation(np.flatnonzero(which == b))) for b in range(bins)]
    chosen = []
    while len(chosen) < n:
        for queue in queues:
            if queue and len(chosen) < n:
                chosen.append(queue.pop())
    return np.sort(np.array(chosen, int))


def scan_match(reference: np.ndarray, current: np.ndarray, initial_pose=(0.0, 0.0, 0.0), *,
               metric: str = "point_to_line", rejection: str = "trimmed", keep_fraction: float = 0.8,
               max_distance: float = 0.5, sampling: str = "all", n_samples: int | None = None,
               max_iterations: int = 50, tolerance: float = 1e-5, patience: int = 3, k_normals: int = 7,
               seed: int = 0):
    """Extension: 2D ICP scan matching. Reusable by later lessons (grid-based SLAM, lecture 15).

    reference:     (N, 2) points in the reference frame (an earlier scan, or map points).
    current:       (M, 2) points in the frame of the current sensor.
    initial_pose:  (x, y, theta), a guess of the current frame in the reference frame (for example odometry).
    metric:        "point_to_line" (default) or "point_to_point" (the SVD step of the sheet).
    rejection:     "trimmed" (default, keep the best keep_fraction), "distance" (max_distance in m) or "none".
    sampling:      "all" (default), "uniform" or "normal_space"; n_samples points of the current scan.
    Stops (converged=True) when a step moves less than `tolerance` (m and rad), or when the RMSE of the kept
    pairs did not fall for `patience` iterations (deck 18-icp p13). Else it stops after max_iterations.
    Returns helpers.ScanMatchResult: pose with reference ~ R(theta) current + (x, y), iterations, converged,
    rmse, inlier_fraction, hessian (J^T J at the final pose), history. The pose is the one with the lowest RMSE.
    """
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    for name, a in (("reference", reference), ("current", current)):
        if a.ndim != 2 or a.shape[1] != 2 or len(a) < 3:
            raise ValueError(f"{name} must have shape (N, 2) with N >= 3, not {a.shape}")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, not {metric!r}")
    rng = np.random.default_rng(seed)
    tree = cKDTree(reference)
    ref_normals = helpers.estimate_normals(reference, k_normals)[0]
    if sampling == "all":
        src = current
    else:
        cur_normals = helpers.estimate_normals(current, k_normals)[0]
        count = n_samples if n_samples is not None else len(current) // 4
        src = current[select_points(cur_normals, count, sampling, rng=rng)]

    def pairs(pose):
        moved = helpers.apply_pose(pose, src)
        dist, nn = tree.query(moved)
        if metric == "point_to_line":
            dist = np.abs(np.sum(ref_normals[nn] * (moved - reference[nn]), axis=1))
        keep = reject_pairs(dist, rejection, max_distance, keep_fraction)
        return moved, nn, dist, keep

    def rmse_of(dist, keep):
        return float(np.sqrt(np.mean(dist[keep] ** 2))) if keep.sum() >= 3 else float("inf")

    pose = np.asarray(initial_pose, float).copy()
    best_rmse, best_pose, stall = float("inf"), pose.copy(), 0
    history, converged, iterations = [], False, 0
    for iterations in range(1, max_iterations + 1):
        moved, nn, dist, keep = pairs(pose)
        if keep.sum() < 3:
            break
        history.append(rmse_of(dist, keep))
        if history[-1] < best_rmse - 1e-12:
            best_rmse, best_pose, stall = history[-1], pose.copy(), 0
        else:
            stall += 1
            if stall >= patience:
                converged = True
                break
        if metric == "point_to_point":
            R, t = rigid_transform_svd(reference[nn[keep]].T, moved[keep].T)
            step = helpers.pose_from_rt(R, t)
        else:
            step = point_to_line_step(moved[keep], reference[nn[keep]], ref_normals[nn[keep]])[0]
        pose = helpers.compose(step, pose)
        if np.hypot(step[0], step[1]) < tolerance and abs(step[2]) < tolerance:
            converged = True
            break

    if rmse_of(*pairs(pose)[2:]) > best_rmse:
        pose = best_pose
    moved, nn, dist, keep = pairs(pose)
    m, q = moved[keep], reference[nn[keep]]
    if metric == "point_to_line":
        hessian = point_to_line_step(m, q, ref_normals[nn[keep]])[1]
    else:                                                     # J_i = [[1, 0, -y], [0, 1, x]] for each pair
        hessian = np.zeros((3, 3))
        hessian[0, 0] = hessian[1, 1] = len(m)
        hessian[0, 2] = hessian[2, 0] = -np.sum(m[:, 1])
        hessian[1, 2] = hessian[2, 1] = np.sum(m[:, 0])
        hessian[2, 2] = np.sum(m ** 2)
    rmse = float(np.sqrt(np.mean(dist[keep] ** 2))) if keep.any() else float("inf")
    return helpers.ScanMatchResult(pose=pose, iterations=iterations, converged=converged, rmse=rmse,
                                   inlier_fraction=float(keep.mean()), hessian=hessian, history=history)
