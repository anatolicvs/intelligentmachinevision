"""Sheet 10, ICP: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 10
Read README.md of this folder first. The functions match solution.py one to one.

Shapes: the sheet functions take point sets (2, N) or (3, N), one point per column, as the framework does.
`scan_match` and its parts take scans (N, 2), one point per row. A pose is (x, y, theta).
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401
from scipy.spatial import cKDTree  # noqa: F401

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")

REJECTIONS = ("none", "distance", "trimmed")
SAMPLINGS = ("all", "uniform", "normal_space")
METRICS = ("point_to_point", "point_to_line")


# ------------------------------------------------------------------------------------------ the sheet


def closest_point_matching(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Ex 2: re-order the columns of P so that column j of the result is the partner of X[:, j].

    Greedy over all pairs: take the closest pair of two unmatched points, fix it, repeat until all are matched.
    The result must be a permutation of the columns of P. Raise ValueError if X and P differ in shape.
    Trap: "for each x, take its nearest p" can use one p twice. That is no re-ordering.
    """
    raise NotImplementedError("sheet 10, Ex 2: closest-point matching as a re-ordering of P")


def rigid_transform_svd(X: np.ndarray, P: np.ndarray, guard: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Ex 3 and deck 18-icp p8-10: return (R, t) that minimize sum_i |x_i - R p_i - t|^2 for paired columns.

    Centre both sets, W = sum_i x'_i p'_i^T = U S V^T, R = U V^T, t = mu_x - R mu_p. Works for 2D and 3D.
    Trap: np.linalg.svd returns V^T (not V) as its third output.
    guard=True: if det(U V^T) < 0, flip the sign of the last singular direction (a proper rotation).
    guard=False: the formula of deck p10 as printed, without the check.
    """
    raise NotImplementedError("sheet 10, Ex 3: closed-form R, t with the SVD and the determinant guard")


def icp(X: np.ndarray, P: np.ndarray, do_matching: bool = True, iterations: int = 10):
    """Given (not a task): the ICP loop of the sheet with your two functions. Returns helpers.SheetICPResult."""
    return helpers.icp_sheet(X, P, closest_point_matching if do_matching else None, rigid_transform_svd, iterations)


# ------------------------------------------------------------------------------------------ extension


def point_to_line_step(src: np.ndarray, dst: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extension (deck 18-icp p30): one Gauss-Newton step of the point-to-line error. Return (step, J^T J).

    Pairs (src_i, dst_i), unit normal n_i at dst_i. Residual r_i = n_i . (src_i - dst_i).
    Linearize the rotation: R(a) src ~ src + a (-src_y, src_x). Row i of J: (n_x, n_y, n_y src_x - n_x src_y).
    Solve J step = -r in the least-squares sense (np.linalg.lstsq). step = (dx, dy, da).
    """
    raise NotImplementedError("sheet 10, extension: one point-to-line Gauss-Newton step")


def reject_pairs(distances: np.ndarray, method: str = "trimmed", max_distance: float = 0.5,
                 keep_fraction: float = 0.8) -> np.ndarray:
    """Extension (deck 18-icp p32-34): return a boolean mask of the pairs to keep.

    none: all. distance: distances <= max_distance. trimmed: the ceil(keep_fraction * N) smallest distances.
    Raise ValueError for another method.
    """
    raise NotImplementedError("sheet 10, extension: distance-threshold and trimmed rejection")


def select_points(normals: np.ndarray, n: int, method: str = "normal_space", bins: int = 18,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Extension (deck 18-icp p18-21): return the indices of n points to use. normals: (N, 2) unit normals.

    all: np.arange(N). uniform: n indices spread evenly over 0..N-1.
    normal_space: bin the normal angle modulo pi into `bins` bins. Take one random point of each non-empty bin
    in turn, until you have n points. Return the indices sorted. Raise ValueError for another method.
    """
    raise NotImplementedError("sheet 10, extension: uniform and normal-space sampling")


def scan_match(reference: np.ndarray, current: np.ndarray, initial_pose=(0.0, 0.0, 0.0), *,
               metric: str = "point_to_line", rejection: str = "trimmed", keep_fraction: float = 0.8,
               max_distance: float = 0.5, sampling: str = "all", n_samples: int | None = None,
               max_iterations: int = 50, tolerance: float = 1e-5, patience: int = 3, k_normals: int = 7,
               seed: int = 0):
    """Extension: 2D ICP scan matching. Return helpers.ScanMatchResult (see helpers.py for the fields).

    reference (N, 2) in the reference frame; current (M, 2) in the current sensor frame;
    initial_pose (x, y, theta) of the current frame in the reference frame. Result: reference ~ R(theta) current + t.
    Steps:
      1. Check the shapes (N, 2) with N >= 3, and the metric; raise ValueError otherwise.
      2. KD-tree of the reference; normals of the reference with helpers.estimate_normals.
      3. Choose the current points with select_points (sampling != "all": n_samples, default M // 4).
      4. Loop: move the points with the pose, find the closest reference points, measure the distance
         (point-to-line: |n . (moved - q)|), reject pairs, compute a step (rigid_transform_svd or
         point_to_line_step), pose = helpers.compose(step, pose).
         Stop (converged) when the step < tolerance, or when the RMSE of the kept pairs did not fall for
         `patience` iterations (deck p13). Keep the pose with the lowest RMSE.
      5. At the final pose: rmse and inlier fraction of the kept pairs, and J^T J.
    """
    raise NotImplementedError("sheet 10, extension: scan_match, the 2D ICP pipeline")
