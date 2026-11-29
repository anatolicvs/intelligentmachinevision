"""Sheet 10, ICP: code that is not a task (ours).

- The point sets of the sheet: an L of 16 points with noise, one small and one large rotation, shuffled copies.
  This follows the idea of the framework's generate_data() (icp_framework/code/misc_tools.py, private).
  The code and the shape are ours.
- The ICP loop of the sheet (given in the framework): the matching and the SVD step come in as functions.
- A 2D world of line segments and a simulated 2D LiDAR: scan pairs with partial overlap for the extension.
- SE(2) tools, normals from neighbours, the result type of scan_match, plot helpers.

Conventions: the sheet functions use point sets of shape (2, N), one point per column, as the framework does.
The scan functions use scans of shape (N, 2), one point per row. A pose is (x, y, theta).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy.spatial import cKDTree

# ----------------------------------------------------------------------------------------------- SE(2)


def rot2(theta: float) -> np.ndarray:
    """The 2 x 2 rotation matrix of the angle theta (rad)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def wrap(angle):
    """An angle in [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def compose(a, b) -> np.ndarray:
    """The pose a (+) b: first a, then b in the frame of a. As matrices: T(a) @ T(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    xy = a[:2] + rot2(a[2]) @ b[:2]
    return np.array([xy[0], xy[1], float(wrap(a[2] + b[2]))])


def inverse(a) -> np.ndarray:
    """The pose whose matrix is the inverse of T(a)."""
    a = np.asarray(a, float)
    xy = -(rot2(a[2]).T @ a[:2])
    return np.array([xy[0], xy[1], float(wrap(-a[2]))])


def apply_pose(pose, points: np.ndarray) -> np.ndarray:
    """Points (N, 2) of a frame, given in the parent frame: R(theta) p + (x, y)."""
    pose = np.asarray(pose, float)
    return np.asarray(points, float) @ rot2(pose[2]).T + pose[:2]


def pose_from_rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The pose (x, y, theta) of a 2D rotation matrix and a translation."""
    return np.array([t[0], t[1], math.atan2(R[1, 0], R[0, 0])])


def pose_error(estimate, truth) -> tuple[float, float]:
    """Translation error (m) and absolute rotation error (deg) of an estimate against the true pose."""
    e = compose(inverse(truth), estimate)
    return float(np.hypot(e[0], e[1])), float(abs(math.degrees(e[2])))


# ------------------------------------------------------------------------------------- sheet point sets


def l_shape(n_long: int = 10, n_short: int = 6, spacing: float = 1.0) -> np.ndarray:
    """An L of n_long + n_short points, shape (2, N): a long leg on the x axis, a short leg down from its end."""
    long_leg = np.stack([np.arange(n_long) * spacing, np.zeros(n_long)])
    end = (n_long - 1) * spacing
    short_leg = np.stack([np.full(n_short, end), -np.arange(1, n_short + 1) * spacing])
    return np.concatenate([long_leg, short_leg], axis=1)


def sheet_sets(seed: int = 0, noise: float = 0.05, small_deg: float = 10.0, large_deg: float = 110.0,
               offset=(1.0, 1.0)) -> dict:
    """The four test sets of the sheet (sheet10.pdf p1, Ex 2), made by our own generator.

    X is the reference L. P = X + noise, moved by `offset`, then rotated about the origin.
    P1 (small angle) and P2 (large angle) keep the order of X. P3 and P4 are shuffled copies of P1 and P2.
    The dict also holds the permutations and the true transforms (R, t) with X = R P1 + t (up to the noise).
    """
    rng = np.random.default_rng(seed)
    X = l_shape()
    moved = X + noise * rng.normal(size=X.shape) + np.asarray(offset, float)[:, None]
    out = {"X": X}
    for name, shuffled, deg in (("P1", "P3", small_deg), ("P2", "P4", large_deg)):
        R = rot2(math.radians(deg))
        P = R @ moved
        perm = rng.permutation(X.shape[1])
        out[name], out[shuffled], out["perm_" + shuffled] = P, P[:, perm], perm
        out["R_" + name] = R.T                                    # X = R.T P - offset, up to the noise
        out["t_" + name] = -np.asarray(offset, float)
    return out


@dataclasses.dataclass
class SheetICPResult:
    """The result of the ICP loop of the sheet."""

    P: np.ndarray            # the moved set after the last iteration, shape (2, N), columns in the input order
    pairs: np.ndarray        # the moved partners of the last iteration: pairs[:, j] belongs to X[:, j]
    R: np.ndarray            # the accumulated rotation: P = R P_start + t
    t: np.ndarray            # the accumulated translation
    rmse: list               # RMSE of the pairs: before the first step (input order), then after each step


def _rmse(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((A - B) ** 2, axis=0))))


def icp_sheet(X: np.ndarray, P: np.ndarray, match, fit, iterations: int = 10) -> SheetICPResult:
    """The basic ICP loop of the sheet's framework (deck 18-icp p13), in our code.

    Each iteration: find the partner of each X point (`match(X, P)`, or the input order if match is None),
    find R, t with `fit(X, partners)`, move all points of P. A fixed number of iterations, as in the framework.
    """
    P = np.asarray(P, float).copy()
    R_acc, t_acc = np.eye(P.shape[0]), np.zeros(P.shape[0])
    rmse, pairs = [_rmse(P, X)], P
    for _ in range(iterations):
        pairs = match(X, P) if match is not None else P
        R, t = fit(X, pairs)
        P, pairs = R @ P + t[:, None], R @ pairs + t[:, None]
        R_acc, t_acc = R @ R_acc, R @ t_acc + t
        rmse.append(_rmse(pairs, X))
    return SheetICPResult(P=P, pairs=pairs, R=R_acc, t=t_acc, rmse=rmse)


def hungarian_matching(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """A re-ordering of P with the smallest sum of distances (optimal assignment). Not a task: a comparison."""
    from scipy.optimize import linear_sum_assignment
    cost = np.linalg.norm(X[:, :, None] - P[:, None, :], axis=0)
    rows, cols = linear_sum_assignment(cost)
    out = np.empty_like(P)
    out[:, rows] = P[:, cols]
    return out


def nearest_matching(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """For each X point its nearest P point; one P point can serve several X points. No re-ordering."""
    return P[:, np.argmin(np.sum((X[:, :, None] - P[:, None, :]) ** 2, axis=0), axis=1)]


SVD_FORMS = ("deck_with_guard", "deck_as_printed", "third_output_transposed", "third_output_transposed_column_flip")


def svd_fit(form: str):
    """A fit function (X, P) -> (R, t) for one way to write the SVD step. For the Course pitfall study.

    deck_with_guard:                      R = U diag(1, det(U V^T)) V^T (our solution)
    deck_as_printed:                      R = U V^T (deck 18-icp p10), no determinant check
    third_output_transposed:              R = U @ B.T with B the third output of np.linalg.svd (B = V^T), so R = U V
    third_output_transposed_column_flip:  the same, and if det R < 0: negate the last column of B, recompute
    """
    if form not in SVD_FORMS:
        raise ValueError(f"form must be one of {SVD_FORMS}")

    def fit(X, P):
        mu_x, mu_p = X.mean(axis=1), P.mean(axis=1)
        U, _, B = np.linalg.svd((X - mu_x[:, None]) @ (P - mu_p[:, None]).T)
        if form == "deck_with_guard":
            R = U @ np.diag([1.0] * (len(mu_x) - 1) + [float(np.sign(np.linalg.det(U @ B)))]) @ B
        elif form == "deck_as_printed":
            R = U @ B
        else:
            R = U @ B.T
            if form == "third_output_transposed_column_flip" and np.linalg.det(R) < 0:
                B = B.copy()
                B[:, -1] *= -1.0
                R = U @ B.T
        return R, mu_x - R @ mu_p

    return fit


def true_partner_rmse(sets: dict, which: str, result: SheetICPResult) -> float:
    """RMSE of the final transform against the true partners: apply (R, t) to the unshuffled set."""
    plain = sets["P1"] if which in ("P1", "P3") else sets["P2"]
    moved = result.R @ plain + result.t[:, None]
    return float(np.sqrt(np.mean(np.sum((moved - sets["X"]) ** 2, axis=0))))


# ------------------------------------------------------------------------------------ 2D LiDAR world


@dataclasses.dataclass(frozen=True)
class World:
    """A 2D world of wall segments (K, 4): x1, y1, x2, y2. Poses are sampled inside `bounds`."""

    segments: np.ndarray
    bounds: tuple            # xmin, xmax, ymin, ymax of the free area for poses


def _box(x0, y0, x1, y1) -> list:
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


def make_world() -> World:
    """Our office-like test world: a 14 m x 9 m hall, two inner walls with doors, pillars and boxes."""
    s = []
    s += _box(0.0, 0.0, 14.0, 9.0)                                  # outer walls
    s += [(5.0, 0.0, 5.0, 3.5), (5.0, 4.7, 5.0, 9.0)]               # inner wall with a door at y 3.5 to 4.7
    s += [(9.5, 0.0, 9.5, 5.5), (9.5, 6.7, 9.5, 9.0)]               # inner wall with a door at y 5.5 to 6.7
    s += [(0.0, 6.0, 2.5, 6.0), (11.5, 3.0, 14.0, 3.0)]             # wall stubs
    s += _box(2.0, 2.0, 2.6, 2.6) + _box(7.0, 6.5, 7.6, 7.1)        # pillars
    s += _box(7.2, 1.5, 8.4, 2.3) + _box(11.0, 7.0, 12.4, 7.8)      # boxes
    s += [(3.0, 8.0, 4.2, 7.2), (12.2, 1.0, 13.0, 2.2)]             # slanted walls
    return World(segments=np.array(s, float), bounds=(0.8, 13.2, 0.8, 8.2))


def make_corridor() -> World:
    """A 30 m corridor, 2 m wide, with four shallow door niches: smooth walls with sparse features (deck p20-21)."""
    s = [(0.0, 0.0, 30.0, 0.0), (0.0, 0.0, 0.0, 2.0), (30.0, 0.0, 30.0, 2.0)]
    x = 0.0
    for xa in (5.0, 11.5, 18.0, 24.5):
        s += [(x, 2.0, xa, 2.0), (xa, 2.0, xa, 2.3), (xa, 2.3, xa + 0.8, 2.3), (xa + 0.8, 2.3, xa + 0.8, 2.0)]
        x = xa + 0.8
    s.append((x, 2.0, 30.0, 2.0))
    return World(segments=np.array(s, float), bounds=(8.0, 22.0, 0.7, 1.3))


def point_segment_distance(points: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Distance of each point (N, 2) to its nearest segment (K, 4)."""
    p = np.asarray(points, float)[:, None, :]
    a, b = segments[None, :, :2], segments[None, :, 2:]
    ab = b - a
    s = np.clip(np.sum((p - a) * ab, axis=2) / np.sum(ab * ab, axis=2), 0.0, 1.0)
    closest = a + s[..., None] * ab
    return np.min(np.linalg.norm(p - closest, axis=2), axis=1)


def raycast(world: World, pose, n_beams: int = 271, fov_deg: float = 270.0, max_range: float = 10.0,
            noise: float = 0.01, rng: np.random.Generator | None = None) -> np.ndarray:
    """A simulated 2D LiDAR scan from `pose`: the end points (N, 2) in the sensor frame, beams without a hit dropped.

    The beams span `fov_deg` around the heading. Each range gets Gaussian noise with std `noise` (m).
    """
    pose = np.asarray(pose, float)
    beams = np.radians(np.linspace(-fov_deg / 2.0, fov_deg / 2.0, n_beams))
    d = np.stack([np.cos(beams + pose[2]), np.sin(beams + pose[2])], axis=1)[:, None, :]   # (B, 1, 2)
    a, e = world.segments[None, :, :2], (world.segments[:, 2:] - world.segments[:, :2])[None]
    ap = a - pose[:2]
    den = d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (ap[..., 0] * e[..., 1] - ap[..., 1] * e[..., 0]) / den
        s = (ap[..., 0] * d[..., 1] - ap[..., 1] * d[..., 0]) / den
    r = np.where((np.abs(den) > 1e-12) & (r > 1e-9) & (s >= 0.0) & (s <= 1.0), r, np.inf).min(axis=1)
    hit = r <= max_range
    if rng is not None and noise > 0.0:
        r = r + noise * rng.normal(size=r.shape)
    return np.stack([r[hit] * np.cos(beams[hit]), r[hit] * np.sin(beams[hit])], axis=1)


def sample_free_pose(world: World, rng: np.random.Generator, margin: float = 0.6) -> np.ndarray:
    """A random pose at least `margin` from every wall."""
    x0, x1, y0, y1 = world.bounds
    for _ in range(10_000):
        xy = rng.uniform([x0, y0], [x1, y1])
        if point_segment_distance(xy[None], world.segments)[0] >= margin:
            return np.array([xy[0], xy[1], rng.uniform(-np.pi, np.pi)])
    raise RuntimeError("no free pose found")


def scan_pair(world: World, seed: int, max_step: float = 0.5, max_turn_deg: float = 20.0, **lidar) -> dict:
    """Two scans from nearby poses A and B. `truth` is the pose of B in the frame of A.

    The scans overlap only in part: each pose sees walls that the other pose does not see.
    The keyword arguments go to `raycast`.
    """
    rng = np.random.default_rng(seed)
    a = sample_free_pose(world, rng)
    for _ in range(10_000):
        step = np.array([*rng.uniform(-max_step, max_step, 2), math.radians(rng.uniform(-max_turn_deg, max_turn_deg))])
        b = compose(a, step)
        x0, x1, y0, y1 = world.bounds
        if x0 <= b[0] <= x1 and y0 <= b[1] <= y1 and point_segment_distance(b[None, :2], world.segments)[0] >= 0.6:
            break
    reference = raycast(world, a, rng=rng, **lidar)
    current = raycast(world, b, rng=rng, **lidar)
    return {"reference": reference, "current": current, "truth": compose(inverse(a), b), "pose_a": a, "pose_b": b}


def overlap_fraction(reference: np.ndarray, current: np.ndarray, truth, radius: float = 0.2) -> float:
    """The fraction of current points that lie within `radius` of a reference point at the true pose."""
    dist, _ = cKDTree(reference).query(apply_pose(truth, current))
    return float(np.mean(dist <= radius))


def estimate_normals(points: np.ndarray, k: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals (N, 2) from the k nearest neighbours of each point (principal component analysis).

    The normal is the eigenvector of the smallest eigenvalue of the neighbourhood covariance.
    It points to the sensor at the origin. `flatness` = smallest / largest eigenvalue: near 0 on a straight wall.
    """
    points = np.asarray(points, float)
    k = min(k, len(points))
    _, idx = cKDTree(points).query(points, k=k)
    nb = points[idx] - points[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / k
    vals, vecs = np.linalg.eigh(cov)
    normals = vecs[:, :, 0]
    flip = np.sum(normals * points, axis=1) > 0.0                    # make each normal face the sensor
    normals[flip] *= -1.0
    flatness = vals[:, 0] / np.maximum(vals[:, 1], 1e-18)
    return normals, flatness


@dataclasses.dataclass
class ScanMatchResult:
    """The result of `scan_match`.

    pose:             (x, y, theta) of the current scan frame in the reference frame: reference ~ R(theta) current + (x, y)
    iterations:       iterations run
    converged:        True if the last step was below the tolerance before max_iterations
    rmse:             RMSE (m) of the kept pairs at the final pose (point-to-point or point-to-line distance)
    inlier_fraction:  kept pairs / used current points, at the final pose
    hessian:          J^T J (3 x 3) at the final pose; divide by the noise variance for an information matrix
    history:          RMSE of the kept pairs at the start of each iteration
    """

    pose: np.ndarray
    iterations: int
    converged: bool
    rmse: float
    inlier_fraction: float
    hessian: np.ndarray
    history: list


# --------------------------------------------------------------------------------------------- plots

# Categorical colours in a fixed order (validated default palette of the dataviz skill, light mode).
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def style_axes(ax) -> None:
    """A recessive grid and frame."""
    ax.grid(color="0.85", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95 % Wilson score interval of a success rate."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def plot_world(ax, world: World) -> None:
    for x1, y1, x2, y2 in world.segments:
        ax.plot([x1, x2], [y1, y2], color="0.3", lw=1.5)
    ax.set_aspect("equal")
