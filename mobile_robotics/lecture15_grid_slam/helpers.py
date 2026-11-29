"""Lecture 15, grid-based SLAM with Rao-Blackwellized particle filters: code that is not a task (ours).

- Two simulated worlds with ground truth: a ring with a blind hall (loop_world) and a long corridor (corridor_world).
- simulate_run: a true path, noisy odometry and laser scans along it.
- ParticleSet: one pose, one grid map and one log weight per particle, plus the history for the paths.
- run_rbpf: the filter loop. It calls the task functions of exercise.py or solution.py.
- Metrics (ATE, map scores, success) and plots.

Reused repository code (imported, not copied):
  sheet 08 (mapping):   GridGeometry, empty_logodds, integrate_scan, simulate_scan, truth_occupancy, map_scores
  sheet 10 (ICP):       scan_match, wilson_interval
  sheet 06 (PF):        sample_motion_model (odometry motion model, deck 06 p24)
  sheet 09 (FastSLAM):  stochastic_universal_sampling (deck 09 p25)
  fundamentals/mcl:     motion.noise_std, motion.odometry_from_poses, motion.apply_odometry
  fundamentals/landmark_slam: metrics.ate (position RMSE, start at the true pose)
exercise.py and solution.py load this module with course.sibling(__file__, "helpers").
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import sys
import time

import numpy as np

_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from fundamentals.landmark_slam import metrics as fs_metrics  # noqa: E402
from fundamentals.mcl import motion as mcl_motion  # noqa: E402
from mobile_robotics import course  # noqa: E402

mapping = course.load(course.ROOT / "sheet08_mapping", "solution")      # sheet 08: the grid API
icp = course.load(course.ROOT / "sheet10_icp", "solution")              # sheet 10: scan_match
pf = course.load(course.ROOT / "sheet06_discrete_pf", "solution")       # sheet 06: sample_motion_model
fastslam = course.load(course.ROOT / "sheet09_fastslam", "solution")    # sheet 09: stochastic_universal_sampling
GridGeometry = mapping.GridGeometry

# ---------------------------------------------------------------------------------------------------- constants
#: The laser: 120 beams over 360 degrees, 3.5 m range (the TurtleBot3 laser of sheet 08), range noise 1 cm.
MAX_RANGE = float(mapping.helpers.LASER_MAX_RANGE)
N_BEAMS = 120
ANGLES = np.linspace(-np.pi, np.pi, N_BEAMS, endpoint=False)
RANGE_NOISE = 0.01
#: Grid maps: 0.1 m cells; the inverse sensor model of sheet 08 (p_free 0.4, p_occ 0.7).
RESOLUTION = 0.1
#: Odometry noise of the simulated robot and of the filter: (alpha1, alpha2, alpha3, alpha4), standard deviations
#: that grow with the motion (deck 06 p13). A straight step of 0.3 m: each of the two turns has a std of 0.015 rad
#: (heading std 0.021 rad, about 4 degrees per meter), the distance a std of 0.03 m (10 %).
ALPHA = (0.05, 0.05, 0.1, 0.02)
STEP = 0.3
#: Beam endpoint model (likelihood field): p = Z_HIT N(d; 0, SIGMA_HIT^2) + Z_RAND / MAX_RANGE for the distance d
#: from the end point to the closest occupied cell. SIGMA_HIT is one cell. D_CAP: distance for "no obstacle near".
SIGMA_HIT = 0.1
Z_HIT, Z_RAND = 0.9, 0.1
D_CAP = 1.0
#: Weights and scan matching use only the beams shorter than MATCH_RANGE. A beam near the end of the range sees
#: a wall piece that no particle has mapped yet. A particle that lags behind puts that end point onto a wall it
#: already mapped and gets a larger likelihood: a bias against progress along a smooth corridor. The robot moves
#: STEP = 0.3 m per step, so a wall point closer than MAX_RANGE - 0.5 m was in range one step before.
MATCH_RANGE = MAX_RANGE - 0.5
#: Local window for the distance field and the map update: the laser range plus a margin.
WINDOW = MAX_RANGE + 1.0
#: Improved proposal (deck p27-28), see proposal_points: a coarse 5^3 box finds the maximum, a 27-point stencil
#: measures the curvature there, and the K = 7^3 = 343 points lie on the principal axes, one standard deviation apart.
COARSE_SIDE, COARSE_DELTA = 5, (0.01, 0.01, 0.004)
COARSE_MAX_SHIFTS = 6
STENCIL = np.array([0.004, 0.004, 0.0015])
#: Standard deviations of the target in stencil units: at least 0.25 (1 mm, 0.4 mrad), at most 12.5 (5 cm, 19 mrad).
SD_MIN, SD_MAX = 0.25, 12.5
PROPOSAL_SIDE = 7
#: Scan matcher failure rules (paper Algorithm 1: "if the scan matching fails, use the motion model").
MIN_POINTS = 20
MAX_JUMP_XY, MAX_JUMP_THETA = 0.5, 0.3
MAX_MATCH_RMSE = 0.1
#: Success: the path of the best particle never leaves the true path by more than this (m).
SUCCESS_MAX_ERROR = 0.5


def wrap(a):
    """Angles into [-pi, pi)."""
    return mcl_motion.wrap_angle(a)


# ---------------------------------------------------------------------------------------------------- worlds
@dataclasses.dataclass(frozen=True)
class World:
    """A 2D world of wall segments (S, 4) = (x1, y1, x2, y2), a path (waypoints) and a grid geometry."""

    name: str
    segments: np.ndarray
    waypoints: np.ndarray
    geometry: GridGeometry
    corner_radius: float = 1.0
    mark: int = 0           # index of the waypoint where the part without position information along the path ends


def _polyline(points) -> list:
    p = np.asarray(points, dtype=float)
    return [(*a, *b) for a, b in zip(p[:-1], p[1:])]


def _geometry(x_min, x_max, y_min, y_max) -> GridGeometry:
    """Cells of RESOLUTION whose centers lie on the 0.1 m lattice: walls on the lattice run through cell centers."""
    h = RESOLUTION / 2.0
    return GridGeometry.from_bounds(x_min - h, x_max + h, y_min - h, y_max + h, RESOLUTION)


def loop_world() -> World:
    """Our ring world (no course material): a 24 m x 14 m hall with a 16 m x 6 m block in the middle.

    The robot drives counterclockwise around the block, 2 m from the walls: the bottom corridor, the right one, the
    top one, the left one, and again along the bottom corridor (the loop closure). The corridors are 4 m wide.
    Door niches and wall columns (0.4 m x 0.4 m) give the scan matcher features in three corridors. The top
    corridor has smooth walls: with a 3.5 m laser the robot cannot tell its position along it for about 10 m.
    """
    outer = [(0, 0), (5, 0), (5, -0.5), (6, -0.5), (6, 0), (12, 0), (12, -0.5), (13.2, -0.5), (13.2, 0),
             (24, 0), (24, 5), (24.5, 5), (24.5, 6), (24, 6), (24, 14), (0, 14), (0, 7), (-0.5, 7), (-0.5, 6),
             (0, 6), (0, 0)]
    block = [(4, 4), (8.5, 4), (8.5, 4.4), (9.5, 4.4), (9.5, 4), (20, 4), (20, 7), (19.6, 7), (19.6, 7.8),
             (20, 7.8), (20, 10), (4, 10), (4, 8.8), (4.4, 8.8), (4.4, 8), (4, 8), (4, 4)]
    columns = ([(x, 0.0) for x in (2.6, 9.0, 15.4, 18.0, 21.6)] + [(x, 3.6) for x in (5.6, 11.8, 14.6, 17.0)]
               + [(23.6, y) for y in (2.8, 8.4, 11.2)] + [(20.0, y) for y in (5.2, 9.2)]
               + [(0.0, y) for y in (3.0, 9.2, 11.6)] + [(3.6, y) for y in (5.4, 9.4)])
    segs = _polyline(outer) + _polyline(block)
    for x, y in columns:                                     # lower left corner of each column
        segs += _polyline([(x, y), (x + 0.4, y), (x + 0.4, y + 0.4), (x, y + 0.4), (x, y)])
    waypoints = np.array([(2, 2), (22, 2), (22, 12), (2, 12), (2, 2), (10, 2)], dtype=float)
    return World("loop", np.array(segs, dtype=float), waypoints, _geometry(-1.0, 25.0, -1.0, 15.0), mark=3)


def corridor_world(length: float = 30.0, width: float = 2.0) -> World:
    """A straight corridor (our design, idea of the paper's Sec. VI-D test): smooth walls, niches near both ends.

    With a 3.5 m laser the robot sees no end wall and no niche in the middle 16 m. The scan then fixes the
    heading and the distance to the walls, not the position along the corridor. The robot drives to the far
    end and back to the start, so the loop closes where it started.
    """
    w = width
    lower = [(0, 0), (2.5, 0), (2.5, -0.4), (3.3, -0.4), (3.3, 0), (length - 3.3, 0), (length - 3.3, -0.4),
             (length - 2.5, -0.4), (length - 2.5, 0), (length, 0), (length, w)]
    upper = [(length, w), (length - 5, w), (length - 5, w + 0.4), (length - 5.8, w + 0.4), (length - 5.8, w),
             (5.8, w), (5.8, w + 0.4), (5, w + 0.4), (5, w), (0, w), (0, 0)]
    segs = _polyline(lower) + _polyline(upper)
    waypoints = np.array([(1.5, 0.7), (length - 1.5, 0.7), (length - 1.5, 1.3), (1.5, 1.3)])
    return World("corridor", np.array(segs, dtype=float), waypoints, _geometry(-1.0, length + 1.0, -1.5, w + 1.5),
                 corner_radius=0.3, mark=2)


def rounded_path(waypoints, step: float = STEP, radius: float = 1.0) -> np.ndarray:
    """Poses (T + 1, 3) every `step` m along the waypoints. Each corner becomes an arc of up to `radius` m.

    The arc of a corner uses at most half of each of its two segments. The heading follows the direction of travel.
    """
    p = np.asarray(waypoints, dtype=float)
    pts = [p[0]]
    for k in range(1, len(p) - 1):
        a, b, c = p[k - 1], p[k], p[k + 1]
        u = (b - a) / np.linalg.norm(b - a)
        v = (c - b) / np.linalg.norm(c - b)
        phi = math.atan2(u[0] * v[1] - u[1] * v[0], float(u @ v))
        if abs(phi) < 1e-9:
            pts.append(b)
            continue
        d = min(radius * math.tan(abs(phi) / 2.0), 0.5 * np.linalg.norm(b - a), 0.5 * np.linalg.norm(c - b))
        r = d / math.tan(abs(phi) / 2.0)
        p_in = b - u * d
        n = np.array([-u[1], u[0]]) * np.sign(phi)
        center = p_in + n * r
        a0 = math.atan2(p_in[1] - center[1], p_in[0] - center[0])
        pts.append(p_in)
        pts.extend(center + r * np.array([math.cos(t), math.sin(t)]) for t in np.linspace(a0, a0 + phi, 400))
        pts.append(b + v * d)
    pts.append(p[-1])
    poly = np.array(pts)
    seg = np.hypot(*np.diff(poly, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-9])
    poly = poly[keep]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(poly, axis=0).T))])
    q = np.arange(0.0, s[-1] + 1e-9, step)
    x, y = np.interp(q, s, poly[:, 0]), np.interp(q, s, poly[:, 1])
    eps = 0.01
    xa, ya = np.interp(np.minimum(q + eps, s[-1]), s, poly[:, 0]), np.interp(np.minimum(q + eps, s[-1]), s, poly[:, 1])
    xb, yb = np.interp(np.maximum(q - eps, 0.0), s, poly[:, 0]), np.interp(np.maximum(q - eps, 0.0), s, poly[:, 1])
    return np.column_stack([x, y, np.arctan2(ya - yb, xa - xb)])


# ---------------------------------------------------------------------------------------------------- simulation
@dataclasses.dataclass
class Run:
    """One simulated run with ground truth.

    truth (T + 1, 3)  true poses; odometry (T, 3) measured (rot1, trans, rot2) from pose t to t + 1
    ranges (T + 1, K) laser ranges at each true pose (MAX_RANGE: no hit); angles (K,) beam angles in the robot frame
    """

    world: World
    seed: int
    truth: np.ndarray
    odometry: np.ndarray
    ranges: np.ndarray
    angles: np.ndarray
    truth_occ: np.ndarray

    @property
    def geometry(self) -> GridGeometry:
        return self.world.geometry

    @property
    def steps(self) -> int:
        return len(self.odometry)

    def mark_step(self) -> int:
        """The step closest to the mark waypoint of the world."""
        return int(np.argmin(np.hypot(*(self.truth[:, :2] - self.world.waypoints[self.world.mark]).T)))

    def closure_step(self, radius: float = MAX_RANGE) -> int:
        """The first step in the second half of the run at which the start is within `radius` m again."""
        d = np.hypot(*(self.truth[:, :2] - self.truth[0, :2]).T)
        later = np.flatnonzero((d < radius) & (np.arange(len(d)) > len(d) // 2))
        return int(later[0]) if len(later) else len(d) - 1


_TRUTH_OCC: dict = {}


def simulate_run(world: World, seed: int, alpha=ALPHA, step: float = STEP, range_noise: float = RANGE_NOISE) -> Run:
    """The true path of `world`, odometry with noise (deck 06 p13 standard deviations) and scans (sheet 08 simulator).

    The seed changes the odometry noise and the range noise. The true path is the same for every seed.
    """
    rng = np.random.default_rng(seed)
    truth = rounded_path(world.waypoints, step, world.corner_radius)
    u_true = mcl_motion.odometry_from_poses(truth[:-1], truth[1:])
    std = np.array([mcl_motion.noise_std(u, alpha) for u in u_true])
    odometry = u_true + rng.normal(size=u_true.shape) * std
    odometry[:, 0], odometry[:, 2] = wrap(odometry[:, 0]), wrap(odometry[:, 2])
    ranges = np.array([mapping.helpers.simulate_scan(p, world.segments, ANGLES, MAX_RANGE, range_noise, rng)
                       for p in truth])
    if world.name not in _TRUTH_OCC:
        _TRUTH_OCC[world.name] = mapping.helpers.truth_occupancy(world.geometry, world.segments)
    return Run(world, seed, truth, odometry, ranges, ANGLES.copy(), _TRUTH_OCC[world.name])


def dead_reckoning(start, odometry) -> np.ndarray:
    """The odometry chain: poses (T + 1, 3) from `start`, each step x_t = x_{t-1} (+) u_t (no noise)."""
    out = [np.asarray(start, dtype=float)]
    for u in np.asarray(odometry, dtype=float):
        out.append(mcl_motion.apply_odometry(out[-1][None], u)[0])
    return np.array(out)


# ---------------------------------------------------------------------------------------------------- grid tools
def local_window(geometry: GridGeometry, center_xy, radius: float = WINDOW):
    """The cells within `radius` m of `center_xy` (a square, cut at the grid border).

    Returns (rows, cols, sub): two slices into a map array and the GridGeometry of that window.
    """
    n_rows, n_cols = geometry.shape
    row, col = geometry.world_to_cell(np.asarray(center_xy, dtype=float)[:2])
    row, col = int(np.clip(row, 0, n_rows - 1)), int(np.clip(col, 0, n_cols - 1))   # a center off the grid
    h = int(math.ceil(radius / geometry.resolution))
    r0, r1 = max(0, row - h), min(n_rows, row + h + 1)
    c0, c1 = max(0, col - h), min(n_cols, col + h + 1)
    res = geometry.resolution
    sub = GridGeometry((geometry.origin[0] + c0 * res, geometry.origin[1] + r0 * res), res, (r1 - r0, c1 - c0))
    return slice(r0, r1), slice(c0, c1), sub


def occupied_points(logodds: np.ndarray, geometry: GridGeometry, threshold: float = 0.0) -> np.ndarray:
    """Centers (M, 2) of the cells with log odds above `threshold` (p > 0.5 for 0)."""
    cells = np.argwhere(np.asarray(logodds) > threshold)
    return geometry.cell_centers(cells) if len(cells) else np.zeros((0, 2))


def scan_points(ranges, angles, max_range: float = MAX_RANGE) -> np.ndarray:
    """End points (K', 2) of the beams that hit something, in the robot frame."""
    r, a = np.asarray(ranges, dtype=float), np.asarray(angles, dtype=float)
    hit = np.isfinite(r) & (r > 0.0) & (r < max_range)
    return np.column_stack([r[hit] * np.cos(a[hit]), r[hit] * np.sin(a[hit])])


# ---------------------------------------------------------------------------------------------------- motion
def log_pose_density(x_next, u, x_prev, alpha=ALPHA) -> np.ndarray:
    """log p(x_next | x_prev, u) of the odometry model, as a density over the pose (x, y, theta).

    The same formula as fundamentals/mcl/motion.py pose_density (deck 06 p16 divided by trans_hat), in logs, so
    far points give a large negative number instead of 0. x_next may be (M, 3).
    """
    x_next = np.asarray(x_next, dtype=float)
    hat = mcl_motion.odometry_from_poses(np.broadcast_to(np.asarray(x_prev, dtype=float), x_next.shape), x_next)
    std = mcl_motion.noise_std(u, alpha)
    d = np.stack([wrap(u[0] - hat[..., 0]), u[1] - hat[..., 1], wrap(u[2] - hat[..., 2])], axis=-1)
    log_n = -0.5 * (d / std) ** 2 - np.log(math.sqrt(2.0 * math.pi) * std)
    return log_n.sum(axis=-1) - np.log(np.maximum(hat[..., 1], 1e-12))


def grid_offsets(side: int, delta) -> np.ndarray:
    """The side^3 offsets (dx, dy, dtheta) of a regular grid centered at 0, spacing delta = (dxy, dxy, dtheta)."""
    k = np.arange(side) - (side - 1) / 2.0
    gx, gy, gt = np.meshgrid(k * delta[0], k * delta[1], k * delta[2], indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel(), gt.ravel()])


_COARSE = grid_offsets(COARSE_SIDE, COARSE_DELTA)
_COARSE_FACE = np.any(np.abs(_COARSE) >= np.abs(_COARSE).max(axis=0) - 1e-12, axis=1)
_UNIT3 = grid_offsets(3, (1.0, 1.0, 1.0))                       # the 27 stencil points in stencil units
_UNITK = grid_offsets(PROPOSAL_SIDE, (1.0, 1.0, 1.0))           # the K final points in standard deviations


def _wrapped(points: np.ndarray) -> np.ndarray:
    points = np.array(points, dtype=float)
    points[:, 2] = wrap(points[:, 2])
    return points


def proposal_points(log_target, center) -> tuple[np.ndarray, float]:
    """The K sample points of the improved proposal around the maximum of a target, and their cell volume dV.

    log_target: a function of points (P, 3) that returns log values (P,). center: the start, the scan-matcher pose.
    1. Mode: a 5^3 box (1 cm, 4 mrad apart) moves to its best point until that point is not on a face (at most 6 moves).
    2. Shape: a 27-point stencil (4 mm, 1.5 mrad) gives the gradient g and the Hessian H of the log target.
       In stencil units, -H = V diag(lambda) V^T; the standard deviations are 1 / sqrt(lambda), clipped to
       [SD_MIN, SD_MAX]; a direction without curvature gets SD_MAX. One Newton step moves the center if it stays
       inside the stencil.
    3. Points: center + STENCIL * (V diag(sd) k) for k in {-3, ..., 3}^3. dV = prod(STENCIL) * prod(sd).
    A Riemann sum on points one standard deviation apart is exact to about 1e-8 for a Gaussian target, so
    eta dV approximates the integral of deck p29. Ours; the deck and the paper do not fix how to place the points.
    """
    c = np.asarray(center, dtype=float)
    pts = None
    for _ in range(1 + COARSE_MAX_SHIFTS):
        pts = _wrapped(c + _COARSE)
        best = int(np.argmax(log_target(pts)))
        c = pts[best]
        if not _COARSE_FACE[best]:
            break
    f = np.asarray(log_target(_wrapped(c + _UNIT3 * STENCIL)), dtype=float).reshape(3, 3, 3)
    g = np.array([f[2, 1, 1] - f[0, 1, 1], f[1, 2, 1] - f[1, 0, 1], f[1, 1, 2] - f[1, 1, 0]]) / 2.0
    H = np.empty((3, 3))
    H[0, 0], H[1, 1], H[2, 2] = (f[2, 1, 1] - 2 * f[1, 1, 1] + f[0, 1, 1], f[1, 2, 1] - 2 * f[1, 1, 1] + f[1, 0, 1],
                                 f[1, 1, 2] - 2 * f[1, 1, 1] + f[1, 1, 0])
    H[0, 1] = H[1, 0] = (f[2, 2, 1] - f[2, 0, 1] - f[0, 2, 1] + f[0, 0, 1]) / 4.0
    H[0, 2] = H[2, 0] = (f[2, 1, 2] - f[2, 1, 0] - f[0, 1, 2] + f[0, 1, 0]) / 4.0
    H[1, 2] = H[2, 1] = (f[1, 2, 2] - f[1, 2, 0] - f[1, 0, 2] + f[1, 0, 0]) / 4.0
    if not np.all(np.isfinite(H)):
        H = np.zeros((3, 3))
    lam, V = np.linalg.eigh(-H)
    sd = np.clip(1.0 / np.sqrt(np.maximum(lam, 1e-300)), SD_MIN, SD_MAX)
    if np.all(lam > 0) and np.all(np.isfinite(g)):
        step = V @ ((V.T @ g) / lam)                                 # Newton step -H^-1 g, stencil units
        if np.all(np.abs(step) <= 1.0):
            c = _wrapped((c + step * STENCIL)[None])[0]
    pts = _wrapped(c + (_UNITK * sd) @ V.T * STENCIL)
    return pts, float(np.prod(STENCIL) * np.prod(sd))


def sample_gaussian(rng: np.random.Generator, mu, cov) -> np.ndarray:
    """One draw from N(mu, cov) for a symmetric positive semi-definite cov (eigen decomposition)."""
    vals, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
    return np.asarray(mu, dtype=float) + vecs @ (np.sqrt(np.maximum(vals, 0.0)) * rng.standard_normal(len(vals)))


# ---------------------------------------------------------------------------------------------------- particles
@dataclasses.dataclass
class ParticleSet:
    """N particles. Particle i is a pose, its own grid map and a log weight (deck 15 p8).

    poses (N, 3), maps (N, rows, cols) log odds, logw (N,). The trajectory of a particle lives in the history of
    run_rbpf (poses of each step and the parent of each particle after a resampling step).
    """

    poses: np.ndarray
    maps: np.ndarray
    logw: np.ndarray
    geometry: GridGeometry

    @property
    def n(self) -> int:
        return len(self.poses)

    def copy(self) -> "ParticleSet":
        return ParticleSet(self.poses.copy(), self.maps.copy(), self.logw.copy(), self.geometry)


def new_particle_set(n: int, pose, geometry: GridGeometry, ranges=None, angles=ANGLES,
                     max_range: float = MAX_RANGE) -> ParticleSet:
    """n particles at `pose` with equal weights. With `ranges`, every map holds the first scan (known start pose)."""
    first = mapping.helpers.empty_logodds(geometry)
    if ranges is not None:
        first = mapping.integrate_scan(first, geometry, pose, ranges, angles, max_range)
    return ParticleSet(np.tile(np.asarray(pose, dtype=float), (n, 1)), np.repeat(first[None], n, axis=0),
                       np.zeros(n), geometry)


def normalized(logw) -> np.ndarray:
    w = np.exp(np.asarray(logw, dtype=float) - np.max(logw))
    return w / w.sum()


def trajectory(pose_history: list, parents: list, index: int) -> np.ndarray:
    """The path (T + 1, 3) of particle `index` of the final set.

    pose_history[t] (N, 3): the poses after the proposal of step t (t = 0 is the start).
    parents[t - 1] (N,): particle k after step t descends from particle parents[t - 1][k] of pose_history[t].
    """
    T = len(parents)
    path = np.empty((T + 1, 3))
    idx = int(index)
    for t in range(T, 0, -1):
        idx = int(parents[t - 1][idx])
        path[t] = pose_history[t][idx]
    path[0] = pose_history[0][idx]
    return path


def ancestors_at(parents: list, step: int, indices=None) -> np.ndarray:
    """The distinct particles of pose_history[step] with a descendant in the set after the last step of `parents`.

    `indices` limits the descendants to some particles of that set. Pass parents[:s] for the set after step s.
    """
    n = len(parents[0]) if parents else 1
    idx = np.arange(n) if indices is None else np.asarray(indices)
    for t in range(len(parents), max(step, 1) - 1, -1):         # pose_history[0] and [1] share the index
        idx = np.unique(parents[t - 1][idx])
    return idx


# ---------------------------------------------------------------------------------------------------- filter loop
#: The filter variants of the study. proposal: "odometry" (no filter, deck p3), "motion" (deck p5-9) or
#: "improved" (deck p25-29). use_motion: keep p(x_j | x_t-1, u) in the Gaussian (paper eq. 15-17) or drop it
#: (deck p26-28). threshold: resample when n_eff < threshold * N; inf resamples at every step (deck p32-35).
VARIANTS = {
    "odometry": {"proposal": "odometry"},
    "motion": {"proposal": "motion", "threshold": math.inf},
    "motion_neff": {"proposal": "motion", "threshold": 0.5},
    "improved_deck": {"proposal": "improved", "use_motion": False, "threshold": 0.5},
    "improved": {"proposal": "improved", "use_motion": True, "threshold": math.inf},
    "improved_neff": {"proposal": "improved", "use_motion": True, "threshold": 0.5},
}


def memory(parents: list, step: int) -> int:
    """How many steps back all particles after `step` share one ancestor (deck p32: the memory of the filter)."""
    idx = np.arange(len(parents[0]))
    for t in range(step, 0, -1):
        idx = np.unique(parents[t - 1][idx])
        if len(idx) == 1:
            return step - t
    return step


def run_rbpf(m, run: Run, variant: str, n_particles: int, seed: int = 0, keep_maps: bool = False,
             match_range: float = MATCH_RANGE, alpha=ALPHA) -> dict:
    """Run one filter variant on one simulated run with the task functions of module m.

    One step: proposal (m.motion_proposal_step or m.improved_proposal_step; both weigh and update the maps),
    then m.resample_if_needed. Returns the path and map of the particle with the largest weight at the end,
    the n_eff of each step, the resampling steps, the scan-matcher failures and the time per step.
    match_range: the beams that weigh and match (MATCH_RANGE); MAX_RANGE shows the frontier bias.
    alpha: the odometry noise that the filter assumes (use the alpha of simulate_run).
    """
    cfg = VARIANTS[variant]
    rng = np.random.default_rng(seed)
    geo = run.geometry
    n = 1 if cfg["proposal"] == "odometry" else n_particles
    ps = new_particle_set(n, run.truth[0], geo, run.ranges[0], run.angles)
    history, parents = [ps.poses.copy()], []
    neff, resampled, failures, seconds = [], [], [], []
    for t in range(1, run.steps + 1):
        u = run.odometry[t - 1]
        t0 = time.perf_counter()
        fails = 0
        if cfg["proposal"] == "odometry":
            ps.poses = mcl_motion.apply_odometry(ps.poses, u)
            rows, cols, sub = local_window(geo, ps.poses[0])
            ps.maps[0][rows, cols] = mapping.integrate_scan(ps.maps[0][rows, cols], sub, ps.poses[0], run.ranges[t],
                                                            run.angles, MAX_RANGE)
        elif cfg["proposal"] == "motion":
            m.motion_proposal_step(ps, u, run.ranges[t], run.angles, rng, alpha=alpha, match_range=match_range)
        else:
            info = m.improved_proposal_step(ps, u, run.ranges[t], run.angles, rng, alpha=alpha,
                                            use_motion=cfg["use_motion"], match_range=match_range)
            fails = int(np.sum(~np.asarray(info, dtype=bool)))
        history.append(ps.poses.copy())
        neff.append(float(m.effective_sample_size(ps.logw)) if n > 1 else 1.0)
        if n > 1:
            ps, idx = m.resample_if_needed(ps, rng, cfg["threshold"])
        else:
            idx = None
        parents.append(np.arange(n) if idx is None else np.asarray(idx))
        resampled.append(idx is not None)
        failures.append(fails)
        seconds.append(time.perf_counter() - t0)
    best = int(np.argmax(ps.logw))
    path = trajectory(history, parents, best)
    err = np.hypot(*(path[:, :2] - run.truth[:, :2]).T)
    scores = mapping.helpers.map_scores(ps.maps[best], run.truth_occ)
    out = {"variant": variant, "n_particles": n, "seed": seed, "run_seed": run.seed, "steps": run.steps,
           "ate": float(fs_metrics.ate(run.truth, path)), "max_error": float(err.max()),
           "end_error": float(err[-1]), "success": bool(err.max() < SUCCESS_MAX_ERROR),
           "occupied_precision": scores["occupied_precision"], "wall_recall": scores["wall_recall"],
           "neff": neff, "resampled": resampled, "resample_count": int(sum(resampled)),
           "failures": int(sum(failures)), "ms_per_step": 1e3 * float(np.mean(seconds)),
           "path": path, "parents": parents, "history": history}
    closure, mark = run.closure_step(), run.mark_step()
    out["closure_step"], out["mark_step"] = closure, mark
    # Diversity at the loop closure: the distinct particles of the mark step that still have a descendant just
    # before the closure (deck p32-33: resampling at every step loses them).
    out["hypotheses_at_closure"] = int(len(ancestors_at(parents[:closure - 1], mark))) if n > 1 else 1
    out["memory_at_closure"] = memory(parents, closure - 1) if n > 1 else 0
    if keep_maps:
        out["map"] = ps.maps[best].copy()
        out["particle_set"] = ps
    return out


# ---------------------------------------------------------------------------------------------------- statistics
def wilson_interval(successes: int, n: int) -> tuple[float, float]:
    """95 % Wilson interval of a success rate (sheet 10 helpers)."""
    return icp.helpers.wilson_interval(successes, n)


def summary(values) -> dict:
    """Median, 10 % and 90 % quantiles, mean and a 95 % bootstrap interval of the mean (2000 resamples, seed 0)."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0}
    boot = np.random.default_rng(0).choice(v, size=(2000, v.size)).mean(axis=1)
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "q10": float(np.quantile(v, 0.1)), "q90": float(np.quantile(v, 0.9)),
            "mean_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}


# ---------------------------------------------------------------------------------------------------- plots
def plot_map(ax, logodds: np.ndarray, geometry: GridGeometry, title: str = "", path=None, truth=None,
             segments=None) -> None:
    """A map as p(occupied) in grey, the true walls in red, the true path dotted, an estimated path in blue."""
    prob = 1.0 - 1.0 / (1.0 + np.exp(logodds))
    ax.imshow(prob, origin="lower", extent=geometry.extent(), cmap="gray_r", vmin=0.0, vmax=1.0,
              interpolation="nearest")
    if segments is not None:
        for x1, y1, x2, y2 in segments:
            ax.plot([x1, x2], [y1, y2], color="#d62728", lw=0.5, alpha=0.6)
    if truth is not None:
        ax.plot(truth[:, 0], truth[:, 1], ":", color="0.35", lw=0.9)
    if path is not None:
        ax.plot(path[:, 0], path[:, 1], color="#257de0", lw=1.0)
    ax.set_title(title, fontsize=8)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)


def savefig(fig, path) -> None:
    fig.savefig(path, dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
