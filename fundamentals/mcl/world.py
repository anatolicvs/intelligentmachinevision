"""Stage 3: a 2D world with ground truth. Occupancy grid, distance field, ray casting, laser scanner, paths.

Plain words. The map is a grid of cells: occupied (wall) or free. A laser scanner sends beams from the robot.
Each beam stops at the first occupied cell. The range is the length of the beam (L04 p11, L07 p5).
Ray casting computes that range for a pose in the map: the "expected range" z_exp of the beam model (L07 p23).
The distance field stores, for each cell, the distance to the nearest occupied cell (L07 p26).

Two worlds:
    office_world()     ours: 16 m x 10 m, a corridor, 7 rooms, two of them look alike. Cells of 0.1 m.
    lime_room_world()  the TurtleBot3 Lime room of isaac-sim/lime_lab (mapping.py:142), cells of 0.05 m.

Ground truth. The robot follows waypoints. Each step it reports odometry u. The true move is u plus noise
from the odometry model (L06 p13: true = measured + noise). The scanner measures in the TRUE world.
The true world may hold obstacles that the map does not have (people): `add_boxes`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy import ndimage

from fundamentals.mcl import motion

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Grid:
    """Occupancy grid. occ[row, col] is True for an obstacle. Row = y index, col = x index.

    `origin` is the world position of the lower-left corner of cell (0, 0). `region` marks the cells where
    the robot can be (inside the outer walls); global localization draws its particles there.
    """

    occ: np.ndarray
    res: float
    origin: tuple[float, float] = (0.0, 0.0)
    region: np.ndarray | None = field(default=None, repr=False)
    name: str = "grid"
    _dist: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.occ = np.asarray(self.occ, dtype=bool)
        if self.region is None:
            self.region = ~self.occ
        self.region = np.asarray(self.region, dtype=bool) & ~self.occ

    @property
    def shape(self) -> tuple[int, int]:
        return self.occ.shape

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) in meters, for plt.imshow(origin='lower')."""
        h, w = self.occ.shape
        ox, oy = self.origin
        return ox, ox + w * self.res, oy, oy + h * self.res

    def to_cell(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """(row, col) of the cell that holds each point. May be outside the grid."""
        col = np.floor((np.asarray(x) - self.origin[0]) / self.res).astype(np.int64)
        row = np.floor((np.asarray(y) - self.origin[1]) / self.res).astype(np.int64)
        return row, col

    def inside(self, row, col) -> np.ndarray:
        h, w = self.occ.shape
        return (row >= 0) & (row < h) & (col >= 0) & (col < w)

    def in_region(self, x, y) -> np.ndarray:
        """True where the point lies in a free cell of the region. False outside the grid."""
        row, col = self.to_cell(x, y)
        ok = self.inside(row, col)
        out = np.zeros(np.shape(row), dtype=bool)
        out[ok] = self.region[row[ok], col[ok]]
        return out

    def cell_centers(self, mask: np.ndarray) -> np.ndarray:
        """World (x, y) of the centers of the cells in `mask`, shape (K, 2)."""
        row, col = np.nonzero(mask)
        return np.stack([self.origin[0] + (col + 0.5) * self.res, self.origin[1] + (row + 0.5) * self.res], 1)

    def distance_field(self) -> np.ndarray:
        """Distance from each cell center to the nearest occupied cell center, meters. Zero on obstacles.

        The same SciPy call as fundamentals/tsdf_mapping/esdf.py:41 (exact Euclidean distance transform).
        """
        if self._dist is None:
            self._dist = ndimage.distance_transform_edt(~self.occ, sampling=self.res)
        return self._dist

    def lookup_distance(self, x, y, outside: float = np.inf) -> np.ndarray:
        """Distance field at the cell that holds each point. `outside` for points off the grid."""
        dist = self.distance_field()
        row, col = self.to_cell(x, y)
        ok = self.inside(row, col)
        out = np.full(np.shape(row), outside, dtype=float)
        out[ok] = dist[row[ok], col[ok]]
        return out

    def random_free_poses(self, rng: np.random.Generator, n: int, min_clearance: float = 0.0) -> np.ndarray:
        """n poses with uniform position over the region cells (with clearance) and uniform heading."""
        mask = self.region & (self.distance_field() > min_clearance)
        centers = self.cell_centers(mask)
        pick = centers[rng.integers(0, len(centers), n)]
        jitter = rng.uniform(-0.5 * self.res, 0.5 * self.res, (n, 2))
        theta = rng.uniform(-np.pi, np.pi, n)
        return np.column_stack([pick + jitter, theta])

    def with_obstacles(self, occ_extra: np.ndarray, name: str | None = None) -> "Grid":
        """A copy with more occupied cells (the true world with unmapped obstacles)."""
        return replace(self, occ=self.occ | occ_extra, region=self.region & ~occ_extra,
                       name=name or self.name + "+extra", _dist=None)


# --- maps ----------------------------------------------------------------------------------------

def rectangles_to_occ(width: float, height: float, res: float, rects) -> np.ndarray:
    """Rasterize axis-aligned rectangles (x0, y0, x1, y1) in meters. A cell is occupied if its center is inside."""
    w, h = int(round(width / res)), int(round(height / res))
    xs = (np.arange(w) + 0.5) * res
    ys = (np.arange(h) + 0.5) * res
    occ = np.zeros((h, w), dtype=bool)
    for x0, y0, x1, y1 in rects:
        cols = (xs >= x0) & (xs <= x1)
        rows = (ys >= y0) & (ys <= y1)
        occ[np.ix_(rows, cols)] = True
    return occ


def office_world(res: float = 0.1) -> Grid:
    """Ours. 16 m x 10 m office: outer wall, a corridor at y = 4.2..5.8 m, 4 rooms below, 3 rooms above.

    Rooms B1 and B3 (below) have the same size, door and table: from inside they look alike.
    That ambiguity is on purpose: global localization must leave the room to decide.
    """
    W, H, t = 16.0, 10.0, 0.2
    rects = [
        (0, 0, W, t), (0, H - t, W, H), (0, 0, t, H), (W - t, 0, W, H),  # outer walls
        # wall between the lower rooms and the corridor, doors at x = 1.5-2.5, 5.5-6.5, 9.5-10.5, 13.0-14.0
        (0, 4.0, 1.5, 4.2), (2.5, 4.0, 5.5, 4.2), (6.5, 4.0, 9.5, 4.2), (10.5, 4.0, 13.0, 4.2), (14.0, 4.0, W, 4.2),
        # wall between the corridor and the upper rooms, doors at x = 2.0-3.0, 8.0-9.0, 12.5-13.5
        (0, 5.8, 2.0, 6.0), (3.0, 5.8, 8.0, 6.0), (9.0, 5.8, 12.5, 6.0), (13.5, 5.8, W, 6.0),
        # partitions of the lower rooms at x = 4, 8, 12 and of the upper rooms at x = 5.5, 11
        (3.9, 0, 4.1, 4.0), (7.9, 0, 8.1, 4.0), (11.9, 0, 12.1, 4.0),
        (5.4, 6.0, 5.6, H), (10.9, 6.0, 11.1, H),
        # furniture. B1 (x 0-4) and B3 (x 8-12) carry the same table at the same place.
        (1.2, 1.2, 2.6, 2.0), (9.2, 1.2, 10.6, 2.0),
        (5.0, 0.8, 5.4, 2.8), (6.6, 2.4, 7.4, 2.8),  # B2: shelf and box
        (13.0, 1.0, 13.6, 1.6), (14.6, 2.2, 15.2, 2.8),  # B4: two boxes
        (1.0, 7.5, 3.0, 8.3),  # A1: desk
        (7.0, 7.0, 7.4, 9.0), (8.8, 8.4, 9.6, 8.8),  # A2: shelf and box
        (11.8, 7.6, 12.4, 8.2), (14.6, 8.4, 15.2, 9.0),  # A3: two boxes
        (6.8, 5.4, 7.4, 5.8),  # a cabinet against the corridor wall
    ]
    occ = rectangles_to_occ(W, H, res, rects)
    region = np.zeros_like(occ)
    n = int(round(t / res))
    region[n:-n, n:-n] = True
    return Grid(occ, res, (0.0, 0.0), region, name="office")


# Road map of the office for random routes: nodes in free space, edges along clear straight lines.
OFFICE_NODES = {
    "B1": (0.8, 3.0), "B1b": (3.2, 2.9), "B1c": (3.2, 0.7), "B1e": (0.7, 0.7), "B1d": (2.0, 3.4),
    "B2": (6.0, 2.0), "B2b": (7.2, 1.2), "B2d": (6.0, 3.4),
    "B3": (8.8, 3.0), "B3b": (11.2, 2.9), "B3c": (11.2, 0.7), "B3e": (8.7, 0.7), "B3d": (10.0, 3.4),
    "B4": (14.0, 1.9), "B4b": (15.2, 1.2), "B4d": (13.5, 3.4),
    "C0": (0.8, 4.9), "C1": (2.0, 4.9), "C2": (2.5, 4.9), "C3": (6.0, 4.9), "C4": (8.5, 4.9), "C5": (10.0, 4.9),
    "C6": (13.0, 4.9), "C7": (13.5, 4.9), "C8": (15.0, 4.9),
    "A1d": (2.5, 6.6), "A1": (3.8, 7.2), "A1b": (4.2, 9.0), "A1c": (0.8, 6.8),
    "A2d": (8.5, 6.6), "A2": (8.2, 7.8), "A2b": (10.2, 7.6),
    "A3d": (13.0, 6.6), "A3": (13.4, 8.4), "A3b": (15.0, 7.0),
}
OFFICE_EDGES = [
    ("B1d", "C1"), ("B1d", "B1"), ("B1d", "B1b"), ("B1", "B1e"), ("B1e", "B1c"), ("B1c", "B1b"),
    ("B2d", "C3"), ("B2", "B2d"), ("B2", "B2b"),
    ("B3d", "C5"), ("B3d", "B3"), ("B3d", "B3b"), ("B3", "B3e"), ("B3e", "B3c"), ("B3c", "B3b"),
    ("B4d", "C7"), ("B4", "B4d"), ("B4", "B4b"),
    ("C0", "C1"), ("C1", "C2"), ("C2", "C3"), ("C3", "C4"), ("C4", "C5"), ("C5", "C6"), ("C6", "C7"), ("C7", "C8"),
    ("C2", "A1d"), ("A1d", "A1"), ("A1", "A1b"), ("A1d", "A1c"),
    ("C4", "A2d"), ("A2d", "A2"), ("A2", "A2b"), ("A2d", "A2b"),
    ("C6", "A3d"), ("A3d", "A3"), ("A3d", "A3b"), ("A3", "A3b"),
]


def lime_room_world(include_cone: bool = False) -> Grid:
    """The Lime room of isaac-sim/lime_lab/mapping.py:142 `build_ground_truth_grid` (0.05 m cells).

    include_cone=True adds the traffic cone at (1.2, -0.3): use it as an unmapped obstacle.
    """
    lime_dir = str(REPO_ROOT / "isaac-sim")
    if lime_dir not in sys.path:
        sys.path.insert(0, lime_dir)
    from lime_lab import mapping  # noqa: PLC0415  (numpy + scipy only)

    occ, free, ox, oy, res = mapping.build_ground_truth_grid(include_cone=include_cone)
    return Grid(occ, float(res), (float(ox), float(oy)), free, name="lime_room" + ("+cone" if include_cone else ""))


def lime_route() -> list[tuple[float, float]]:
    """Tutorial 14 SLAM tour of the Lime room (isaac-sim/lime_lab/constants.py SLAM_TOUR_ROUTE)."""
    lime_dir = str(REPO_ROOT / "isaac-sim")
    if lime_dir not in sys.path:
        sys.path.insert(0, lime_dir)
    from lime_lab import constants  # noqa: PLC0415

    return [tuple(p) for p in constants.SLAM_TOUR_ROUTE]


def box_mask(grid: Grid, centers, size: float) -> np.ndarray:
    """Cells whose centers lie in squares of side `size` around `centers` (K, 2)."""
    h, w = grid.shape
    xs = grid.origin[0] + (np.arange(w) + 0.5) * grid.res
    ys = grid.origin[1] + (np.arange(h) + 0.5) * grid.res
    mask = np.zeros((h, w), dtype=bool)
    for cx, cy in np.atleast_2d(centers):
        cols = np.abs(xs - cx) <= 0.5 * size
        rows = np.abs(ys - cy) <= 0.5 * size
        mask[np.ix_(rows, cols)] = True
    return mask


def place_people(rng: np.random.Generator, grid: Grid, n: int, path_xy: np.ndarray, size: float = 0.4,
                 min_path_distance: float = 0.7, min_clearance: float = 0.3) -> np.ndarray:
    """Centers of n unmapped boxes ("people") in free space, away from the robot path. Shape (n, 2)."""
    if n == 0:
        return np.zeros((0, 2))
    cand = grid.cell_centers(grid.region & (grid.distance_field() > min_clearance + 0.5 * size))
    d = np.min(np.linalg.norm(cand[:, None, :] - path_xy[None, ::2, :], axis=2), axis=1)
    cand = cand[d > min_path_distance + 0.5 * size]
    return cand[rng.choice(len(cand), size=min(n, len(cand)), replace=False)]


# --- ray casting ---------------------------------------------------------------------------------

def cast_rays(grid: Grid, x, y, angle, max_range: float) -> np.ndarray:
    """Range to the first occupied cell along each ray, or max_range if none is nearer (grid traversal).

    Amanatides-Woo traversal, vectorized: each loop crosses one cell border for all active rays.
    Cells outside the grid count as occupied. A ray that starts in an occupied cell has range 0.
    Inputs broadcast to a common shape; the output has that shape.
    """
    x, y, angle = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(angle, float))
    shape = x.shape
    gx = ((x - grid.origin[0]) / grid.res).ravel()
    gy = ((y - grid.origin[1]) / grid.res).ravel()
    dx, dy = np.cos(angle).ravel(), np.sin(angle).ravel()
    n = gx.size
    h, w = grid.shape
    occ = grid.occ
    t_end = max_range / grid.res
    out = np.full(n, t_end)

    ix = np.floor(gx).astype(np.int64)
    iy = np.floor(gy).astype(np.int64)
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    start_blocked = ~inside
    start_blocked[inside] = occ[iy[inside], ix[inside]]
    out[start_blocked] = 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        step_x = np.where(dx > 0, 1, -1)
        step_y = np.where(dy > 0, 1, -1)
        t_dx = np.where(dx != 0, 1.0 / np.abs(dx), np.inf)
        t_dy = np.where(dy != 0, 1.0 / np.abs(dy), np.inf)
        t_mx = np.where(dx > 0, (ix + 1 - gx) * t_dx, np.where(dx < 0, (gx - ix) * t_dx, np.inf))
        t_my = np.where(dy > 0, (iy + 1 - gy) * t_dy, np.where(dy < 0, (gy - iy) * t_dy, np.inf))

    act = np.nonzero(~start_blocked)[0]
    ix, iy, t_mx, t_my = ix[act], iy[act], t_mx[act], t_my[act]
    step_x, step_y, t_dx, t_dy = step_x[act], step_y[act], t_dx[act], t_dy[act]
    while act.size:
        go_x = t_mx < t_my
        t = np.where(go_x, t_mx, t_my)
        ix = ix + np.where(go_x, step_x, 0)
        iy = iy + np.where(go_x, 0, step_y)
        t_mx = np.where(go_x, t_mx + t_dx, t_mx)
        t_my = np.where(go_x, t_my, t_my + t_dy)
        far = t >= t_end
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        hit = ~ok
        hit[ok] = occ[iy[ok], ix[ok]]
        hit &= ~far
        out[act[hit]] = t[hit]
        keep = ~(hit | far)
        act, ix, iy, t_mx, t_my = act[keep], ix[keep], iy[keep], t_mx[keep], t_my[keep]
        step_x, step_y, t_dx, t_dy = step_x[keep], step_y[keep], t_dx[keep], t_dy[keep]
    return np.minimum(out * grid.res, max_range).reshape(shape)


# --- the laser scanner ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Scanner:
    """A planar laser scanner at the robot center. Beams evenly spaced over `fov`, from -fov/2."""

    n_beams: int = 180
    fov: float = 2.0 * np.pi
    max_range: float = 8.0
    sigma: float = 0.05  # standard deviation of the range noise, meters
    p_random: float = 0.02  # chance that a beam returns a uniform random range (crosstalk, L07 p7)

    @property
    def angles(self) -> np.ndarray:
        full = np.isclose(self.fov, 2.0 * np.pi)
        return -0.5 * self.fov + self.fov * np.arange(self.n_beams) / (self.n_beams if full else self.n_beams - 1)

    def expected(self, grid: Grid, pose) -> np.ndarray:
        return cast_rays(grid, pose[0], pose[1], pose[2] + self.angles, self.max_range)

    def measure(self, rng: np.random.Generator, grid: Grid, pose) -> np.ndarray:
        """One scan in `grid` from the true pose: Gaussian noise, random readings, max range for no hit."""
        z_true = self.expected(grid, pose)
        z = z_true + rng.normal(0.0, self.sigma, z_true.shape) if self.sigma > 0 else z_true.copy()
        z = np.clip(z, 0.0, self.max_range)
        z[z_true >= self.max_range] = self.max_range
        rand = rng.random(z.shape) < self.p_random
        z[rand] = rng.uniform(0.0, self.max_range, int(rand.sum()))
        return z


# --- trajectories --------------------------------------------------------------------------------

def segment_clearance(grid: Grid, a, b, step: float = 0.05) -> float:
    """Smallest distance-field value along the straight segment a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
    pts = a + np.linspace(0.0, 1.0, k)[:, None] * (b - a)
    return float(grid.lookup_distance(pts[:, 0], pts[:, 1], outside=0.0).min())


def random_route(rng: np.random.Generator, n_nodes: int = 14, start: str | None = None) -> list[tuple[float, float]]:
    """A random walk on the office road map without immediate U-turns. Returns waypoint coordinates."""
    nbrs: dict[str, list[str]] = {k: [] for k in OFFICE_NODES}
    for a, b in OFFICE_EDGES:
        nbrs[a].append(b)
        nbrs[b].append(a)
    names = sorted(OFFICE_NODES)
    node = start or names[rng.integers(len(names))]
    route, prev = [node], None
    for _ in range(n_nodes - 1):
        options = [m for m in nbrs[node] if m != prev] or nbrs[node]
        prev, node = node, options[rng.integers(len(options))]
        route.append(node)
    return [OFFICE_NODES[k] for k in route]


@dataclass
class Trajectory:
    true_poses: np.ndarray  # (T + 1, 3)
    odometry: np.ndarray  # (T, 3) reported (rot1, trans, rot2)
    resampled_noise: int  # steps where the true motion noise was drawn again to avoid a wall


def follow_route(rng: np.random.Generator, grid: Grid, waypoints, alpha_true=(0.05, 0.05, 0.05, 0.05),
                 n_steps: int = 150, step_len: float = 0.2, max_turn: float = 0.6, robot_radius: float = 0.15,
                 start_heading: float | None = None) -> Trajectory:
    """Drive along the waypoints. Each step: report u = (rot1, trans, 0), move by u + noise (L06 p13).

    The controller uses the true pose (this is a localization test, not a navigation test).
    If the noisy move ends closer than `robot_radius` to a wall, the noise is drawn again (counted).
    After the last waypoint the route starts again from the first one.
    """
    wps = [np.asarray(p, float) for p in waypoints]
    heading = np.arctan2(*(wps[1] - wps[0])[::-1]) if start_heading is None else start_heading
    pose = np.array([wps[0][0], wps[0][1], heading])
    poses, odo, redraws, k = [pose.copy()], [], 0, 1
    for _ in range(n_steps):
        target = wps[k % len(wps)]
        while np.hypot(*(target - pose[:2])) < 0.5 * step_len:
            k += 1
            target = wps[k % len(wps)]
        err = float(motion.wrap_angle(np.arctan2(target[1] - pose[1], target[0] - pose[0]) - pose[2]))
        if abs(err) > max_turn:
            u = np.array([np.clip(err, -max_turn, max_turn), 0.0, 0.0])
        else:
            u = np.array([err, min(step_len, float(np.hypot(*(target - pose[:2])))), 0.0])
        for _attempt in range(50):
            new = motion.sample_motion_model_odometry(rng, pose[None], u, alpha_true)[0]
            if grid.lookup_distance(new[0], new[1], outside=0.0) >= robot_radius:
                break
            redraws += 1
        else:
            new = motion.apply_odometry(pose[None], u)[0]
        pose = new
        poses.append(pose.copy())
        odo.append(u)
    return Trajectory(np.array(poses), np.array(odo), redraws)
