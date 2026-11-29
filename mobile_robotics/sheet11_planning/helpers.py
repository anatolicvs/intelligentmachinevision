"""Sheet 11, path planning: code that is not a task (ours).

- The course map: map.txt of the planning framework (private), read at run time, with the framework's start and goal.
- Synthetic occupancy maps for the tests and the studies.
- The search loop of the framework (Dijkstra or A*), in our code. Your task functions come in as arguments.
  A heap replaces the framework's argmin over the whole map. The expansion order is the same:
  the smallest f = g + factor * h first, ties to the smallest flat index (the first cell in C order).
- The cost-to-go from the goal (h*, and the navigation function of the DWA), path cost and clearance.
- The DWA world, the robot parameters, arc prediction and the simulation loop. Plot helpers.

Cells are (x, y) index pairs into occ_map[x, y], as in the framework. The DWA works in metres.
"""

from __future__ import annotations

import dataclasses
import heapq
import math

import numpy as np
from scipy import ndimage

from mobile_robotics import course

COURSE_START = (22, 33)          # planning_framework.py main() (private)
COURSE_GOAL = (40, 15)
SQRT2 = math.sqrt(2.0)

# Categorical colours in a fixed order (validated default palette of the dataviz skill, light mode).
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def course_map_file():
    """map.txt of the planning framework in the private copy. It sits at the top of the framework folder."""
    return course.framework_dir("planning_framework") / "map.txt"


def load_course_map() -> np.ndarray:
    """The occupancy probabilities of map.txt, indexed occ_map[x, y] as in the framework."""
    return np.loadtxt(course_map_file())


# --------------------------------------------------------------------------------------- synthetic maps


def synthetic_map(seed: int, shape=(60, 60), n_boxes: int = 14, unknown_patches: int = 3) -> np.ndarray:
    """A random occupancy map: free cells near 0.05, walls and boxes at 1, a blur at their borders, unknown 0.5 patches."""
    rng = np.random.default_rng(seed)
    nx, ny = shape
    occ = np.zeros(shape)
    occ[[0, -1], :] = 1.0
    occ[:, [0, -1]] = 1.0
    for _ in range(n_boxes):
        w, h = rng.integers(2, max(3, nx // 5)), rng.integers(2, max(3, ny // 5))
        x, y = rng.integers(1, nx - w - 1), rng.integers(1, ny - h - 1)
        occ[x:x + w, y:y + h] = 1.0
    for _ in range(unknown_patches):
        w, h = rng.integers(3, max(4, nx // 6)), rng.integers(3, max(4, ny // 6))
        x, y = rng.integers(1, nx - w - 1), rng.integers(1, ny - h - 1)
        occ[x:x + w, y:y + h] = np.maximum(occ[x:x + w, y:y + h], 0.5)
    blurred = ndimage.gaussian_filter(occ, 0.8)
    occ = np.maximum(occ, np.clip(blurred, 0.0, 0.45))           # graded cost near obstacles, walls stay walls
    return np.clip(occ + rng.uniform(0.0, 0.08, shape) * (occ < 0.5), 0.0, 1.0)


def free_cells(occ_map: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return np.argwhere(occ_map < threshold)


def random_start_goal(occ_map: np.ndarray, rng: np.random.Generator, min_distance: float = 20.0,
                      threshold: float = 0.5, min_clearance: float = 0.0) -> tuple[tuple, tuple]:
    """A start and a goal in the same free component, at least `min_distance` cells apart.

    Both cells keep more than `min_clearance` cells from the nearest obstacle cell.
    """
    labels, _ = ndimage.label(occ_map < threshold, structure=np.ones((3, 3)))
    cells = np.argwhere((occ_map < threshold) & (clearance(occ_map, threshold) > min_clearance))
    for _ in range(10_000):
        a, b = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
        if labels[tuple(a)] == labels[tuple(b)] and np.linalg.norm(a - b) >= min_distance:
            return tuple(int(v) for v in a), tuple(int(v) for v in b)
    raise RuntimeError("no start and goal found")


# ------------------------------------------------------------------------------------------- search


@dataclasses.dataclass
class PlanResult:
    """The result of one search."""

    found: bool
    path: list                 # cells from start to goal
    g_goal: float              # g(goal) when the goal was expanded
    expanded: int              # cells closed (the framework counts np.count_nonzero(closed_flags))
    costs: np.ndarray          # g of each cell (inf: never reached)
    closed: np.ndarray         # True for each expanded cell


def search(occ_map: np.ndarray, start, goal, update, heuristic, factor: float = 1.0) -> PlanResult:
    """Dijkstra (factor 0) or A* with f = g + factor * h, as in the framework's run_path_planning.

    update(parent, costs, predecessors, occ_map) relaxes the neighbours of `parent` in place and returns the
    cells whose cost fell. heuristic(cell, goal) gives h. A closed cell is never expanded again.
    """
    occ_map = np.asarray(occ_map, float)
    nx, ny = occ_map.shape
    start, goal = tuple(int(v) for v in start), tuple(int(v) for v in goal)
    costs = np.full(occ_map.shape, np.inf)
    predecessors = -np.ones(occ_map.shape + (2,), dtype=int)
    closed = np.zeros(occ_map.shape, bool)
    h = np.zeros(occ_map.shape)
    if factor != 0.0:
        for x in range(nx):
            for y in range(ny):
                h[x, y] = factor * heuristic((x, y), goal)
    costs[start] = 0.0
    heap = [(h[start], start[0] * ny + start[1])]
    expanded, found = 0, False
    while heap:
        f, index = heapq.heappop(heap)
        cell = divmod(index, ny)
        if closed[cell] or f > costs[cell] + h[cell]:
            continue                                            # closed already, or an old entry
        closed[cell] = True
        expanded += 1
        if cell == goal:
            found = True
            break
        for child in update(cell, costs, predecessors, occ_map):
            child = (int(child[0]), int(child[1]))
            if not closed[child]:
                heapq.heappush(heap, (costs[child] + h[child], child[0] * ny + child[1]))
    path = []
    if found:
        cell = goal
        while cell[0] >= 0:
            path.append(cell)
            cell = tuple(int(v) for v in predecessors[cell])
        path.reverse()
    return PlanResult(found=found, path=path, g_goal=float(costs[goal]), expanded=expanded, costs=costs, closed=closed)


def path_cost(path, occ_map: np.ndarray, edge_cost) -> float:
    """The sum of the edge costs along a path."""
    return float(sum(edge_cost(np.array(a), np.array(b), occ_map) for a, b in zip(path[:-1], path[1:])))


def path_length(path) -> float:
    """The geometric length of a path in cells."""
    p = np.asarray(path, float)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) > 1 else 0.0


def clearance(occ_map: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Distance (cells) from each cell to the nearest obstacle cell (occupancy >= threshold)."""
    return ndimage.distance_transform_edt(occ_map < threshold)


def cost_to_go(occ_map: np.ndarray, goal, edge_cost, neighbours) -> np.ndarray:
    """h*(n): the cost of the cheapest path from each cell n to the goal (Dijkstra backwards from the goal)."""
    occ_map = np.asarray(occ_map, float)
    goal = tuple(int(v) for v in goal)
    best = np.full(occ_map.shape, np.inf)
    best[goal] = 0.0
    heap = [(0.0, goal)]
    while heap:
        d, cell = heapq.heappop(heap)
        if d > best[cell]:
            continue
        for n in neighbours(cell, occ_map.shape):
            n = (int(n[0]), int(n[1]))
            c = edge_cost(np.array(n), np.array(cell), occ_map) + d          # edge n -> cell
            if c < best[n]:
                best[n] = c
                heapq.heappush(heap, (c, n))
    return best


def octile(cell, goal) -> float:
    """The length of the shortest 8-connected path in free space: a tighter admissible heuristic."""
    dx, dy = abs(cell[0] - goal[0]), abs(cell[1] - goal[1])
    return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)


# ---------------------------------------------------------------------------------------------- DWA


@dataclasses.dataclass(frozen=True)
class RobotParams:
    """A differential-drive robot (a disc) and the DWA settings."""

    v_max: float = 1.0           # m/s (V_s)
    omega_max: float = 1.5       # rad/s (V_s)
    a_v: float = 0.5             # m/s^2, translational acceleration and braking (a_trans of deck p7-8)
    a_omega: float = 2.0         # rad/s^2 (a_rot of deck p7-8)
    dt: float = 0.1              # s, control period: the time frame of the dynamic window
    horizon: float = 1.0         # s, the arc that the navigation function rates
    radius: float = 0.2          # m, robot radius
    margin: float = 0.05         # m, safety margin: the DWA treats the robot as radius + margin
    goal_radius: float = 0.3     # m
    n_v: int = 11                # samples of v in the window
    n_omega: int = 21            # samples of omega in the window


@dataclasses.dataclass
class GridWorld:
    """A 2D world in metres: an occupancy grid, its distance field and the navigation function to the goal."""

    occupied: np.ndarray         # bool grid, cell (i, j) covers [i res, (i+1) res) x [j res, (j+1) res)
    resolution: float
    distance: np.ndarray         # metres from each cell centre to the nearest occupied cell
    nf: np.ndarray               # navigation function: path length (m) to the goal in C-space, inf if none
    goal: np.ndarray

    def _bilinear(self, grid: np.ndarray, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, float))
        u = np.clip(xy[:, 0] / self.resolution - 0.5, 0.0, grid.shape[0] - 1.001)
        v = np.clip(xy[:, 1] / self.resolution - 0.5, 0.0, grid.shape[1] - 1.001)
        i, j = u.astype(int), v.astype(int)
        fu, fv = u - i, v - j
        return ((1 - fu) * (1 - fv) * grid[i, j] + fu * (1 - fv) * grid[i + 1, j]
                + (1 - fu) * fv * grid[i, j + 1] + fu * fv * grid[i + 1, j + 1])

    def clearance(self, xy) -> np.ndarray:
        """Distance (m) from points (N, 2) to the nearest obstacle border (half a cell less than to its centre)."""
        return self._bilinear(self.distance, xy) - 0.5 * self.resolution

    def value(self, xy) -> np.ndarray:
        """The navigation function at points (N, 2): metres to the goal along the shortest collision-free path."""
        return self._bilinear(self._nf_finite, xy)

    def gradient(self, xy) -> np.ndarray:
        """The gradient (N, 2) of the navigation function. Its negative points along the shortest path."""
        return np.stack([self._bilinear(self._grad[0], xy), self._bilinear(self._grad[1], xy)], axis=1)

    def __post_init__(self):
        # Outside the reachable band: the value of the nearest reachable cell plus twice the distance to it.
        # The field is then continuous, and its gradient leads back into the band.
        reach = np.isfinite(self.nf)
        gap, (ii, jj) = ndimage.distance_transform_edt(~reach, return_indices=True)
        self._nf_finite = self.nf[ii, jj] + 2.0 * gap * self.resolution
        gx, gy = np.gradient(self._nf_finite, self.resolution)
        self._grad = (gx, gy)


def make_grid_world(boxes, size, goal, robot_radius: float, resolution: float = 0.05) -> GridWorld:
    """A GridWorld from wall boxes (x0, y0, x1, y1) in metres, inside a frame of `size` (w, h) metres.

    The navigation function is an 8-connected Dijkstra from the goal over the cells that the robot centre may
    occupy: the shortest-path length that the deck calls nf (19-pathplanning p13-14). Pass the radius plus a
    margin as robot_radius, so the shortest path keeps clear of the walls.
    """
    nx, ny = int(round(size[0] / resolution)), int(round(size[1] / resolution))
    centres_x = (np.arange(nx) + 0.5) * resolution
    centres_y = (np.arange(ny) + 0.5) * resolution
    X, Y = np.meshgrid(centres_x, centres_y, indexing="ij")
    occupied = np.zeros((nx, ny), bool)
    occupied[[0, -1], :] = True
    occupied[:, [0, -1]] = True
    for x0, y0, x1, y1 in boxes:
        occupied |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    distance = ndimage.distance_transform_edt(~occupied) * resolution
    free = distance > robot_radius
    goal_cell = (int(goal[0] / resolution), int(goal[1] / resolution))
    nf = np.full((nx, ny), np.inf)
    nf[goal_cell] = 0.0
    heap = [(0.0, goal_cell)]
    steps = [(dx, dy, resolution * math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    while heap:
        d, (i, j) = heapq.heappop(heap)
        if d > nf[i, j]:
            continue
        for dx, dy, c in steps:
            a, b = i + dx, j + dy
            if 0 <= a < nx and 0 <= b < ny and free[a, b] and d + c < nf[a, b]:
                nf[a, b] = d + c
                heapq.heappush(heap, (d + c, (a, b)))
    return GridWorld(occupied=occupied, resolution=resolution, distance=distance, nf=nf, goal=np.asarray(goal, float))


def room_world(robot_radius: float = 0.25) -> tuple[GridWorld, np.ndarray]:
    """The success case: a 6 m x 4 m room with three boxes between start and goal. Returns (world, start pose)."""
    boxes = [(2.0, 0.0, 2.4, 2.2), (3.6, 1.8, 4.0, 4.0), (4.6, 0.9, 5.0, 1.6)]
    return make_grid_world(boxes, (6.0, 4.0), goal=(5.4, 3.3), robot_radius=robot_radius), np.array([0.6, 0.6, 0.0])


def t_junction_world(robot_radius: float = 0.25) -> tuple[GridWorld, np.ndarray]:
    """The failure case of deck 19-pathplanning p17-25: a corridor and a narrow side corridor down to the goal.

    The main corridor runs from x 0 to 10 m at y 3.0 to 4.4 m. The side corridor leaves at x 4.5 to 5.5 m and
    runs down to y 0. The goal sits at its bottom. The robot starts at the east end and drives west.
    """
    boxes = [(0.0, 0.0, 4.5, 3.0), (5.5, 0.0, 10.0, 3.0), (0.0, 4.4, 10.0, 6.0)]
    return make_grid_world(boxes, (10.0, 6.0), goal=(5.0, 0.6), robot_radius=robot_radius), np.array([9.2, 3.7, math.pi])


def arc_points(state, v, omega, distances) -> np.ndarray:
    """Points (x, y, theta) after the arc lengths `distances` on the circle of (v, omega) from `state`."""
    x, y, theta = state[:3]
    s = np.asarray(distances, float)
    if abs(omega) < 1e-9:
        return np.stack([x + s * math.cos(theta), y + s * math.sin(theta), np.full_like(s, theta)], axis=1)
    r = v / omega
    turn = s / r
    return np.stack([x + r * (np.sin(theta + turn) - math.sin(theta)),
                     y - r * (np.cos(theta + turn) - math.cos(theta)), theta + turn], axis=1)


def predict(state, v, omega, t) -> np.ndarray:
    """The pose (x, y, theta) after driving (v, omega) for t seconds."""
    if v <= 0.0:
        return np.array([state[0], state[1], state[2] + omega * t])
    return arc_points(state, v, omega, [v * t])[0]


def distance_to_collision(world: GridWorld, state, v, omega, radius: float, max_distance: float, step: float = 0.02) -> float:
    """dist(v, omega): the arc length to the first point where the robot disc touches an obstacle (inf if none)."""
    return float(collision_distances(world, state, [v], [omega], radius, max_distance, step)[0])


def collision_distances(world: GridWorld, state, vs, omegas, radius: float, max_distance: float,
                        step: float = 0.02) -> np.ndarray:
    """dist(v, omega) for many pairs at once. Turning in place (v = 0) moves no point of a disc robot: inf."""
    vs, omegas = np.asarray(vs, float), np.asarray(omegas, float)
    out = np.full(vs.shape, np.inf)
    moving = vs > 0.0
    if not moving.any():
        return out
    x, y, theta = (float(c) for c in state[:3])
    s = np.arange(step, max_distance + step, step)[None, :]
    v, w = vs[moving][:, None], omegas[moving][:, None]
    straight = np.abs(w) < 1e-9
    r = v / np.where(straight, 1.0, w)
    turn = s / r
    px = np.where(straight, x + s * math.cos(theta), x + r * (np.sin(theta + turn) - math.sin(theta)))
    py = np.where(straight, y + s * math.sin(theta), y - r * (np.cos(theta + turn) - math.cos(theta)))
    hit = (world.clearance(np.stack([px.ravel(), py.ravel()], axis=1)) <= radius).reshape(px.shape)
    first = np.argmax(hit, axis=1)
    out[moving] = np.where(hit.any(axis=1), s[0, first] - step, np.inf)
    return out


def simulate_dwa(world: GridWorld, start, params: RobotParams, weights, dynamic_window, admissible, nf_terms,
                 v0: float = 0.0, max_time: float = 60.0) -> dict:
    """Run the DWA from `start` until the goal, a collision or max_time. Your three DWA functions come in as arguments.

    Each control period: sample the dynamic window, drop the inadmissible pairs, rate each pair with
    NF = weights . nf_terms(...), drive the best pair for dt (deck 19-pathplanning p7-15).
    The robot holds a pair for one period before it can brake, so `admissible` gets dist - v dt.
    The arc check uses radius + margin; a collision in the simulation uses the true radius.
    """
    state = np.array([*start[:3], v0, 0.0], float)
    weights = np.asarray(weights, float)
    trajectory, speeds = [state[:3].copy()], [state[3]]
    braking = params.v_max ** 2 / (2 * params.a_v)
    outcome, t = "timeout", 0.0
    while t < max_time:
        v_lo, v_hi, w_lo, w_hi = dynamic_window(state[3], state[4], params)
        V, W = np.meshgrid(np.linspace(v_lo, v_hi, params.n_v), np.linspace(w_lo, w_hi, params.n_omega), indexing="ij")
        dists = collision_distances(world, state, V.ravel(), W.ravel(), params.radius + params.margin,
                                    braking + params.v_max * (params.horizon + params.dt))
        best, best_score = (0.0, 0.0), -math.inf
        for v, w, dist in zip(V.ravel(), W.ravel(), dists):
            if not admissible(float(v), float(w), float(dist - v * params.dt), params):
                continue
            score = float(weights @ nf_terms(float(v), predict(state, v, w, params.horizon), state[:2], world,
                                             world.goal, params))
            if score > best_score:
                best, best_score = (float(v), float(w)), score
        if best_score == -math.inf:                   # nothing admissible: brake v and omega as hard as possible
            w_stop = math.copysign(max(0.0, abs(state[4]) - params.a_omega * params.dt), state[4])
            best = (max(0.0, state[3] - params.a_v * params.dt), w_stop)
        state[:3] = predict(state, best[0], best[1], params.dt)
        state[3:] = best
        t += params.dt
        trajectory.append(state[:3].copy())
        speeds.append(best[0])
        if world.clearance(state[None, :2])[0] <= params.radius:
            outcome = "collision"
            break
        if np.linalg.norm(state[:2] - world.goal) <= params.goal_radius:
            outcome = "goal"
            break
    traj = np.array(trajectory)
    return {"outcome": outcome, "time": round(t, 6), "trajectory": traj, "speeds": np.array(speeds),
            "path_length": float(np.sum(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1))),
            "min_clearance": float(np.min(world.clearance(traj[:, :2]))),
            "final_distance_to_goal": float(np.linalg.norm(traj[-1, :2] - world.goal))}


# -------------------------------------------------------------------------------------------- plots


def style_axes(ax) -> None:
    """A recessive grid and frame."""
    ax.grid(color="0.85", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def show_map(ax, occ_map: np.ndarray) -> None:
    """The map as the framework shows it: x to the right, y up, dark = occupied."""
    ax.imshow(occ_map.T, cmap="gray_r", origin="lower", interpolation="none", vmin=0.0, vmax=1.0)
    ax.set_xlabel("x (cell)")
    ax.set_ylabel("y (cell)")
