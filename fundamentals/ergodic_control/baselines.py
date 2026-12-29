"""Three baselines for coverage and search: lawnmower sweep, random walk, greedy "go to the peak".

What each baseline does:
    lawnmower    drive parallel lanes over the whole room, like mowing a lawn. Ignores the target density.
    random walk  drive straight, change the heading by a small random angle at each step.
    greedy       drive to the cell with the highest density and stay there. In a search, the density is the
                 current belief, so the goal moves when the sensor has looked at a place.

The paper names these alternatives (page 32: greedy and uniform coverage; page 141: random walk).
All three are ours as code. Navigation around obstacles uses a shortest-path field on the free cells.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from fundamentals.ergodic_control.maps import Workspace
from fundamentals.ergodic_control.systems import drive


class Navigator:
    """Gives the direction from a position to a goal, around obstacles.

    If the straight segment is free, the direction is straight. Else it follows the shortest path on the
    8-connected grid of free cells (Dijkstra from the goal cell).
    """

    def __init__(self, workspace: Workspace):
        self.ws, self.grid, self.free = workspace, workspace.grid, workspace.free
        index = -np.ones(self.free.shape, dtype=int)
        index[self.free] = np.arange(int(self.free.sum()))
        self.index = index
        rows, cols, weights = [], [], []
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = index[max(0, -dr):index.shape[0] - max(0, dr), max(0, -dc):index.shape[1] - max(0, dc)]
            b = index[max(0, dr):, max(0, dc):index.shape[1] + min(0, dc)]
            b = b[:a.shape[0], :a.shape[1]]
            valid = (a >= 0) & (b >= 0)
            rows.append(a[valid])
            cols.append(b[valid])
            weights.append(np.full(int(valid.sum()), self.grid.resolution * np.hypot(dr, dc)))
        n = int(self.free.sum())
        graph = sparse.coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.graph = (graph + graph.T).tocsr()
        self._goal_cell, self._field = None, None

    def nearest_free(self, xy) -> np.ndarray:
        """The center of the free cell that is nearest to the point."""
        row, col = self.grid.cell(xy)
        if self.free[row, col]:
            return np.asarray(xy, dtype=float)
        centers = self.grid.centers()[self.free]
        return centers[np.argmin(np.sum((centers - np.asarray(xy)) ** 2, axis=1))]

    def distance_field(self, goal) -> np.ndarray:
        """Shortest-path distance in meters from each free cell to the goal. Infinite for closed cells."""
        cell = self.grid.cell(goal)
        if cell != self._goal_cell:
            distances = dijkstra(self.graph, directed=False, indices=self.index[cell])
            field = np.full(self.free.shape, np.inf)
            field[self.free] = distances
            self._goal_cell, self._field = cell, field
        return self._field

    def direction(self, position, goal) -> np.ndarray:
        position, goal = np.asarray(position, dtype=float), np.asarray(goal, dtype=float)
        offset = goal - position
        distance = np.linalg.norm(offset)
        if distance < 1e-9:
            return np.zeros(2)
        if self.ws.segment_free(position, goal):
            return offset / distance
        field = self.distance_field(goal)
        row, col = self.grid.cell(position)
        best, best_cell = np.inf, None
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r, c = row + dr, col + dc
                if 0 <= r < field.shape[0] and 0 <= c < field.shape[1] and field[r, c] < best:
                    best, best_cell = field[r, c], (r, c)
        if best_cell is None or best_cell == (row, col):
            return offset / distance
        target = self.grid.centers()[best_cell]
        step = target - position
        return step / max(np.linalg.norm(step), 1e-9)


def lawnmower_waypoints(workspace: Workspace, lanes: int, start) -> np.ndarray:
    """The corner points of a boustrophedon sweep with `lanes` parallel lanes along x over the free cells.

    A lane that an obstacle cuts gives one segment for each free part. The sweep starts at the corner of the
    room that is nearest to `start`.
    """
    grid, free = workspace.grid, workspace.free
    free_rows = np.nonzero(free.any(axis=1))[0]
    y_low = grid.origin[1] + (free_rows[0] + 0.5) * grid.resolution
    y_high = grid.origin[1] + (free_rows[-1] + 0.5) * grid.resolution
    lane_ys = np.linspace(y_low, y_high, max(2, lanes))
    segments = []
    for y in lane_ys:
        row = grid.cell((grid.origin[0], y))[0]
        cols = np.nonzero(free[row])[0]
        if len(cols) == 0:
            continue
        runs = np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1)
        segments.append([(grid.origin[0] + (run[0] + 0.5) * grid.resolution,
                          grid.origin[0] + (run[-1] + 0.5) * grid.resolution, y) for run in runs])
    start = np.asarray(start, dtype=float)
    best = None
    for bottom_first in (True, False):
        for left_first in (True, False):
            ordered = segments if bottom_first else segments[::-1]
            points, to_right = [], left_first
            for lane in ordered:
                for x0, x1, y in (lane if to_right else lane[::-1]):
                    points += [(x0, y), (x1, y)] if to_right else [(x1, y), (x0, y)]
                to_right = not to_right
            points = np.array(points)
            gap = np.linalg.norm(points[0] - start)
            if best is None or gap < best[0]:
                best = (gap, points)
    return best[1]


def free_extent(workspace: Workspace):
    """(width, height) in meters of the box around the free cells."""
    rows = np.nonzero(workspace.free.any(axis=1))[0]
    cols = np.nonzero(workspace.free.any(axis=0))[0]
    res = workspace.grid.resolution
    return (cols[-1] - cols[0]) * res, (rows[-1] - rows[0]) * res


def lanes_for_budget(workspace: Workspace, path_budget: float) -> int:
    """The largest number of lanes for which one sweep is at most `path_budget` meters long."""
    width, height = free_extent(workspace)
    return max(2, int(np.floor((path_budget - height) / width)))


def lanes_for_spacing(workspace: Workspace, spacing: float) -> int:
    """The smallest number of lanes with a lane distance of at most `spacing` meters."""
    _, height = free_extent(workspace)
    return max(2, int(np.ceil(height / spacing)) + 1)


class WaypointController:
    """Drives through a list of waypoints. At the end it drives the list backward, then forward again."""

    def __init__(self, system, workspace: Workspace, waypoints, reach: float = 0.12, navigator: Navigator | None = None):
        self.system, self.nav = system, navigator or Navigator(workspace)
        self.waypoints = np.array([self.nav.nearest_free(w) for w in waypoints])
        self.reach, self.i, self.step = reach, 0, 1
        self.sweeps_done = 0

    def control(self, k: int, x) -> np.ndarray:
        for _ in range(len(self.waypoints)):
            if np.linalg.norm(self.waypoints[self.i] - x[:2]) > self.reach:
                break
            if not 0 <= self.i + self.step < len(self.waypoints):
                self.step = -self.step
                self.sweeps_done += 1
            self.i += self.step
        return drive(self.system, x, self.nav.direction(x[:2], self.waypoints[self.i]))


class RandomWalkController:
    """A heading that changes by a random angle at each step. A new random heading when the way is blocked."""

    def __init__(self, system, workspace: Workspace, rng: np.random.Generator, dt: float,
                 turn_std: float = 0.6, lookahead: float = 0.15):
        self.system, self.ws, self.rng, self.dt = system, workspace, rng, dt
        self.turn_std, self.lookahead = turn_std, lookahead
        self.heading = rng.uniform(-np.pi, np.pi)

    def control(self, k: int, x) -> np.ndarray:
        self.heading += self.turn_std * np.sqrt(self.dt) * self.rng.standard_normal()
        for _ in range(30):
            direction = np.array([np.cos(self.heading), np.sin(self.heading)])
            if self.ws.is_free(x[:2] + self.lookahead * direction):
                break
            self.heading = self.rng.uniform(-np.pi, np.pi)
        return drive(self.system, x, direction)


class GreedyController:
    """Drives to the peak of a density. `density_fn()` returns the current density on the grid.

    For a fixed target the robot reaches the peak and stops. For a search, `density_fn` returns the belief
    after the sensor updates, and the controller picks a new peak every `replan_seconds`.
    """

    def __init__(self, system, workspace: Workspace, density_fn, dt: float, replan_seconds: float = 2.0,
                 reach: float = 0.08, navigator: Navigator | None = None):
        self.system, self.ws, self.density_fn, self.dt = system, workspace, density_fn, dt
        self.replan_steps = max(1, int(round(replan_seconds / dt)))
        self.reach, self.nav = reach, navigator or Navigator(workspace)
        self.goal = None
        self._centers = workspace.grid.centers()

    def control(self, k: int, x) -> np.ndarray:
        if self.goal is None or k % self.replan_steps == 0:
            density = np.where(self.ws.free, self.density_fn(), -np.inf)
            self.goal = self._centers[np.unravel_index(np.argmax(density), density.shape)]
        if np.linalg.norm(self.goal - x[:2]) < self.reach:
            if self.system.name == "double_integrator":
                return -x[2:] / 0.5                       # brake
            return np.zeros(self.system.m)
        return drive(self.system, x, self.nav.direction(x[:2], self.goal))
