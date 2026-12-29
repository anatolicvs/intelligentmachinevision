"""Sheet 11, path planning: our reference solution.

The sheet PDF is missing upstream (HTTP 404). We rebuilt the tasks from the official solution
(solutions/11/sheet11sol.pdf p1-4, private) and the framework (planning_framework.py, private).
Tasks in our words:
  Ex 1   (a) The 8-neighbourhood of a cell inside the map. (b) An edge cost from the step length and the
         occupancy of the next cell, infinite above an obstacle threshold. (c) The update step of Dijkstra.
  Ex 2   (a) The properties of a heuristic that keep A* optimal (README.md). (b) A heuristic for 2D grid
         planning. (c) Inflate the heuristic by 1, 2, 5, 10: expanded cells and path cost.
Lecture extension (deck 19-pathplanning, no sheet task): map convolution (p43-46) and the dynamic window
approach (p6-26).

Cells are (x, y) index pairs into occ_map[x, y], as in the framework.
Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import math

import numpy as np

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")

OBSTACLE_THRESHOLD = 0.5     # occupancy at or above it: an obstacle (the prior of an unseen cell)
OCCUPANCY_WEIGHT = 10.0      # extra cost of a step into a cell, per unit occupancy


# ------------------------------------------------------------------------------------------ the sheet


def get_neighborhood(cell, occ_map_shape) -> list[tuple[int, int]]:
    """Ex 1 (a): the up to 8 cells next to `cell` (sides and corners) that lie inside a map of shape (nx, ny)."""
    x, y = int(cell[0]), int(cell[1])
    nx, ny = occ_map_shape[0], occ_map_shape[1]
    return [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            if (dx or dy) and 0 <= x + dx < nx and 0 <= y + dy < ny]


def get_edge_cost(parent, child, occ_map: np.ndarray, threshold: float = OBSTACLE_THRESHOLD,
                  weight: float = OCCUPANCY_WEIGHT) -> float:
    """Ex 1 (b): the cost of the step parent -> child.

    Infinite if the child is an obstacle (occupancy >= threshold). Else the step length (1 or sqrt 2) plus
    weight * occupancy of the child: the planner prefers cells that are surely free.
    """
    occ = float(occ_map[int(child[0]), int(child[1])])
    if occ >= threshold:
        return math.inf
    return math.hypot(child[0] - parent[0], child[1] - parent[1]) + weight * occ


def update_step(parent, costs: np.ndarray, predecessors: np.ndarray, occ_map: np.ndarray) -> list[tuple[int, int]]:
    """Ex 1 (c): the Dijkstra update of the neighbours of the expanded cell `parent`, in place.

    For each neighbour: tentative = costs[parent] + edge cost. Update only if tentative < costs[child]:
    then set costs[child] and predecessors[child] = parent. Return the cells that changed.
    """
    parent = (int(parent[0]), int(parent[1]))
    changed = []
    for child in get_neighborhood(parent, occ_map.shape):
        tentative = costs[parent] + get_edge_cost(parent, child, occ_map)
        if tentative < costs[child]:
            costs[child] = tentative
            predecessors[child] = parent
            changed.append(child)
    return changed


def get_heuristic(cell, goal) -> float:
    """Ex 2 (b): the straight-line (Euclidean) distance to the goal, in cells.

    Admissible: each step costs at least its length. Consistent: the triangle inequality.
    """
    return math.hypot(goal[0] - cell[0], goal[1] - cell[1])


def plan_path(occ_map: np.ndarray, start, goal, heuristic_factor: float = 1.0):
    """Given (not a task): Dijkstra (factor 0) or A* with f = g + factor * h. Returns helpers.PlanResult."""
    return helpers.search(occ_map, start, goal, update_step, get_heuristic, heuristic_factor)


# ------------------------------------------------------------------------------- lecture extension


def convolve_map(occ_map: np.ndarray, runs: int = 1) -> np.ndarray:
    """Deck 19-pathplanning p45: blur the map along each row and each column, `runs` times.

    Inside: 1/4, 1/2, 1/4 of the left, own and right cell. First cell: 2/3 own + 1/3 next.
    Last cell: 1/3 previous + 2/3 own. A 1D array gets the 1D rule only.
    """
    out = np.asarray(occ_map, float).copy()
    for _ in range(runs):
        for axis in range(out.ndim):
            a = np.moveaxis(out, axis, 0)
            b = np.empty_like(a)
            b[1:-1] = 0.25 * a[:-2] + 0.5 * a[1:-1] + 0.25 * a[2:]
            b[0] = (2.0 * a[0] + a[1]) / 3.0
            b[-1] = (a[-2] + 2.0 * a[-1]) / 3.0
            out = np.moveaxis(b, 0, axis)
    return out


def dynamic_window(v: float, omega: float, params) -> tuple[float, float, float, float]:
    """Deck 19-pathplanning p8-9: the velocities that the robot can reach within one control period dt.

    V_d: v +- a_v dt and omega +- a_omega dt, cut to V_s: 0 <= v <= v_max, |omega| <= omega_max.
    Returns (v_low, v_high, omega_low, omega_high).
    """
    return (max(0.0, v - params.a_v * params.dt), min(params.v_max, v + params.a_v * params.dt),
            max(-params.omega_max, omega - params.a_omega * params.dt),
            min(params.omega_max, omega + params.a_omega * params.dt))


def admissible(v: float, omega: float, dist: float, params) -> bool:
    """Deck 19-pathplanning p7: (v, omega) is admissible if the robot can stop before the obstacle on its arc.

    dist: arc length (m) to the first collision, inf if none. Braking from v needs v^2 / (2 a_v) <= dist.
    The turn: braking from omega needs omega^2 / (2 a_omega) <= the turn angle left, dist |omega| / v.
    """
    if not math.isfinite(dist):
        return True
    if v > math.sqrt(2.0 * max(dist, 0.0) * params.a_v):
        return False
    if v <= 0.0:
        return True
    return abs(omega) <= math.sqrt(2.0 * (max(dist, 0.0) * abs(omega) / v) * params.a_omega)


def nf_terms(v: float, end_pose, start_xy, field, goal_xy, params) -> np.ndarray:
    """Deck 19-pathplanning p11-15: the four terms of NF = alpha vel + beta nf + gamma dnf + delta goal.

    vel:   v / v_max (drive fast).
    nf:    cosine between the heading at the end of the arc and the descent direction -field.gradient(end)
           (head along the shortest path to the goal; Brock and Khatib 1999).
    dnf:   field.value(start) - field.value(end), divided by v_max * horizon (progress along the shortest path).
    goal:  1 if the end of the arc is within goal_radius of the goal, else 0.
    field: helpers.GridWorld (field.value, field.gradient).
    """
    end_pose = np.asarray(end_pose, float)
    grad = field.gradient(end_pose[None, :2])[0]
    norm = float(np.linalg.norm(grad))
    heading = np.array([math.cos(end_pose[2]), math.sin(end_pose[2])])
    align = float(-heading @ grad / norm) if norm > 1e-9 else 0.0
    progress = float(field.value(np.asarray(start_xy, float)[None])[0] - field.value(end_pose[None, :2])[0])
    near = float(np.linalg.norm(end_pose[:2] - np.asarray(goal_xy, float)) <= params.goal_radius)
    return np.array([v / params.v_max, align, progress / (params.v_max * params.horizon), near])
