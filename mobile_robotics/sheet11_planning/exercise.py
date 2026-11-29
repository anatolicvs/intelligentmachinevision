"""Sheet 11, path planning: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 11
Read README.md of this folder first. The functions match solution.py one to one.
Cells are (x, y) index pairs into occ_map[x, y], as in the framework.
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")

OBSTACLE_THRESHOLD = 0.5     # occupancy at or above it: an obstacle (the prior of an unseen cell)
OCCUPANCY_WEIGHT = 10.0      # extra cost of a step into a cell, per unit occupancy


# ------------------------------------------------------------------------------------------ the sheet


def get_neighborhood(cell, occ_map_shape) -> list[tuple[int, int]]:
    """Ex 1 (a): return the up to 8 cells next to `cell` (sides and corners) inside a map of shape (nx, ny).

    Do not return the cell itself. Trap: a cell on the border has fewer neighbours, a corner cell only 3.
    """
    raise NotImplementedError("sheet 11, Ex 1a: the 8-neighbourhood inside the map")


def get_edge_cost(parent, child, occ_map: np.ndarray, threshold: float = OBSTACLE_THRESHOLD,
                  weight: float = OCCUPANCY_WEIGHT) -> float:
    """Ex 1 (b): return the cost of the step parent -> child.

    math.inf if occ_map[child] >= threshold. Else the step length (1 or sqrt 2) + weight * occ_map[child].
    """
    raise NotImplementedError("sheet 11, Ex 1b: edge cost from step length and occupancy")


def update_step(parent, costs: np.ndarray, predecessors: np.ndarray, occ_map: np.ndarray) -> list[tuple[int, int]]:
    """Ex 1 (c): the Dijkstra update of the neighbours of the expanded cell `parent`, in place.

    For each neighbour: tentative = costs[parent] + edge cost. If tentative < costs[child]: set costs[child]
    and predecessors[child] = parent. Return the list of cells that changed. Use your two functions above.
    """
    raise NotImplementedError("sheet 11, Ex 1c: the Dijkstra update step")


def get_heuristic(cell, goal) -> float:
    """Ex 2 (b): return an estimate of the cost from `cell` to `goal` that keeps A* optimal (see README, Ex 2a)."""
    raise NotImplementedError("sheet 11, Ex 2b: an admissible heuristic")


def plan_path(occ_map: np.ndarray, start, goal, heuristic_factor: float = 1.0):
    """Given (not a task): Dijkstra (factor 0) or A* with f = g + factor * h. Returns helpers.PlanResult."""
    return helpers.search(occ_map, start, goal, update_step, get_heuristic, heuristic_factor)


# ------------------------------------------------------------------------------- lecture extension


def convolve_map(occ_map: np.ndarray, runs: int = 1) -> np.ndarray:
    """Deck 19-pathplanning p45: blur the map along each row and each column, `runs` times. Return a new array.

    Inside: 1/4, 1/2, 1/4 of the left, own and right cell. First cell: 2/3 own + 1/3 next.
    Last cell: 1/3 previous + 2/3 own. A 1D array gets the 1D rule only. Trap: compute each pass from the
    old values, not from values that you changed in the same pass.
    """
    raise NotImplementedError("sheet 11, lecture: map convolution")


def dynamic_window(v: float, omega: float, params) -> tuple[float, float, float, float]:
    """Deck 19-pathplanning p8-9: return (v_low, v_high, omega_low, omega_high) that the robot reaches in one dt.

    V_d: v +- params.a_v * params.dt and omega +- params.a_omega * params.dt.
    Cut it to V_s: 0 <= v <= params.v_max and |omega| <= params.omega_max.
    """
    raise NotImplementedError("sheet 11, lecture: the dynamic window V_s and V_d")


def admissible(v: float, omega: float, dist: float, params) -> bool:
    """Deck 19-pathplanning p7: True if the robot can stop before the obstacle on its arc.

    dist: arc length (m) to the first collision, math.inf if none. Need v^2 / (2 a_v) <= dist, and
    omega^2 / (2 a_omega) <= dist |omega| / v (the turn angle left) when v > 0.
    """
    raise NotImplementedError("sheet 11, lecture: admissible velocities V_a")


def nf_terms(v: float, end_pose, start_xy, field, goal_xy, params) -> np.ndarray:
    """Deck 19-pathplanning p11-15: return [vel, nf, dnf, goal], the terms of NF = alpha vel + beta nf + ...

    vel:   v / params.v_max.
    nf:    cosine between the heading at end_pose and -field.gradient(end xy) (0 if the gradient is 0).
    dnf:   (field.value(start) - field.value(end xy)) / (params.v_max * params.horizon).
    goal:  1.0 if the end xy lies within params.goal_radius of goal_xy, else 0.0.
    field.value and field.gradient take points of shape (N, 2) and return (N,) and (N, 2).
    """
    raise NotImplementedError("sheet 11, lecture: the navigation function terms")
