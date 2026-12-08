"""Sheet 08, mapping with known poses: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 08
Read README.md of this folder first. The functions match solution.py one to one.
helpers.GridGeometry (re-exported here) converts between world points and cells; helpers.unique_cells removes repeats.
"""

from __future__ import annotations

import numpy as np  # noqa: F401

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
GridGeometry = helpers.GridGeometry
P_FREE, P_OCC, BEHIND_CM, PRIOR = helpers.P_FREE, helpers.P_OCC, helpers.BEHIND_CM, helpers.PRIOR
P_FREE_2D, P_OCC_2D = helpers.P_FREE_2D, helpers.P_OCC_2D


# ---------------------------------------------------------------- Ex 1: counting model
def counting_beliefs(readings, n_cells: int) -> np.ndarray:
    """Ex 1: return hits / (hits + misses) for each of the n_cells cells; NaN where no beam reached the cell.

    A reading z is the cell index where the beam ends: cell z gets a hit, cells 0..z-1 get a miss (c0 too).
    z >= n_cells: the beam left the grid, every cell gets a miss.
    """
    raise NotImplementedError("sheet 08, Ex 1: beliefs of the counting model")


def find_last_reading(beliefs, first_readings, n_cells: int) -> list[int]:
    """Ex 1: return every reading z in 0..n_cells that gives `beliefs` after `first_readings` (a list, maybe empty)."""
    raise NotImplementedError("sheet 08, Ex 1: search the last reading")


# ---------------------------------------------------------------- Ex 2: 1D occupancy grid with log odds
def prob_to_logodds(p):
    """Ex 2: return log(p / (1 - p)) for a number or an array."""
    raise NotImplementedError("sheet 08, Ex 2: probability to log odds")


def logodds_to_prob(log_odds):
    """Ex 2: return 1 - 1 / (1 + exp(log_odds)) for a number or an array."""
    raise NotImplementedError("sheet 08, Ex 2: log odds to probability")


def inverse_sensor_model_1d(cells, z: float, p_free: float = P_FREE, p_occ: float = P_OCC,
                            behind: float = BEHIND_CM, cell_size: float = 0.0) -> np.ndarray:
    """Ex 2: return p(m_i | z) for each cell coordinate, NaN where the reading gives no update.

    Cell i covers [c_i, c_i + cell_size). Free (p_free) if c_i + cell_size <= z. Occupied (p_occ) if not free
    and c_i <= z + behind. No update (NaN) if c_i > z + behind. cell_size = 0 is the sheet text.
    """
    raise NotImplementedError("sheet 08, Ex 2: the inverse sensor model of the sheet")


def occupancy_grid_mapping_1d(cells, readings, prior: float = PRIOR, p_free: float = P_FREE, p_occ: float = P_OCC,
                              behind: float = BEHIND_CM, cell_size: float = 0.0) -> np.ndarray:
    """Ex 2: return the log odds of each cell after all readings in the given order.

    Start with l0 = log odds of the prior. For each reading: l += l(p(m | z)) - l0 where the model updates the cell.
    Trap: a NaN of the model means "leave this cell alone", not "add zero after a NaN".
    """
    raise NotImplementedError("sheet 08, Ex 2: occupancy grid mapping in log odds")


# ---------------------------------------------------------------- Ex 3: the order does not matter
def logodds_closed_form(inverse_probs, prior: float = PRIOR) -> np.ndarray:
    """Ex 3: return l0 + the sum over the readings that update a cell of (l(p(m | z_k)) - l0), for each cell.

    inverse_probs: (T, n), row k = inverse_sensor_model_1d of reading k, NaN = no update.
    """
    raise NotImplementedError("sheet 08, Ex 3: the closed form of the log odds")


# ---------------------------------------------------------------- Ex 4 (ours): 2D grid
def ray_cells(start, end) -> np.ndarray:
    """Ex 4: return the cells (row, col) of a Bresenham line from cell `start` to cell `end`, both included.

    Shape (n + 1, 2) with n = max(|d_row|, |d_col|). Each step moves one cell along the longer axis.
    """
    raise NotImplementedError("sheet 08, Ex 4: cells of one beam (Bresenham)")


def scan_cells(geometry, pose, ranges, angles, max_range: float) -> tuple[np.ndarray, np.ndarray]:
    """Ex 4: return (free cells (F, 2), occupied cells (O, 2)) of one laser scan at pose (x, y, theta).

    Beam k leaves the robot cell at angle theta + angles[k]. Cells before its end cell are free.
    The end cell is occupied if ranges[k] < max_range, else it gets no update. Each cell at most once,
    occupied wins over free, cells outside the grid are dropped. Use ray_cells and geometry.world_to_cell.
    """
    raise NotImplementedError("sheet 08, Ex 4: free and occupied cells of one scan")


def integrate_scan(logodds, geometry, pose, ranges, angles, max_range: float, p_free: float = P_FREE_2D,
                   p_occ: float = P_OCC_2D, prior: float = PRIOR) -> np.ndarray:
    """Ex 4: return a new log-odds array: free cells += l(p_free) - l0, occupied cells += l(p_occ) - l0.

    Trap: do not change the input array; lecture 15 keeps one map per particle.
    """
    raise NotImplementedError("sheet 08, Ex 4: integrate one scan into a 2D log-odds grid")
