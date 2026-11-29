"""Sheet 08, mapping with known poses: our reference solution, and a small log-odds grid library.

Tasks in our words (sheet08.pdf p1-2, private copy):
  Ex 1   Counting model, 4 cells, robot in c0: three readings end in c1, c2, c3. Which fourth reading gives
         the beliefs (0, 1/4, 2/3, 1)?
  Ex 2   1D occupancy grid, cells at 0 to 200 cm in steps of 10 cm, prior 0.5. Inverse sensor model: 0.3 before the
         reading, 0.6 up to 20 cm behind it, no update further behind. Integrate 10 readings with log odds. Plot.
  Ex 3   Prove that the order of the readings does not change the map. Code: the closed form of the log odds.
  Ex 4   (ours, not on the sheet) The same filter on a 2D grid: ray casting and a laser inverse sensor model.

Public 2D API, for later lessons (lecture 15, grid-based SLAM) to import:
  GridGeometry(origin, resolution, shape)               helpers.GridGeometry: world <-> cell, one geometry for many maps
  prob_to_logodds(p), logodds_to_prob(log_odds)         deck 12 p29
  ray_cells(start, end)                                 the cells of one beam (Bresenham line)
  scan_cells(geometry, pose, ranges, angles, max_range) free and occupied cells of one scan
  integrate_scan(logodds, geometry, pose, ranges, angles, max_range, p_free, p_occ, prior)   deck 12 p31

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import numpy as np

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
GridGeometry = helpers.GridGeometry
P_FREE, P_OCC, BEHIND_CM, PRIOR = helpers.P_FREE, helpers.P_OCC, helpers.BEHIND_CM, helpers.PRIOR
P_FREE_2D, P_OCC_2D = helpers.P_FREE_2D, helpers.P_OCC_2D


# ---------------------------------------------------------------- Ex 1: counting model
def counting_beliefs(readings, n_cells: int) -> np.ndarray:
    """Ex 1: belief hits / (hits + misses) of each cell (SS16 deck 12 p47); NaN for a cell that no beam reached.

    A reading z is the index of the cell where the beam ends: cell z gets a hit, cells 0..z-1 get a miss
    (the beam passed through them, the robot's own cell c0 included), cells behind z get nothing.
    z >= n_cells means the beam left the grid: every cell gets a miss.
    """
    hits = np.zeros(n_cells)
    misses = np.zeros(n_cells)
    for z in readings:
        z = int(z)
        misses[: min(z, n_cells)] += 1
        if z < n_cells:
            hits[z] += 1
    with np.errstate(invalid="ignore"):
        return np.where(hits + misses > 0, hits / (hits + misses), np.nan)


def find_last_reading(beliefs, first_readings, n_cells: int) -> list[int]:
    """Ex 1: every reading z in 0..n_cells (n_cells = the beam left the grid) that gives `beliefs` after `first_readings`."""
    target = np.asarray(beliefs, dtype=float)
    found = []
    for z in range(n_cells + 1):
        b = counting_beliefs(list(first_readings) + [z], n_cells)
        if np.allclose(b, target, equal_nan=True):
            found.append(z)
    return found


# ---------------------------------------------------------------- Ex 2: 1D occupancy grid with log odds
def prob_to_logodds(p):
    """Ex 2: l = log(p / (1 - p)) (deck 12 p29)."""
    p = np.asarray(p, dtype=float)
    return np.log(p / (1.0 - p))


def logodds_to_prob(log_odds):
    """Ex 2: p = 1 - 1 / (1 + exp(l)) (deck 12 p29)."""
    return 1.0 - 1.0 / (1.0 + np.exp(np.asarray(log_odds, dtype=float)))


def inverse_sensor_model_1d(cells, z: float, p_free: float = P_FREE, p_occ: float = P_OCC,
                            behind: float = BEHIND_CM, cell_size: float = 0.0) -> np.ndarray:
    """Ex 2: p(m_i | z) for each cell coordinate; NaN where the reading gives no update.

    Cell i covers [c_i, c_i + cell_size). It is free if the beam passes all of it (c_i + cell_size <= z),
    occupied if it starts at most `behind` behind the reading (c_i <= z + behind), and not updated further behind.
    cell_size = 0 treats a cell as the point c_i: the sheet text (sheet08.pdf p1) and the formula of solution 08 p3.
    cell_size = 10 marks the cell that holds the reading as occupied: the code of solution 08 p3.
    """
    c = np.asarray(cells, dtype=float)
    p = np.full(c.shape, np.nan)
    p[c <= z + behind] = p_occ
    p[c + cell_size <= z] = p_free
    return p


def occupancy_grid_mapping_1d(cells, readings, prior: float = PRIOR, p_free: float = P_FREE, p_occ: float = P_OCC,
                              behind: float = BEHIND_CM, cell_size: float = 0.0) -> np.ndarray:
    """Ex 2: log odds of each cell after all readings, in the given order (deck 12 p31).

    l_t,i = l_t-1,i + l(p(m_i | z_t)) - l_0 for the cells that z_t updates; the other cells keep their value.
    """
    l0 = prob_to_logodds(prior)
    log_odds = np.full(np.shape(cells), float(l0))
    for z in readings:
        p = inverse_sensor_model_1d(cells, z, p_free, p_occ, behind, cell_size)
        upd = ~np.isnan(p)
        log_odds[upd] += prob_to_logodds(p[upd]) - l0
    return log_odds


# ---------------------------------------------------------------- Ex 3: the order does not matter
def logodds_closed_form(inverse_probs, prior: float = PRIOR) -> np.ndarray:
    """Ex 3: l_T = l_0 + sum over the readings that update the cell of (l(p(m | z_k)) - l_0).

    inverse_probs: (T, n) array, row k = inverse_sensor_model_1d of reading k (NaN = no update).
    A sum does not depend on the order of its terms. So no order of the rows changes the result.
    """
    P = np.asarray(inverse_probs, dtype=float)
    l0 = prob_to_logodds(prior)
    terms = np.where(np.isnan(P), 0.0, prob_to_logodds(np.where(np.isnan(P), 0.5, P)) - l0)
    return l0 + terms.sum(axis=0)


# ---------------------------------------------------------------- Ex 4 (ours): 2D grid
def ray_cells(start, end) -> np.ndarray:
    """Ex 4: the cells of a Bresenham line from cell `start` to cell `end`, both included. Shape (n + 1, 2).

    n = max(|d_row|, |d_col|). Step i moves one cell along the longer axis. On the other axis the cell is
    round(i * d / n), with ties rounded up. Each step goes to one of the 8 neighbours.
    """
    r0, c0 = int(start[0]), int(start[1])
    dr, dc = int(end[0]) - r0, int(end[1]) - c0
    n = max(abs(dr), abs(dc))
    i = np.arange(n + 1)
    m = max(n, 1)
    rows = r0 + np.floor_divide(2 * i * dr + m, 2 * m)
    cols = c0 + np.floor_divide(2 * i * dc + m, 2 * m)
    return np.column_stack([rows, cols])


def scan_cells(geometry, pose, ranges, angles, max_range: float) -> tuple[np.ndarray, np.ndarray]:
    """Ex 4: the perceptual field of one scan (deck 12 p31 line 2), as (free cells (F, 2), occupied cells (O, 2)).

    Each beam runs from the robot cell to the cell of its end point. The cells before the end are free.
    The end cell is occupied if the range is below max_range (a hit), else it gets no update (deck 12 p44 shape).
    A cell appears at most once per scan. A cell that is the end of one beam and free for another is occupied.
    Cells outside the grid are dropped. Beams with a range that is not finite or not positive are skipped.
    """
    x, y, th = (float(v) for v in pose)
    r = np.asarray(ranges, dtype=float).reshape(-1)
    a = np.asarray(angles, dtype=float).reshape(-1)
    ok = np.isfinite(r) & (r > 0.0)
    r, a = np.minimum(r[ok], max_range), a[ok]
    hit = r < max_range
    end = geometry.world_to_cell(np.column_stack([x + r * np.cos(th + a), y + r * np.sin(th + a)]))
    start = geometry.world_to_cell(np.array([x, y]))
    # All beams at once: the closed form of ray_cells, with one index range per beam.
    d = end - start                                                  # (K, 2)
    n = np.abs(d).max(axis=1)                                        # (K,)
    beam = np.repeat(np.arange(len(n)), n + 1)
    i = np.arange(beam.size) - np.repeat(np.cumsum(n + 1) - (n + 1), n + 1)
    m = np.maximum(n[beam], 1)
    cells = start + np.floor_divide(2 * i[:, None] * d[beam] + m[:, None], 2 * m[:, None])
    last = i == n[beam]
    inside = geometry.inside(cells)
    flat = cells[:, 0] * geometry.shape[1] + cells[:, 1]            # one integer per cell: fast unique and set difference
    occ_flat = np.unique(flat[last & hit[beam] & inside])
    free_flat = np.setdiff1d(flat[~last & inside], occ_flat)          # unique, and occupied wins
    return (np.column_stack(np.divmod(free_flat, geometry.shape[1])),
            np.column_stack(np.divmod(occ_flat, geometry.shape[1])))


def integrate_scan(logodds, geometry, pose, ranges, angles, max_range: float, p_free: float = P_FREE_2D,
                   p_occ: float = P_OCC_2D, prior: float = PRIOR) -> np.ndarray:
    """Ex 4: one step of occupancy_grid_mapping (deck 12 p31) on a 2D grid. Returns a new array.

    Free cells add l(p_free) - l0, occupied cells add l(p_occ) - l0, all other cells keep their log odds.
    No clamping: the map stays a plain sum, so Ex 3 holds in 2D too.
    """
    free, occ = scan_cells(geometry, pose, ranges, angles, max_range)
    l0 = prob_to_logodds(prior)
    out = np.array(logodds, dtype=float, copy=True)
    out[free[:, 0], free[:, 1]] += prob_to_logodds(p_free) - l0
    out[occ[:, 0], occ[:, 1]] += prob_to_logodds(p_occ) - l0
    return out
