"""Sheet 06, discrete filter and particle filter: our reference solution.

Tasks in our words (sheet06.pdf p1-2, private copy):
  Ex 1   A robot lives in a bounded 1D world of 20 cells. It starts in the 10th cell (index 9).
         A forward command moves it 0 cells (0.25), 1 cell (0.5) or 2 cells (0.25). Backward is the mirror image.
         At the wall: from the last cell it stays (1.0). From the cell before it, it stays (0.25) or moves 1 cell (0.75).
         The same rules hold at the first cells for backward commands.
         Run a discrete Bayes filter for 9 forward and then 3 backward commands. Plot the belief.
  Ex 2   A particle filter on the landmark data of the course framework (world.dat, sensor_data.dat):
         (a) sample the odometry motion model with alpha = (0.1, 0.1, 0.05, 0.05);
         (b) weight each particle by the range-only likelihood p(z | x, l) with sigma_r = 0.2;
         (c) resample by stochastic universal sampling.
         The loop, the start and the data readers are not tasks: they are in helpers.py.

Reuse: Ex 2a calls fundamentals/mcl/motion.py `sample_motion_model_odometry` (same order r1, t, r2 as the data),
Ex 2c calls fundamentals/mcl/resampling.py `systematic` (L09 p25). The deep lesson fundamentals/mcl/README.md
(stages 2, 5 and 6) measures more: four resampling schemes, n_eff gating, map-based MCL, kidnapping.

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import numpy as np

from fundamentals.mcl import motion as mcl_motion
from fundamentals.mcl import resampling as mcl_resampling

N_CELLS = 20  # sheet06.pdf p1
START_CELL = 9  # the 10th cell; the hint of sheet06.pdf p1 puts the 1 at index 9
MOVE_PROBS = (0.25, 0.50, 0.25)  # stay, one cell, two cells (sheet06.pdf p1)
COMMANDS = (+1,) * 9 + (-1,) * 3  # 9 forward, then 3 backward (sheet06.pdf p1)
ALPHA = (0.1, 0.1, 0.05, 0.05)  # sheet06.pdf p2, Ex 2a
SIGMA_R = 0.2  # sheet06.pdf p2, Ex 2b: standard deviation of the range noise [m]


# --- Ex 1: the discrete Bayes filter in 1D (L08 p4) ------------------------------------------------

def transition_matrix(direction: int, n_cells: int = N_CELLS) -> np.ndarray:
    """Ex 1: P[j, i] = P(x_t = j | x_{t-1} = i, u) for u = +1 (forward) or -1 (backward). Each column sums to 1.

    The boundary rules of the sheet equal "the wall stops the robot": a move past the last cell ends in the
    last cell. From the second-to-last cell, "two cells" then lands in the last cell: 0.5 + 0.25 = 0.75.
    """
    P = np.zeros((n_cells, n_cells))
    for i in range(n_cells):
        for steps, p in enumerate(MOVE_PROBS):
            j = min(max(i + direction * steps, 0), n_cells - 1)
            P[j, i] += p
    return P


def predict(bel, direction: int) -> np.ndarray:
    """Ex 1: the action update Bel'(x) = sum_x' P(x | u, x') Bel(x') (L08 p4, lines 9-11)."""
    bel = np.asarray(bel, dtype=float)
    return transition_matrix(direction, bel.size) @ bel


def run_discrete_filter(commands=COMMANDS, n_cells: int = N_CELLS, start: int = START_CELL) -> np.ndarray:
    """Ex 1: the beliefs after 0, 1, ..., len(commands) commands. Shape (len(commands) + 1, n_cells)."""
    bel = np.zeros(n_cells)
    bel[start] = 1.0
    out = [bel]
    for u in commands:
        bel = predict(bel, u)
        out.append(bel)
    return np.array(out)


# --- Ex 2: the particle filter (L09 p20-25) -------------------------------------------------------

def sample_motion_model(rng: np.random.Generator, odometry, particles, alpha=ALPHA) -> np.ndarray:
    """Ex 2a: move each particle by the odometry plus noise (L06 p24). Returns new particles (N, 3).

    odometry = (r1, t, r2): the order of the data file (`ODOMETRY r1 t r2`). particles: (N, 3) as (x, y, theta).
    The noise of each part has the standard deviation of L06 p24, for example alpha1 |r1| + alpha2 t.
    """
    return mcl_motion.sample_motion_model_odometry(rng, np.asarray(particles, float), np.asarray(odometry, float), alpha)


def eval_sensor_model(ids, ranges, particles, landmarks, sigma_r: float = SIGMA_R) -> np.ndarray:
    """Ex 2b: normalized weights w_i proportional to prod_k N(range_k; |l_k - (x_i, y_i)|, sigma_r^2).

    ids, ranges: the readings of one step. landmarks: {id: (x, y)}. The bearings are not used (range only).
    We add log likelihoods and subtract the largest one before exp: far particles would give 0 / 0 otherwise.
    A step without readings gives equal weights.
    """
    particles = np.asarray(particles, dtype=float)
    n = particles.shape[0]
    if len(ids) == 0:
        return np.full(n, 1.0 / n)
    lm = np.array([landmarks[int(i)] for i in ids], dtype=float)  # (k, 2)
    expected = np.hypot(lm[None, :, 0] - particles[:, None, 0], lm[None, :, 1] - particles[:, None, 1])  # (N, k)
    log_w = -0.5 * (((np.asarray(ranges, float)[None, :] - expected) / sigma_r) ** 2).sum(axis=1)
    w = np.exp(log_w - log_w.max())
    return w / w.sum()


def resample_particles(rng: np.random.Generator, particles, weights) -> np.ndarray:
    """Ex 2c: stochastic universal sampling (L09 p25). One random number u_1 in (0, 1/N]; the pointers
    u_j = u_1 + (j - 1)/N pick the particle i with c_{i-1} < u_j <= c_i (c: cumulative weights). Returns (N, 3)."""
    return np.asarray(particles)[mcl_resampling.systematic(rng, weights)]
