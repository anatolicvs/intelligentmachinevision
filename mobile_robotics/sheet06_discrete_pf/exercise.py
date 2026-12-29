"""Sheet 06, discrete filter and particle filter: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 06
Read README.md of this folder first. The functions match solution.py one to one.
The particle filter loop, the start and the data readers are given: helpers.py (run_particle_filter).
"""

from __future__ import annotations

import numpy as np

N_CELLS = 20  # sheet06.pdf p1
START_CELL = 9  # the 10th cell; the hint of sheet06.pdf p1 puts the 1 at index 9
MOVE_PROBS = (0.25, 0.50, 0.25)  # stay, one cell, two cells (sheet06.pdf p1)
COMMANDS = (+1,) * 9 + (-1,) * 3  # 9 forward, then 3 backward (sheet06.pdf p1)
ALPHA = (0.1, 0.1, 0.05, 0.05)  # sheet06.pdf p2, Ex 2a
SIGMA_R = 0.2  # sheet06.pdf p2, Ex 2b: standard deviation of the range noise [m]


# --- Ex 1: the discrete Bayes filter in 1D (L08 p4) ------------------------------------------------

def transition_matrix(direction: int, n_cells: int = N_CELLS) -> np.ndarray:
    """Ex 1: return P with P[j, i] = P(x_t = j | x_{t-1} = i, u), u = +1 (forward) or -1 (backward).

    Use MOVE_PROBS for the free cells and the boundary rules of the sheet at the two walls. Each column sums to 1.
    """
    raise NotImplementedError("sheet 06, Ex 1: the motion model as a transition matrix with the wall rules")


def predict(bel, direction: int) -> np.ndarray:
    """Ex 1: return the belief after one command: Bel'(x) = sum_x' P(x | u, x') Bel(x') (L08 p4, lines 9-11)."""
    raise NotImplementedError("sheet 06, Ex 1: the action update of the discrete Bayes filter")


def run_discrete_filter(commands=COMMANDS, n_cells: int = N_CELLS, start: int = START_CELL) -> np.ndarray:
    """Ex 1: return the beliefs after 0, 1, ..., len(commands) commands, shape (len(commands) + 1, n_cells).

    Row 0 is the start belief: 1 in cell `start`, 0 elsewhere.
    """
    raise NotImplementedError("sheet 06, Ex 1: run the filter for 9 forward and 3 backward commands")


# --- Ex 2: the particle filter (L09 p20-25) -------------------------------------------------------

def sample_motion_model(rng: np.random.Generator, odometry, particles, alpha=ALPHA) -> np.ndarray:
    """Ex 2a: return new particles (N, 3): each particle moved by the odometry plus noise (L06 p24).

    odometry = (r1, t, r2): the order of the data file (`ODOMETRY r1 t r2`), not the order of sheet 04.
    particles: (N, 3) as (x, y, theta). Draw a separate noise for each particle. Do not change the input array.
    """
    raise NotImplementedError("sheet 06, Ex 2a: sample the odometry motion model for all particles")


def eval_sensor_model(ids, ranges, particles, landmarks, sigma_r: float = SIGMA_R) -> np.ndarray:
    """Ex 2b: return the normalized weights (N,): w_i proportional to prod_k N(range_k; |l_k - (x_i, y_i)|, sigma_r^2).

    ids, ranges: the readings of one step. landmarks: dict {id: (x, y)}. Ignore the bearings (range only).
    Trap: a product of many small densities can be 0.0 for every particle. Then the sum is 0 and you divide by 0.
    """
    raise NotImplementedError("sheet 06, Ex 2b: the range-only importance weights")


def resample_particles(rng: np.random.Generator, particles, weights) -> np.ndarray:
    """Ex 2c: return N new particles (N, 3) by stochastic universal sampling (L09 p25): ONE random number."""
    raise NotImplementedError("sheet 06, Ex 2c: stochastic universal sampling")
