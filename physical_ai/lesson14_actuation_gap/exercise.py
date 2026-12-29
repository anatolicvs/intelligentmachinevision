"""Lesson 14, the actuation gap: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 14
Read README.md of this folder first. The functions match solution.py one to one.
The tests run in the pixi environment "pora" (MuJoCo, NumPy, SciPy). Import mujoco inside replay().
Do not use numpy.linalg.lstsq or scipy least squares in fit_fopdt: the tests use them as the oracle.
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401


# ---------------------------------------------------------------- Ex 1: replay and measure
def replay(model, q_cmd: np.ndarray, q0: np.ndarray, substeps: int = 4) -> np.ndarray:
    """Ex 1: feed commands to the position servos of a MuJoCo model, one row of q_cmd for each control period.

    q_cmd     (N, n): the commands of the first n joints (one row every 20 ms)
    q0        start positions of these joints; set them and the start commands before mujoco.mj_forward
    substeps  mujoco.mj_step calls for each row (4 x 0.005 s = 20 ms for the Menagerie SO-101)
    Returns (N, n): row k is the joint position BEFORE command k takes effect, as in the real log.
    Joints after the first n hold their start position (their control equals their start position).
    """
    raise NotImplementedError("lesson 14, Ex 1: replay")


def gap_metrics(real: np.ndarray, sim: np.ndarray, max_lag: int = 15) -> list[dict]:
    """Ex 1: one dict for each column of real and sim (shape (N, n)):

    "rmse"          sqrt(mean((real - sim)^2)) over all rows
    "lag"           the lag in 0 ... max_lag (samples) whose difference d[k] = real[k + lag] - sim[k] has the smallest
                    variance mean((d - mean(d))^2); a later lag wins only if it is strictly better
    "offset"        mean(d) at that lag: the sag of the real joint
    "rmse_aligned"  sqrt of that smallest variance: the gap that the lag and the offset do not explain
    """
    raise NotImplementedError("lesson 14, Ex 1: gap_metrics")


# ---------------------------------------------------------------- Ex 2: fit the smooth part
def fit_fopdt(segments, delay: int) -> dict:
    """Ex 2: fit q[k+1] - q[k] = alpha * (u[k - delay] + offset - q[k]) by linear least squares.

    segments  a list of (u, q) arrays of one joint; each pair is one motion. Do not let a step cross from one motion
              to the next. Before the first command, the delayed command is the first command.
    The model is linear in alpha and c = alpha * offset. Build the regressor matrix A with the columns
    (u_delayed - q) and 1, and solve the normal equations A^T A x = A^T b with numpy.linalg.solve.
    Returns {"alpha", "offset", "delay", "cond" (largest / smallest singular value of A), "residual_rms"}.
    """
    raise NotImplementedError("lesson 14, Ex 2: fit_fopdt")


def simulate_fopdt(u: np.ndarray, q0: float, alpha: float, offset: float, delay: int) -> np.ndarray:
    """Ex 2: run the model from q0: q[k+1] = q[k] + alpha * (u[k - delay] + offset - q[k]). Returns q, len(u)."""
    raise NotImplementedError("lesson 14, Ex 2: simulate_fopdt")


# ---------------------------------------------------------------- Ex 3: model the structure
def best_delay(segments, delays) -> tuple[int, float, dict]:
    """Ex 3: for each candidate delay: fit_fopdt, then simulate_fopdt on every segment from its first measured q.
    Keep the delay with the smallest RMSE of the simulated positions over all segments together.
    Skip a fit with alpha outside (0, 2): such a model is unstable or runs backwards.
    Returns (delay, rmse, fit).
    """
    raise NotImplementedError("lesson 14, Ex 3: best_delay")


def backlash(x: np.ndarray, width: float, y0: float) -> np.ndarray:
    """Ex 3: the play operator with total play `width`, output y starting at y0.

    y[k] = y[k-1] while |x[k] - y[k-1]| <= width / 2; otherwise y[k] = x[k] -+ width / 2 (the side x pulls to).
    """
    raise NotImplementedError("lesson 14, Ex 3: backlash")


def fit_backlash(pairs, widths) -> tuple[float, float]:
    """Ex 3: pairs is a list of (x, y): the model output without backlash and the measured position of one joint.
    For each width of `widths`, apply backlash(x, width, y[0]) and compute the RMSE to y over all pairs.
    Returns (best width, its RMSE).
    """
    raise NotImplementedError("lesson 14, Ex 3: fit_backlash")


# ---------------------------------------------------------------- Extension: calibration
def ticks_to_rad(ticks, range_min: int, range_max: int) -> np.ndarray:
    """Extension: encoder ticks to radians: zero in the middle of [range_min, range_max], 4096 ticks for 2 pi."""
    raise NotImplementedError("lesson 14, Extension: ticks_to_rad")


def z_scores(ranges: dict, stats: dict) -> dict:
    """Extension: {joint: (ranges[joint] - stats[joint]["mean"]) / stats[joint]["std"]}."""
    raise NotImplementedError("lesson 14, Extension: z_scores")


def wrap_margin(range_ticks: float) -> float:
    """Extension: the ticks of one turn (4096) that the range does not use, split over both ends."""
    raise NotImplementedError("lesson 14, Extension: wrap_margin")
