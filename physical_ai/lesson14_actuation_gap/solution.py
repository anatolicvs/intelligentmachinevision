"""Lesson 14, the actuation gap: our reference solution.

Tasks in our words (sources: README.md of this folder):
  Ex 1   Replay the real commands in MuJoCo and measure the gap for each joint: RMSE, lag, gain, offset.
  Ex 2   Fit the smooth part: a first-order actuator model with an offset, by linear least squares.
  Ex 3   Model the structure: the dead time (a search over whole samples) and the backlash (a play operator).
  Extension  Calibration: encoder ticks to radians, z-scores against the workshop statistics, the wrap margin.

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
MuJoCo loads inside replay(), so `check.py show` can print this file without MuJoCo.
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- Ex 1: replay and measure
def replay(model, q_cmd: np.ndarray, q0: np.ndarray, substeps: int = 4) -> np.ndarray:
    """Ex 1: feed the commands to the position servos of a MuJoCo model, one row each control period.

    Row k of the result is the joint position before command k takes effect, as in the real log. Only the first
    q_cmd.shape[1] joints get commands; the others hold their start position.
    """
    import mujoco

    data = mujoco.MjData(model)
    n = q_cmd.shape[1]
    data.qpos[:n] = q0[:n]
    data.ctrl[:] = data.qpos[:model.nu]
    data.ctrl[:n] = q0[:n]
    mujoco.mj_forward(model, data)
    out = np.empty((len(q_cmd), n))
    for k in range(len(q_cmd)):
        out[k] = data.qpos[:n]
        data.ctrl[:n] = q_cmd[k]
        for _ in range(substeps):
            mujoco.mj_step(model, data)
    return out


def gap_metrics(real: np.ndarray, sim: np.ndarray, max_lag: int = 15) -> list[dict]:
    """Ex 1: for each column: the RMSE of real - sim; the lag (samples, 0 ... max_lag) that makes the shifted
    difference real[k + lag] - sim[k] most constant; the offset (the mean of that difference: the sag); and the RMSE
    that remains after the shift and the offset.
    """
    real, sim = np.atleast_2d(real.T).T, np.atleast_2d(sim.T).T
    out = []
    for j in range(real.shape[1]):
        r, s = real[:, j], sim[:, j]
        best = None
        for lag in range(max_lag + 1):
            diff = r[lag:] - s[:len(s) - lag]
            spread = float(np.mean((diff - diff.mean()) ** 2))
            if best is None or spread < best[0] - 1e-15:
                best = (spread, lag, float(diff.mean()))
        out.append({"rmse": float(np.sqrt(np.mean((r - s) ** 2))), "lag": best[1], "offset": best[2],
                    "rmse_aligned": float(np.sqrt(best[0]))})
    return out


# ---------------------------------------------------------------- Ex 2: fit the smooth part
def fit_fopdt(segments, delay: int) -> dict:
    """Ex 2: fit q[k+1] - q[k] = alpha * (u[k - delay] + offset - q[k]) by linear least squares.

    segments  list of (u, q) arrays of one joint (several motions; no step crosses from one motion to the next)
    Unknowns  alpha and c = alpha * offset. Normal equations, solved with numpy.linalg.solve.
    Returns {"alpha", "offset", "delay", "cond" (condition number of the regressor matrix), "residual_rms"}.
    Before the first command the delayed command is the first one.
    """
    rows, rhs = [], []
    for u, q in segments:
        u, q = np.asarray(u, dtype=float), np.asarray(q, dtype=float)
        ud = np.concatenate([np.full(delay, u[0]), u[:len(u) - delay]]) if delay else u
        rows.append(np.column_stack([ud[:-1] - q[:-1], np.ones(len(q) - 1)]))
        rhs.append(q[1:] - q[:-1])
    a, b = np.vstack(rows), np.concatenate(rhs)
    alpha, c = np.linalg.solve(a.T @ a, a.T @ b)
    s = np.linalg.svd(a, compute_uv=False)
    return {"alpha": float(alpha), "offset": float(c / alpha), "delay": int(delay),
            "cond": float(s[0] / s[-1]), "residual_rms": float(np.sqrt(np.mean((b - a @ [alpha, c]) ** 2)))}


def simulate_fopdt(u: np.ndarray, q0: float, alpha: float, offset: float, delay: int) -> np.ndarray:
    """Ex 2: run the fitted model from q0: q[k+1] = q[k] + alpha * (u[k - delay] + offset - q[k])."""
    u = np.asarray(u, dtype=float)
    ud = np.concatenate([np.full(delay, u[0]), u[:len(u) - delay]]) if delay else u
    q = np.empty(len(u))
    q[0] = q0
    for k in range(len(u) - 1):
        q[k + 1] = q[k] + alpha * (ud[k] + offset - q[k])
    return q


# ---------------------------------------------------------------- Ex 3: model the structure
def best_delay(segments, delays) -> tuple[int, float, dict]:
    """Ex 3: fit the model for each candidate dead time, run it, keep the delay with the smallest position RMSE.

    Returns (delay, rmse, the fit of that delay). The search compares simulated positions (output error), not the
    one-step residual of the fit.
    """
    best = None
    for d in delays:
        fit = fit_fopdt(segments, d)
        if not (0.0 < fit["alpha"] < 2.0):            # an unstable or reversed model cannot be the answer
            continue
        errors = [simulate_fopdt(u, q[0], fit["alpha"], fit["offset"], d) - q for u, q in segments]
        rmse = float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))
        if best is None or rmse < best[1]:
            best = (int(d), rmse, fit)
    return best


def backlash(x: np.ndarray, width: float, y0: float) -> np.ndarray:
    """Ex 3: the play operator. The output y follows the input x only when x pulls it more than width / 2 away;
    inside the play the output stays.
    """
    x = np.asarray(x, dtype=float)
    y = np.empty(len(x))
    y[0] = y0
    half = 0.5 * width
    for k in range(1, len(x)):
        y[k] = min(max(y[k - 1], x[k] - half), x[k] + half)
    return y


def fit_backlash(pairs, widths) -> tuple[float, float]:
    """Ex 3: the width (of `widths`) whose play operator brings the inputs closest to the measured outputs.

    pairs  list of (x, y): model output without backlash and measured position of one joint.
    Returns (width, rmse).
    """
    best = None
    for w in widths:
        errors = [backlash(x, w, y[0]) - y for x, y in pairs]
        rmse = float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))
        if best is None or rmse < best[1]:
            best = (float(w), rmse)
    return best


# ---------------------------------------------------------------- Extension: calibration
def ticks_to_rad(ticks, range_min: int, range_max: int) -> np.ndarray:
    """Extension: encoder ticks to radians, zero in the middle of the calibrated range, 4096 ticks for one turn."""
    mid = 0.5 * (range_min + range_max)
    return (np.asarray(ticks, dtype=float) - mid) * (2.0 * math.pi / 4096.0)


def z_scores(ranges: dict, stats: dict) -> dict:
    """Extension: (range - mean) / std of each joint against the statistics of a set of calibrations."""
    return {j: (ranges[j] - stats[j]["mean"]) / stats[j]["std"] for j in ranges}


def wrap_margin(range_ticks: float) -> float:
    """Extension: how far the zero of a joint may move before its range crosses the 0 / 4095 seam of the encoder:
    the unused part of one turn, shared by both ends."""
    return 0.5 * (4096.0 - range_ticks)
