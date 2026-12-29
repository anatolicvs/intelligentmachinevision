"""Measures of a reconstructed world, as the paper defines them for Table 2.

Paper: Gu et al., "Real2Worlds2Real", arXiv 2611.31098, appendix "Details of World Reconstruction Experiments".
The paper computes the stability in PyBullet. `settle_test` uses MuJoCo with the same rule.
This file holds no upstream code. The upstream release has no code for these measures.
"""

from __future__ import annotations

import mujoco
import numpy as np

POSITION_SCALE = 0.05        # m, in exp(-d / 0.05 m)
DEPTH_SCALE = 0.05           # m, in exp(-|dD| / 0.05 m)
PENETRATION_SCALE = 0.001    # m, in exp(-p / 0.001 m)
SETTLE_STEPS = 300           # steps of the stability test
SETTLE_RATE = 240            # steps per second: 300 steps are 1.25 s
MAX_SHIFT = 0.01             # m: a stable object moves less
MAX_TURN_DEG = 5.0           # degrees: a stable object turns less


def position_quality(distance):
    """1 for a perfect position, 0.37 for an error of 5 cm."""
    return float(np.exp(-abs(distance) / POSITION_SCALE))


def depth_quality(depth_error):
    return float(np.exp(-abs(depth_error) / DEPTH_SCALE))


def penetration_quality(depth):
    """1 for no penetration, 0.37 for a penetration of 1 mm."""
    return float(np.exp(-max(depth, 0.0) / PENETRATION_SCALE))


def completeness_quality(qualities, n_truth, n_false):
    """Q = sum(q_i) / (N_GT + N_FP): a missed object and an invented object each count as zero."""
    if len(qualities) > n_truth:
        raise ValueError("More matched objects than true objects")
    return float(np.sum(qualities) / (n_truth + n_false)) if n_truth + n_false else 0.0


def object_f1(n_matched, n_truth, n_false):
    """F1 of the object set: matched objects against missed and invented objects."""
    if n_matched == 0:
        return 0.0
    precision, recall = n_matched / (n_matched + n_false), n_matched / n_truth
    return float(2 * precision * recall / (precision + recall))


def settle_test(model: mujoco.MjModel, steps=SETTLE_STEPS, rate=SETTLE_RATE):
    """Let the world run and measure how far each free body moves and turns. Returns one row for each body."""
    model.opt.timestep = 1.0 / rate
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    start_pos = {j: data.xpos[model.jnt_bodyid[j]].copy() for j in free}
    start_quat = {j: data.xquat[model.jnt_bodyid[j]].copy() for j in free}
    mujoco.mj_step(model, data, steps)
    rows = []
    for j in free:
        body = model.jnt_bodyid[j]
        shift = float(np.linalg.norm(data.xpos[body] - start_pos[j]))
        cos_half = min(1.0, abs(float(np.dot(data.xquat[body], start_quat[j]))))
        turn = float(np.degrees(2.0 * np.arccos(cos_half)))
        rows.append({"body": model.body(body).name, "shift_m": shift, "turn_deg": turn,
                     "stable": bool(shift < MAX_SHIFT and turn < MAX_TURN_DEG)})
    return rows


def stability(rows):
    """The share of stable objects."""
    return float(np.mean([row["stable"] for row in rows])) if rows else 0.0
