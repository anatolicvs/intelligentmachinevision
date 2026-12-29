"""The three reward components of the SO-101 task (ours). NumPy only: both environments import it.

All three are binary and read the cube at the last step of the episode, as the deploy protocol of
vla/nemotron_vla/so101_sim.py judges success:
    r_lift  = 1 if the cube centre is above LIFT_HEIGHT (5 cm; the cube rests at 1.2 cm)
    r_side  = 1 if the goal nearest to the cube is the named goal
    r_place = 1 if the cube centre is within 5 cm of the named goal (the success of the deploy protocol)
The goals are 18 cm apart at a height of 15 cm. So r_place = 1 implies r_side = 1 and r_lift = 1, and the
possible vectors (lift, side, place) are (0,0,0), (0,1,0), (1,0,0), (1,1,0) and (1,1,1).
"""

from __future__ import annotations

import numpy as np

from . import pins


def components(outcome: dict) -> dict[str, float]:
    """outcome: so101_sim.Scene.outcome() -> {"lift", "side", "place"}."""
    return {"lift": float(outcome["cube"][2] > pins.LIFT_HEIGHT),
            "side": float(outcome["nearest"] == outcome["goal"]),
            "place": float(bool(outcome["success"]))}


def vector(outcome: dict) -> np.ndarray:
    c = components(outcome)
    return np.array([c[k] for k in pins.REWARD_NAMES], np.float64)
