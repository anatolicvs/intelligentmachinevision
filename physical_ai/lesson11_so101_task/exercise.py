"""Lesson 11, the SO-101 vial task as a contract: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 11
Read README.md of this folder first. The functions match solution.py one to one.
Use NumPy and the standard library only. Do not use scipy in fisher_p: the tests use scipy.stats.fisher_exact as
the oracle (lesson.toml, [forbid]).
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401

# ---------------------------------------------------------------- Ex 1: what an action means


def joint_targets(q_meas, q_default, action, scale, relative: bool):
    """Ex 1: the joint targets of one physics step from one action.

    relative  q_meas + scale * action      (the action term of LAB train-a-robot-arm/04)
    absolute  q_default + scale * action   (an action around fixed default joint positions)
    All arguments broadcast. Return a new float array.
    """
    raise NotImplementedError("lesson 11, Ex 1: joint_targets")


def drift_speed(bias, kv, damping, frictionloss):
    """Ex 1: the joint speed under zero action with relative targets, element-wise.

    The target follows the measured position, so the spring of the servo gives no torque. Gravity turns the joint
    until the damping torques (kv of the servo, damping of the joint) balance gravity minus the dry friction.
    bias is the torque that the joint must give to stay still (MuJoCo qfrc_bias at rest).
    The joint turns against the sign of bias. A joint with |bias| <= frictionloss does not turn.
    """
    raise NotImplementedError("lesson 11, Ex 1: drift_speed")


def sag(bias, kp):
    """Ex 1: the steady offset q - target under zero action with absolute targets, element-wise.

    The spring kp * (target - q) must hold the bias in the end.
    """
    raise NotImplementedError("lesson 11, Ex 1: sag")


# ---------------------------------------------------------------- Ex 2: what an observation means


def layout(terms):
    """Ex 2: the slice of each term in the concatenated observation vector.

    terms  [(name, size), ...] in order. Return {name: (start, stop)} in the same order.
    Raise ValueError if a name appears twice.
    """
    raise NotImplementedError("lesson 11, Ex 2: layout")


def concat(values, lay):
    """Ex 2: one observation vector (1-D float array) from {name: values} in the order of the layout.

    Raise ValueError if a block does not have the size of its slice.
    """
    raise NotImplementedError("lesson 11, Ex 2: concat")


def slice_back(vec, lay):
    """Ex 2: {name: values} from one observation vector, by the slices of the layout (copies, not views).

    Raise ValueError if the length of vec differs from the end of the last slice.
    """
    raise NotImplementedError("lesson 11, Ex 2: slice_back")


def privileged(lay, deployable):
    """Ex 2: the terms of a layout that are not in `deployable` (what the real robot can supply), in layout order."""
    raise NotImplementedError("lesson 11, Ex 2: privileged")


# ---------------------------------------------------------------- Ex 3: what success means, and its count


def progress(grasp_ok, lifted, inserted, seated, start=(False, False, False), hold: int = 10, grasp_steps: int = 2):
    """Ex 3: latched milestones, the milestone reward and the success flag of one episode.

    grasp_ok, lifted, inserted, seated   per-step booleans of the same length
    start      (grasp, lift, insert) milestones that the episode has at its first step (a reset into a later
               phase); they hold from step 0 on and pay nothing
    Rules, checked at each step t in this order:
      grasp    latches when grasp_ok has held for `grasp_steps` steps in a row (t included)
      lift     latches at the first step with lifted, once grasp has latched
      insert   latches at the first step with inserted, once lift has latched
      reward   raw milestone value of the step: 1 for a new grasp, 2 for a new lift, 4 for a new insert (summed)
      success  True only at the first step where seated has held for `hold` steps in a row; a False restarts the
               count, but latched milestones stay
    Return {"grasp", "lift", "insert", "success": bool arrays, "reward": float array,
            "success_step": the index of the success step or None}.
    """
    raise NotImplementedError("lesson 11, Ex 3: progress")


def jaw_flags(force_fixed, force_moving, threshold: float = 0.05):
    """Ex 3: contact flags of the two jaws, element-wise: force > threshold (N).

    Return {"fixed": ..., "moving": ..., "both": fixed and moving} as bool arrays.
    """
    raise NotImplementedError("lesson 11, Ex 3: jaw_flags")


def fisher_p(s1: int, n1: int, s2: int, n2: int) -> float:
    """Ex 3: two-sided p-value of Fisher's exact test for s1 of n1 against s2 of n2 successes.

    With the row and column sums fixed, the successes k of the first group follow a hypergeometric law:
        P(k) = C(n1, k) C(n2, s - k) / C(n1 + n2, s),  s = s1 + s2
    The p-value is the sum of P(k) over every k whose P(k) is not above P(s1) (allow a relative tolerance of 1e-7).
    Use logarithms (math.lgamma): C(2048, 2034) does not fit into a float. Do not use scipy.
    """
    raise NotImplementedError("lesson 11, Ex 3: fisher_p")


# ---------------------------------------------------------------- Extension: when a randomizer draws


def draw_physics(rng, n_envs: int, n_episodes: int, low: float, high: float, mode: str):
    """Extension: one physical value (for example the vial mass) for each episode of each environment.

    Returns an array (n_episodes, n_envs) of uniform draws in [low, high].
    mode "startup"  one draw per environment, kept for every episode (an event with mode "startup")
         "reset"    a new draw for every episode of every environment (an event with mode "reset")
    rng is a numpy Generator or a seed. Equal bounds give the same value everywhere.
    """
    raise NotImplementedError("lesson 11, extension: draw_physics")
