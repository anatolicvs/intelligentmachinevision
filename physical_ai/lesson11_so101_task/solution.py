"""Lesson 11, the SO-101 vial task as a contract: our solution (ours).

The same functions as exercise.py. NumPy and the standard library only. Read README.md of this folder.
Check (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --solution --lesson 11
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------- Ex 1: what an action means


def joint_targets(q_meas, q_default, action, scale, relative: bool):
    """Ex 1: the joint targets of one physics step from one action.

    relative  q_meas + scale * action      (the action term of LAB train-a-robot-arm/04)
    absolute  q_default + scale * action   (an action around fixed default joint positions)
    All arguments broadcast; the result is a new float array.
    """
    base = np.asarray(q_meas if relative else q_default, dtype=np.float64)
    return base + np.asarray(scale, dtype=np.float64) * np.asarray(action, dtype=np.float64)


def drift_speed(bias, kv, damping, frictionloss):
    """Ex 1: the joint speed under zero action with relative targets.

    The target follows the measured position, so the spring of the servo gives no torque. Gravity turns the joint
    until the damping of the servo (kv) and of the joint balance it, minus the dry friction:
        speed = -sign(bias) * max(|bias| - frictionloss, 0) / (kv + damping)
    bias is the torque the joint must give to stay still (MuJoCo qfrc_bias at rest). Element-wise.
    """
    b = np.asarray(bias, dtype=np.float64)
    excess = np.maximum(np.abs(b) - np.asarray(frictionloss, dtype=np.float64), 0.0)
    return -np.sign(b) * excess / (np.asarray(kv, dtype=np.float64) + np.asarray(damping, dtype=np.float64))


def sag(bias, kp):
    """Ex 1: the steady offset q - target under zero action with absolute targets: -bias / kp. Element-wise."""
    return -np.asarray(bias, dtype=np.float64) / np.asarray(kp, dtype=np.float64)


# ---------------------------------------------------------------- Ex 2: what an observation means


def layout(terms):
    """Ex 2: the slice of each term in the concatenated observation vector.

    terms  [(name, size), ...] in order. Returns {name: (start, stop)} in the same order.
    """
    out, start = {}, 0
    for name, size in terms:
        if name in out:
            raise ValueError(f"term {name!r} appears twice")
        out[name] = (start, start + int(size))
        start += int(size)
    return out


def concat(values, lay):
    """Ex 2: one observation vector from {name: values} in the order of the layout. Each block must have its size."""
    parts = []
    for name, (start, stop) in lay.items():
        v = np.asarray(values[name], dtype=np.float64).reshape(-1)
        if v.size != stop - start:
            raise ValueError(f"term {name!r} has {v.size} values, the layout needs {stop - start}")
        parts.append(v)
    return np.concatenate(parts) if parts else np.zeros(0)


def slice_back(vec, lay):
    """Ex 2: {name: values} from one observation vector, by the slices of the layout."""
    v = np.asarray(vec, dtype=np.float64)
    if v.shape[-1] != max((stop for _, stop in lay.values()), default=0):
        raise ValueError("the vector length differs from the layout")
    return {name: v[..., start:stop].copy() for name, (start, stop) in lay.items()}


def privileged(lay, deployable):
    """Ex 2: the terms of a layout that the real robot cannot supply, in layout order."""
    return [name for name in lay if name not in set(deployable)]


# ---------------------------------------------------------------- Ex 3: what success means, and its count


def progress(grasp_ok, lifted, inserted, seated, start=(False, False, False), hold: int = 10, grasp_steps: int = 2):
    """Ex 3: latched milestones, the milestone reward and the success flag of one episode.

    grasp_ok, lifted, inserted, seated   per-step booleans of the same length
    start      (grasp, lift, insert) milestones that the episode already has at its first step (a reset into a
               later phase); they latch at once and pay nothing
    Rules:
      grasp    latches when grasp_ok holds for `grasp_steps` steps in a row
      lift     latches at the first step with lifted, once grasp has latched
      insert   latches at the first step with inserted, once lift has latched
      success  True at the step where seated has held for `hold` steps in a row; a break restarts the count
      reward   raw milestone value of the step: 1 for a new grasp, 2 for a new lift, 4 for a new insert
    Returns {"grasp", "lift", "insert", "success": bool arrays, "reward": float array, "success_step": int or None}.
    """
    n = len(grasp_ok)
    g, li, ins = (bool(x) for x in start)
    out = {k: np.zeros(n, dtype=bool) for k in ("grasp", "lift", "insert", "success")}
    out["reward"] = np.zeros(n)
    run_grasp = run_seated = 0
    success_step = None
    for t in range(n):
        raw = 0.0
        run_grasp = run_grasp + 1 if grasp_ok[t] else 0
        if not g and run_grasp >= grasp_steps:
            g, raw = True, raw + 1.0
        if g and not li and lifted[t]:
            li, raw = True, raw + 2.0
        if li and not ins and inserted[t]:
            ins, raw = True, raw + 4.0
        run_seated = run_seated + 1 if seated[t] else 0
        out["grasp"][t], out["lift"][t], out["insert"][t] = g, li, ins
        out["reward"][t] = raw
        if run_seated >= hold and success_step is None:
            out["success"][t] = True
            success_step = t
    out["success_step"] = success_step
    return out


def jaw_flags(force_fixed, force_moving, threshold: float = 0.05):
    """Ex 3: contact flags of the two jaws (force above the threshold, in N) and the flag "both"."""
    f = np.asarray(force_fixed, dtype=np.float64) > threshold
    m = np.asarray(force_moving, dtype=np.float64) > threshold
    return {"fixed": f, "moving": m, "both": f & m}


def fisher_p(s1: int, n1: int, s2: int, n2: int) -> float:
    """Ex 3: two-sided p-value of Fisher's exact test for s1 of n1 against s2 of n2 successes.

    With the margins fixed, the successes of the first group follow a hypergeometric law. The p-value sums the
    probabilities of all tables that are not more probable than the observed one (relative tolerance 1e-7).
    """
    total_s, total_n = s1 + s2, n1 + n2
    lo, hi = max(0, total_s - n2), min(n1, total_s)

    def logp(k):
        return (math.lgamma(n1 + 1) - math.lgamma(k + 1) - math.lgamma(n1 - k + 1)
                + math.lgamma(n2 + 1) - math.lgamma(total_s - k + 1) - math.lgamma(n2 - total_s + k + 1)
                - (math.lgamma(total_n + 1) - math.lgamma(total_s + 1) - math.lgamma(total_n - total_s + 1)))

    observed = logp(s1)
    p = sum(math.exp(logp(k)) for k in range(lo, hi + 1) if logp(k) <= observed + math.log1p(1e-7))
    return min(1.0, p)


# ---------------------------------------------------------------- Extension: when a randomizer draws


def draw_physics(rng, n_envs: int, n_episodes: int, low: float, high: float, mode: str):
    """Extension: one physical value (for example the vial mass) for each episode of each environment.

    Returns an array (n_episodes, n_envs) of uniform draws in [low, high].
    mode "startup"  one draw per environment, kept for every episode (an event with mode "startup")
         "reset"    a new draw for every episode of every environment (an event with mode "reset")
    rng is a numpy Generator or a seed. Equal bounds give the same value everywhere.
    """
    rng = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
    if mode == "startup":
        once = rng.uniform(low, high, size=n_envs)
        return np.tile(once, (n_episodes, 1))
    if mode == "reset":
        return rng.uniform(low, high, size=(n_episodes, n_envs))
    raise ValueError(f"unknown mode {mode!r}")
