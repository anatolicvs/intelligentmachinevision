"""Lesson 10, an RL environment is a fixed order of small terms: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 10
Read README.md of this folder first. The functions match solution.py one to one.
Use NumPy only. helpers.py holds the cart-pole, the managers (helpers.ToyEnv) and the scripted rewards.
Do not import reinforcement_learning/ or rsl_rl in Ex 3: the tests use them as the oracles (lesson.toml, [forbid]).
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401

# ---------------------------------------------------------------- Ex 1: one control step in a fixed order


def env_step(env, actions):
    """Ex 1: one control step of a manager-based RL environment (helpers.ToyEnv).

    Call the manager methods of `env` in the order of Isaac Lab's ManagerBasedRLEnv.step:
      env.process_action(actions)        once per control step
      env.apply_action()                 before each of the env.decimation physics steps
      env.physics_step_once()            one physics step of env.physics_dt
      env.count_step()                   adds 1 to each episode length
      env.compute_endings()              returns reset_buf; sets env.terminated and env.time_outs
      env.compute_rewards(env.step_dt)   returns the reward of each environment
      env.reset_idx(ids)                 only the environments that ended, only if there are any
      env.observe()                      returns the observation
    Return (obs, reward, terminated, truncated, extras): terminated and truncated are copies taken before the
    reset (a reset clears nothing of them, but keep the copies); extras is env.extras.
    Traps: a reward after the reset scores the new start state. An observation before the reset gives the policy
    the last state of the old episode as its next input.
    """
    raise NotImplementedError("lesson 10, Ex 1: env_step")


# ---------------------------------------------------------------- Ex 2: the reward ledger


def ledger(raw: dict, weights: dict, step_dt: float) -> dict:
    """Ex 2: the contribution of each term to the episode return: sum over steps of weight * raw value * step_dt.

    raw      {term: array of raw values, one per control step of one episode}
    weights  {term: weight}; a term without a weight contributes 0
    Return {term: contribution (float), ..., "total": the episode return}.
    """
    raise NotImplementedError("lesson 10, Ex 2: ledger")


def logged_rates(contributions: dict, max_episode_s: float) -> dict:
    """Ex 2: the per-term values that an Isaac Lab training log prints for the result of ledger():
    each contribution divided by the maximum episode length in seconds. Leave out the key "total"."""
    raise NotImplementedError("lesson 10, Ex 2: logged_rates")


def return_from_rates(rates: dict, max_episode_s: float) -> float:
    """Ex 2: the episode return that a log implies: the sum of the logged rates times the maximum episode length."""
    raise NotImplementedError("lesson 10, Ex 2: return_from_rates")


def break_even_weight(raw_a: dict, raw_b: dict, weights: dict, term: str, step_dt: float) -> float:
    """Ex 2: the weight of `term` at which behavior b earns the same return as behavior a.

    The return is linear in one weight: R(w) = R_rest + w * S, with S = (sum of the raw values of the term) * step_dt.
    Solve R_a(w) = R_b(w) for w. Return math.inf if S is the same for both behaviors.
    """
    raise NotImplementedError("lesson 10, Ex 2: break_even_weight")


# ---------------------------------------------------------------- Ex 3: time-outs and the advantage


def advantages(rewards, values, terminated, truncated, last_values, gamma: float, lam: float,
               timeout_mode: str = "final", final_values=None):
    """Ex 3: generalized advantage estimates and return targets of one rollout, with a rule for time-outs.

    rewards, values, terminated, truncated   arrays (T, ...) of one rollout; values[t] = V(s_t) before step t
    last_values                              V of the observation after the last step, shape (...)
    Recursion, backwards over t:
        delta_t = r_t + gamma * V_next * (1 - done_t) - V(s_t)
        A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1}
    with V_next = values[t + 1] (last_values after the last step) and done_t = terminated_t or truncated_t.
    timeout_mode, the rule for a time-out, applied to the rewards before the recursion:
        "terminal"  nothing: the time-out ends the episode like a task ending
        "final"     add gamma * final_values[t] to r_t where truncated and not terminated (the value of the true
                    last observation)
        "pre_step"  add gamma * values[t] to r_t where truncated, even if also terminated (the value before the
                    step, as rsl_rl 5.5.1)
    Return (advantages, returns), each with the shape of rewards; returns = advantages + values.
    """
    raise NotImplementedError("lesson 10, Ex 3: advantages")


# ---------------------------------------------------------------- Extension: two facts of a training run


def episode_steps(episode_s: float, physics_dt: float, decimation: int) -> int:
    """Extension: control steps of one episode: ceil(episode_s / (physics_dt * decimation)).

    Trap: 5.0 / (1/60) is 300.00000000000006 in floating point. Round before the ceiling.
    """
    raise NotImplementedError("lesson 10, extension: episode_steps")


def checkpoint_names(iterations: int, interval: int, start: int = 0) -> list:
    """Extension: the checkpoint files that an rsl_rl run writes, in order, without duplicates.

    It saves model_<it>.pt at each iteration it of range(start, start + iterations) with it % interval == 0, and
    model_<last iteration>.pt after the loop.
    """
    raise NotImplementedError("lesson 10, extension: checkpoint_names")
