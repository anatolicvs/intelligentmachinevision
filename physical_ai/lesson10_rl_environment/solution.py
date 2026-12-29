"""Lesson 10, an RL environment is a fixed order of small terms: our solution (ours).

The same functions as exercise.py. NumPy only. Read README.md of this folder for the tasks.
Check (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --solution --lesson 10
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------- Ex 1: one control step in a fixed order


def env_step(env, actions):
    """Ex 1: one control step of a manager-based RL environment (helpers.ToyEnv).

    Order (Isaac Lab 3.0.0, ManagerBasedRLEnv.step):
      1. process the raw action once                       env.process_action(actions)
      2. decimation times: apply the action, step physics  env.apply_action(); env.physics_step_once()
      3. count the step                                     env.count_step()
      4. endings: terminated and time-outs                  env.compute_endings()
      5. rewards of the state after the physics            env.compute_rewards(env.step_dt)
      6. reset the environments that ended                  env.reset_idx(ids)
      7. observations, after the reset                      env.observe()
    Returns (obs, reward, terminated, truncated, extras). terminated and truncated are copies taken before the reset.
    """
    env.process_action(actions)
    for _ in range(env.decimation):
        env.apply_action()
        env.physics_step_once()
    env.count_step()
    reset_buf = env.compute_endings()
    terminated, truncated = env.terminated.copy(), env.time_outs.copy()
    reward = env.compute_rewards(env.step_dt).copy()
    ids = np.nonzero(reset_buf)[0]
    if ids.size:
        env.reset_idx(ids)
    obs = env.observe()
    return obs, reward, terminated, truncated, env.extras


# ---------------------------------------------------------------- Ex 2: the reward ledger


def ledger(raw: dict, weights: dict, step_dt: float) -> dict:
    """Ex 2: the contribution of each term to the episode return: sum over steps of weight * raw value * step_dt.

    raw      {term: array of raw values, one per control step of one episode}
    weights  {term: weight}; a term without a weight contributes 0
    Returns {term: contribution, ..., "total": the episode return}.
    """
    out = {}
    for term, values in raw.items():
        out[term] = float(weights.get(term, 0.0) * np.sum(np.asarray(values, dtype=np.float64)) * step_dt)
    out["total"] = float(sum(out.values()))
    return out


def logged_rates(contributions: dict, max_episode_s: float) -> dict:
    """Ex 2: the per-term values of an Isaac Lab training log: each episodic sum divided by the maximum episode
    length in seconds (not by the length of this episode). The key "total" is left out."""
    return {term: value / max_episode_s for term, value in contributions.items() if term != "total"}


def return_from_rates(rates: dict, max_episode_s: float) -> float:
    """Ex 2: the episode return that a log implies: the sum of the logged rates times the maximum episode length."""
    return float(sum(rates.values()) * max_episode_s)


def break_even_weight(raw_a: dict, raw_b: dict, weights: dict, term: str, step_dt: float) -> float:
    """Ex 2: the weight of `term` at which behavior b earns the same return as behavior a.

    The return is linear in each weight: R(w) = R_rest + w * S, with S the summed raw value of the term times step_dt.
    Returns inf if the term pays both behaviors the same amount per unit of weight.
    """
    rest = {k: v for k, v in weights.items() if k != term}
    ra, rb = ledger(raw_a, rest, step_dt)["total"], ledger(raw_b, rest, step_dt)["total"]
    sa = float(np.sum(raw_a.get(term, 0.0)) * step_dt)
    sb = float(np.sum(raw_b.get(term, 0.0)) * step_dt)
    if math.isclose(sa, sb, rel_tol=0.0, abs_tol=1e-15):
        return math.inf
    return (ra - rb) / (sb - sa)


# ---------------------------------------------------------------- Ex 3: time-outs and the advantage


def advantages(rewards, values, terminated, truncated, last_values, gamma: float, lam: float,
               timeout_mode: str = "final", final_values=None):
    """Ex 3: generalized advantage estimates and return targets of one rollout, with a rule for time-outs.

    rewards, values, terminated, truncated   arrays (T, ...) of one rollout; values[t] = V(s_t) before step t
    last_values                              V of the observation after the last step, shape (...)
    timeout_mode   how a time-out ends the recursion:
        "terminal"  as a task ending: no future value
        "final"     add gamma * final_values[t] (the value of the true last observation) to the reward at each
                    step that is truncated and not terminated
        "pre_step"  as rsl_rl 5.5.1: add gamma * values[t] (the value before the step) to the reward at each
                    truncated step, even if the step is also terminated
    An episode boundary (terminated or truncated) always stops the recursion.
    Returns (advantages, returns) with the shape of rewards; returns = advantages + values.
    """
    r = np.asarray(rewards, dtype=np.float64).copy()
    v = np.asarray(values, dtype=np.float64)
    term = np.asarray(terminated, dtype=bool)
    trunc = np.asarray(truncated, dtype=bool)
    done = term | trunc
    if timeout_mode == "pre_step":
        r = r + gamma * v * trunc
    elif timeout_mode == "final":
        if final_values is None:
            raise ValueError("timeout_mode 'final' needs final_values")
        r = r + gamma * np.asarray(final_values, dtype=np.float64) * (trunc & ~term)
    elif timeout_mode != "terminal":
        raise ValueError(f"unknown timeout_mode {timeout_mode!r}")
    adv = np.zeros_like(r)
    gae = np.zeros_like(np.asarray(last_values, dtype=np.float64) + 0.0 * r[0])
    nxt = np.asarray(last_values, dtype=np.float64) + 0.0 * r[0]
    for t in range(r.shape[0] - 1, -1, -1):
        keep = 1.0 - done[t]
        delta = r[t] + gamma * nxt * keep - v[t]
        gae = delta + gamma * lam * keep * gae
        adv[t] = gae
        nxt = v[t]
    return adv, adv + v


# ---------------------------------------------------------------- Extension: two facts of a training run


def episode_steps(episode_s: float, physics_dt: float, decimation: int) -> int:
    """Extension: control steps of one episode: ceil(episode_s / (physics_dt * decimation))."""
    return int(math.ceil(round(episode_s / (physics_dt * decimation), 9)))


def checkpoint_names(iterations: int, interval: int, start: int = 0) -> list:
    """Extension: the checkpoint files that an rsl_rl run of `iterations` iterations writes, in order.

    It saves model_<it>.pt at every iteration it with it % interval == 0, and model_<last>.pt after the last one.
    """
    its = [it for it in range(start, start + iterations) if it % interval == 0]
    its.append(start + iterations - 1)
    return [f"model_{it}.pt" for it in sorted(set(its))]
