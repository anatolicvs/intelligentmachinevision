"""Stages 1 to 5: one MPPI cycle in NumPy.

    1. sample    draw K noise sequences and add them to the last plan
    2. roll out  let the model drive each of the K input sequences
    3. cost      give each rollout one number
    4. weights   turn the K costs into K weights that sum to 1
    5. update    move the plan by the weighted mean of the noise, smooth it, shift it

Each stage is one function. `Mppi.plan` calls them in this order. The functions take the
model and the cost as arguments, so the same code drives a pendulum or a car.
Source: Williams et al., arXiv 1707.02342, Algorithm 1 (the loop) and Algorithm 2 (the weights).
"""

import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MppiConfig:
    """The numbers of the algorithm. The names in brackets are the symbols of the paper."""

    horizon: int = 25  # [T] steps of one plan
    samples: int = 1000  # [K] rollouts for each cycle
    temperature: float = 1.0  # [lambda] small: trust the best rollouts; large: average all rollouts
    sigma: tuple = (1.0,)  # standard deviation of the noise, one number for each input
    alpha: float = 1.0  # 1: the input cost of the base distribution is off; 0: it has its full weight
    exploration: float = 0.0  # share of the rollouts that start from zero input, not from the last plan
    smooth_window: int = 1  # steps of the moving average over the update; 1 means no smoothing
    feasible_plan: bool = False  # True: store the limited inputs of the plan, not the raw ones

    @property
    def gamma(self):
        """[gamma] weight of the input cost: lambda * (1 - alpha). Paper, section III-D-2."""
        return self.temperature * (1.0 - self.alpha)


@dataclass
class MppiPlan:
    """The result of one cycle."""

    inputs: np.ndarray  # (T, m) the plan: the inputs that the model applies after the limits
    states: np.ndarray  # (T+1, n) the states of the plan
    cost: float  # the cost of the plan, without the input cost of the base distribution
    raw_inputs: np.ndarray  # (T, m) the plan before the limits of the model
    costs: np.ndarray  # (K,) cost of each rollout
    weights: np.ndarray  # (K,) weight of each rollout, sum 1
    solve_time: float  # s, wall time of the cycle
    # For drawing, only with keep_samples: some rollouts (S, T+1, n), their weights and their costs.
    sample_states: np.ndarray = None
    sample_weights: np.ndarray = None
    sample_costs: np.ndarray = None


# ------------------------------------------------------------------ stage 1: sample


def sample_noise(rng, samples, horizon, sigma):
    """K noise sequences (K, T, m). Each entry is a normal number with mean 0."""
    sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
    return rng.standard_normal((samples, horizon, sigma.size)) * sigma


def perturb(plan, noise, exploration=0.0):
    """The K input sequences to try (K, T, m): plan + noise.

    The last `exploration` share of the samples gets the noise alone. These samples start
    from zero input. They let the controller leave a plan that became useless.
    """
    samples = noise.shape[0]
    count = int(np.ceil((1.0 - exploration) * samples))  # samples around the plan
    tries = plan[None, :, :] + noise
    tries[count:] = noise[count:]
    return tries


# ------------------------------------------------------------------ stage 4: weights


def information_weights(costs, temperature):
    """Weight of each rollout: exp(-(cost - lowest cost) / temperature), scaled to sum 1.

    The lowest cost is taken off first. So the best rollout has exp(0) = 1, and the
    sum is never 0, for each size of the costs. Paper, Algorithm 2.
    """
    costs = np.asarray(costs, dtype=float)
    weights = np.exp(-(costs - costs.min()) / temperature)
    return weights / weights.sum()


def effective_samples(weights):
    """How many rollouts carry the update: 1 / sum(w^2). K for equal weights, 1 for one winner."""
    return float(1.0 / np.sum(np.asarray(weights) ** 2))


def base_input_cost(plan, tries, sigma, gamma):
    """The input cost of the base distribution for each sample: gamma * sum_t u_t' Sigma^-1 v_t.

    `plan` is u (T, m), `tries` is v (K, T, m). Sigma is the diagonal matrix of sigma^2.
    Paper, Algorithm 1, the line `S_k += c(x) + gamma u' Sigma^-1 v`.
    """
    if gamma == 0.0:
        return np.zeros(tries.shape[0])
    inverse = 1.0 / np.atleast_1d(np.asarray(sigma, dtype=float)) ** 2
    return gamma * np.einsum("tm,m,ktm->k", plan, inverse, tries)


# ------------------------------------------------------------------ stage 5: update


def moving_average(values, window):
    """Mean over `window` neighbors along the time axis 0. Near the ends it uses the entries that exist.

    Entry t is the mean of the entries t - window // 2 to t + (window - 1) // 2.
    """
    values = np.asarray(values, dtype=float)
    if window <= 1:
        return values.copy()
    steps = values.shape[0]
    back, ahead = window // 2, (window - 1) // 2
    total = np.concatenate((np.zeros((1,) + values.shape[1:]), np.cumsum(values, axis=0)))
    first = np.maximum(np.arange(steps) - back, 0)
    last = np.minimum(np.arange(steps) + ahead + 1, steps)
    count = (last - first).reshape((steps,) + (1,) * (values.ndim - 1))
    return (total[last] - total[first]) / count


def weighted_update(plan, noise, weights, smooth_window=1):
    """The new plan (T, m): plan + smoothed weighted mean of the noise. Paper, Algorithm 1."""
    step = np.einsum("k,ktm->tm", weights, noise)
    return plan + moving_average(step, smooth_window)


def shift(plan):
    """The start of the next cycle: drop the first input, repeat the last one."""
    return np.concatenate((plan[1:], plan[-1:]))


# ------------------------------------------------------------------ the cycle


class Mppi:
    """One controller. It keeps the plan between the cycles.

    rollout(x0, tries, **context) -> (states (K, T+1, n), applied (K, T, m))
        drives the model with K input sequences. `applied` holds the inputs after the limits.
    cost(states, applied, **context) -> (K,)
        gives each rollout one number. Lower is better.
    `context` is whatever both functions need in this cycle: a reference, an obstacle.
    """

    def __init__(self, config, rollout, cost, seed=0):
        self.config = config
        self.rollout = rollout
        self.cost = cost
        self.inputs = len(config.sigma)
        self.reset(seed)

    def reset(self, seed=0):
        """Forgets the plan and starts the random numbers again."""
        self.rng = np.random.default_rng(seed)
        self.nominal = np.zeros((self.config.horizon, self.inputs))

    def plan(self, x0, noise=None, keep_samples=False, **context):
        """Runs one cycle from the measured state `x0`. Returns an `MppiPlan`.

        Give `noise` (K, T, m) to use your own random numbers. The tests do this.
        """
        t0 = time.perf_counter()
        cfg = self.config
        x0 = np.asarray(x0, dtype=float)
        if noise is None:
            noise = sample_noise(self.rng, cfg.samples, cfg.horizon, cfg.sigma)  # stage 1
        tries = perturb(self.nominal, noise, cfg.exploration)
        states, applied = self.rollout(x0, tries, **context)  # stage 2
        costs = self.cost(states, applied, **context)  # stage 3
        costs = costs + base_input_cost(self.nominal, tries, cfg.sigma, cfg.gamma)
        weights = information_weights(costs, cfg.temperature)  # stage 4
        raw = weighted_update(self.nominal, noise, weights, cfg.smooth_window)  # stage 5

        # The plan itself, driven once by the model: its states, its limited inputs, its cost.
        plan_states, plan_applied = self.rollout(x0, raw[None], **context)
        plan_cost = float(self.cost(plan_states, plan_applied, **context)[0])
        self.nominal = shift(plan_applied[0] if cfg.feasible_plan else raw)
        plan = MppiPlan(inputs=plan_applied[0], states=plan_states[0], cost=plan_cost, raw_inputs=raw,
                        costs=costs, weights=weights, solve_time=time.perf_counter() - t0)
        if keep_samples:
            plan.sample_states, plan.sample_weights, plan.sample_costs = states, weights, costs
        return plan


def smoothing_matrix(horizon, window):
    """The moving average as a matrix A (T, T): `A @ values` equals `moving_average(values, window)`.

    The JAX version uses this matrix, because its shape is known before the first cycle.
    """
    return moving_average(np.eye(horizon), window)
