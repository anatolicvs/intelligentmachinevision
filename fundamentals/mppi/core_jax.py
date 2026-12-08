"""Stage 6: the same cycle in JAX, with `vmap` over the K rollouts.

NumPy handles the K rollouts as one array for each time step. JAX takes a different way:
the code below describes ONE rollout (`rollout_one`). `jax.vmap` turns it into a function
for K rollouts, and `jax.jit` compiles the whole cycle for the CPU, the GPU or the TPU.
The model and the cost are the functions of `car.py`, called with `jax.numpy`.

JAX computes with 32-bit numbers unless you enable 64 bits. The tests enable 64 bits and
then get the NumPy result. With 32 bits the plan differs in about the sixth digit.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .car import NO_MASK, NO_OBSTACLES, bicycle_step, limit_inputs, total_cost
from .core import MppiPlan, smoothing_matrix


def rollout_one(car, x0, tries, u_last):
    """ONE rollout: drives the inputs (T, 2). Returns the states (T+1, 4) and the limited inputs (T, 2)."""

    def one_step(carry, tried):
        state, previous = carry
        applied = limit_inputs(jnp, tried, previous, car)
        state = bicycle_step(jnp, state, applied, car)
        return (state, applied), (state, applied)

    _, (states, applied) = lax.scan(one_step, (x0, u_last), tries)
    return jnp.concatenate((x0[None], states)), applied


def make_cycle(car, config, keep=0):
    """Builds the compiled cycle for one car and one configuration.

    Returns (cycle, cycle_with_noise). The first one draws its own noise from a JAX key.
    `keep` is the number of rollouts that the cycle hands back for drawing.
    """
    horizon, samples = config.horizon, config.samples
    sigma = np.asarray(config.sigma, dtype=float)
    around_plan = int(np.ceil((1.0 - config.exploration) * samples))
    smooth = smoothing_matrix(horizon, config.smooth_window)
    kept = np.linspace(0, samples - 1, keep).astype(int) if keep else np.zeros(0, dtype=int)
    gamma, temperature = config.gamma, config.temperature

    def cycle_with_noise(nominal, x0, noise, ref, u_last, obstacles, mask):
        # Stage 1: the K input sequences to try.
        from_plan = (jnp.arange(samples) < around_plan)[:, None, None]
        tries = jnp.where(from_plan, nominal[None] + noise, noise)
        # Stage 2 and 3: vmap runs `rollout_one` and the cost for each of the K samples.
        states, applied = jax.vmap(lambda v: rollout_one(car, x0, v, u_last))(tries)
        costs = jax.vmap(lambda s, a: total_cost(jnp, car, s, a, ref, u_last, obstacles, mask))(states, applied)
        costs = costs + gamma * jnp.einsum("tm,m,ktm->k", nominal, jnp.asarray(1.0 / sigma**2), tries)
        # Stage 4: the weights.
        weights = jnp.exp(-(costs - costs.min()) / temperature)
        weights = weights / weights.sum()
        # Stage 5: the update, the smoothing, and the plan driven once by the model.
        raw = nominal + jnp.asarray(smooth) @ jnp.einsum("k,ktm->tm", weights, noise)
        plan_states, plan_applied = rollout_one(car, x0, raw, u_last)
        plan_cost = total_cost(jnp, car, plan_states, plan_applied, ref, u_last, obstacles, mask)
        base = plan_applied if config.feasible_plan else raw
        return {
            "nominal": jnp.concatenate((base[1:], base[-1:])), "inputs": plan_applied, "states": plan_states,
            "cost": plan_cost, "raw": raw, "costs": costs, "weights": weights,
            "kept_states": states[kept], "kept_weights": weights[kept], "kept_costs": costs[kept],
        }

    def cycle(nominal, x0, key, ref, u_last, obstacles, mask):
        noise = jax.random.normal(key, (samples, horizon, sigma.size), dtype=nominal.dtype) * jnp.asarray(sigma)
        return cycle_with_noise(nominal, x0, noise.astype(nominal.dtype), ref, u_last, obstacles, mask)

    return jax.jit(cycle), jax.jit(cycle_with_noise)


class JaxCarMppi:
    """The car controller on JAX. It has the interface of `core.Mppi` with the car functions."""

    def __init__(self, car, config, seed=0, keep=0):
        self.car, self.config, self.keep = car, config, keep
        self._cycle, self._cycle_with_noise = make_cycle(car, config, keep)
        self.reset(seed)

    def reset(self, seed=0):
        self.key = jax.random.PRNGKey(seed)
        self.nominal = jnp.zeros((self.config.horizon, len(self.config.sigma)))

    def plan(self, x0, ref, u_last, obstacles=NO_OBSTACLES, mask=NO_MASK, noise=None, keep_samples=False):
        """Runs one cycle. With `keep_samples` the plan carries the `keep` rollouts for drawing."""
        t0 = time.perf_counter()
        kind = self.nominal.dtype
        args = [jnp.asarray(a, dtype=kind) for a in (x0, ref, u_last, obstacles, mask)]
        if noise is None:
            self.key, key = jax.random.split(self.key)
            out = self._cycle(self.nominal, args[0], key, *args[1:])
        else:
            out = self._cycle_with_noise(self.nominal, args[0], jnp.asarray(noise, dtype=kind), *args[1:])
        self.nominal = out["nominal"]
        inputs = np.asarray(out["inputs"])  # this line waits until the device has finished
        elapsed = time.perf_counter() - t0
        # The costs and the weights stay on the device. `np.asarray` fetches them when you need them.
        plan = MppiPlan(inputs=inputs, states=np.asarray(out["states"]), cost=float(out["cost"]),
                        raw_inputs=np.asarray(out["raw"]), costs=out["costs"], weights=out["weights"],
                        solve_time=elapsed)
        if keep_samples:
            if self.keep:
                plan.sample_states = np.asarray(out["kept_states"])
                plan.sample_weights = np.asarray(out["kept_weights"])
                plan.sample_costs = np.asarray(out["kept_costs"])
            else:
                raise ValueError("build the controller with keep > 0 to get rollouts for drawing")
        return plan


def device():
    """The device that JAX uses, as text: for example "cpu", "gpu (NVIDIA A100)" or "tpu"."""
    first = jax.devices()[0]
    kind = getattr(first, "device_kind", "")
    return f"{first.platform} ({kind})" if kind and kind != first.platform else first.platform
