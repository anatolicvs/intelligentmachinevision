"""The MPPI controller of the car: the cycle of `core.py` with the model and the cost of `car.py`.

It has two engines with one interface. "numpy" runs `core.Mppi`. "jax" runs `core_jax.JaxCarMppi`.
"""

from dataclasses import replace

import numpy as np

from .car import CarProblem, numpy_functions, pack_obstacles
from .core import Mppi, MppiConfig

# The numbers that experiment E3 varies (experiments.py). The horizon is the horizon of the MPC lesson: 25 steps of 0.2 s.
CAR_CONFIG = MppiConfig(horizon=25, samples=1000, temperature=10.0, sigma=(0.3, 0.1), alpha=1.0,
                        exploration=0.0, smooth_window=3, feasible_plan=True)


class CarMppi:
    """Path-tracking MPPI for the kinematic bicycle."""

    def __init__(self, car=None, config=None, backend="numpy", seed=0, slots=1, keep=0, **changes):
        """`changes` replaces single numbers of the configuration: CarMppi(samples=300)."""
        self.car = car or CarProblem()
        self.config = replace(config or CAR_CONFIG, **changes)
        self.backend, self.seed, self.slots = backend, seed, slots
        self.dt, self.horizon = self.car.dt, self.config.horizon
        if backend == "numpy":
            self.engine = Mppi(self.config, *numpy_functions(self.car), seed=seed)
        elif backend == "jax":
            from .core_jax import JaxCarMppi

            self.engine = JaxCarMppi(self.car, self.config, seed=seed, keep=keep)
        else:
            raise ValueError(f"unknown backend: {backend}")
        self.last_input = np.zeros(2)

    def reset(self, seed=None):
        """Forgets the plan and the last input. The same seed gives the same run again."""
        self.engine.reset(self.seed if seed is None else seed)
        self.last_input = np.zeros(2)

    def plan(self, state, ref, obstacles=None, keep_samples=False, noise=None, commit=True):
        """Runs one cycle and returns an `MppiPlan`. The car gets `plan.inputs[0]`.

        state      measured state [x, y, v, heading]
        ref        reference (4, T+1), rows x, y, v, heading, in the world frame
        obstacles  list of (x, y, radius, vx, vy) that the sensor sees, or None
        commit     False: the controller does not remember this plan (for experiments)
        """
        table, mask = pack_obstacles(obstacles, self.slots)
        before = self.engine.nominal
        plan = self.engine.plan(state, noise=noise, keep_samples=keep_samples, ref=np.asarray(ref, dtype=float),
                                u_last=self.last_input, obstacles=table, mask=mask)
        if commit:
            self.last_input = np.array(plan.inputs[0], dtype=float)
        else:
            self.engine.nominal = before
        return plan
