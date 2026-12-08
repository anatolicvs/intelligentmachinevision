"""The car and its cost, written once for NumPy and for JAX.

The car is the kinematic bicycle of the lesson `fundamentals/iterative_mpc`:

    state   x = [x, y, v, theta]   position (m), speed (m/s), heading (rad)
    input   u = [a, delta]         acceleration (m/s^2), steering angle (rad)

The cost is the cost of that lesson too: the error in the frame of the path, the size of
the inputs and the change of the inputs. So both controllers minimize the same number.
The limits of the inputs are part of the model here, as the paper proposes (section III-D-3).

Each function takes the array module `xp` as its first argument: `numpy` or `jax.numpy`.
Each function accepts leading batch axes, so one call handles one rollout or K rollouts.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CarProblem:
    """The car, its limits and the weights of the cost.

    Defaults: `Vehicle` and `MpcConfig` of fundamentals/iterative_mpc (model.py, controller.py).
    """

    wheelbase: float = 0.2965  # m
    width: float = 0.16  # m
    dt: float = 0.2  # s, one step of the plan
    max_speed: float = 1.5  # m/s
    max_acc: float = 1.0  # m/s^2
    max_d_acc: float = 1.0  # m/s^3
    max_steer: float = 0.38  # rad
    max_d_steer: float = 0.52  # rad/s
    # Error weights in the order: along-track, cross-track, speed, heading.
    state_cost: tuple = (10.0, 50.0, 30.0, 30.0)
    final_state_cost: tuple = (10.0, 50.0, 30.0, 30.0)
    input_cost: tuple = (10.0, 10.0)
    input_rate_cost: tuple = (10.0, 10.0)
    safety_margin: float = 0.15  # m, extra distance to an obstacle and to the lane edge
    penalty: float = 1.0e4  # price for each meter inside the safety distance or outside the lane
    track_half_width: float = 0.80  # m from the path to the lane edge

    @property
    def clearance(self):
        """Smallest allowed distance from the car point to an obstacle edge, m."""
        return self.width / 2.0 + self.safety_margin

    @property
    def track_inner(self):
        """Largest allowed side distance of the car point from the path, m."""
        return max(self.track_half_width - self.clearance, 0.0) if self.track_half_width > 0.0 else 1000.0

    @classmethod
    def from_mpc(cls, vehicle, config):
        """Takes each number from the `Vehicle` and the `MpcConfig` of the iterative MPC lesson."""
        return cls(
            wheelbase=vehicle.wheelbase, width=vehicle.width, dt=config.dt, max_speed=vehicle.max_speed,
            max_acc=vehicle.max_acc, max_d_acc=vehicle.max_d_acc, max_steer=vehicle.max_steer,
            max_d_steer=vehicle.max_d_steer, state_cost=tuple(config.state_cost),
            final_state_cost=tuple(config.final_state_cost), input_cost=tuple(config.input_cost),
            input_rate_cost=tuple(config.input_rate_cost), safety_margin=config.safety_margin,
            penalty=config.slack_penalty, track_half_width=config.track_half_width,
        )


NO_OBSTACLES = np.zeros((1, 5))  # one row [x, y, radius, vx, vy] that the mask switches off
NO_MASK = np.zeros(1)


def pack_obstacles(obstacles, slots=1):
    """A fixed-size table for the cost: rows [x, y, radius, vx, vy] and a mask (1 = present).

    A fixed size lets JAX compile the cost one time. `obstacles` is a list of tuples or None.
    """
    table, mask = np.zeros((slots, 5)), np.zeros(slots)
    for i, obstacle in enumerate(list(obstacles or ())[:slots]):
        table[i], mask[i] = obstacle, 1.0
    return table, mask


# ------------------------------------------------------------------ the model


def limit_inputs(xp, tries, previous, car):
    """The clamp g(v) of the paper: the input that the car can follow.

    First the size limit, then the rate limit against the input of the step before.
    """
    step = xp.asarray([car.max_d_acc * car.dt, car.max_d_steer * car.dt])
    top = xp.asarray([car.max_acc, car.max_steer])
    limited = xp.clip(tries, -top, top)
    return xp.clip(limited, previous - step, previous + step)


def bicycle_step(xp, state, inputs, car):
    """One forward Euler step of the kinematic bicycle: x_next = x + dt * f(x, u)."""
    v, theta = state[..., 2], state[..., 3]
    a, delta = inputs[..., 0], inputs[..., 1]
    rate = xp.stack((v * xp.cos(theta), v * xp.sin(theta), a, v * xp.tan(delta) / car.wheelbase), axis=-1)
    return state + car.dt * rate


def rollout(car, x0, tries, u_last):
    """NumPy: drives K input sequences (K, T, 2) from the state x0.

    The loop runs over the T time steps. Each step handles all K rollouts as one array.
    Returns the states (K, T+1, 4) and the limited inputs (K, T, 2).
    """
    samples, horizon, _ = tries.shape
    states = np.empty((samples, horizon + 1, 4))
    applied = np.empty((samples, horizon, 2))
    state = np.broadcast_to(np.asarray(x0, dtype=float), (samples, 4))
    previous = np.broadcast_to(np.asarray(u_last, dtype=float), (samples, 2))
    states[:, 0] = state
    for t in range(horizon):
        previous = limit_inputs(np, tries[:, t], previous, car)
        state = bicycle_step(np, state, previous, car)
        applied[:, t], states[:, t + 1] = previous, state
    return states, applied


# ------------------------------------------------------------------ the cost


def cost_terms(xp, car, states, applied, ref, u_last, obstacles, mask):
    """The parts of the cost of each rollout, as a dict of arrays with the batch shape.

    states (..., T+1, 4), applied (..., T, 2), ref (4, T+1) with rows x, y, v, heading,
    u_last (2,), obstacles (M, 5) with rows [x, y, radius, vx, vy], mask (M,).

    tracking   sum_{k=1}^{T-1} e_k' Q e_k + e_T' Qf e_T, e = error in the frame of the path
    inputs     sum_k u_k' R u_k
    rates      sum_k du_k' Rd du_k, the first change is u_0 - u_last
    lane       meters outside the lane, summed over the steps 1 to T
    speed      meters per second above the speed limit, summed over the steps 1 to T
    obstacle   meters inside the safety distance of an obstacle, summed over the steps 1 to T
    The first three parts are the objective of the iterative MPC lesson (controller.objective).
    """
    x, y, v, theta = states[..., 0], states[..., 1], states[..., 2], states[..., 3]
    c, s = xp.cos(ref[3]), xp.sin(ref[3])
    dx, dy = x - ref[0], y - ref[1]
    along = c * dx + s * dy
    cross = -s * dx + c * dy
    turn = (theta - ref[3] + np.pi) % (2.0 * np.pi) - np.pi
    q, qf = car.state_cost, car.final_state_cost
    speed_error = v - ref[2]
    stage = q[0] * along**2 + q[1] * cross**2 + q[2] * speed_error**2 + q[3] * turn**2
    final = (qf[0] * along[..., -1] ** 2 + qf[1] * cross[..., -1] ** 2 + qf[2] * speed_error[..., -1] ** 2
             + qf[3] * turn[..., -1] ** 2)
    tracking = stage[..., 1:-1].sum(axis=-1) + final

    r, rd = xp.asarray(car.input_cost), xp.asarray(car.input_rate_cost)
    first = xp.broadcast_to(xp.asarray(u_last), applied.shape[:-2] + (1, 2))
    change = xp.diff(xp.concatenate((first, applied), axis=-2), axis=-2)
    inputs = (r * applied**2).sum(axis=(-1, -2))
    rates = (rd * change**2).sum(axis=(-1, -2))

    lane = xp.maximum(xp.abs(cross[..., 1:]) - car.track_inner, 0.0).sum(axis=-1)
    speed = xp.maximum(xp.abs(v[..., 1:]) - car.max_speed, 0.0).sum(axis=-1)

    # Each obstacle moves with a constant velocity during the plan.
    time = xp.arange(states.shape[-2]) * car.dt
    ox = obstacles[:, 0, None] + obstacles[:, 3, None] * time  # (M, T+1)
    oy = obstacles[:, 1, None] + obstacles[:, 4, None] * time
    distance = xp.sqrt((x[..., None, :] - ox) ** 2 + (y[..., None, :] - oy) ** 2)  # (..., M, T+1)
    inside = xp.maximum(obstacles[:, 2, None] + car.clearance - distance, 0.0) * mask[:, None]
    obstacle = inside[..., 1:].sum(axis=(-1, -2))
    return {"tracking": tracking, "inputs": inputs, "rates": rates, "lane": lane, "speed": speed,
            "obstacle": obstacle}


def total_cost(xp, car, states, applied, ref, u_last, obstacles, mask):
    """One number for each rollout: the MPC objective plus the penalties."""
    parts = cost_terms(xp, car, states, applied, ref, u_last, obstacles, mask)
    return (parts["tracking"] + parts["inputs"] + parts["rates"]
            + car.penalty * (parts["lane"] + parts["speed"] + parts["obstacle"]))


def numpy_functions(car):
    """The pair (rollout, cost) that `core.Mppi` needs, for the car."""

    def roll(x0, tries, ref, u_last, obstacles=NO_OBSTACLES, mask=NO_MASK):
        return rollout(car, x0, tries, u_last)

    def cost(states, applied, ref, u_last, obstacles=NO_OBSTACLES, mask=NO_MASK):
        return total_cost(np, car, states, applied, ref, u_last, obstacles, mask)

    return roll, cost
