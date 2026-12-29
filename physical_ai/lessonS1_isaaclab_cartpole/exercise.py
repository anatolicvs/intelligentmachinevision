"""Stretch lesson S1: your file. Fill in each function until the tests pass (README, section Tasks). NumPy only.

The state of the cart-pole is s = (x, theta, x_dot, theta_dot), in the joint order of the Isaac Lab asset:
x is the cart position along its rail [m], theta is the pole angle [rad], 0 is upright.
A positive theta tilts the pole towards -x: the pole centre of mass sits at x - l sin(theta) along the rail.
The parameters `p` are a dict with the keys of helpers.PARAMS: cart_mass, pole_mass, com (the distance from the
hinge to the pole centre of mass), pole_inertia (about the hinge axis, through the centre of mass), g,
cart_damping, effort_limit, action_scale, dt, decimation, episode_length_s, cart_bound and weights.
Do not use MuJoCo, Newton, torch or Isaac Lab here: the tests use them as oracles.
"""

from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------------------------- Ex 1


def accelerations(state, force, p):
    """Ex 1: the cart and pole accelerations (x_ddot, theta_ddot) from the Lagrange equations.

    state  array (..., 4): x, theta, x_dot, theta_dot
    force  array (...): the generalized force on the cart joint [N], damping included
    Returns an array (..., 2). Write the kinetic and the potential energy of the cart and the pole, derive the
    two equations of motion, and solve the 2 x 2 linear system for each state.
    """
    raise NotImplementedError("Ex 1: accelerations(state, force, p)")


# ----------------------------------------------------------------------------------------------- Ex 2


def control_step(state, action, p, implicit_damping=True):
    """Ex 2: one policy step of Isaac-Cartpole: the action holds for `decimation` physics steps of `dt`.

    Two forces act on the cart joint:
      the action force  action_scale * action. Isaac Lab applies it as it is, without a limit.
      the drive force   clip(-cart_damping * x_dot, -effort_limit, effort_limit). The effort limit acts here.
    Each physics step is a semi-implicit Euler step: first the speeds, then the positions with the new speeds.
    With implicit_damping, the damping acts on the new speed: add dt * cart_damping to the cart entry of the
    mass matrix before you solve, also while the drive force sits at its limit. Without it, use
    accelerations() with the sum of both forces.
    state (..., 4), action (...) -> the state after the policy step (..., 4).
    """
    raise NotImplementedError("Ex 2: control_step(state, action, p, implicit_damping)")


# ----------------------------------------------------------------------------------------------- Ex 3


def wrap_to_pi(angle):
    """An angle in [-pi, pi). Given: Isaac Lab wraps the pole angle before the pole_pos term."""
    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def step_terms(post, terminated, p):
    """Ex 3, part 1: the reward terms of one control step, weights applied, before the dt scaling.

    post        array (..., 4): the state after the step
    terminated  array (...) of bool: the step ended the episode by a failure (not by the time limit)
    Returns an array (..., 5) in the order of helpers.TERMS: alive, terminating, pole_pos, cart_vel, pole_vel.
    """
    raise NotImplementedError("Ex 3: step_terms(post, terminated, p)")


def ledger(post, terminated, p):
    """Ex 3, part 2: the numbers that Isaac Lab logs for one episode.

    post (T, 4) and terminated (T,) hold the steps of one episode, in order.
    Returns {"terms": {name: episode sum / episode length in s}, "return": the sum of all dt-scaled rewards}.
    """
    raise NotImplementedError("Ex 3: ledger(post, terminated, p)")
