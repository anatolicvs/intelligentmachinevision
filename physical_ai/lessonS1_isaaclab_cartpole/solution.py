"""Stretch lesson S1: our solution (ours). The same functions as exercise.py. NumPy only.

The state of the cart-pole is s = (x, theta, x_dot, theta_dot), in the joint order of the Isaac Lab asset:
x is the cart position along its rail [m], theta is the pole angle [rad], 0 is upright.
A positive theta tilts the pole towards -x: the pole centre of mass sits at x - l sin(theta) along the rail.
The parameters `p` are a dict with the keys of helpers.PARAMS.
"""

from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------------------------- Ex 1


def accelerations(state, force, p):
    """Ex 1: the cart and pole accelerations (x_ddot, theta_ddot) from the Lagrange equations.

    state  array (..., 4): x, theta, x_dot, theta_dot
    force  array (...): the generalized force on the cart joint [N], damping included
    Returns an array (..., 2).

        (M + m) x_dd - m l cos(th) th_dd             = F - m l sin(th) th_d^2
        -m l cos(th) x_dd + (I + m l^2) th_dd        = m g l sin(th)
    """
    s = np.asarray(state, dtype=np.float64)
    f = np.asarray(force, dtype=np.float64)
    big_m, m, l, inertia, g = p["cart_mass"], p["pole_mass"], p["com"], p["pole_inertia"], p["g"]
    sin, cos = np.sin(s[..., 1]), np.cos(s[..., 1])
    a11 = (big_m + m) * np.ones_like(sin)
    a12 = -m * l * cos
    a22 = (inertia + m * l * l) * np.ones_like(sin)
    b1 = f - m * l * sin * s[..., 3] ** 2
    b2 = m * g * l * sin
    det = a11 * a22 - a12 * a12
    x_dd = (a22 * b1 - a12 * b2) / det
    th_dd = (a11 * b2 - a12 * b1) / det
    return np.stack([x_dd, th_dd], axis=-1)


# ----------------------------------------------------------------------------------------------- Ex 2


def control_step(state, action, p, implicit_damping=True):
    """Ex 2: one policy step of Isaac-Cartpole: the action holds for `decimation` physics steps of `dt`.

    Two forces act on the cart joint:
      the action force  action_scale * action. Isaac Lab applies it as it is, without a limit.
      the drive force   clip(-cart_damping * x_dot, -effort_limit, effort_limit). The effort limit acts here.
    Each physics step is a semi-implicit Euler step: first the speeds, then the positions with the new speeds.
    With implicit_damping, the damping acts on the new speed, as in MuJoCo's implicitfast integrator:
        (A(theta) + dt D) dv = dt rhs,   D = diag(cart_damping, 0)
    The training stack keeps the term dt D also while the drive force sits at its limit.
    state (..., 4), action (...) -> the state after the policy step (..., 4).
    """
    s = np.array(state, dtype=np.float64, copy=True)
    a = np.asarray(action, dtype=np.float64)
    applied = p["action_scale"] * a
    h, c, limit = p["dt"], p["cart_damping"], p["effort_limit"]
    big_m, m, l, inertia, g = p["cart_mass"], p["pole_mass"], p["com"], p["pole_inertia"], p["g"]
    for _ in range(int(p["decimation"])):
        drive = np.clip(-c * s[..., 2], -limit, limit)
        if implicit_damping:
            sin, cos = np.sin(s[..., 1]), np.cos(s[..., 1])
            a11 = big_m + m + h * c
            a12 = -m * l * cos
            a22 = inertia + m * l * l
            b1 = applied + drive - m * l * sin * s[..., 3] ** 2
            b2 = m * g * l * sin
            det = a11 * a22 - a12 * a12
            acc = np.stack([(a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det], axis=-1)
        else:
            acc = accelerations(s, applied + drive, p)
        s[..., 2:] = s[..., 2:] + h * acc
        s[..., :2] = s[..., :2] + h * s[..., 2:]
    return s


# ----------------------------------------------------------------------------------------------- Ex 3


def wrap_to_pi(angle):
    """An angle in [-pi, pi)."""
    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def step_terms(post, terminated, p):
    """Ex 3, part 1: the reward terms of one control step, weights applied, before the dt scaling.

    post        array (..., 4): the state after the step
    terminated  array (...) of bool: the step ended the episode by a failure (not by the time limit)
    Returns an array (..., 5) in the order of helpers.TERMS: alive, terminating, pole_pos, cart_vel, pole_vel.
    """
    post = np.asarray(post, dtype=np.float64)
    t = np.asarray(terminated, dtype=np.float64)
    w = p["weights"]
    return np.stack([
        w["alive"] * (1.0 - t),
        w["terminating"] * t,
        w["pole_pos"] * wrap_to_pi(post[..., 1]) ** 2,
        w["cart_vel"] * np.abs(post[..., 2]),
        w["pole_vel"] * np.abs(post[..., 3]),
    ], axis=-1)


def ledger(post, terminated, p):
    """Ex 3, part 2: the numbers that Isaac Lab logs for one episode.

    post (T, 4) and terminated (T,) hold the steps of one episode, in order.
    Returns {"terms": {name: episode sum / episode length in s}, "return": the sum of all dt-scaled rewards}.
    The episode sums use the step time dt * decimation. Isaac Lab divides each sum by the full episode length
    in seconds, also for an episode that ended early.
    """
    step_dt = p["dt"] * p["decimation"]
    sums = step_terms(post, terminated, p).sum(axis=0) * step_dt
    names = ("alive", "terminating", "pole_pos", "cart_vel", "pole_vel")
    return {"terms": {n: float(v / p["episode_length_s"]) for n, v in zip(names, sums)},
            "return": float(sums.sum())}
