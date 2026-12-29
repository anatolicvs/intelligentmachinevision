"""Actuator ideas of the Asimov 1 manual as small functions.

The manual ("Deep Dive: System Identification") names five parts of its actuator model:
stiffness and damping, effort limit, speed-torque saturation, armature (reflected inertia),
and delay. It reports one failure: the simulated gains made an underdamped system, and the
policy learned to oscillate. This file turns these parts into numbers for each joint:

- `effective_inertia`: what the joint motor must accelerate, with the foot in the air or on
  the ground. On the ground the motor carries the whole body above it.
- `damping_ratio`, `overshoot`: the second-order system of a PD joint.
- `template_gains`: the gain rule of the mjlab G1 template (10 Hz, damping ratio 2, from the
  armature alone).
- `torque_speed_limits`: the linear torque-speed curve of a DC motor, as mjlab clips it.
- `pd_delay_matrix`: a PD loop that sees a state several steps old. Its spectral radius says
  whether the loop decays or grows.

Attribution: `template_gains` and `torque_speed_limits` write two rules of mjlab 1.6.1
(Apache-2.0, https://github.com/mujocolab/mjlab) again in NumPy: the gain rule of
`asset_zoo/robots/unitree_g1/g1_constants.py` (lines 112 to 123) and the clip of
`actuator/dc_actuator.py` (lines 44 to 49). No other mjlab code is in this file.
"""

import mujoco
import numpy as np

from . import kinematics as K
from . import model as M


def mass_matrix(m, d):
    out = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, out)
    return out


def effective_inertia(m, d, joint, stance=None):
    """Inertia (kg m^2) that one joint motor drives when all other joints are locked.

    stance=None: the pelvis is held, so the motor moves the limb below the joint. This is the
    diagonal entry of the mass matrix (armature included).
    stance='left' or 'right': that foot is fixed to the ground. The joint then turns the rest of
    the robot about its axis. The velocity of the free joint follows from J_foot v = 0.
    """
    mujoco.mj_forward(m, d)
    big_m = mass_matrix(m, d)
    dof = M.dof_index(m, joint)
    v = np.zeros(m.nv)
    v[dof] = 1.0
    if stance is not None:
        jac = K.foot_jacobian(m, d, stance)
        v[:6] = -np.linalg.solve(jac[:, :6], jac[:, dof])
    return float(v @ big_m @ v)


def natural_frequency(kp, inertia):
    """omega_n = sqrt(kp / I), rad/s."""
    return float(np.sqrt(kp / inertia))


def damping_ratio(kp, kd, inertia):
    """zeta = kd / (2 sqrt(kp I)). Below 1 the joint overshoots."""
    return float(kd / (2.0 * np.sqrt(kp * inertia)))


def overshoot(zeta):
    """Peak overshoot of a step, as a fraction: exp(-pi zeta / sqrt(1 - zeta^2)); 0 for zeta >= 1."""
    if zeta >= 1.0:
        return 0.0
    return float(np.exp(-np.pi * zeta / np.sqrt(1.0 - zeta * zeta)))


def template_gains(armature, freq_hz=10.0, zeta=2.0):
    """kp = a w^2, kd = 2 zeta a w with w = 2 pi f. mjlab g1_constants.py, lines 112 to 123."""
    w = 2.0 * np.pi * freq_hz
    return armature * w * w, 2.0 * zeta * armature * w


def true_damping_of_template(armature, inertia, zeta=2.0):
    """The template sets zeta for the armature alone. With the link: zeta sqrt(a / I)."""
    return float(zeta * np.sqrt(armature / inertia))


def action_scale(effort, stiffness, factor=0.30):
    """Joint offset (rad) of one unit of policy action: factor * effort / stiffness.

    Asimov manual: factor 0.30. mjlab G1 template: 0.25 (g1_constants.py, `G1_ACTION_SCALE`).
    One unit of action then asks for `factor` times the effort limit at a still joint.
    """
    return factor * effort / stiffness


def torque_speed_limits(omega, effort_limit, saturation, velocity_limit):
    """Largest and smallest torque at joint speed omega (mjlab dc_actuator.py, lines 44 to 49).

    The motor gives `saturation` at standstill. The torque falls on a line to zero at
    `velocity_limit`. The continuous `effort_limit` caps the line.
    """
    v_cap = velocity_limit * (1.0 + effort_limit / saturation)
    w = np.clip(omega, -v_cap, v_cap)
    top = np.minimum(saturation * (1.0 - w / velocity_limit), effort_limit)
    bottom = np.maximum(saturation * (-1.0 - w / velocity_limit), -effort_limit)
    return top, bottom


def corner_speed(effort_limit, saturation, velocity_limit):
    """Speed above which the full effort limit is no longer available: w_max (1 - effort/sat)."""
    return velocity_limit * (1.0 - effort_limit / saturation)


# ------------------------------------------------------------------------- PD loop with delay
def pd_delay_matrix(inertia, kp, kd, dt, delay):
    """State matrix of q'' = -(kp q + kd q') / I, stepped by dt, with the PD on a `delay`-step old state.

    Semi-implicit Euler, as MuJoCo steps a joint: v+ = v + dt a, q+ = q + dt v+.
    State: [q_k, v_k, q_{k-1}, v_{k-1}, ..., q_{k-delay}, v_{k-delay}].
    """
    n = 2 * (delay + 1)
    a = np.zeros((n, n))
    gain = np.zeros(n)
    gain[2 * delay], gain[2 * delay + 1] = -kp / inertia, -kd / inertia
    a[1, :] = dt * gain
    a[1, 1] += 1.0
    a[0, :] = dt * a[1, :]
    a[0, 0] += 1.0
    for i in range(1, delay + 1):  # shift the history
        a[2 * i, 2 * (i - 1)] = 1.0
        a[2 * i + 1, 2 * (i - 1) + 1] = 1.0
    return a


def spectral_radius(a):
    return float(np.max(np.abs(np.linalg.eigvals(a))))


def simulate_pd_delay(inertia, kp, kd, dt, delay, q0=0.1, steps=400):
    """Time response of the same loop, step by step (no matrix): q over time."""
    hist = [(q0, 0.0)] * (delay + 1)
    q, v, out = q0, 0.0, []
    for _ in range(steps):
        qd, vd = hist[-1 - delay]
        v = v + dt * (-(kp * qd + kd * vd) / inertia)
        q = q + dt * v
        hist.append((q, v))
        out.append(q)
    return np.array(out)


def step_metrics(t, q, target, start=0.0):
    """Overshoot past the target (fraction of the step) and the time of the first peak.

    The overshoot is measured against the target, not against the last samples: a slow,
    lightly damped joint has not settled at the end of a short run.
    """
    step = target - start
    rel = (np.asarray(q) - start) / step
    i = int(np.argmax(rel))
    return dict(overshoot=float(max(0.0, rel[i] - 1.0)), peak_time=float(t[i]),
                final=float(np.mean(rel[-max(5, len(rel) // 10):])))
