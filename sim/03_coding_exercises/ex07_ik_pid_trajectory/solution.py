"""
Reference solution for ex07: planar-arm IK (damped least squares), lemniscate
keypoints, quintic time-scaling, and PID control of a second-order joint.

Mirrors the API and math of hw2_robot_control_mdps/exercises/ex1.py (IK,
lemniscate keypoints) and ex2.py (quintic spline waypoints, PID control),
generalized from MuJoCo-specific FK/Jacobian calls to an analytic planar
3-link arm so the whole exercise runs on numpy alone (no mujoco dependency).

Dependencies: python stdlib + numpy only. Deterministic given a seed (no
randomness is actually used anywhere in this module, but np.random is seeded
in the demo `__main__` block for reproducibility of the printed trace).
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Planar 3-link arm: forward kinematics and analytic Jacobian
# ---------------------------------------------------------------------------

# Default link lengths (meters) for a small tabletop-scale 3-link arm.
# Max reach = sum(DEFAULT_LINK_LENGTHS) = 0.30 m.
DEFAULT_LINK_LENGTHS = (0.12, 0.10, 0.08)


def forward_kinematics(
    q: np.ndarray, link_lengths: tuple = DEFAULT_LINK_LENGTHS
) -> np.ndarray:
    """Forward kinematics of a planar 3-link revolute arm in the y-z plane.

    The arm base is pinned at the origin (y=0, z=0). Joint angles are
    measured absolutely from the +y axis and are *cumulative*: link i's
    orientation in the world frame is q[0] + q[1] + ... + q[i]. This is the
    standard "open kinematic chain" convention used in hw2's IK exercise,
    specialized to a single plane so that no MuJoCo model is required.

    Args:
        q (np.ndarray): Joint angles, shape (3,), radians.
        link_lengths (tuple): Three link lengths (l1, l2, l3) in meters.

    Returns:
        np.ndarray: End-effector position [y, z], shape (2,).
    """
    q = np.asarray(q, dtype=float)
    l1, l2, l3 = link_lengths
    a1 = q[0]
    a2 = q[0] + q[1]
    a3 = q[0] + q[1] + q[2]
    y = l1 * np.cos(a1) + l2 * np.cos(a2) + l3 * np.cos(a3)
    z = l1 * np.sin(a1) + l2 * np.sin(a2) + l3 * np.sin(a3)
    return np.array([y, z])


def jacobian(
    q: np.ndarray, link_lengths: tuple = DEFAULT_LINK_LENGTHS
) -> np.ndarray:
    """Analytic end-effector Jacobian d(y, z) / d(q1, q2, q3).

    Each joint i contributes to every link j >= i (open chain: rotating a
    proximal joint moves every distal link with it). The partial derivative
    of link j's endpoint w.r.t. joint i is nonzero only for i <= j.

    Args:
        q (np.ndarray): Joint angles, shape (3,), radians.
        link_lengths (tuple): Three link lengths (l1, l2, l3) in meters.

    Returns:
        np.ndarray: Jacobian, shape (2, 3). Row 0 is d(y)/dq, row 1 is d(z)/dq.
    """
    q = np.asarray(q, dtype=float)
    l1, l2, l3 = link_lengths
    a1 = q[0]
    a2 = q[0] + q[1]
    a3 = q[0] + q[1] + q[2]

    # d(y)/dq_i = -sum_{j>=i} l_j * sin(cumulative angle up to j)
    dy_dq1 = -l1 * np.sin(a1) - l2 * np.sin(a2) - l3 * np.sin(a3)
    dy_dq2 = -l2 * np.sin(a2) - l3 * np.sin(a3)
    dy_dq3 = -l3 * np.sin(a3)

    # d(z)/dq_i = +sum_{j>=i} l_j * cos(cumulative angle up to j)
    dz_dq1 = l1 * np.cos(a1) + l2 * np.cos(a2) + l3 * np.cos(a3)
    dz_dq2 = l2 * np.cos(a2) + l3 * np.cos(a3)
    dz_dq3 = l3 * np.cos(a3)

    return np.array(
        [
            [dy_dq1, dy_dq2, dy_dq3],
            [dz_dq1, dz_dq2, dz_dq3],
        ]
    )


# ---------------------------------------------------------------------------
# Damped least squares inverse kinematics
# ---------------------------------------------------------------------------


def ik_dls(
    fk,
    jac,
    q0: np.ndarray,
    target: np.ndarray,
    damping: float = 1e-3,
    gain: float = 2.0,
    dt: float = 0.1,
    max_iters: int = 2000,
) -> np.ndarray:
    """Damped least squares (Levenberg-Marquardt-style) inverse kinematics.

    Iteratively drives the end effector toward `target` by integrating a
    joint velocity computed from the damped pseudo-inverse of the Jacobian.
    This is the exact numerical recipe used in hw2 ex1's `ik_track`, but
    generalized to take arbitrary `fk` / `jac` callables so it works with
    any forward-kinematics function (this exercise's planar arm, or a
    MuJoCo model as in hw2) without depending on MuJoCo.

    Steps:
        1. For each iteration:
            a. pos = fk(q); err = target - pos.
            b. If ||err|| < 1e-3, stop (converged).
            c. J = jac(q).
            d. Solve (J J^T + damping * I) x = gain * err for x via
               np.linalg.solve (never invert explicitly -- more stable and
               cheaper than a matrix inverse).
            e. qdot = J^T @ x; clip to [-2, 2] to bound the step (this is
               what keeps the update bounded even for an unreachable
               target or near a Jacobian singularity).
            f. q <- q + qdot * dt.
        2. Return the final q (whether or not it converged).

    Args:
        fk (callable): fk(q) -> np.ndarray end-effector position, shape (m,).
        jac (callable): jac(q) -> np.ndarray Jacobian, shape (m, n).
        q0 (np.ndarray): Initial joint configuration, shape (n,).
        target (np.ndarray): Desired end-effector position, shape (m,).
        damping (float): Damping factor lambda for the DLS regularizer.
        gain (float): Proportional gain applied to the position error.
        dt (float): Integration time step for the joint-velocity update.
        max_iters (int): Maximum number of iterations.

    Returns:
        np.ndarray: Final joint configuration q, shape (n,).
    """
    q = np.asarray(q0, dtype=float).copy()
    target = np.asarray(target, dtype=float)
    m = target.shape[0]

    for _ in range(max_iters):
        pos = fk(q)
        err = target - pos
        if np.linalg.norm(err) < 1e-3:
            break

        J = jac(q)
        x = np.linalg.solve(J @ J.T + damping * np.eye(m), gain * err)
        qdot = J.T @ x
        qdot = np.clip(qdot, -2.0, 2.0)
        q = q + qdot * dt

    return q


# ---------------------------------------------------------------------------
# Lemniscate keypoints (matches hw2 ex1 exactly, y-z plane)
# ---------------------------------------------------------------------------


def get_lemniscate_keypoint(t, a=0.2):
    """Lemniscate of Bernoulli (figure-eight) point in the y-z plane.

    y(t) = a * cos(t) / (1 + sin(t)^2)
    z(t) = a * cos(t) * sin(t) / (1 + sin(t)^2)

    Args:
        t (float or np.ndarray): Parameter, typically swept over [0, 2*pi).
        a (float): Scale factor controlling the size of the figure eight.

    Returns:
        tuple: (y, z), each matching the shape of `t`.
    """
    t = np.asarray(t, dtype=float)
    denom = 1.0 + np.sin(t) ** 2
    y = a * np.cos(t) / denom
    z = a * np.cos(t) * np.sin(t) / denom
    return y, z


def build_keypoints(count=16, width=0.25, x_offset=0.3, z_offset=0.25):
    """Build 3D keypoints [x_offset, y, z + z_offset] along a lemniscate.

    Steps:
        1. `count` linearly spaced t in [0, 2*pi), endpoint excluded (so the
           loop does not repeat its first point).
        2. (y, z) = get_lemniscate_keypoint(t, a=width) for every t.
        3. Stack into [x_offset, y, z + z_offset] rows.

    Args:
        count (int): Number of keypoints.
        width (float): Lemniscate scale factor `a`.
        x_offset (float): Constant x coordinate for every keypoint.
        z_offset (float): Additive offset applied to every z coordinate.

    Returns:
        np.ndarray: Keypoints, shape (count, 3).
    """
    t = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    y, z = get_lemniscate_keypoint(t, a=width)
    x = np.full_like(t, x_offset)
    return np.stack([x, y, z + z_offset], axis=-1)


# ---------------------------------------------------------------------------
# Quintic time scaling and spline waypoints
# ---------------------------------------------------------------------------


def quintic_time_scaling(t):
    """Quintic (5th-order) time-scaling polynomial s(t) = 10t^3-15t^4+6t^5.

    Boundary conditions on [0, 1]: s(0)=0, s(1)=1, s'(0)=s'(1)=0,
    s''(0)=s''(1)=0 -- i.e. the interpolation starts and ends at rest with
    zero jerk-inducing acceleration discontinuity, unlike linear or cubic
    time scaling.

    Args:
        t (float or np.ndarray): Normalized time in [0, 1].

    Returns:
        float or np.ndarray: s(t), same shape as `t`.
    """
    t = np.asarray(t, dtype=float)
    return 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5


def generate_quintic_spline_waypoints(start, end, num_points):
    """Interpolate from `start` to `end` using quintic time scaling.

    Steps:
        1. `num_points` linearly spaced normalized times s in [0, 1].
        2. f_s = quintic_time_scaling(s).
        3. waypoint(s) = start + (end - start) * f_s.

    Args:
        start (array-like): Starting waypoint, scalar or shape (d,).
        end (array-like): Ending waypoint, same shape as `start`.
        num_points (int): Number of points along the trajectory.

    Returns:
        np.ndarray: Waypoints. If start/end are scalars: shape (num_points,).
            If start/end have shape (d,): shape (num_points, d).
    """
    start_arr = np.atleast_1d(np.asarray(start, dtype=float))
    end_arr = np.atleast_1d(np.asarray(end, dtype=float))

    t = np.linspace(0.0, 1.0, num_points)
    f_s = quintic_time_scaling(t)  # shape (num_points,)

    diff = end_arr - start_arr  # shape (d,)
    waypoints = start_arr[None, :] + f_s[:, None] * diff[None, :]

    was_scalar = np.ndim(start) == 0 and np.ndim(end) == 0
    if was_scalar:
        waypoints = waypoints[:, 0]
    return waypoints


# ---------------------------------------------------------------------------
# PID control
# ---------------------------------------------------------------------------


def pid_control(error_history, dt, Kp=150.0, Ki=0.0, Kd=0.01):
    """Compute a PID control signal from a history of tracking errors.

    P = most recent error.
    I = dt * sum(all errors in history).
    D = (error_history[-1] - error_history[-2]) / dt, or 0 if there is only
        one error in the history (no previous sample to differentiate against).
    output = Kp * P + Ki * I + Kd * D.

    Args:
        error_history (array-like): Sequence of past errors, oldest first,
            shape (T,) or (T, d). Must contain at least one entry.
        dt (float): Simulation timestep.
        Kp (float): Proportional gain.
        Ki (float): Integral gain.
        Kd (float): Derivative gain.

    Returns:
        np.ndarray or float: Control signal, same shape as one error entry.
    """
    errors = np.asarray(error_history, dtype=float)
    p_term = errors[-1]
    i_term = dt * np.sum(errors, axis=0)
    if errors.shape[0] > 1:
        d_term = (errors[-1] - errors[-2]) / dt
    else:
        d_term = np.zeros_like(p_term)
    return Kp * p_term + Ki * i_term + Kd * d_term


# ---------------------------------------------------------------------------
# Closed-loop simulation of a second-order joint under PID control
# ---------------------------------------------------------------------------


def simulate_second_order_pid(
    target: float,
    steps: int,
    dt: float = 0.02,
    Kp: float = 150.0,
    Ki: float = 0.0,
    Kd: float = 0.01,
    mass: float = 1.0,
    damping_coeff: float = 0.5,
    disturbance: float = 0.0,
    q0: float = 0.0,
    qdot0: float = 0.0,
):
    """Simulate a 1-DoF second-order joint (mass-damper) tracking a step
    reference under PID control, via explicit (forward) Euler integration.

    Dynamics: mass * qddot = tau - damping_coeff * qdot - disturbance
        where tau = pid_control(error_history, dt, Kp, Ki, Kd) and
        error = target - q.

    `disturbance` models a constant external load torque (e.g. gravity /
    friction bias, or contact force) that the controller must reject. With
    Ki = 0 the closed loop settles at a nonzero steady-state error under a
    constant disturbance; a nonzero Ki drives that steady-state error to
    zero (classic PID behavior).

    Args:
        target (float): Constant (step) reference position.
        steps (int): Number of simulation steps.
        dt (float): Integration timestep.
        Kp, Ki, Kd (float): PID gains.
        mass (float): Effective joint inertia.
        damping_coeff (float): Viscous damping coefficient of the plant
            itself (distinct from the derivative gain Kd of the controller).
        disturbance (float): Constant external disturbance torque.
        q0 (float): Initial position.
        qdot0 (float): Initial velocity.

    Returns:
        dict: {
            "q": np.ndarray, shape (steps,) -- position history,
            "qdot": np.ndarray, shape (steps,) -- velocity history,
            "error": np.ndarray, shape (steps,) -- tracking-error history,
        }
    """
    q = q0
    qdot = qdot0
    q_hist = np.empty(steps)
    qdot_hist = np.empty(steps)
    error_hist_list = []

    for k in range(steps):
        error_hist_list.append(target - q)
        tau = pid_control(np.array(error_hist_list), dt, Kp, Ki, Kd)
        qddot = (tau - damping_coeff * qdot - disturbance) / mass
        qdot = qdot + qddot * dt
        q = q + qdot * dt
        q_hist[k] = q
        qdot_hist[k] = qdot

    error_hist = np.array(error_hist_list)
    return {"q": q_hist, "qdot": qdot_hist, "error": target - q_hist, "error_input": error_hist}


if __name__ == "__main__":
    # Small deterministic demo trace.
    np.random.seed(0)

    q0 = np.array([0.3, -0.4, 0.2])
    target = forward_kinematics(np.array([0.5, 0.3, -0.2]))
    q_sol = ik_dls(forward_kinematics, jacobian, q0, target)
    print("IK target:", target, "reached:", forward_kinematics(q_sol))

    kp = build_keypoints(count=4, width=0.15, x_offset=0.3, z_offset=0.2)
    print("keypoints:\n", kp)

    wp = generate_quintic_spline_waypoints(np.array([0.0, 0.0]), np.array([1.0, 2.0]), 5)
    print("quintic waypoints:\n", wp)

    sim_lo = simulate_second_order_pid(target=1.0, steps=300, Kd=0.0)
    sim_hi = simulate_second_order_pid(target=1.0, steps=300, Kd=5.0)
    print("overshoot Kd=0:", sim_lo["q"].max() - 1.0)
    print("overshoot Kd=5:", sim_hi["q"].max() - 1.0)
