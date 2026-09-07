"""
Interview coding exercise: planar-arm IK (damped least squares), lemniscate
keypoints, quintic time-scaling, and PID control of a second-order joint.

INTERVIEW FRAMING
------------------
What the interviewer says (paraphrased): "We teleoperate and script rollouts
on a real arm, and every one of those trajectories starts from an analytic
IK solve and is executed under closed-loop PID or impedance control. Walk me
through how you'd get a joint configuration to a target end-effector pose,
generate a smooth trajectory between two poses, and tune a PID loop to track
it without overshoot. I've stubbed out the pieces -- fill them in."

Time budget: 15-25 minutes total, roughly:
  - forward_kinematics / jacobian: 3-5 min (mostly bookkeeping, not the point)
  - ik_dls: 5-7 min (the core of the exercise)
  - lemniscate keypoints + quintic spline: 4-6 min (formula lookup / plug-in)
  - pid_control: 2-3 min
  - reading the closed-loop demo at the bottom: 1-2 min, no coding required

What a strong solution shows:
  - Comfort with Jacobians as linear maps between joint-space and task-space
    velocities, and WHY you damp before inverting (numerical stability near
    singularities, not just "it's standard practice").
  - Using np.linalg.solve instead of an explicit matrix inverse -- a
    correctness/robustness signal, not a style nit.
  - Getting the PID bookkeeping exactly right (dt scaling on I and D, D=0
    with a single sample) without hand-waving.
  - Systems intuition: recognizing that IK reachability, trajectory
    smoothness, and controller gains are coupled -- a badly-conditioned IK
    target or a jerky trajectory makes the PID loop's job harder regardless
    of how well it's tuned.

This mirrors hw2_robot_control_mdps/exercises/ex1.py (`get_lemniscate_keypoint`,
`build_keypoints`, `ik_track`) and ex2.py (`generate_quintic_spline_waypoints`,
`pid_control`), generalized off MuJoCo onto a plain analytic planar 3-link arm
so it runs with numpy alone.

Dependencies allowed: python stdlib, numpy, torch. Do not import mujoco,
zarr, gymnasium, scipy, or pytest.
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

    # Hint 1: for each link i, its endpoint contribution is
    #   l_i * [cos(cumulative_angle_i), sin(cumulative_angle_i)]
    # where cumulative_angle_i = q[0] + ... + q[i]. Sum the three
    # contributions.
    """
    raise NotImplementedError("TODO")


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

    # Hint 2: differentiate forward_kinematics term by term. For joint i,
    #   d(y)/dq_i = -sum_{j>=i} l_j * sin(cumulative_angle_j)
    #   d(z)/dq_i = +sum_{j>=i} l_j * cos(cumulative_angle_j)
    # (this is exactly d/dq of cos and sin of the cumulative angles.)
    """
    raise NotImplementedError("TODO")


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

    # Hint 3: the DLS update is
    #   qdot = J^T (J J^T + damping * I)^-1 (gain * err)
    # Compute it in two steps with np.linalg.solve instead of
    # np.linalg.inv:
    #   x = np.linalg.solve(J @ J.T + damping * np.eye(m), gain * err)
    #   qdot = J.T @ x
    # Then clip qdot to [-2, 2] before integrating q += qdot * dt.
    """
    raise NotImplementedError("TODO")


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
    raise NotImplementedError("TODO")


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
    raise NotImplementedError("TODO")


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
    raise NotImplementedError("TODO")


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
    raise NotImplementedError("TODO")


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
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# Closed-loop simulation of a second-order joint under PID control
# (Provided -- not part of the exercise. Uses your pid_control above.)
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

    This function is provided (not a TODO) -- it exercises your pid_control
    implementation in a closed loop so you can see overshoot/damping and
    steady-state-error effects once the TODOs above are filled in.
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
