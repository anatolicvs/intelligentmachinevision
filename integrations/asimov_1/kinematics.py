"""Leg kinematics of Asimov 1, the parallel ankle, and the joint torques that hold a pose.

Three ideas, each with an independent check in the tests:

1. The leg in its side view is a chain of two links: thigh and shank. Two angles place the
   ankle; a third angle keeps the sole flat. `fk_sagittal` and `ik_sagittal` do this by hand.
   The test compares them with the positions of the bodies in MuJoCo.
2. The real ankle has no pitch motor and no roll motor. Two motors A and B push a bar, and a
   linear map gives pitch and roll (manual, "Parallel Ankle"). `ankle_from_motors` is that map.
   Power is the same on both sides of a linkage, so the torques map with the transpose.
3. A joint torque that holds a pose comes from the foot force: tau = J^T w. `static_torques`
   finds the foot wrench from the six rows of the floating base. The test checks it against
   the slope of the potential energy, a computation that uses no Jacobian.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from . import model as M


@dataclass(frozen=True)
class LegGeometry:
    thigh: float  # m, hip pitch axis to knee axis
    shank: float  # m, knee axis to ankle pitch axis
    ankle_height: float  # m, ankle pitch axis above the sole
    toe: float  # m, front contact points ahead of the ankle axis
    heel: float  # m, rear contact points behind the ankle axis (a positive number)
    hip_height: float  # m, hip pitch axis above the sole in the zero pose
    hip_x: float  # m, hip pitch axis ahead of the pelvis origin


def leg_geometry(m=None, side="left"):
    """Reads the lengths of one leg from the upstream model in its zero pose."""
    m = m or M.load()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    hip = d.body(f"{side}_hip_pitch_link").xpos
    knee = d.body(f"{side}_knee_link").xpos
    ankle = d.body(f"{side}_ankle_pitch_link").xpos
    feet = [d.geom_xpos[g] for g in range(m.ngeom)
            if (m.geom(g).name or "").startswith(f"{side}_foot") and m.geom(g).name.endswith("_collision")]
    radius = max(m.geom_size[g][0] for g in range(m.ngeom) if (m.geom(g).name or "").startswith(f"{side}_foot"))
    sole = min(p[2] for p in feet) - radius
    xs = [p[0] - ankle[0] for p in feet]
    pelvis = d.body(M.PELVIS).xpos
    return LegGeometry(
        thigh=float(np.hypot(hip[0] - knee[0], hip[2] - knee[2])),
        shank=float(np.hypot(knee[0] - ankle[0], knee[2] - ankle[2])),
        ankle_height=float(ankle[2] - sole), toe=float(max(xs)), heel=float(-min(xs)),
        hip_height=float(hip[2] - sole), hip_x=float(hip[0] - pelvis[0]))


def _sign(side):
    # The left pitch axes point along +y, the right ones along -y (MJCF). A positive left angle
    # turns the leg backwards; the same motion on the right side has the opposite sign.
    return 1.0 if side == "left" else -1.0


def fk_sagittal(geom, hip, knee, ankle, side="left"):
    """Knee and ankle points (x forward, z up) relative to the hip pitch axis, and the foot pitch."""
    s = _sign(side)
    q1, q2, q3 = s * hip, s * knee, s * ankle
    k = np.array([-geom.thigh * np.sin(q1), -geom.thigh * np.cos(q1)])
    a = k + np.array([-geom.shank * np.sin(q1 + q2), -geom.shank * np.cos(q1 + q2)])
    return k, a, s * (q1 + q2 + q3)


def ik_sagittal(geom, dx, dz, side="left"):
    """Joint angles that put the ankle at (dx, dz) from the hip axis with a flat foot."""
    r2 = dx * dx + dz * dz
    c = (r2 - geom.thigh ** 2 - geom.shank ** 2) / (2 * geom.thigh * geom.shank)
    if c > 1.0 + 1e-12:
        raise ValueError(f"ankle out of reach: {np.sqrt(r2):.4f} m > {geom.thigh + geom.shank:.4f} m")
    q2 = float(np.arccos(np.clip(c, -1.0, 1.0)))
    beta = np.arctan2(-dx, -dz)
    q1 = float(beta - np.arctan2(geom.shank * np.sin(q2), geom.thigh + geom.shank * np.cos(q2)))
    q3 = -(q1 + q2)
    s = _sign(side)
    return s * q1, s * q2, s * q3


def crouch(geom, drop, side="left"):
    """Angles that lower the hip by `drop` m and keep the ankle under the hip."""
    return ik_sagittal(geom, 0.0, -(geom.thigh + geom.shank - drop), side)


# ----------------------------------------------------------------------------- parallel ankle
def ankle_from_motors(theta_a, theta_b, k_pitch, k_roll):
    """Manual, "Parallel Ankle": pitch = (A - B) / (2 k_pitch), roll = -(A + B) / (2 k_roll).

    k_pitch = d / r and k_roll = c / (2 r) in the manual's symbols (radius r, pivot distance d,
    bar length c), for equal radii.
    """
    return (theta_a - theta_b) / (2 * k_pitch), -(theta_a + theta_b) / (2 * k_roll)


def motors_from_ankle(pitch, roll, k_pitch, k_roll):
    """The inverse map: A = k_pitch pitch - k_roll roll, B = -k_pitch pitch - k_roll roll."""
    return k_pitch * pitch - k_roll * roll, -k_pitch * pitch - k_roll * roll


def ankle_jacobian(k_pitch, k_roll):
    """d(pitch, roll) / d(A, B), a constant matrix for the linear map."""
    return np.array([[1 / (2 * k_pitch), -1 / (2 * k_pitch)], [-1 / (2 * k_roll), -1 / (2 * k_roll)]])


def motor_torques(tau_pitch, tau_roll, k_pitch, k_roll):
    """Motor torques for joint torques: tau_motor = J^T tau_joint (same power on both sides)."""
    return ankle_jacobian(k_pitch, k_roll).T @ np.array([tau_pitch, tau_roll])


def joint_limits_from_motors(motor_torque, motor_speed, k_pitch, k_roll):
    """Largest pure pitch and pure roll torque and speed when each motor has the given limits."""
    # Pure pitch: A = -B, so each motor gives tau_m and tau_pitch = 2 k_pitch tau_m.
    # Pure roll: A = B, so tau_roll = 2 k_roll tau_m. Speeds scale with the inverse factors.
    return dict(pitch_torque=2 * k_pitch * motor_torque, roll_torque=2 * k_roll * motor_torque,
                pitch_speed=motor_speed / k_pitch, roll_speed=motor_speed / k_roll)


# ----------------------------------------------------------------------------- static torques
def foot_jacobian(m, d, side):
    """6 x nv Jacobian of the foot body origin: linear rows, then angular rows (world frame)."""
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacBody(m, d, jp, jr, m.body(M.FOOT_BODY[side]).id)
    return np.vstack([jp, jr])


def static_torques(m, d, stance=("left",)):
    """Joint torques and foot wrenches that hold the pose in `d` still (no velocity).

    Equilibrium: qfrc_bias = tau + sum_feet J^T w. The six rows of the free joint carry no
    motor, so they fix the foot wrenches. Two feet give 12 unknowns for 6 rows; the function
    takes the least-norm solution. Returns (tau over all dofs, wrench of each stance foot).
    """
    d = _copy(m, d)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    jac = np.vstack([foot_jacobian(m, d, s) for s in stance])
    w = np.linalg.lstsq(jac[:, :6].T, d.qfrc_bias[:6], rcond=None)[0]
    tau = d.qfrc_bias - jac.T @ w
    return tau, {s: w[6 * i:6 * i + 6] for i, s in enumerate(stance)}


def _copy(m, d):
    out = mujoco.MjData(m)
    out.qpos[:], out.qvel[:] = d.qpos, d.qvel
    return out


def place_on_foot(m, d, side="left", height=0.0):
    """Moves the free joint so that the given foot is flat and its origin is at (0, y, height)."""
    d.qpos[:3], d.qpos[3:7] = 0.0, (1.0, 0.0, 0.0, 0.0)
    mujoco.mj_kinematics(m, d)
    foot = m.body(M.FOOT_BODY[side]).id
    r_f, p_f = d.xmat[foot].reshape(3, 3), d.xpos[foot].copy()
    r_b = r_f.T  # base rotation that makes the foot rotation the identity
    target = np.array([0.0, p_f[1], height])
    p_b = target - r_b @ p_f
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, r_b.flatten())
    d.qpos[:3], d.qpos[3:7] = p_b, quat
    mujoco.mj_kinematics(m, d)
    return d


def potential_energy(m, d):
    """Gravity potential energy sum(m g z) of all bodies, in J."""
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    return float(np.sum(m.body_mass * M.G * d.xipos[:, 2]))


def energy_torques(m, qpos, side, joints, step=1e-6):
    """Holding torque of each joint as the slope dV/dq with the stance foot fixed (no Jacobian)."""
    d = mujoco.MjData(m)
    out = {}
    for name in joints:
        i = M.qpos_index(m, name)
        v = []
        for h in (step, -step):
            d.qpos[:] = qpos
            d.qpos[i] += h
            place_on_foot(m, d, side)
            v.append(potential_energy(m, d))
        out[name] = (v[0] - v[1]) / (2 * step)
    return out
