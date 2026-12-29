"""What a walking gait asks of the Asimov 1 motors.

The plan is the textbook linear inverted pendulum (LIP) walk: one foot on the ground at a time,
the centre of pressure at the middle of that foot, steps of length s every T seconds. The LIP
gives the path of the centre of mass in closed form. A numeric inverse kinematics puts the feet
on their targets and moves the pelvis until the centre of mass of the whole MuJoCo model sits on
the LIP path. Inverse dynamics then gives, at each instant, the joint torques and the joint
speeds. The stance foot carries the six rows of the free joint (one contact, so the wrench is
unique). These numbers are compared with the joint limits of the model and of the manual.

This is a plan, not a controller: nothing here keeps the robot upright in a simulation.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from . import kinematics as K
from . import model as M


@dataclass(frozen=True)
class Plan:
    step: float  # m, step length s (the walking speed is s / T)
    period: float  # s, time of one step T
    height: float  # m, centre-of-mass height of the LIP
    width: float  # m, lateral distance between the two foot origins
    cop: float  # m, centre of pressure ahead of the ankle roll body origin
    clearance: float = 0.05  # m, top height of the swing foot


def lip_sagittal(plan, t):
    """CoM position and speed relative to the stance CoP, symmetric orbit from -s/2 to +s/2."""
    tc = np.sqrt(plan.height / M.G)
    c, s_ = np.cosh(plan.period / tc), np.sinh(plan.period / tc)
    v0 = (plan.step / 2) * (1 + c) / (tc * s_)
    x0 = -plan.step / 2
    return x0 * np.cosh(t / tc) + tc * v0 * np.sinh(t / tc), x0 / tc * np.sinh(t / tc) + v0 * np.cosh(t / tc)


def lip_lateral(plan, t):
    """Distance of the CoM from the stance CoP towards the other foot: (w/2) cosh((t - T/2)/Tc) / cosh(T/(2 Tc))."""
    tc = np.sqrt(plan.height / M.G)
    a = (plan.width / 2) / np.cosh(plan.period / (2 * tc))
    return a * np.cosh((t - plan.period / 2) / tc)


def references(plan, steps=4, dt=0.005):
    """Time, stance side, CoM target (x, y) and both foot targets (x, y, z) for `steps` steps."""
    out = []
    n = int(round(plan.period / dt))
    for k in range(steps):
        stance = "left" if k % 2 == 0 else "right"
        sy = 1.0 if stance == "left" else -1.0
        px = k * plan.step  # stance foot origin x
        for i in range(n):
            t = i * dt
            x_rel, _ = lip_sagittal(plan, t)
            y_rel = lip_lateral(plan, t)
            com = (px + plan.cop + x_rel, sy * (plan.width / 2 - y_rel))
            u = t / plan.period
            phase = u - np.sin(2 * np.pi * u) / (2 * np.pi)  # cycloid: zero speed at both ends
            swing_x = (px - plan.step) + 2 * plan.step * phase
            swing_z = plan.clearance * 0.5 * (1 - np.cos(2 * np.pi * u))
            feet = {stance: (px, sy * plan.width / 2, 0.0), _other(stance): (swing_x, -sy * plan.width / 2, swing_z)}
            out.append(dict(t=k * plan.period + t, stance=stance, com=com, feet=feet))
    return out


def _other(side):
    return "right" if side == "left" else "left"


def leg_dofs(m):
    return [M.dof_index(m, n) for n in M.LEG_JOINTS]


def solve_pose(m, d, feet, com_xy, pelvis_z, foot_z0, iters=30):
    """Leg angles and pelvis x, y so that both feet are flat at their targets and the CoM is at com_xy.

    Pelvis height and orientation stay fixed. Newton steps with the foot Jacobians of MuJoCo.
    `foot_z0` is the height of the foot body origin when the sole touches the ground.
    """
    dofs = leg_dofs(m)
    qadr = [M.qpos_index(m, n) for n in M.LEG_JOINTS]
    d.qpos[2] = pelvis_z
    d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        err, rows = [], []
        for side in ("left", "right"):
            body = m.body(M.FOOT_BODY[side]).id
            target = np.array(feet[side]) + np.array([0.0, 0.0, foot_z0])
            err.append(target - d.xpos[body])
            r = d.xmat[body].reshape(3, 3)
            err.append(0.5 * (np.cross(r[:, 0], [1, 0, 0]) + np.cross(r[:, 1], [0, 1, 0]) + np.cross(r[:, 2], [0, 0, 1])))
            rows.append(K.foot_jacobian(m, d, side))
        com_err = np.asarray(com_xy) - d.subtree_com[1][:2]
        e = np.concatenate(err)
        jac = np.vstack(rows)[:, dofs]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(len(e)), e)  # damped least squares
        dq = np.clip(dq, -0.2, 0.2)
        for a, step in zip(qadr, dq):
            d.qpos[a] += step
        d.qpos[:2] += com_err  # the pelvis carries the CoM along
        if np.max(np.abs(e)) < 1e-7 and np.max(np.abs(com_err)) < 1e-6:
            break
    mujoco.mj_forward(m, d)
    return float(max(np.max(np.abs(e)), np.max(np.abs(com_err))))


def plan_trajectory(plan, steps=4, dt=0.005, m=None):
    """qpos over time for the plan, and the largest residual of the pose solver."""
    m = m or M.load()
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    foot_z0 = _foot_origin_height(m)
    pelvis_z = pelvis_height_for(m, plan.height)
    geom = K.leg_geometry(m)
    for side in ("left", "right"):  # start from a crouch: a straight knee is a singular pose
        for name, q in zip(("hip_pitch", "knee", "ankle_pitch"), K.crouch(geom, 0.04, side)):
            d.qpos[M.qpos_index(m, f"{side}_{name}_joint")] = q
    refs = references(plan, steps, dt)
    qs, worst = [], 0.0
    for r in refs:
        worst = max(worst, solve_pose(m, d, r["feet"], r["com"], pelvis_z, foot_z0))
        qs.append(d.qpos.copy())
    return refs, np.array(qs), worst


def _foot_origin_height(m):
    """Height of the ankle roll body origin above the sole when the foot is flat (zero pose)."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    geom = K.leg_geometry(m)
    sole = d.body("left_ankle_pitch_link").xpos[2] - geom.ankle_height
    return float(d.body(M.FOOT_BODY["left"]).xpos[2] - sole)


def pelvis_height_for(m, com_height):
    """Pelvis height at which the CoM of the crouched home pose is `com_height` above the sole."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    geom = K.leg_geometry(m)
    sole = d.body("left_ankle_pitch_link").xpos[2] - geom.ankle_height
    return float(d.qpos[2] + com_height - (d.subtree_com[1][2] - sole))


def finite_differences(m, qs, dt):
    """qvel and qacc of a qpos sequence (central differences; the free joint through mj_differentiatePos)."""
    n = len(qs)
    v = np.zeros((n, m.nv))
    for i in range(1, n - 1):
        mujoco.mj_differentiatePos(m, v[i], 2 * dt, qs[i - 1], qs[i + 1])
    v[0], v[-1] = v[1], v[-2]
    a = np.gradient(v, dt, axis=0)
    return v, a


def foot_box(m, side="left"):
    """x and y range of the four contact sphere centres in the frame of the ankle roll body."""
    b = m.body(M.FOOT_BODY[side]).id
    pts = np.array([m.geom_pos[g] for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]])
    return (float(pts[:, 0].min()), float(pts[:, 0].max())), (float(pts[:, 1].min()), float(pts[:, 1].max()))


def demand(plan, steps=4, dt=0.005, m=None, guard=3):
    """Joint torques and speeds along the plan, by inverse dynamics with one stance foot.

    Only the middle steps count: the first starts from rest and the last ends the finite
    differences. Samples within `guard` steps of a foot switch are left out: the plan switches
    feet in one instant (no double support), so the finite differences jump there. Returns per joint the largest |torque| and |speed| and the angle range (the
    range over stance phases apart), the largest offset of the full-body centre of pressure from
    the LIP point, the share of samples whose centre of pressure lies inside the box of the foot
    contact spheres, and the pose-solver residual. `reachable` is False when the legs cannot reach
    the feet (residual above 1e-5 m); the other numbers are then left out.
    """
    m = m or M.load()
    refs, qs, worst = plan_trajectory(plan, steps, dt, m)
    out = dict(step=plan.step, period=plan.period, speed=plan.step / plan.period, residual=worst,
               reachable=bool(worst < 1e-5), joints={})
    if not out["reachable"]:
        return out
    v, a = finite_differences(m, qs, dt)
    m_nc = _no_contact(m)
    d = mujoco.MjData(m_nc)
    n = int(round(plan.period / dt))
    dz = -_foot_origin_height(m)
    (bx, by) = foot_box(m)
    rows = []
    for i in range(n, len(qs) - n):
        if min(i % n, n - i % n) < guard:
            continue
        d.qpos[:], d.qvel[:], d.qacc[:] = qs[i], v[i], a[i]
        mujoco.mj_inverse(m_nc, d)
        side = refs[i]["stance"]
        jac = K.foot_jacobian(m_nc, d, side)
        w = np.linalg.solve(jac[:, :6].T, d.qfrc_inverse[:6])
        t = d.qfrc_inverse - jac.T @ w
        o = d.xpos[m_nc.body(M.FOOT_BODY[side]).id]
        f, mom = w[:3], w[3:]
        cop = np.array([o[0] + (dz * f[0] - mom[1]) / f[2], o[1] + (mom[0] + dz * f[1]) / f[2]])
        local = cop - o[:2]  # the plan keeps the feet parallel to the x axis
        inside = bx[0] <= local[0] <= bx[1] and by[0] <= local[1] * (1 if side == "left" else -1) <= by[1]
        rows.append((side, t[6:], v[i, 6:], qs[i, 7:], local - np.array([plan.cop, 0.0]), inside, i * dt))
    names = [m.joint(j).name for j in range(1, m.njnt)]
    tau = np.array([r[1] for r in rows])
    spd = np.array([r[2] for r in rows])
    q = np.array([r[3] for r in rows])
    cop = np.array([r[4] for r in rows])
    stance = np.array([r[0] for r in rows])
    inside = np.array([r[5] for r in rows])
    for i, name in enumerate(names):
        j = m.joint(name).id
        lo, hi = float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1])
        mine = stance == name.split("_")[0] if name.split("_")[0] in ("left", "right") else np.ones(len(rows), bool)
        out["joints"][name] = dict(
            torque=float(np.abs(tau[:, i]).max()), speed=float(np.abs(spd[:, i]).max()),
            q_min=float(q[:, i].min()), q_max=float(q[:, i].max()),
            stance_q_min=float(q[mine, i].min()), stance_q_max=float(q[mine, i].max()),
            in_range=bool(q[:, i].min() >= lo - 1e-9 and q[:, i].max() <= hi + 1e-9),
            stance_in_range=bool(q[mine, i].min() >= lo - 1e-9 and q[mine, i].max() <= hi + 1e-9))
    out["cop_offset_max"] = [float(np.abs(cop[:, 0]).max()), float(np.abs(cop[:, 1]).max())]
    out["cop_x_range"] = [float(cop[:, 0].min() + plan.cop), float(cop[:, 0].max() + plan.cop)]
    out["foot_box_x"] = list(bx)
    out["cop_inside_share"] = float(inside.mean())
    out["samples"] = len(rows)
    out["series"] = dict(t=np.array([r[6] for r in rows]), tau=tau, speed=spd, names=names, stance=stance.tolist(),
                         cop=cop + np.array([plan.cop, 0.0]))
    return out


def _no_contact(m):
    m2 = mujoco.MjModel.from_xml_path(str(M.mjcf_path()))
    m2.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT  # no contact and no joint-limit force
    return m2
