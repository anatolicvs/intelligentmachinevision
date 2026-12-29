"""Standing balance of Asimov 1: the ankle spring, the support box, the capture point and LQR.

Four ideas, smallest model first:

1. A standing body is an upside-down pendulum on its ankles. Gravity acts like a spring with a
   negative constant m g h. A PD ankle holds the body only if its spring is stronger:
   2 kp > m g h (`critical_ankle_stiffness`).
2. The ground can only push. So the centre of pressure stays inside the feet (`support_box`).
3. The linear inverted pendulum (LIP) moves its mass at a constant height h. Its capture point
   x + v / omega says where the centre of pressure must go to stop the mass. If that point is
   outside the feet, the robot must take a step (`capture_point`, `max_push_speed`).
4. LQR on the LIP picks the centre of pressure from the state. The feet clip it. A push test
   on this small model (`lip_max_push`) and on the full MuJoCo robot (`full_max_push`) is
   compared with the capture-point bound.
"""

import mujoco
import numpy as np
from scipy.linalg import solve_continuous_are

from . import model as M

FOOT_LINKS = ("ankle_pitch", "ankle_roll")  # bodies that turn with the foot about the ankle pitch axis


def critical_ankle_stiffness(m=None):
    """kp per ankle below which PD alone cannot hold the robot upright: m_above g h / 2.

    m_above is the mass above the ankle pitch axes, h the height of its centre above the axes.
    Returns (kp, m_above, h).
    """
    m = m or M.load()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    above = [b for b in range(1, m.nbody) if not any(s in m.body(b).name for s in FOOT_LINKS)]
    mass = float(sum(m.body_mass[b] for b in above))
    com = sum(m.body_mass[b] * d.xipos[b] for b in above) / mass
    h = float(com[2] - d.body("left_ankle_pitch_link").xpos[2])
    return mass * M.G * h / 2.0, mass, h


def support_box(m, d):
    """x and y extent of the foot contact spheres of both feet, and the centre of mass, in world frame."""
    pts = np.array([d.geom_xpos[g] for g in range(m.ngeom)
                    if (m.geom(g).name or "").endswith("_collision") and "_foot" in m.geom(g).name])
    com = d.subtree_com[m.body(M.PELVIS).id].copy()
    return dict(x=(float(pts[:, 0].min()), float(pts[:, 0].max())),
                y=(float(pts[:, 1].min()), float(pts[:, 1].max())), com=com.tolist())


def omega(h):
    """Natural rate of the LIP, sqrt(g / h), 1/s."""
    return float(np.sqrt(M.G / h))


def capture_point(x, v, h):
    """x + v / omega: where the centre of pressure must sit to bring the mass to rest."""
    return x + v / omega(h)


def max_push_speed(margin, h):
    """Largest speed that a fixed foot can absorb: omega times the distance from the mass to the edge."""
    return omega(h) * margin


def ankle_cop_limit(torque, mass):
    """Largest centre-of-pressure offset that ankle torque alone can make: tau / (m g)."""
    return torque / (mass * M.G)


# --------------------------------------------------------------------------------- LQR on the LIP
def lip_matrices(h):
    """x'' = omega^2 (x - p): state (x, v), input p (centre of pressure)."""
    w2 = M.G / h
    return np.array([[0.0, 1.0], [w2, 0.0]]), np.array([[0.0], [-w2]])


def lqr_gain(h, q=(1.0, 0.1), r=0.01):
    a, b = lip_matrices(h)
    p = solve_continuous_are(a, b, np.diag(q), np.array([[r]]))
    return (np.linalg.solve(np.array([[r]]), b.T @ p)).ravel()  # p = -K x


def simulate_lip(x0, v0, gain, h, p_min, p_max, dt=0.005, seconds=4.0):
    """LIP with p = clip(-K x). Returns the trajectory and True when the mass comes to rest."""
    w2 = M.G / h
    x, v, xs = x0, v0, []
    for _ in range(int(seconds / dt)):
        p = float(np.clip(-(gain[0] * x + gain[1] * v), p_min, p_max))
        v += dt * w2 * (x - p)
        x += dt * v
        xs.append(x)
        if abs(x) > 1.0:
            return np.array(xs), False
    return np.array(xs), abs(x) < 0.01 and abs(v) < 0.02


def bisect(ok, lo, hi, n=20):
    """Largest value in [lo, hi] for which ok(value) is True (ok is True at lo, False at hi)."""
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def lip_max_push(gain, h, p_min, p_max, direction=1.0):
    """Largest initial speed from x = 0 that the clipped LQR brings back to rest."""
    return bisect(lambda v: simulate_lip(0.0, direction * v, gain, h, p_min, p_max)[1], 0.0, 3.0)


# -------------------------------------------------------------------------------- full MuJoCo robot
def standing_model(kp, kd):
    """The upstream MJCF with position actuators at the home pose. kp, kd: number or joint dictionary."""
    return M.actuated(kp=kp, kd=kd)


def stand(m, push=(0.0, 0.0), pitch_rate=0.0, seconds=5.0, record=False):
    """Hold the home pose under PD, after a push of the whole robot (vx, vy in m/s).

    Returns (stood, info). stood is False when the pelvis drops below 0.45 m. info holds the
    lowest pelvis height, the time of the fall, and when record=True the pelvis and CoM traces.
    """
    d = mujoco.MjData(m)
    d.ctrl[:] = M.home_ctrl(m)
    d.qvel[0], d.qvel[1] = push
    d.qvel[4] = pitch_rate
    trace, low = [], np.inf
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        low = min(low, float(d.qpos[2]))
        if record:
            trace.append([d.time, *d.qpos[:3], *d.subtree_com[1]])
        if d.qpos[2] < 0.45:
            return False, dict(fall_time=float(d.time), lowest=low, trace=trace)
    return True, dict(fall_time=None, lowest=low, trace=trace)


def full_max_push(m, direction=(1.0, 0.0), hi=1.5, n=12):
    """Largest push speed (m/s) in the given direction after which the robot still stands."""
    u = np.asarray(direction, dtype=float)
    return bisect(lambda v: stand(m, push=tuple(v * u))[0], 0.0, hi, n)


def template_gain_dicts(m=None):
    """kp and kd of the mjlab template (10 Hz, damping ratio 2) for each joint, from its armature."""
    from .actuators import template_gains
    m = m or M.load()
    kp, kd = {}, {}
    for row in M.joint_table(m):
        kp[row["name"]], kd[row["name"]] = template_gains(row["armature"])
    return kp, kd


def ankle_case_model(k_ankle, k_other, kd_rule, contact_solref=None, timestep=None):
    """Standing model whose four ankle joints have stiffness k_ankle and all other joints k_other.

    kd_rule: a number (the same kd everywhere) or "ratio:0.05" (kd = 0.05 kp for each joint).
    contact_solref: time constant of the foot contacts (s); None keeps the MJCF value.
    """
    names = [r["name"] for r in M.joint_table(M.load())]
    kp = {n: (k_ankle if "_ankle_" in n else k_other) for n in names}
    if isinstance(kd_rule, str):
        ratio = float(kd_rule.split(":")[1])
        kd = {n: ratio * kp[n] for n in names}
    else:
        kd = {n: float(kd_rule) for n in names}
    m = M.actuated(kp=kp, kd=kd)
    if contact_solref is not None:
        for g in range(m.ngeom):
            if (m.geom(g).name or "").endswith("_collision") and "_foot" in m.geom(g).name:
                m.geom_solref[g] = (contact_solref, 1.0)
    if timestep is not None:
        m.opt.timestep = timestep
    return m


def critical_stiffness(case, lo=50.0, hi=400.0, n=10, pitch_rate=0.05):
    """Bisection for the smallest ankle stiffness that stands after a small pitch push.

    case: dict(k_other=None or number, kd_rule, contact_solref, timestep). k_other=None means
    every joint gets the same stiffness as the ankles. Returns (stands_at, falls_at).
    """
    def ok(k):
        other = k if case.get("k_other") is None else case["k_other"]
        m = ankle_case_model(k, other, case["kd_rule"], case.get("contact_solref"), case.get("timestep"))
        return stand(m, pitch_rate=pitch_rate)[0]
    assert ok(hi) and not ok(lo), "the bracket must contain the critical value"
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi, lo
