"""Tests of lesson 06 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: Newton's USD importer (the drive values in SI), Newton runs of a SimpleRobot wheel with the solvers
Featherstone (an explicit drive) and MuJoCo C (implicitfast), closed forms of the spring-damper, and the eigenvalues
of one explicit step. The robot comes from lesson 05 (course.load and course.sibling).
"""

import math

import numpy as np
import pytest

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
L05 = helpers.L05
I_WHEEL = helpers.wheel_inertia()
DEG = math.pi / 180.0


def closed_step(t, wn, zeta, target):
    wd = wn * math.sqrt(1 - zeta * zeta)
    return target * (1 - np.exp(-zeta * wn * t) * (np.cos(wd * t) + zeta / math.sqrt(1 - zeta * zeta) * np.sin(wd * t)))


# ---------------------------------------------------------------- Ex 1: the unit of a gain
def arm_stage():
    robot = L05.parse_urdf(L05.arm_urdf())
    return L05.convert(robot, None, helpers.SOLUTION_05.usd_joint, helpers.SOLUTION_05.mass_spec, floating=False)


def test_ex1_drive_si_equals_newtons_importer(mod, rng):
    for _ in range(4):
        stage = arm_stage()
        values = {"yaw": ("angular", {"stiffness": rng.uniform(0.1, 5000), "damping": rng.uniform(0.0, 500),
                                      "target_pos": rng.uniform(-90, 90), "target_vel": rng.uniform(-100, 100),
                                      "max_force": rng.uniform(1, 300)}),
                  "pitch": ("angular", {"stiffness": rng.uniform(0.1, 50), "damping": rng.uniform(0.0, 5)}),
                  "slide": ("linear", {"stiffness": rng.uniform(1, 1e4), "damping": rng.uniform(0.0, 100),
                                       "target_pos": rng.uniform(-0.01, 0.03), "max_force": rng.uniform(1, 50)})}
        prims = {j: helpers.drive_on_joint(stage, f"/arm/joints/{j}", kind, v) for j, (kind, v) in values.items()}
        for joint, prim in prims.items():
            ours = mod.drive_si(prim)
            newton = helpers.newton_drive(stage, joint)
            assert ours["kind"] == values[joint][0]
            for key in ("stiffness", "damping", "target_pos", "target_vel"):
                assert ours[key] == pytest.approx(newton[key], rel=1e-5, abs=1e-6), (joint, key)
            if math.isinf(ours["max_force"]):
                assert newton["max_force"] > 1e30, joint
            else:
                assert ours["max_force"] == pytest.approx(newton["max_force"], rel=1e-6), joint


def test_ex1_the_values_of_the_course_pages(mod):
    """SIM building/01: damping 10,000 and 50 degrees per second. GFR twin/02: the elbow table of the H1."""
    stage = helpers.simple_robot_stage(floating=False)          # keep the stage: a prim needs its stage alive
    prim = helpers.add_drive(stage, "Rear_Left_Joint", damping=10000.0, target_vel=50.0)
    si = mod.drive_si(prim)
    assert si["damping"] == pytest.approx(10000.0 * 180 / math.pi) == pytest.approx(5.7296e5, rel=1e-4)
    assert si["target_vel"] == pytest.approx(0.8726646, rel=1e-6)
    usd = mod.usd_gains(40.0, 10.0, 0.52, 100.0)
    assert usd["stiffness"] == pytest.approx(0.698132, abs=5e-7)
    assert usd["damping"] == pytest.approx(0.174533, abs=5e-7)
    assert usd["target_pos"] == pytest.approx(29.79, abs=5e-3)
    assert usd["target_vel"] == pytest.approx(5729.58, abs=5e-3)


def test_ex1_source_pitfall_the_h1_printout_holds_truncated_per_degree_gains(mod):
    """GFR twin/03 prints 149.54197693 for a hip joint whose Isaac Lab stiffness is 150. Newton reads a stored
    2.61 per degree as that value: the per-degree number of the asset lost its digits after 2.61."""
    exact = mod.usd_gains(150.0, 5.0, 0.0, 0.0)
    assert exact["stiffness"] == pytest.approx(2.6179939, rel=1e-7)
    stage = helpers.rig_stage("Front_Left_Joint", stiffness=2.61, damping=0.087)
    newton = helpers.newton_drive(stage, "Front_Left_Joint")
    assert newton["stiffness"] == pytest.approx(149.54197693, rel=1e-6)
    assert newton["damping"] == pytest.approx(4.98473263, rel=1e-6)
    assert mod.drive_si(stage.GetPrimAtPath("/SimpleRobot/joints/Front_Left_Joint"))["stiffness"] == \
        pytest.approx(149.54197693, rel=1e-6)
    assert (newton["stiffness"] - 150.0) / 150.0 == pytest.approx(-0.00305, abs=1e-4)


# ---------------------------------------------------------------- Ex 2: a position drive is a spring
def test_ex2_pd_gains_give_the_eigenvalues_of_the_spring(mod, rng):
    for _ in range(10):
        inertia, wn, zeta = rng.uniform(0.01, 10), rng.uniform(1, 300), rng.uniform(0.0, 0.99)
        kp, kd = mod.pd_gains(inertia, wn, zeta)
        lam = np.linalg.eigvals(np.array([[0.0, 1.0], [-kp / inertia, -kd / inertia]]))
        assert abs(lam[0]) == pytest.approx(wn, rel=1e-9)
        assert -lam[0].real / abs(lam[0]) == pytest.approx(zeta, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("zeta", [0.1, 0.2, 0.5])
def test_ex2_step_metrics_on_the_closed_form(mod, zeta):
    t = np.arange(1, 20001) * 1e-4
    q = closed_step(t, 10.0, zeta, 0.5)
    m = mod.step_metrics(t, q, 0.5)
    assert m["overshoot"] == pytest.approx(math.exp(-math.pi * zeta / math.sqrt(1 - zeta * zeta)), rel=1e-4)
    assert m["period"] == pytest.approx(2 * math.pi / (10.0 * math.sqrt(1 - zeta * zeta)), rel=1e-5)
    assert m["zeta"] == pytest.approx(zeta, rel=1e-3) and m["wn"] == pytest.approx(10.0, rel=1e-4)


@pytest.fixture(scope="module")
def step_runs():
    """Position steps of 30 degrees on the front left wheel, wn = 10 rad/s, zeta = 0.2, built with the solution."""
    sol = course.load(course.lesson_dir(__file__), "solution")
    kp, kd = sol.pd_gains(I_WHEEL, 10.0, 0.2)
    usd = sol.usd_gains(kp, kd, 30 * DEG, 0.0)
    stage = helpers.rig_stage("Front_Left_Joint", stiffness=usd["stiffness"], damping=usd["damping"],
                              target_pos=usd["target_pos"])
    return {"featherstone": helpers.run_rig(stage, "Front_Left_Joint", "featherstone", 1.2, 2.5e-4),
            "mujoco": helpers.run_rig(stage, "Front_Left_Joint", "mujoco", 1.2, 1e-3)}


def test_ex2_newton_featherstone_is_the_spring_of_the_closed_form(mod, step_runs):
    """Semi-implicit Euler at wn dt = 0.0025 changes zeta by about zeta * wn * dt / 2 and wn by far less."""
    r = step_runs["featherstone"]
    m = mod.step_metrics(r["t"], r["q"], 30 * DEG)
    assert m["wn"] == pytest.approx(10.0, rel=2e-3)
    assert m["zeta"] == pytest.approx(0.2, rel=5e-3)
    assert np.max(np.abs(r["q"] - closed_step(r["t"], 10.0, 0.2, 30 * DEG))) < 2e-3 * 30 * DEG


def test_ex2_mujoco_follows_the_same_spring(mod, step_runs):
    r = step_runs["mujoco"]
    m = mod.step_metrics(r["t"], r["q"], 30 * DEG)
    assert m["wn"] == pytest.approx(10.0, rel=5e-3) and m["zeta"] == pytest.approx(0.2, rel=1e-2)


# ---------------------------------------------------------------- Ex 3: a velocity drive is a damper
def test_ex3_velocity_step_closed_forms(mod):
    t = np.linspace(0.0, 1.0, 2001)
    free = mod.velocity_step(t, 2.0, 8.0, 3.0)
    assert np.allclose(free, 3.0 * (1 - np.exp(-4.0 * t)), atol=1e-12)
    sat = mod.velocity_step(t, 2.0, 8.0, 3.0, max_force=6.0)
    knee = (3.0 - 6.0 / 8.0) * 2.0 / 6.0                       # 0.75 s: the drive leaves the torque limit
    ramp = t < knee
    assert np.allclose(sat[ramp], 3.0 * t[ramp], atol=1e-12)    # max_force / inertia = 3 rad/s^2
    assert np.allclose(np.diff(sat) >= -1e-12, True) and sat[-1] == pytest.approx(3.0 - 0.75 * math.exp(-1.0),
                                                                                   rel=1e-9)
    assert mod.velocity_step(np.array([knee - 1e-9, knee + 1e-9]), 2.0, 8.0, 3.0, 6.0) == pytest.approx(
        [2.25, 2.25], abs=1e-6)


@pytest.fixture(scope="module")
def velocity_runs():
    """A velocity step of 2 rad/s on the rear left wheel: time constant 25 ms, torque limit 10 I N m."""
    kd, w, tau_max = 40.0 * I_WHEEL, 2.0, 10.0 * I_WHEEL
    stage = helpers.rig_stage("Rear_Left_Joint", damping=kd * DEG, target_vel=w / DEG, max_force=tau_max)
    return {"kd": kd, "w": w, "tau_max": tau_max,
            "mujoco": helpers.run_rig(stage, "Rear_Left_Joint", "mujoco", 0.4, 1e-4),
            "featherstone": helpers.run_rig(stage, "Rear_Left_Joint", "featherstone", 0.4, 1e-4)}


def test_ex3_mujoco_follows_the_saturated_closed_form(mod, velocity_runs):
    """MuJoCo C (implicitfast) honors the torque limit. Its implicit damping slows the ramp by the factor
    I / (I + h kd) = 1 / 1.004 here, so the rate stays within 1 % of the target speed of the closed form."""
    v = velocity_runs
    r = v["mujoco"]
    closed = mod.velocity_step(r["t"], I_WHEEL, v["kd"], v["w"], v["tau_max"])
    assert np.max(np.abs(r["qd"] - closed)) < 0.01 * v["w"]


def test_ex3_featherstone_ignores_the_torque_limit(mod, velocity_runs):
    """Featherstone does not support joint_effort_limit: the wheel follows the free exponential, and each step
    multiplies the error by the explicit factor."""
    v = velocity_runs
    r = v["featherstone"]
    f = mod.explicit_damper_factor(I_WHEEL, v["kd"], r["dt"])
    n = np.arange(1, len(r["t"]) + 1)
    assert np.allclose(r["qd"], v["w"] * (1 - f ** n), rtol=1e-4, atol=1e-5)
    assert np.max(np.abs(r["qd"] - mod.velocity_step(r["t"], I_WHEEL, v["kd"], v["w"]))) < 0.005 * v["w"]


def test_ex3_source_pitfall_the_course_damping_is_stable_only_implicitly(mod):
    """SIM building/01 picks a damping of 10,000 for stability. That holds for an implicit drive. One explicit step
    at 480 Hz multiplies the error by 1 - h kd / I = -152.7 on the SimpleRobot wheel."""
    kd = 10000.0 * 180 / math.pi
    h = 1.0 / 480.0
    f = mod.explicit_damper_factor(I_WHEEL, kd, h)
    assert f == pytest.approx(1 - h * kd / I_WHEEL) and f < -100
    stage = helpers.rig_stage("Rear_Left_Joint", damping=10000.0, target_vel=50.0)
    w = 50.0 * DEG
    explicit = helpers.run_rig(stage, "Rear_Left_Joint", "featherstone", 4 * h, h)["qd"]
    assert explicit == pytest.approx([w * (1 - f ** n) for n in (1, 2, 3, 4)], rel=1e-3)
    implicit = helpers.run_rig(stage, "Rear_Left_Joint", "mujoco", 10 * h, h)["qd"]
    assert implicit[-1] == pytest.approx(w, rel=1e-4) and np.all(np.abs(implicit) < 1.01 * w)
    euler = helpers.run_rig(stage, "Rear_Left_Joint", "mujoco_euler", 2 * h, h)["qd"]
    assert abs(euler[1]) > 100 * w                              # MuJoCo's explicit Euler blows up as well


@pytest.mark.slow
def test_ex3_the_simple_robot_drives_at_omega_times_r():
    """The course drive on both rear wheels moves the SimpleRobot forward. Rolling without slip gives
    v = omega r = 0.8727 rad/s * 0.375 m; a wheel that slips gives less."""
    run = helpers.drive_robot(3.0)
    last = slice(-int(1.0 / run["dt"]), None)
    w, v = float(np.mean(run["wheel_rate"][last])), float(np.mean(run["speed"][last]))
    assert w == pytest.approx(50.0 * DEG, rel=1e-3)
    assert 0.0 < v <= w * run["wheel_radius"] * 1.001


# ---------------------------------------------------------------- Extension: a stiff drive at a coarse step
@pytest.mark.parametrize("zeta", [0.0, 0.2, 0.7, 1.0])
def test_ext_radius_crosses_1_at_the_closed_form_boundary(mod, zeta):
    """The step matrix has trace 2 - 2 zeta x - x^2 and determinant 1 - 2 zeta x (x = wn h). It is stable while
    x^2 + 4 zeta x < 4 and zeta x < 1."""
    x_star = min(-2 * zeta + 2 * math.sqrt(zeta * zeta + 1), 1 / zeta if zeta > 0 else math.inf)
    h = 0.01
    if zeta == 0.0:
        assert mod.explicit_pd_radius(0.99 * x_star / h, zeta, h) == pytest.approx(1.0, abs=1e-9)
    else:
        assert mod.explicit_pd_radius(0.99 * x_star / h, zeta, h) < 1.0
    assert mod.explicit_pd_radius(1.01 * x_star / h, zeta, h) > 1.0


def test_ext_featherstone_diverges_where_the_radius_says(mod):
    """The wheel of the rig with zeta = 0.2: wn h just below and just above the boundary of the closed form."""
    h, zeta = 1e-3, 0.2
    x_star = -2 * zeta + 2 * math.sqrt(zeta * zeta + 1)
    growth = {}
    for factor in (0.97, 1.03):
        wn = factor * x_star / h
        kp, kd = mod.pd_gains(I_WHEEL, wn, zeta)
        stage = helpers.rig_stage("Front_Left_Joint", stiffness=kp * DEG, damping=kd * DEG, target_pos=10.0)
        q = helpers.run_rig(stage, "Front_Left_Joint", "featherstone", 300 * h, h)["q"]
        e = np.abs(q - 10 * DEG)
        growth[factor] = (float(np.max(e[-20:])), mod.explicit_pd_radius(wn, zeta, h))
    assert growth[0.97][1] < 1.0 < growth[1.03][1]
    assert growth[0.97][0] < 10 * DEG and growth[1.03][0] > 100 * DEG


def implicit_damper_boundary(zeta: float) -> float:
    """wn h where a step with an implicit damper and an explicit spring (MuJoCo implicitfast) turns unstable.
    One step: v' = (v - wn x q) / (1 + 2 zeta x), q' = q + h v'. Its determinant is 1 / (1 + 2 zeta x) < 1; the
    condition 1 + trace + det > 0 gives x^2 - 4 zeta x - 4 < 0."""
    return 2 * zeta + 2 * math.sqrt(zeta * zeta + 1)


def test_ext_natural_frequency_300_at_60_hz(mod):
    """GFR usd/04 sets Natural Frequency 300. As rad/s at a 60 Hz step, wn h = 5. An explicit drive diverges for
    every damping ratio. MuJoCo implicitfast makes only the damper implicit: it diverges at zeta 0.7 and holds at
    zeta 2. XPBD solves the drive as a constraint and holds it."""
    h, target = 1.0 / 60.0, 10 * DEG
    for zeta in (0.005, 0.2, 0.7, 1.0):
        assert mod.explicit_pd_radius(300.0, zeta, h) > 1.0
    runs = {}
    for zeta in (0.7, 2.0):
        kp, kd = mod.pd_gains(I_WHEEL, 300.0, zeta)
        stage = helpers.rig_stage("Front_Left_Joint", stiffness=kp * DEG, damping=kd * DEG, target_pos=10.0)
        for solver in ("mujoco", "xpbd"):
            runs[(solver, zeta)] = helpers.run_rig(stage, "Front_Left_Joint", solver, 1.0, h)["q"]
    assert 300.0 * h > implicit_damper_boundary(0.7) and abs(runs[("mujoco", 0.7)][-1]) > 100 * target
    assert 300.0 * h < implicit_damper_boundary(2.0) and abs(runs[("mujoco", 2.0)][-1] - target) < 1e-3
    assert abs(runs[("xpbd", 0.7)][-1] - target) < 1e-3 and np.max(np.abs(runs[("xpbd", 0.7)])) < 2 * target
