"""Tests of the Asimov 1 lesson. Each formula card of the README has at least one test here.

Run from the repository root:

    pixi run --frozen -e pora python -m pytest -q integrations/asimov_1

Three kinds of tests: the formulas against an independent computation, the upstream MuJoCo
model, and the results files against the code. The last two kinds need the submodule
third_party/asimov-1 and skip without it.
"""

import json
import math
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import pytest

from integrations.asimov_1 import actuators as A
from integrations.asimov_1 import balance as B
from integrations.asimov_1 import gait as G
from integrations.asimov_1 import kinematics as K
from integrations.asimov_1 import model as M

HERE = Path(__file__).resolve().parents[1]
needs_model = pytest.mark.skipif(not M.upstream_available(), reason="the submodule third_party/asimov-1 is not there")


def results(name):
    p = HERE / "results" / f"{name}.json"
    if not p.exists():
        pytest.skip(f"results/{name}.json is missing: run the experiments")
    return json.loads(p.read_text())


def ode_step_response(inertia, kp, kd, seconds=4.0, dt=1e-4):
    """I q'' = kp (1 - q) - kd q', integrated with small steps. Independent of actuators.py."""
    q, v, out = 0.0, 0.0, []
    for _ in range(int(seconds / dt)):
        v += dt * (kp * (1.0 - q) - kd * v) / inertia
        q += dt * v
        out.append(q)
    return np.array(out)


# ------------------------------------------------------------------- card: damping ratio, overshoot
@pytest.mark.parametrize("inertia,kp,kd", [(0.7292, 65.0, 5.0), (2.6018, 65.0, 5.0), (0.1519, 65.0, 5.0)])
def test_overshoot_formula_matches_ode(inertia, kp, kd):
    zeta = A.damping_ratio(kp, kd, inertia)
    q = ode_step_response(inertia, kp, kd)
    assert q.max() - 1.0 == pytest.approx(A.overshoot(zeta), abs=2e-3)
    wn = A.natural_frequency(kp, inertia)
    assert np.argmax(q) * 1e-4 == pytest.approx(math.pi / (wn * math.sqrt(1 - zeta ** 2)), abs=2e-3)


def test_no_overshoot_above_critical_damping():
    assert A.overshoot(1.0) == 0.0
    assert ode_step_response(0.05, 65.0, 5.0).max() <= 1.0 + 1e-9


def test_step_metrics_uses_the_target():
    t = np.linspace(0.0, 1.0, 101)
    q = 1.0 - np.exp(-3 * t) * np.cos(10 * t)  # first peak above 1, slow tail
    m = A.step_metrics(t, q, 1.0)
    assert m["overshoot"] == pytest.approx(q.max() - 1.0)


# ---------------------------------------------------------------------------- card: template gains
def test_template_gains_and_true_damping():
    a = 0.0339552
    kp, kd = A.template_gains(a)
    w = 2 * math.pi * 10.0
    assert kp == pytest.approx(a * w * w) and kd == pytest.approx(2 * 2.0 * a * w)
    assert A.damping_ratio(kp, kd, a) == pytest.approx(2.0)  # the template sees the armature alone
    assert A.damping_ratio(kp, kd, 0.1519) == pytest.approx(A.true_damping_of_template(a, 0.1519))


def test_action_scale():
    assert A.action_scale(40.0, 100.0) == pytest.approx(0.12)
    assert A.action_scale(40.0, 100.0, 0.25) == pytest.approx(0.10)


# ---------------------------------------------------------------------------- card: torque-speed
def test_torque_speed_curve():
    effort, sat, vmax = 40.0, 120.0, 12.57
    corner = A.corner_speed(effort, sat, vmax)
    w = np.array([0.0, corner, 0.5 * (corner + vmax), vmax])
    top, bottom = A.torque_speed_limits(w, effort, sat, vmax)
    assert top[0] == effort and top[1] == pytest.approx(effort)
    assert top[2] == pytest.approx(sat * (1 - w[2] / vmax)) and top[3] == pytest.approx(0.0)
    assert bottom[0] == -effort  # braking: the full effort stays available


# ------------------------------------------------------------------------------ card: delayed PD
@pytest.mark.parametrize("delay", range(0, 7))
def test_spectral_radius_predicts_growth(delay):
    inertia, kp, kd, dt = 0.1519, 134.05, 8.534, 0.005
    rho = A.spectral_radius(A.pd_delay_matrix(inertia, kp, kd, dt, delay))
    q = A.simulate_pd_delay(inertia, kp, kd, dt, delay, steps=1200)
    late, early = np.abs(q[-200:]).max(), np.abs(q[-400:-200]).max()
    assert (rho < 1) == (late < early)
    if 0.9 < rho < 1.1:
        assert late / early == pytest.approx(rho ** 200, rel=0.3)


def test_pd_matrix_without_delay_is_semi_implicit_euler():
    a = A.pd_delay_matrix(2.0, 10.0, 1.0, 0.01, 0)
    x = np.array([0.1, 0.0])
    v = 0.0 + 0.01 * (-(10.0 * 0.1) / 2.0)
    assert a @ x == pytest.approx([0.1 + 0.01 * v, v])


# ----------------------------------------------------------------------------- card: ankle map
def test_ankle_map_round_trip_and_power():
    kp_, kr = 2.019, 0.8
    pitch, roll = 0.2, -0.05
    a, b = K.motors_from_ankle(pitch, roll, kp_, kr)
    assert K.ankle_from_motors(a, b, kp_, kr) == pytest.approx((pitch, roll))
    tau = np.array([7.0, -38.0])
    tm = K.motor_torques(*tau, kp_, kr)
    wm = np.array([0.3, -0.7])  # any motor speed
    wj = K.ankle_jacobian(kp_, kr) @ wm
    assert tm @ wm == pytest.approx(tau @ wj)  # the same power on both sides


def test_ankle_limits_from_motors():
    lim = K.joint_limits_from_motors(36.0, 9.32, 2.019, 0.8)
    assert lim["roll_torque"] == pytest.approx(57.6) and lim["pitch_torque"] == pytest.approx(145.368)


# ----------------------------------------------------------------- card: critical ankle stiffness
def pendulum_stands(kp, mass=34.0, h=0.63, kd=5.0, seconds=15.0, dt=1e-3):
    """Body on two PD ankles: I th'' = m g h sin th - 2 kp th - 2 kd th'. Independent of balance.py."""
    inertia = mass * h * h
    th, w = 0.01, 0.0
    for _ in range(int(seconds / dt)):
        w += dt * (mass * M.G * h * math.sin(th) - 2 * kp * th - 2 * kd * w) / inertia
        th += dt * w
        if abs(th) > 0.5:
            return False
    return True


def test_critical_stiffness_on_a_pendulum():
    crit = 34.0 * M.G * 0.63 / 2
    assert pendulum_stands(1.1 * crit) and not pendulum_stands(0.9 * crit)


# ---------------------------------------------------------------------------- card: capture point
def lip_run(x, v, p, h=0.645, seconds=3.0):
    """Closed-form LIP x'' = w^2 (x - p) with a fixed centre of pressure p. Independent of balance.py."""
    w = math.sqrt(M.G / h)
    c, s = math.cosh(w * seconds), math.sinh(w * seconds)
    return p + (x - p) * c + v / w * s, w * (x - p) * s + v * c


def test_capture_point_stops_the_pendulum():
    h, x0, v0 = 0.645, 0.0, 0.3
    xi = B.capture_point(x0, v0, h)
    x, v = lip_run(x0, v0, xi, h)
    assert x == pytest.approx(xi, abs=2e-3) and abs(v) < 0.01


def test_max_push_speed_is_the_edge():
    h, edge = 0.645, 0.12
    vmax = B.max_push_speed(edge, h)
    assert lip_run(0.0, 0.98 * vmax, edge, h)[0] < edge  # falls back over the foot
    assert lip_run(0.0, 1.02 * vmax, edge, h)[0] > edge  # passes the edge: a step is needed


def test_clipped_lqr_cannot_beat_the_capture_bound():
    h = 0.645
    k = B.lqr_gain(h)
    v = B.lip_max_push(k, h, -0.0467, 0.1203)
    assert v <= B.max_push_speed(0.1203, h) * 1.01


# ------------------------------------------------------------------------------ card: LIP walk
def test_lip_orbit_is_periodic_and_obeys_the_pendulum():
    plan = G.Plan(step=0.2, period=0.5, height=0.62, width=0.217, cop=0.037)
    x0, v0 = G.lip_sagittal(plan, 0.0)
    x1, v1 = G.lip_sagittal(plan, plan.period)
    assert x0 == pytest.approx(-0.1) and x1 == pytest.approx(0.1) and v1 == pytest.approx(v0)
    t, e = 0.2, 1e-4
    acc = (G.lip_sagittal(plan, t + e)[0] - 2 * G.lip_sagittal(plan, t)[0] + G.lip_sagittal(plan, t - e)[0]) / e ** 2
    assert acc == pytest.approx(M.G / plan.height * G.lip_sagittal(plan, t)[0], rel=1e-4)
    assert G.lip_lateral(plan, 0.0) == pytest.approx(0.1085) and G.lip_lateral(plan, plan.period) == pytest.approx(0.1085)


# ---------------------------------------------------------------------- the upstream MuJoCo model
@needs_model
def test_model_counts_and_mass():
    m = M.load()
    assert (m.nq, m.nv, m.nu) == (32, 31, 0)
    assert m.body_mass.sum() == pytest.approx(35.5524, abs=1e-3)
    assert m.body_mass.sum() == pytest.approx(sum(M.urdf_masses(M.urdf_path(25)).values()), abs=1e-6)


@needs_model
def test_planar_leg_matches_mujoco():
    m = M.load()
    geom = K.leg_geometry(m)
    d = mujoco.MjData(m)
    q = (-0.4, 0.9, -0.3)
    for n, v in zip(("hip_pitch", "knee", "ankle_pitch"), q):
        d.qpos[M.qpos_index(m, f"left_{n}_joint")] = v
    mujoco.mj_kinematics(m, d)
    _, ankle, _ = K.fk_sagittal(geom, *q)
    rel = d.body("left_ankle_pitch_link").xpos - d.body("left_hip_pitch_link").xpos
    assert ankle == pytest.approx([rel[0], rel[2]], abs=1e-6)
    assert K.fk_sagittal(geom, *K.ik_sagittal(geom, 0.05, -0.45))[1] == pytest.approx([0.05, -0.45])


@needs_model
def test_stance_inertia_matches_constrained_dynamics():
    """v^T M v with the free joint solved from J_foot v = 0, against the KKT inverse of the same system."""
    m = M.load()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    big = A.mass_matrix(m, d)
    jac = K.foot_jacobian(m, d, "left")
    for name in ("left_knee_joint", "left_hip_roll_joint"):
        e = np.zeros(m.nv)
        e[M.dof_index(m, name)] = 1.0
        # lock every hinge but this one: keep the free joint and this joint, foot fixed
        keep = list(range(6)) + [M.dof_index(m, name)]
        mk, jk = big[np.ix_(keep, keep)], jac[:, keep]
        kkt = np.block([[mk, jk.T], [jk, np.zeros((6, 6))]])
        rhs = np.zeros(len(keep) + 6)
        rhs[6] = 1.0  # unit torque on the joint
        acc = np.linalg.solve(kkt, rhs)[6]
        assert A.effective_inertia(m, d, name, "left") == pytest.approx(1.0 / acc, rel=1e-9)


@needs_model
def test_swing_step_in_mujoco_matches_the_formula():
    m = M.load()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    inertia = A.effective_inertia(m, d, "left_hip_pitch_joint")
    sim = M.actuated(kp=65.0, kd=5.0, only="left_hip_pitch_joint", fixed_base=True, gravity=False)
    ds = mujoco.MjData(sim)
    ds.ctrl[:] = 0.02
    q = []
    for _ in range(160):
        mujoco.mj_step(sim, ds)
        q.append(ds.qpos[0] / 0.02)
    assert max(q) - 1.0 == pytest.approx(A.overshoot(A.damping_ratio(65.0, 5.0, inertia)), abs=0.01)


@needs_model
def test_static_torques_match_the_energy_slope():
    m = M.load()
    geom = K.leg_geometry(m)
    d = mujoco.MjData(m)
    for side in M.SIDES:
        for n, v in zip(("hip_pitch", "knee", "ankle_pitch"), K.crouch(geom, 0.06, side)):
            d.qpos[M.qpos_index(m, f"{side}_{n}_joint")] = v
    K.place_on_foot(m, d, "left")
    tau, wrench = K.static_torques(m, d, ("left",))
    slope = K.energy_torques(m, d.qpos.copy(), "left", M.LEG_JOINTS[:6])
    for n in M.LEG_JOINTS[:6]:
        assert tau[M.dof_index(m, n)] == pytest.approx(slope[n], abs=1e-4)
    assert wrench["left"][2] == pytest.approx(m.body_mass.sum() * M.G, rel=1e-9)


@needs_model
def test_critical_stiffness_formula_inputs():
    kp, mass, h = B.critical_ankle_stiffness()
    assert kp == pytest.approx(mass * M.G * h / 2)
    assert 30.0 < mass < M.load().body_mass.sum() and 0.55 < h < 0.7


@needs_model
def test_upstream_gains_cannot_hold_the_robot():
    ok, info = B.stand(B.standing_model(65.0, 5.0))
    assert not ok and info["fall_time"] < 5.0


# ---------------------------------------------------------------------------------- results files
def test_results_have_no_private_paths():
    for p in (HERE / "results").glob("*.json"):
        text = p.read_text()
        assert "/data/" not in text and "/home/" not in text, p.name


@needs_model
def test_results_match_the_pinned_submodule():
    audit = results("model_audit")
    assert audit["meta"]["upstream_commit"] == M.UPSTREAM_COMMIT
    try:
        head = subprocess.run(["git", "-C", str(M.UPSTREAM), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not there")
    assert head == M.UPSTREAM_COMMIT
    assert audit["mass_25dof"] == pytest.approx(M.load().body_mass.sum(), abs=1e-4)


def test_results_agree_with_their_formulas():
    damp = results("damping")
    for row in damp["joints"]:
        for w in ("swing", "stance"):
            if w in row and row[w]["peak_time"]:
                assert row[w]["measured"]["overshoot"] == pytest.approx(row[w]["overshoot"], abs=0.01)
    stand = results("standing")
    assert stand["cases"]["stiff_contact_dt1ms"]["stands_at"] == pytest.approx(stand["formula"]["kp_critical"], rel=0.05)
    bal = results("balance")
    assert bal["lqr_clipped"]["forward"] <= bal["capture_bound"]["forward"] * 1.01
    for case in results("pd_delay")["cases"].values():
        assert all(r["stable_rho"] == r["stable_sim"] for r in case["rows"])


# --------------------------------------------------------------- the mjlab task (mjlab environment)
@needs_model
def test_mjlab_task_uses_the_template_and_the_action_scale():
    pytest.importorskip("mjlab")
    from integrations.asimov_1 import mjlab_task as T
    acts = {a.target_names_expr[0]: a for a in T.actuators()}
    assert len(acts) == 25
    m = M.load()
    for row in M.joint_table(m):
        a = acts[row["name"]]
        kp, kd = A.template_gains(row["armature"])
        assert (a.stiffness, a.damping, a.effort_limit) == pytest.approx((kp, kd, row["effort"]))
        assert T.action_scale()[row["name"]] == pytest.approx(A.action_scale(row["effort"], kp))


def test_tracking_reward_of_standing_still():
    """Stage 9: the G1 tracking reward exp(-e^2 / std^2), std^2 = 0.25, for a policy that ignores 0.3 m/s."""
    assert math.exp(-0.3 ** 2 / 0.25) == pytest.approx(0.698, abs=5e-4)
