"""Tests of lesson 11 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: MuJoCo on the Menagerie SO-101 (the motion under zero action, the contact forces of the jaws), closed
forms computed in the test from MuJoCo's bias force, a scripted policy in closed loop, scipy.stats (Fisher's exact
test, the Wilson interval) and vla/vla_lab/benchmark_stats.py.
"""

import numpy as np
import pytest

from physical_ai import course

helpers = course.sibling(__file__, "helpers")


@pytest.fixture(scope="module")
def model():
    return helpers.load_model()


# ---------------------------------------------------------------- Ex 1: what an action means
def test_ex1_targets_relative_and_absolute(mod, rng):
    q, q0, a = rng.normal(size=6), rng.normal(size=6), rng.uniform(-1, 1, size=6)
    assert np.allclose(mod.joint_targets(q, q0, a, helpers.SCALES, True), q + helpers.SCALES * a, atol=0)
    assert np.allclose(mod.joint_targets(q, q0, a, helpers.SCALES, False), q0 + helpers.SCALES * a, atol=0)
    assert np.allclose(mod.joint_targets(q, q0, np.zeros(6), helpers.SCALES, True), q, atol=0)


def test_ex1_zero_action_with_relative_targets_drifts_at_the_closed_form_speed(mod, model):
    """The oracle: the closed form from MuJoCo's bias force at the current pose, and the joints that stick."""
    run = helpers.rollout(model, mod.joint_targets, seconds=1.0, relative=True)
    tab = helpers.actuator_table(model)
    i = int(np.argmin(np.abs(run["t"] - 0.5)))
    bias = helpers.gravity_bias(model, run["q"][i])
    speed = helpers.measured_speed(run, 0.5)
    moving = np.abs(bias) > tab["frictionloss"]
    expected = -np.sign(bias) * (np.abs(bias) - tab["frictionloss"]) / (tab["kv"] + tab["damping"])
    assert moving.sum() >= 3
    assert np.allclose(speed[moving], expected[moving], rtol=0.01, atol=0)
    assert np.all(np.abs(run["q"][-1, ~moving] - run["q"][0, ~moving]) < 1e-3)     # friction holds these joints
    assert np.allclose(mod.drift_speed(bias, tab["kv"], tab["damping"], tab["frictionloss"])[moving],
                       speed[moving], rtol=0.01, atol=0)
    assert np.all(mod.drift_speed(bias, tab["kv"], tab["damping"], tab["frictionloss"])[~moving] == 0.0)


def test_ex1_zero_action_with_absolute_targets_sags_by_bias_over_kp(mod, model):
    run = helpers.rollout(model, mod.joint_targets, seconds=1.0, relative=False)
    tab = helpers.actuator_table(model)
    bias = helpers.gravity_bias(model, np.zeros(6))
    offset = run["q"][-1] - run["q"][0]
    assert np.allclose(offset, -bias / tab["kp"], rtol=0, atol=2e-6)
    assert np.allclose(mod.sag(bias, tab["kp"]), -bias / tab["kp"], rtol=1e-12, atol=0)
    assert np.abs(offset).max() < 1e-3                                  # below 0.06 degrees


# ---------------------------------------------------------------- Ex 2: what an observation means
def test_ex2_the_layouts_of_the_course_have_their_sizes(mod):
    """The facts test of this lesson: 18 (LAB arm/04), 60 and 63 (arm/05), 24 (arm/06)."""
    for terms, size in ((helpers.ARM04_POLICY, 18), (helpers.ARM05_POLICY, 60), (helpers.ARM05_CRITIC, 63),
                        (helpers.ARM06_PROPRIO, 24)):
        lay = mod.layout(terms)
        assert list(lay) == [n for n, _ in terms]
        assert max(stop for _, stop in lay.values()) == size
    assert mod.layout(helpers.ARM05_POLICY)["vial"] == (37, 50)


def test_ex2_slice_back_inverts_concat(mod, rng):
    lay = mod.layout(helpers.ARM05_CRITIC)
    values = {n: rng.normal(size=s) for n, s in helpers.ARM05_CRITIC}
    vec = mod.concat(values, lay)
    assert vec.shape == (63,)
    back = mod.slice_back(vec, lay)
    assert all(np.array_equal(back[n], values[n]) for n in values)
    with pytest.raises(ValueError):
        mod.concat(dict(values, vial=np.zeros(12)), lay)
    with pytest.raises(ValueError):
        mod.slice_back(vec[:-1], lay)
    with pytest.raises(ValueError):
        mod.layout([("joint_pos", 6), ("joint_pos", 6)])


def test_ex2_a_swap_of_two_blocks_keeps_the_shape_and_breaks_the_policy(mod, model):
    """A scripted policy reads joint_pos from its training layout. The robot sends joint_vel in that slot: the
    vector has the same 18 values, and the arm never reaches its goal."""
    goal = np.array([0.4, -0.6, 0.5, 0.8, 0.3, 0.2])
    train = mod.layout(helpers.ARM04_POLICY)
    swapped = mod.layout([("joint_vel", 6), ("joint_pos", 6), ("previous_action", 6)])
    assert max(s for _, s in swapped.values()) == max(s for _, s in train.values())
    errors = {}
    for name, deploy_layout in (("same", train), ("swapped", swapped)):
        policy = helpers.deploy(mod, helpers.reach_policy(mod.slice_back, train, goal), deploy_layout)
        run = helpers.rollout(model, mod.joint_targets, policy=policy, seconds=3.0)
        errors[name] = float(np.degrees(np.abs(run["q"][-1, :5] - goal[:5]).max()))
    assert errors["same"] < 1.0
    assert errors["swapped"] > 20.0


def test_ex2_the_student_gets_no_privileged_term(mod):
    student = mod.layout(helpers.ARM06_PROPRIO)
    teacher = mod.layout(helpers.ARM05_POLICY)
    critic = mod.layout(helpers.ARM05_CRITIC)
    assert mod.privileged(student, helpers.DEPLOYABLE) == []
    assert mod.privileged(teacher, helpers.DEPLOYABLE) == ["vial", "vial_in_rack", "placement", "progress"]
    assert mod.privileged(critic, helpers.DEPLOYABLE)[-1] == "contact"
    assert sum(teacher[n][1] - teacher[n][0] for n in mod.privileged(teacher, helpers.DEPLOYABLE)) == 23


# ---------------------------------------------------------------- Ex 3: what success means, and its count
def table(n, **on):
    out = {k: np.zeros(n, dtype=bool) for k in ("grasp_ok", "lifted", "inserted", "seated")}
    for k, (a, b) in on.items():
        out[k][a:b] = True
    return out


def test_ex3_ten_seated_steps_in_a_row_are_a_success_nine_are_not(mod):
    nine = table(40, grasp_ok=(0, 40), lifted=(5, 40), inserted=(10, 40), seated=(10, 19))
    nine["seated"][20:29] = True                                   # 9, a break, 9 again
    assert mod.progress(**nine)["success_step"] is None
    ten = table(40, grasp_ok=(0, 40), lifted=(5, 40), inserted=(10, 40), seated=(10, 20))
    out = mod.progress(**ten)
    assert out["success_step"] == 19 and out["success"].sum() == 1


def test_ex3_milestones_latch_and_pay_once(mod):
    t = table(30, grasp_ok=(3, 6), lifted=(8, 9), inserted=(12, 13))
    out = mod.progress(**t)
    assert out["grasp"][4] and not out["grasp"][3]                 # two grasp steps in a row
    assert out["grasp"][-1] and out["lift"][-1] and out["insert"][-1]   # latched after the conditions end
    assert list(np.nonzero(out["reward"])[0]) == [4, 8, 12]
    assert out["reward"].sum() == 7.0


def test_ex3_a_start_in_the_lift_phase_earns_no_lift_bonus(mod):
    t = table(20, grasp_ok=(0, 20), lifted=(0, 20), inserted=(5, 6))
    out = mod.progress(**t, start=(True, True, False))
    assert out["grasp"][0] and out["lift"][0]
    assert out["reward"].sum() == 4.0                              # only the new insertion pays


def test_ex3_the_fixed_jaw_flag_fires_on_the_floor(mod):
    """The source pitfall of LAB train-a-robot-arm/03: the fixed-jaw sensor is not filtered. After zero action the
    arm sinks until the gripper rests on the floor: the fixed flag is on, the vial is untouched, 'both' is off."""
    run = helpers.floor_touch_run(mod.joint_targets)
    f = run["forces"]
    flags = mod.jaw_flags(f["fixed_unfiltered"], f["moving_filtered"], helpers.CONTACT_THRESHOLD)
    assert "world" in run["fixed_jaw_touches"] and f["moving_filtered"] == 0.0
    assert bool(flags["fixed"]) and not bool(flags["moving"]) and not bool(flags["both"])


def test_ex3_fisher_p_equals_scipy(mod):
    from scipy.stats import fisher_exact
    cases = [(1020, 1024, 1014, 1024), (7, 10, 5, 10), (0, 10, 5, 10), (10, 10, 0, 10), (3, 7, 3, 7),
             (90, 100, 70, 100), (1, 2, 1, 50)]
    for s1, n1, s2, n2 in cases:
        expected = fisher_exact([[s1, n1 - s1], [s2, n2 - s2]], alternative="two-sided").pvalue
        assert mod.fisher_p(s1, n1, s2, n2) == pytest.approx(expected, rel=1e-9, abs=1e-300), (s1, n1, s2, n2)


def test_ex3_teacher_and_student_are_not_distinguishable(mod):
    """LAB train-a-robot-arm/06: 1,020 against 1,014 of 1,024. Fisher's p is 0.178, and the Wilson intervals of
    benchmark_stats equal those of scipy."""
    from scipy.stats import binomtest
    bs = helpers.benchmark_stats()
    assert mod.fisher_p(1020, 1024, 1014, 1024) == pytest.approx(0.178, abs=5e-4)
    for s, n in helpers.EVALUATIONS.values():
        ci = binomtest(s, n).proportion_ci(confidence_level=0.95, method="wilson")
        assert bs.wilson_interval(s, n) == pytest.approx((ci.low, ci.high), abs=1e-9)


def test_ex3_ten_episodes_cannot_separate_50_from_70_percent(mod):
    """S2R 11 expects 50 to 70 % from short runs. 5 of 10 against 7 of 10 gives p = 0.65; benchmark_stats needs 93
    episodes per policy to tell 50 % from 70 % with power 0.8."""
    assert mod.fisher_p(7, 10, 5, 10) == pytest.approx(0.6499, abs=1e-3)
    assert helpers.benchmark_stats().trials_needed(0.5, 0.7) == 93


# ---------------------------------------------------------------- Extension: when a randomizer draws
def test_ext_startup_draws_once_reset_draws_every_episode(mod):
    lo, hi = helpers.VIAL_MASS_TRAINING
    start = mod.draw_physics(7, 64, 10, lo, hi, "startup")
    reset = mod.draw_physics(7, 64, 10, lo, hi, "reset")
    assert start.shape == reset.shape == (10, 64)
    assert np.all(start == start[0]) and len(np.unique(start[0])) == 64       # one value per environment
    assert np.all(np.array([len(np.unique(reset[:, j])) for j in range(64)]) == 10)
    for d in (start, reset):
        assert d.min() >= lo and d.max() <= hi
    nominal = mod.draw_physics(7, 64, 10, *helpers.VIAL_MASS_NOMINAL, "reset")
    assert np.all(nominal == 0.020)


def test_ext_the_draws_are_uniform(mod):
    """The oracle: a Kolmogorov-Smirnov test against the uniform law on [0.015, 0.025] kg (scipy.stats.kstest)."""
    from scipy.stats import kstest
    lo, hi = helpers.VIAL_MASS_TRAINING
    reset = mod.draw_physics(np.random.default_rng(3), 4096, 4, lo, hi, "reset").ravel()
    start = mod.draw_physics(np.random.default_rng(4), 4096, 4, lo, hi, "startup")[0]
    for sample in (reset, start):
        assert kstest(sample, "uniform", args=(lo, hi - lo)).pvalue > 0.01
