"""Tests of the Real2Worlds2Real lesson. Each test checks one statement of the lesson against its own computation.

Paper: Gu et al., "Real2Worlds2Real", arXiv 2611.31098.

Run (from the repository root):
    pixi run --frozen -e pora python -m pytest -q integrations/real2worlds2real
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from integrations.real2worlds2real import calibration, cousins, shove, world_quality, worlds
from integrations.real2worlds2real.worlds import G

HERE = Path(__file__).resolve().parents[1]
UPSTREAM = HERE.parents[1] / "third_party" / "real2worlds2real"


# ------------------------------------------------------------------------------------------------- worlds

@pytest.mark.parametrize("friction", [0.2, 0.4, 0.6])
def test_slide_distance_follows_coulomb_friction(friction):
    """A puck with speed v stops after v^2 / (2 mu g)."""
    model = worlds.slide_model(worlds.SlideSpec(friction=friction))
    assert worlds.stop_distance(model, 1.0) == pytest.approx(1.0 / (2 * friction * G), rel=0.01)


def test_mass_does_not_change_the_slide():
    """Friction force and inertia both grow with the mass, so a slide cannot measure the mass."""
    distances = [worlds.stop_distance(worlds.slide_model(worlds.SlideSpec(friction=0.3, mass=m)), 1.0)
                 for m in (0.1, 0.2, 0.4)]
    assert np.ptp(distances) < 1e-3


def test_puck_holds_below_the_friction_angle_and_slides_above_it():
    friction = 0.3
    hold = worlds.slide_model(worlds.SlideSpec(friction=friction, tilt=np.arctan(friction) - np.radians(3)))
    assert abs(worlds.rollout_slide(hold, 0.0, 1.0)[1][-1]) < 0.002
    tilt = np.arctan(friction) + np.radians(5)
    slide = worlds.slide_model(worlds.SlideSpec(friction=friction, tilt=tilt))
    expected = 0.5 * G * (np.sin(tilt) - friction * np.cos(tilt)) * 1.0**2
    assert worlds.rollout_slide(slide, 0.0, 1.0)[1][-1] == pytest.approx(expected, rel=0.02)


def test_friction_on_one_geom_does_not_reach_the_contact():
    """MuJoCo takes the larger friction of the two geoms. The readback finds the error."""
    model = worlds.slide_model(worlds.SlideSpec(friction=1.0))
    worlds.apply_friction(model, 0.2, geoms=("puck",))
    assert worlds.effective_friction(model) == pytest.approx(1.0)
    assert calibration.set_and_verify_friction(model, 0.2) == pytest.approx(0.2)


def test_pendulum_period_is_that_of_a_rod_with_a_ball_not_of_a_point_mass():
    """Compound pendulum: T = 2 pi sqrt(I / (M g r)), with the inertia I about the hinge."""
    spec = worlds.PendulumSpec(length=0.5)
    inertia = spec.rod_mass * spec.length**2 / 3 + spec.bob_mass * (spec.length**2 + 0.4 * spec.bob_radius**2)
    moment = (spec.rod_mass * spec.length / 2 + spec.bob_mass * spec.length) * G
    period = calibration.measure_period(*worlds.rollout_pendulum(worlds.pendulum_model(spec), 0.05, 6.0))
    assert period == pytest.approx(2 * np.pi * np.sqrt(inertia / moment), rel=0.003)
    assert period < 0.99 * 2 * np.pi * np.sqrt(spec.length / G)


def test_frame_time_must_be_a_whole_number_of_steps():
    model = worlds.slide_model(worlds.SlideSpec(friction=0.3, timestep=0.003))
    with pytest.raises(ValueError):
        worlds.rollout_slide(model, 1.0, 0.5)


# -------------------------------------------------------------------------------------------- calibration

def slide_track(friction=0.31, speed=1.1, noise=0.0, seed=0):
    t, x = worlds.rollout_slide(worlds.slide_model(worlds.real_slide(friction)), speed, 1.5)
    return t, worlds.observe(x, noise, np.random.default_rng(seed))


def test_slide_curve_stops_and_stays():
    t = np.linspace(0, 2, 5)
    assert calibration.slide_curve(t, 1.0, 2.0) == pytest.approx([0.0, 0.25, 0.25, 0.25, 0.25])


def test_closed_form_slide_finds_friction_and_speed():
    t, x = slide_track()
    fit = calibration.closed_form_slide(t, x)
    assert fit["friction"] == pytest.approx(0.31, rel=0.01)
    assert fit["speed"] == pytest.approx(1.1, rel=0.01)
    noisy = calibration.closed_form_slide(*slide_track(noise=0.001))
    assert noisy["friction"] == pytest.approx(0.31, rel=0.08)


def test_closed_form_incline_finds_friction():
    friction, tilt = 0.31, np.arctan(0.31) + np.radians(6)
    t, x = worlds.rollout_slide(worlds.slide_model(worlds.real_slide(friction, tilt=tilt)), 0.0, 1.0)
    assert calibration.closed_form_incline(t, x, tilt)["friction"] == pytest.approx(friction, rel=0.01)


def test_point_mass_formula_gives_a_short_pendulum():
    t, angle = worlds.rollout_pendulum(worlds.pendulum_model(worlds.real_pendulum(0.5)), 0.3, 4.0)
    error = calibration.relative_error(calibration.closed_form_pendulum(t, angle)["length"], 0.5)
    assert 3.0 < error < 8.0


def test_refine_finds_the_minimum_and_counts_each_call():
    fit = calibration.refine(lambda v: (v["a"] - 0.3) ** 2 + (v["b"] + 1.0) ** 2, {"a": 0.0, "b": 0.0},
                             {"a": (-2.0, 2.0), "b": (-2.0, 2.0)})
    assert fit.values["a"] == pytest.approx(0.3, abs=1e-3)
    assert fit.values["b"] == pytest.approx(-1.0, abs=1e-3)
    assert fit.evaluations == len(fit.history)
    assert all(a >= b for a, b in zip(fit.history, fit.history[1:]))


def test_twin_loop_finds_friction_and_speed_of_a_slide():
    t, x = slide_track(noise=0.001)
    fit = calibration.twin_fit_slide(t, x)
    assert fit.values["friction"] == pytest.approx(0.31, rel=0.08)
    assert fit.values["speed"] == pytest.approx(1.1, rel=0.05)
    assert fit.loss < 0.002


def test_twin_loop_needs_the_bounds_on_an_incline():
    """Above tan(tilt) the twin does not move: the loss is flat and the search has no direction."""
    friction, tilt = 0.2, np.arctan(0.2) + np.radians(6)
    t, x = worlds.rollout_slide(worlds.slide_model(worlds.real_slide(friction, tilt=tilt)), 0.0, 1.0)
    bounds = calibration.friction_bounds(np.arctan(friction) - np.radians(3), tilt)
    assert bounds[0] <= friction < bounds[1]
    with_bounds = calibration.twin_fit_slide(t, x, tilt=tilt, release=False, friction_range=bounds)
    assert with_bounds.values["friction"] == pytest.approx(friction, rel=0.01)
    without_bounds = calibration.twin_fit_slide(t, x, tilt=tilt, release=False)
    assert calibration.relative_error(without_bounds.values["friction"], friction) > 50.0


def test_twin_loop_finds_the_pendulum_length():
    rng = np.random.default_rng(0)
    t, angle = worlds.rollout_pendulum(worlds.pendulum_model(worlds.real_pendulum(0.5)), 0.3, 4.0)
    fit = calibration.twin_fit_pendulum(t, worlds.observe(angle, np.radians(0.5), rng), 0.55, (0.385, 0.715))
    assert fit.values["length"] == pytest.approx(0.5, rel=0.01)


def test_measures():
    assert calibration.relative_error(0.33, 0.30) == pytest.approx(10.0)
    bounds = calibration.friction_bounds(np.radians(10), np.radians(20))
    assert bounds == pytest.approx((0.17633, 0.36397), abs=1e-5)
    assert not calibration.violates_bounds(0.3, bounds)
    assert calibration.violates_bounds(1.0, bounds) and calibration.violates_bounds(0.1, bounds)


# ---------------------------------------------------------------------------------- cousins, task, policy

def test_cousins_keep_the_structure_and_change_the_physics():
    twin = worlds.SlideSpec(friction=0.3)
    family = cousins.make_cousins(twin, 20, np.random.default_rng(0))
    assert all(cousins.check_cousin(twin, c)["ok"] for c in family)
    assert all(0.15 <= c.friction <= 0.60 and 0.1 <= c.mass <= 0.4 for c in family)
    assert cousins.check_cousin(twin, twin)["failures"] == ["unchanged_from_parent"]
    assert "changed_structure" in cousins.check_cousin(twin, worlds.PendulumSpec(length=0.5))["failures"]


def test_task_program_hits_the_target_in_its_own_world():
    model = worlds.slide_model(worlds.SlideSpec(friction=0.3))
    assert worlds.stop_distance(model, shove.solve_speed(model, 0.30)) == pytest.approx(0.30, abs=0.0006)


def test_a_wrong_twin_misses_in_the_real_world():
    real = worlds.slide_model(worlds.real_slide(0.3))
    assert abs(shove.program_error(0.3, real, 0.30)) < 0.005
    assert shove.program_error(1.0, real, 0.30) > 0.5          # the default twin plans a far too fast shove
    assert shove.program_error(0.15, real, 0.30) < -0.1


def test_policy_training_fits_a_known_function():
    rng = np.random.default_rng(0)
    observations = rng.uniform(-1, 1, (300, 3))
    actions = 2.0 * observations[:, 0] - observations[:, 1] + 0.5 * np.tanh(2 * observations[:, 2])
    policy = shove.fit_policy(observations, actions, steps=1500)
    assert np.sqrt(np.mean((policy.act(observations) - actions) ** 2)) < 0.05 * actions.std()


def test_demos_hold_the_action_of_the_task_program():
    spec = worlds.SlideSpec(friction=0.3)
    observations, actions = shove.make_demos([spec, spec], 5, np.random.default_rng(0))
    assert observations.shape == (5, 3) and actions.shape == (5,)
    model = worlds.slide_model(spec)
    for (target, probe_speed, probe_distance), speed in zip(observations, actions):
        assert worlds.stop_distance(model, speed) == pytest.approx(target, abs=0.0006)
        assert probe_distance == pytest.approx(worlds.stop_distance(model, probe_speed), abs=0.005)


def test_more_worlds_generalize_better_with_the_same_number_of_demos():
    twin = worlds.SlideSpec(friction=0.375)
    unseen = cousins.make_cousins(twin, 15, np.random.default_rng(100))
    rates = {}
    for count in (1, 30):
        rng = np.random.default_rng(count)
        specs = [twin] if count == 1 else cousins.make_cousins(twin, count, rng)
        policy = shove.fit_policy(*shove.make_demos(specs, 150, rng), steps=1500)
        rates[count] = shove.success_rate(shove.evaluate(policy, unseen, 1, np.random.default_rng(5)))
    assert rates[30] > rates[1] + 0.3


# ------------------------------------------------------------------------------------------ world quality

def test_quality_formulas():
    assert world_quality.position_quality(0.05) == pytest.approx(np.exp(-1))
    assert world_quality.penetration_quality(0.001) == pytest.approx(np.exp(-1))
    assert world_quality.penetration_quality(-0.01) == 1.0
    assert world_quality.completeness_quality([1.0, 1.0], 5, 0) == pytest.approx(0.4)
    assert world_quality.completeness_quality([0.8] * 5, 5, 3) == pytest.approx(0.5)
    assert world_quality.object_f1(5, 5, 0) == 1.0
    assert world_quality.object_f1(2, 5, 0) == pytest.approx(2 * 1.0 * 0.4 / 1.4)
    assert world_quality.object_f1(0, 5, 2) == 0.0
    with pytest.raises(ValueError):
        world_quality.completeness_quality([1.0] * 6, 5, 0)


def settle_scene(height, quat="1 0 0 0", size="0.03 0.03 0.03"):
    return mujoco.MjModel.from_xml_string(f"""
<mujoco><worldbody><geom type="plane" size="2 2 0.1"/>
<body name="box" pos="0 0 {height}" quat="{quat}"><freejoint/><geom type="box" size="{size}" mass="0.1"/></body>
</worldbody></mujoco>""")


def test_settle_test_separates_a_resting_a_floating_and_a_tipping_object():
    resting = world_quality.settle_test(settle_scene(0.03))
    assert resting[0]["stable"] and resting[0]["shift_m"] < 0.001
    floating = world_quality.settle_test(settle_scene(0.08))
    assert not floating[0]["stable"] and floating[0]["shift_m"] == pytest.approx(0.05, abs=0.005)
    tipping = world_quality.settle_test(settle_scene(0.16, quat="0.9659 0 0.2588 0", size="0.01 0.01 0.15"))
    assert not tipping[0]["stable"] and tipping[0]["turn_deg"] > 5.0
    assert world_quality.stability(resting + floating) == 0.5


# -------------------------------------------------------------------------------------- results and upstream

def test_results_file_supports_the_statements_of_the_readme():
    result = json.loads((HERE / "results" / "lesson.json").read_text())
    for motion in ("slide", "incline", "pendulum"):
        summary = result[motion]["summary"]["parameter_error_median"]
        assert summary["twin_loop"] < 2.0 < summary["prior"]
    pendulum = result["pendulum"]["summary"]["parameter_error_median"]
    assert pendulum["twin_loop"] < 0.2 * pendulum["closed_form"]
    violations = result["incline"]["summary"]["bound_violation_percent"]
    assert violations["twin_loop"] == 0.0 and violations["default"] == 100.0
    transfer = result["transfer"]
    assert transfer["default"]["success_rate"] == 0.0 and transfer["twin_loop"]["success_rate"] >= 0.9
    table = {row["worlds"]: row["success_rate_mean"] for row in result["cousins"]["table"]}
    assert table[1] < 0.3 and table[30] > 0.9 and table[1000] > 0.9
    assert result["side_checks"]["readback"]["set_on_puck_only"] == pytest.approx(1.0)
    assert result["side_checks"]["scale_error"]["friction_ratio"] == pytest.approx(1.10, abs=0.005)


@pytest.mark.skipif(not (UPSTREAM / "real2sim" / "src").is_dir(), reason="the upstream submodule is not checked out")
def test_upstream_slide_estimator_agrees_with_ours(monkeypatch):
    monkeypatch.syspath_prepend(str(UPSTREAM / "real2sim" / "src"))
    pytest.importorskip("cv2")
    fit_slide = pytest.importorskip("calibrated_scene_reconstruction.physics.video.fit").fit_slide
    t, x = slide_track(noise=0.001)
    upstream = fit_slide(t, np.stack([x, np.zeros_like(x)], 1))["p"][4] / G
    assert upstream == pytest.approx(calibration.closed_form_slide(t, x)["friction"], rel=0.02)
    for name in [m for m in sys.modules if m.startswith("calibrated_scene_reconstruction")]:
        del sys.modules[name]
