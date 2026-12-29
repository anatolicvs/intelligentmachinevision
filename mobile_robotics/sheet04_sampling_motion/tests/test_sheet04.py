"""Tests of sheet 04 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise.

Random tests use fixed seeds. Each comment states how often a CORRECT implementation would fail the bound
if its random numbers were fresh (your sampler may use the random numbers in another order than ours).
"""

import math

import numpy as np
import pytest
from scipy import stats

from fundamentals.mcl import sampling as mcl_sampling
from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
SEED = 20230525  # the date of sheet 04
SAMPLER_NAMES = ["twelve_uniforms", "rejection", "box_muller"]


class UniformOnly:
    """A generator that gives uniform numbers only. Any other call (normal, standard_normal, ...) fails the test."""

    def __init__(self, seed: int):
        self._g = np.random.default_rng(seed)

    def random(self, size=None):
        return self._g.random(size)

    def uniform(self, low=0.0, high=1.0, size=None):
        return self._g.uniform(low, high, size)

    def __getattr__(self, name):
        raise AttributeError(f"sheet 04 allows only rng.random and rng.uniform as random sources, not rng.{name}")


class ZeroUniform(UniformOnly):
    """The worst case of rng.random(): it returns 0.0 every time. rng.uniform returns its lower bound."""

    def random(self, size=None):
        return np.zeros(() if size is None else size)

    def uniform(self, low=0.0, high=1.0, size=None):
        return np.full(() if size is None else size, low, dtype=float)


# --- Ex 1: samplers ------------------------------------------------------------------------------

@pytest.mark.parametrize("name", SAMPLER_NAMES)
def test_ex1_each_sampler_has_the_requested_mean_and_variance(mod, name):
    n, mu, var = 200_000, 3.0, 4.0
    x = np.asarray(mod.SAMPLERS[name](np.random.default_rng(SEED), mu, var, n))
    assert x.shape == (n,)
    # A sample mean misses mu by about sqrt(var / n); a sample variance misses var by about var sqrt(2 / n).
    # 5 standard errors: a correct sampler fails each bound with a probability below 1e-6.
    assert abs(x.mean() - mu) < 5 * math.sqrt(var / n)
    assert abs(x.var() - var) < 5 * var * math.sqrt(2.0 / n), "the third argument is the VARIANCE, not the std"


@pytest.mark.parametrize("name", SAMPLER_NAMES)
def test_ex1_samplers_use_only_uniform_random_numbers(mod, name):
    x = np.asarray(mod.SAMPLERS[name](UniformOnly(SEED), 0.0, 1.0, 1000))
    assert x.shape == (1000,) and np.isfinite(x).all()


@pytest.mark.parametrize("name", SAMPLER_NAMES)
def test_ex1_same_seed_gives_the_same_samples(mod, name):
    f = mod.SAMPLERS[name]
    a = f(np.random.default_rng(7), 0.0, 1.0, 500)
    b = f(np.random.default_rng(7), 0.0, 1.0, 500)
    np.testing.assert_array_equal(a, b)


def test_ex1_the_sum_of_12_uniforms_stays_within_6_sigma_and_follows_irwin_hall(mod):
    x = np.asarray(mod.sample_normal_twelve(np.random.default_rng(SEED + 1), 0.0, 2.25, 200_000))
    assert np.abs(x).max() <= 6 * 1.5
    # x / 1.5 + 6 is a sum of 12 uniforms on [0, 1]. Its exact CDF is the Irwin-Hall CDF.
    # Under a correct sampler the KS p-value is uniform: it falls below 1e-4 with probability 1e-4.
    assert stats.kstest(x / 1.5, lambda v: mcl_sampling.irwin_hall_cdf(v + 6.0)).pvalue > 1e-4


@pytest.mark.parametrize("name", ["rejection", "box_muller"])
def test_ex1_rejection_and_box_muller_pass_a_ks_test_against_the_normal(mod, name):
    x = np.asarray(mod.SAMPLERS[name](np.random.default_rng(SEED + 2), 0.0, 1.0, 50_000))
    # False-failure probability 1e-4 (uniform p-value). The 5-sigma box of the rejection sampler cuts
    # 5.7e-7 of the mass: far below what 50,000 samples can see.
    assert stats.kstest(x, "norm").pvalue > 1e-4


def test_ex1_box_muller_stays_finite_when_the_uniform_number_is_zero(mod):
    x = np.asarray(mod.sample_normal_boxmuller(ZeroUniform(0), 0.0, 1.0, 10))
    assert np.isfinite(x).all(), "log(0) = -inf: draw u2 in (0, 1], for example 1 - rng.random()"


def test_ex1_time_samplers_reports_all_five_and_vectorized_is_cheaper_per_sample(mod):
    t = mod.time_samplers(np.random.default_rng(0), n_calls=50, n_vector=5000, repeat=2)
    assert set(t) == set(SAMPLER_NAMES) | {"np.random.normal", "Generator.normal"}
    for name, row in t.items():
        assert row["per_call_us"] > 0 and row["vectorized_ns_per_sample"] > 0, name
        # One call costs at least a microsecond of Python overhead. Per sample, the vectorized call is cheaper.
        assert row["vectorized_ns_per_sample"] / 1000.0 < row["per_call_us"], name


# --- Ex 2: odometry motion model -----------------------------------------------------------------

@pytest.mark.parametrize("name", SAMPLER_NAMES)
def test_ex2a_without_noise_the_model_moves_exactly_by_the_odometry(mod, name):
    out = mod.sample_motion_model(np.random.default_rng(0), mod.X_SHEET, mod.U_SHEET, (0, 0, 0, 0), name)
    np.testing.assert_allclose(out[:2], [2.0, 5.0], atol=1e-12)
    assert math.isclose(math.remainder(out[2] - math.pi / 2, 2 * math.pi), 0.0, abs_tol=1e-12)


def test_ex2a_uses_the_sheet_order_rot1_rot2_trans(mod):
    # u = (rot1, rot2, trans) = (0, pi/2, 1): drive 1 m along x, then turn left by pi/2.
    out = mod.sample_motion_model(np.random.default_rng(0), [0.0, 0.0, 0.0], [0.0, math.pi / 2, 1.0], (0, 0, 0, 0))
    np.testing.assert_allclose(out[:2], [1.0, 0.0], atol=1e-12)
    assert math.isclose(math.remainder(out[2] - math.pi / 2, 2 * math.pi), 0.0, abs_tol=1e-12)


def test_ex2a_keeps_the_shape_of_the_poses(mod):
    rng = np.random.default_rng(1)
    assert mod.sample_motion_model(rng, [1.0, 2.0, 0.5], mod.U_SHEET, mod.ALPHA_SHEET).shape == (3,)
    poses = np.zeros((7, 3))
    assert mod.sample_motion_model(rng, poses, mod.U_SHEET, mod.ALPHA_SHEET).shape == (7, 3)
    assert not poses.any(), "do not change the input array"


@pytest.mark.parametrize("name", SAMPLER_NAMES)
def test_ex2a_motion_parameters_have_the_l06_p24_standard_deviations(mod, name):
    n, u, alpha = 200_000, (0.3, 0.2, 2.0), (0.1, 0.1, 0.05, 0.05)  # u in the sheet order (rot1, rot2, trans)
    p = mod.sample_motion_model(UniformOnly(SEED + 3), np.zeros((n, 3)), u, alpha, name)
    trans = np.hypot(p[:, 0], p[:, 1])
    rot1 = np.arctan2(p[:, 1], p[:, 0])
    rot2 = np.remainder(p[:, 2] - rot1 + np.pi, 2 * np.pi) - np.pi
    expected = helpers.motion_std(u, alpha)  # (rot1, trans, rot2)
    # A sample std misses sigma by about sigma / sqrt(2 n) = 0.16 % here; 2 % is more than 10 standard errors.
    # The means: 0.003 is at least 6 standard errors. A correct sampler fails with a probability below 1e-8.
    np.testing.assert_allclose([rot1.std(), trans.std(), rot2.std()], expected, rtol=0.02)
    np.testing.assert_allclose([rot1.mean(), trans.mean(), rot2.mean()], [0.3, 2.0, 0.2], atol=0.003)


def test_ex2b_two_calls_with_the_same_input_give_different_poses(mod):
    rng = np.random.default_rng(9)
    a = mod.sample_motion_model(rng, mod.X_SHEET, mod.U_SHEET, mod.ALPHA_SHEET)
    b = mod.sample_motion_model(rng, mod.X_SHEET, mod.U_SHEET, mod.ALPHA_SHEET)
    assert not np.allclose(a, b)
    c = mod.sample_motion_model(np.random.default_rng(9), mod.X_SHEET, mod.U_SHEET, mod.ALPHA_SHEET)
    np.testing.assert_array_equal(a, c)  # the same seed repeats the same pose


def test_ex2c_samples_have_the_exact_mean_and_spread_of_the_banana(mod):
    p = mod.evaluate_motion_model(np.random.default_rng(SEED + 4))
    assert p.shape == (5000, 3)
    big = mod.evaluate_motion_model(np.random.default_rng(SEED + 5), n=200_000)
    exact = helpers.banana_moments(mod.X_SHEET, mod.U_SHEET, mod.ALPHA_SHEET)
    # Means: 5 standard errors (false failure below 1e-6). Spreads: 3 %, more than 10 standard errors.
    assert np.all(np.abs(big[:, :2].mean(axis=0) - exact["mean"]) < 5 * exact["std"] / math.sqrt(len(big)))
    np.testing.assert_allclose(big[:, :2].std(axis=0), exact["std"], rtol=0.03)


# --- Ex 3: the circle of the velocity model --------------------------------------------------------

def _random_arcs(n=300, seed=30):
    rng = np.random.default_rng(seed)
    for k in range(n):
        th = [0.0, math.pi, math.pi / 2, -math.pi / 2][k] if k < 4 else rng.uniform(-math.pi, math.pi)
        x = np.array([*rng.uniform(-3, 3, 2), th])
        v, w = rng.uniform(0.1, 2.0), rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 2.0)
        dt = rng.uniform(0.1, 0.9) * math.pi / abs(w)
        yield x, v, w, helpers.arc_end_pose(x, v, w, dt)


def test_ex3a_the_center_is_v_over_w_away_and_left_of_the_heading_for_a_left_turn(mod):
    for x, v, w, x_next in _random_arcs():
        c = np.asarray(mod.circle_center_from_velocities(x, v, w))
        assert math.isclose(math.hypot(*(c - x[:2])), abs(v / w), rel_tol=1e-9)
        assert math.isclose(math.hypot(*(c - x_next[:2])), abs(v / w), rel_tol=1e-9)  # the end is on the circle too
        left = -math.sin(x[2]) * (c[0] - x[0]) + math.cos(x[2]) * (c[1] - x[1])
        assert np.sign(left) == np.sign(w)


def test_ex3b_and_3c_the_center_from_two_poses_equals_the_center_from_the_velocities(mod):
    # The first four arcs start with theta = 0, pi, pi/2, -pi/2. Solution 04 p12 divides by sin(theta).
    for x, v, w, x_next in _random_arcs():
        np.testing.assert_allclose(mod.circle_center_from_poses(x, x_next), mod.circle_center_from_velocities(x, v, w),
                                   atol=1e-9)


def test_ex3c_mu_puts_the_center_on_the_bisector(mod):
    for x, v, w, x_next in _random_arcs(n=50, seed=31):
        c = np.asarray(mod.circle_center_from_velocities(x, v, w))
        mid = 0.5 * (x[:2] + x_next[:2])
        d = np.array([x[1] - x_next[1], x_next[0] - x[0]])
        mu_true = float((c - mid) @ d / (d @ d))  # c - mid is parallel to d (Ex 3b)
        assert math.isclose(mod.mu_from_poses(x, x_next), mu_true, rel_tol=1e-9, abs_tol=1e-12)


def test_slide36_formula_gives_the_wrong_sign_for_a_right_turn_and_jumps_at_the_atan2_branch():
    """No task: a check of L06 p36 as printed (README, Ex 3, Course pitfall). Our helper fixes both effects."""
    x = np.array([0.0, 0.0, 0.3])
    nxt = helpers.arc_end_pose(x, 1.0, -0.5, 1.0)  # forward, turning right
    c = x[:2] + (1.0 / -0.5) * np.array([-math.sin(0.3), math.cos(0.3)])
    v, w = helpers.slide36_velocities(x, nxt, 1.0, c)
    assert v == pytest.approx(-1.0) and w == pytest.approx(-0.5)  # v has the wrong sign
    assert helpers.velocities_from_poses(x, nxt, 1.0, c) == pytest.approx((1.0, -0.5))
    start = np.array([math.cos(3.0), math.sin(3.0), 3.0 + math.pi / 2])  # center (0, 0), left turn over the -x axis
    nxt = helpers.arc_end_pose(start, 0.5, 0.5, 1.0)
    v, w = helpers.slide36_velocities(start, nxt, 1.0, (0.0, 0.0))
    assert w == pytest.approx(0.5 - 2 * math.pi)  # dth jumps by 2 pi
    assert helpers.velocities_from_poses(start, nxt, 1.0, (0.0, 0.0)) == pytest.approx((0.5, 0.5))


@pytest.mark.private
def test_the_official_code_uses_other_noise_than_the_sheet():
    """The code of solution 04 sets a = [0.05, 0.05, 0.01, 0.01]; the sheet asks for (0.1, 0.1, 0.01, 0.01)."""
    text = (course.COURSE / "text" / "exercises__solutions__04__sheet04sol.txt").read_text(encoding="utf-8")
    assert "a = [0.05, 0.05, 0.01, 0.01]" in text
