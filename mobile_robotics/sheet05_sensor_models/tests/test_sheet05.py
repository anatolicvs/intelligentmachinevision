"""Tests of sheet 05 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise."""

import math

import numpy as np
import pytest
from scipy import stats

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")


def _independent_likelihood(m):
    """The likelihood of Ex 1 written with scipy: product of N(d_i; |m - x_i|, var_i) over the two towers."""
    towers, d, var = np.array([[12.0, 4.0], [5.0, 7.0]]), np.array([3.9, 4.5]), np.array([1.0, 1.5])
    e = np.linalg.norm(towers - np.asarray(m, float), axis=1)
    return float(np.prod(stats.norm.pdf(d, loc=e, scale=np.sqrt(var))))


# --- Ex 1 ----------------------------------------------------------------------------------------

def test_ex1a_the_friend_is_more_likely_at_the_university(mod):
    uni, home = float(mod.likelihood(mod.UNIVERSITY)), float(mod.likelihood(mod.HOME))
    assert uni == pytest.approx(0.0979, abs=5e-5), "sheet 05 gives VARIANCES: pass var, not sigma"
    assert home == pytest.approx(0.0114, abs=5e-5)
    assert uni > home


def test_ex1a_likelihood_works_on_arrays_of_places(mod):
    rng = np.random.default_rng(5)
    places = rng.uniform(-2.0, 16.0, size=(4, 6, 2))
    got = np.asarray(mod.likelihood(places))
    assert got.shape == (4, 6)
    want = np.array([[_independent_likelihood(p) for p in row] for row in places])
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-300)


def test_ex1b_the_grid_has_rows_for_y_and_columns_for_x(mod):
    xs, ys = np.array([3.0, 6.0, 10.0]), np.array([3.0, 8.0])
    Z = np.asarray(mod.likelihood_grid(xs, ys))
    assert Z.shape == (2, 3)
    assert Z[0, 1] == pytest.approx(_independent_likelihood([6.0, 3.0]))   # home
    assert Z[1, 2] == pytest.approx(_independent_likelihood([10.0, 8.0]))  # university


def test_ex1b_the_likelihood_is_a_density_in_z_but_not_in_m(mod):
    # Over the readings z = (d0, d1), for a fixed place m, it integrates to 1 (Riemann sum, step 0.25 m).
    step = 0.25
    grid = np.arange(-5.0, 15.0 + 1e-9, step)
    over_z = sum(float(mod.likelihood(mod.UNIVERSITY, d=np.array([a, b]))) for a in grid for b in grid) * step**2
    assert over_z == pytest.approx(1.0, abs=1e-3)
    # Over the places m, for the fixed reading, it does not: the integral is 1.92 (run.py: 1.9242 on a finer grid).
    g = np.arange(-17.0, 34.0, 0.1)
    over_m = helpers.integrate_2d(mod.likelihood, g, g - 3.0)
    assert over_m == pytest.approx(1.924, abs=0.005)


def test_ex1b_the_maximum_sits_where_both_circles_meet(mod):
    for p in helpers.circle_intersections(mod.TOWERS[0], 3.9, mod.TOWERS[1], 4.5):
        assert float(mod.likelihood(p)) == pytest.approx(1.0 / (2.0 * math.pi * math.sqrt(1.5)), rel=1e-9)


def test_ex1c_the_prior_turns_the_answer_to_home_with_0_214(mod):
    post = np.asarray(mod.posterior([float(mod.likelihood(mod.HOME)), float(mod.likelihood(mod.UNIVERSITY))],
                                    [mod.PRIOR_HOME, mod.PRIOR_UNIVERSITY]))
    assert post.sum() == pytest.approx(1.0)
    assert post[0] == pytest.approx(0.2143, abs=1e-4) and post[1] == pytest.approx(0.7857, abs=1e-4)


def test_ex1c_a_zero_prior_gives_a_zero_posterior(mod):
    post = np.asarray(mod.posterior([0.2, 0.5, 0.9], [0.5, 0.5, 0.0]))
    np.testing.assert_allclose(post, [0.2 / 0.7, 0.5 / 0.7, 0.0])


# --- Ex 2 ----------------------------------------------------------------------------------------

def test_ex2_expected_measurement_of_a_known_triangle(mod):
    h = np.asarray(mod.expected_measurement([1.0, 2.0, 0.5], [4.0, 6.0]))  # dx = 3, dy = 4
    assert h[0] == pytest.approx(5.0)
    assert h[1] == pytest.approx(math.atan2(4.0, 3.0) - 0.5)


def test_ex2_expected_bearing_is_wrapped(mod):
    rng = np.random.default_rng(6)
    x = np.column_stack([rng.uniform(-5, 5, (200, 2)), rng.uniform(-10, 10, 200)])  # headings beyond pi too
    lm = rng.uniform(-5, 5, (200, 2))
    h = np.asarray(mod.expected_measurement(x, lm))
    np.testing.assert_allclose(h, helpers.observe(x, lm), atol=1e-12)
    assert np.all((h[:, 1] >= -math.pi) & (h[:, 1] < math.pi))


def test_ex2_the_density_is_the_product_of_two_normal_densities(mod):
    p = float(mod.range_bearing_likelihood([5.1, 0.427 + 0.05], [1.0, 2.0, 0.5], [4.0, 6.0], 0.04, 0.01))
    b = math.atan2(4.0, 3.0) - 0.5
    want = stats.norm.pdf(5.1, 5.0, 0.2) * stats.norm.pdf(0.427 + 0.05, b, 0.1)
    assert p == pytest.approx(want, rel=1e-9), "var_r and var_b are VARIANCES"


def test_ex2_a_bearing_error_across_pi_is_small(mod):
    # The landmark is straight behind the robot: b_hat = pi (or -pi). The reading -pi + 0.01 is 0.01 rad away.
    p = float(mod.range_bearing_likelihood([3.0, -math.pi + 0.01], [0, 0, 0], [-3.0, 0.0], 0.04, 0.01))
    assert p == pytest.approx(stats.norm.pdf(0.0, 0, 0.2) * stats.norm.pdf(0.01, 0, 0.1), rel=1e-6)


def test_ex2_the_density_integrates_to_one_over_the_readings(mod):
    x, lm, var_r, var_b = np.array([1.0, 2.0, 0.5]), np.array([4.0, 6.0]), 0.04, 0.01
    zr = np.linspace(3.0, 7.0, 801)
    zb = np.linspace(-math.pi, math.pi, 1441)[:-1]
    R, B = np.meshgrid(zr, zb)
    p = np.asarray(mod.range_bearing_likelihood(np.stack([R, B], axis=-1), x, lm, var_r, var_b))
    assert p.shape == R.shape
    assert np.trapezoid(p.sum(axis=0) * (zb[1] - zb[0]), zr) == pytest.approx(1.0, abs=1e-6)


def test_ex2_the_density_does_not_change_when_robot_and_landmark_move_together(mod):
    rng = np.random.default_rng(8)
    for _ in range(50):
        x, lm = np.array([*rng.uniform(-5, 5, 2), rng.uniform(-math.pi, math.pi)]), rng.uniform(-5, 5, 2)
        z = np.array([rng.uniform(0.1, 9.0), rng.uniform(-math.pi, math.pi)])
        a, t = rng.uniform(-math.pi, math.pi), rng.uniform(-5, 5, 2)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        x2 = np.array([*(rot @ x[:2] + t), x[2] + a])
        l2 = rot @ lm + t
        assert float(mod.range_bearing_likelihood(z, x2, l2, 0.1, 0.2)) == pytest.approx(
            float(mod.range_bearing_likelihood(z, x, lm, 0.1, 0.2)), rel=1e-9, abs=1e-300)


def test_ex2_sampled_readings_follow_the_density(mod):
    x, lm, var_r, var_b, n = np.array([1.0, 2.0, 0.5]), np.array([4.0, 6.0]), 0.04, 0.01, 100_000
    z = helpers.sample_range_bearing(np.random.default_rng(9), x, lm, var_r, var_b, n)
    logp = np.log(np.asarray(mod.range_bearing_likelihood(z, x, lm, var_r, var_b)))
    exact = -math.log(2.0 * math.pi * 0.2 * 0.1) - 1.0  # E[log N] = -log(2 pi s_r s_b) - 1 for two independent normals
    # The mean of log p has standard error std / sqrt(n) = 0.0032 here; 5 standard errors: false failure below 1e-6.
    assert abs(logp.mean() - exact) < 5 * logp.std() / math.sqrt(n)


@pytest.mark.private
def test_official_solution_numbers_match_ours(mod):
    """Solution 05 p2-4 prints 0.0979, 0.0114, 0.0374, 0.786 and 0.214. We round ours and compare."""
    text = (course.COURSE / "text" / "exercises__solutions__05__sheet05sol.txt").read_text(encoding="utf-8")
    uni, home = float(mod.likelihood(mod.UNIVERSITY)), float(mod.likelihood(mod.HOME))
    pz = 0.7 * home + 0.3 * uni
    for value in (f"{uni:.4f}", f"{home:.4f}", f"{pz:.4f}", f"{0.3 * uni / pz:.3f}", f"{0.7 * home / pz:.3f}"):
        assert value in text, value
