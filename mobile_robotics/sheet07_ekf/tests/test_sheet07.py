"""Tests of sheet 07 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise."""

import numpy as np
import pytest

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")


def _random_poses_and_odometry(n, seed):
    rng = np.random.default_rng(seed)
    poses = np.column_stack([rng.uniform(-5, 5, n), rng.uniform(-5, 5, n), rng.uniform(-np.pi, np.pi, n)])
    odo = np.column_stack([rng.uniform(-1.0, 1.0, n), rng.uniform(0.0, 2.0, n), rng.uniform(-1.0, 1.0, n)])
    return poses, odo


# ---------------------------------------------------------------- Ex 1: the shared correction
def test_ex1_correction_in_1d_is_a_weighted_mean(mod):
    """Deck 10 p12: the 1D correction is the variance-weighted mean of prediction and reading."""
    mu_bar, var_bar, z, var_z = 2.0, 4.0, 5.0, 1.0
    mu, var = mod.kalman_correct(np.array([mu_bar]), np.array([[var_bar]]), np.array([z - mu_bar]), np.array([[1.0]]), np.array([[var_z]]))
    assert mu[0] == pytest.approx((var_z * mu_bar + var_bar * z) / (var_bar + var_z))
    assert var[0, 0] == pytest.approx(var_bar * var_z / (var_bar + var_z))


def test_ex1_correction_equals_the_information_form_for_a_linear_model(mod):
    """For linear h(x) = C x the KF posterior also has the information form (another algebra, same answer):
    Sigma^-1 = Sigma_bar^-1 + C^T R^-1 C and Sigma^-1 mu = Sigma_bar^-1 mu_bar + C^T R^-1 z."""
    rng = np.random.default_rng(3)
    A = rng.normal(size=(3, 3))
    sigma_bar = A @ A.T + 0.5 * np.eye(3)
    mu_bar = rng.normal(size=3)
    C = rng.normal(size=(2, 3))
    R = np.diag([0.3, 0.7])
    z = rng.normal(size=2)
    mu, sigma = mod.kalman_correct(mu_bar, sigma_bar, z - C @ mu_bar, C, R)
    info = np.linalg.inv(sigma_bar) + C.T @ np.linalg.inv(R) @ C
    np.testing.assert_allclose(sigma, np.linalg.inv(info), atol=1e-10)
    np.testing.assert_allclose(mu, np.linalg.solve(info, np.linalg.solve(sigma_bar, mu_bar) + C.T @ np.linalg.solve(R, z)), atol=1e-10)
    np.testing.assert_allclose(sigma, sigma.T, atol=1e-12)


# ---------------------------------------------------------------- Ex 2: prediction
def test_ex2_motion_jacobian_matches_finite_differences(mod):
    """Central differences have an error of about eps^2 = 1e-12 times the third derivative: 1e-6 is a wide margin."""
    poses, odo = _random_poses_and_odometry(200, seed=1)
    for x, u in zip(poses, odo):
        numeric = helpers.numerical_jacobian(lambda p: helpers.motion(p, u), x)
        np.testing.assert_allclose(mod.motion_jacobian(x, u), numeric, atol=1e-6)


def test_ex2_motion_jacobian_matches_the_landmark_slam_lesson(mod):
    """fundamentals/landmark_slam/models.py:62 computes the same G (as F_x of the EKF-SLAM prediction)."""
    poses, odo = _random_poses_and_odometry(50, seed=2)
    for x, u in zip(poses, odo):
        np.testing.assert_allclose(mod.motion_jacobian(x, u), helpers.models.motion_jacobians(x, u)[0], atol=1e-12)


def test_ex2_prediction_moves_the_mean_and_adds_the_motion_noise(mod):
    mu = np.array([1.0, 2.0, 0.0])
    u = np.array([np.pi / 2, 1.0, 0.0])            # turn left 90 degrees, then drive 1 m
    mu_bar, sigma_bar = mod.prediction_step(mu, np.zeros((3, 3)), u)
    np.testing.assert_allclose(mu_bar, [1.0, 3.0, np.pi / 2], atol=1e-12)
    np.testing.assert_allclose(sigma_bar, mod.MOTION_COV_SHEET07, atol=1e-12)   # G 0 G^T + Q = Q
    np.testing.assert_allclose(np.diag(mod.MOTION_COV_SHEET07), [0.2, 0.2, 0.02])


def test_ex2_prediction_matches_a_monte_carlo_cloud(mod):
    """Small noise: the linearized covariance equals the covariance of 40,000 moved samples.

    Each entry of a sample covariance has a standard error of about sqrt((S_ii S_jj + S_ij^2) / n): 3e-5 to 2e-4
    here. The tolerance (4e-4 + 5 % of the entry) is at least 6 of these for every entry, so a correct step fails
    with a probability below 1e-8. The linearization error itself is below 1 % here.
    """
    rng = np.random.default_rng(11)
    mu, u = np.array([0.5, -1.0, 0.3]), np.array([0.2, 1.5, -0.1])
    sigma = np.diag([0.01, 0.02, 0.004])
    Q = np.diag([0.001, 0.002, 0.0005])
    _, sigma_bar = mod.prediction_step(mu, sigma, u, Q)
    x = rng.multivariate_normal(mu, sigma, size=40_000)
    moved = helpers.motion(x, u) + rng.multivariate_normal(np.zeros(3), Q, size=len(x))
    np.testing.assert_allclose(np.cov(moved.T), sigma_bar, rtol=0.05, atol=4e-4)


# ---------------------------------------------------------------- Ex 3: correction
def test_ex3_range_jacobian_matches_finite_differences(mod):
    rng = np.random.default_rng(4)
    poses, _ = _random_poses_and_odometry(100, seed=5)
    for x in poses:
        lms = rng.uniform(-10, 10, size=(3, 2))
        numeric = helpers.numerical_jacobian(lambda p: np.hypot(lms[:, 0] - p[0], lms[:, 1] - p[1]), x)
        np.testing.assert_allclose(mod.range_jacobian(x, lms), numeric, atol=1e-6)


def test_ex3_range_jacobian_has_unit_rows_and_no_heading_column(mod):
    """A range does not depend on the heading. The position part of each row is a unit vector."""
    H = mod.range_jacobian(np.array([1.0, 1.0, 2.0]), np.array([[4.0, 5.0], [1.0, -2.0]]))
    assert H.shape == (2, 3)
    np.testing.assert_allclose(H[:, 2], 0.0)
    np.testing.assert_allclose(np.hypot(H[:, 0], H[:, 1]), 1.0)
    np.testing.assert_allclose(H[0], [-0.6, -0.8, 0.0])


def test_ex3_correction_pulls_the_mean_along_the_line_of_sight(mod):
    """One landmark at (5, 0). The prediction says 5 m, the reading says 4 m: the robot is closer, x grows.
    Only the variance along the line of sight (x) shrinks; y and heading keep theirs (no correlation here)."""
    mu, sigma = mod.correction_step(np.zeros(3), np.eye(3), [0], [4.0], np.array([[5.0, 0.0]]), range_var=1.0)
    np.testing.assert_allclose(mu, [0.5, 0.0, 0.0], atol=1e-12)        # weighted mean of 0 and +1 with equal weights
    np.testing.assert_allclose(np.diag(sigma), [0.5, 1.0, 1.0], atol=1e-12)


def test_ex3_correction_without_readings_keeps_the_prediction(mod):
    mu_bar, sigma_bar = np.array([1.0, 2.0, 0.5]), np.diag([0.3, 0.2, 0.1])
    mu, sigma = mod.correction_step(mu_bar, sigma_bar, np.array([], dtype=int), np.array([]), np.zeros((9, 2)))
    np.testing.assert_allclose(mu, mu_bar)
    np.testing.assert_allclose(sigma, sigma_bar)


def test_ex3_correction_learns_the_heading_through_the_correlation(mod):
    """The range never sees the heading. But after a move, x, y and heading are correlated (G mixes them),
    so a range reading also shrinks the heading variance (solution 07 p5, last paragraph)."""
    mu_bar, sigma_bar = mod.prediction_step(np.zeros(3), np.diag([0.01, 0.01, 0.2]), np.array([0.0, 1.0, 0.0]),
                                            np.diag([1e-4, 1e-4, 1e-4]))
    assert abs(sigma_bar[1, 2]) > 0.1                                   # y and heading are correlated
    _, sigma = mod.correction_step(mu_bar, sigma_bar, [0], [3.0], np.array([[1.0, 3.0]]), range_var=0.01)
    assert sigma[2, 2] < 0.5 * sigma_bar[2, 2]


# ---------------------------------------------------------------- the whole filter
def test_filter_on_simulated_runs_matched_noise_is_consistent_the_sheet_noise_is_not(mod):
    """10 simulated runs with ground truth (fixed seeds, so the test is deterministic for one implementation).

    Matched noise: pose NEES near 3 (our solution: 2.9). Sheet noise: NEES far below 3 (under-confident, 0.03).
    The bounds are wide: a small change of the implementation (for example no symmetrization) passes.
    """
    nees = {"sheet": [], "matched": []}
    for seed in range(10):
        lms, truth, steps = helpers.simulate(seed)
        sheet = helpers.run_filter(mod.prediction_step, mod.correction_step, steps, lms)
        matched = helpers.run_filter(mod.prediction_step, mod.correction_step, steps, lms, sigma0=1e-6 * np.eye(3),
                                     motion_cov=lambda mu, u: helpers.matched_motion_cov(mu, u, helpers.models.ALPHA_SHEET09),
                                     range_var=0.01)
        nees["sheet"].append(np.mean(helpers.errors(truth, sheet["means"], sheet["covs"])["nees"][1:]))
        nees["matched"].append(np.mean(helpers.errors(truth, matched["means"], matched["covs"])["nees"][1:]))
    assert 2.0 < np.mean(nees["matched"]) < 4.5
    assert np.mean(nees["sheet"]) < 0.2


@pytest.mark.private
def test_course_data_run_with_the_sheet_noise(mod):
    """The course run (kf_framework data): 331 steps, 1212 range readings, 9 landmarks, start belief N(0, I).

    The EKF ends near (5, 5) heading north, as the dead reckoning does. The mean NIS per reading is far below 1:
    the sheet noise is much larger than the noise of the data.
    """
    lms, steps = helpers.load_course_data()
    assert lms.shape == (9, 2) and len(steps) == 331 and sum(len(s.ids) for s in steps) == 1212
    out = helpers.run_filter(mod.prediction_step, mod.correction_step, steps, lms)
    end = out["means"][-1]
    assert np.hypot(end[0] - 5.0, end[1] - 5.0) < 0.3
    assert abs(helpers.wrap_angle(end[2] - np.pi / 2)) < 0.1
    assert out["nis"].sum() / out["dof"].sum() < 0.1
