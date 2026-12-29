"""Tests of sheet 09 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise."""

import numpy as np
import pytest

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
models = helpers.models


# ---------------------------------------------------------------- (a) sampling
def test_a_zero_noise_moves_every_particle_like_the_model(mod):
    rng = np.random.default_rng(0)
    poses = rng.normal(size=(5, 3))
    u = np.array([0.3, 1.0, -0.2])
    np.testing.assert_allclose(mod.sample_motion_model(poses, u, (0, 0, 0, 0), rng), models.motion(poses, u), atol=1e-12)


def test_a_the_three_noise_terms_have_the_sheet_standard_deviations(mod):
    """Recover the noisy odometry of each of 40,000 particles from its move, and compare the three spreads.

    The move of one particle is a turn rot1', a straight line trans', a turn rot2' (deck 06 p24), so
    trans' = |d|, rot1' = atan2(d) - theta, rot2' = theta' - theta - rot1' exactly. A sample std has a relative
    standard error of 1 / sqrt(2 n) = 0.35 %. The tolerance of 3 % is 8 standard errors: false failure below 1e-14.
    This test fails if the alphas are used as variances (Thrun's book form) instead of standard deviations.
    """
    rng = np.random.default_rng(1)
    start = np.array([1.0, 2.0, 0.5])
    u = np.array([0.4, 1.0, 0.3])
    new = mod.sample_motion_model(np.tile(start, (40_000, 1)), u, helpers.ALPHA_SHEET09, rng)
    d = new[:, :2] - start[:2]
    rot1 = models.wrap_angle(np.arctan2(d[:, 1], d[:, 0]) - start[2])
    trans = np.hypot(d[:, 0], d[:, 1])
    rot2 = models.wrap_angle(new[:, 2] - start[2] - rot1)
    a1, a2, a3, a4 = helpers.ALPHA_SHEET09
    want = [a1 * 0.4 + a2 * 1.0, a3 * 1.0 + a4 * (0.4 + 0.3), a1 * 0.3 + a2 * 1.0]
    np.testing.assert_allclose([rot1.std(), trans.std(), rot2.std()], want, rtol=0.03)
    np.testing.assert_allclose([rot1.mean(), trans.mean(), rot2.mean()], u, atol=0.005)


# ---------------------------------------------------------------- (b) landmark EKFs and weights
def test_b_a_new_landmark_starts_where_the_reading_says(mod):
    """Robot at (1, 2) facing north, reading 2 m at +90 degrees: the landmark is 2 m to the west, at (-1, 2).
    The covariance maps back to the reading noise: H Sigma H^T = Q_t (algorithm p2 line 9)."""
    poses = np.array([[1.0, 2.0, np.pi / 2], [0.0, 0.0, 0.0]])
    mu, sigma = mod.init_landmark(poses, np.array([2.0, np.pi / 2]), helpers.MEAS_COV_SHEET09)
    np.testing.assert_allclose(mu, [[-1.0, 2.0], [0.0, 2.0]], atol=1e-12)
    H = models.observe_jacobian_landmark(poses, mu)
    np.testing.assert_allclose(H @ sigma @ np.swapaxes(H, -1, -2), np.broadcast_to(helpers.MEAS_COV_SHEET09, (2, 2, 2)), atol=1e-12)


def test_b_update_with_the_expected_reading_keeps_the_mean_and_shrinks_the_covariance(mod):
    poses = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.3]])
    mu = np.array([[3.0, 1.0], [2.0, 4.0]])
    sigma = np.array([np.diag([0.5, 0.2]), np.diag([0.1, 0.3])])
    R = np.diag([0.1, 0.01])
    for k in range(2):
        z = models.observe(poses[k], mu[k])
        mu_new, sigma_new, logw = mod.update_landmark(poses[k:k + 1], mu[k:k + 1], sigma[k:k + 1], z, R)
        np.testing.assert_allclose(mu_new[0], mu[k], atol=1e-12)
        assert np.all(np.linalg.eigvalsh(sigma[k] - sigma_new[0]) > -1e-12)          # Sigma shrinks
        H = models.observe_jacobian_landmark(poses[k], mu[k])
        Q = H @ sigma[k] @ H.T + R
        assert logw[0] == pytest.approx(-np.log(2 * np.pi) - 0.5 * np.log(np.linalg.det(Q)))   # N(0; 0, Q)


def test_b_the_weight_uses_q_not_the_reading_noise_alone(mod):
    """Algorithm p4 line 18: the weight is N(z - z_hat; 0, Q) with Q = H Sigma H^T + Q_t (not Q_t alone)."""
    pose = np.array([[0.5, -0.5, 0.2]])
    mu, sigma = np.array([[4.0, 1.0]]), np.array([[[0.4, 0.1], [0.1, 0.3]]])
    R = helpers.MEAS_COV_SHEET09
    z = models.observe(pose[0], mu[0]) + np.array([0.3, -0.05])
    _, _, logw = mod.update_landmark(pose, mu, sigma, z, R)
    H = models.observe_jacobian_landmark(pose[0], mu[0])
    nu = models.innovation(z, models.observe(pose[0], mu[0]))
    assert logw[0] == pytest.approx(float(models.gaussian_loglik2(nu, H @ sigma[0] @ H.T + R)))
    assert logw[0] != pytest.approx(float(models.gaussian_loglik2(nu, R)))


def test_b_bearing_difference_is_wrapped(mod):
    """A landmark behind the robot: expected bearing near pi, reading near -pi. The innovation is small, not 2 pi."""
    pose = np.array([[0.0, 0.0, 0.0]])
    mu, sigma = np.array([[-3.0, 0.01]]), np.array([np.eye(2) * 0.01])
    z = np.array([3.0, -np.pi + 0.005])
    mu_new, _, _ = mod.update_landmark(pose, mu, sigma, z, np.diag([0.01, 0.001]))
    assert np.hypot(*(mu_new[0] - mu[0])) < 0.05


def test_b_particle_at_the_true_pose_gets_the_largest_weight(mod):
    landmarks = np.array([[3.0, 1.0], [1.0, 4.0], [-2.0, 2.0]])
    truth = np.array([0.0, 0.0, 0.0])
    poses = np.array([truth, [0.5, 0.0, 0.0], [0.0, -0.4, 0.1]])
    p = helpers.new_particles(3, 3)
    p.poses = poses.copy()
    z = models.observe(truth, landmarks)
    mod.eval_sensor_model(p, [0, 1, 2], z, helpers.MEAS_COV_SHEET09)       # first sight: weights unchanged
    np.testing.assert_allclose(p.logw, 0.0)
    assert p.seen.all()
    p.poses = np.array([truth, [0.5, 0.0, 0.0], [0.0, -0.4, 0.1]])
    p.mu[:] = landmarks                                                    # all particles know the true map
    p.sigma[:] = 0.01 * np.eye(2)
    mod.eval_sensor_model(p, [0, 1, 2], z, helpers.MEAS_COV_SHEET09)
    assert np.argmax(p.logw) == 0


def test_b_maps_and_weights_equal_the_landmark_slam_lesson(mod):
    """eval_sensor_model against FastSLAM1.update of fundamentals/landmark_slam/fastslam.py on the same particle poses.

    No random numbers: both get the same poses and readings. Readings in file order, new and known landmarks mixed.
    """
    rng = np.random.default_rng(4)
    M, N = 6, 30
    landmarks = rng.uniform(-5, 5, size=(M, 2))
    R = np.diag([0.05, 0.01])
    fs = helpers.fastslam.FastSLAM1(N, M, meas_cov=R, rng=0)
    p = helpers.new_particles(N, M)
    for step in range(6):
        poses = rng.normal(0.0, 0.3, size=(N, 3)) + [0.2 * step, 0.0, 0.0]
        ids = rng.choice(M, size=3, replace=False)
        z = models.observe(np.array([0.2 * step, 0.0, 0.0]), landmarks[ids]) + rng.normal(0, 0.05, (3, 2))
        fs.poses, p.poses = poses.copy(), poses.copy()
        fs.update(ids, z)
        mod.eval_sensor_model(p, ids, z, R)
    slots = fs.id_of_slot[: fs.n_map]
    np.testing.assert_array_equal(np.flatnonzero(p.seen), np.sort(slots))
    np.testing.assert_allclose(p.mu[:, slots], fs.mu[:, : fs.n_map], atol=1e-10)
    np.testing.assert_allclose(p.sigma[:, slots], fs.sigma[:, : fs.n_map], atol=1e-10)
    np.testing.assert_allclose(p.logw - p.logw.max(), fs.logw - fs.logw.max(), atol=1e-8)


# ---------------------------------------------------------------- (c) resampling
def test_c_equal_weights_keep_every_particle_once(mod):
    rng = np.random.default_rng(2)
    for n in (1, 7, 100):
        np.testing.assert_array_equal(np.sort(mod.stochastic_universal_sampling(np.full(n, 1.0 / n), rng)), np.arange(n))


def test_c_copy_counts_are_floor_or_ceil_of_n_w(mod):
    """Low variance: particle i gets floor(N w_i) or ceil(N w_i) copies, for every draw (deck 09 p25)."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        w = rng.dirichlet(np.ones(20))
        counts = np.bincount(mod.stochastic_universal_sampling(w, rng), minlength=20)
        assert counts.sum() == 20
        assert np.all(counts >= np.floor(20 * w) - 1e-9) and np.all(counts <= np.ceil(20 * w) + 1e-9)


def test_c_copy_counts_are_unbiased(mod):
    """Mean count over 4000 draws equals N w_i. Each count has std <= 0.5, so the mean has std <= 0.008.
    The tolerance 0.05 is more than 6 such standard deviations: false failure below 1e-9."""
    rng = np.random.default_rng(5)
    w = np.array([0.05, 0.4, 0.13, 0.02, 0.4])
    counts = np.mean([np.bincount(mod.stochastic_universal_sampling(w, rng), minlength=5) for _ in range(4000)], axis=0)
    np.testing.assert_allclose(counts, 5 * w, atol=0.05)


def test_c_resampling_copies_maps_and_resets_the_weights(mod):
    rng = np.random.default_rng(6)
    p = helpers.new_particles(4, 2)
    p.poses = np.arange(12, dtype=float).reshape(4, 3)
    p.mu[:, 0] = np.arange(8, dtype=float).reshape(4, 2)
    p.seen[0] = True
    p.logw = np.log(np.array([1e-12, 1.0, 1e-12, 1e-12]))       # particle 1 has (almost) all the weight
    new = mod.resample_particles(p, rng)
    np.testing.assert_allclose(new.poses, np.tile(p.poses[1], (4, 1)))
    np.testing.assert_allclose(new.mu[:, 0], np.tile(p.mu[1, 0], (4, 1)))
    np.testing.assert_allclose(new.logw, new.logw[0])
    new.mu[0, 0] = -99.0                                          # the copies must not share memory
    assert p.mu[1, 0, 0] == 2.0 and new.mu[1, 0, 0] == 2.0


# ---------------------------------------------------------------- the whole filter
def test_whole_filter_on_simulated_runs_with_ground_truth(mod):
    """Three simulated runs with true poses, N = 50, motion noise 0.1 x the sheet alpha.

    With the full sheet alpha the error has a heavy tail (one of our runs: 1.6 m), so a fixed bound fails by chance.
    At 0.1 x alpha our solution gives ATE 0.093 +- 0.047 m and landmark RMSE 0.091 +- 0.053 m over 60 runs
    (largest 0.28 m). The bound 0.6 m is more than 10 standard deviations above the mean.
    """
    for seed in range(3):
        landmarks, truth, steps, alpha, R = helpers.simulate(seed, alpha_scale=0.1)
        out = helpers.run_fastslam(mod, steps, len(landmarks), 50, alpha, R, seed=seed + 1000)
        assert helpers.ate(truth, out["poses"]) < 0.6
        assert helpers.landmark_rmse(landmarks, out["landmarks"]) < 0.6


@pytest.mark.private
def test_course_data_run_with_the_sheet_noise(mod):
    """The course run (fastSLAM_framework data): 331 steps, 1212 readings, 9 landmarks; N = 100, sheet noise.

    All 9 landmarks get a map entry. Our solution on seed 0 ends near (5, 5) heading north, landmark RMSE below 1 m
    (20 seeds: 0.27 m on average, see README).
    """
    landmarks, steps = helpers.load_course_data()
    assert landmarks.shape == (9, 2) and len(steps) == 331 and sum(len(s.ids) for s in steps) == 1212
    out = helpers.run_fastslam(mod, steps, 9, 100, helpers.ALPHA_SHEET09, helpers.MEAS_COV_SHEET09, seed=0)
    assert out["particles"].seen.all()
    assert helpers.landmark_rmse(landmarks, out["landmarks"]) < 1.0
    end = out["poses"][-1]
    assert np.hypot(end[0] - 5.0, end[1] - 5.0) < 0.6 and abs(models.wrap_angle(end[2] - np.pi / 2)) < 0.2
