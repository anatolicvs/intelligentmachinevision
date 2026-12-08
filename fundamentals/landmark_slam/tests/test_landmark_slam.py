"""Tests of the landmark SLAM lesson. Each test checks one statement of README.md.

Run from the repository root (about 10 s):
  pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam
NumPy, SciPy and Matplotlib only. The course data tests skip when the private course files are absent.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from fundamentals.landmark_slam import course_data, metrics, models, simulator
from fundamentals.landmark_slam.ekf_slam import EKFSLAM, EKFSLAMNN
from fundamentals.landmark_slam.fastslam import (
    FastSLAM1,
    FastSLAM1ML,
    effective_sample_size,
    low_variance_resample,
    multinomial_resample,
)

RNG = np.random.default_rng(12345)


def numeric_jacobian(f, x, eps=1e-6, wrap_rows=()):
    """Central differences. Rows in `wrap_rows` are angles: their differences are wrapped."""
    x = np.asarray(x, dtype=float)
    f0 = np.asarray(f(x))
    J = np.zeros((f0.size, x.size))
    for i in range(x.size):
        d = np.zeros_like(x)
        d[i] = eps
        diff = np.asarray(f(x + d)) - np.asarray(f(x - d))
        for r in wrap_rows:
            diff[r] = models.wrap_angle(diff[r])
        J[:, i] = diff / (2 * eps)
    return J


# ---------- Stage 1: models and Jacobians ----------


@pytest.mark.parametrize("seed", range(5))
def test_motion_jacobians_match_finite_differences(seed):
    r = np.random.default_rng(seed)
    pose = np.array([r.uniform(0, 10), r.uniform(0, 10), r.uniform(-np.pi, np.pi)])
    u = np.array([r.uniform(-0.5, 0.5), r.uniform(0.05, 1.0), r.uniform(-0.5, 0.5)])
    G, V = models.motion_jacobians(pose, u)
    assert np.allclose(G, numeric_jacobian(lambda p: models.motion(p, u), pose, wrap_rows=(2,)), atol=1e-7)
    assert np.allclose(V, numeric_jacobian(lambda v: models.motion(pose, v), u, wrap_rows=(2,)), atol=1e-7)


@pytest.mark.parametrize("seed", range(5))
def test_measurement_jacobians_match_finite_differences(seed):
    r = np.random.default_rng(seed)
    pose = np.array([r.uniform(0, 10), r.uniform(0, 10), r.uniform(-np.pi, np.pi)])
    lm = pose[:2] + r.uniform(0.5, 4.0) * np.array([np.cos(a := r.uniform(-np.pi, np.pi)), np.sin(a)])
    Hl = models.observe_jacobian_landmark(pose, lm)
    Hp = models.observe_jacobian_pose(pose, lm)
    assert np.allclose(Hl, numeric_jacobian(lambda m: models.observe(pose, m), lm, wrap_rows=(1,)), atol=1e-7)
    assert np.allclose(Hp, numeric_jacobian(lambda p: models.observe(p, lm), pose, wrap_rows=(1,)), atol=1e-7)


@pytest.mark.parametrize("seed", range(5))
def test_inverse_model_undoes_the_model_and_its_jacobians_match(seed):
    r = np.random.default_rng(seed)
    pose = np.array([r.uniform(0, 10), r.uniform(0, 10), r.uniform(-np.pi, np.pi)])
    z = np.array([r.uniform(0.3, 5.0), r.uniform(-np.pi, np.pi)])
    assert np.allclose(models.observe(pose, models.inverse_observe(pose, z)), z)
    G_R, G_z = models.inverse_observe_jacobians(pose, z)
    assert np.allclose(G_R, numeric_jacobian(lambda p: models.inverse_observe(p, z), pose), atol=1e-7)
    assert np.allclose(G_z, numeric_jacobian(lambda q: models.inverse_observe(pose, q), z), atol=1e-7)


def test_odometry_std_is_the_formula_of_the_sheet09_solution():
    """sheet09sol p2: sigma_rot1 = a1 |rot1| + a2 trans, sigma_trans = a3 trans + a4 (|rot1| + |rot2|)."""
    u = np.array([0.3, 0.5, -0.2])
    a1, a2, a3, a4 = models.ALPHA_SHEET09
    expected = [a1 * 0.3 + a2 * 0.5, a3 * 0.5 + a4 * (0.3 + 0.2), a1 * 0.2 + a2 * 0.5]
    assert np.allclose(models.odometry_std(u), expected)


def test_particle_cloud_after_prediction_matches_the_ekf_covariance():
    """Without readings, FastSLAM's sampled poses and the EKF prediction describe the same Gaussian (to first order)."""
    run = simulator.simulate(simulator.SimConfig(), seed=3)
    f = FastSLAM1(20000, 9, rng=1, keep_history=False)
    e = EKFSLAM(9)
    for s in run.steps[:40]:
        f.predict(s.odometry)
        e.predict(s.odometry)
    est = f.estimate()
    assert np.allclose(np.diag(est.pose_cov), np.diag(e.P[:3, :3]), rtol=0.08)
    assert np.allclose(est.pose[:2], e.mu[:2], atol=0.05)


# ---------- Stage 3: resampling ----------


@pytest.mark.parametrize("n", [5, 37, 200])
def test_low_variance_resampling_gives_each_particle_floor_or_ceil_of_n_w(n):
    r = np.random.default_rng(n)
    for _ in range(50):
        w = r.dirichlet(np.full(n, 0.5))
        counts = np.bincount(low_variance_resample(w, r), minlength=n)
        assert counts.sum() == n
        assert np.all(counts >= np.floor(n * w) - 1e-9) and np.all(counts <= np.ceil(n * w) + 1e-9)


def test_low_variance_resampling_with_equal_weights_keeps_every_particle_once():
    idx = low_variance_resample(np.full(100, 0.01), RNG)
    assert np.array_equal(idx, np.arange(100))


def test_low_variance_resampling_is_unbiased_and_has_less_variance_than_multinomial():
    r = np.random.default_rng(7)
    n = 20
    w = r.dirichlet(np.ones(n))
    lv = np.array([np.bincount(low_variance_resample(w, r), minlength=n) for _ in range(4000)])
    mn = np.array([np.bincount(multinomial_resample(w, r), minlength=n) for _ in range(4000)])
    assert np.allclose(lv.mean(0), n * w, atol=0.05)
    assert np.allclose(mn.mean(0), n * w, atol=0.15)
    assert lv.var(0).sum() < 0.3 * mn.var(0).sum()


def test_effective_sample_size_is_n_for_equal_weights_and_1_for_one_particle():
    assert effective_sample_size(np.ones(50)) == pytest.approx(50)
    assert effective_sample_size(np.eye(1, 50)[0]) == pytest.approx(1)


# ---------- Stage 2 and 4: FastSLAM against the truth and against EKF-SLAM ----------


def zero_noise_run(seed=0, steps=120):
    cfg = simulator.SimConfig(alpha=(0.0, 0.0, 0.0, 0.0), meas_cov=np.zeros((2, 2)))
    run = simulator.simulate(cfg, seed)
    run.steps = run.steps[:steps]
    run.poses = run.poses[: steps + 1]
    return run


def test_fastslam_with_one_particle_and_zero_noise_reproduces_the_truth():
    run = zero_noise_run()
    f = FastSLAM1(1, 9, alpha=(0, 0, 0, 0), meas_cov=np.diag([1e-6, 1e-6]), rng=0)
    est = [f.step(s.odometry, s.ids, s.z) for s in run.steps]
    assert np.allclose([e.pose for e in est], run.poses[1:], atol=1e-12)
    seen = np.all(np.isfinite(est[-1].landmarks), axis=1)
    assert seen.sum() >= 5
    assert np.allclose(est[-1].landmarks[seen], run.landmarks[seen], atol=1e-9)
    assert metrics.ate(run.poses, np.vstack([run.poses[:1], [e.pose for e in est]])) < 1e-12


def test_without_motion_noise_ekf_slam_and_fastslam_give_the_same_map():
    """With a certain pose, EKF-SLAM has no robot-landmark correlation, and both filters run the same 2x2 EKFs."""
    cfg = simulator.SimConfig(alpha=(0.0, 0.0, 0.0, 0.0))
    run = simulator.simulate(cfg, 4)
    f = FastSLAM1(3, 9, alpha=cfg.alpha, meas_cov=cfg.meas_cov, rng=0)
    e = EKFSLAM(9, alpha=cfg.alpha, meas_cov=cfg.meas_cov)
    for s in run.steps:
        ef, ee = f.step(s.odometry, s.ids, s.z), e.step(s.odometry, s.ids, s.z)
    seen = np.all(np.isfinite(ee.landmarks), axis=1)
    assert np.allclose(ef.landmarks[seen], ee.landmarks[seen], atol=1e-9)
    assert np.allclose(ef.landmark_cov[seen], ee.landmark_cov[seen], atol=1e-12)


def test_ekf_slam_and_fastslam_agree_on_a_tiny_case():
    """Small motion noise, 3 landmarks, 30 steps, 3000 particles: the two posteriors are close."""
    lms = np.array([[2.0, 1.0], [1.0, 3.0], [3.5, 2.5]])
    cfg = simulator.SimConfig(
        n_landmarks=3, landmarks=lms, alpha=(0.02, 0.02, 0.01, 0.01), max_steps=30, waypoints=np.array([[4.0, 4.0]])
    )
    run = simulator.simulate(cfg, 0)
    f = FastSLAM1(3000, 3, alpha=cfg.alpha, meas_cov=cfg.meas_cov, rng=0, resample="neff")
    e = EKFSLAM(3, alpha=cfg.alpha, meas_cov=cfg.meas_cov)
    for s in run.steps:
        ef, ee = f.step(s.odometry, s.ids, s.z), e.step(s.odometry, s.ids, s.z)
    assert np.linalg.norm(ef.pose[:2] - ee.pose[:2]) < 0.02
    assert abs(models.wrap_angle(ef.pose[2] - ee.pose[2])) < 0.01
    assert np.max(np.linalg.norm(ef.landmarks - ee.landmarks, axis=1)) < 0.03
    assert np.allclose(np.sqrt(np.diag(ef.pose_cov)), np.sqrt(np.diag(ee.pose_cov)), rtol=0.35, atol=2e-3)


def test_resampling_makes_the_paths_of_the_particles_merge():
    run = simulator.simulate(simulator.SimConfig(), 1)
    f = FastSLAM1(50, 9, rng=0)
    g = FastSLAM1(50, 9, rng=0, resample="never")
    for s in run.steps:
        f.step(s.odometry, s.ids, s.z)
        g.step(s.odometry, s.ids, s.z)
    prof = f.ancestor_profile()
    assert np.all(np.diff(prof) >= 0)  # more distinct ancestors at later steps
    assert prof[0] < 5 and prof[-1] > 10
    assert np.all(g.ancestor_profile() == 50) and g.distinct_roots[-1] == 50
    # The genealogy gives back the stored pose history of a particle.
    k = f.best_index()
    path = f.particle_path(k)
    assert np.allclose(path[-1], f.poses[k]) and np.allclose(path[0], 0.0)


# ---------- Stage 5: NEES ----------


def test_nees_band_is_the_band_of_the_repository_protocol():
    """nees_1000_runs.txt line 1: 1000 runs, 11 states: band 10.71..11.29."""
    lo, hi = metrics.nees_band(11, 1000)
    assert (round(lo, 2), round(hi, 2)) == (10.71, 11.29)


def test_pose_nees_has_one_value_per_step_mean_3_for_exact_errors_and_nan_for_one_particle():
    T = 4000
    P = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.002], [0.0, 0.002, 0.01]])
    truth = np.zeros((T, 3))
    errs = RNG.multivariate_normal(np.zeros(3), P, size=T)
    ests = [metrics.Estimate(e, P, np.zeros((0, 2)), np.zeros((0, 2, 2))) for e in errs]
    nees = metrics.pose_nees(truth, ests)
    assert nees.shape == (T,)
    assert abs(nees.mean() - 3.0) < 0.15
    single = metrics.Estimate(np.zeros(3), np.zeros((3, 3)), np.zeros((0, 2)), np.zeros((0, 2, 2)))
    assert np.isnan(metrics.pose_nees(np.ones((1, 3)), [single])[0])


def test_full_nees_counts_the_seen_landmarks():
    run = simulator.simulate(simulator.SimConfig(), 2)
    e = EKFSLAM(9, alpha=run.config.alpha, meas_cov=run.config.meas_cov)
    for k, s in enumerate(run.steps):
        est = e.step(s.odometry, s.ids, s.z, full=(k == run.T - 1))
    value, dof = metrics.full_nees(run.poses[-1], run.landmarks, est)
    assert dof == 3 + 2 * int(np.all(np.isfinite(est.landmarks), axis=1).sum())
    assert np.isfinite(value) and value > 0


# ---------- Data: course format and simulator ----------


def test_simulator_writes_the_course_format_and_reads_it_back(tmp_path):
    run = simulator.simulate(simulator.SimConfig(), 5)
    run.write(tmp_path)
    world = course_data.read_world(tmp_path / "world.dat")
    steps = course_data.read_sensor_data(tmp_path / "sensor_data.dat")
    assert sorted(world) == list(range(1, 10))
    assert len(steps) == run.T
    assert all(np.array_equal(a.ids, b.ids + 1) and np.allclose(a.z, b.z) for a, b in zip(steps, run.steps))
    assert np.allclose(course_data.read_ground_truth(tmp_path / "ground_truth.dat"), run.poses)


def test_simulated_readings_have_the_configured_noise():
    cfg = simulator.SimConfig()
    run = simulator.simulate(cfg, 6)
    res = np.vstack([models.innovation(s.z, models.observe(run.poses[k + 1], run.landmarks[s.ids])) for k, s in enumerate(run.steps)])
    C = np.cov(res.T)
    assert np.allclose(np.diag(C), np.diag(cfg.meas_cov), rtol=0.15)
    assert abs(C[0, 1]) / np.sqrt(C[0, 0] * C[1, 1]) < 0.1
    true_range = np.hstack([models.observe(run.poses[k + 1], run.landmarks[s.ids])[:, 0] for k, s in enumerate(run.steps)])
    assert np.all(true_range < cfg.max_range)  # the noisy range may exceed it, as in the course data (5.29 m)


@pytest.mark.skipif(not course_data.course_data_available(), reason="private course files are absent")
def test_course_data_port_reads_9_landmarks_331_steps_1212_readings():
    lms, steps = course_data.load_course()
    assert lms.shape == (9, 2)
    assert len(steps) == 331
    assert sum(len(s.ids) for s in steps) == 1212
    assert all(s.ids.min() >= 0 and s.ids.max() <= 8 for s in steps if len(s.ids))


@pytest.mark.skipif(not course_data.course_data_available(), reason="private course files are absent")
def test_sheet09_noise_is_too_large_for_the_course_data():
    """Mean NIS far below 2 with Q_t = diag(1.0, 0.1); close to 2 with std 0.1 m and 0.05 rad."""
    lms, steps = course_data.load_course()
    nis = {}
    for name, R in (("sheet", models.MEAS_COV_SHEET09), ("fitted", simulator.MEAS_COV_SIM)):
        e = EKFSLAM(9, meas_cov=R)
        for s in steps:
            e.step(s.odometry, s.ids, s.z)
        nis[name] = np.mean(e.nis)
    assert nis["sheet"] < 0.1
    assert 1.7 < nis["fitted"] < 2.3


# ---------- Extension: unknown data association ----------


def test_unknown_association_finds_every_landmark_of_a_sparse_world():
    cfg = simulator.SimConfig(n_landmarks=6, min_separation=3.0, alpha=(0.02, 0.02, 0.01, 0.01))
    run = simulator.simulate(cfg, 8)
    run.steps, run.poses = run.steps[:150], run.poses[:151]
    f = FastSLAM1ML(30, capacity=20, alpha=cfg.alpha, meas_cov=cfg.meas_cov, rng=0)
    e = EKFSLAMNN(20, alpha=cfg.alpha, meas_cov=cfg.meas_cov)
    for s in run.steps:
        f.step(s.odometry, s.ids, s.z)
        e.step(s.odometry, s.ids, s.z)
    seen = len(np.unique(np.hstack([s.ids for s in run.steps])))
    m_f, c_f = f.best_map()
    m_e, c_e = e.map()
    assert sorted(c_f) == sorted(set(c_f)) and len(c_f) == seen
    assert sorted(c_e) == sorted(set(c_e)) and len(c_e) == seen
    k = f.best_index()
    assert f.n_wrong[k] == 0 and e.n_wrong == 0


def test_the_filters_never_read_the_true_ids_for_unknown_association():
    """Same readings with shuffled id labels give the same map: the ids are only used for scoring."""
    cfg = simulator.SimConfig(n_landmarks=6, min_separation=3.0)
    run = simulator.simulate(cfg, 9)
    perm = np.random.default_rng(0).permutation(6)
    a, b = EKFSLAMNN(20, meas_cov=cfg.meas_cov), EKFSLAMNN(20, meas_cov=cfg.meas_cov)
    for s in run.steps[:100]:
        a.step(s.odometry, s.ids, s.z)
        b.step(s.odometry, perm[s.ids], s.z)
    assert np.allclose(a.map()[0], b.map()[0])


def test_simconfig_is_a_plain_dataclass():
    cfg = dataclasses.replace(simulator.SimConfig(), n_landmarks=4)
    assert cfg.n_landmarks == 4
