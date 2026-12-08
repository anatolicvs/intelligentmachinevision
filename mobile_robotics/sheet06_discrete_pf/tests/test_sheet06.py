"""Tests of sheet 06 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise."""

import math

import numpy as np
import pytest
from scipy import stats

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")


# --- Ex 1: discrete Bayes filter ------------------------------------------------------------------

@pytest.mark.parametrize("direction", [+1, -1])
def test_ex1_each_column_of_the_transition_matrix_sums_to_one(mod, direction):
    P = np.asarray(mod.transition_matrix(direction, 20))
    assert P.shape == (20, 20) and (P >= 0).all()
    np.testing.assert_allclose(P.sum(axis=0), 1.0, atol=1e-12)


def test_ex1_a_free_cell_moves_0_1_2_cells_with_quarter_half_quarter(mod):
    f = np.asarray(mod.transition_matrix(+1, 20))[:, 5]
    np.testing.assert_allclose(f[[5, 6, 7]], [0.25, 0.5, 0.25])
    assert f.sum() == pytest.approx(1.0) and np.count_nonzero(f) == 3
    b = np.asarray(mod.transition_matrix(-1, 20))[:, 10]
    np.testing.assert_allclose(b[[10, 9, 8]], [0.25, 0.5, 0.25])


def test_ex1_the_wall_rules_of_the_sheet(mod):
    f = np.asarray(mod.transition_matrix(+1, 20))
    assert f[19, 19] == pytest.approx(1.0)  # last cell, forward: stay with 100 %
    assert f[18, 18] == pytest.approx(0.25) and f[19, 18] == pytest.approx(0.75)  # second to last: 25 % / 75 %
    b = np.asarray(mod.transition_matrix(-1, 20))
    assert b[0, 0] == pytest.approx(1.0)
    assert b[1, 1] == pytest.approx(0.25) and b[0, 1] == pytest.approx(0.75)


def test_ex1_backward_is_the_mirror_image_of_forward(mod):
    J = np.eye(20)[::-1]
    np.testing.assert_allclose(mod.transition_matrix(-1, 20), J @ np.asarray(mod.transition_matrix(+1, 20)) @ J)


def test_ex1_one_forward_command_from_the_start(mod):
    bel = np.zeros(20)
    bel[9] = 1.0
    out = np.asarray(mod.predict(bel, +1))
    np.testing.assert_allclose(out[[9, 10, 11]], [0.25, 0.5, 0.25])
    assert out.sum() == pytest.approx(1.0)


def test_ex1_the_run_starts_in_the_10th_cell_and_every_belief_sums_to_one(mod):
    B = np.asarray(mod.run_discrete_filter())
    assert B.shape == (13, 20)
    np.testing.assert_array_equal(B[0], np.eye(20)[9])
    np.testing.assert_allclose(B.sum(axis=1), 1.0, atol=1e-12)


def test_ex1_the_final_belief_matches_400000_simulated_robots(mod):
    """Independent check: each robot draws 0, 1 or 2 cells per command; the wall stops it."""
    rng = np.random.default_rng(6)
    n = 400_000
    pos = np.full(n, 9)
    for u in mod.COMMANDS:
        pos = np.clip(pos + u * rng.choice(3, size=n, p=[0.25, 0.5, 0.25]), 0, 19)
    freq = np.bincount(pos, minlength=20) / n
    final = np.asarray(mod.run_discrete_filter())[-1]
    # Each frequency misses its probability by at most sqrt(0.25 / n) = 0.0008 (one standard error).
    # 5 standard errors in each of 20 cells: a correct filter fails with a probability below 2e-5.
    assert np.abs(freq - final).max() < 5 * math.sqrt(0.25 / n)


def test_ex1_the_final_belief_peaks_at_index_15_with_0_2050(mod):
    final = np.asarray(mod.run_discrete_filter())[-1]
    assert int(np.argmax(final)) == 15
    assert final[15] == pytest.approx(0.2050225735, abs=1e-9)  # the official notebook gives the same (README)


# --- Ex 2a: motion model ----------------------------------------------------------------------------

def test_ex2a_without_noise_each_particle_moves_exactly(mod):
    rng = np.random.default_rng(1)
    p = np.column_stack([rng.uniform(0, 10, (50, 2)), rng.uniform(-math.pi, math.pi, 50)])
    out = np.asarray(mod.sample_motion_model(rng, (0.3, 1.0, -0.2), p, (0, 0, 0, 0)))
    np.testing.assert_allclose(out[:, 0], p[:, 0] + np.cos(p[:, 2] + 0.3), atol=1e-12)
    np.testing.assert_allclose(out[:, 1], p[:, 1] + np.sin(p[:, 2] + 0.3), atol=1e-12)
    np.testing.assert_allclose(np.remainder(out[:, 2] - p[:, 2] - 0.1 + np.pi, 2 * np.pi) - np.pi, 0.0, atol=1e-12)


def test_ex2a_uses_the_file_order_r1_t_r2(mod):
    out = np.asarray(mod.sample_motion_model(np.random.default_rng(0), (0.0, 1.0, math.pi / 2), np.zeros((1, 3)),
                                             (0, 0, 0, 0)))
    np.testing.assert_allclose(out[0, :2], [1.0, 0.0], atol=1e-12)
    assert math.isclose(math.remainder(out[0, 2] - math.pi / 2, 2 * math.pi), 0.0, abs_tol=1e-12)


def test_ex2a_motion_parameters_have_the_l06_p24_standard_deviations(mod):
    n, odo = 200_000, (0.3, 2.0, 0.2)  # (r1, t, r2)
    p0 = np.zeros((n, 3))
    out = np.asarray(mod.sample_motion_model(np.random.default_rng(2), odo, p0))
    assert not p0.any(), "do not change the input array"
    t = np.hypot(out[:, 0], out[:, 1])
    r1 = np.arctan2(out[:, 1], out[:, 0])
    r2 = np.remainder(out[:, 2] - r1 + np.pi, 2 * np.pi) - np.pi
    a1, a2, a3, a4 = 0.1, 0.1, 0.05, 0.05
    want = [a1 * 0.3 + a2 * 2.0, a3 * 2.0 + a4 * 0.5, a1 * 0.2 + a2 * 2.0]
    # A sample std misses sigma by about sigma / sqrt(2 n) = 0.16 %; 2 % is more than 10 standard errors.
    # A correct sampler fails this bound with a probability below 1e-20.
    np.testing.assert_allclose([r1.std(), t.std(), r2.std()], want, rtol=0.02)


# --- Ex 2b: sensor model ----------------------------------------------------------------------------

LANDMARKS = {1: np.array([2.0, 1.0]), 2: np.array([0.0, 4.0]), 3: np.array([9.0, 2.0])}


def test_ex2b_weights_are_the_normalized_product_of_range_densities(mod):
    rng = np.random.default_rng(3)
    p = np.column_stack([rng.uniform(0, 5, (40, 2)), rng.uniform(-math.pi, math.pi, 40)])
    ids, ranges = np.array([1, 2]), np.array([2.1, 3.0])
    w = np.asarray(mod.eval_sensor_model(ids, ranges, p, LANDMARKS, 0.2))
    assert w.shape == (40,) and (w >= 0).all() and w.sum() == pytest.approx(1.0)
    lik = np.ones(40)
    for i, r in zip(ids, ranges):
        lik *= stats.norm.pdf(r, np.hypot(*(LANDMARKS[i] - p[:, :2]).T), 0.2)
    np.testing.assert_allclose(w, lik / lik.sum(), rtol=1e-9, atol=1e-300)


def test_ex2b_sigma_r_is_a_standard_deviation(mod):
    # Two particles: range error 0 and about 0.2 m (one sigma). Their weights differ by exp(-(e / 0.2)^2 / 2).
    p = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    z = math.hypot(9.0, 2.0)  # the exact range of landmark 3 from the first particle
    w = np.asarray(mod.eval_sensor_model(np.array([3]), np.array([z]), p, LANDMARKS, 0.2))
    e = z - math.hypot(8.8, 2.0)  # the range error of the second particle: 0.195 m
    assert w[1] / w[0] == pytest.approx(math.exp(-0.5 * (e / 0.2) ** 2), rel=1e-9)


def test_ex2b_particles_far_from_every_landmark_still_get_finite_weights(mod):
    p = np.column_stack([np.linspace(100.0, 110.0, 20), np.full(20, 100.0), np.zeros(20)])
    w = np.asarray(mod.eval_sensor_model(np.array([1, 2, 3]), np.array([1.0, 1.0, 1.0]), p, LANDMARKS, 0.2))
    assert np.isfinite(w).all() and w.sum() == pytest.approx(1.0), "add log likelihoods; subtract the largest"


def test_ex2b_a_step_without_readings_gives_equal_weights(mod):
    w = np.asarray(mod.eval_sensor_model(np.array([], dtype=int), np.array([]), np.zeros((8, 3)), LANDMARKS, 0.2))
    np.testing.assert_allclose(w, 1.0 / 8)


# --- Ex 2c: resampling -----------------------------------------------------------------------------

def _tagged(n):
    return np.column_stack([np.arange(n, dtype=float), np.zeros(n), np.zeros(n)])  # column 0 = particle number


def test_ex2c_each_count_is_floor_or_ceil_of_n_times_the_weight(mod):
    rng = np.random.default_rng(4)
    for _ in range(200):
        n = int(rng.integers(5, 60))
        w = rng.dirichlet(np.full(n, 0.5))
        out = np.asarray(mod.resample_particles(rng, _tagged(n), w))
        assert out.shape == (n, 3)
        c = np.bincount(out[:, 0].astype(int), minlength=n)
        assert np.all((c >= np.floor(n * w - 1e-9)) & (c <= np.ceil(n * w + 1e-9))), "one random number, n pointers"


def test_ex2c_equal_weights_keep_every_particle_once(mod):
    out = np.asarray(mod.resample_particles(np.random.default_rng(5), _tagged(100), np.full(100, 0.01)))
    np.testing.assert_array_equal(np.sort(out[:, 0]), np.arange(100))


def test_ex2c_resampling_is_unbiased(mod):
    rng = np.random.default_rng(6)
    w = np.array([0.5, 0.25, 0.125, 0.0625, 0.0375, 0.025, 0.0, 0.0])
    runs = 2000
    c = np.zeros(8)
    for _ in range(runs):
        c += np.bincount(np.asarray(mod.resample_particles(rng, _tagged(8), w))[:, 0].astype(int), minlength=8)
    # A systematic count has variance at most 1/4: the mean over 2000 runs has a standard error of at most 0.011.
    # 5 standard errors: a correct sampler fails with a probability below 1e-5.
    assert np.abs(c / runs - 8 * w).max() < 5 * 0.5 / math.sqrt(runs)
    assert c[6] == 0 and c[7] == 0  # a particle with weight 0 never survives


# --- the whole filter (loop in helpers.py) ----------------------------------------------------------

def test_simulated_data_has_the_course_format_and_ground_truth():
    data = helpers.simulate(0)
    assert sorted(data.landmarks) == list(range(1, 10))
    assert data.truth.shape == (len(data.steps) + 1, 3)
    assert all(s.z.shape == (s.ids.size, 2) and set(s.ids) <= set(data.landmarks) for s in data.steps)


def test_the_filter_tracks_a_simulated_run_from_a_known_start(mod):
    data = helpers.simulate(3)
    run = helpers.run_particle_filter(mod, data, 500, seed=3, start_pose=data.truth[0])
    pos, _ = helpers.errors(run["estimates"], data.truth)
    # Measured on this world with 200 filter seeds: the largest RMSE was 0.046 m, the median 0.038 m.
    # The bound 0.25 m is 5 times that largest value: a correct filter fails it far less than 1 time in 200.
    assert np.sqrt(np.mean(pos[-50:] ** 2)) < 0.25


@pytest.mark.private
def test_the_filter_explains_the_course_data_from_a_known_start(mod):
    data = helpers.load_course()
    assert len(data.steps) == 331 and sum(s.ids.size for s in data.steps) == 1212
    run = helpers.run_particle_filter(mod, data, 500, seed=0, start_pose=(0.0, 0.0, 0.0))
    rr, rb = helpers.residuals(run["estimates"], data, 50)
    # The filter uses the ranges only. The bearing residuals are a held-out check of the heading.
    # Measured over 100 filter seeds: largest range RMS 0.099 m, largest bearing RMS 0.060 rad (half the bounds).
    assert np.sqrt(np.mean(rr ** 2)) < 0.2 and np.sqrt(np.mean(rb ** 2)) < 0.15
