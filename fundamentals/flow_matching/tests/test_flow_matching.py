"""Tests of the flow-matching lesson.

Each test compares our code with an independent computation: a closed form, a Monte Carlo
average, a finite difference, or a second implementation that the test writes out.
The statements under test are those of the post (README section 1.3 names it).
"""

import numpy as np
import pytest
from scipy import stats

from fundamentals.flow_matching import action_chunk, experiments, fields, guidance, kv_cache, paths, train

CENTERS = paths.ring_centers()
SD = 0.18
SCHEDULES = [paths.linear_schedule, paths.vp_schedule]


def population(x, t, schedule=paths.linear_schedule):
    return fields.mixture_velocity(x, t, CENTERS, SD, schedule=schedule)


@pytest.fixture(scope="module")
def data():
    return paths.ring(240, np.random.default_rng(0))


# ------------------------------------------------------------------ stage 1: the line

@pytest.mark.parametrize("schedule", SCHEDULES)
def test_the_path_starts_at_the_noise_and_ends_at_the_data(schedule):
    rng = np.random.default_rng(0)
    x0, x1 = rng.standard_normal((5, 2)), rng.standard_normal((5, 2))
    assert np.allclose(paths.interpolate(x0, x1, 0.0, schedule), x0)
    assert np.allclose(paths.interpolate(x0, x1, 1.0, schedule), x1)


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_the_velocity_is_the_time_derivative_of_the_path(schedule):
    rng = np.random.default_rng(1)
    x0, x1, t, h = rng.standard_normal((5, 2)), rng.standard_normal((5, 2)), 0.37, 1e-6
    numeric = (paths.interpolate(x0, x1, t + h, schedule) - paths.interpolate(x0, x1, t - h, schedule)) / (2 * h)
    assert np.allclose(paths.conditional_velocity(x0, x1, t, schedule), numeric, atol=1e-8)


def test_the_velocity_of_the_straight_line_is_constant_and_points_at_the_data():
    rng = np.random.default_rng(2)
    x0, x1 = rng.standard_normal((5, 2)), rng.standard_normal((5, 2))
    for t in (0.0, 0.3, 0.9):
        x = paths.interpolate(x0, x1, t)
        assert np.allclose(paths.conditional_velocity(x0, x1, t), x1 - x0)
        assert np.allclose(paths.conditional_velocity_at(x, x1, t), x1 - x0)


def test_velocity_end_point_and_noise_are_three_views_of_one_prediction():
    rng = np.random.default_rng(3)
    x0, x1, t = rng.standard_normal((6, 2)), rng.standard_normal((6, 2)), 0.6
    x = paths.interpolate(x0, x1, t)
    v = x1 - x0
    assert np.allclose(paths.endpoint_from_velocity(x, t, v), x1)
    assert np.allclose(paths.noise_from_velocity(x, t, v), x0)
    guess = rng.standard_normal((6, 2))  # any prediction converts there and back
    assert np.allclose(paths.velocity_from_endpoint(x, t, paths.endpoint_from_velocity(x, t, guess)), guess)
    assert np.allclose(paths.velocity_from_noise(x, t, paths.noise_from_velocity(x, t, guess)), guess)


def test_the_three_losses_differ_only_by_a_weight_that_depends_on_time():
    rng = np.random.default_rng(4)
    x0, x1, t = rng.standard_normal((6, 2)), rng.standard_normal((6, 2)), 0.8
    x = paths.interpolate(x0, x1, t)
    v = rng.standard_normal((6, 2))
    loss_v = ((v - (x1 - x0)) ** 2).sum(axis=1)
    loss_x1 = ((paths.endpoint_from_velocity(x, t, v) - x1) ** 2).sum(axis=1)
    loss_x0 = ((paths.noise_from_velocity(x, t, v) - x0) ** 2).sum(axis=1)
    assert np.allclose(loss_v, loss_x1 / (1 - t) ** 2)
    assert np.allclose(loss_v, loss_x0 / t**2)


def test_a_conversion_to_the_velocity_multiplies_the_error():
    x, error = np.zeros((1, 2)), np.array([[0.01, 0.0]])
    late = paths.velocity_from_endpoint(x, 0.9, x + error) - paths.velocity_from_endpoint(x, 0.9, x)
    early = paths.velocity_from_noise(x, 0.1, x) - paths.velocity_from_noise(x, 0.1, x + error)
    assert np.allclose(late, 10.0 * error)  # 1 / (1 - 0.9)
    assert np.allclose(early, 10.0 * error)  # 1 / 0.1
    with np.errstate(divide="ignore", invalid="ignore"):
        assert not np.isfinite(paths.velocity_from_noise(x, 0.0, x + error)).all()  # no value at t = 0


def test_pi0_time_density_is_a_density_and_fits_its_sampler():
    grid = np.linspace(0.0, 1.0, 200001)
    density = paths.pi0_time_density(grid)
    assert np.isclose(((density[1:] + density[:-1]) / 2 * np.diff(grid)).sum(), 1.0, atol=1e-6)
    assert np.isclose(paths.pi0_time_density(0.0), 1.5 / 0.999)
    assert paths.pi0_time_density(0.9995) == 0.0
    # The distribution function is the integral of the density.
    upto = grid <= 0.4
    integral = ((density[upto][1:] + density[upto][:-1]) / 2 * np.diff(grid[upto])).sum()
    assert np.isclose(paths.pi0_time_cdf(0.4), integral, atol=1e-6)
    tau = paths.sample_pi0_time(20000, np.random.default_rng(5))
    assert tau.min() >= 0.0 and tau.max() <= 0.999
    assert stats.kstest(tau, paths.pi0_time_cdf).pvalue > 0.01


def test_pi0_time_sampler_is_the_openpi_sampler_with_the_time_turned_around():
    draws = np.random.default_rng(6).beta(1.5, 1.0, size=1000)
    openpi_time = draws * 0.999 + 0.001  # the line of openpi; there t = 1 is noise
    ours = paths.sample_pi0_time(1000, np.random.default_rng(6))
    assert np.allclose(paths.to_openpi_time(ours), openpi_time)


def test_openpi_convention_gives_the_same_training_pair_and_the_same_samples():
    rng = np.random.default_rng(7)
    noise, action, tau = rng.standard_normal((4, 2)), rng.standard_normal((4, 2)), 0.3
    t = paths.to_openpi_time(tau)
    x_openpi = t * noise + (1 - t) * action  # openpi: x_t = t * noise + (1 - t) * actions
    u_openpi = noise - action  # openpi: u_t = noise - actions
    assert np.allclose(x_openpi, paths.interpolate(noise, action, tau))
    assert np.allclose(u_openpi, paths.to_openpi_velocity(paths.conditional_velocity(noise, action, tau)))
    # Sampling: openpi starts at t = 1 and uses dt = -1 / N.
    steps, x = 10, noise.copy()
    dt, time = -1.0 / steps, 1.0
    for _ in range(steps):
        x = x + dt * paths.to_openpi_velocity(population(x, 1.0 - time))
        time += dt
    assert np.allclose(x, fields.euler(population, noise, steps))


# ------------------------------------------------------------------ stage 2: the average field

@pytest.mark.parametrize("t", [0.0, 0.3, 0.7, 0.95])
def test_one_gaussian_has_a_closed_form_velocity(t):
    """Data N(m, s^2 I), noise N(0, I): x_t is Gaussian, so E[x1 - x0 | x_t] is a linear function."""
    m, s = np.array([1.5, -0.7]), 0.6
    x = np.random.default_rng(8).standard_normal((7, 2)) * 2.0
    slope = (t * s**2 - (1 - t)) / (t**2 * s**2 + (1 - t) ** 2)  # Cov(x1 - x0, x_t) / Var(x_t)
    closed = m + slope * (x - t * m)
    assert np.allclose(fields.mixture_velocity(x, t, m[None], s), closed)


def test_euler_follows_the_closed_form_flow_of_one_gaussian_with_order_one():
    """For one Gaussian the flow is x_t = t m + sqrt(t^2 s^2 + (1 - t)^2) x_0. So x_1 = m + s x_0."""
    m, s = np.array([1.5, -0.7]), 0.6
    start = np.random.default_rng(9).standard_normal((50, 2))
    field = lambda x, t: fields.mixture_velocity(x, t, m[None], s)
    errors = [np.abs(fields.euler(field, start, n) - (m + s * start)).max() for n in (100, 200, 400)]
    assert errors[2] < 1e-2
    assert 1.8 < errors[0] / errors[1] < 2.2 and 1.8 < errors[1] / errors[2] < 2.2


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_the_field_is_the_average_of_the_line_velocities(schedule):
    """Monte Carlo: the error (line velocity - field) has mean zero against each function of x_t."""
    rng = np.random.default_rng(10)
    n, t = 200000, 0.45
    x1 = CENTERS[rng.integers(0, 8, size=n)] + SD * rng.standard_normal((n, 2))
    x0 = rng.standard_normal((n, 2))
    xt = paths.interpolate(x0, x1, t, schedule)
    residual = paths.conditional_velocity(x0, x1, t, schedule) - population(xt, t, schedule)
    probes = [np.ones(n), xt[:, 0], xt[:, 1], xt[:, 0] * xt[:, 1], np.sin(xt[:, 0]), np.cos(2 * xt[:, 1])]
    for g in probes:
        product = residual * g[:, None]
        assert np.all(np.abs(product.mean(axis=0)) < 4.5 * product.std(axis=0) / np.sqrt(n))
    # A wrong field fails this test: the field of the other schedule.
    other = paths.vp_schedule if schedule is paths.linear_schedule else paths.linear_schedule
    wrong = (paths.conditional_velocity(x0, x1, t, schedule) - population(xt, t, other)) * xt[:, :1]
    assert np.any(np.abs(wrong.mean(axis=0)) > 10 * wrong.std(axis=0) / np.sqrt(n))


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_the_field_moves_the_density_as_the_continuity_equation_says(schedule):
    """d p / d t + div(p u) = 0, with finite differences of our density and our field."""
    x = np.random.default_rng(11).uniform(-3.5, 3.5, size=(40, 2))
    t, h = 0.55, 1e-4
    p = lambda x, t: np.exp(fields.mixture_log_density(x, t, CENTERS, SD, schedule=schedule))
    flux = lambda x: p(x, t)[:, None] * population(x, t, schedule)
    dp_dt = (p(x, t + h) - p(x, t - h)) / (2 * h)
    ex, ey = np.array([h, 0.0]), np.array([0.0, h])
    divergence = (flux(x + ex)[:, 0] - flux(x - ex)[:, 0] + flux(x + ey)[:, 1] - flux(x - ey)[:, 1]) / (2 * h)
    scale = np.abs(dp_dt).max()
    assert scale > 1e-3
    assert np.abs(dp_dt + divergence).max() < 1e-5 * scale


def test_the_score_is_a_linear_function_of_the_velocity():
    x = np.random.default_rng(12).uniform(-3.0, 3.0, size=(30, 2))
    t, h = 0.4, 1e-5
    log_p = lambda x: fields.mixture_log_density(x, t, CENTERS, SD)
    numeric = np.stack([(log_p(x + d) - log_p(x - d)) / (2 * h) for d in (np.array([h, 0.0]), np.array([0.0, h]))], axis=1)
    u = population(x, t)
    assert np.allclose(paths.score_from_velocity(x, t, u), numeric, atol=1e-6)
    assert np.allclose(paths.velocity_from_score(x, t, numeric), u, atol=1e-6)
    _, x0_mean, _ = fields.mixture_posteriors(x, t, CENTERS, SD)
    assert np.allclose(numeric, -x0_mean / (1 - t), atol=1e-6)  # score = -E[x0 | x] / (1 - t)


def test_the_predicted_end_point_is_the_average_of_the_possible_data_points():
    x = np.random.default_rng(13).standard_normal((20, 2))
    for t in (0.0, 0.5, 0.9):
        x1_mean, x0_mean, _ = fields.mixture_posteriors(x, t, CENTERS, SD)
        u = population(x, t)
        assert np.allclose(paths.endpoint_from_velocity(x, t, u), x1_mean)
        assert np.allclose(paths.noise_from_velocity(x, t, u), x0_mean)


def test_finite_data_set_formula_of_the_post(data):
    x = np.random.default_rng(14).standard_normal((15, 2)) * 1.5
    for t in (0.0, 0.4, 0.8):
        logit = -((x[:, None, :] - t * data[None, :, :]) ** 2).sum(axis=2) / (2 * (1 - t) ** 2)
        w = np.exp(logit - logit.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        formula = (w @ data - x) / (1 - t)
        assert np.allclose(fields.empirical_velocity(x, t, data), formula)
        assert np.allclose(fields.figure_velocity(x, t, data), formula)  # the floor is not active here


def test_one_time_for_each_point_gives_the_same_velocity_as_one_call_for_each_point(data):
    rng = np.random.default_rng(15)
    x, t = rng.standard_normal((12, 2)), rng.uniform(0.0, 0.95, size=12)
    each = np.vstack([fields.empirical_velocity(x[i:i + 1], float(t[i]), data) for i in range(12)])
    assert np.allclose(fields.empirical_velocity(x, t, data), each)


def test_at_time_zero_the_field_points_at_the_data_mean_so_one_step_lands_there(data):
    start = np.random.default_rng(16).standard_normal((100, 2))
    assert np.allclose(fields.empirical_velocity(start, 0.0, data), data.mean(axis=0) - start)
    one = fields.euler(lambda x, t: fields.empirical_velocity(x, t, data), start, 1)
    assert np.abs(one - data.mean(axis=0)).max() < 1e-12


def test_the_last_euler_step_lands_on_a_weighted_mean_of_training_points(data):
    exact = lambda x, t: fields.empirical_velocity(x, t, data)
    start = np.random.default_rng(17).standard_normal((300, 2))
    for steps in (10, 400):
        before = fields.euler(exact, start, steps - 1, 0.0, 1.0 - 1.0 / steps)
        _, _, weights = fields.mixture_posteriors(before, 1.0 - 1.0 / steps, data, 0.0)
        final = fields.euler(exact, start, steps)
        assert np.allclose(final, weights @ data, atol=1e-9)
        on_a_point = fields.nearest_distance(final, data) < 1e-6
        if steps == 10:
            assert on_a_point.mean() < 0.02  # 10 steps do not copy the training data
        else:
            assert on_a_point.mean() > 0.9  # many steps do


def test_trajectories_of_the_field_do_not_fold(data):
    start = np.random.default_rng(18).standard_normal((100, 2))
    exact = lambda x, t: fields.empirical_velocity(x, t, data)
    assert fields.flow_map_determinant(exact, start, 160, 0.8).min() > 0.0
    # The straight lines of the training do cross at the same time; the field trajectories do not.
    times = np.linspace(0.0, 1.0, 101)[:, None, None]
    x1 = data[np.random.default_rng(19).integers(0, len(data), size=100)]
    lines = (1 - times) * start[None] + times * x1[None]
    _, path = fields.euler(exact, start, 100, return_path=True)
    assert experiments.crossing_pairs(lines[:100], same_step=True) > 0
    assert experiments.crossing_pairs(path[:100], same_step=True) == 0
    assert experiments.crossing_pairs(lines[::100]) > 5 * experiments.crossing_pairs(path[::4])


def test_crossing_counter_on_a_known_case():
    cross = np.array([[[0.0, 0.0], [0.0, 1.0]], [[1.0, 1.0], [1.0, 0.0]]])  # an X: the two lines cross
    apart = np.array([[[0.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 1.0]]])  # two parallel lines
    assert experiments.crossing_pairs(cross) == 1 and experiments.crossing_pairs(apart) == 0
    assert experiments.crossing_pairs(cross, same_step=True) == 1


def test_energy_distance_and_detour_on_known_cases():
    rng = np.random.default_rng(20)
    a, b = rng.standard_normal((400, 2)), rng.standard_normal((400, 2))
    assert fields.energy_distance(a, a) == pytest.approx(0.0, abs=1e-12)
    assert fields.energy_distance(a, b + 2.0) > 10 * fields.energy_distance(a, b)
    corner = np.array([[[0.0, 0.0]], [[1.0, 0.0]], [[1.0, 1.0]]])  # two sides of a square
    assert fields.straightness(corner)[0] == pytest.approx(np.sqrt(2.0))


# ------------------------------------------------------------------ stage 3: training

def test_the_gradient_of_the_network_agrees_with_finite_differences():
    rng = np.random.default_rng(21)
    params = train.init_params(rng, hidden=6)
    x, t, target = rng.standard_normal((9, 2)), rng.uniform(size=9), rng.standard_normal((9, 2))
    _, grad = train.loss_and_grad(params, x, t, target)
    for key in params:
        flat = params[key].reshape(-1)
        for index in rng.choice(flat.size, size=min(4, flat.size), replace=False):
            old = flat[index]
            flat[index] = old + 1e-6
            up = train.loss_and_grad(params, x, t, target)[0]
            flat[index] = old - 1e-6
            down = train.loss_and_grad(params, x, t, target)[0]
            flat[index] = old
            assert grad[key].reshape(-1)[index] == pytest.approx((up - down) / 2e-6, rel=1e-4, abs=1e-7)


def test_a_training_batch_lies_on_straight_lines(data):
    xt, t, target = train.cfm_batch(data, 5000, np.random.default_rng(22))
    x1 = xt + (1 - t[:, None]) * target  # the end of the line
    assert fields.nearest_distance(x1, data).max() < 1e-9
    x0 = xt - t[:, None] * target  # the start of the line
    assert abs(x0.mean()) < 0.05 and abs(x0.std() - 1.0) < 0.05
    assert t.min() >= 0.0 and t.max() <= 1.0
    _, t_pi0, _ = train.cfm_batch(data, 5000, np.random.default_rng(22), time_sampling="pi0")
    assert np.mean(t_pi0 < 0.5) > 0.6  # pi0 draws noisy points more often


def test_a_short_training_moves_the_network_toward_the_exact_field(data):
    result = train.train_cfm(data, steps=500, batch=256, hidden=64, seed=1)
    assert result.losses[-1] < result.losses[0] - 1.0
    net = lambda x, t: train.forward(result.params, x, t)
    _, marginal_net, _ = experiments.cfm_loss(net, data, 4000, seed=2)
    _, marginal_zero, _ = experiments.cfm_loss(lambda x, t: np.zeros_like(x), data, 4000, seed=2)
    assert marginal_net < 0.25 * marginal_zero


def test_the_two_losses_differ_by_one_constant_for_each_field(data):
    """Theorem 2 of the post: the loss against the single line = the loss against the average + a constant."""
    rotate = np.array([[0.0, -1.0], [1.0, 0.0]])
    candidates = {
        "zero": lambda x, t: np.zeros_like(x),
        "exact": lambda x, t: fields.empirical_velocity(x, t, data),
        "rotation": lambda x, t: x @ rotate.T,
        "to the mean": lambda x, t: data.mean(axis=0) - x,
    }
    gaps, errors, marginals = [], [], {}
    for name, field in candidates.items():
        conditional, marginal, standard_error = experiments.cfm_loss(field, data, 20000, seed=3)
        gaps.append(conditional - marginal)
        errors.append(standard_error)
        marginals[name] = marginal
    assert marginals["exact"] == pytest.approx(0.0, abs=1e-12)
    assert min(marginals["zero"], marginals["rotation"], marginals["to the mean"]) > 1.0
    assert max(gaps) - min(gaps) < 4 * max(errors)
    assert min(gaps) > 3.0  # the constant is large: the training loss never goes near zero


# ------------------------------------------------------------------ stage 6: guidance

def test_classifier_free_guidance_limits_and_score_form():
    x = np.random.default_rng(23).standard_normal((30, 2))
    t, w = 0.4, 2.5
    v_all = population(x, t)
    v_cond = fields.mixture_velocity(x, t, CENTERS[:3], SD)
    assert np.allclose(guidance.classifier_free(v_all, v_cond, 0.0), v_all)
    assert np.allclose(guidance.classifier_free(v_all, v_cond, 1.0), v_cond)
    mixed_score = guidance.classifier_free(paths.score_from_velocity(x, t, v_all), paths.score_from_velocity(x, t, v_cond), w)
    assert np.allclose(guidance.classifier_free(v_all, v_cond, w), paths.velocity_from_score(x, t, mixed_score))


def test_the_slope_of_the_end_point_cost_agrees_with_the_chain_rule():
    """One Gaussian: the field is linear in x, so the end point is a x + b with a known number a."""
    m, s, t = np.array([2.6, 0.0]), 0.6, 0.5
    field = lambda x, t: fields.mixture_velocity(x, t, m[None], s)
    cost = guidance.disc_cost(m, 1.5)
    x = m + np.random.default_rng(24).uniform(-0.6, 0.6, size=(20, 2))
    a = 1.0 + (1 - t) * (t * s**2 - (1 - t)) / (t**2 * s**2 + (1 - t) ** 2)  # d end point / d x
    end = paths.endpoint_from_velocity(x, t, field(x, t))
    distance = np.linalg.norm(end - m, axis=1, keepdims=True)
    assert distance.max() < 1.5 and distance.min() > 1e-3
    analytic = a * (-(1.5 - distance) * (end - m) / distance)  # a * slope of 0.5 (radius - distance)^2
    assert np.allclose(guidance.endpoint_cost_gradient(field, cost, x, t), analytic, atol=1e-6)


def test_constraint_guidance_helps_late_and_cannot_help_at_the_start():
    start = np.random.default_rng(25).standard_normal((600, 2))
    cost = guidance.disc_cost(CENTERS[0], 0.6)
    inside = lambda x: (np.linalg.norm(x - CENTERS[0], axis=1) < 0.6).mean()
    plain = fields.euler(population, start, 50)
    guided = fields.euler(guidance.constraint_guided(population, cost, 50.0), start, 50)
    assert inside(plain) > 0.08 and inside(guided) == 0.0
    # At t = 0 the predicted end point is the data mean for each start: the cost has no slope there.
    end = paths.endpoint_from_velocity(start, 0.0, population(start, 0.0))
    assert np.abs(end).max() < 1e-12
    assert np.abs(guidance.endpoint_cost_gradient(population, cost, start, 0.0)).max() == 0.0
    # A weak push leaves samples inside: the method gives no guarantee.
    weak = fields.euler(guidance.constraint_guided(population, cost, 2.0), start, 50)
    assert inside(weak) > 0.05


# ------------------------------------------------------------------ stage 7: the robot

def test_cosine_schedule_goes_from_clean_to_noise():
    ab = action_chunk.cosine_alpha_bar(50)
    assert ab[0] == 1.0 and ab[-1] < 1e-3 and np.all(np.diff(ab) < 0)


def test_the_diffusion_step_is_gaussian_conditioning():
    """Independent form: x_prev and x_now are jointly Gaussian for a known clean chunk c."""
    ab = action_chunk.cosine_alpha_bar(50)
    c, x = np.array([[0.7, -1.2]]), np.array([[0.3, 0.9]])
    for k in (5, 25, 45):
        a_now, a_prev = ab[k], ab[k - 1]
        a = a_now / a_prev  # x_now = sqrt(a) x_prev + sqrt(1 - a) noise
        covariance, variance_now, variance_prev = np.sqrt(a) * (1 - a_prev), 1 - a_now, 1 - a_prev
        mean = np.sqrt(a_prev) * c + covariance / variance_now * (x - np.sqrt(a_now) * c)
        sd = np.sqrt(variance_prev - covariance**2 / variance_now)
        got_mean, got_sd = action_chunk.ddpm_posterior(c, x, a_now, a_prev)
        assert np.allclose(got_mean, mean) and np.isclose(got_sd, sd)


def test_both_samplers_reach_the_true_chunk_and_only_diffusion_takes_a_detour():
    clean = action_chunk.demo_chunk()
    rng = np.random.default_rng(26)
    start = rng.standard_normal(clean.shape)
    ddpm = action_chunk.ddpm_sample(clean, start, rng, steps=50)
    flow = action_chunk.flow_sample(clean, start, steps=10)
    assert ddpm.shape == (51, 50, 2) and flow.shape == (11, 50, 2)
    assert np.abs(ddpm[-1] - clean).max() < 1e-12 and np.abs(flow[-1] - clean).max() < 1e-12
    assert np.abs(action_chunk.flow_sample(clean, start, steps=1)[-1] - clean).max() < 1e-12  # one answer: one step
    assert np.allclose(action_chunk.detour(flow), 1.0)
    assert action_chunk.detour(ddpm).mean() > 5.0


def test_the_cache_of_the_observation_is_exact_with_the_block_mask_only():
    rng = np.random.default_rng(27)
    layers = kv_cache.init_layers(rng, dim=12, layers=3)
    blocks = [0] * 5 + [1] + [2] * 4
    observation, action_a, action_b = rng.standard_normal((6, 12)), rng.standard_normal((4, 12)), rng.standard_normal((4, 12))
    mask = kv_cache.block_mask(blocks)
    assert mask[9, 0] and not mask[0, 9] and mask[5, 0] and not mask[5, 6] and mask[0, 4]
    full_a = kv_cache.forward_full(layers, np.vstack((observation, action_a)), mask)
    full_b = kv_cache.forward_full(layers, np.vstack((observation, action_b)), mask)
    assert np.array_equal(full_a[:6], full_b[:6])  # the observation does not see the actions
    for first in (5, 6):  # cache image and language only, or image, language and state
        cache = kv_cache.cache_prefix(layers, observation[:first], mask[:first, :first])
        tail = kv_cache.forward_suffix(layers, np.vstack((observation[first:], action_a)), cache, mask[first:, :])
        assert np.abs(tail - full_a[first:]).max() < 1e-12
    everything = np.ones((10, 10), dtype=bool)
    cache = kv_cache.cache_prefix(layers, observation, everything[:6, :6])
    wrong = kv_cache.forward_suffix(layers, action_a, cache, everything[6:, :])
    assert np.abs(wrong - kv_cache.forward_full(layers, np.vstack((observation, action_a)), everything)[6:]).max() > 1e-3


def test_attention_pair_count():
    again, cached = kv_cache.attention_pairs(prefix=6, suffix=4, steps=10)
    assert again == 10 * 10 * 10 and cached == 6 * 6 + 10 * 4 * 10


# ------------------------------------------------------------------ the result file

def test_the_result_file_agrees_with_the_code(data):
    """Each number of the README comes from this file. Two cheap experiments must reproduce it."""
    import json

    if not experiments.RESULTS.exists():
        pytest.skip("run python -m fundamentals.flow_matching.experiments first")
    saved = json.loads(experiments.RESULTS.read_text())
    assert saved["e7_time_density"] == experiments._rounded(experiments.e7_time_density())
    assert saved["e8_kv_cache"] == experiments._rounded(experiments.e8_kv_cache())
    assert saved["e6_action_chunk"] == experiments._rounded(experiments.e6_action_chunk()[0])
    assert saved["e2_step_count"]["one_step_max_distance_to_data_mean"] < 1e-12
