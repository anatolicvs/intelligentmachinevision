# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "wigglystuff==0.6.2",
#     "numpy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math

    import numpy as np


@app.function
def gaussian_pdf(x, mu, var):
    """Density of N(mu, var) at x (x can be an array)."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * (x - mu) ** 2 / var) / math.sqrt(2.0 * math.pi * var)


@app.function
def beacon_range(x, b):
    """Range y = f(x) = sqrt(x^2 + b^2) from position x on a corridor to a beacon b meters beside x = 0."""
    x = np.asarray(x, dtype=float)
    return np.sqrt(x * x + b * b)


@app.function
def beacon_slope(x, b):
    """f'(x) = x / sqrt(x^2 + b^2): the 1x1 Jacobian of the range. Sheet 07 calls it H_t."""
    return x / math.sqrt(x * x + b * b)


@app.function
def beacon_curvature(x, b):
    """f''(x) = b^2 / (x^2 + b^2)^(3/2). It is positive: the range bends up on both sides of each tangent."""
    return b * b / (x * x + b * b) ** 1.5


@app.function
def second_order_gap(mu, sigma, b):
    """The term that the tangent drops: f''(mu) sigma^2 / 2. Second-order Taylor: E[f(x)] ~ f(mu) + f''(mu) sigma^2 / 2."""
    return 0.5 * beacon_curvature(mu, b) * sigma * sigma


@app.function
def ekf_range(mu, sigma, b):
    """EKF moments of y = f(x) for x ~ N(mu, sigma^2): mean f(mu) and standard deviation |f'(mu)| sigma."""
    return float(beacon_range(mu, b)), abs(beacon_slope(mu, b)) * sigma


@app.function
def ekf_gain_1d(var, h, r):
    """Kalman gain of one scalar reading: K = var h / (h^2 var + r) (deck 11-ekf p18, line 4; sheet 07 kalman_correct)."""
    return var * h / (h * h * var + r)


@app.function
def range_moments(mu, sigma, b, n=4001):
    """Exact mean and standard deviation of y = f(x) for x ~ N(mu, sigma^2): trapezoid rule on mu +- 8 sigma."""
    t = np.linspace(-8.0, 8.0, n)
    w = gaussian_pdf(t, 0.0, 1.0)
    y = beacon_range(mu + sigma * t, b)
    mean = float(np.trapezoid(y * w, t))
    var = float(np.trapezoid((y - mean) ** 2 * w, t))
    return mean, math.sqrt(max(var, 0.0))


@app.function
def sample_ranges(mu, sigma, b, n, seed):
    """Monte Carlo: the ranges f(x) of n positions x ~ N(mu, sigma^2). Seeded."""
    rng = np.random.default_rng(seed)
    return beacon_range(rng.normal(mu, sigma, n), b)


@app.function
def drive(pose, d):
    """Odometry motion g of sheet 07 with no turns: drive d meters along the heading. pose: (..., 3) = (x, y, theta)."""
    pose = np.asarray(pose, dtype=float)
    x, y, th = pose[..., 0], pose[..., 1], pose[..., 2]
    return np.stack([x + d * np.cos(th), y + d * np.sin(th), th], axis=-1)


@app.function
def drive_jacobian(mu, d):
    """G = dg / d(x, y, theta) at the mean (sheet 07, Ex 2 (a), with rot1 = 0)."""
    th = float(mu[2])
    return np.array([[1.0, 0.0, -d * math.sin(th)], [0.0, 1.0, d * math.cos(th)], [0.0, 0.0, 1.0]])


@app.function
def ekf_drive(mu, cov, d):
    """EKF prediction without motion noise: mu_y = g(mu) and Sigma_y = G Sigma G^T."""
    G = drive_jacobian(mu, d)
    return drive(mu, d), G @ np.asarray(cov, dtype=float) @ G.T


@app.function
def drive_moments(mu, cov, d):
    """Exact mean and covariance of g(x) for x ~ N(mu, cov) when the heading is independent of the position.

    For theta ~ N(m, s^2): E[cos theta] = exp(-s^2/2) cos m and E[cos^2 theta] = (1 + exp(-2 s^2) cos 2m) / 2
    (characteristic function). Stein's lemma E[(theta - m) h(theta)] = s^2 E[h'(theta)] gives the heading column.
    """
    cov = np.asarray(cov, dtype=float)
    if np.any(np.abs(cov[:2, 2]) > 0.0):
        raise ValueError("drive_moments needs a heading that is independent of the position")
    m, s2 = float(mu[2]), float(cov[2, 2])
    c1, c2 = math.exp(-0.5 * s2), math.exp(-2.0 * s2)
    ec, es = c1 * math.cos(m), c1 * math.sin(m)
    ecc = 0.5 * (1.0 + c2 * math.cos(2.0 * m))
    ess = 0.5 * (1.0 - c2 * math.cos(2.0 * m))
    esc = 0.5 * c2 * math.sin(2.0 * m)
    mean = np.array([float(mu[0]) + d * ec, float(mu[1]) + d * es, m])
    out = np.zeros((3, 3))
    out[:2, :2] = cov[:2, :2] + d * d * np.array([[ecc - ec * ec, esc - es * ec], [esc - es * ec, ess - es * es]])
    out[0, 2] = out[2, 0] = -d * s2 * es
    out[1, 2] = out[2, 1] = d * s2 * ec
    out[2, 2] = s2
    return mean, out


@app.function
def sample_drive(mu, cov, d, n, seed):
    """Monte Carlo: n poses x = mu + L z with L L^T = cov, each moved by g. Seeded; a larger n extends the same stream."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(np.asarray(cov, dtype=float))
    return drive(np.asarray(mu, dtype=float) + rng.standard_normal((n, 3)) @ L.T, d)


@app.function
def sample_moments(points):
    """Sample mean and sample covariance (divisor n - 1) of the rows of points."""
    points = np.asarray(points, dtype=float)
    return points.mean(axis=0), np.cov(points.T)


@app.function
def mean_nees(m, P, mu, cov):
    """Mean NEES of an estimate N(m, P) when the truth has mean mu and covariance cov.

    E[(y - m)^T P^-1 (y - m)] = tr(P^-1 cov) + (mu - m)^T P^-1 (mu - m). It equals the dimension k for m = mu, P = cov.
    """
    P = np.asarray(P, dtype=float)
    e = np.asarray(mu, dtype=float) - np.asarray(m, dtype=float)
    return float(np.trace(np.linalg.solve(P, np.asarray(cov, dtype=float))) + e @ np.linalg.solve(P, e))


@app.function
def ellipse_points(center, cov, p=0.95, k=73):
    """k points of the ellipse that holds probability p of N(center, cov) in 2D.

    On the ellipse (z - c)^T cov^-1 (z - c) = -2 ln(1 - p): the p-quantile of chi-square with 2 degrees of freedom.
    """
    vals, vecs = np.linalg.eigh(np.asarray(cov, dtype=float))
    radius = np.sqrt(-2.0 * math.log(1.0 - p) * np.clip(vals, 0.0, None))
    t = np.linspace(0.0, 2.0 * math.pi, k)
    circle = np.stack([np.cos(t), np.sin(t)])
    return (np.asarray(center, dtype=float)[:, None] + vecs @ (radius[:, None] * circle)).T


@app.function
def sigma_points(mu, cov, lam):
    """The 2n + 1 sigma points mu, mu +- (sqrt((n + lam) Sigma))_i and their weights (Julier and Uhlmann 1997).

    Column i of the Cholesky factor L of (n + lam) Sigma is (sqrt((n + lam) Sigma))_i.
    Weights: w_0 = lam / (n + lam) and w_i = 1 / (2 (n + lam)). They sum to 1. Needs n + lam > 0.
    """
    mu = np.asarray(mu, dtype=float)
    n = mu.size
    L = np.linalg.cholesky((n + lam) * np.asarray(cov, dtype=float))
    points = np.vstack([mu, mu + L.T, mu - L.T])
    weights = np.full(2 * n + 1, 1.0 / (2.0 * (n + lam)))
    weights[0] = lam / (n + lam)
    return points, weights


@app.function
def unscented_transform(f, mu, cov, lam):
    """Push the sigma points through f. Returns (mean, covariance, sigma points, their images, weights)."""
    points, weights = sigma_points(mu, cov, lam)
    images = np.asarray(f(points), dtype=float)
    mean = weights @ images
    diff = images - mean
    return mean, (weights[:, None] * diff).T @ diff, points, images, weights


@app.function
def unscented_drive(mu, cov, d, lam):
    """The unscented transform of the drive g. Returns (mean, covariance, images of the sigma points, weights)."""
    mean, cov_y, _, images, weights = unscented_transform(lambda p: drive(p, d), mu, cov, lam)
    return mean, cov_y, images, weights


@app.function
def ut_gap_curve(mu, cov, d, lams):
    """For each lambda in lams: the distance between the UT mean and the exact mean of the drive (x and y)."""
    exact = drive_moments(mu, cov, d)[0][:2]
    return np.array([float(np.linalg.norm(unscented_drive(mu, cov, d, lam)[0][:2] - exact)) for lam in lams])


@app.function
def mc_mean_error(cov, n):
    """Root mean square distance between the mean of n independent samples and the true mean: sqrt(tr(cov) / n)."""
    return math.sqrt(float(np.trace(np.asarray(cov, dtype=float))) / n)


@app.function
def samples_for_error(cov, error):
    """The smallest n with mc_mean_error(cov, n) <= error: n = ceil(tr(cov) / error^2)."""
    return math.ceil(float(np.trace(np.asarray(cov, dtype=float))) / max(error, 1e-150) ** 2)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does the EKF push a Gaussian through a nonlinear function f?",
         "It replaces f by its tangent at the mean: f(x) ~ f(mu) + G (x - mu). So mu_y ~ f(mu) and Sigma_y ~ G Sigma G^T."),
        ("Why does the EKF mean miss the true mean, and by about how much in 1D?",
         "It drops the curvature. E[f(x)] ~ f(mu) + f''(mu) sigma^2 / 2, so the gap grows like sigma^2."),
        ("A robot with a large heading spread drives straight ahead. Where is the true mean of its position?",
         "Behind the EKF mean, inside the bend. The EKF mean g(mu) lies on the circle of radius d around the start."),
        ("Which points does the unscented transform use in n dimensions, with which weights?",
         "2n + 1 sigma points: mu and mu +- the columns of sqrt((n + lambda) Sigma). Weights lambda/(n + lambda) and 1/(2(n + lambda))."),
        ("Why is n + lambda = 3 a good choice for a Gaussian?",
         "Along each axis the sigma points then match the fourth moment 3 sigma^4 of a Gaussian. For the drive the error of the mean then starts at sigma^6."),
        ("How fast does Monte Carlo converge, and why is it still the reference?",
         "Its error shrinks like 1/sqrt(N). It needs no Jacobian and no Gaussian shape, so many samples give the truth."),
    ]


@app.function
def test_range_slope_and_curvature_match_finite_differences():
    # Central differences: errors of about h^2 times a higher derivative plus round-off; the tolerances are wide.
    h = 1e-4
    for x, b in [(0.7, 1.0), (-2.0, 0.3), (0.0, 0.5), (3.0, 2.0)]:
        up, mid, down = float(beacon_range(x + h, b)), float(beacon_range(x, b)), float(beacon_range(x - h, b))
        assert abs(beacon_slope(x, b) - (up - down) / (2.0 * h)) < 1e-7
        assert abs(beacon_curvature(x, b) - (up - 2.0 * mid + down) / (h * h)) < 1e-4 * max(1.0, beacon_curvature(x, b))


@app.function
def test_range_moments_match_the_second_moment_and_monte_carlo():
    # E[f(x)^2] = E[x^2] + b^2 = mu^2 + sigma^2 + b^2 exactly: an independent check of the grid integral.
    for mu, sigma, b in [(0.6, 0.5, 0.5), (0.0, 1.2, 0.1), (-2.0, 0.3, 2.0)]:
        mean, std = range_moments(mu, sigma, b)
        assert abs(std ** 2 + mean ** 2 - (mu ** 2 + sigma ** 2 + b ** 2)) < 1e-9
    # Monte Carlo mean of 200,000 ranges against the grid. The tolerance is 6 standard errors std / sqrt(n),
    # so a correct grid fails with a probability of about 2e-9.
    mean, std = range_moments(0.6, 0.5, 0.5)
    ys = sample_ranges(0.6, 0.5, 0.5, 200_000, seed=5)
    assert abs(float(ys.mean()) - mean) < 6.0 * std / math.sqrt(ys.size)


@app.function
def test_mean_gap_is_half_the_curvature_times_the_variance():
    # Taylor: E[f(x)] - f(mu) = f''(mu) sigma^2 / 2 + O(sigma^4). The ratio tends to 1 as sigma shrinks.
    mu, b = 0.7, 1.0
    for sigma, tol in [(0.1, 1e-2), (0.03, 1e-3), (0.01, 1e-4)]:
        gap = range_moments(mu, sigma, b)[0] - ekf_range(mu, sigma, b)[0]
        assert abs(gap / second_order_gap(mu, sigma, b) - 1.0) < tol


@app.function
def test_ekf_gain_matches_the_information_form():
    # Information form: 1/P = 1/var + h^2/r and K = P h / r. A second route to the same gain; h = 0 gives K = 0.
    for var, h, r in [(2.0, 0.7, 0.5), (0.25, 0.0, 0.5), (9.0, -1.3, 0.01)]:
        p = 1.0 / (1.0 / var + h * h / r)
        assert abs(ekf_gain_1d(var, h, r) - p * h / r) < 1e-12


@app.function
def test_the_ekf_range_is_always_too_short():
    # f is convex (f'' > 0), so Jensen's inequality gives E[f(x)] > f(mu) for every belief.
    for mu in (-2.0, -0.4, 0.0, 0.3, 1.5):
        for sigma in (0.05, 0.5, 1.5):
            for b in (0.1, 1.0, 3.0):
                assert range_moments(mu, sigma, b)[0] > ekf_range(mu, sigma, b)[0]


@app.function
def test_drive_jacobian_matches_finite_differences():
    # Central differences have an error of about h^2 = 1e-12 times the third derivative: 1e-7 is a wide margin.
    h = 1e-6
    for mu, d in [(np.array([0.0, 0.0, 0.0]), 1.0), (np.array([1.0, -2.0, 2.5]), 0.4), (np.array([0.3, 0.1, -1.2]), 2.0)]:
        numeric = np.column_stack([(drive(mu + h * e, d) - drive(mu - h * e, d)) / (2.0 * h) for e in np.eye(3)])
        assert np.allclose(drive_jacobian(mu, d), numeric, atol=1e-7)


@app.function
def test_drive_moments_match_a_grid_integral():
    # Independent of the closed form: integrate cos, sin and their products on a fine grid of the heading.
    mu, cov, d = np.array([0.3, -0.2, 0.7]), np.diag([0.01, 0.02, 0.64]), 1.3
    mean, out = drive_moments(mu, cov, d)
    th = np.linspace(0.7 - 8.0, 0.7 + 8.0, 40_001)
    w = gaussian_pdf(th, 0.7, 0.64)

    def expect(values):
        return float(np.trapezoid(values * w, th))

    ec, es = expect(np.cos(th)), expect(np.sin(th))
    grid_mean = np.array([0.3 + d * ec, -0.2 + d * es, 0.7])
    grid_cov = np.array([
        [0.01 + d * d * (expect(np.cos(th) ** 2) - ec * ec), d * d * (expect(np.sin(th) * np.cos(th)) - es * ec),
         d * expect((th - 0.7) * np.cos(th))],
        [0.0, 0.02 + d * d * (expect(np.sin(th) ** 2) - es * es), d * expect((th - 0.7) * np.sin(th))],
        [0.0, 0.0, expect((th - 0.7) ** 2)],
    ])
    grid_cov = np.triu(grid_cov) + np.triu(grid_cov, 1).T
    assert np.allclose(mean, grid_mean, atol=1e-10) and np.allclose(out, grid_cov, atol=1e-9)


@app.function
def test_drive_moments_match_monte_carlo():
    # 400,000 moved samples, x and y noise included. Each mean has a standard error below 1.3e-3 and each
    # covariance entry one below 2e-3 (sqrt((S_ii S_jj + S_ij^2) / n)). The tolerances 0.008 and 0.012 are
    # more than 6 of these, so a correct closed form fails with a probability below 1e-8.
    mu, cov, d = np.array([0.3, -0.2, 0.7]), np.diag([0.01, 0.01, 0.64]), 1.3
    mean, out = drive_moments(mu, cov, d)
    sample_mean, sample_cov = sample_moments(sample_drive(mu, cov, d, 400_000, seed=1))
    assert np.allclose(sample_mean, mean, atol=0.008) and np.allclose(sample_cov, out, atol=0.012)


@app.function
def test_ekf_drive_is_the_tangent_model_and_exact_for_small_noise():
    # G Sigma G^T with a finite-difference G: a second route to the same matrix.
    mu, cov, d, h = np.array([0.0, 0.0, 0.4]), np.diag([0.04, 0.09, 0.25]), 1.5, 1e-6
    numeric = np.column_stack([(drive(mu + h * e, d) - drive(mu - h * e, d)) / (2.0 * h) for e in np.eye(3)])
    mean, out = ekf_drive(mu, cov, d)
    assert np.allclose(mean, drive(mu, d)) and np.allclose(out, numeric @ cov @ numeric.T, atol=1e-8)
    # With a heading spread of 0.01 rad the EKF moments agree with the exact ones to 1e-4 (relative).
    small = np.diag([0.04, 0.09, 1e-4])
    exact_mean, exact_cov = drive_moments(mu, small, d)
    ekf_mean, ekf_cov = ekf_drive(mu, small, d)
    assert np.allclose(ekf_mean, exact_mean, atol=1e-4) and np.allclose(ekf_cov, exact_cov, rtol=1e-3, atol=1e-6)


@app.function
def test_mean_nees_formula_matches_monte_carlo():
    # Monte Carlo average of (y - m)^T P^-1 (y - m) over 400,000 moved samples against the formula with the exact
    # moments. The per-sample NEES has a standard deviation below 12 here, so the standard error is below 0.02.
    # The tolerance 0.15 is more than 7 standard errors: a correct formula fails with a probability below 1e-12.
    mu, cov, d = np.zeros(3), np.diag([0.01, 0.01, 0.16]), 1.0
    m, P = ekf_drive(mu, cov, d)
    exact_mean, exact_cov = drive_moments(mu, cov, d)
    y = sample_drive(mu, cov, d, 400_000, seed=4)[:, :2] - m[:2]
    nees = np.einsum("ij,ij->i", y @ np.linalg.inv(P[:2, :2]), y)
    assert abs(float(nees.mean()) - mean_nees(m[:2], P[:2, :2], exact_mean[:2], exact_cov[:2, :2])) < 0.15
    assert abs(mean_nees(exact_mean[:2], exact_cov[:2, :2], exact_mean[:2], exact_cov[:2, :2]) - 2.0) < 1e-12


@app.function
def test_ellipse_holds_the_stated_probability():
    # The points lie on the chi-square quantile. 200,000 Gaussian samples fall inside with frequency p:
    # binomial standard error 4.9e-4, tolerance 3e-3 (6 standard errors), false failure about 2e-9.
    center, cov = np.array([0.5, -1.0]), np.array([[0.3, 0.12], [0.12, 0.1]])
    edge = ellipse_points(center, cov, p=0.95) - center
    q = np.einsum("ij,ij->i", edge @ np.linalg.inv(cov), edge)
    assert np.allclose(q, -2.0 * math.log(0.05), atol=1e-9)
    z = np.random.default_rng(2).multivariate_normal(center, cov, size=200_000) - center
    inside = np.einsum("ij,ij->i", z @ np.linalg.inv(cov), z) <= -2.0 * math.log(0.05)
    assert abs(float(inside.mean()) - 0.95) < 3e-3


@app.function
def test_sigma_points_keep_the_mean_and_the_covariance():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 5):
        a = rng.normal(size=(n, n))
        cov, mu = a @ a.T + 0.1 * np.eye(n), rng.normal(size=n)
        for lam in (-0.5, 0.0, 2.0, 7.0):
            points, weights = sigma_points(mu, cov, lam)
            diff = points - mu
            assert len(weights) == 2 * n + 1 and abs(float(weights.sum()) - 1.0) < 1e-12
            assert np.allclose(weights @ points, mu, atol=1e-12)
            assert np.allclose((weights[:, None] * diff).T @ diff, cov, atol=1e-10)


@app.function
def test_unscented_transform_is_exact_for_a_linear_map():
    # A linear map sends N(mu, Sigma) to N(A mu + c, A Sigma A^T) exactly (textbook), for every lambda.
    rng = np.random.default_rng(1)
    a, c = rng.normal(size=(2, 3)), np.array([0.5, -1.0])
    cov, mu = np.diag([0.2, 0.5, 0.1]), np.array([1.0, 2.0, -0.3])
    for lam in (-1.0, 0.0, 3.0):
        mean, cov_y, *_ = unscented_transform(lambda p: p @ a.T + c, mu, cov, lam)
        assert np.allclose(mean, a @ mu + c, atol=1e-12) and np.allclose(cov_y, a @ cov @ a.T, atol=1e-12)


@app.function
def test_n_plus_lambda_3_matches_the_fourth_moment():
    # Along one axis the sigma points give E[(x - mu)^4] = (n + lambda) sigma^4. A grid integral gives 3 sigma^4.
    sigma = 0.7
    t = np.linspace(-12.0 * sigma, 12.0 * sigma, 20_001)
    fourth = float(np.trapezoid(t ** 4 * gaussian_pdf(t, 0.0, sigma ** 2), t))
    for lam, matches in [(2.0, True), (4.0, False), (0.5, False)]:
        points, weights = sigma_points(np.zeros(1), np.array([[sigma ** 2]]), lam)
        assert (abs(float(weights @ points[:, 0] ** 4) - fourth) < 1e-9) == matches


@app.function
def test_unscented_mean_error_is_sixth_order_and_the_ekf_error_second_order():
    # n + lambda = 3: the UT gap of the drive is d sigma^6 / 120 + O(sigma^8), the EKF gap d sigma^2 / 2 + O(sigma^4).
    # Halving sigma divides the UT gap by about 2^6 = 64 and the EKF gap by about 2^2 = 4.
    d, mu = 1.0, np.zeros(3)

    def gaps(s):
        cov = np.diag([0.01, 0.01, s * s])
        exact = drive_moments(mu, cov, d)[0][:2]
        ut = unscented_drive(mu, cov, d, 0.0)[0][:2]
        return float(np.linalg.norm(ut - exact)), float(np.linalg.norm(ekf_drive(mu, cov, d)[0][:2] - exact))

    (ut_1, ekf_1), (ut_2, ekf_2) = gaps(0.2), gaps(0.1)
    assert 55.0 < ut_1 / ut_2 < 70.0 and 3.8 < ekf_1 / ekf_2 < 4.2
    assert abs(ut_2 / (d * 0.1 ** 6 / 120.0) - 1.0) < 0.01


@app.function
def test_ut_gap_curve_is_smallest_at_n_plus_lambda_3():
    # For a small heading spread the fourth-order term dominates. It vanishes at n + lambda = 3, so at lambda = 0.
    lams = np.linspace(-2.0, 10.0, 121)
    gaps = ut_gap_curve(np.zeros(3), np.diag([0.0025, 0.0025, 0.01]), 1.0, lams)
    assert abs(float(lams[int(np.argmin(gaps))])) < 0.05


@app.function
def test_monte_carlo_mean_error_is_the_standard_error():
    # 4,000 runs of N = 50 samples. The mean squared error has a relative standard error below
    # sqrt(2 / 4000) = 2.2 %; the tolerance 15 % is more than 6 of them (false failure below 1e-9).
    mu, cov, d, n, runs = np.zeros(3), np.diag([0.0025, 0.0025, 0.36]), 1.0, 50, 4000
    exact_mean, exact_cov = drive_moments(mu, cov, d)
    means = sample_drive(mu, cov, d, n * runs, seed=6)[:, :2].reshape(runs, n, 2).mean(axis=1)
    rms = math.sqrt(float(np.mean(np.sum((means - exact_mean[:2]) ** 2, axis=1))))
    assert abs(rms / mc_mean_error(exact_cov[:2, :2], n) - 1.0) < 0.15
    # samples_for_error inverts mc_mean_error: n samples reach the error, n - 1 samples do not.
    for error in (0.1, 0.0102, 3.6e-4):
        k = samples_for_error(exact_cov[:2, :2], error)
        assert mc_mean_error(exact_cov[:2, :2], k) <= error < mc_mean_error(exact_cov[:2, :2], k - 1)


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    NEUTRAL = {"light": "#444444", "dark": "#cccccc"}
    return DATA, MODEL, NEUTRAL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # EKF linearization against Monte Carlo and the unscented transform

    A robot keeps its belief as one Gaussian, but its motion and its range sensor are nonlinear.
    The EKF pushes the belief through the tangent at the mean. Monte Carlo pushes thousands of random samples.
    The unscented transform pushes a few chosen points. This notebook puts the three side by side.

    | Where this idea lives in the repository | File |
    |---|---|
    | EKF lesson, Freiburg sheet 07 | [`mobile_robotics/sheet07_ekf/`](../../mobile_robotics/sheet07_ekf/README.md) |
    | `prediction_step` with $G\Sigma G^\top$, `range_jacobian` with $H_t$ | [`mobile_robotics/sheet07_ekf/solution.py`](../../mobile_robotics/sheet07_ekf/solution.py) |
    | Monte Carlo check of the prediction | [`mobile_robotics/sheet07_ekf/tests/test_sheet07.py`](../../mobile_robotics/sheet07_ekf/tests/test_sheet07.py) |
    | EKF against UKF, `compute_sigma_points` | [`pora_solutions/ch12/ekf_ukf_range_bearing.ipynb`](../../pora_solutions/ch12/ekf_ukf_range_bearing.ipynb) |

    Notation: $f$ and $g$ are nonlinear functions. $G$ is their Jacobian at the mean, and $n$ is the size of the state.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One reading: the tangent at the mean

    A robot drives along a corridor. A beacon stands $b$ meters beside the corridor, at $x = 0$.
    The robot believes its position is $x \sim \mathcal{N}(\mu, \sigma^2)$. Its sensor reads the range $y = f(x) = \sqrt{x^2 + b^2}$.
    The EKF replaces $f$ by its tangent at $\mu$: $f(x) \approx f(\mu) + f'(\mu)\,(x - \mu)$.
    A line maps a Gaussian to a Gaussian, so $\mu_y \approx f(\mu)$ and $\sigma_y \approx |f'(\mu)|\,\sigma$.
    Sheet 07 writes these as $\hat z = h(\bar\mu)$ and $H\bar\Sigma H^\top$ (deck `11-ekf` p9 and p18).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    reading = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x &\sim \mathcal{N}\big(\note{m}{\tangle{mu}},\ \note{s}{\tangle{sig}}^2\big),"
                r"\quad f(x) = \sqrt{x^2 + \note{bb}{\tangle{b}}^2} \\"
                r"\mu_y &\approx f(\mu), \quad \sigma_y \approx |f'(\mu)|\,\sigma"
                r"\end{aligned}"
            ),
            parameters={
                "mu": {"value": 0.6, "min_value": -3.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
                "sig": {"value": 0.5, "min_value": 0.05, "max_value": 1.5, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "b": {"value": 0.5, "min_value": 0.1, "max_value": 3.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={
                "m": "where the robot thinks it is",
                "s": "how unsure it is",
                "bb": "beacon distance from the corridor",
            },
            theme="light",
        )
    )
    return (reading,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, reading):
    _v, _v0 = reading.values, reading.committed_values
    _mu, _sig, _b = _v["mu"], _v["sig"], _v["b"]
    ekf_mean_1, ekf_std_1 = ekf_range(_mu, _sig, _b)
    true_mean_1, true_std_1 = range_moments(_mu, _sig, _b)
    curvature_term_1 = second_order_gap(_mu, _sig, _b)
    n_samples_1 = 20_000
    _ys = sample_ranges(_mu, _sig, _b, n_samples_1, seed=1)

    # Left: the range curve, its tangent at mu, and the belief mu +- 2 sigma. The view always holds the beacon at x = 0.
    _xlo, _xhi = min(-0.5, _mu - 3.0 * _sig), max(0.5, _mu + 3.0 * _sig)
    _xs = np.linspace(_xlo, _xhi, 281)
    _ytop = 1.06 * max(float(beacon_range(_xlo, _b)), float(beacon_range(_xhi, _b)))
    _curve = [{"x": float(a), "y": float(c)} for a, c in zip(_xs, beacon_range(_xs, _b))]

    def _tangent(mu, b):
        return [{"x": a, "y": float(beacon_range(mu, b)) + beacon_slope(mu, b) * (a - mu)} for a in (_xlo, _xhi)]

    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginRight: 12,
            x: { domain: [xlo, xhi], label: "robot position x [m]" },
            y: { domain: [0, ytop], label: "range f(x) [m]", grid: true },
            marks: [
                Plot.rect(band, { x1: "lo", x2: "hi", y1: "y1", y2: "y2", fill: "#b45b1b", fillOpacity: 0.13, clip: true }),
                Plot.ruleY([b], { stroke: "#6f5cbd", strokeDasharray: "2,3" }),
                Plot.line(curve, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(tangent, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot(means, { x: "x", y: "y", fill: "c", stroke: "white", r: 4 }),
            ],
            color: { type: "identity" },
        })
        """,
        variables={
            "curve": _curve,
            "tangent": _tangent(_mu, _b),
            "before": _tangent(_v0["mu"], _v0["b"]),
            "band": [{"lo": _mu - 2 * _sig, "hi": _mu + 2 * _sig, "y1": 0.0, "y2": _ytop}],
            "b": _b,
            "xlo": _xlo,
            "xhi": _xhi,
            "ytop": _ytop,
            "means": [{"x": _mu, "y": ekf_mean_1, "c": "#246bce"}, {"x": _mu, "y": true_mean_1, "c": "#222222"}],
        },
        width=450,
        height=300,
    )

    # Right: the histogram of the Monte Carlo ranges, the exact mean +- 2 std and the EKF mean +- 2 std.
    _lo = _b - 0.02 * (1.0 + _b)
    _hi = max(float(np.quantile(_ys, 0.995)), ekf_mean_1 + 3.0 * ekf_std_1, true_mean_1 + 3.0 * true_std_1)
    _counts, _edges = np.histogram(_ys, bins=48, range=(_lo, _hi))
    _dens = _counts / (n_samples_1 * (_edges[1] - _edges[0]))
    _hmax = float(_dens.max())
    _bins = [{"x0": float(a), "x1": float(c), "density": float(h)} for a, c, h in zip(_edges[:-1], _edges[1:], _dens)]
    _gx = np.linspace(_lo, _hi, 241)
    _ekf_line = []
    if ekf_std_1 > 1e-3 * (_hi - _lo):
        _ekf_line = [{"x": float(a), "y": float(c)} for a, c in zip(_gx, gaussian_pdf(_gx, ekf_mean_1, ekf_std_1 ** 2))]
    _bars = [
        {"m": true_mean_1, "lo": true_mean_1 - 2 * true_std_1, "hi": true_mean_1 + 2 * true_std_1,
         "y": 1.14 * _hmax, "c": "#222222", "label": "true"},
        {"m": ekf_mean_1, "lo": ekf_mean_1 - 2 * ekf_std_1, "hi": ekf_mean_1 + 2 * ekf_std_1,
         "y": 1.28 * _hmax, "c": "#246bce", "label": "EKF"},
    ]
    histogram_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginRight: 12,
            x: { domain: xdom, label: "range y [m]" },
            y: { domain: [0, ytop], label: "density", grid: true },
            marks: [
                Plot.ruleY([0]),
                Plot.rectY(bins, { x1: "x0", x2: "x1", y: "density", fill: "#147a68", fillOpacity: 0.4 }),
                Plot.line(ekf, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.ruleY(bars, { y: "y", x1: "lo", x2: "hi", stroke: "c", strokeWidth: 3 }),
                Plot.dot(bars, { x: "m", y: "y", fill: "c", r: 4.5 }),
                Plot.text(bars, { x: "hi", y: "y", text: "label", fill: "c", dx: 6, textAnchor: "start", fontSize: 12 }),
            ],
            color: { type: "identity" },
        })
        """,
        variables={
            "bins": _bins,
            "ekf": _ekf_line,
            "bars": _bars,
            "xdom": [_lo, _lo + 1.18 * (_hi - _lo)],
            "ytop": 1.4 * _hmax,
        },
        width=450,
        height=300,
    )
    mo.vstack(
        [
            reading,
            mo.hstack([curve_plot, histogram_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the range $f(x)$ (black), its tangent at $\mu$ (blue) and the belief $\mu \pm 2\sigma$ (orange band).
                The purple dotted line is the shortest range $b$. The dashed gray line is the tangent before your last drag.
                The blue dot is the EKF prediction $f(\mu) = {ekf_mean_1:.3f}$ m. The black dot is the true mean ${true_mean_1:.3f}$ m.
                Right: {n_samples_1:,} Monte Carlo ranges (teal), the true mean $\pm 2$ std (black) and the EKF mean $\pm 2$ std (blue).
                The blue curve is the Gaussian that the EKF believes in.
                """
            ),
        ],
        gap=0.6,
    )
    return curvature_term_1, ekf_mean_1, ekf_std_1, true_mean_1, true_std_1


@app.cell(hide_code=True)
def _(curvature_term_1, ekf_mean_1, ekf_std_1, mo, true_mean_1, true_std_1):
    mo.md(rf"""
    **Analogy.** Stand next to a lamp post. One step left or one step right: the distance grows either way.
    The tangent at your feet is flat, so it predicts no change at all.

    **Do.** Predict first, then drag to check:

    1. Drag $\mu$ to 0, beside the beacon. What spread does the EKF give the range?
    2. Set $\sigma$ to 0.2, then halve it to 0.1. Does the gap below halve, or shrink to a quarter?
    3. Keep $\mu = 0$ and drag $b$ from 3 down to 0.1. When does the EKF mean miss most?

    **Observe.** The EKF predicts ${ekf_mean_1:.3f}$ m, and the true mean is ${true_mean_1:.3f}$ m.
    So the EKF misses by ${true_mean_1 - ekf_mean_1:.4f}$ m.
    For a small $\sigma$ the curvature term $\tfrac12 f''(\mu)\,\sigma^2 = {curvature_term_1:.4f}$ m predicts this gap.
    The EKF spread is ${ekf_std_1:.3f}$ m, and the true spread is ${true_std_1:.3f}$ m.
    The curve bends up on both sides of every tangent. So the EKF range is always too short here.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. One move: the banana and $G\Sigma G^\top$

    Now the robot starts at the origin and faces along $x$. Its pose $(x, y, \theta)$ has the covariance
    $\Sigma = \operatorname{diag}(\sigma_{xy}^2, \sigma_{xy}^2, \sigma_\theta^2)$.
    It drives $d$ meters: $g(x, y, \theta) = (x + d\cos\theta,\ y + d\sin\theta,\ \theta)$.
    This is the odometry model of sheet 07 without turns. Its Jacobian at the mean is

    $$G = \begin{pmatrix} 1 & 0 & -d\sin\mu_\theta \\ 0 & 1 & d\cos\mu_\theta \\ 0 & 0 & 1 \end{pmatrix}.$$

    The EKF predicts $\mu_y \approx g(\mu)$ and $\Sigma_y \approx G\Sigma G^\top$ (deck `11-ekf` p18, sheet 07 Ex 2).
    At $\mu_\theta = 0$ the heading column of $G$ is $(0, d, 1)$.
    So the EKF moves a heading error only sideways, along $y$. The formula shows the $x, y$ block of $\Sigma_y$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    motion = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\mu_y &\approx g(\mu) = \big(\note{dd}{\tangle{d}},\ 0,\ 0\big) \\"
                r"\Sigma_y &\approx G\,\Sigma\,G^\top \\"
                r"\big[\Sigma_y\big]_{xy} &\approx \begin{pmatrix} \tangle{sxy}^2 & 0 \\"
                r" 0 & \note{sx}{\tangle{sxy}}^2 + \tangle{d}^2 \cdot \note{st}{\tangle{sth}}^2 \end{pmatrix}"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 1.0, "min_value": 0.2, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "sxy": {"value": 0.05, "min_value": 0.01, "max_value": 0.5, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "sth": {"value": 0.6, "min_value": 0.02, "max_value": 1.5, "step": 0.02, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "dd": "drive length in meters",
                "sx": "start position spread",
                "st": "heading spread in radians",
            },
            theme="light",
        )
    )
    return (motion,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, motion):
    _v, _v0 = motion.values, motion.committed_values
    _mu = np.zeros(3)

    def _pose_cov(v):
        return np.diag([v["sxy"] ** 2, v["sxy"] ** 2, v["sth"] ** 2])

    ekf_mean_2, ekf_cov_2 = ekf_drive(_mu, _pose_cov(_v), _v["d"])
    true_mean_2, true_cov_2 = drive_moments(_mu, _pose_cov(_v), _v["d"])
    nees_ekf_2 = mean_nees(ekf_mean_2[:2], ekf_cov_2[:2, :2], true_mean_2[:2], true_cov_2[:2, :2])
    consistent_2 = mean_nees(true_mean_2[:2], true_cov_2[:2, :2], true_mean_2[:2], true_cov_2[:2, :2])
    _p = 0.95
    _n_cloud = 1500
    _cloud = sample_drive(_mu, _pose_cov(_v), _v["d"], _n_cloud, seed=2)[:, :2]
    _before_mean, _before_cov = ekf_drive(_mu, _pose_cov(_v0), _v0["d"])

    def _ring(center, cov):
        return [{"x": float(a), "y": float(c)} for a, c in ellipse_points(center[:2], cov[:2, :2], _p)]

    # Equal scales on both axes: both spans are 2.75 d + 6 sigma_xy. The view holds the start and the whole circle.
    _pad = 3.0 * _v["sxy"]
    _t = np.linspace(-math.pi, math.pi, 181)
    banana_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginRight: 14, marginTop: 18, marginBottom: 40,
            x: { domain: xdom, label: "x' [m]", grid: true },
            y: { domain: ydom, label: "y' [m]", grid: true },
            marks: [
                Plot.line(arc, { x: "x", y: "y", stroke: "#6f5cbd", strokeDasharray: "3,4", strokeWidth: 1.2 }),
                Plot.dot(cloud, { x: "x", y: "y", fill: "#147a68", fillOpacity: 0.35, r: 1.4 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(truth, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, clip: true }),
                Plot.line(ekf, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", stroke: "#222222", r: 4 }),
                Plot.dot(means, { x: "x", y: "y", fill: "c", stroke: "white", symbol: "diamond", r: 6 }),
                Plot.dot([truemean], { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, symbol: "diamond", r: 9 }),
            ],
            color: { type: "identity" },
        })
        """,
        variables={
            "truemean": {"x": float(true_mean_2[0]), "y": float(true_mean_2[1])},
            "xdom": [-1.1 * _v["d"] - _pad, 1.65 * _v["d"] + _pad],
            "ydom": [-1.375 * _v["d"] - _pad, 1.375 * _v["d"] + _pad],
            "arc": [{"x": float(_v["d"] * math.cos(a)), "y": float(_v["d"] * math.sin(a))} for a in _t],
            "cloud": [{"x": float(a), "y": float(c)} for a, c in _cloud],
            "truth": _ring(true_mean_2, true_cov_2),
            "ekf": _ring(ekf_mean_2, ekf_cov_2),
            "before": _ring(_before_mean, _before_cov),
            "means": [{"x": float(ekf_mean_2[0]), "y": float(ekf_mean_2[1]), "c": "#246bce"}],
        },
        width=440,
        height=444,
    )
    _ekf_std, _true_std = np.sqrt(np.diag(ekf_cov_2)), np.sqrt(np.diag(true_cov_2))
    _table = mo.md(
        rf"""
        | Position after the drive | EKF | true |
        |---|---:|---:|
        | mean $x'$ [m] | {ekf_mean_2[0]:.3f} | {true_mean_2[0]:.3f} |
        | std $x'$ [m] | {_ekf_std[0]:.3f} | {_true_std[0]:.3f} |
        | std $y'$ [m] | {_ekf_std[1]:.3f} | {_true_std[1]:.3f} |
        | mean NEES | {nees_ekf_2:.2f} | {consistent_2:.0f} |
        """
    )
    mo.vstack(
        [
            motion,
            mo.hstack([banana_plot, _table], justify="start", gap=1.5),
            mo.md(
                rf"""
                Teal: {_n_cloud:,} Monte Carlo end positions. Black: the true mean (open diamond) and the {_p:.0%} ellipse of the true covariance.
                Blue: the EKF mean (diamond) and its {_p:.0%} ellipse. The open circle is the start.
                The purple dashed circle has radius $d$ around the start. The dashed gray ellipse is the EKF before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return consistent_2, ekf_cov_2, ekf_mean_2, nees_ekf_2, true_cov_2, true_mean_2


@app.cell(hide_code=True)
def _(consistent_2, ekf_cov_2, ekf_mean_2, mo, nees_ekf_2, true_cov_2, true_mean_2):
    mo.md(rf"""
    **Analogy.** Walk one meter with your eyes closed, after a shaky first turn. All your end points lie on a circle around the start.
    The EKF draws a straight band across that circle.

    **Do.** Predict first, then drag to check:

    1. Make $\sigma_\theta$ small, about 0.1 rad. Does the blue ellipse match the black one?
    2. Drag $\sigma_\theta$ to 1.2 rad. Is the true mean ahead of the EKF mean, or behind it?
    3. Raise $\sigma_{{xy}}$ to 0.4 m. Does the mean NEES of the EKF move towards ${consistent_2:.0f}$?

    **Observe.** The EKF mean sits on the circle, at $x' = {ekf_mean_2[0]:.3f}$ m. The true mean sits inside the bend, at ${true_mean_2[0]:.3f}$ m.
    Along the drive the EKF claims a spread of ${math.sqrt(ekf_cov_2[0, 0]):.3f}$ m. The true spread is ${math.sqrt(true_cov_2[0, 0]):.3f}$ m.
    The mean NEES $\mathbb{{E}}[(y - \mu_y)^\top \Sigma_y^{{-1}} (y - \mu_y)]$ measures the error in units of the claimed spread.
    The EKF scores ${nees_ekf_2:.2f}$. A consistent estimate scores ${consistent_2:.0f}$, the dimension of the position.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Sigma points: the unscented transform

    The unscented transform does not linearize. It picks $2n + 1$ sigma points:
    the mean $\mu$, and $\mu \pm$ each column of $\sqrt{(n + \lambda)\Sigma}$.
    Each point goes through the true $g$. The weighted mean and covariance of the images give the new Gaussian.
    Here $n = 3$: the pose $(x, y, \theta)$ (Thrun, Burgard and Fox, Probabilistic Robotics, section 3.4).
    Monte Carlo does the same with $N$ random samples and equal weights.
    This section reuses the drive and the spreads of section 2.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, NEUTRAL, TangleLatex, WEIGHT, mo):
    unscented = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{sigma points}\quad & \mu,\ \ \mu \pm \Big(\sqrt{(\note{nn}{3} + \note{lm}{\tangle{lam}})\,\Sigma}\,\Big)_i \\"
                r"\text{weights}\quad & w_0 = \frac{\tangle{lam}}{3 + \tangle{lam}},\quad w_i = \frac{1}{2\,(3 + \tangle{lam})} \\"
                r"\text{Monte Carlo}\quad & \log_{10} N = \note{kk}{\tangle{k}}"
                r"\end{aligned}"
            ),
            parameters={
                "lam": {"value": 2.0, "min_value": -2.0, "max_value": 10.0, "step": 0.1, "digits": 1, "color": WEIGHT},
                "k": {"value": 0.85, "min_value": 0.85, "max_value": 4.3, "step": 0.05, "digits": 2, "color": DATA},
            },
            notes={
                "nn": {"text": "state size n: x, y, heading", "color": NEUTRAL},
                "lm": "spreads the points, sets the weights",
                "kk": "log of the number of random samples",
            },
            theme="light",
        )
    )
    return (unscented,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, motion, unscented):
    _s = motion.values
    _u, _u0 = unscented.values, unscented.committed_values
    _mu = np.zeros(3)
    _cov = np.diag([_s["sxy"] ** 2, _s["sxy"] ** 2, _s["sth"] ** 2])
    _d = _s["d"]
    lam_3 = _u["lam"]
    n_mc_3 = int(round(10.0 ** _u["k"]))
    true_mean_3, true_cov_3 = drive_moments(_mu, _cov, _d)
    ekf_mean_3, ekf_cov_3 = ekf_drive(_mu, _cov, _d)
    ut_mean_3, ut_cov_3, _images, ut_weights_3 = unscented_drive(_mu, _cov, _d, lam_3)
    _mc = sample_drive(_mu, _cov, _d, n_mc_3, seed=3)
    mc_mean_3, mc_cov_3 = sample_moments(_mc)

    def _gap(mean):
        return float(np.linalg.norm(mean[:2] - true_mean_3[:2]))

    def _nees(mean, cov):
        return mean_nees(mean[:2], cov[:2, :2], true_mean_3[:2], true_cov_3[:2, :2])

    gaps_3 = {"ekf": _gap(ekf_mean_3), "ut": _gap(ut_mean_3), "mc": _gap(mc_mean_3),
              "mc_rms": mc_mean_error(true_cov_3[:2, :2], n_mc_3)}
    nees_3 = {"ekf": _nees(ekf_mean_3, ekf_cov_3), "ut": _nees(ut_mean_3, ut_cov_3), "mc": _nees(mc_mean_3, mc_cov_3),
              "true": _nees(true_mean_3, true_cov_3)}
    n_match_3 = samples_for_error(true_cov_3[:2, :2], gaps_3["ut"])
    _lams = np.linspace(-2.0, 10.0, 121)
    _curve = ut_gap_curve(_mu, _cov, _d, _lams)
    best_lam_3 = float(_lams[int(np.argmin(_curve))])
    _p = 0.95

    def _ring(center, cov):
        return [{"x": float(a), "y": float(c)} for a, c in ellipse_points(center[:2], cov[:2, :2], _p)]

    _ut_before = unscented_drive(_mu, _cov, _d, _u0["lam"])
    _wmax = float(np.max(np.abs(ut_weights_3)))
    _points = [{"x": float(a[0]), "y": float(a[1]), "r": 3.0 + 5.0 * abs(float(w)) / _wmax,
                "fill": "#a23b78" if w > 0 else "white"} for a, w in zip(_images, ut_weights_3)]
    _means = [{"x": float(m[0]), "y": float(m[1]), "c": c} for m, c in
              [(ekf_mean_3, "#246bce"), (mc_mean_3, "#147a68"), (ut_mean_3, "#a23b78")]]
    _pad = 3.0 * _s["sxy"]
    _t = np.linspace(-math.pi, math.pi, 181)
    _max_shown = 1500
    _n_shown = min(n_mc_3, _max_shown)
    _drawn = f" ({_n_shown:,} drawn)" if n_mc_3 > _max_shown else ""
    ut_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginRight: 14, marginTop: 18, marginBottom: 40,
            x: { domain: xdom, label: "x' [m]", grid: true },
            y: { domain: ydom, label: "y' [m]", grid: true },
            marks: [
                Plot.line(arc, { x: "x", y: "y", stroke: "#6f5cbd", strokeDasharray: "3,4", strokeWidth: 1.2 }),
                Plot.dot(cloud, { x: "x", y: "y", fill: "#147a68", fillOpacity: 0.45, r: dotr }),
                Plot.line(mc, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 1.5, clip: true }),
                Plot.line(truth, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, clip: true }),
                Plot.line(ekf, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1.5, strokeDasharray: "6,4", clip: true }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(ut, { x: "x", y: "y", stroke: "#a23b78", strokeWidth: 2.5, clip: true }),
                Plot.dot(points, { x: "x", y: "y", r: "r", fill: "fill", stroke: "#a23b78", strokeWidth: 1.5 }),
                Plot.dot(means, { x: "x", y: "y", fill: "c", stroke: "white", symbol: "diamond", r: 6, clip: true }),
                Plot.dot([truemean], { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, symbol: "diamond", r: 9, clip: true }),
            ],
            r: { type: "identity" },
            color: { type: "identity" },
        })
        """,
        variables={
            "xdom": [-1.1 * _d - _pad, 1.65 * _d + _pad],
            "ydom": [-1.375 * _d - _pad, 1.375 * _d + _pad],
            "arc": [{"x": float(_d * math.cos(a)), "y": float(_d * math.sin(a))} for a in _t],
            "cloud": [{"x": float(a), "y": float(c)} for a, c in _mc[:_n_shown, :2]],
            "dotr": 3.0 if n_mc_3 < 100 else 1.4,
            "mc": _ring(mc_mean_3, mc_cov_3),
            "truth": _ring(true_mean_3, true_cov_3),
            "ekf": _ring(ekf_mean_3, ekf_cov_3),
            "ut": _ring(ut_mean_3, ut_cov_3),
            "before": _ring(_ut_before[0], _ut_before[1]),
            "points": _points,
            "means": _means,
            "truemean": {"x": float(true_mean_3[0]), "y": float(true_mean_3[1])},
        },
        width=440,
        height=444,
    )
    # Log scale: the gaps span several powers of ten. Values below the floor sit at the floor.
    _top = 2.0 * max(gaps_3["ekf"], gaps_3["mc_rms"], float(_curve.max()))
    _floor = max(1e-7, 0.5 * float(_curve.min()), 1e-6 * _top)
    _ticks = [10.0 ** e for e in range(-7, 2) if _floor <= 10.0 ** e <= _top]
    gap_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 56, marginRight: 14,
            x: { domain: [-2, 10], label: "λ" },
            y: { type: "log", domain: [floor, top], ticks: yticks, tickFormat: "~g", label: "gap of the mean [m], log scale", grid: true },
            marks: [
                Plot.ruleY([ekf], { stroke: "#246bce", strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.ruleY([mc], { stroke: "#147a68", strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.text([{x: -2, y: ekf, t: "EKF"}], { x: "x", y: "y", text: "t", fill: "#246bce", dy: ekfdy, textAnchor: "start" }),
                Plot.text([{x: 10, y: mc, t: mclabel}], { x: "x", y: "y", text: "t", fill: "#147a68", dy: mcdy, textAnchor: "end" }),
                Plot.line(curve, { x: "lam", y: "gap", stroke: "#a23b78", strokeWidth: 2, clip: true }),
                Plot.dot([now], { x: "lam", y: "gap", fill: "#a23b78", r: 5, clip: true }),
            ],
        })
        """,
        variables={
            "curve": [{"lam": float(a), "gap": max(float(c), _floor)} for a, c in zip(_lams, _curve)],
            "now": {"lam": lam_3, "gap": max(gaps_3["ut"], _floor)},
            "ekf": gaps_3["ekf"],
            "mc": gaps_3["mc_rms"],
            "mclabel": f"Monte Carlo, N = {n_mc_3:,} (typical)",
            # Each label sits on the outer side of its line, so the two labels never cover the other line.
            "ekfdy": 12 if gaps_3["mc_rms"] > gaps_3["ekf"] else -7,
            "mcdy": -7 if gaps_3["mc_rms"] > gaps_3["ekf"] else 12,
            "top": _top,
            "floor": _floor,
            "yticks": _ticks,
        },
        width=440,
        height=280,
    )
    _table = mo.md(
        rf"""
        | Position after the drive | EKF | UT | Monte Carlo | true |
        |---|---:|---:|---:|---:|
        | evaluations of $g$ | 1 and $G$ | {len(ut_weights_3)} | {n_mc_3:,} | closed form |
        | mean $x'$ [m] | {ekf_mean_3[0]:.3f} | {ut_mean_3[0]:.3f} | {mc_mean_3[0]:.3f} | {true_mean_3[0]:.3f} |
        | std $x'$ [m] | {math.sqrt(ekf_cov_3[0, 0]):.3f} | {math.sqrt(ut_cov_3[0, 0]):.3f} | {math.sqrt(mc_cov_3[0, 0]):.3f} | {math.sqrt(true_cov_3[0, 0]):.3f} |
        | std $y'$ [m] | {math.sqrt(ekf_cov_3[1, 1]):.3f} | {math.sqrt(ut_cov_3[1, 1]):.3f} | {math.sqrt(mc_cov_3[1, 1]):.3f} | {math.sqrt(true_cov_3[1, 1]):.3f} |
        | mean NEES | {nees_3["ekf"]:.2f} | {nees_3["ut"]:.2f} | {nees_3["mc"]:.2f} | {nees_3["true"]:.0f} |
        """
    )
    mo.vstack(
        [
            unscented,
            mo.hstack([ut_plot, mo.vstack([gap_plot, _table], gap=0.4)], justify="start", gap=1),
            mo.md(
                rf"""
                Magenta: the images of the {len(ut_weights_3)} sigma points, the UT mean (diamond) and the UT {_p:.0%} ellipse.
                Dot size shows the weight. A hollow dot has a weight of zero or below.
                Teal: one run of {n_mc_3:,} Monte Carlo samples{_drawn}, their mean and their ellipse.
                Black: the true mean (open diamond) and ellipse. Blue: the EKF mean and its dashed ellipse.
                The dashed gray ellipse is the UT before your last drag.
                Right: the gap between the UT mean and the true mean for each $\lambda$.
                """
            ),
        ],
        gap=0.6,
    )
    return best_lam_3, gaps_3, lam_3, n_match_3, n_mc_3, nees_3, ut_weights_3


@app.cell(hide_code=True)
def _(best_lam_3, gaps_3, lam_3, mo, n_match_3, n_mc_3, nees_3, ut_weights_3):
    if n_match_3 < 1_000_000:
        _match = f"{n_match_3:,}"
    else:
        _exponent = int(math.floor(math.log10(n_match_3)))
        _match = rf"${n_match_3 / 10 ** _exponent:.1f} \times 10^{{{_exponent}}}$"
    mo.md(rf"""
    **Analogy.** A cook tastes a soup at a few chosen spots, not at one spot only.
    The chosen spots sit at fixed distances around the center. Their weighted average beats the same number of random sips.

    **Do.** Predict first, then drag to check:

    1. Set $\lambda$ to 0. Which sigma point loses its weight?
    2. Find the $\lambda$ with the smallest gap in the right plot. Where do you expect it?
    3. Raise $\log_{{10}} N$ to its maximum. Do that many random samples beat the sigma points at $\lambda = 0$?

    **Observe.** Now $n + \lambda = {3 + lam_3:.1f}$, with $w_0 = {ut_weights_3[0]:.3f}$ and $w_i = {ut_weights_3[1]:.3f}$.
    With {len(ut_weights_3)} evaluations of $g$, the UT mean misses the true mean by ${gaps_3["ut"]:.4f}$ m. The EKF misses by ${gaps_3["ekf"]:.4f}$ m.
    This run of {n_mc_3:,} Monte Carlo samples misses by ${gaps_3["mc"]:.4f}$ m. A typical run misses by ${gaps_3["mc_rms"]:.4f}$ m.
    Ten times more samples divide the typical gap by $\sqrt{{10}} = {math.sqrt(10.0):.2f}$, so the teal line drops in equal steps.
    A typical run needs {_match} samples to miss as little as the UT.
    The smallest UT gap lies at $\lambda = {best_lam_3:.1f}$. The mean NEES is ${nees_3["ut"]:.2f}$ for the UT and ${nees_3["ekf"]:.2f}$ for the EKF.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the EKF mean misses half the curvature times the variance": mo.md(r"""
            Expand $f$ to second order around $\mu$:

            $$f(x) \approx f(\mu) + f'(\mu)(x - \mu) + \tfrac12 f''(\mu)(x - \mu)^2.$$

            Take the mean. $\mathbb{E}[x - \mu] = 0$ and $\mathbb{E}[(x - \mu)^2] = \sigma^2$, so

            $$\mathbb{E}[f(x)] \approx f(\mu) + \tfrac12 f''(\mu)\,\sigma^2.$$

            The EKF keeps the first two terms only. Its mean is $f(\mu)$, and its variance is $f'(\mu)^2\sigma^2$.
            For the range, $f''(x) = b^2/(x^2 + b^2)^{3/2} > 0$. The gap grows like $\sigma^2$, and like $1/b$ beside the beacon.
            The test `test_mean_gap_is_half_the_curvature_times_the_variance` checks this against a grid integral.
            The test `test_the_ekf_range_is_always_too_short` checks Jensen's inequality.
            """),
            "Derivation: the true moments of the drive": mo.md(r"""
            For $\theta \sim \mathcal{N}(m, \sigma_\theta^2)$ the characteristic function gives $\mathbb{E}[e^{i\theta}] = e^{im - \sigma_\theta^2/2}$.
            Its real and imaginary parts give

            $$\mathbb{E}[\cos\theta] = e^{-\sigma_\theta^2/2}\cos m, \qquad \mathbb{E}[\sin\theta] = e^{-\sigma_\theta^2/2}\sin m.$$

            The same rule for $2\theta$ gives $\mathbb{E}[\cos^2\theta] = \tfrac12\big(1 + e^{-2\sigma_\theta^2}\cos 2m\big)$. At $m = 0$:

            $$\operatorname{Var}[x'] = \sigma_{xy}^2 + \tfrac{d^2}{2}\big(1 - e^{-\sigma_\theta^2}\big)^2, \qquad
              \operatorname{Var}[y'] = \sigma_{xy}^2 + \tfrac{d^2}{2}\big(1 - e^{-2\sigma_\theta^2}\big).$$

            The EKF claims $\sigma_{xy}^2$ and $\sigma_{xy}^2 + d^2\sigma_\theta^2$ instead.
            Stein's lemma $\mathbb{E}[(\theta - m)\,h(\theta)] = \sigma_\theta^2\,\mathbb{E}[h'(\theta)]$ gives the heading column.
            The tests `test_drive_moments_match_a_grid_integral` and `test_drive_moments_match_monte_carlo` check the closed form.
            """),
            "Derivation: sigma points keep the mean and the covariance": mo.md(r"""
            Let $L$ satisfy $LL^\top = (n + \lambda)\Sigma$, with column $L_i$. The pairs $\mu \pm L_i$ cancel around $\mu$.
            So the weighted mean is $\mu$, and the weighted covariance is

            $$\sum_{i=1}^{n} 2\cdot\frac{1}{2(n + \lambda)}\, L_i L_i^\top = \frac{LL^\top}{n + \lambda} = \Sigma.$$

            A linear $f$ therefore gives exactly $A\mu + c$ and $A\Sigma A^\top$, like the EKF.
            Along one axis the points give the fourth moment $(n + \lambda)\,\sigma^4$. A Gaussian has $3\sigma^4$.
            Hence the rule $n + \lambda = 3$ (Julier and Uhlmann, 1997).
            For the drive the error of the mean then starts at $\sigma^6$. Any other $n + \lambda$ leaves a $\sigma^4$ term.
            Thrun's book and the PoRA notebook use $\lambda = \alpha^2(n + \kappa) - n$ and add $1 - \alpha^2 + \beta$ to the center weight of the covariance.
            With $\alpha = 1$ and $\beta = 0$ they give the transform of this notebook.
            Tests: `test_sigma_points_keep_the_mean_and_the_covariance`, `test_n_plus_lambda_3_matches_the_fourth_moment`,
            `test_unscented_mean_error_is_sixth_order_and_the_ekf_error_second_order`.
            """),
            "Derivation: the mean NEES": mo.md(r"""
            Take any distribution with mean $\mu$ and covariance $\Sigma$, and an estimate $\mathcal{N}(m, P)$. Then

            $$\mathbb{E}\big[(y - m)^\top P^{-1}(y - m)\big] = \operatorname{tr}\big(P^{-1}\Sigma\big) + (\mu - m)^\top P^{-1}(\mu - m).$$

            With $m = \mu$ and $P = \Sigma$ it equals the dimension $k$. A larger value means an over-confident estimate.
            Sheet 07 uses the same test on the pose. The test `test_mean_nees_formula_matches_monte_carlo` checks the formula.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    # The question; r is the range variance R_t = 0.5 m^2 of sheet 07 (sheet07.pdf p2, RANGE_VAR_SHEET07).
    _q = {"mu": 0.0, "sigma": 0.5, "b": 1.0, "r": 0.5}
    _ekf = ekf_range(_q["mu"], _q["sigma"], _q["b"])
    _true = range_moments(_q["mu"], _q["sigma"], _q["b"])
    _h = beacon_slope(_q["mu"], _q["b"])
    _gain = ekf_gain_1d(_q["sigma"] ** 2, _h, _q["r"])
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** The robot stands beside the beacon: $\mu = {_q["mu"]:.0f}$ m, $\sigma = {_q["sigma"]:.1f}$ m, $b = {_q["b"]:.0f}$ m.
            What spread does the EKF give the range, and what does the EKF gain do? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The EKF gives the spread ${_ekf[1]:.0f}$ m, because $f'(0) = 0$ and the tangent is flat.
            The true range has the mean ${_true[0]:.3f}$ m and the spread ${_true[1]:.3f}$ m. Both sides of the beacon give longer ranges.
            With $H = f'(0) = {_h:.0f}$ the gain $K = \sigma^2 H / (H^2\sigma^2 + R)$ is ${_gain:.0f}$, here for the sheet 07 noise $R = {_q["r"]}\,\text{{m}}^2$.
            The EKF learns nothing from this reading.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read Thrun, Burgard and Fox, Probabilistic Robotics, sections 3.3 and 3.4.
            The Freiburg deck `11-ekf` p9 and p27 covers the same ground (private copy).
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 5. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
