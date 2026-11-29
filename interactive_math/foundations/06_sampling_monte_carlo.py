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


# --- Section 1: the Monte Carlo average and its standard error ---------------------------------


@app.function
def standard_error(sigma, n):
    """Standard error of the mean of n independent samples with standard deviation sigma: sigma / sqrt(n)."""
    return sigma / math.sqrt(n)


@app.function
def samples_for_error(sigma, se):
    """The smallest n with sigma / sqrt(n) <= se: n = ceil((sigma / se)^2).

    A relative slack of 1e-9 absorbs round-off: the target SE(10) / 10 gives 1,000 samples, not 1,001.
    """
    return max(1, math.ceil((sigma / se) ** 2 * (1.0 - 1e-9)))


@app.function
def two_sided_tail(c):
    """P(|Z| > c) for a standard normal Z: the share of averages outside mu +- c SE (central limit theorem)."""
    return math.erfc(c / math.sqrt(2.0))


@app.function
def running_means(mu, sigma, n, runs=20, seed=11, n_max=1000):
    """Running means of `runs` seeded streams of N(mu, sigma^2) samples, shape (runs, n).

    Each call draws the same standard normal table (runs x n_max) and keeps its first n columns.
    So a larger n extends the same streams, and sigma only stretches them.
    """
    z = np.random.default_rng(seed).standard_normal((runs, n_max))[:, :n]
    return np.cumsum(mu + sigma * z, axis=1) / np.arange(1, n + 1)


@app.function
def run_summary(means, mu, sigma):
    """Numbers of section 1 for running means of shape (runs, n): the SE, the spread of the final
    estimates, and the number of runs that end inside mu +- 2 SE."""
    final = means[:, -1]
    n = means.shape[1]
    se = standard_error(sigma, n)
    return {
        "mu": mu,
        "sigma": sigma,
        "n": n,
        "runs": int(final.size),
        "se": se,
        "spread": float(np.std(final, ddof=1)),
        "inside": int(np.sum(np.abs(final - mu) <= 2.0 * se)),
    }


@app.function
def rms_error(means, mu, counts):
    """Root mean square error over the runs after m samples, for each m in counts."""
    idx = np.asarray(counts, dtype=int) - 1
    return np.sqrt(np.mean((means[:, idx] - mu) ** 2, axis=0))


# --- Section 2: samples of a given shape from uniform numbers ------------------------------------


@app.function
def exp_cdf(x, lam):
    """CDF of the exponential distribution with rate lam: F(x) = 1 - exp(-lam x) for x >= 0, else 0."""
    x = np.asarray(x, dtype=float)
    return np.where(x > 0.0, -np.expm1(-lam * np.maximum(x, 0.0)), 0.0)


@app.function
def exp_inverse_cdf(u, lam):
    """Inverse CDF of the exponential distribution: x = -ln(1 - u) / lam for u in [0, 1) (inversion method)."""
    return -np.log1p(-np.asarray(u, dtype=float)) / lam


@app.function
def exp_mean(lam):
    """Mean of the exponential distribution with rate lam: 1 / lam."""
    return 1.0 / lam


@app.function
def box_muller_polar(u1, u2):
    """Radius r = sqrt(-2 ln u1) and angle theta = 2 pi u2 of the Box-Muller point, for u1 in (0, 1]."""
    r = np.sqrt(-2.0 * np.log(np.asarray(u1, dtype=float)))
    return r, 2.0 * math.pi * np.asarray(u2, dtype=float)


@app.function
def box_muller(u1, u2):
    """Box and Muller (1958): two uniforms give two independent N(0, 1) samples x = r cos(theta), y = r sin(theta).

    Sheet 04 names the two uniforms the other way round. Both are uniform, so the result is the same.
    """
    r, theta = box_muller_polar(u1, u2)
    return r * np.cos(theta), r * np.sin(theta)


@app.function
def uniform_samples(n, seed):
    """Three seeded rows of n uniforms: u in [0, 1) for the inverse CDF, u1 in (0, 1] and u2 in [0, 1) for Box-Muller."""
    rng = np.random.default_rng(seed)
    return rng.random(n), 1.0 - rng.random(n), rng.random(n)


@app.function
def ecdf(samples):
    """Empirical CDF: the sorted samples and the share of samples at or below each one."""
    xs = np.sort(np.asarray(samples, dtype=float))
    return xs, np.arange(1, xs.size + 1) / xs.size


@app.function
def sample_summary(x):
    """Size, mean, median, standard deviation and the share inside [-1, 1] of a sample."""
    x = np.asarray(x, dtype=float)
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "std": float(np.std(x, ddof=1)),
        "inside_one": float(np.mean(np.abs(x) <= 1.0)),
    }


# --- Section 3: importance weights and the effective sample size ---------------------------------


@app.function
def normal_pdf(x, mu, sigma):
    """Density of N(mu, sigma^2) at x (x can be an array)."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))


@app.function
def log_weights(x, mu_p, sigma_p, mu_q, sigma_q):
    """ln w = ln p(x) - ln q(x) for the target p = N(mu_p, sigma_p^2) and the proposal q = N(mu_q, sigma_q^2)."""
    x = np.asarray(x, dtype=float)
    log_p = -0.5 * ((x - mu_p) / sigma_p) ** 2 - math.log(sigma_p)
    log_q = -0.5 * ((x - mu_q) / sigma_q) ** 2 - math.log(sigma_q)
    return log_p - log_q


@app.function
def importance_weights(x, mu_p, sigma_p, mu_q, sigma_q):
    """Importance weight w = p(x) / q(x): target density over proposal density (deck 09-pf-mcl, p8 and p22)."""
    return np.exp(log_weights(x, mu_p, sigma_p, mu_q, sigma_q))


@app.function
def normalized_weights(log_w):
    """w_i / sum_j w_j from log weights. Subtracting the largest log weight first avoids an overflow."""
    log_w = np.asarray(log_w, dtype=float)
    w = np.exp(log_w - np.max(log_w))
    return w / w.sum()


@app.function
def effective_sample_size(w):
    """n_eff = 1 / sum_i wt_i^2 with wt = w / sum(w) (deck 15-slam-gridrbpf, p34).

    It is n for equal weights and 1 when one sample holds all the weight.
    """
    wt = np.asarray(w, dtype=float) / np.sum(w)
    return float(1.0 / np.sum(wt * wt))


@app.function
def weight_second_moment(mu, sigma_q, sigma_p=1.0, mu_q=0.0):
    """E_q[w^2] = integral of p^2 / q for p = N(mu, sigma_p^2) and q = N(mu_q, sigma_q^2) (ours, derived below).

    With r = sigma_q / sigma_p and d = (mu - mu_q) / sigma_p: r^2 / sqrt(2 r^2 - 1) * exp(d^2 / (2 r^2 - 1)).
    The integral diverges for r <= 1 / sqrt(2): the weights then have no finite variance (returns inf).
    """
    r = sigma_q / sigma_p
    d = (mu - mu_q) / sigma_p
    t = 2.0 * r * r - 1.0
    if t <= 0.0:
        return math.inf
    log_m2 = 2.0 * math.log(r) - 0.5 * math.log(t) + d * d / t
    return math.exp(log_m2) if log_m2 < 700.0 else math.inf


@app.function
def neff_fraction_limit(mu, sigma_q, sigma_p=1.0, mu_q=0.0):
    """The large-n limit of n_eff / n: (E_q[w])^2 / E_q[w^2] = 1 / E_q[w^2], since E_q[w] = 1."""
    m2 = weight_second_moment(mu, sigma_q, sigma_p, mu_q)
    return 0.0 if math.isinf(m2) else 1.0 / m2


@app.function
def best_proposal_width(mu, sigma_p=1.0, mu_q=0.0):
    """The sigma_q that maximizes the limit of n_eff / n (ours, derived below).

    t = 2 r^2 - 1 solves t^2 - (1 + 2 d^2) t - 2 d^2 = 0; take the positive root, then r = sqrt((t + 1) / 2).
    """
    d = (mu - mu_q) / sigma_p
    b = 1.0 + 2.0 * d * d
    t = 0.5 * (b + math.sqrt(b * b + 8.0 * d * d))
    return sigma_p * math.sqrt(0.5 * (t + 1.0))


@app.function
def importance_run(mu, sigma_q, n, seed=31, n_max=2000):
    """n seeded samples of the proposal q = N(0, sigma_q^2), weighted for the target p = N(mu, 1).

    Each call draws the same standard normal table: a larger n adds samples, and sigma_q stretches them.
    Returns the samples, the normalized weights, n_eff, the weighted mean and the largest weight.
    """
    x = sigma_q * np.random.default_rng(seed).standard_normal(n_max)[:n]
    wt = normalized_weights(log_weights(x, mu, 1.0, 0.0, sigma_q))
    return {
        "x": x,
        "wt": wt,
        "n_eff": effective_sample_size(wt),
        "mean": float(np.sum(wt * x)),
        "w_max": float(np.max(wt)),
    }


@app.function
def weighted_histogram(x, wt, lo, hi, bins):
    """Histogram of samples x with normalized weights wt, as a density on [lo, hi]. Mass outside stays out."""
    counts, edges = np.histogram(x, bins=bins, range=(lo, hi), weights=wt)
    return counts / (edges[1] - edges[0]), edges


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("You average n independent samples with standard deviation sigma. What is the standard error, and how do you halve it?",
         "SE = sigma / sqrt(n). Take four times as many samples to halve it. One more decimal digit costs 100 times as many."),
        ("How do you turn a uniform number u into a sample with the CDF F?",
         "x = F^-1(u). Then P(x <= a) = P(u <= F(a)) = F(a). For the exponential with rate lambda: x = -ln(1 - u) / lambda."),
        ("In Box-Muller, x = sqrt(-2 ln u1) cos(2 pi u2). What do u1 and u2 do?",
         "u2 sets a uniform angle. u1 sets the radius: r^2 = -2 ln u1 is exponential with mean 2, the law of x^2 + y^2 for two standard normals."),
        ("Why does a sample from the proposal q need the weight w = p(x) / q(x)?",
         "E_p[f] = E_q[f w] with w = p / q. The weight corrects for sampling where q puts its mass, not p. In MCL it is the measurement likelihood, up to a constant."),
        ("What does n_eff = 1 / (sum of the squared normalized weights) measure? What are its extremes?",
         "How many equally weighted samples the weighted set is worth. It is n for equal weights and 1 when one sample holds all the weight."),
        ("Why is a proposal much narrower than the target dangerous?",
         "For Gaussians, E_q[w^2] is infinite when sigma_q <= sigma_p / sqrt(2). Then n_eff / n sinks towards 0 and estimates jump. Prefer a proposal a bit wider than the target."),
    ]


# --- Tests: each closed form against an independent computation ------------------------------------


@app.function
def test_standard_error_matches_the_spread_of_repeated_estimates():
    # 20,000 averages of n = 25 uniforms on [0, 1), sigma = 1/sqrt(12): no normal samples, on purpose.
    # The std of 20,000 averages has a relative error of about 1/sqrt(2 * 20,000) = 0.5 %.
    # A 3 % tolerance is 6 of those: a correct formula fails for a random seed with a probability below 1e-8.
    n, runs = 25, 20_000
    estimates = np.random.default_rng(1).random((runs, n)).mean(axis=1)
    assert abs(np.std(estimates, ddof=1) / standard_error(1.0 / math.sqrt(12.0), n) - 1.0) < 0.03


@app.function
def test_samples_for_error_is_the_smallest_sufficient_n():
    # Brute force: count n = 1, 2, ... until the standard error drops to the target (same 1e-9 slack).
    for sigma, se in [(1.0, 0.1), (2.0, 0.15), (0.7, 0.05), (3.0, 1.0), (1.3, 0.021), (0.2, 0.2 / math.sqrt(10.0) / 10.0)]:
        n = 1
        while standard_error(sigma, n) > se * (1.0 + 1e-9):
            n += 1
        assert samples_for_error(sigma, se) == n
    # One more decimal digit costs exactly 100 times the samples.
    assert samples_for_error(0.2, standard_error(0.2, 10) / 10.0) == 1000
    # Textbook value, sheet 00 README, Ex 3 teach back: sigma = 2 and a precision of 0.001 need 4 million samples.
    assert samples_for_error(2.0, 0.001) == 4_000_000


@app.function
def test_two_sided_tail_matches_a_grid_integral():
    for c in (1.0, 2.0, 3.0):
        z = np.linspace(c, 14.0, 2_000_001)
        outside = 2.0 * np.trapezoid(np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi), z)
        assert abs(outside - two_sided_tail(c)) < 1e-10
    # Textbook values: 31.73 % outside one sigma, 4.55 % outside two sigma.
    assert abs(two_sided_tail(1.0) - 0.3173) < 1e-4 and abs(two_sided_tail(2.0) - 0.0455) < 1e-4


@app.function
def test_running_means_extend_the_same_streams():
    # A larger n keeps the first samples: both runs agree on the common part.
    short, long = running_means(5.0, 2.0, 100), running_means(5.0, 2.0, 300)
    assert np.allclose(short, long[:, :100])
    # Brute force: the last running mean is the plain average of the stream.
    z = np.random.default_rng(11).standard_normal((20, 1000))[:, :300]
    assert np.allclose(long[:, -1], (5.0 + 2.0 * z).mean(axis=1))


@app.function
def test_inverse_cdf_inverts_the_cdf_by_bisection():
    # Solve 1 - exp(-lam x) = u by bisection: no logarithm involved.
    for lam in (0.5, 1.0, 3.7):
        for u in (0.01, 0.25, 0.5, 0.9, 0.999):
            lo, hi = 0.0, 100.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if 1.0 - math.exp(-lam * mid) < u else (lo, mid)
            assert abs(float(exp_inverse_cdf(u, lam)) - 0.5 * (lo + hi)) < 1e-9
            assert abs(float(exp_cdf(exp_inverse_cdf(u, lam), lam)) - u) < 1e-12


@app.function
def test_inverse_transform_samples_follow_the_exponential():
    # 200,000 seeded samples. Kolmogorov: the largest CDF gap D of a correct sampler exceeds 3/sqrt(n)
    # with a probability of about 2 exp(-18) = 3e-8. The mean check allows 6 standard errors (2e-9).
    lam, n = 2.0, 200_000
    xs = np.sort(exp_inverse_cdf(np.random.default_rng(2).random(n), lam))
    exact = 1.0 - np.exp(-lam * xs)
    gap = max(np.max(np.arange(1, n + 1) / n - exact), np.max(exact - np.arange(n) / n))
    assert gap < 3.0 / math.sqrt(n)
    assert abs(xs.mean() - exp_mean(lam)) < 6.0 * exp_mean(lam) / math.sqrt(n)


@app.function
def test_box_muller_jacobian_gives_the_normal_density():
    # Change of variables: the input density is 1, so the output density is 1 / |det d(x, y) / d(u1, u2)|.
    # Central differences of box_muller give the determinant. Compare with the 2D standard normal density.
    h = 1e-6
    for u1, u2 in [(0.3, 0.1), (0.8, 0.6), (0.05, 0.93), (0.5, 0.37), (0.99, 0.2)]:
        x, y = box_muller(u1, u2)
        a = (np.array(box_muller(u1 + h, u2)) - np.array(box_muller(u1 - h, u2))) / (2.0 * h)
        b = (np.array(box_muller(u1, u2 + h)) - np.array(box_muller(u1, u2 - h))) / (2.0 * h)
        density = 1.0 / abs(a[0] * b[1] - a[1] * b[0])
        assert abs(density / (math.exp(-0.5 * (x * x + y * y)) / (2.0 * math.pi)) - 1.0) < 1e-6


@app.function
def test_box_muller_samples_are_standard_normal():
    # 100,000 seeded pairs. Each check allows 6 standard errors: a false failure below 1e-8 each.
    n = 100_000
    _, u1, u2 = uniform_samples(n, seed=4)
    x, y = box_muller(u1, u2)
    se = 1.0 / math.sqrt(n)
    assert abs(x.mean()) < 6.0 * se and abs(y.mean()) < 6.0 * se
    assert abs(x.var() - 1.0) < 6.0 * math.sqrt(2.0) * se  # a sample variance has variance 2 sigma^4 / n
    share, p = np.mean(np.abs(x) <= 1.0), 1.0 - two_sided_tail(1.0)
    assert abs(share - p) < 6.0 * math.sqrt(p * (1.0 - p) / n)
    assert abs(np.corrcoef(x, y)[0, 1]) < 6.0 * se


@app.function
def test_log_space_weights_match_the_plain_ratio():
    x = np.linspace(-4.0, 4.0, 81)
    plain = normal_pdf(x, 1.3, 1.0) / normal_pdf(x, 0.0, 1.7)
    assert np.allclose(importance_weights(x, 1.3, 1.0, 0.0, 1.7), plain, rtol=1e-12)
    assert np.allclose(normalized_weights(log_weights(x, 1.3, 1.0, 0.0, 1.7)), plain / plain.sum(), rtol=1e-12)


@app.function
def test_neff_extremes_and_the_ratio_form():
    n = 250
    assert abs(effective_sample_size(np.ones(n)) - n) < 1e-9
    one = np.zeros(n)
    one[7] = 3.0
    assert abs(effective_sample_size(one) - 1.0) < 1e-12
    # Brute force: n_eff = (sum w)^2 / sum w^2 for raw weights, and the scale of w does not matter.
    w = np.random.default_rng(6).random(n) ** 3
    assert abs(effective_sample_size(w) - w.sum() ** 2 / np.sum(w * w)) < 1e-9
    assert abs(effective_sample_size(7.5 * w) - effective_sample_size(w)) < 1e-9


@app.function
def test_weight_second_moment_matches_a_grid_integral():
    # The integral of p^2 / q on a fine grid, with both densities written out here (not via the helpers).
    x = np.linspace(-40.0, 40.0, 800_001)
    for mu, sigma_q in [(0.0, 1.0), (1.0, 1.0), (1.0, 1.5), (2.5, 1.0), (-1.5, 0.8), (0.5, 6.0), (2.0, 3.0)]:
        log_p = -0.5 * (x - mu) ** 2 - 0.5 * math.log(2.0 * math.pi)
        log_q = -0.5 * (x / sigma_q) ** 2 - math.log(sigma_q) - 0.5 * math.log(2.0 * math.pi)
        grid = np.trapezoid(np.exp(2.0 * log_p - log_q), x)
        assert abs(grid / weight_second_moment(mu, sigma_q) - 1.0) < 1e-8
    # Below sigma_q = 1/sqrt(2) the integral diverges: it keeps growing with the grid range.
    def truncated(half_width):
        z = np.linspace(-half_width, half_width, 400_001)
        return np.trapezoid(np.exp(-z * z + 0.5 * (z / 0.7) ** 2), z)
    assert math.isinf(weight_second_moment(0.0, 0.7)) and truncated(40.0) > 1e6 * truncated(20.0)


@app.function
def test_neff_fraction_matches_a_long_monte_carlo_run():
    # 100,000 samples of q = N(0, 1.5^2) for p = N(1, 1). Over 40 seeds the ratio had a relative standard
    # deviation of 0.2 %. The 2 % tolerance is about 10 of those: a false failure far below 1e-9.
    mu, sigma_q, n = 1.0, 1.5, 100_000
    x = sigma_q * np.random.default_rng(5).standard_normal(n)
    ratio = effective_sample_size(importance_weights(x, mu, 1.0, 0.0, sigma_q)) / n
    assert abs(ratio / neff_fraction_limit(mu, sigma_q) - 1.0) < 0.02


@app.function
def test_best_width_matches_a_brute_force_search():
    grid = np.linspace(0.72, 10.0, 9_281)  # step 0.001
    for mu in (0.0, 0.5, 1.0, 2.0, 3.0):
        values = np.array([neff_fraction_limit(mu, s) for s in grid])
        assert abs(grid[np.argmax(values)] - best_proposal_width(mu)) < 0.002
    # With no shift the best proposal is the target itself: sigma_q = sigma_p.
    assert abs(best_proposal_width(0.0) - 1.0) < 1e-12


@app.function
def test_weighted_samples_estimate_the_target_mean():
    # Self-normalized importance sampling of E_p[x] = mu with 200,000 samples. The delta method gives a
    # standard error of about 0.0024 here. The tolerance 0.03 is over 12 of those: no false failure in practice.
    mu, sigma_q, n = 1.0, 1.5, 200_000
    x = sigma_q * np.random.default_rng(7).standard_normal(n)
    wt = normalized_weights(log_weights(x, mu, 1.0, 0.0, sigma_q))
    assert abs(np.sum(wt * x) - mu) < 0.03


@app.function
def test_normal_pdf_has_mass_one_mean_and_variance():
    x = np.linspace(-30.0, 34.0, 640_001)
    f = normal_pdf(x, 2.0, 1.7)
    mass = np.trapezoid(f, x)
    mean = np.trapezoid(x * f, x)
    assert abs(mass - 1.0) < 1e-10 and abs(mean - 2.0) < 1e-9
    assert abs(np.trapezoid((x - mean) ** 2 * f, x) - 1.7 ** 2) < 1e-8


@app.function
def test_plot_helpers_by_brute_force():
    # ecdf, sample_summary, rms_error, weighted_histogram, importance_run and the uniform ranges, each by hand.
    xs, fs = ecdf([3.0, 1.0, 2.0, 2.5])
    assert np.allclose(xs, [1.0, 2.0, 2.5, 3.0]) and np.allclose(fs, [0.25, 0.5, 0.75, 1.0])
    s = sample_summary([-2.0, -0.5, 0.5, 1.0, 4.0])
    assert s["n"] == 5 and abs(s["mean"] - 0.6) < 1e-12 and s["median"] == 0.5 and abs(s["inside_one"] - 0.6) < 1e-12
    means = running_means(5.0, 2.0, 50)
    assert np.allclose(rms_error(means, 5.0, [1, 50]), [math.sqrt(np.mean((means[:, k] - 5.0) ** 2)) for k in (0, 49)])
    heights, edges = weighted_histogram(np.array([-7.0, 0.1, 0.2, 2.9]), np.array([0.4, 0.1, 0.2, 0.3]), -3.0, 3.0, 6)
    assert np.allclose(heights, [0.0, 0.0, 0.0, 0.3, 0.0, 0.3]) and np.allclose(edges, np.arange(-3.0, 4.0))
    run = importance_run(1.2, 1.4, 300)
    assert abs(run["n_eff"] - effective_sample_size(importance_weights(run["x"], 1.2, 1.0, 0.0, 1.4))) < 1e-9
    assert np.allclose(run["x"], importance_run(1.2, 1.4, 600)["x"][:300])
    u, u1, u2 = uniform_samples(10_000, seed=8)
    assert u.min() >= 0.0 and u.max() < 1.0 and u1.min() > 0.0 and u1.max() <= 1.0 and u2.max() < 1.0


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    _weight = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    # The plots use the light colors of the same roles. Truth and neutral results are dark gray.
    PLOT = {
        "state": STATE["light"],
        "uncertainty": UNCERTAINTY["light"],
        "data": DATA["light"],
        "weight": _weight["light"],
        "model": MODEL["light"],
        "truth": "#222222",
        "before": "#888888",
    }
    return DATA, MODEL, ObservablePlot, PLOT, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Sampling and Monte Carlo

    A robot rarely gets its probabilities in closed form. So it draws random samples and averages them.
    Particle filters, Monte Carlo localization (MCL) and FastSLAM all run on this idea.
    This notebook answers three questions. How many samples do you need? How do you make samples of a given shape?
    How do you use samples from the wrong distribution?

    | Where this idea lives in the repository | File |
    |---|---|
    | Standard error of a sample mean, Freiburg sheet 00 | [`mobile_robotics/sheet00_setup/`](../../mobile_robotics/sheet00_setup/README.md) |
    | Box-Muller and the odometry sampler, Freiburg sheet 04 | [`mobile_robotics/sheet04_sampling_motion/`](../../mobile_robotics/sheet04_sampling_motion/README.md) |
    | MCL lesson: samplers, weights, resampling | [`fundamentals/mcl/`](../../fundamentals/mcl/README.md) |
    | Box-Muller, 12 uniforms and rejection as code | [`fundamentals/mcl/sampling.py`](../../fundamentals/mcl/sampling.py) |
    | `n_eff` and four resampling schemes as code | [`fundamentals/mcl/resampling.py`](../../fundamentals/mcl/resampling.py) |

    Notation: $\sigma$ is the standard deviation of one sample, and $n$ is the number of samples.
    $p$ is the target density, $q$ the proposal density, and $\tilde w_i = w_i / \sum_j w_j$ a normalized weight.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Average many samples: the error shrinks like $1/\sqrt{n}$

    A particle filter can report the robot position as the mean of its particles.
    Simple Monte Carlo works this way: draw $n$ independent samples $x_i$ and average them.
    The average $\hat\mu_n$ is random too. Its standard deviation is the standard error $\text{SE} = \sigma/\sqrt{n}$.
    Sources: the sheet 00 README, Ex 3, and Owen (2013), *Monte Carlo theory, methods and examples*, chapter 2.
    Here the samples come from $\mathcal{N}(\mu, \sigma^2)$ with $\mu = 5$, as in sheet 00.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    average = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\hat\mu_n = \frac{1}{n}\sum_{i=1}^{n} x_i, \qquad "
                r"\text{SE} = \frac{\note{s}{\tangle{sigma}}}{\sqrt{\note{nn}{\tangle{n}}}}"
            ),
            parameters={
                "sigma": {"value": 2.0, "min_value": 0.2, "max_value": 5.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "n": {"value": 100, "min_value": 10, "max_value": 1000, "step": 10, "digits": 0,
                      "pixels_per_step": 3, "color": DATA},
            },
            notes={"s": "spread of one sample", "nn": "how many samples you average"},
            theme="light",
        )
    )
    return (average,)


@app.cell(hide_code=True)
def _(ObservablePlot, PLOT, average, mo):
    _sigma, _n = average.values["sigma"], int(round(average.values["n"]))
    _sigma0 = average.committed_values["sigma"]
    _mu = 5.0  # the true mean: the normal samples of sheet 00, Ex 3
    _means = running_means(_mu, _sigma, _n)
    run1 = run_summary(_means, _mu, _sigma)
    _m = np.unique(np.round(np.geomspace(1, _n, 150)).astype(int))
    _lines = [{"m": int(m), "mean": float(v), "run": int(r)}
              for r in range(run1["runs"]) for m, v in zip(_m, _means[r, _m - 1])]
    _band = [{"m": int(m), "lo": _mu - 2.0 * standard_error(_sigma, m), "hi": _mu + 2.0 * standard_error(_sigma, m)}
             for m in _m]
    # Dashed gray marks show the state from before a drag, so they exist only while sigma differs from it.
    _moved = _sigma0 != _sigma
    _band0 = [{"m": int(m), "lo": _mu - 2.0 * standard_error(_sigma0, m), "hi": _mu + 2.0 * standard_error(_sigma0, m)}
              for m in _m] if _moved else []
    _grid = np.unique(np.round(np.geomspace(1, 1000, 80)).astype(int))
    _theory = [{"m": int(m), "se": standard_error(_sigma, m)} for m in _grid]
    _theory0 = [{"m": int(m), "se": standard_error(_sigma0, m)} for m in _grid] if _moved else []
    _checks = np.unique(np.round(np.geomspace(1, _n, 12)).astype(int))
    _measured = [{"m": int(m), "rms": float(e)} for m, e in zip(_checks, rms_error(_means, _mu, _checks))]
    _runs_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginBottom: 46,
            style: { fontSize: "13px" },
            x: { type: "log", domain: [1, 1000], ticks: [1, 3, 10, 30, 100, 300, 1000], tickFormat: d3.format(","),
                 label: "samples so far, m", labelAnchor: "center", labelOffset: 38 },
            y: { domain: [mu - 3, mu + 3], grid: true, label: "running mean" },
            marks: [
                Plot.areaY(band, { x: "m", y1: "lo", y2: "hi", fill: c.uncertainty, fillOpacity: 0.18, clip: true }),
                Plot.line(band0, { x: "m", y: "lo", stroke: c.before, strokeDasharray: "4,4", clip: true }),
                Plot.line(band0, { x: "m", y: "hi", stroke: c.before, strokeDasharray: "4,4", clip: true }),
                Plot.line(lines, { x: "m", y: "mean", z: "run", stroke: c.state, strokeOpacity: 0.5, strokeWidth: 1.2, clip: true }),
                Plot.ruleY([mu], { stroke: c.truth, strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={"lines": _lines, "band": _band, "band0": _band0, "mu": _mu, "c": PLOT},
        width=580,
        height=320,
    )
    _error_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 52, marginBottom: 46,
            style: { fontSize: "13px" },
            x: { type: "log", domain: [1, 1000], ticks: [1, 3, 10, 30, 100, 300, 1000], tickFormat: d3.format(","),
                 label: "samples m", labelAnchor: "center", labelOffset: 38 },
            y: { type: "log", domain: [0.005, 10], ticks: [0.01, 0.03, 0.1, 0.3, 1, 3, 10], tickFormat: d3.format("~g"),
                 grid: true, label: "error of the average" },
            marks: [
                Plot.line(theory0, { x: "m", y: "se", stroke: c.before, strokeDasharray: "4,4" }),
                Plot.line(theory, { x: "m", y: "se", stroke: c.uncertainty, strokeWidth: 2 }),
                Plot.dot(measured, { x: "m", y: "rms", fill: c.truth, r: 3.5, clip: true }),
            ],
        })
        """,
        variables={"theory": _theory, "theory0": _theory0, "measured": _measured, "c": PLOT},
        width=420,
        height=320,
    )
    mo.vstack(
        [
            average,
            mo.hstack([_runs_plot, _error_plot], justify="start", gap=1),
            mo.md(
                rf"""
                $\text{{SE}} = \sigma/\sqrt{{n}} = {_sigma:.1f}/\sqrt{{{_n}}} = {run1["se"]:.3f}$.
                The {run1["runs"]} final estimates have a standard deviation of ${run1["spread"]:.3f}$, close to the SE.
                Left: {run1["runs"]} seeded runs (blue) and the band $\mu \pm 2\,\sigma/\sqrt{{m}}$ after $m$ samples (orange).
                Right: the measured error (black dots) follows the orange line $\sigma/\sqrt{{m}}$, with slope $-1/2$ on log axes.
                While you drag, dashed gray lines keep the picture from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (run1,)


@app.cell(hide_code=True)
def _(mo, run1):
    _se10 = run1["se"] / 10.0
    _need = samples_for_error(run1["sigma"], _se10)
    mo.md(rf"""
    **Analogy.** A survey of 100 people has a margin of error. To halve it, you must ask 400 people, not 200.

    **Do.** Predict first, then drag to check:

    1. You drag $n$ from 100 to 400. By what factor does the band shrink at the right end?
    2. You double $\sigma$. How many samples bring the SE back to its old value?
    3. How many of the {run1["runs"]} runs do you expect outside the band at the end?

    **Observe.** Now $\text{{SE}} = {run1["se"]:.3f}$. Four times as many samples give ${standard_error(run1["sigma"], 4 * run1["n"]):.3f}$, half of it.
    {run1["runs"] - run1["inside"]} of {run1["runs"]} runs end outside $\mu \pm 2\,\text{{SE}}$; the normal law expects {run1["runs"] * two_sided_tail(2.0):.1f}.
    One more digit, an SE of ${_se10:.4f}$, needs {_need:,} samples: {_need / run1["n"]:.0f} times as many.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Make samples of any shape from uniform numbers

    A computer gives uniform numbers $u$ in $[0, 1)$. A filter needs other shapes, such as exponential or normal noise.
    The inverse CDF turns $u$ into $x = F^{-1}(u)$ (Devroye 1986, *Non-Uniform Random Variate Generation*, chapter II).
    The beam model in [`fundamentals/mcl/sensor_models.py`](../../fundamentals/mcl/sensor_models.py) gives a reading of an unexpected obstacle an exponential density.
    For the exponential with rate $\lambda$, $F(x) = 1 - e^{-\lambda x}$ and $F^{-1}(u) = -\ln(1-u)/\lambda$.
    Box and Muller (1958) turn two uniforms into two independent normal samples.
    The first one is $x = \sqrt{-2\ln u_1}\,\cos(2\pi u_2)$, and the second one uses the sine.
    Sheet 04 swaps the names $u_1$ and $u_2$. Both are uniform, so the result is the same.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    shapes = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{exponential:}\quad x &= F^{-1}(u) = -\ln(1 - \note{uu}{\tangle{u}})\,/\,\note{ll}{\tangle{lam}} \\"
                r"\text{normal:}\quad x &= \sqrt{-2\ln \note{aa}{\tangle{u1}}}\,\cos(2\pi \cdot \note{bb}{\tangle{u2}})"
                r"\end{aligned}"
            ),
            parameters={
                "u": {"value": 0.8, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": DATA},
                "lam": {"value": 1.0, "min_value": 0.5, "max_value": 4.0, "step": 0.1, "digits": 1, "color": MODEL},
                "u1": {"value": 0.3, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": DATA},
                "u2": {"value": 0.1, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": DATA},
            },
            notes={
                "uu": r"a uniform number in $[0, 1)$",
                "ll": r"rate: mean distance $1/\lambda$",
                "aa": r"sets the radius $r$",
                "bb": r"sets the angle $\theta$",
            },
            theme="light",
        )
    )
    return (shapes,)


@app.cell(hide_code=True)
def _(ObservablePlot, PLOT, mo, shapes):
    _v, _v0 = shapes.values, shapes.committed_values
    _u, _lam, _u1, _u2 = _v["u"], _v["lam"], _v["u1"], _v["u2"]
    _table = uniform_samples(500, seed=21)
    _x = float(exp_inverse_cdf(_u, _lam))
    _exp_samples = exp_inverse_cdf(_table[0], _lam)
    _r, _theta = (float(a) for a in box_muller_polar(_u1, _u2))
    _px, _py = (float(a) for a in box_muller(_u1, _u2))
    _qx, _qy = (float(a) for a in box_muller(_v0["u1"], _v0["u2"]))
    _cloud_x, _cloud_y = box_muller(_table[1], _table[2])
    sampled = {
        "u": _u, "lam": _lam, "x": _x, "F": float(exp_cdf(_x, _lam)), "u1": _u1, "u2": _u2,
        "r": _r, "deg": math.degrees(_theta), "bx": _px,
        "exp": sample_summary(_exp_samples), "normal": sample_summary(np.concatenate([_cloud_x, _cloud_y])),
    }
    _xs = np.linspace(0.0, 10.0, 201)
    _ex, _ey = ecdf(_exp_samples)
    _phi = np.linspace(0.0, 2.0 * math.pi, 121)
    _inverse_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 46,
            style: { fontSize: "13px" },
            x: { domain: [0, 10], label: "sample x", labelAnchor: "center", labelOffset: 38 },
            y: { domain: [0, 1], grid: true, label: "F(x) = 1 - exp(-λx)" },
            marks: [
                Plot.line(cdf0, { x: "x", y: "F", stroke: c.before, strokeDasharray: "4,4" }),
                Plot.line(cdf, { x: "x", y: "F", stroke: c.model, strokeWidth: 6, strokeOpacity: 0.4 }),
                Plot.line(ecdf, { x: "x", y: "F", curve: "step-after", stroke: c.truth, strokeWidth: 1.2, clip: true }),
                Plot.ruleY(pick, { y: "u", x1: "zero", x2: "x", stroke: c.data, strokeWidth: 2 }),
                Plot.ruleX(pick, { x: "x", y1: "zero", y2: "u", stroke: c.data, strokeWidth: 2, strokeDasharray: "5,3" }),
                Plot.dot(pick, { x: "zero", y: "u", fill: c.data, r: 5 }),
                Plot.dot(pick, { x: "x", y: "zero", fill: c.truth, r: 5 }),
            ],
        })
        """,
        variables={
            "cdf": [{"x": float(a), "F": float(b)} for a, b in zip(_xs, exp_cdf(_xs, _lam))],
            "cdf0": [{"x": float(a), "F": float(b)} for a, b in zip(_xs, exp_cdf(_xs, _v0["lam"]))] if _v0["lam"] != _lam else [],
            "ecdf": [{"x": float(a), "F": float(b)} for a, b in zip(_ex, _ey)],
            "pick": [{"u": _u, "x": _x, "zero": 0.0}],
            "c": PLOT,
        },
        width=560,
        height=340,
    )
    _box_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginBottom: 46,
            style: { fontSize: "13px" },
            x: { domain: [-3.5, 3.5], label: "x", labelAnchor: "center", labelOffset: 38 },
            y: { domain: [-3.5, 3.5], grid: true, label: "y" },
            marks: [
                Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.dot(cloud, { x: "x", y: "y", r: 1.6, fill: "#999999", fillOpacity: 0.5 }),
                Plot.line(circle, { x: "x", y: "y", stroke: c.data, strokeDasharray: "4,3" }),
                Plot.link(pt, { x1: "zero", y1: "zero", x2: "x", y2: "y", stroke: c.data, strokeWidth: 2 }),
                Plot.ruleX(pt, { x: "x", y1: "zero", y2: "y", stroke: c.truth, strokeDasharray: "3,3" }),
                Plot.dot(pt0, { x: "x", y: "y", r: 6, stroke: c.before, strokeWidth: 1.5, fill: "none" }),
                Plot.dot(pt, { x: "x", y: "y", r: 6, fill: c.data, stroke: "white" }),
                Plot.dot(pt, { x: "x", y: "zero", r: 5, fill: c.truth }),
            ],
        })
        """,
        variables={
            "cloud": [{"x": float(a), "y": float(b)} for a, b in zip(_cloud_x, _cloud_y)],
            "circle": [{"x": _r * math.cos(t), "y": _r * math.sin(t)} for t in _phi],
            "pt": [{"x": _px, "y": _py, "zero": 0.0}],
            "pt0": [{"x": _qx, "y": _qy}] if (_v0["u1"], _v0["u2"]) != (_u1, _u2) else [],
            "c": PLOT,
        },
        width=380,
        height=360,
    )
    mo.vstack(
        [
            shapes,
            mo.hstack([_inverse_plot, _box_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: $u = {_u:.2f}$ maps to $x = F^{{-1}}(u) = {_x:.3f}$, and $F({_x:.3f}) = {sampled["F"]:.3f}$ maps back.
                The black steps show the empirical CDF of {sampled["exp"]["n"]} such samples. They stay on the wide purple curve $F$.
                Right: $u_1 = {_u1:.2f}$ sets the radius $r = {_r:.3f}$, and $u_2 = {_u2:.2f}$ sets the angle $\theta = {sampled["deg"]:.0f}^\circ$.
                The normal sample is $x = r\cos\theta = {_px:.3f}$, the black dot under the teal point.
                The gray cloud holds {sampled["normal"]["n"] // 2} seeded points $(x, y)$.
                While you drag, the dashed gray curve and the hollow gray circle keep the state from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (sampled,)


@app.cell(hide_code=True)
def _(mo, sampled):
    _e, _g = sampled["exp"], sampled["normal"]
    mo.md(rf"""
    **Analogy.** Think of a race result list. $u$ is a rank in percent, and $F^{{-1}}$ reads the finish time at that rank.
    Box-Muller throws a dart: one number sets the distance from the center, the other the direction.

    **Do.** Predict first, then drag to check:

    1. Set $u = 0.50$. Which $x$ comes out? Half of all samples lie below it.
    2. Double $\lambda$. What happens to every sample $x$?
    3. Drag $u_2$ from 0.00 to 0.25. Where does the point go, and what is $x$ then?

    **Observe.** The {_e["n"]} exponential samples have mean {_e["mean"]:.3f}, and the exponential has mean $1/\lambda = {exp_mean(sampled["lam"]):.3f}$.
    Their median is {_e["median"]:.3f}, and $F^{{-1}}(0.5) = \ln 2/\lambda = {float(exp_inverse_cdf(0.5, sampled["lam"])):.3f}$.
    Of the {_g["n"]:,} Box-Muller values, {100 * _g["inside_one"]:.1f} % lie in $[-1, 1]$; the normal law gives {100 * (1 - two_sided_tail(1.0)):.1f} %.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Importance sampling: samples from the wrong distribution

    Often you cannot sample the target $p$, but you can sample a proposal $q$.
    Give each sample the weight $w = p(x)/q(x)$. Then weighted averages estimate averages under $p$.
    Deck `09-pf-mcl`, page 8, of the Freiburg course states this principle (private copy).
    MCL uses it at every step: the motion model is the proposal, and the posterior is the target.
    Their ratio is the measurement likelihood $p(z \mid x)$, up to a constant (same deck, page 22).
    When $q$ misses $p$, a few samples take almost all the weight.
    The effective sample size $n_{\text{eff}} = 1/\sum_i \tilde w_i^2$ counts the samples that still matter (deck `15-slam-gridrbpf`, page 34).
    Here the target has standard deviation 1 and the proposal has mean 0.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    weights = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p &= \mathcal{N}(\note{mm}{\tangle{mu}},\ 1), \qquad q = \mathcal{N}(0,\ \note{ww}{\tangle{sq}}^2) \\"
                r"w_i &= p(x_i)\,/\,q(x_i), \qquad x_i \sim q \\"
                r"n_{\text{eff}} &= 1 \Big/ \textstyle\sum_i \tilde w_i^2, \qquad n = \note{nn}{\tangle{n}}"
                r"\end{aligned}"
            ),
            parameters={
                "mu": {"value": 1.0, "min_value": -3.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": STATE},
                "sq": {"value": 1.0, "min_value": 0.75, "max_value": 6.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "n": {"value": 500, "min_value": 20, "max_value": 2000, "step": 20, "digits": 0,
                      "pixels_per_step": 3, "color": DATA},
            },
            notes={
                "mm": r"where the target $p$ sits",
                "ww": r"width of the proposal $q$",
                "nn": r"samples drawn from $q$",
            },
            theme="light",
        )
    )
    return (weights,)


@app.cell(hide_code=True)
def _(ObservablePlot, PLOT, mo, weights):
    _v, _v0 = weights.values, weights.committed_values
    _mu, _sq, _n = _v["mu"], _v["sq"], int(round(_v["n"]))
    run3 = importance_run(_mu, _sq, _n)
    run3.update({"mu": _mu, "sq": _sq, "n": _n, "limit": neff_fraction_limit(_mu, _sq), "best": best_proposal_width(_mu)})
    run3["best_limit"] = neff_fraction_limit(_mu, run3["best"])
    _xs = np.linspace(-5.0, 5.0, 201)

    def _curves(mu, sq):
        return ([{"x": float(a), "y": float(b), "curve": "target p"} for a, b in zip(_xs, normal_pdf(_xs, mu, 1.0))]
                + [{"x": float(a), "y": float(b), "curve": "proposal q"} for a, b in zip(_xs, normal_pdf(_xs, 0.0, sq))])

    _heights, _edges = weighted_histogram(run3["x"], run3["wt"], -5.0, 5.0, 40)
    _grid = np.geomspace(0.75, 6.0, 150)
    _density_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 46,
            style: { fontSize: "13px" },
            color: { legend: true, domain: ["target p", "proposal q", "weighted samples"],
                     range: [c.state, c.uncertainty, c.weight] },
            x: { domain: [-5, 5], label: "x", labelAnchor: "center", labelOffset: 38 },
            y: { domain: [0, 0.7], grid: true, label: "density" },
            marks: [
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "y", fill: c.weight, fillOpacity: 0.45, clip: true }),
                Plot.ruleX(rug, { x: "x", y1: "lo", y2: "hi", stroke: c.data, strokeOpacity: 0.35, clip: true }),
                Plot.line(dens0, { x: "x", y: "y", z: "curve", stroke: c.before, strokeDasharray: "4,4" }),
                Plot.line(dens, { x: "x", y: "y", stroke: "curve", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={
            "dens": _curves(_mu, _sq),
            "dens0": _curves(_v0["mu"], _v0["sq"]) if (_v0["mu"], _v0["sq"]) != (_mu, _sq) else [],
            "bars": [{"x1": float(a), "x2": float(b), "y": float(h)} for a, b, h in zip(_edges[:-1], _edges[1:], _heights)],
            "rug": [{"x": float(a), "lo": 0.0, "hi": 0.05} for a in run3["x"]],
            "c": PLOT,
        },
        width=560,
        height=340,
    )
    _neff_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 46,
            style: { fontSize: "13px" },
            x: { type: "log", domain: [0.75, 6], ticks: [0.75, 1, 1.5, 2, 3, 4, 6], tickFormat: d3.format("~g"),
                 label: "proposal width σq", labelAnchor: "center", labelOffset: 38 },
            y: { domain: [0, 1], grid: true, label: "n_eff / n" },
            marks: [
                Plot.line(curve0, { x: "sq", y: "f", stroke: c.before, strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "sq", y: "f", stroke: c.truth, strokeWidth: 2 }),
                Plot.ruleX([best], { stroke: c.truth, strokeDasharray: "2,3" }),
                Plot.dot(dot, { x: "sq", y: "f", r: 6, fill: c.weight, stroke: "white" }),
            ],
        })
        """,
        variables={
            "curve": [{"sq": float(s), "f": neff_fraction_limit(_mu, s)} for s in _grid],
            "curve0": [{"sq": float(s), "f": neff_fraction_limit(_v0["mu"], s)} for s in _grid] if _v0["mu"] != _mu else [],
            "best": run3["best"],
            "dot": [{"sq": _sq, "f": run3["n_eff"] / _n}],
            "c": PLOT,
        },
        width=420,
        height=340,
    )
    mo.vstack(
        [
            weights,
            mo.hstack([_density_plot, _neff_plot], justify="start", gap=1),
            mo.md(
                rf"""
                $n_{{\text{{eff}}}} = {run3["n_eff"]:.1f}$ of $n = {_n}$ samples, so $n_{{\text{{eff}}}}/n$ is {100 * run3["n_eff"] / _n:.1f} %.
                For large $n$ the share tends to {100 * run3["limit"]:.1f} %, the black curve.
                The weighted mean $\sum_i \tilde w_i x_i = {run3["mean"]:.3f}$ estimates the target mean $\mu = {_mu:.1f}$.
                The largest single weight holds {100 * run3["w_max"]:.1f} % of the total.
                Left: the teal ticks are the samples of $q$. Their weighted histogram (magenta) follows $p$, not $q$.
                Right: the magenta dot is this run, and the dotted line marks the best width $\sigma_q^* = {run3["best"]:.2f}$.
                While you drag, dashed gray lines keep the curves from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (run3,)


@app.cell(hide_code=True)
def _(mo, run3):
    mo.md(rf"""
    **Analogy.** You poll one city but want the national opinion. Each answer counts with its group's national share over its share in your poll.
    If one answer takes almost all the weight, your poll is worth one answer.

    **Do.** Predict first, then drag to check:

    1. Set $\mu = 0$ and $\sigma_q = 1$. What are the weights, and what is $n_{{\text{{eff}}}}$?
    2. Drag $\mu$ to 2.5 and keep $\sigma_q = 1$. Is $n_{{\text{{eff}}}}/n$ near a half, a tenth, or far less?
    3. Keep $\mu = 2.5$ and widen $\sigma_q$ step by step. Does $n_{{\text{{eff}}}}$ grow without limit?

    **Observe.** Now $n_{{\text{{eff}}}}/n$ is {100 * run3["n_eff"] / run3["n"]:.1f} %, and its large-$n$ limit is {100 * run3["limit"]:.1f} %.
    For $\mu = {run3["mu"]:.1f}$ the best width is $\sigma_q^* = {run3["best"]:.2f}$, with a limit of {100 * run3["best_limit"]:.1f} %.
    A wider proposal wastes samples where $p$ is small. A narrower one misses the target.
    Below $\sigma_q = 1/\sqrt{{2}}$ the weights even have infinite variance.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _inside2 = 100.0 * (1.0 - two_sided_tail(2.0))
    mo.accordion(
        {
            "Derivation: the standard error": mo.md(rf"""
            The samples are independent, each with variance $\sigma^2$. Variances of independent terms add:

            $$\operatorname{{Var}}(\hat\mu_n) = \operatorname{{Var}}\Big(\frac{{1}}{{n}}\sum_{{i=1}}^{{n}} x_i\Big) = \frac{{1}}{{n^2}}\sum_{{i=1}}^{{n}} \sigma^2 = \frac{{\sigma^2}}{{n}}.$$

            The square root gives $\text{{SE}} = \sigma/\sqrt{{n}}$. The proof needs independence and a finite $\sigma$, not a normal shape.
            The central limit theorem adds the bell shape: {_inside2:.1f} % of the runs end inside $\pm 2\,\text{{SE}}$.
            The test `test_standard_error_matches_the_spread_of_repeated_estimates` checks the formula with uniform samples.
            """),
            "Derivation: the inverse CDF": mo.md(r"""
            $F$ rises from 0 to 1. Take $u$ uniform on $[0, 1)$ and $x = F^{-1}(u)$. For every $a$:

            $$P(x \le a) = P\big(F^{-1}(u) \le a\big) = P\big(u \le F(a)\big) = F(a).$$

            So $x$ has the CDF $F$. For the exponential, solve $u = 1 - e^{-\lambda x}$ for $x$: $x = -\ln(1-u)/\lambda$.
            The test `test_inverse_cdf_inverts_the_cdf_by_bisection` solves $F(x) = u$ without a logarithm.
            The test `test_inverse_transform_samples_follow_the_exponential` measures the largest CDF gap of a long seeded run.
            """),
            "Derivation: Box-Muller": mo.md(r"""
            Two independent standard normals $(x, y)$ have the density $\frac{1}{2\pi}e^{-(x^2+y^2)/2}$.
            Polar coordinates give $dx\,dy = r\,dr\,d\theta$. So $(r, \theta)$ has the density $\frac{1}{2\pi}\cdot r\,e^{-r^2/2}$.
            The density factors. The angle $\theta$ is uniform on $[0, 2\pi)$, so $\theta = 2\pi u_2$.
            The square $s = r^2$ has the density $\tfrac12 e^{-s/2}$: an exponential with rate $\lambda = \tfrac12$.
            The inverse CDF of section 2 gives $s = -2\ln(1 - u_1)$.
            Because $1 - u_1$ is uniform too, $r = \sqrt{-2\ln u_1}$ works as well.
            The test `test_box_muller_jacobian_gives_the_normal_density` checks the density with finite differences.
            """),
            "Derivation: importance weights and n_eff": mo.md(r"""
            For any function $f$, multiply and divide by $q$:

            $$\mathbb{E}_p[f(x)] = \int f(x)\,p(x)\,dx = \int f(x)\,\frac{p(x)}{q(x)}\,q(x)\,dx = \mathbb{E}_q[f(x)\,w(x)].$$

            This needs $q(x) > 0$ wherever $p(x) > 0$ (deck `09-pf-mcl`, page 8; Owen 2013, chapter 9).
            The normalized weights give $n_{\text{eff}} = (\sum_i w_i)^2 / \sum_i w_i^2$.
            For large $n$ the law of large numbers gives the limit, since $\mathbb{E}_q[w] = 1$:

            $$\frac{n_{\text{eff}}}{n} \to \frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]} = \frac{1}{\mathbb{E}_q[w^2]}.$$

            For $p = \mathcal{N}(\mu, 1)$ and $q = \mathcal{N}(0, \sigma_q^2)$, complete the square in $\int p^2/q\,dx$:

            $$\mathbb{E}_q[w^2] = \frac{\sigma_q^2}{\sqrt{2\sigma_q^2 - 1}}\,\exp\Big(\frac{\mu^2}{2\sigma_q^2 - 1}\Big), \qquad \sigma_q > 1/\sqrt{2}.$$

            For $\sigma_q \le 1/\sqrt{2}$ the integral diverges: the weights have infinite variance.
            Set the derivative to zero: $t = 2\sigma_q^2 - 1$ solves $t^2 - (1 + 2\mu^2)\,t - 2\mu^2 = 0$.
            Its positive root gives the best width $\sigma_q^*$. For $\mu = 0$ it is $\sigma_q^* = 1$: the proposal equals the target.
            Tests: `test_weight_second_moment_matches_a_grid_integral`, `test_neff_fraction_matches_a_long_monte_carlo_run`, `test_best_width_matches_a_brute_force_search`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _n, _mu = 1000, 2.0
    _count = _n * neff_fraction_limit(_mu, 1.0)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** Your particle filter draws {_n:,} particles from the motion model $q = \mathcal{{N}}(0, 1)$.
            The posterior is $p = \mathcal{{N}}({_mu:.0f}, 1)$. About how many particles still count?
            Explain why to a friend before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    About $n / \mathbb{{E}}_q[w^2] = {_n} \cdot e^{{-{_mu * _mu:.0f}}} \approx {_count:.0f}$ particles.
                    The weight is $w(x) = p(x)/q(x) = e^{{{_mu:.0f}x - {_mu * _mu / 2:.0f}}}$.
                    It grows fast towards the posterior, where $q$ places few particles.
                    Those few particles carry almost all the weight.
                    Resampling copies them. A proposal that uses the measurement puts more particles there from the start.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and the last derivation.
            Then read deck `09-pf-mcl`, pages 8 and 22, and deck `15-slam-gridrbpf`, page 34, of the Freiburg course (private copy).
            Thrun, Burgard and Fox, *Probabilistic Robotics*, chapter 4.3, covers the same ground.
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
