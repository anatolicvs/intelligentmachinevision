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
def binomial_pmf(n, p):
    """P(k successes in n independent trials) for k = 0..n. The success probability p lies strictly inside (0, 1).

    p can be one number (result: n + 1 values) or a 1D array (result: one row for each p).
    The log of C(n, k) is a cumulative sum of logs, so n = 2000 does not underflow.
    """
    k = np.arange(n + 1)
    log_choose = np.concatenate([[0.0], np.cumsum(np.log(n - k[:-1]) - np.log(k[:-1] + 1.0))])
    p = np.asarray(p, dtype=float)[..., None]
    return np.exp(log_choose + k * np.log(p) + (n - k) * np.log1p(-p))


@app.function
def standard_error(p, n):
    """Standard deviation of the observed rate k/n when the true success probability is p: sqrt(p (1 - p) / n)."""
    return math.sqrt(p * (1.0 - p) / n)


@app.function
def score_range(n, p, mass=0.95):
    """Central range of the count k: the largest k_lo and the smallest k_hi with at most (1 - mass) / 2 of the
    probability below k_lo and above k_hi. Returns (k_lo, k_hi, P(k_lo <= k <= k_hi)); the last value is >= mass."""
    pmf = binomial_pmf(n, p)
    cdf = np.cumsum(pmf)
    tail = (1.0 - mass) / 2.0
    k_lo = int(np.searchsorted(cdf, tail, side="right"))
    k_hi = min(int(np.searchsorted(cdf, 1.0 - tail, side="left")), n)
    return k_lo, k_hi, float(pmf[k_lo:k_hi + 1].sum())


@app.function
def confidence_of(z):
    """Two-sided confidence of the threshold z: P(|Z| <= z) = erf(z / sqrt(2)) for a standard normal Z."""
    return math.erf(z / math.sqrt(2.0))


@app.function
def z_for(confidence):
    """The threshold z with P(|Z| <= z) = confidence. Bisection on erf: 60 halvings of [0, 10]."""
    low, high = 0.0, 10.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        if confidence_of(mid) < confidence:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


@app.function
def wilson_interval(k, n, z):
    """Wilson (1927) score interval (p_minus, p_plus) for k successes in n trials; k can be an array.

    p_pm = (p_hat + z^2/(2n) +- z sqrt(p_hat (1 - p_hat)/n + z^2/(4n^2))) / (1 + z^2/n), with p_hat = k/n.
    """
    p_hat = np.asarray(k, dtype=float) / n
    denom = 1.0 + z * z / n
    center = (p_hat + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p_hat * (1.0 - p_hat) / n + z * z / (4.0 * n * n)) / denom
    return center - half, center + half


@app.function
def wilson_center(k, n, z):
    """Centre of the Wilson interval: (k + z^2/2) / (n + z^2). The count gets z^2/2 extra successes and failures."""
    return (k + z * z / 2.0) / (n + z * z)


@app.function
def wald_interval(k, n, z):
    """Wald interval p_hat +- z sqrt(p_hat (1 - p_hat) / n): the standard error taken at p_hat. It can leave [0, 1]."""
    p_hat = np.asarray(k, dtype=float) / n
    half = z * np.sqrt(p_hat * (1.0 - p_hat) / n)
    return p_hat - half, p_hat + half


@app.function
def wilson_score(p, p_hat, n):
    """Standard errors between p_hat and a candidate rate p, with the standard error taken at p itself.

    |p_hat - p| / sqrt(p (1 - p) / n) for p strictly inside (0, 1). The Wilson interval is the set where it is <= z.
    """
    p = np.asarray(p, dtype=float)
    return np.abs(p_hat - p) / np.sqrt(p * (1.0 - p) / n)


@app.function
def coverage(n, z, ps, method="wilson"):
    """Exact coverage C(p) = sum over k = 0..n of P(k | n, p) [p_minus(k) <= p <= p_plus(k)], one value per p in ps.

    method is "wilson" or "wald". Each p lies strictly inside (0, 1).
    """
    k = np.arange(n + 1)
    low, high = wilson_interval(k, n, z) if method == "wilson" else wald_interval(k, n, z)
    ps = np.atleast_1d(np.asarray(ps, dtype=float))
    inside = (low[None, :] <= ps[:, None]) & (ps[:, None] <= high[None, :])
    return (binomial_pmf(n, ps) * inside).sum(axis=1)


@app.function
def coverage_curve(n, z, method="wilson", p_low=0.5, p_high=1.0 - 1e-9, points=500):
    """Exact coverage on [p_low, p_high] as a plot line: an even grid plus both sides of each interval end inside it.

    C(p) jumps where p crosses an interval end. One point 1e-12 before and one after each end make the line draw
    each jump as a vertical step at its true place and depth. The default p_high keeps p = 1 out of binomial_pmf
    but includes the Wilson dip near 1 for every n. Returns (ps, C(ps)), sorted by p.
    """
    k = np.arange(n + 1)
    low, high = wilson_interval(k, n, z) if method == "wilson" else wald_interval(k, n, z)
    ends = np.concatenate([low, high])
    ends = ends[(ends > p_low) & (ends < p_high)]
    ps = np.sort(np.concatenate([np.linspace(p_low, p_high, points), ends - 1e-12, ends + 1e-12]))
    return ps, coverage(n, z, ps, method)


@app.function
def mean_coverage(n, z, method="wilson"):
    """Exact mean of C(p) over all p in [0, 1], the integral of C(p). method is "wilson" or "wald".

    The tail T_k(x) = P(Bin(n + 1, x) >= k + 1) has the derivative (n + 1) P(k | n, x). So the count k adds
    (T_k(p_plus) - T_k(p_minus)) / (n + 1). T_k is 0 for x <= 0 and 1 for x >= 1: this clips the ends to [0, 1],
    and no p = 0 or p = 1 reaches binomial_pmf.
    """
    k = np.arange(n + 1)
    low, high = wilson_interval(k, n, z) if method == "wilson" else wald_interval(k, n, z)

    def tail(x):
        x = np.asarray(x, dtype=float)
        out = (x >= 1.0).astype(float)
        inside = (x > 0.0) & (x < 1.0)
        if inside.any():
            # Row i holds P(Bin(n + 1, x_i) >= j) for j = 0..n+1, summed from the top for accuracy.
            upper = np.cumsum(binomial_pmf(n + 1, x[inside])[:, ::-1], axis=1)[:, ::-1]
            out[inside] = upper[np.arange(int(inside.sum())), k[inside] + 1]
        return out

    return float(np.sum(tail(high) - tail(low)) / (n + 1))


@app.function
def wilson_dip(n, z):
    """The low point of the Wilson coverage for p >= 1/2: just above p_+(n - 1), the upper end for n - 1 successes.

    For the 95 % interval, p_-(n) = n / (n + z^2) lies below that end. So above it only the count k = n has an interval
    that contains p, and C(p) = p^n there. (For small z, such as 0.5, p_-(n) lies above that end, and this fails.)
    Returns (p_+(n - 1), p_+(n - 1)^n). C(p) comes as close to the second value as you like, but never reaches it.
    test_wilson_dip_is_the_lowest_coverage_above_one_half finds no p >= 1/2 with a lower coverage.
    """
    p_end = float(wilson_interval(n - 1, n, z)[1])
    return p_end, p_end**n


@app.function
def simulate_runs(p, n, runs, seed, width=None):
    """Seeded benchmark runs: the success count of n trials, once for each run. Trial j of run i succeeds if u_ij < p.

    Each run draws `width` uniform numbers (at least n) and uses the first n. A fixed width keeps every run
    the same while p or n changes.
    """
    u = np.random.default_rng(seed).random((runs, max(n, width or n)))
    return (u[:, :n] < p).sum(axis=1)


@app.function
def libero_counts():
    """Measured counts (successes, trials) of pi0.5 on LIBERO with seed 7.

    Source: vla/figures/libero/libero_eval.json, keys "tasks" and "average".
    The tables of vla/libero_eval/README.md show the same counts.
    """
    return {
        "cookie_box": (49, 50),  # libero_spatial task 3: the black bowl on the cookie box
        "moka_pots": (31, 50),  # libero_10 task 8: put both moka pots on the stove
        "all_tasks": (1933, 2000),  # the four task suites together
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    z = z_for(0.95)
    low_50 = float(wilson_interval(50, 50, z)[0])
    # Unicode, not "^": the recall app renders the answers as markdown, and two carets make a superscript there.
    return [
        ("A run of n trials gives k successes. Write the 95 % Wilson interval.",
         f"p± = (p̂ + z²/(2n) ± z·√(p̂(1 − p̂)/n + z²/(4n²))) / (1 + z²/n), with p̂ = k/n and z = {z:.2f}."),
        ("Why does the Wald interval fail for n of n successes?",
         "It takes the standard error at p̂ = 1, which is 0. The interval [1, 1] misses every true rate below 1."),
        ("Where does the centre of the Wilson interval lie?",
         "At (k + z²/2) / (n + z²): the count gets z²/2 extra successes and z²/2 extra failures. So it leans towards 1/2."),
        ("What does '95 % confidence' promise?",
         "Over many runs, about 95 % of the intervals contain the true p. It describes the method, not one interval. "
         "Wilson keeps it on average over p. For some p near 0 or 1 it covers less."),
        ("A policy scores 50 of 50. Where does its 95 % Wilson interval start?",
         f"At n / (n + z²) = 50 / (50 + {z * z:.2f}) = {low_50:.3f}. A perfect score does not prove a perfect policy."),
        ("By what factor must n grow to halve the error bar?",
         "By four: the standard error √(p(1 − p)/n) falls like 1/√n. "
         "For large n and 0 < p̂ < 1 the Wilson width does the same. "
         "At p̂ = 0 or 1 the width is z²/(n + z²). It falls like 1/n, so twice the trials nearly halve it."),
    ]


@app.function
def test_binomial_pmf_matches_math_comb():
    # Exact terms C(n, k) p^k (1 - p)^(n - k) from math.comb: a brute force with no randomness.
    for n, p in [(1, 0.3), (12, 0.3), (50, 0.95), (200, 0.5)]:
        exact = np.array([math.comb(n, k) * p**k * (1.0 - p) ** (n - k) for k in range(n + 1)])
        assert np.max(np.abs(binomial_pmf(n, p) - exact)) < 1e-12
    big = binomial_pmf(2000, 0.9665)
    assert abs(big.sum() - 1.0) < 1e-9 and abs(np.arange(2001) @ big - 2000 * 0.9665) < 1e-6


@app.function
def test_standard_error_matches_the_binomial_moments():
    # The spread of k/n as a sum over the whole distribution, against the closed form sqrt(p (1 - p) / n).
    for n, p in [(10, 0.5), (50, 0.95), (2000, 0.9665)]:
        rates, pmf = np.arange(n + 1) / n, binomial_pmf(n, p)
        mean = rates @ pmf
        assert abs(mean - p) < 1e-12
        assert abs(math.sqrt(((rates - mean) ** 2) @ pmf) / standard_error(p, n) - 1.0) < 1e-9


@app.function
def test_score_range_holds_the_promised_mass():
    # Brute force over the exact distribution from math.comb: no randomness.
    for n, p in [(50, 0.95), (50, 0.5), (200, 0.98)]:
        pmf = np.array([math.comb(n, k) * p**k * (1.0 - p) ** (n - k) for k in range(n + 1)])
        k_lo, k_hi, mass = score_range(n, p)
        assert pmf[:k_lo].sum() <= 0.025 < pmf[:k_lo + 1].sum()
        assert pmf[k_hi + 1:].sum() <= 0.025 < pmf[k_hi:].sum()
        assert mass >= 0.95 and abs(mass - pmf[k_lo:k_hi + 1].sum()) < 1e-12


@app.function
def test_wilson_matches_a_brute_force_inversion():
    # A grid of a million rates in [0, 1]: keep every p that passes (p_hat - p)^2 n <= z^2 p (1 - p).
    # The grid step is 1e-6, so the ends and the centre must agree to about 1e-6. No randomness.
    grid = np.linspace(0.0, 1.0, 1_000_001)
    for k, n, z in [(49, 50, 1.96), (50, 50, 1.96), (0, 20, 1.96), (31, 50, 2.58), (3, 7, 1.0), (1933, 2000, 1.96)]:
        kept = grid[(k / n - grid) ** 2 * n <= z * z * grid * (1.0 - grid)]
        low, high = wilson_interval(k, n, z)
        assert abs(kept[0] - low) < 2e-6 and abs(kept[-1] - high) < 2e-6
        assert abs(0.5 * (kept[0] + kept[-1]) - wilson_center(k, n, z)) < 2e-6
        assert 0.0 <= kept[0] <= k / n <= kept[-1] <= 1.0
    assert abs(wilson_interval(50, 50, 1.96)[0] - 50 / (50 + 1.96**2)) < 1e-12


@app.function
def test_score_curves_cross_z_at_the_interval_ends():
    # The plot of section 2 claims: the Wilson curve meets the line z at p_minus and p_plus, and the Wald V
    # meets it at the Wald ends. Both are checked on interior ends. No randomness.
    # The V counts standard errors taken at p_hat. Here that standard error does not come from the closed form:
    # it is 1 / sqrt(-l''(p_hat)) for the log-likelihood l(p) = k log p + (n - k) log(1 - p), the observed Fisher
    # information (Wasserman 2004, chapter 9). A central difference with the step 1e-5 gives l'' to about 1e-7.
    for k, n, z in [(49, 50, 1.96), (31, 50, 2.58), (3, 7, 1.0), (980, 1000, 3.0)]:
        low, high = wilson_interval(k, n, z)
        assert np.max(np.abs(wilson_score(np.array([low, high]), k / n, n) - z)) < 1e-9
        p_hat, h = k / n, 1e-5
        l_minus, l_mid, l_plus = (k * math.log(q) + (n - k) * math.log(1.0 - q) for q in (p_hat - h, p_hat, p_hat + h))
        se = 1.0 / math.sqrt(-(l_plus - 2.0 * l_mid + l_minus) / h**2)
        wald_low, wald_high = wald_interval(k, n, z)
        assert abs((p_hat - wald_low) / se - z) < 1e-5 and abs((wald_high - p_hat) / se - z) < 1e-5
        assert abs(standard_error(p_hat, n) / se - 1.0) < 1e-5


@app.function
def test_wald_is_the_plug_in_interval_of_the_trials():
    # Wald from the raw 0/1 outcomes of seeded runs: the sample mean +- z times the sample standard deviation
    # (ddof = 0) over sqrt(n). numpy computes it from the data, not from k. Both sides describe the same data,
    # so no seed can make the test fail: false-failure probability 0.
    rng = np.random.default_rng(3)
    for n, p in [(50, 0.95), (37, 0.4), (200, 0.99)]:
        trials = (rng.random(n) < p).astype(float)
        mean, spread = trials.mean(), trials.std()
        low, high = wald_interval(int(trials.sum()), n, 1.96)
        assert abs(low - (mean - 1.96 * spread / math.sqrt(n))) < 1e-12
        assert abs(high - (mean + 1.96 * spread / math.sqrt(n))) < 1e-12


@app.function
def test_wilson_width_shrinks_like_the_textbook_limits():
    # Four times the trials: the width ratio tends to 1/2 for 0 < p_hat < 1 (the sqrt(p_hat (1 - p_hat) / n) term
    # wins) and to 1/4 at p_hat = 1, where the width is z^2 / (n + z^2). No randomness.
    def width(k, n):
        low, high = wilson_interval(k, n, 1.96)
        return high - low

    n = 1_000_000
    assert abs(width(4 * 980_000, 4 * n) / width(980_000, n) - 0.5) < 1e-3
    assert abs(width(4 * n, 4 * n) / width(n, n) - 0.25) < 1e-5
    assert abs(width(50, 50) - 1.96**2 / (50 + 1.96**2)) < 1e-12


@app.function
def test_wilson_matches_newcombe_1998():
    # Published values: Newcombe (1998), Statistics in Medicine 17(8):857-872, worked examples, method 3 (Wilson score).
    # The paper rounds to 4 decimals, so each end may differ by half a unit of the last digit.
    z = z_for(0.95)
    published = {(81, 263): (0.2553, 0.3662), (15, 148): (0.0624, 0.1605), (0, 20): (0.0, 0.1611), (1, 29): (0.0061, 0.1718)}
    for (k, n), (low, high) in published.items():
        got_low, got_high = wilson_interval(k, n, z)
        assert abs(got_low - low) <= 5e-5 and abs(got_high - high) <= 5e-5


@app.function
def test_z_matches_the_normal_table():
    # Two-sided values of a normal table: no randomness.
    for confidence, z in [(0.90, 1.644854), (0.95, 1.959964), (0.99, 2.575829)]:
        assert abs(z_for(confidence) - z) < 1e-6 and abs(confidence_of(z) - confidence) < 1e-6


@app.function
def test_coverage_matches_monte_carlo():
    # 200,000 seeded runs for each case, from numpy's own binomial sampler. A simulated coverage has a standard
    # error below 0.0012. The tolerance 0.006 is 5 of those, so a random seed fails a correct sum with a
    # probability below 1e-6 for each of the 4 checks.
    rng = np.random.default_rng(2026)
    z = z_for(0.95)
    for n, p in [(50, 0.95), (30, 0.7)]:
        counts = rng.binomial(n, p, size=200_000)
        for method, method_interval in (("wilson", wilson_interval), ("wald", wald_interval)):
            low, high = method_interval(counts, n, z)
            assert abs(np.mean((low <= p) & (p <= high)) - coverage(n, z, p, method)[0]) < 0.006
    # A run with k = n gets the Wald interval [1, 1], so the Wald coverage stays at most 1 - p^n.
    for p in (0.9, 0.98, 0.99):
        assert coverage(50, z, p, "wald")[0] <= 1.0 - p**50 + 1e-12


@app.function
def test_coverage_is_symmetric_around_one_half():
    # Swap successes and failures: k -> n - k maps each interval of p to the mirrored interval of 1 - p.
    # The plot shows p >= 0.5 only because of this. No randomness.
    ps = np.linspace(0.001, 0.499, 499)
    z = z_for(0.95)
    for n in (10, 50, 333):
        for method in ("wilson", "wald"):
            assert np.max(np.abs(coverage(n, z, ps, method) - coverage(n, z, 1.0 - ps, method))) < 1e-9


@app.function
def test_mean_coverage_matches_a_midpoint_integral():
    # The midpoint rule on 100,000 equal cells of [0, 1] integrates C(p) without the tail identity of mean_coverage.
    # C(p) jumps at most twice for each count k, by at most max_p P(k | n, p) = P(k | n, k/n). A cell with such a jump
    # errs by at most that height times the cell width h. The other cells err by at most h^2 max|C''| / 24 <= h^2 n^2 / 6,
    # below 1e-6 here. The bound adds these terms, so the test cannot fail for a correct sum. No randomness.
    cells, z = 100_000, z_for(0.95)
    for n in (10, 50):
        peaks = sum(math.comb(n, j) * (j / n) ** j * (1.0 - j / n) ** (n - j) for j in range(n + 1))
        bound = 2.0 * peaks / cells + 1e-6
        for method in ("wilson", "wald"):
            total = sum(coverage(n, z, (np.arange(i, i + 10_000) + 0.5) / cells, method).sum()
                        for i in range(0, cells, 10_000))
            assert abs(total / cells - mean_coverage(n, z, method)) <= bound


@app.function
def test_wilson_dip_is_the_lowest_coverage_above_one_half():
    # Brute force: the Wilson coverage on a grid of 5,000 rates in [0.5, 1) and on both sides of every interval end
    # in that range. No rate goes below the dip, and the side just above p_+(n - 1) reaches it. No randomness.
    z = z_for(0.95)
    for n in (10, 50, 200, 500):
        p_end, dip = wilson_dip(n, z)
        ends = np.concatenate(wilson_interval(np.arange(n + 1), n, z))
        ends = ends[(ends > 0.5) & (ends < 1.0 - 1e-9)]
        sides = coverage(n, z, np.concatenate([ends - 1e-12, ends + 1e-12]))
        grid = coverage(n, z, 0.5 + 0.5 * np.arange(5_000) / 5_000)
        assert abs(sides.min() - dip) < 1e-9 and grid.min() >= dip
        assert abs(coverage(n, z, p_end + 1e-12)[0] - dip) < 1e-9
        assert abs(coverage_curve(n, z)[1].min() - dip) < 1e-9  # the plot of section 3 shows the dip at its depth


@app.function
def test_simulated_runs_follow_the_binomial_law():
    # 100,000 seeded runs of 20 trials. Each bin may differ from the binomial law by 6 of its standard errors
    # plus 5 counts. A random seed then fails a correct sampler with a probability below 1e-7.
    n, p, runs = 20, 0.7, 100_000
    freq = np.bincount(simulate_runs(p, n, runs, seed=5), minlength=n + 1) / runs
    pmf = binomial_pmf(n, p)
    assert np.all(np.abs(freq - pmf) <= 6.0 * np.sqrt(pmf * (1.0 - pmf) / runs) + 5.0 / runs)


@app.function
def test_libero_intervals_match_the_report():
    # vla/figures/libero/libero_eval.json stores the Wilson ends in percent with 4 decimals. The repository computes
    # them with vla/vla_lab/benchmark_stats.py, and its tests compare that code with scipy. No randomness.
    z = z_for(0.95)
    report = {(49, 50): (89.5046, 99.6461), (50, 50): (92.8652, 100.0), (31, 50): (48.1504, 74.1372),
              (1933, 2000): (95.7677, 97.3535)}
    for (k, n), (low, high) in report.items():
        got_low, got_high = wilson_interval(k, n, z)
        assert abs(100.0 * got_low - low) <= 5e-5 and abs(100.0 * got_high - high) <= 5e-5
    assert set(libero_counts().values()) <= set(report)


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    # The plots use the light colors of the same roles. Neutral results are dark gray.
    PLOT = {
        "state": "#246bce",
        "uncertainty": "#b45b1b",
        "data": DATA["light"],
        "weight": WEIGHT["light"],
        "model": MODEL["light"],
        "neutral": "#444444",
        "before": "#888888",
    }
    return DATA, MODEL, ObservablePlot, PLOT, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _k, _n = libero_counts()["cookie_box"]
    _k_all, _n_all = libero_counts()["all_tasks"]
    _low, _high = wilson_interval(_k_all, _n_all, z_for(0.95))
    mo.md(rf"""
    # Success rates and their error bars

    A robot policy tries one task {_n} times and succeeds {_k} times.
    A second run of the same {_n} trials gives another count.
    So the score of {100 * _k / _n:.0f} % is a sample, and a sample needs an error bar.

    | Where this idea lives in the repository | File |
    |---|---|
    | Wilson interval, interval of a difference, exact power | [`vla/vla_lab/benchmark_stats.py`](../../vla/vla_lab/benchmark_stats.py) |
    | Lesson A: error bars for the trial counts of VLA papers | [`vla/tools/iclr26_benchmark_ci.py`](../../vla/tools/iclr26_benchmark_ci.py) |
    | pi0.5 on LIBERO: every success rate with its error bar | [`vla/libero_eval/README.md`](../../vla/libero_eval/README.md) |
    | LIBERO report: `rate_row` gives each task its Wilson interval | [`vla/tools/libero_eval_report.py`](../../vla/tools/libero_eval_report.py) |

    The counts in this notebook come from that LIBERO run. All {_n_all:,} trials together give {_k_all:,} successes.
    Their 95 % Wilson interval goes from {100 * _low:.1f} % to {100 * _high:.1f} %.

    Notation: $n$ trials give $k$ successes, so the observed rate is $\hat p = k/n$.
    Each trial succeeds with the same unknown probability $p$, independently of the other trials.
    The LIBERO run breaks this assumption a little: its tasks have different rates.
    Its lesson lists this limit in the section "What the error bars mean".
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One policy, many scores

    Each trial is a coin toss with the heads probability $p$.
    The count $k$ of successes then follows the binomial distribution $P(k \mid n, p) = \binom{n}{k}\, p^k (1-p)^{n-k}$.
    The observed rate $\hat p = k/n$ scatters around $p$. Its standard deviation is the standard error $\operatorname{SE}(\hat p) = \sqrt{p(1-p)/n}$.
    Source: Wasserman (2004), *All of Statistics*, chapters 2 and 3.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    run_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"k \sim \operatorname{Bin}\big(\note{nn}{\tangle{n}},\ \note{pp}{\tangle{p}}\big)"
                r"\qquad \operatorname{SE}(\hat p) = \sqrt{\frac{\tangle{p}\,(1-\tangle{p})}{\tangle{n}}}"
            ),
            parameters={
                "n": {"value": 50, "min_value": 10, "max_value": 1000, "step": 10, "digits": 0,
                      "pixels_per_step": 3, "color": MODEL},
                "p": {"value": 0.95, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={"nn": "trials in one benchmark run", "pp": "true success probability of the policy"},
            theme="light",
        )
    )
    return (run_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, PLOT, mo, run_formula):
    _v, _v0 = run_formula.values, run_formula.committed_values
    _n, _p = int(round(_v["n"])), float(_v["p"])
    _n0, _p0 = int(round(_v0["n"])), float(_v0["p"])
    _pmf = binomial_pmf(_n, _p)
    _level = 0.95  # the central range keeps at least this share of all runs
    _k_lo, _k_hi, _mass = score_range(_n, _p, mass=_level)
    spread = {
        "n": _n, "p": _p, "se": standard_error(_p, _n), "se4": standard_error(_p, 4 * _n),
        "lo": _k_lo / _n, "hi": _k_hi / _n, "mass": _mass, "perfect": float(_pmf[-1]),
    }
    _bars = [{"x1": (k - 0.4) / _n, "x2": (k + 0.4) / _n, "y": float(q), "inside": _k_lo <= k <= _k_hi}
             for k, q in enumerate(_pmf) if q > 1e-7]
    _before = []
    if (_n0, _p0) != (_n, _p):
        _before = [{"x": k / _n0, "y": float(q)} for k, q in enumerate(binomial_pmf(_n0, _p0)) if q > 1e-7]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 56, marginBottom: 46,
            style: { fontSize: "13px" },
            x: { domain: [-0.05, 1.05], grid: true, tickFormat: "%", label: "observed rate k/n",
                 labelAnchor: "center", labelOffset: 38 },
            y: { grid: true, label: "probability of the score" },
            marks: [
                Plot.ruleY([0]),
                Plot.rectY(bars.filter(d => !d.inside), { x1: "x1", x2: "x2", y: "y", fill: c.data, fillOpacity: 0.3 }),
                Plot.rectY(bars.filter(d => d.inside), { x1: "x1", x2: "x2", y: "y", fill: c.data, fillOpacity: 0.85 }),
                Plot.line(before, { x: "x", y: "y", curve: "step", stroke: c.before, strokeDasharray: "4,4" }),
                Plot.ruleX([p], { stroke: c.weight, strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={"bars": _bars, "before": _before, "p": _p, "c": PLOT},
        width=900,
        height=270,
    )
    mo.vstack(
        [
            run_formula,
            _plot,
            mo.md(
                rf"""
                $\operatorname{{SE}}(\hat p) = \sqrt{{{_p:.2f} \cdot {1 - _p:.2f} / {_n}}} = {spread["se"]:.4f}$.
                Dark teal bars: the central scores from {100 * spread["lo"]:.1f} % to {100 * spread["hi"]:.1f} %.
                Each tail outside them holds at most {50 * (1 - _level):.1f} % of all runs.
                So the bars hold at least {100 * _level:.0f} % of all runs, here {100 * _mass:.1f} %.
                Counts are whole numbers, so this share jumps as $n$ and $p$ change.
                Magenta line: the true $p$. Dashed gray: the state before this drag, shown while you drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (spread,)


@app.cell(hide_code=True)
def _(mo, spread):
    _rare = 0.0005  # below this probability p^n prints as 0.000, and the text calls a perfect run rare
    if spread["perfect"] >= _rare:
        _perfect_text = (f"So a policy that fails {100 * (1 - spread['p']):.0f} % of its trials scores "
                         f"{spread['n']} of {spread['n']} in {100 * spread['perfect']:.1f} % of its runs.")
    else:
        _perfect_text = f"At this $p$ and $n$, fewer than 1 run in {1 / _rare:,.0f} is perfect."
    mo.md(rf"""
    **Analogy.** Toss the same bent coin many times, then do it again. The two head counts differ, but the coin did not change.
    The policy is the coin, and one benchmark run is one series of tosses.

    **Do.** Predict first, then drag to check:

    1. Quadruple $n$ from 50 to 200. By what factor do the dark bars narrow?
    2. Drag $p$ from 0.95 towards 0.50. Does the spread grow or shrink?
    3. Set $p = 0.95$ and $n = 50$. How often does a run score 50 of 50?

    **Observe.** Now $\operatorname{{SE}}(\hat p) = {spread["se"]:.4f}$. With $4n$ trials it is ${spread["se4"]:.4f}$, half as large.
    A perfect run, {spread["n"]} of {spread["n"]}, has the probability $p^n = {spread["perfect"]:.3f}$.
    {_perfect_text}
    The spread peaks at $p = 0.5$, where $p(1-p)$ has its maximum.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _z = z_for(0.95)
    mo.md(rf"""
    ## 2. From one score back to the rate: the Wilson interval

    A run gives one count. Which true rates $p$ explain it?
    Wilson (1927) keeps every $p$ for which the count is no surprise.
    No surprise means that $\hat p$ lies within $z$ standard errors of $p$: $|\hat p - p| \le z\sqrt{{p(1-p)/n}}$.
    This standard error uses the candidate $p$ itself, not $\hat p$. This test is the score test.
    For large $n$ the score $(\hat p - p)/\sqrt{{p(1-p)/n}}$ is close to a standard normal variable $Z$.
    This is the central limit theorem (Wasserman 2004, chapter 5).
    So the true $p$ passes the test with a probability close to $P(|Z| \le z)$: {100 * confidence_of(_z):.0f} % for $z = {_z:.2f}$.
    Square both sides, and a quadratic inequality in $p$ appears. Its two roots are the interval ends $p_\pm$.
    The Wald interval $\hat p \pm z\sqrt{{\hat p(1-\hat p)/n}}$ puts $\hat p$ into the standard error instead.
    Brown, Cai and DasGupta (2001) compare the two methods.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    wilson_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"\hat p = k/n = \note{ph}{\tangle{phat}}, \qquad n = \note{nn}{\tangle{n}}, \qquad z = \note{zz}{\tangle{z}} \\[8pt]"
                r"\text{Wilson: }\ p_\pm = \dfrac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + z^2/n}"
                r"\end{gathered}"
            ),
            parameters={
                "phat": {"value": 0.98, "min_value": 0.0, "max_value": 1.0, "step": 0.02, "digits": 2, "color": DATA},
                "n": {"value": 50, "min_value": 50, "max_value": 2000, "step": 50, "digits": 0,
                      "pixels_per_step": 4, "color": MODEL},
                "z": {"value": 1.96, "min_value": 0.5, "max_value": 3.5, "step": 0.01, "digits": 2,
                      "pixels_per_step": 3, "color": MODEL},
            },
            notes={
                "ph": {"text": "observed rate: successes over trials", "side": "top"},
                "nn": {"text": "trials in the run", "side": "top"},
                "zz": {"text": "standard errors that count as no surprise", "side": "top"},
            },
            theme="light",
        )
    )
    return (wilson_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, PLOT, mo, wilson_formula):
    _v, _v0 = wilson_formula.values, wilson_formula.committed_values
    _n, _z = int(round(_v["n"])), float(_v["z"])
    _k = int(round(_v["phat"] * _n))
    _n0, _z0 = int(round(_v0["n"])), float(_v0["z"])
    _k0 = int(round(_v0["phat"] * _n0))
    _lo, _hi = (float(x) for x in wilson_interval(_k, _n, _z))
    _wlo, _whi = (float(x) for x in wald_interval(_k, _n, _z))
    _lo4, _hi4 = wilson_interval(4 * _k, 4 * _n, _z)
    interval = {
        "k": _k, "n": _n, "z": _z, "lo": _lo, "hi": _hi, "wlo": _wlo, "whi": _whi,
        "center": wilson_center(_k, _n, _z), "confidence": confidence_of(_z),
        "all_lo": float(wilson_interval(_n, _n, _z)[0]), "width4": float(_hi4 - _lo4),
    }
    _xs = np.linspace(0.0005, 0.9995, 1000)

    def _curve(k, n):
        return [{"x": float(a), "y": float(min(b, 9.0))} for a, b in zip(_xs, wilson_score(_xs, k / n, n))]

    _ph, _se = _k / _n, standard_error(_k / _n, _n)
    _changed = (_k0, _n0, _z0) != (_k, _n, _z)
    _lo0, _hi0 = (float(x) for x in wilson_interval(_k0, _n0, _z0))
    _wlo0, _whi0 = (float(x) for x in wald_interval(_k0, _n0, _z0))
    # The window shows both intervals, and during a drag also the intervals from before it.
    _ends = [_lo, _hi, _wlo, _whi] + ([_lo0, _hi0, _wlo0, _whi0] if _changed else [])
    _span = max(max(_ends) - min(_ends), 0.05)
    _window = [max(-0.05, min(_ends) - 0.6 * _span), min(1.05, max(_ends) + 0.6 * _span)]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 64, marginBottom: 46,
            style: { fontSize: "13px" },
            x: { domain: window, grid: true, tickFormat: "%", label: "candidate true rate p",
                 labelAnchor: "center", labelOffset: 38 },
            y: { domain: [-1.15, 5], grid: true, ticks: [-0.85, -0.45, 0, 1, 2, 3, 4, 5],
                 tickFormat: d => (d === -0.45 ? "Wilson" : d === -0.85 ? "Wald" : d),
                 label: "standard errors from p̂" },
            marks: [
                Plot.rect([[-0.05, 0], [1, 1.05]], { x1: d => d[0], x2: d => d[1], fill: "#000000", fillOpacity: 0.05, clip: true }),
                Plot.ruleX([0, 1], { stroke: "#999999", strokeWidth: 1.5, clip: true }),
                Plot.ruleY([0]),
                Plot.rect([band], { x1: "x1", x2: "x2", y1: 0, y2: "z", fill: c.state, fillOpacity: 0.12 }),
                Plot.line(before, { x: "x", y: "y", stroke: c.before, strokeDasharray: "4,4", clip: true }),
                Plot.line(vee, { x: "x", y: "y", stroke: c.neutral, strokeWidth: 1.5, clip: true }),
                Plot.line(curve, { x: "x", y: "y", stroke: c.state, strokeWidth: 2.5, clip: true }),
                Plot.ruleY([z], { stroke: c.model, strokeWidth: 2 }),
                Plot.ruleY(beforeBar, { y: -0.45, x1: "x1", x2: "x2", stroke: c.before, strokeDasharray: "4,4" }),
                Plot.ruleY([wilson], { y: -0.45, x1: "x1", x2: "x2", stroke: c.state, strokeWidth: 11, strokeLinecap: "round" }),
                Plot.ruleY([wald], { y: -0.85, x1: "x1", x2: "x2", stroke: c.neutral, strokeWidth: 11, strokeLinecap: "round" }),
                Plot.dot([0, -0.45, -0.85], { x: phat, y: d => d, fill: c.data, r: 3, stroke: "white" }),
            ],
        })
        """,
        variables={
            "curve": _curve(_k, _n),
            "before": _curve(_k0, _n0) if _changed else [],
            "vee": [{"x": _ph - 9.0 * _se, "y": 9.0}, {"x": _ph, "y": 0.0}, {"x": _ph + 9.0 * _se, "y": 9.0}],
            "band": {"x1": _lo, "x2": _hi, "z": _z},
            "wilson": {"x1": _lo, "x2": _hi},
            "wald": {"x1": _wlo, "x2": _whi},
            "beforeBar": [{"x1": _lo0, "x2": _hi0}] if _changed else [],
            "phat": _ph,
            "z": _z,
            "window": _window,
            "c": PLOT,
        },
        width=760,
        height=340,
    )
    mo.vstack(
        [
            wilson_formula,
            _plot,
            mo.md(
                rf"""
                $k = \hat p\, n = {_k}$ of $n = {_n}$. Wilson: {100 * _lo:.2f} % to {100 * _hi:.2f} %. Wald: {100 * _wlo:.2f} % to {100 * _whi:.2f} %.
                Blue curve: the standard errors between $\hat p$ and each candidate $p$.
                The Wilson interval (blue band) keeps every $p$ under the purple line $z$.
                Gray V: the same test with the standard error at $\hat p$, which gives Wald.
                Teal dots: $\hat p$. Gray shade: rates below 0 % or above 100 %, which no policy has.
                Dashed gray: the state before this drag, shown while you drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (interval,)


@app.cell(hide_code=True)
def _(interval, mo):
    _z95 = z_for(0.95)
    _width = interval["hi"] - interval["lo"]
    _factor = interval["width4"] / _width
    if f"{_factor:.3f}" == "0.500":
        _factor_text = rf"The factor is ${_factor:.4f}$, which is 1/2 to three digits: at this $n$ the $z^2$ terms are small."
    else:
        _factor_text = rf"The factor ${_factor:.4f}$ differs from 1/2: the $z^2$ terms shrink like $1/n$, faster than $1/\sqrt{{n}}$."
    mo.md(rf"""
    **Analogy.** A fair detective keeps every suspect whose own alibi fits the evidence.
    Wilson tests each rate $p$ with its own standard error, Wald all rates with the one of $\hat p$.

    **Do.** Predict first, then drag to check:

    1. Predict the Wald interval at $\hat p = 1.00$. Then drag $\hat p$ there and compare it with Wilson.
    2. Drag $z$ down towards 0.50. Where does the centre of the Wilson interval move?
    3. Press Reset below the formula: $\hat p = 0.98$, $n = 50$, $z = 1.96$. Predict the Wilson width for $n = 200$, then drag $n$ there.

    **Observe.**

    - Centre: $(k + z^2/2)/(n + z^2) = {interval["center"]:.4f}$, between $\hat p$ and 1/2.
      Wilson adds ${interval["z"] ** 2 / 2:.2f}$ successes and as many failures to the count.
      For 95 % confidence, $z = {_z95:.2f}$ and $z^2/2 = {_z95 ** 2 / 2:.2f}$.
      Agresti and Coull (1998) round this value to two successes and two failures.
    - Width: ${_width:.4f}$ now, ${interval["width4"]:.4f}$ with $4n$ trials and the same $\hat p$.
      {_factor_text}
      For large $n$ the factor tends to 1/2, or to 1/4 at $\hat p = 0$ and $\hat p = 1$.
    - Edge: for $n$ of $n$ successes, Wilson starts at $n/(n + z^2) = {interval["all_lo"]:.4f}$ and Wald at 1.
    - Confidence: $P(|Z| \le {interval["z"]:.2f}) = {100 * interval["confidence"]:.2f}$ %.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Does the 95 % promise hold? Coverage

    A 95 % interval makes a promise about the method, not about one interval.
    Repeat the run many times: about 95 % of the intervals must contain the true $p$.
    That share is the coverage $C(p)$. A sum over the $n + 1$ possible counts gives it exactly.
    The coverage is not exactly 95 %: the normal approximation is not exact, and the count $k$ is a whole number.
    Brown, Cai and DasGupta (2001) show that the Wald coverage collapses near $p = 0$ and $p = 1$.
    Wilson swings around 95 %, with deep dips near 0 and 1. Robot success rates often lie near 1.
    Swap successes and failures, and the coverage at $p$ becomes the coverage at $1 - p$. So the plot shows $p \ge 0.5$ only.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    _z_text = f"{z_for(0.95):.2f}"
    coverage_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"p = \note{pp}{\tangle{p}}, \qquad n = \note{nn}{\tangle{n}}, \qquad z = " + _z_text + r" \\[8pt]"
                r"C(p) = \sum_{k=0}^{n} \binom{n}{k} p^k (1-p)^{n-k}\, \mathbf{1}\big[p_-(k) \le p \le p_+(k)\big]"
                r"\end{gathered}"
            ),
            parameters={
                "p": {"value": 0.95, "min_value": 0.5, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "n": {"value": 50, "min_value": 10, "max_value": 500, "step": 10, "digits": 0,
                      "pixels_per_step": 4, "color": MODEL},
            },
            notes={
                "pp": {"text": "true success probability of the policy", "side": "top"},
                "nn": {"text": "trials in each run", "side": "top"},
            },
            theme="light",
        )
    )
    return (coverage_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, PLOT, coverage_formula, mo):
    _v, _v0 = coverage_formula.values, coverage_formula.committed_values
    _n, _p = int(round(_v["n"])), float(_v["p"])
    _n0 = int(round(_v0["n"]))
    _z = z_for(0.95)
    # Seed 20 gives 2 misses at the start values p = 0.95 and n = 50, close to the expected 1.5.
    _counts = simulate_runs(_p, _n, 40, seed=20, width=500)
    _lo, _hi = wilson_interval(_counts, _n, _z)
    _hit = (_lo <= _p) & (_p <= _hi)
    _runs = [{"run": i + 1, "rate": float(c / _n), "lo": float(a), "hi": float(b), "hit": bool(h)}
             for i, (c, a, b, h) in enumerate(zip(_counts, _lo, _hi, _hit))]
    _left, _right = min(float(_lo.min()), _p), max(float(_hi.max()), _p)
    _pad = 0.08 * (_right - _left)
    _dip_p, _dip = wilson_dip(_n, _z)
    promise = {
        "p": _p, "n": _n, "runs": len(_runs), "misses": int((~_hit).sum()), "confidence": confidence_of(_z),
        "wilson": float(coverage(_n, _z, _p, "wilson")[0]), "wald": float(coverage(_n, _z, _p, "wald")[0]),
        "perfect": float(binomial_pmf(_n, _p)[-1]), "dip_p": _dip_p, "dip": _dip,
        "wilson_mean": mean_coverage(_n, _z, "wilson"), "wald_mean": mean_coverage(_n, _z, "wald"),
    }
    promise["expected_misses"] = promise["runs"] * (1.0 - promise["wilson"])
    _floor = 0.8  # the coverage plot starts here, so that the band around the promise is wide enough to read

    def _rows(curve):
        return [{"p": float(a), "C": float(b)} for a, b in zip(*curve)]

    _runs_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 46,
            style: { fontSize: "13px" },
            x: { domain: [xlo, xhi], grid: true, tickFormat: "%", label: "success rate",
                 labelAnchor: "center", labelOffset: 38 },
            y: { domain: [0, 41], ticks: [1, 10, 20, 30, 40], label: "run" },
            marks: [
                Plot.ruleY(runs.filter(d => d.hit), { y: "run", x1: "lo", x2: "hi", stroke: c.state, strokeWidth: 2.5 }),
                Plot.ruleY(runs.filter(d => !d.hit), { y: "run", x1: "lo", x2: "hi", stroke: c.uncertainty, strokeWidth: 3 }),
                Plot.dot(runs, { x: "rate", y: "run", fill: c.data, r: 2.5 }),
                Plot.ruleX([p], { stroke: c.weight, strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={"runs": _runs, "p": _p, "xlo": max(0.0, _left - _pad), "xhi": min(1.0, _right + _pad), "c": PLOT},
        width=400,
        height=400,
    )
    _coverage_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginBottom: 46,
            style: { fontSize: "13px" },
            x: { domain: [0.5, 1], grid: true, tickFormat: "%", label: "true success probability p",
                 labelAnchor: "center", labelOffset: 38 },
            y: { domain: [floor, 1], grid: true, tickFormat: "%", label: "coverage C(p)" },
            marks: [
                Plot.line(before, { x: "p", y: "C", stroke: c.before, strokeDasharray: "4,4", clip: true }),
                Plot.line(wald, { x: "p", y: "C", stroke: c.neutral, strokeWidth: 1.2, clip: true }),
                Plot.line(wilson, { x: "p", y: "C", stroke: c.state, strokeWidth: 1.5, clip: true }),
                Plot.ruleY([level], { stroke: c.model, strokeWidth: 2, strokeDasharray: "8,4" }),
                Plot.ruleX([p], { stroke: c.weight, strokeWidth: 2 }),
                Plot.dot([here.wald], { x: p, y: d => d, fill: c.neutral, r: 5, stroke: "white", clip: true }),
                Plot.dot([here.wilson], { x: p, y: d => d, fill: c.state, r: 5, stroke: "white", clip: true }),
            ],
        })
        """,
        variables={
            "wilson": _rows(coverage_curve(_n, _z, "wilson")),
            "wald": _rows(coverage_curve(_n, _z, "wald")),
            "before": [] if _n0 == _n else _rows(coverage_curve(_n0, _z, "wilson")),
            "here": {"wilson": promise["wilson"], "wald": promise["wald"]},
            "level": promise["confidence"],
            "floor": _floor,
            "p": _p,
            "c": PLOT,
        },
        width=520,
        height=400,
    )
    mo.vstack(
        [
            coverage_formula,
            mo.hstack([_runs_plot, _coverage_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: {promise["runs"]} seeded runs of {_n} trials. A line is the Wilson interval of one run, a teal dot its rate.
                Orange: an interval that misses $p$. Magenta: the true $p$.
                Right: the exact coverage of Wilson (blue) and Wald (gray) for $p \ge 0.5$, from {100 * _floor:.0f} % up.
                Where a line leaves the plot at the bottom, its coverage is below {100 * _floor:.0f} %.
                Dashed purple: the promised {100 * promise["confidence"]:.0f} %. Dashed gray: Wilson before this drag, shown while you drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (promise,)


@app.cell(hide_code=True)
def _(mo, promise):
    mo.md(rf"""
    **Analogy.** A forecaster who says "rain, 95 %" keeps the promise if it rains on 95 % of such days.
    A 95 % interval makes the same kind of promise about its hits.

    **Do.** Predict first, then drag to check:

    1. Keep $n = 50$. Predict the Wald coverage at $p = 0.99$, then drag $p$ there.
    2. Raise $n$ to 500. Do the dips near $p = 1$ vanish, or do they move?
    3. Predict how many of the {promise["runs"]} runs miss $p$. Then count the orange lines.

    **Observe.**

    - Runs: {promise["misses"]} of the {promise["runs"]} intervals miss $p$. The exact coverage predicts {promise["expected_misses"]:.1f}.
    - Here: at $p = {promise["p"]:.2f}$ Wilson covers {100 * promise["wilson"]:.1f} % and Wald {100 * promise["wald"]:.1f} %.
    - Wald: a run with all {promise["n"]} successes has the probability $p^n = {promise["perfect"]:.3f}$.
      Wald gives that run the interval $[1, 1]$, which misses $p$. So Wald covers at most {100 * (1 - promise["perfect"]):.1f} %.
      As $p$ comes near 1, this bound $1 - p^n$ falls to 0.
    - Wilson: for $p$ above $p_+({promise["n"] - 1}) = {promise["dip_p"]:.5f}$, only the run with {promise["n"]} of {promise["n"]} successes covers $p$.
      So Wilson covers only $p^n$ there. Near that end this is {100 * promise["dip"]:.1f} %, its lowest value for $p \ge 0.5$.
      Brown, Cai and DasGupta (2001) report this dip of Wilson near 0 and 1.
    - Jumps: the count is a whole number. So the coverage jumps each time $p$ crosses an interval end.
    - Average: over all $p$ from 0 to 1, Wilson covers {100 * promise["wilson_mean"]:.1f} % and Wald {100 * promise["wald_mean"]:.1f} %.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the standard error of the observed rate": mo.md(r"""
            One trial is a variable $X_i$ that is 1 with the probability $p$ and 0 otherwise.
            Its mean is $p$. Its variance is $E[X_i^2] - p^2 = p - p^2 = p(1-p)$.
            The count $k = X_1 + \dots + X_n$ adds $n$ independent trials. Means add, and variances of independent variables add too:

            $$E[k] = np, \qquad \operatorname{Var}[k] = np(1-p).$$

            The observed rate is $\hat p = k/n$. A division by $n$ divides the mean by $n$ and the variance by $n^2$:

            $$E[\hat p] = \frac{np}{n} = p, \qquad \operatorname{Var}[\hat p] = \frac{np(1-p)}{n^2} = \frac{p(1-p)}{n}.$$

            The square root $\operatorname{SE}(\hat p) = \sqrt{p(1-p)/n}$ is the standard error.
            The test `test_standard_error_matches_the_binomial_moments` sums the exact distribution and gets the same value.
            """),
            "Derivation: the Wilson interval from a quadratic": mo.md(r"""
            Start from the score test of section 2, squared: $(\hat p - p)^2 \le z^2\,p(1-p)/n$. Expand it and collect the powers of $p$:

            $$\Big(1 + \frac{z^2}{n}\Big)p^2 - \Big(2\hat p + \frac{z^2}{n}\Big)p + \hat p^2 \le 0.$$

            The left side is a parabola that opens upwards. At $p = 0$ it is $\hat p^2 \ge 0$, at $p = 1$ it is $(1-\hat p)^2 \ge 0$.
            At $p = \hat p$ it is $-z^2\hat p(1-\hat p)/n \le 0$. So one root lies in $[0, \hat p]$ and one in $[\hat p, 1]$.
            The quadratic formula needs the discriminant. It simplifies to

            $$\Big(2\hat p + \frac{z^2}{n}\Big)^2 - 4\Big(1 + \frac{z^2}{n}\Big)\hat p^2 = 4z^2\Big(\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}\Big).$$

            Divide the numerator and the denominator of the quadratic formula by 2:

            $$p_\pm = \frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + z^2/n}.$$

            Multiply above and below by $n$. The centre becomes $(k + z^2/2)/(n + z^2)$, a weighted mean of $\hat p$ and 1/2.
            For $k = n$ the lower root is $n/(n + z^2)$.
            The test `test_wilson_matches_a_brute_force_inversion` keeps every $p$ of a fine grid that passes the score test.
            The test `test_wilson_matches_newcombe_1998` compares four intervals with the values that Newcombe (1998) publishes.
            """),
            "Derivation: exact coverage": mo.md(r"""
            A run ends with the count $k$ with the probability $P(k \mid n, p)$. Its interval then contains $p$, or it does not.
            The law of total probability sums over all counts:

            $$C(p) = \sum_{k=0}^{n} P(k \mid n, p)\, \mathbf{1}\big[p_-(k) \le p \le p_+(k)\big].$$

            For $p < 1$ a run with $k = n$ gets the Wald interval $[1, 1]$, and $[1, 1]$ misses $p$.
            That run has the probability $p^n$, so the Wald coverage is at most $1 - p^n$.
            The test `test_coverage_matches_monte_carlo` compares the sum with 200,000 simulated runs for each case.

            Now take the 95 % Wilson interval. Its ends grow with $k$, and $p_-(n) = n/(n + z^2)$ lies below $p_+(n - 1)$.
            So for $p$ above $p_+(n - 1)$, only the interval of $k = n$ contains $p$, and $C(p) = p^n$.
            The test `test_wilson_dip_is_the_lowest_coverage_above_one_half` finds no $p \ge 0.5$ with a lower coverage.

            The average over all $p$ needs no grid. Let $T_k(x) = P(\operatorname{Bin}(n + 1, x) \ge k + 1)$.
            Its derivative is $(n + 1)\,P(k \mid n, x)$. So the count $k$ adds this share to the integral of $C(p)$:

            $$\int_{p_-(k)}^{p_+(k)} P(k \mid n, p)\, dp = \frac{T_k\big(p_+(k)\big) - T_k\big(p_-(k)\big)}{n + 1}.$$

            Ends outside $[0, 1]$ move to 0 or 1. The test `test_mean_coverage_matches_a_midpoint_integral` checks the sum.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _k, _n = libero_counts()["moka_pots"]
    _claim = 0.70  # the rate that the colleague claims
    _z = z_for(0.95)
    _low, _high = (float(x) for x in wilson_interval(_k, _n, _z))
    _wald_low, _wald_high = (float(x) for x in wald_interval(_k, _n, _z))
    _se = standard_error(_claim, _n)
    _score = abs(_k / _n - _claim) / _se
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** In the LIBERO run, pi0.5 solved {_k} of {_n} trials of one task.
            The task is `put both moka pots on the stove`.
            A colleague says: "The true rate of pi0.5 on this task is {100 * _claim:.0f} %."
            Does your run contradict this? Answer aloud, with numbers, before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            No. The 95 % Wilson interval of {_k} of {_n} goes from {100 * _low:.1f} % to {100 * _high:.1f} %.
            The claimed {100 * _claim:.0f} % lies inside it.
            The score test gives the same answer. At $p = {_claim:.2f}$ the standard error is ${_se:.4f}$.
            The observed rate ${_k / _n:.2f}$ lies {_score:.2f} standard errors from $p$, less than $z = {_z:.2f}$.
            The run does not prove {100 * _claim:.0f} % either: every rate in the interval fits the count.
            Far from 0 and 1, Wald gives almost the same interval: {100 * _wald_low:.1f} % to {100 * _wald_high:.1f} %.
            """)}),
            mo.md(rf"""
            **Gap check.** If the answer did not come, reread sections 1 and 2: the standard error and the score test.
            Then set $\hat p = {_k / _n:.2f}$ and $n = {_n}$ in section 2, and read the interval in the caption.
            Read `wilson_interval` in [`benchmark_stats.py`](../../vla/vla_lab/benchmark_stats.py).
            The function `rate_row` in [`libero_eval_report.py`](../../vla/tools/libero_eval_report.py) applies it to each task.
            The [LIBERO lesson](../../vla/libero_eval/README.md) lists each task with its interval in its section "Measured: each task".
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
