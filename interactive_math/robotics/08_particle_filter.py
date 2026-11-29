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
    """Density of N(mu, var) at x. The three arguments broadcast as NumPy arrays."""
    x, mu, var = (np.asarray(a, dtype=float) for a in (x, mu, var))
    return np.exp(-0.5 * (x - mu) ** 2 / var) / np.sqrt(2.0 * math.pi * var)


@app.function
def door_prior():
    """Prior belief of section 1: the robot stands at one of two doors of a corridor.

    A mixture of two Gaussians: (weights, means in m, variances in m^2). It plays the predicted belief.
    """
    return np.array([0.5, 0.5]), np.array([2.5, 7.0]), np.array([0.64, 0.64])


@app.function
def mixture_pdf(x, pis, mus, variances):
    """Density of the mixture sum_k pis[k] N(mus[k], variances[k]) at x (x can be an array)."""
    x = np.asarray(x, dtype=float)[..., None]
    return np.sum(pis * gaussian_pdf(x, mus, variances), axis=-1)


@app.function
def mixture_mean_var(pis, mus, variances):
    """Mean and variance of a Gaussian mixture."""
    mean = float(np.sum(pis * mus))
    return mean, float(np.sum(pis * (variances + mus**2)) - mean**2)


@app.function
def sample_prior(n, seed):
    """n particles from the door prior, sorted by position. The seed keeps the cloud fixed between drags."""
    pis, mus, variances = door_prior()
    rng = np.random.default_rng(seed)
    k = rng.choice(len(pis), size=n, p=pis)
    return np.sort(rng.normal(mus[k], np.sqrt(variances[k])))


@app.function
def corridor_particles():
    """The particles of section 1: 100 draws from the door prior."""
    return sample_prior(100, seed=3)


@app.function
def log_likelihood(z, x, sigma):
    """log p(z | x) up to a constant: the sensor reads the position x with Gaussian noise sigma."""
    return -0.5 * ((z - np.asarray(x, dtype=float)) / sigma) ** 2


@app.function
def importance_weights(x, z, sigma):
    """Normalized weights w_i proportional to p(z | x_i) (Thrun et al. 2005, Table 4.3, line 5).

    We subtract the largest log likelihood before exp, as sheet 06 `eval_sensor_model` does:
    particles far from z then get tiny weights, not 0 / 0.
    """
    log_w = log_likelihood(z, x, sigma)
    w = np.exp(log_w - log_w.max())
    return w / w.sum()


@app.function
def exact_posterior(z, sigma):
    """Exact posterior p(x | z) of the door prior: again a mixture of two Gaussians.

    Each door gets a 1D Kalman update. Its weight scales with the evidence N(z; mu_k, v_k + sigma^2).
    Returns (weights, means, variances).
    """
    pis, mus, variances = door_prior()
    r = sigma**2
    evidence = pis * gaussian_pdf(z, mus, variances + r)
    gain = variances / (variances + r)
    return evidence / evidence.sum(), mus + gain * (z - mus), (1.0 - gain) * variances


@app.function
def effective_sample_size(w):
    """n_eff = 1 / sum_i (w_i)^2 (deck 15-slam-gridrbpf p34). It normalizes w first, so raw likelihoods work too."""
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    return float(1.0 / np.sum(w * w))


@app.function
def neff_fraction_limit(z, sigma):
    """The limit of n_eff / n for many particles from the door prior: E[l]^2 / E[l^2], l = exp(-(z - x)^2 / (2 sigma^2)).

    Door k (mean mu_k, variance v_k, prior weight pi_k) adds, with s2 = sigma^2:
      E[l]   += pi_k sqrt(s2 / (s2 + v_k))   exp(-(z - mu_k)^2 / (2 (s2 + v_k)))
      E[l^2] += pi_k sqrt(s2 / (s2 + 2 v_k)) exp(-(z - mu_k)^2 / (s2 + 2 v_k))
    """
    pis, mus, variances = door_prior()
    s2 = sigma**2
    m1 = np.sum(pis * np.sqrt(s2 / (s2 + variances)) * np.exp(-((z - mus) ** 2) / (2.0 * (s2 + variances))))
    m2 = np.sum(pis * np.sqrt(s2 / (s2 + 2.0 * variances)) * np.exp(-((z - mus) ** 2) / (s2 + 2.0 * variances)))
    return float(m1 * m1 / m2)


@app.function
def systematic_pointers(s, n):
    """u_j = u_1 + (j - 1)/n with u_1 = s/n, j = 1..n (deck 09-pf-mcl p25; Thrun et al. 2005, Table 4.4).

    s in (0, 1] is the one random number. fundamentals/mcl/resampling.py draws it as 1 - rng.random().
    """
    return (s + np.arange(n)) / n


@app.function
def systematic_indices(w, s, n):
    """For each pointer u_j the particle i with c_{i-1} < u_j <= c_i, where c_i = w_1 + ... + w_i.

    The tolerance 1e-12 keeps a pointer that sits exactly on a slice end in that slice, despite round-off.
    """
    w = np.asarray(w, dtype=float)
    c = np.cumsum(w / w.sum())
    c[-1] = 1.0
    picks = np.searchsorted(c + 1e-12, systematic_pointers(s, n), side="left")
    return np.minimum(picks, len(c) - 1)


@app.function
def systematic_counts(w, s, n):
    """N_i: the number of copies of each old particle after systematic resampling."""
    return np.bincount(systematic_indices(w, s, n), minlength=len(w))


@app.function
def low_variance_loop(w, s, n):
    """Deck 09-pf-mcl p25 line by line, for the tests: one index walks along the cumulative weights."""
    w = np.asarray(w, dtype=float) / np.sum(w)
    i, c, picks = 0, w[0], []
    for j in range(n):
        u = (s + j) / n
        while u > c + 1e-12 and i < len(w) - 1:
            i += 1
            c += w[i]
        picks.append(i)
    return np.array(picks)


@app.function
def count_bounds(w, n):
    """floor(n w_i) and ceil(n w_i). The tolerance 1e-9 makes 4 x 0.25 give 1 and 1, not 0 and 1."""
    nw = n * np.asarray(w, dtype=float) / np.sum(w)
    lo = np.floor(nw + 1e-9)
    hi = np.where(nw - lo > 1e-9, lo + 1.0, lo)
    return lo.astype(int), hi.astype(int)


@app.function
def count_variance(w, n, scheme):
    """Exact Var(N_i) of the copies of particle i, as fundamentals/mcl/resampling.py `count_variance`.

    multinomial: N_i ~ Binomial(n, w_i), variance n w_i (1 - w_i).
    systematic: N_i = floor(n w_i) + a coin with P(1) = f_i = n w_i - floor(n w_i), variance f_i (1 - f_i).
    """
    w = np.asarray(w, dtype=float) / np.sum(w)
    if scheme == "multinomial":
        return n * w * (1.0 - w)
    nw = n * w
    f = np.clip(nw - np.floor(nw + 1e-9), 0.0, None)
    return f * (1.0 - f)


@app.function
def prob_no_copy(w, n, scheme):
    """P(N_i = 0): multinomial (1 - w_i)^n; systematic max(0, 1 - n w_i)."""
    w = np.asarray(w, dtype=float) / np.sum(w)
    if scheme == "multinomial":
        return (1.0 - w) ** n
    return np.clip(1.0 - n * w, 0.0, None)


@app.function
def binomial_pmf(k, n, p):
    """P(N = k) for N ~ Binomial(n, p): the copies of one particle under multinomial resampling."""
    return math.comb(n, k) * p**k * (1.0 - p) ** (n - k)


@app.function
def teach_back_case():
    """Likelihoods of the four particles of the teach-back question."""
    return np.array([3.0, 1.0, 0.0, 0.0])


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("After a measurement z, which weight does particle i get, and why?",
         "w^[i] is proportional to p(z | x^[i]). The weight is target over proposal, and the prior cancels."),
        ("Write the effective sample size and its range.",
         "n_eff = 1 / sum_i (w^[i])^2 for normalized weights. It lies between 1 (one particle holds all) and n (equal weights)."),
        ("When does a filter with selective resampling resample?",
         "When n_eff drops below a threshold, typically n/2 (deck 15-slam-gridrbpf p35). Each resampling throws particles away."),
        ("How does systematic resampling place its n pointers?",
         "One random number s in (0, 1]. u_1 = s/n and u_j = u_1 + (j - 1)/n. Each pointer copies the particle whose slice it hits."),
        ("How many copies does particle i get from systematic and from multinomial resampling?",
         "Systematic: floor(n w_i) or ceil(n w_i), variance f(1 - f) <= 1/4. Multinomial: Binomial(n, w_i), variance n w_i (1 - w_i)."),
        ("You halve the noise sigma of a sharp sensor. What happens to n_eff, and why?",
         "It falls by about half: fewer particles fit the narrower likelihood. "
         "For one Gaussian prior N(mu, v) and z = mu, n_eff/n tends to about sqrt(2) sigma / sqrt(v)."),
    ]


@app.function
def test_exact_posterior_matches_a_grid_integral():
    z, sigma = 5.5, 0.7
    x = np.linspace(-15.0, 25.0, 400_001)
    post = mixture_pdf(x, *door_prior()) * np.exp(log_likelihood(z, x, sigma))
    post /= np.trapezoid(post, x)
    mean = np.trapezoid(x * post, x)
    var = np.trapezoid((x - mean) ** 2 * post, x)
    exact = exact_posterior(z, sigma)
    exact_mean, exact_var = mixture_mean_var(*exact)
    assert abs(mean - exact_mean) < 1e-9 and abs(var - exact_var) < 1e-9
    assert np.max(np.abs(post - mixture_pdf(x, *exact))) < 1e-9


@app.function
def test_weighted_particles_estimate_the_posterior():
    # Self-normalized importance sampling with 400,000 particles. The delta method gives the standard
    # error se (about 0.002 m). Over 20 seeds |error| / se stayed below 2.3. A tolerance of 6 se
    # fails a correct estimator with a probability near 2e-9.
    z, sigma = 5.5, 0.7
    x = sample_prior(400_000, seed=11)
    w = importance_weights(x, z, sigma)
    exact_mean, _ = mixture_mean_var(*exact_posterior(z, sigma))
    se = math.sqrt(float(np.sum(w**2 * (x - exact_mean) ** 2)))
    assert se < 0.01
    assert abs(float(np.sum(w * x)) - exact_mean) < 6.0 * se


@app.function
def test_effective_sample_size_textbook_values():
    n = 7
    assert abs(effective_sample_size(np.ones(n)) - n) < 1e-12
    assert abs(effective_sample_size(np.eye(n)[2]) - 1.0) < 1e-12
    assert abs(effective_sample_size([0, 1, 1, 0, 1, 0, 0]) - 3.0) < 1e-12
    rng = np.random.default_rng(5)
    for _ in range(200):
        likelihoods = rng.random(n) ** 3
        neff = effective_sample_size(likelihoods)
        assert 1.0 - 1e-12 <= neff <= n + 1e-12
        assert abs(effective_sample_size(4.2 * likelihoods) - neff) < 1e-9
        # Kong, Liu and Wong (1994): n / (1 + cv^2), cv = coefficient of variation of the likelihoods.
        cv2 = np.var(likelihoods) / np.mean(likelihoods) ** 2
        assert abs(neff - n / (1.0 + cv2)) < 1e-9


@app.function
def test_neff_limit_matches_grid_integrals_and_many_particles():
    z, sigma = 4.0, 0.6
    x = np.linspace(-15.0, 25.0, 400_001)
    prior = mixture_pdf(x, *door_prior())
    likelihood = np.exp(log_likelihood(z, x, sigma))
    m1 = np.trapezoid(prior * likelihood, x)
    m2 = np.trapezoid(prior * likelihood**2, x)
    assert abs(neff_fraction_limit(z, sigma) - m1 * m1 / m2) < 1e-9
    # 1,000,000 particles: n_eff / n had a relative standard deviation of 0.14 % over 10 seeds.
    # A 2 % tolerance (14 standard deviations) fails a correct formula with a probability far below 1e-12.
    w = importance_weights(sample_prior(1_000_000, seed=2), z, sigma)
    assert abs(effective_sample_size(w) / 1_000_000 / neff_fraction_limit(z, sigma) - 1.0) < 0.02
    # Sharp sensor at door 1: the limit is about pi_1 sqrt(2) sigma / sqrt(v_1), so halving sigma halves it.
    pis, mus, variances = door_prior()
    for small in (0.01, 0.02):
        approx = pis[0] * math.sqrt(2.0) * small / math.sqrt(variances[0])
        assert abs(neff_fraction_limit(mus[0], small) / approx - 1.0) < 1e-3
    assert abs(neff_fraction_limit(mus[0], 0.02) / neff_fraction_limit(mus[0], 0.01) - 2.0) < 0.01


@app.function
def test_systematic_counts_are_floor_or_ceil_for_every_s():
    rng = np.random.default_rng(8)
    for _ in range(50):
        w = rng.random(6) ** 2
        n = int(rng.integers(1, 15))
        lo, hi = count_bounds(w, n)
        for s in np.linspace(0.001, 1.0, 400):
            counts = systematic_counts(w, s, n)
            assert counts.sum() == n
            assert np.all((counts >= lo) & (counts <= hi))


@app.function
def test_systematic_is_unbiased_with_the_exact_variance():
    # The counts are step functions of s. They stay constant between the breakpoints s = n c_i - j,
    # so a sum over the pieces gives the exact mean, variance and P(no copy) for s ~ U(0, 1].
    rng = np.random.default_rng(9)
    for _ in range(100):
        w = rng.random(5) ** 2
        n = int(rng.integers(1, 13))
        wn = w / w.sum()
        breaks = ((n * np.cumsum(wn))[:, None] - np.arange(n)[None, :]).ravel()
        breaks = np.sort(np.concatenate([[0.0, 1.0], breaks[(breaks > 0.0) & (breaks < 1.0)]]))
        mids, lengths = (breaks[1:] + breaks[:-1]) / 2.0, np.diff(breaks)
        counts = np.array([systematic_counts(w, s, n) for s in mids])
        mean = lengths @ counts
        assert np.allclose(mean, n * wn, atol=1e-9)
        assert np.allclose(lengths @ (counts - mean) ** 2, count_variance(w, n, "systematic"), atol=1e-9)
        assert np.allclose(lengths @ (counts == 0), prob_no_copy(w, n, "systematic"), atol=1e-9)
        # The orders that the text states. Variance: f(1 - f) is the smallest variance of any integer
        # with mean n w. No copy: max(0, 1 - n w) <= (1 - w)^n is Bernoulli's inequality.
        assert np.all(count_variance(w, n, "systematic") <= count_variance(w, n, "multinomial") + 1e-12)
        assert np.all(prob_no_copy(w, n, "systematic") <= prob_no_copy(w, n, "multinomial") + 1e-12)


@app.function
def test_vectorized_pointers_match_the_line_by_line_loop():
    rng = np.random.default_rng(4)
    for _ in range(500):
        w = rng.random(int(rng.integers(1, 9)))
        n = int(rng.integers(1, 20))
        s = float(1.0 - rng.random())
        assert np.array_equal(systematic_indices(w, s, n), low_variance_loop(w, s, n))
    # Equal weights: systematic resampling keeps every particle exactly once, for every s.
    for s in np.linspace(0.01, 1.0, 100):
        assert np.array_equal(systematic_counts(np.ones(10), s, 10), np.ones(10, dtype=int))


@app.function
def test_multinomial_counts_match_the_closed_forms_by_monte_carlo():
    # 200,000 rounds of n independent spins of the wheel (deck 09-pf-mcl p24).
    # The variance estimates have relative standard errors below 0.6 %; the 3 % tolerance is 5 of them.
    # The frequencies have standard errors below 0.0012; the 0.006 tolerance is 5 of them.
    # A correct formula fails one of the 13 checks with a probability below 1e-6.
    rng = np.random.default_rng(6)
    w, n = np.array([0.5, 0.3, 0.15, 0.05]), 4
    c = np.cumsum(w)
    c[-1] = 1.0
    picks = np.searchsorted(c, 1.0 - rng.random((200_000, n)), side="left")
    counts = np.stack([(picks == i).sum(axis=1) for i in range(len(w))], axis=1)
    assert np.allclose(counts.var(axis=0) / count_variance(w, n, "multinomial"), 1.0, atol=0.03)
    assert np.allclose((counts == 0).mean(axis=0), prob_no_copy(w, n, "multinomial"), atol=0.006)
    for k in range(n + 1):
        assert abs(float((counts[:, 0] == k).mean()) - binomial_pmf(k, n, w[0])) < 0.006


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Particle filter: weights, resampling, effective sample size

    A robot in a corridor does not know where it stands. A particle filter keeps many guesses of its position: the particles.
    A measurement weights each particle, and resampling copies the good ones. This notebook lets you move every number of both steps.

    | Where this idea lives in the repository | File |
    |---|---|
    | Particle filter exercise, Freiburg sheet 06 | [`mobile_robotics/sheet06_discrete_pf/`](../../mobile_robotics/sheet06_discrete_pf/README.md) |
    | Four resampling schemes, $n_{\text{eff}}$ and exact count variances | [`fundamentals/mcl/resampling.py`](../../fundamentals/mcl/resampling.py) |
    | Monte Carlo localization lesson, stage 5: resampling | [`fundamentals/mcl/README.md`](../../fundamentals/mcl/README.md) |

    Notation: $x^{[i]}$ is particle $i$, $z$ the measurement, $w^{[i]}$ the normalized weight, $n$ the number of particles.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _pis, _mus, _vs = door_prior()
    mo.md(rf"""
    ## 1. Weights: the measurement grades each particle

    Before the measurement, the particles follow the prior. Here the robot stands at one of two doors, at {_mus[0]:.1f} m or {_mus[1]:.1f} m.
    A sensor reads the position $z$ with Gaussian noise $\sigma$. Each particle gets a weight from its likelihood:
    $w^{{[i]}} \propto p(z \mid x^{{[i]}})$. The weights sum to 1.
    Particles and weights together approximate the posterior $p(x \mid z) \propto p(z \mid x)\, p(x)$.
    Sources: deck `09-pf-mcl` p16 of the Freiburg course and Thrun et al. 2005, Table 4.3.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    sensor = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"w^{[i]} \propto p(z \mid x^{[i]}) \propto "
                r"\exp\!\Big(-\frac{(\note{zz}{\tangle{z}} - x^{[i]})^2}{2 \cdot \note{ss}{\tangle{sig}}^2}\Big)"
            ),
            parameters={
                "z": {"value": 6.5, "min_value": 0.0, "max_value": 10.0, "step": 0.1, "digits": 1, "color": DATA},
                "sig": {"value": 0.7, "min_value": 0.1, "max_value": 5.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "zz": {"text": "what the sensor reads, in meters", "side": "top"},
                "ss": {"text": "sensor noise: standard deviation in meters", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (sensor,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sensor):
    _z, _sig = sensor.values["z"], sensor.values["sig"]
    _v0 = sensor.committed_values
    _x = corridor_particles()
    weights1 = importance_weights(_x, _z, _sig)
    neff1 = effective_sample_size(weights1)
    post1 = exact_posterior(_z, _sig)
    mean_exact1, _ = mixture_mean_var(*post1)
    mean_hat1 = float(np.sum(weights1 * _x))
    _lo, _hi = min(0.0, float(_x.min()) - 0.2), max(10.0, float(_x.max()) + 0.2)
    _grid = np.linspace(_lo, _hi, 481)

    # Top: the stems sit on the likelihood curve, scaled so that the curve passes through every stem top.
    _log = log_likelihood(_z, _x, _sig)
    _scale = 1.0 / float(np.sum(np.exp(_log - _log.max())))
    _curve_y = np.exp(log_likelihood(_z, _grid, _sig) - _log.max()) * _scale
    _weight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [lo, hi], label: "position x (m)" },
            y: { domain: [0, ymax], grid: true, label: "weight w" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([zpos], { stroke: "#147a68", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 1.5, clip: true }),
                Plot.ruleX(stems, { x: "x", y1: 0, y2: "w", stroke: "#a23b78", strokeWidth: 1.5 }),
                Plot.dot(stems, { x: "x", y: "w", fill: "#a23b78", r: 2 }),
                Plot.dot(stems, { x: "x", y: 0, fill: "#246bce", r: 2.2 }),
            ],
        })
        """,
        variables={
            "curve": [{"x": float(g), "y": float(y)} for g, y in zip(_grid, _curve_y)],
            "stems": [{"x": float(a), "w": float(b)} for a, b in zip(_x, weights1)],
            "zpos": float(_z),
            "lo": _lo,
            "hi": _hi,
            "ymax": 1.15 * float(weights1.max()),
        },
        width=640,
        height=230,
    )

    # Bottom: the weighted particles as a histogram density against the exact posterior.
    _bw = 0.5
    _edges = np.arange(math.floor(_lo / _bw) * _bw, _hi + _bw, _bw)
    _density = np.histogram(_x, bins=_edges, weights=weights1)[0] / _bw
    _bars = [{"x1": float(a), "x2": float(b), "y": float(d), "series": "weighted particles"}
             for a, b, d in zip(_edges[:-1], _edges[1:], _density)]
    _lines = [{"x": float(g), "y": float(p), "series": "prior"} for g, p in zip(_grid, mixture_pdf(_grid, *door_prior()))]
    _lines += [{"x": float(g), "y": float(p), "series": "exact posterior"} for g, p in zip(_grid, mixture_pdf(_grid, *post1))]
    _before = mixture_pdf(_grid, *exact_posterior(_v0["z"], _v0["sig"]))
    _belief_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [lo, hi], label: "position x (m)" },
            y: { grid: true, label: "density" },
            color: { legend: true, domain: ["prior", "weighted particles", "exact posterior"],
                     range: ["#246bce", "#a23b78", "#222222"] },
            marks: [
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "y", fill: "series", fillOpacity: 0.5, inset: 0.5 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(lines, { x: "x", y: "y", stroke: "series", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "bars": _bars,
            "lines": _lines,
            "before": [{"x": float(g), "y": float(p)} for g, p in zip(_grid, _before)],
            "lo": _lo,
            "hi": _hi,
        },
        width=640,
        height=260,
    )
    mo.vstack(
        [
            sensor,
            _weight_plot,
            _belief_plot,
            mo.md(
                rf"""
                Top: the {len(_x)} particles (blue dots) and their weights $w^{{[i]}}$ (magenta stems).
                The teal curve is $p(z \mid x)$, scaled to pass through every stem top.
                Bottom: the prior (blue), the weighted particles in bins of {_bw:.1f} m (magenta) and the exact posterior (black).
                The dashed gray curve is the exact posterior before your last drag.
                Weighted mean of the particles: ${mean_hat1:.2f}$ m. Exact posterior mean: ${mean_exact1:.2f}$ m.
                """
            ),
        ],
        gap=0.6,
    )
    return mean_exact1, mean_hat1, neff1, post1, weights1


@app.cell(hide_code=True)
def _(mean_exact1, mean_hat1, mo, neff1, post1, sensor, weights1):
    _n = len(weights1)
    _limit = neff_fraction_limit(sensor.values["z"], sensor.values["sig"])
    mo.md(rf"""
    **Analogy.** A game of hot and cold. Each particle is one guess, and the sensor calls out how hot each guess is.
    The weight is that heat, scaled so that all heats add up to 1.

    **Do.** Predict first, then drag to check:

    1. Drag $z$ onto the left door. Which stems grow?
    2. Drag $\sigma$ to its smallest value. Does $n_{{\text{{eff}}}}$ rise or fall?
    3. Put $z$ midway between the doors and keep $\sigma$ small. How many particles still count?

    **Observe.** Now the largest weight is {weights1.max():.3f}, {weights1.max() * _n:.1f} times the equal share $1/n$.
    The effective sample size is $n_{{\text{{eff}}}} = {neff1:.1f}$ of $n = {_n}$. Section 2 explains it.
    For many particles, $n_{{\text{{eff}}}}/n$ tends to {_limit:.3f} at this $z$ and $\sigma$. This cloud gives {neff1 / _n:.3f}.
    The exact posterior puts {100 * post1[0][0]:.1f} % of its mass at the left door.
    The weighted mean misses the exact posterior mean by {abs(mean_hat1 - mean_exact1):.3f} m.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Effective sample size: how many particles still count

    After a sharp measurement, a few particles hold most of the weight. The others cost compute time but add almost nothing.
    The effective sample size $n_{\text{eff}} = 1/\sum_i (w^{[i]})^2$ counts the particles that still count (deck `15-slam-gridrbpf` p34).
    It equals $n$ for equal weights and 1 when one particle holds all the weight.
    Below, you set the likelihoods $p(z \mid x^{[i]})$ of four particles. The formula divides them by their sum first.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, WEIGHT, mo):
    _like = {"min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "pixels_per_step": 3, "color": WEIGHT}
    likes = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"n_{\text{eff}} = \frac{1}{\sum_{i=1}^{4} \big(w^{[i]}\big)^2}, \qquad w \propto \big("
                r"\note{la}{\tangle{a}},\ \note{lb}{\tangle{b}},\ \note{lc}{\tangle{c}},\ \note{ld}{\tangle{d}}\big)"
            ),
            parameters={
                "a": {"value": 1.0, **_like},
                "b": {"value": 0.6, **_like},
                "c": {"value": 0.3, **_like},
                "d": {"value": 0.1, **_like},
            },
            notes={
                "la": {"text": "likelihood of particle 1", "side": "top"},
                "lb": {"text": "likelihood of particle 2", "side": "bottom"},
                "lc": {"text": "likelihood of particle 3", "side": "top"},
                "ld": {"text": "likelihood of particle 4", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (likes,)


@app.cell(hide_code=True)
def _(ObservablePlot, likes, mo):
    _l = np.array([likes.values[k] for k in "abcd"])
    _l0 = np.array([likes.committed_values[k] for k in "abcd"])
    weights2 = _l / _l.sum()
    neff2 = effective_sample_size(weights2)
    _n = len(weights2)
    _bars_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "band", label: "particle", padding: 0.35 },
            y: { domain: [0, 1], grid: true, label: "weight w" },
            marks: [
                Plot.barY(rows, { x: "particle", y: "w", fill: "#a23b78" }),
                Plot.barY(before, { x: "particle", y: "w", fill: "none", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleY([equal], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.ruleY([inverse], { stroke: "#222222", strokeWidth: 1.5 }),
                Plot.text([{ y: equal, t: "1/n" }], { y: "y", text: "t", frameAnchor: "left", dy: -7, fill: "#666666" }),
                Plot.text([{ y: inverse, t: "1/n_eff" }], { y: "y", text: "t", frameAnchor: "right", dy: -7, fill: "#222222" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "rows": [{"particle": str(i + 1), "w": float(v)} for i, v in enumerate(weights2)],
            "before": [{"particle": str(i + 1), "w": float(v)} for i, v in enumerate(_l0 / _l0.sum())],
            "equal": 1.0 / _n,
            "inverse": 1.0 / neff2,
        },
        width=640,
        height=240,
    )
    _gauge_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [1, nmax], ticks: nmax, label: "effective sample size" },
            y: { domain: [0, 1], axis: null },
            marks: [
                Plot.ruleY([0.4], { stroke: "#e4e1db", strokeWidth: 12 }),
                Plot.ruleX([nmax / 2], { y1: 0.1, y2: 0.7, stroke: "#6f5cbd", strokeWidth: 2, strokeDasharray: "4,3" }),
                Plot.text([{ x: nmax / 2, t: "n/2: resample below" }], { x: "x", y: 0.88, text: "t", fill: "#6f5cbd" }),
                Plot.dot([{ x: before }], { x: "x", y: 0.4, r: 7, stroke: "#888888", strokeDasharray: "2,2", fill: "none" }),
                Plot.dot([{ x: neff }], { x: "x", y: 0.4, r: 7, fill: "#222222" }),
            ],
        })
        """,
        variables={"nmax": _n, "neff": neff2, "before": effective_sample_size(_l0)},
        width=640,
        height=110,
    )
    mo.vstack(
        [
            likes,
            _bars_plot,
            _gauge_plot,
            mo.md(
                rf"""
                Magenta bars: the weights $w^{{[i]}}$. Dashed outlines: the weights before your last drag.
                The dotted line marks the equal share $1/n$. The black line marks $\sum_i (w^{{[i]}})^2 = 1/n_{{\text{{eff}}}}$.
                The scale shows $n_{{\text{{eff}}}} = {neff2:.2f}$ between 1 and $n = {_n}$, with the threshold $n/2$ in purple.
                """
            ),
        ],
        gap=0.6,
    )
    return neff2, weights2


@app.cell(hide_code=True)
def _(mo, neff2, weights2):
    _n = len(weights2)
    _w = ", ".join(f"{v:.2f}" for v in weights2)
    _decision = "resample" if neff2 < _n / 2 else "skip resampling"
    mo.md(rf"""
    **Analogy.** Four friends share a pizza. If each eats a quarter, the pizza feeds four people.
    If one friend eats almost all of it, the pizza feeds about one person. $n_{{\text{{eff}}}}$ counts the people it feeds.

    **Do.** Predict first, then drag to check:

    1. Make all four likelihoods equal. What is $n_{{\text{{eff}}}}$?
    2. Drag three likelihoods to their smallest value. What is $n_{{\text{{eff}}}}$ now?
    3. Put two likelihoods at the top and two at the bottom. Predict $n_{{\text{{eff}}}}$.

    **Observe.** Now $w = ({_w})$, $\sum_i (w^{{[i]}})^2 = {float(np.sum(weights2**2)):.3f}$ and $n_{{\text{{eff}}}} = {neff2:.2f}$.
    The black line sits at $1/n_{{\text{{eff}}}}$: the weight of each particle if $n_{{\text{{eff}}}}$ equal particles shared all the weight.
    A filter with the rule $n_{{\text{{eff}}}} < n/2$ would {_decision} now (deck `15-slam-gridrbpf` p35).
    Scaling all four likelihoods by one factor leaves $n_{{\text{{eff}}}}$ unchanged: the formula normalizes first.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Systematic resampling: one random number, $n$ pointers

    Resampling draws $n$ new particles from the old ones (deck `09-pf-mcl` p23). Particle $i$ should get $n\,w^{[i]}$ copies on average.
    Lay the weights end to end on $(0, 1]$: particle $i$ owns the slice $(c_{i-1}, c_i]$, with $c_i = \sum_{k \le i} w^{[k]}$.
    Systematic resampling draws one random number $s \in (0, 1]$. It sets $n$ pointers, $1/n$ apart:
    $u_j = u_1 + (j-1)/n$ with $u_1 = s/n$. Each pointer copies the particle whose slice it hits.
    Sources: deck `09-pf-mcl` p24-25 and Thrun et al. 2005, Table 4.4. Here it resamples the four particles of section 2.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    spin = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"u_j = u_1 + \frac{j - 1}{\note{nn}{\tangle{n}}}, \qquad "
                r"u_1 = \frac{\note{ss}{\tangle{s}}}{\tangle{n}}, \qquad j = 1, \dots, \tangle{n}"
            ),
            parameters={
                "n": {"value": 4, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": MODEL},
                "s": {"value": 0.5, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2,
                      "pixels_per_step": 3, "color": DATA},
            },
            notes={
                "nn": {"text": "number of new particles", "side": "bottom"},
                "ss": {"text": "one random number in $(0, 1]$", "side": "top"},
            },
            theme="light",
        )
    )
    return (spin,)


@app.cell(hide_code=True)
def _(ObservablePlot, likes, mo, spin):
    _l = np.array([likes.values[k] for k in "abcd"])
    weights3 = _l / _l.sum()
    n3 = int(round(spin.values["n"]))
    _s = spin.values["s"]
    _n0, _s0 = int(round(spin.committed_values["n"])), spin.committed_values["s"]
    counts3 = systematic_counts(weights3, _s, n3)
    _counts0 = systematic_counts(weights3, _s0, _n0)
    _lo, _hi = count_bounds(weights3, n3)
    _c = np.cumsum(weights3)
    _starts = np.concatenate([[0.0], _c[:-1]])
    _slices = [
        {"a": float(a), "b": float(b), "mid": float((a + b) / 2), "label": str(i + 1) if b - a > 0.03 else "",
         "op": 0.55 if i % 2 == 0 else 0.3}
        for i, (a, b) in enumerate(zip(_starts, _c))
    ]
    _strip_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 1], label: "cumulative weight" },
            y: { domain: [0, 1.4], axis: null },
            marks: [
                Plot.rect(slices, { x1: "a", x2: "b", y1: 0, y2: 1, fill: "#a23b78", fillOpacity: "op",
                                    stroke: "white", strokeWidth: 2 }),
                Plot.ruleX(before, { x: "u", y1: 0, y2: 1.15, stroke: "#888888", strokeDasharray: "3,3" }),
                Plot.ruleX(now, { x: "u", y1: 0, y2: 1.15, stroke: "#147a68", strokeWidth: 2 }),
                Plot.dot(now, { x: "u", y: 1.25, symbol: "triangle", rotate: 180, r: 5, fill: "#147a68" }),
                Plot.text(slices, { x: "mid", y: 0.5, text: "label", fill: "#222222", fontSize: 14,
                                    stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={
            "slices": _slices,
            "now": [{"u": float(u)} for u in systematic_pointers(_s, n3)],
            "before": [{"u": float(u)} for u in systematic_pointers(_s0, _n0)],
        },
        width=640,
        height=150,
    )
    _ymax = int(max(_hi.max(), _counts0.max(), 1)) + 1
    _counts_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "band", label: "particle", padding: 0.35 },
            y: { domain: [0, ymax], ticks: yticks, grid: true, label: "copies N" },
            marks: [
                Plot.barY(rows, { x: "particle", y1: "lo", y2: "hi", fill: "#a23b78", fillOpacity: 0.15 }),
                Plot.barY(rows, { x: "particle", y: "count", fill: "#444444", insetLeft: 14, insetRight: 14 }),
                Plot.tickY(rows, { x: "particle", y: "nw", stroke: "#a23b78", strokeWidth: 3 }),
                Plot.tickY(before, { x: "particle", y: "count", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 1.5 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "rows": [
                {"particle": str(i + 1), "count": int(c), "nw": float(n3 * w), "lo": int(a), "hi": int(b)}
                for i, (c, w, a, b) in enumerate(zip(counts3, weights3, _lo, _hi))
            ],
            "before": [{"particle": str(i + 1), "count": int(c)} for i, c in enumerate(_counts0)],
            "ymax": _ymax,
            "yticks": list(range(_ymax + 1)),
        },
        width=640,
        height=230,
    )
    _u = ", ".join(f"{u:.3f}" for u in systematic_pointers(_s, n3))
    _copies = ", ".join(str(int(c)) for c in counts3)
    mo.vstack(
        [
            spin,
            _strip_plot,
            _counts_plot,
            mo.md(
                rf"""
                Top: the slices of the four particles on $(0, 1]$ and the {n3} pointers (teal). Dashed gray: the pointers before your last drag.
                Bottom: the copies $N_i$ (dark gray), the mean $n\,w^{{[i]}}$ (magenta tick) and the band from $\lfloor n w^{{[i]}} \rfloor$ to $\lceil n w^{{[i]}} \rceil$.
                Pointers now: $u = ({_u})$. Copies: $N = ({_copies})$.
                """
            ),
        ],
        gap=0.6,
    )
    return counts3, n3, weights3


@app.cell(hide_code=True)
def _(counts3, mo, n3, weights3):
    _lo, _hi = count_bounds(weights3, n3)
    _inside = bool(np.all((counts3 >= _lo) & (counts3 <= _hi)))
    _var_sys = count_variance(weights3, n3, "systematic")
    _var_mult = count_variance(weights3, n3, "multinomial")
    mo.md(rf"""
    **Analogy.** A roulette wheel with one slot per particle; each slot is as wide as its weight (deck `09-pf-mcl` p24).
    Multinomial resampling spins the wheel $n$ times. Systematic resampling spins it once, with $n$ pointers at equal spacing.

    **Do.** Predict first, then drag to check:

    1. Read $n\,w^{{[i]}}$ in the table below. Predict the copies of each particle, then drag $s$ across its range.
    2. Set $n$ to 1. Which particle does the single pointer pick as $s$ moves?
    3. Raise $n$. Can a particle with $n\,w^{{[i]}} \ge 1$ ever get no copy?

    **Observe.** Every count lies between $\lfloor n w^{{[i]}} \rfloor$ and $\lceil n w^{{[i]}} \rceil$: {"yes" if _inside else "no"}.
    Summed over the particles, the count variance is {_var_sys.sum():.2f} for systematic and {_var_mult.sum():.2f} for multinomial resampling.
    In the last two columns, systematic resampling never loses a particle more often than multinomial resampling.
    The table gives the numbers of each particle for the current $n$.
    """)
    return


@app.cell(hide_code=True)
def _(counts3, mo, n3, weights3):
    _rows = zip(
        weights3,
        counts3,
        count_variance(weights3, n3, "systematic"),
        count_variance(weights3, n3, "multinomial"),
        prob_no_copy(weights3, n3, "systematic"),
        prob_no_copy(weights3, n3, "multinomial"),
    )
    # Built line by line, not in an indented f-string: mo.md would read indented table rows as code.
    _table = "\n".join(
        [
            "| Particle | $n\\,w^{[i]}$ | Copies now | Var, systematic | Var, multinomial | P(no copy), systematic | P(no copy), multinomial |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        + [
            f"| {i + 1} | {n3 * w:.2f} | {int(c)} | {a:.3f} | {b:.3f} | {p:.3f} | {q:.3f} |"
            for i, (w, c, a, b, p, q) in enumerate(_rows)
        ]
    )
    mo.md(_table)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why the weight is the likelihood": mo.md(r"""
            The particles come from the prior $p(x)$, the proposal. In a filter, the prior is the predicted belief $\overline{bel}(x_t)$.
            Expectations under the posterior, the target, need a correction factor:

            $$\mathbb{E}_{p(x \mid z)}[f] = \int f(x)\, \frac{p(x \mid z)}{p(x)}\, p(x)\, dx \approx \sum_i w^{[i]} f(x^{[i]}), \qquad w^{[i]} \propto \frac{p(x^{[i]} \mid z)}{p(x^{[i]})}.$$

            Bayes rule gives $p(x \mid z) = \eta\, p(z \mid x)\, p(x)$. The prior cancels, so $w^{[i]} \propto p(z \mid x^{[i]})$.
            The normalization removes $\eta$. The weight is target over proposal (deck `09-pf-mcl` p22).

            `test_exact_posterior_matches_a_grid_integral` checks the two-door posterior on a fine grid.
            `test_weighted_particles_estimate_the_posterior` checks the weighted mean of 400,000 particles against it.
            """),
            "Derivation: the range of the effective sample size": mo.md(r"""
            The weights sum to 1 and each $w^{[i]} \le 1$. So $\sum_i (w^{[i]})^2 \le \sum_i w^{[i]} = 1$, and $n_{\text{eff}} \ge 1$.
            Equality needs one weight equal to 1. The Cauchy-Schwarz inequality gives the upper bound:

            $$1 = \Big(\sum_{i=1}^{n} 1 \cdot w^{[i]}\Big)^2 \le n \sum_{i=1}^{n} \big(w^{[i]}\big)^2 \quad\Longrightarrow\quad n_{\text{eff}} \le n.$$

            Equality needs equal weights. With $k$ weights $1/k$ and the rest 0, the sum of squares is $1/k$, so $n_{\text{eff}} = k$.

            For raw likelihoods $\ell_i$, $n_{\text{eff}} = n / (1 + \mathrm{cv}^2)$, with $\mathrm{cv}$ the coefficient of variation of the $\ell_i$.
            This form comes from Kong, Liu and Wong (1994). `test_effective_sample_size_textbook_values` checks all of these.
            """),
            "Derivation: a sharper sensor shrinks the effective sample size": mo.md(r"""
            Write $\ell_i = \exp\!\big(-(z - x^{[i]})^2 / (2\sigma^2)\big)$. Then $n_{\text{eff}}/n = \bar\ell^{\,2} / \overline{\ell^2}$: the squared mean over the mean square.
            For many particles, both means become expectations under the prior. One door $\mathcal{N}(\mu, v)$ gives two Gaussian integrals:

            $$\mathbb{E}[\ell] = \sqrt{\frac{\sigma^2}{\sigma^2 + v}}\, \exp\!\Big(-\frac{(z-\mu)^2}{2(\sigma^2 + v)}\Big), \qquad \mathbb{E}[\ell^2] = \sqrt{\frac{\sigma^2}{\sigma^2 + 2v}}\, \exp\!\Big(-\frac{(z-\mu)^2}{\sigma^2 + 2v}\Big).$$

            The two doors add, each with its prior weight $\pi_k$. For one door and $z = \mu$, the limit is $\sigma\sqrt{\sigma^2 + 2v}/(\sigma^2 + v)$.
            For small $\sigma$ this is about $\sqrt{2}\,\sigma/\sqrt{v}$: halve the sensor noise, and $n_{\text{eff}}$ halves too.
            With $z$ at door $k$, the other door adds almost nothing, so the two-door limit is about $\pi_k$ times this.

            `test_neff_limit_matches_grid_integrals_and_many_particles` checks the formula with grid integrals and with 1,000,000 particles.
            """),
            "Derivation: systematic counts are floor or ceiling": mo.md(r"""
            Particle $i$ owns the slice $(c_{i-1}, c_i]$ of length $w^{[i]}$. The pointers form a grid with spacing $1/n$.
            A slice of length $w^{[i]}$ holds $\lfloor n w^{[i]} \rfloor$ or $\lceil n w^{[i]} \rceil$ grid points, wherever it sits.
            The random number $s$ shifts the grid uniformly, so the mean count is $n w^{[i]}$.
            So $N_i = \lfloor n w^{[i]} \rfloor + B_i$, with $B_i$ a coin that shows 1 with probability $f_i = n w^{[i]} - \lfloor n w^{[i]} \rfloor$.
            Hence $\operatorname{Var}(N_i) = f_i (1 - f_i) \le 1/4$.

            Multinomial resampling gives $N_i \sim \text{Binomial}(n, w^{[i]})$, with variance $n w^{[i]} (1 - w^{[i]})$.
            Lower count variance does not make every estimate better. The counts of neighbors depend on each other (Douc, Cappé and Moulines 2005).

            Tests: `test_systematic_counts_are_floor_or_ceil_for_every_s`, `test_systematic_is_unbiased_with_the_exact_variance`,
            `test_vectorized_pointers_match_the_line_by_line_loop`, `test_multinomial_counts_match_the_closed_forms_by_monte_carlo`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _l = teach_back_case()
    _n = len(_l)
    _w = _l / _l.sum()
    _neff = effective_sample_size(_w)
    _lo, _ = count_bounds(_w, _n)
    _p = binomial_pmf(int(_lo[0]), _n, float(_w[0]))
    _likes = ", ".join(f"{v:g}" for v in _l)
    _weights = ", ".join(f"{v:g}" for v in _w)
    _products = ", ".join(f"{v:g}" for v in _n * _w)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** Explain to a friend what $n_{{\text{{eff}}}}$ measures. Then take {_n} particles with the likelihoods $({_likes})$.
            Compute $n_{{\text{{eff}}}}$. Does the rule $n_{{\text{{eff}}}} < n/2$ resample? Which copies does systematic resampling give?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The weights are $({_weights})$, so $\sum_i (w^{{[i]}})^2 = {float(np.sum(_w**2)):g}$ and $n_{{\text{{eff}}}} = {_neff:g}$.
                    The cloud acts like {_neff:g} particles. That is below $n/2 = {_n / 2:g}$, so the filter resamples.
                    The products $n\,w^{{[i]}} = ({_products})$ are whole numbers. Systematic resampling gives exactly these copies, for every $s$.
                    Multinomial resampling gives particle 1 exactly {int(_lo[0])} copies only with probability {_p:.2f}.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the range of $n_{\text{eff}}$.
            Then read deck `09-pf-mcl` p22-25 and deck `15-slam-gridrbpf` p32-35 of the Freiburg course (private copy).
            Thrun et al. 2005, section 4.3, covers the same ground.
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
