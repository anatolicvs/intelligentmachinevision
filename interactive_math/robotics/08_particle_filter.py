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
    """floor(n w_i) and ceil(n w_i), with a tolerance 1e-9 for round-off.

    Section 3 normalizes the likelihoods (0.01, 0.01, 0.01, 0.07) first. For n = 10 this gives n w = 0.9999999999999999
    for the first three particles. Without the tolerance, floor and ceil would give 0 and 1, not 1 and 1.
    """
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
def nearest_slider_likelihoods(likelihoods):
    """Section 2 slider values for raw likelihoods: scaled so that the largest is 1, rounded to the slider step 0.01
    and clipped to the slider range [0.01, 1]. The sliders cannot show a likelihood of 0."""
    l = np.asarray(likelihoods, dtype=float)
    return np.clip(np.round(l / l.max(), 2), 0.01, 1.0)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them.

    The answers are plain text for the Anki deck. Write (w^[i])², not (w^[i])^2: mo.md reads ^...^ as a superscript.
    """
    return [
        ("After a measurement z, which weight does particle i get, and why?",
         "$w^{[i]}$ is proportional to p(z | $x^{[i]}$). The weight is target over proposal, and the prior cancels."),
        ("Write the effective sample size and its range.",
         "$n_{\\mathrm{eff}}$ = 1 / $\\sum_{i}$ ($w^{[i]}$)² for normalized weights. It lies between 1 (one particle holds all) and n (equal weights)."),
        ("When does a filter with selective resampling resample?",
         "When $n_{\\mathrm{eff}}$ drops below a threshold, typically n/2 (deck 15-slam-gridrbpf p35). "
         "Resampling can lose important particles: the particle depletion problem (p33). So the filter resamples only when it must."),
        ("How does systematic resampling place its n pointers?",
         "One random number s in (0, 1]. $u_{1}$ = s/n and $u_{j}$ = $u_{1}$ + (j - 1)/n. Each pointer copies the particle whose slice it hits."),
        ("How many copies does particle i get from systematic and from multinomial resampling?",
         "Systematic: floor(n $w^{[i]}$) or ceil(n $w^{[i]}$), with variance f(1 - f) <= 1/4 and f = n $w^{[i]}$ - floor(n $w^{[i]}$). "
         "Multinomial: Binomial(n, $w^{[i]}$), with variance n $w^{[i]}$ (1 - $w^{[i]}$)."),
        ("You halve the noise sigma of a sharp sensor. What happens to $n_{\\mathrm{eff}}$, and why?",
         "It falls: fewer particles fit the narrower likelihood. "
         "For many particles and small sigma, $n_{\\mathrm{eff}}$/n is about 2 sqrt(pi) sigma p(z), with p the prior density. "
         "So $n_{\\mathrm{eff}}$ about halves if z sits near a peak of the prior and $n_{\\mathrm{eff}}$ >> 1. "
         "Between two peaks it can fall by more, but it never drops below 1."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Bayes: multiply the evidence",
         "Bayes rule: the posterior density is the prior density times the likelihood, scaled to area 1."),
        ("T2", "Weight: target over proposal",
         "The importance weight of a sample is the target density divided by the proposal density at that sample."),
        ("T3", "Normalized weights sum to 1",
         "Normalized weights are nonnegative numbers that sum to 1."),
        ("T4", "A uniform number hits slices",
         "A uniform random number in (0, 1] falls into a slice of length w with probability w."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("W", "Weight equals the likelihood", ["T1", "T2"]),
        ("N", "n_eff: particles that still count", ["W", "T3"]),
        ("R", "Resample when n_eff below n/2", ["N"]),
        ("S", "Systematic: floor or ceiling copies", ["R", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "You average n independent samples. How does the error of the mean shrink as n grows?",
         "Like 1 over sqrt(n)", ["Like 1 over n", "It does not shrink"],
         r"The variance of a mean of $n$ independent samples is $\sigma^2/n$, so its error is $\sigma/\sqrt{n}$. "
         "Four times the samples halve the error, not quarter it. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        ("footing", "Samples x come from q, but you want a mean under p. Which weight does each sample get?",
         "p(x) / q(x)", ["q(x) / p(x)", "p(x) alone", "p(x) - q(x)"],
         r"Target over proposal: $\mathbb{E}_p[f] = \mathbb{E}_q[f\,p/q]$. "
         "The ratio q/p turns the correction upside down: it would favor the samples that q already makes often. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 3."),
        ("footing", "A belief p(x) meets a reading z with the sensor model p(z | x). What is the posterior, up to scale?",
         "p(z | x) times p(x)", ["p(z | x) plus p(x)", "p(z | x) alone", "p(x) alone"],
         r"Bayes rule multiplies: $p(x \mid z) = \eta\, p(z \mid x)\, p(x)$. "
         "With a sum, a position that the sensor rules out could keep weight. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 1."),
        (1, "The particles come from the prior. After a reading z, which weight does particle x get, up to scale?",
         "The likelihood p(z | x)", ["The posterior p(x | z)", "The prior density p(x)"],
         r"The weight is target over proposal (T2): $p(x \mid z)/p(x)$. "
         r"Bayes rule (T1) turns this into $\eta\, p(z \mid x)$. "
         "The posterior as weight forgets that the particles already follow the prior: the prior would count twice."),
        (1, "The sensor is sharp and z sits at a door. You halve sigma. What happens to $n_{\\mathrm{eff}}$ for many particles?",
         "It about halves", ["It falls to a quarter", "It stays the same", "It about doubles"],
         r"The sharp-sensor law gives $n_{\text{eff}}/n \approx 2\sqrt{\pi}\,\sigma\, p(z)$ (third derivation): "
         r"linear in $\sigma$. The answer a quarter follows the variance $\sigma^2$, not $\sigma$."),
        (2, "Four particles have the weights 0.5, 0.5, 0 and 0. What is $n_{\\mathrm{eff}}$?",
         "2", ["4", "1", "0.5"],
         r"$\sum_i (w^{[i]})^2 = 0.25 + 0.25 = 0.5$, so $n_{\text{eff}} = 1/0.5 = 2$. "
         "Two particles share all the weight. The answer 4 counts the particles, not their weight."),
        (2, "You multiply all four likelihoods by 3. What happens to $n_{\\mathrm{eff}}$?",
         "It stays the same", ["It triples", "It falls to a third"],
         r"The formula normalizes the likelihoods first (T3). One common factor cancels in $w^{[i]} = \ell_i / \sum_k \ell_k$. "
         "The answer 'it triples' reads $n_{\\mathrm{eff}}$ as a sum of likelihoods."),
        (3, "Ten new particles, and particle 2 has the weight 0.25. How many copies can systematic resampling give it?",
         "2 or 3", ["Any number from 0 to 10", "Always exactly 3"],
         r"$n\,w = 2.5$. A slice of length 0.25 holds 2 or 3 pointers of a grid with spacing 0.1 (fourth derivation). "
         "Any number from 0 to 10 is the multinomial answer: ten independent spins."),
        (3, "Ten new particles, and one has the weight 0.14. What is the chance that systematic resampling skips it?",
         "0", ["0.6", "0.22"],
         r"$n\,w = 1.4 \ge 1$: the slice is longer than the pointer spacing, so a pointer always hits it. "
         r"0.22 is $(1 - 0.14)^{10}$, the multinomial chance. 0.6 is the chance of the floor, 1 copy, not of 0 copies."),
    ]


@app.function
def quiz_options(card):
    """The options of a quiz card in a fixed mixed order: the right answer is not always first."""
    _, question, right, wrongs, _ = card
    options = [right, *wrongs]
    order = np.random.default_rng(sum(map(ord, question))).permutation(len(options))
    return [options[i] for i in order]


@app.function
def quiz_group(where):
    """(numbered question, options) for the quiz cards of `where`, in order."""
    cards = [c for c in quiz_cards() if c[0] == where]
    return [(f"{k}. {c[1]}", quiz_options(c)) for k, c in enumerate(cards, start=1)]


@app.function
def quiz_feedback(where, values):
    """(title, text) for each quiz question of `where`, given the chosen options (None: no answer yet)."""
    cards = [c for c in quiz_cards() if c[0] == where]
    out = []
    for k, (card, value) in enumerate(zip(cards, values), start=1):
        right, why = card[2], card[4]
        if value is None:
            out.append((f"Question {k}: answer first, then open", f"The answer: {right}. {why}"))
        elif value == right:
            out.append((f"Question {k}: right", why))
        else:
            out.append((f"Question {k}: not this one", f"The answer: {right}. {why}"))
    return out


@app.function
def map_mermaid():
    """The dependency map as Mermaid code: the given truths on top, the goal at the bottom."""
    lines = ["graph TD"]
    lines += [f'    {tid}(["{tid}: {label}"])' for tid, label, _ in given_truths()]
    for nid, label, parents in idea_map():
        lines.append(f'    {nid}["{label}"]')
        lines += [f"    {p} --> {nid}" for p in parents]
    return "\n".join(lines)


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
        # n / (1 + cv^2) is exact if cv^2 uses the 1/n variance (np.var with ddof=0), not the 1/(n - 1) variance.
        # Kong, Liu and Wong (1994) state the form as an approximation, with the variance of the weights under the proposal.
        cv2 = np.var(likelihoods, ddof=0) / np.mean(likelihoods) ** 2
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
    # 1,000,000 particles: the delta method gives n_eff / n a relative standard deviation of about 0.18 %.
    # The 2 % tolerance is about 11 standard deviations. With the normal approximation, a correct formula
    # fails with a probability far below 1e-12.
    w = importance_weights(sample_prior(1_000_000, seed=2), z, sigma)
    assert abs(effective_sample_size(w) / 1_000_000 / neff_fraction_limit(z, sigma) - 1.0) < 0.02
    # Sharp sensor at door 1: the limit is about pi_1 sqrt(2) sigma / sqrt(v_1), so at a door halving sigma halves it.
    pis, mus, variances = door_prior()
    for small in (0.01, 0.02):
        approx = pis[0] * math.sqrt(2.0) * small / math.sqrt(variances[0])
        assert abs(neff_fraction_limit(mus[0], small) / approx - 1.0) < 1e-3
    assert abs(neff_fraction_limit(mus[0], 0.02) / neff_fraction_limit(mus[0], 0.01) - 2.0) < 0.01


@app.function
def test_sharp_sensor_law_and_where_it_fails():
    # For sigma -> 0: E[l] -> sqrt(2 pi) sigma p(z) and E[l^2] -> sqrt(pi) sigma p(z), with p the prior density.
    # So n_eff / n -> 2 sqrt(pi) sigma p(z). The relative error is about (3/4) p''(z) / p(z) sigma^2.
    prior = door_prior()
    for z in (2.5, 4.0, 4.75, 7.0):
        law = 2.0 * math.sqrt(math.pi) * 1e-3 * float(mixture_pdf(z, *prior))
        assert abs(neff_fraction_limit(z, 1e-3) / law - 1.0) < 1e-4
    # Inside the slider range: halving sigma from 0.2 to 0.1 cuts the limit to 0.52 of its value at a door,
    # but to 0.40 midway between the doors, where p changes faster.
    door, mid = float(prior[1][0]), float(np.mean(prior[1]))
    assert abs(neff_fraction_limit(door, 0.1) / neff_fraction_limit(door, 0.2) - 0.52) < 0.01
    assert abs(neff_fraction_limit(mid, 0.1) / neff_fraction_limit(mid, 0.2) - 0.40) < 0.01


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
    # Round-off (docstring of count_bounds): section 3 normalizes (0.01, 0.01, 0.01, 0.07) first.
    # For n = 10, n w is then 0.9999999999999999, and floor alone would give 0 copies.
    likes = np.array([0.01, 0.01, 0.01, 0.07])
    w = likes / likes.sum()
    assert math.floor(10 * w[0] / w.sum()) == 0
    lo, hi = count_bounds(w, 10)
    assert lo.tolist() == [1, 1, 1, 7] and hi.tolist() == [1, 1, 1, 7]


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


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards().
    # Error of a mean: 20,000 seeded means of 16 and of 64 draws. Each sample standard deviation has a relative
    # standard error of about 0.5 %, the ratio about 0.7 %. A 5 % tolerance fails a correct law with p < 1e-11.
    rng = np.random.default_rng(12)
    spread = [float(np.std(rng.normal(0.0, 1.0, (20_000, n)).mean(axis=1))) for n in (16, 64)]
    assert abs(spread[0] / spread[1] - 2.0) < 0.1
    # Target over proposal: posterior / prior, normalized, is the normalized likelihood. Deterministic.
    x, z, sigma = corridor_particles(), 6.5, 0.7
    ratio = mixture_pdf(x, *exact_posterior(z, sigma)) / mixture_pdf(x, *door_prior())
    assert np.allclose(ratio / ratio.sum(), importance_weights(x, z, sigma), atol=1e-12)
    # Sharp sensor at a door: halving sigma about halves the limit of n_eff / n, not a quarter.
    mus = door_prior()[1]
    assert abs(neff_fraction_limit(mus[0], 0.01) / neff_fraction_limit(mus[0], 0.02) - 0.5) < 0.01
    assert abs(effective_sample_size([0.5, 0.5, 0.0, 0.0]) - 2.0) < 1e-12
    likes = np.array([1.0, 0.6, 0.3, 0.1])
    assert abs(effective_sample_size(3.0 * likes) - effective_sample_size(likes)) < 1e-12
    # Weight 0.25 of ten new particles: 2 or 3 copies for every s, both cases occur.
    w = np.array([0.4, 0.25, 0.2, 0.15])
    assert {int(systematic_counts(w, s, 10)[1]) for s in np.linspace(0.01, 1.0, 100)} == {2, 3}
    # Weight 0.14 of ten: systematic never skips it, multinomial skips it with 0.22, the floor (1 copy) has 0.6.
    w = np.array([0.14, 0.86])
    assert prob_no_copy(w, 10, "systematic")[0] == 0.0
    assert abs(prob_no_copy(w, 10, "multinomial")[0] - 0.22) < 0.005
    lo, hi = count_bounds(w, 10)
    assert (lo[0], hi[0]) == (1, 2) and abs((hi[0] - 10 * w[0]) - 0.6) < 1e-12


@app.function
def test_learning_design():
    seen = {t[0] for t in given_truths()}
    for nid, _, parents in idea_map():
        assert parents and all(p in seen for p in parents)
        seen.add(nid)
    for card in quiz_cards():
        options = quiz_options(card)
        assert card[2] in options and len(options) == 1 + len(card[3])
    assert sum(len(quiz_group(w)) for w in {c[0] for c in quiz_cards()}) == len(quiz_cards())


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # One color for each role, the same in every chapter (AUTHORING.md).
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
    A measurement weights each particle, and resampling copies the good ones.

    | Where this idea lives in the repository | File |
    |---|---|
    | Particle filter exercise, Freiburg sheet 06 | [`mobile_robotics/sheet06_discrete_pf/`](../../mobile_robotics/sheet06_discrete_pf/README.md) |
    | Four resampling schemes, $n_{\text{eff}}$ and exact count variances | [`fundamentals/mcl/resampling.py`](../../fundamentals/mcl/resampling.py) |
    | Monte Carlo localization lesson, stage 5: resampling | [`fundamentals/mcl/README.md`](../../fundamentals/mcl/README.md#stage-5-resampling-and-n_eff-sheet-06-ex-2c-l09-p23-25-l15-p31-36) |

    Notation: $x^{[i]}$ is particle $i$, $z$ the measurement, $w^{[i]}$ the normalized weight, $n$ the number of particles.
    In section 3, $n$ counts the new particles.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    footing_quiz = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group("footing")])
    mo.vstack(
        [
            mo.md(r"""
            ## Before you start

            These questions check what this notebook builds on. Pick an answer, then open its line below.
            A wrong answer names the notebook to read first.
            """),
            *footing_quiz,
        ]
    )
    return (footing_quiz,)


@app.cell(hide_code=True)
def _(footing_quiz, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback("footing", footing_quiz.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## What this notebook takes as given

            These facts hold without exceptions. Every idea below rests on them.
            """),
            mo.md("| Id | Fact |\n|---|:---|\n" + "\n".join(f"| {t} | {s} |" for t, _, s in given_truths())),
            mo.mermaid(map_mermaid()),
            mo.md(r"""
            Read the map from the top. An arrow means: the upper box is needed for the lower box.
            The bottom box is the goal of this notebook.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _pis, _mus, _vs = door_prior()
    mo.md(rf"""
    ## 1. Weights: the measurement grades each particle

    Here the robot stands at one of two doors, at {_mus[0]:.1f} m or {_mus[1]:.1f} m. The belief has two peaks.
    One Gaussian, as in the Kalman filter, cannot hold two peaks. So the filter keeps samples: the particles.
    Before the measurement, the particles follow the prior. A sensor reads the position $z$ with Gaussian noise $\sigma$.
    How should the reading change the particles? They come from the prior, but we want the posterior.
    The importance weight corrects that: target over proposal (T2). Bayes rule (T1) turns this ratio into the likelihood:
    $w^{{[i]}} \propto p(z \mid x^{{[i]}})$. The weights sum to 1.
    Particles and weights together approximate the posterior $p(x \mid z) \propto p(z \mid x)\, p(x)$.
    Sources: deck `09-pf-mcl` p16 of the Freiburg course and Thrun et al. 2005, Table 4.3.
    The effective sample size $n_{{\text{{eff}}}}$ tells how many particles still carry real weight. Section 2 gives its formula.

    Drag the colored numbers sideways. Click a number, type a value and press Enter.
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
                Top: the {len(_x)} particles (blue dots) and their weights $w^{{[i]}}$ (magenta stems). The dashed teal line marks $z$.
                The teal curve is $p(z \mid x)$, scaled to pass through every stem top.
                Bottom: the prior (blue), the weighted particles in bins of {_bw:.1f} m (magenta) and the exact posterior (black).
                The first derivation below gives the formula of the exact posterior.
                While you drag, the dashed gray curve keeps the exact posterior from the start of the drag.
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
    _mid = float(np.mean(door_prior()[1]))
    mo.md(rf"""
    **Analogy.** Hot and cold in fog: the caller sees the robot through fog of thickness $\sigma$ and calls out $z$.
    Guesses closer to $z$ get more heat, and the weight is that heat, scaled to sum 1.

    **Do.** Predict first, then drag to check:

    1. Drag $z$ onto the left door. Which stems grow?
    2. Drag $\sigma$ to its smallest value. Does $n_{{\text{{eff}}}}$ rise or fall?
    3. With $\sigma$ still small, put $z$ at {math.floor(10 * _mid) / 10:.1f} or {math.ceil(10 * _mid) / 10:.1f} m, midway between the doors. How many particles still count?

    **Observe.** Now the largest weight is {weights1.max():.3f}, {weights1.max() * _n:.1f} times the equal share $1/n$.
    The effective sample size is $n_{{\text{{eff}}}} = {neff1:.1f}$ of $n = {_n}$.
    For many particles, $n_{{\text{{eff}}}}/n$ tends to {_limit:.3g} at this $z$ and $\sigma$. This cloud gives {neff1 / _n:.3g}.
    With $n$ particles, $n_{{\text{{eff}}}}/n$ never drops below $1/n = {1 / _n:.3g}$.
    The exact posterior keeps one Gaussian per door. The left-door Gaussian has the weight {100 * post1[0][0]:.1f} % and its mean at {post1[1][0]:.2f} m.
    The weighted mean misses the exact posterior mean by {abs(mean_hat1 - mean_exact1):.3f} m.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_weights = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_weights])
    return (check_weights,)


@app.cell(hide_code=True)
def _(check_weights, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_weights.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Effective sample size: how many particles still count

    After a sharp measurement (section 1), a few particles hold most of the weight. The others cost compute time but add almost nothing.
    When is the cloud too thin? One number should say it: $n$ for equal weights, 1 for a single winner.
    The weights are nonnegative and sum to 1 (T3), so their sum of squares lies between $1/n$ and 1.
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
                Magenta bars: the weights $w^{{[i]}}$. The dotted line marks the equal share $1/n$.
                The black line marks $\sum_i (w^{{[i]}})^2 = 1/n_{{\text{{eff}}}}$.
                The scale shows $n_{{\text{{eff}}}} = {neff2:.2f}$ between 1 and $n = {_n}$, with the threshold $n/2$ in purple.
                While you drag, dashed gray outlines keep the weights and $n_{{\text{{eff}}}}$ from the start of the drag.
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
    **Analogy.** $n_{{\text{{eff}}}}$ counts the people that a shared pizza feeds.
    A quarter each feeds four friends, but one friend who eats almost all of it feeds about one.

    **Do.** Predict first, then drag to check:

    1. Make all four likelihoods equal. What is $n_{{\text{{eff}}}}$?
    2. Drag particle 1 to the top of its range and the other three to the bottom. What is $n_{{\text{{eff}}}}$ now?
    3. Put two likelihoods at the top and two at the bottom. Predict $n_{{\text{{eff}}}}$.

    **Observe.** Now $w = ({_w})$, $\sum_i (w^{{[i]}})^2 = {float(np.sum(weights2**2)):.3f}$ and $n_{{\text{{eff}}}} = {neff2:.2f}$.
    The black line sits at $1/n_{{\text{{eff}}}}$: the weight of each particle if $n_{{\text{{eff}}}}$ equal particles shared all the weight.
    A filter with the rule $n_{{\text{{eff}}}} < n/2$ would {_decision} now (deck `15-slam-gridrbpf` p35).
    Scaling all four likelihoods by one factor leaves $n_{{\text{{eff}}}}$ unchanged: the formula normalizes first.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_neff = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_neff])
    return (check_neff,)


@app.cell(hide_code=True)
def _(check_neff, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_neff.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Systematic resampling: one random number, $n$ pointers

    Section 2 says when the cloud is too thin. How can the filter renew it and still follow the weights?
    Resampling draws $n$ new particles from the old ones (deck `09-pf-mcl` p23).
    Heavy particles get many copies and light ones often get none, so the particles gather where the weight is.
    Each resampling can also lose important particles: the particle depletion problem (deck `15-slam-gridrbpf` p32-33).
    So a filter resamples only when $n_{\text{eff}} < n/2$, the rule of section 2.

    Particle $i$ should get $n\,w^{[i]}$ copies on average.
    Lay the weights end to end on $(0, 1]$: particle $i$ owns the slice $(c_{i-1}, c_i]$, with $c_i = \sum_{k \le i} w^{[k]}$.
    A uniform pointer hits slice $i$ with probability $w^{[i]}$ (T4).
    Systematic resampling draws one random number $s \in (0, 1]$. It sets $n$ pointers, $1/n$ apart:
    $u_j = u_1 + (j-1)/n$ with $u_1 = s/n$. Each pointer copies the particle whose slice it hits.
    Sources: deck `09-pf-mcl` p24-25 and Thrun et al. 2005, Table 4.4.
    Here the $n$ new particles come from the four particles of section 2. A filter usually keeps $n$ fixed, but here you can change it.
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
            y: { domain: [0, ymax], ticks: yticks, tickFormat: "d", grid: true, label: "copies N" },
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
            "yticks": list(range(0, _ymax + 1, max(1, _ymax // 6))),
        },
        width=640,
        height=230,
    )
    _u = ", ".join(f"{u:.3f}" for u in systematic_pointers(_s, n3))
    _copies = ", ".join(str(int(c)) for c in counts3)
    _pointers = "the pointer" if n3 == 1 else f"the {n3} pointers"
    _pointers_now = "Pointer now" if n3 == 1 else "Pointers now"
    mo.vstack(
        [
            spin,
            _strip_plot,
            _counts_plot,
            mo.md(
                rf"""
                Top: the slices of the four particles on $(0, 1]$ and {_pointers} (teal).
                Bottom: the copies $N_i$ (dark gray), the mean $n\,w^{{[i]}}$ (magenta tick) and the band from $\lfloor n w^{{[i]}} \rfloor$ to $\lceil n w^{{[i]}} \rceil$.
                While you drag, dashed gray keeps the pointers and the copies from the start of the drag.
                {_pointers_now}: $u = ({_u})$. Copies: $N = ({_copies})$.
                """
            ),
        ],
        gap=0.6,
    )
    return counts3, n3, weights3


@app.cell(hide_code=True)
def _(counts3, mo, n3, weights3):
    _lo, _hi = count_bounds(weights3, n3)
    _var_sys = count_variance(weights3, n3, "systematic")
    _var_mult = count_variance(weights3, n3, "multinomial")
    # The fractional parts f_i add up to this whole number: the number of particles at the ceiling, for every s.
    _k = int(n3 - _lo.sum())

    def _names(idx):
        labels = [str(int(i) + 1) for i in idx]
        if len(labels) == 1:
            return f"particle {labels[0]}"
        return "particles " + ", ".join(labels[:-1]) + " and " + labels[-1]

    if _k == 0:
        _split = r"Every $n\,w^{[i]}$ is a whole number now. So each particle gets exactly $n\,w^{[i]}$ copies, for every $s$."
    else:
        _ceil = _names(np.flatnonzero((_hi > _lo) & (counts3 == _hi)))
        _floor = _names(np.flatnonzero((_hi > _lo) & (counts3 == _lo)))
        _split = (
            rf"For this $s$, the ceiling $\lceil n w^{{[i]}} \rceil$ goes to {_ceil}, the floor $\lfloor n w^{{[i]}} \rfloor$ to {_floor}. "
            rf"The fractional parts $f_i = n w^{{[i]}} - \lfloor n w^{{[i]}} \rfloor$ add up to {_k}. "
            r"This sum fixes how many particles get the ceiling, for every $s$."
        )
    mo.md(rf"""
    **Analogy.** Multinomial resampling spins a roulette wheel $n$ times, with one slot per particle as wide as its weight.
    Systematic resampling spins it once, with $n$ pointers at equal spacing (deck `09-pf-mcl` p24).

    **Do.** Predict first, then drag to check:

    1. Read $n\,w^{{[i]}}$ in the table below. Predict the copies of each particle, then drag $s$ across its range.
    2. Set $n$ to 1. Which particle does the single pointer pick as $s$ moves?
    3. Raise $n$. Can a particle with $n\,w^{{[i]}} \ge 1$ ever get no copy?

    **Observe.** {_split}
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
    check_resample = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_resample])
    return (check_resample,)


@app.cell(hide_code=True)
def _(check_resample, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_resample.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why the weight is the likelihood": mo.md(r"""
            Why a correction factor? The particles come from one density, and the question asks about another (T2).
            The particles come from the prior $p(x)$, the proposal. In a filter, the prior is the predicted belief $\overline{bel}(x_t)$.
            Expectations under the posterior, the target, need a correction factor:

            $$\mathbb{E}_{p(x \mid z)}[f] = \int f(x)\, \frac{p(x \mid z)}{p(x)}\, p(x)\, dx \approx \sum_i w^{[i]} f(x^{[i]}), \qquad w^{[i]} \propto \frac{p(x^{[i]} \mid z)}{p(x^{[i]})}.$$

            Why Bayes rule? It writes the target through the prior (T1): $p(x \mid z) = \eta\, p(z \mid x)\, p(x)$. The prior cancels, so $w^{[i]} \propto p(z \mid x^{[i]})$.
            The normalization removes $\eta$. The weight is target over proposal (deck `09-pf-mcl` p22).

            Why an exact posterior? It is the yardstick for the weighted particles of section 1.
            The prior of section 1 gives door $k$ the weight $\pi_k$, the mean $\mu_k$ and the variance $v_k$.
            Its exact posterior is again two Gaussians, one per door.
            Door $k$ gets the weight $\propto \pi_k\, \mathcal{N}(z;\, \mu_k,\, v_k + \sigma^2)$ and a 1D Kalman update with $K_k = v_k / (v_k + \sigma^2)$:

            $$\mu_k' = \mu_k + K_k\,(z - \mu_k), \qquad v_k' = (1 - K_k)\, v_k.$$

            Sources: Bishop 2006, section 2.3.3, and the notebook [`06_kalman_1d.py`](06_kalman_1d.py).
            `test_exact_posterior_matches_a_grid_integral` checks the two-door posterior on a fine grid.
            `test_weighted_particles_estimate_the_posterior` checks the weighted mean of 400,000 particles against it.
            """),
            "Derivation: the range of the effective sample size": mo.md(r"""
            Why bound the sum of squares? A count of particles must lie between 1 and $n$.
            The weights sum to 1 (T3) and each $w^{[i]} \le 1$. So $\sum_i (w^{[i]})^2 \le \sum_i w^{[i]} = 1$, and $n_{\text{eff}} \ge 1$.
            Equality needs one weight equal to 1. The Cauchy-Schwarz inequality gives the upper bound:

            $$1 = \Big(\sum_{i=1}^{n} 1 \cdot w^{[i]}\Big)^2 \le n \sum_{i=1}^{n} \big(w^{[i]}\big)^2 \quad\Longrightarrow\quad n_{\text{eff}} \le n.$$

            Equality needs equal weights. With $k$ weights $1/k$ and the rest 0, the sum of squares is $1/k$, so $n_{\text{eff}} = k$.

            Why raw likelihoods? The sliders of section 2 set them, not the weights.
            Raw likelihoods $\ell_i$ give the same value. Write $\bar\ell$ for their mean.
            Write $s^2 = \frac{1}{n} \sum_i (\ell_i - \bar\ell)^2$ for their variance with $1/n$, not with $1/(n-1)$. Then

            $$n_{\text{eff}} = \frac{\big(\sum_i \ell_i\big)^2}{\sum_i \ell_i^2} = \frac{n\,\bar\ell^{\,2}}{\bar\ell^{\,2} + s^2} = \frac{n}{1 + \mathrm{cv}^2}, \qquad \mathrm{cv} = \frac{s}{\bar\ell}.$$

            This identity is exact. The sample variance with $1/(n-1)$ breaks it.
            Kong, Liu and Wong (1994) state the form as an approximation, with the variance of the weights under the proposal.
            `test_effective_sample_size_textbook_values` checks all of these.
            """),
            "Derivation: a sharper sensor shrinks the effective sample size": mo.md(r"""
            Why many particles? Then $n_{\text{eff}}/n$ no longer depends on the seed, and it has a closed form.
            Write $\ell_i = \exp\!\big(-(z - x^{[i]})^2 / (2\sigma^2)\big)$. Then $n_{\text{eff}}/n = \bar\ell^{\,2} / \overline{\ell^2}$: the squared mean over the mean square.
            For many particles, both means become expectations under the prior. One door $\mathcal{N}(\mu, v)$ gives two Gaussian integrals:

            $$\mathbb{E}[\ell] = \sqrt{\frac{\sigma^2}{\sigma^2 + v}}\, \exp\!\Big(-\frac{(z-\mu)^2}{2(\sigma^2 + v)}\Big), \qquad \mathbb{E}[\ell^2] = \sqrt{\frac{\sigma^2}{\sigma^2 + 2v}}\, \exp\!\Big(-\frac{(z-\mu)^2}{\sigma^2 + 2v}\Big).$$

            The two doors add, each with its prior weight $\pi_k$.
            For a sharp sensor, $\ell$ is a narrow bump at $z$.
            Only the prior density $p(z)$ at $z$ then matters: $\mathbb{E}[\ell] \approx \sqrt{2\pi}\,\sigma\, p(z)$ and $\mathbb{E}[\ell^2] \approx \sqrt{\pi}\,\sigma\, p(z)$.
            This gives the sharp-sensor law:

            $$\frac{n_{\text{eff}}}{n} \approx 2\sqrt{\pi}\,\sigma\, p(z) \qquad \text{for small } \sigma.$$

            At door $k$, $p(z) \approx \pi_k / \sqrt{2\pi v_k}$, and the law gives $\pi_k \sqrt{2}\,\sigma / \sqrt{v_k}$.
            The law holds while $\sigma$ is small against the distance over which $p$ changes near $z$.
            At a door, that distance is $\sqrt{v_k}$. Between the doors, $p$ changes faster, so the law needs a smaller $\sigma$.
            Then halving $\sigma$ halves $n_{\text{eff}}$, as long as $n_{\text{eff}} \gg 1$: a cloud never drops below $n_{\text{eff}} = 1$.

            `test_neff_limit_matches_grid_integrals_and_many_particles` checks the formula with grid integrals and with 1,000,000 particles.
            `test_sharp_sensor_law_and_where_it_fails` checks the law at four values of $z$. It also halves $\sigma$ from 0.2 to 0.1.
            The limit then falls to 0.52 of its value at a door, but to 0.40 midway between the doors.
            """),
            "Derivation: systematic counts are floor or ceiling": mo.md(r"""
            Why count grid points? Each pointer copies the particle whose slice it hits (section 3).
            Particle $i$ owns the slice $(c_{i-1}, c_i]$ of length $w^{[i]}$. The pointers form a grid with spacing $1/n$.
            A slice of length $w^{[i]}$ holds $\lfloor n w^{[i]} \rfloor$ or $\lceil n w^{[i]} \rceil$ grid points, wherever it sits.
            The random number $s$ shifts the grid uniformly, so the mean count is $n w^{[i]}$ (T4).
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
    _near = nearest_slider_likelihoods(_l)
    _likes = ", ".join(f"{v:g}" for v in _l)
    _weights = ", ".join(f"{v:g}" for v in _w)
    _products = ", ".join(f"{v:g}" for v in _n * _w)
    _sliders = ", ".join(f"{v:g}" for v in _near)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** {_n} particles have the likelihoods $({_likes})$. Explain to a friend what $n_{{\text{{eff}}}}$ says about this cloud.
            Use these steps:

            1. Compute $n_{{\text{{eff}}}}$.
            2. Apply the rule $n_{{\text{{eff}}}} < n/2$.
            3. Name the copies that systematic resampling gives.

            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The weights are $({_weights})$, so $\sum_i (w^{{[i]}})^2 = {float(np.sum(_w**2)):g}$ and $n_{{\text{{eff}}}} = {_neff:g}$.
                    In general, $n_{{\text{{eff}}}}$ is the number of equal-weight particles with the same $\sum_i (w^{{[i]}})^2$.
                    So this cloud acts like {_neff:g} equal particles. That is below $n/2 = {_n / 2:g}$, so the filter resamples.
                    The products $n\,w^{{[i]}} = ({_products})$ are whole numbers. Systematic resampling gives exactly these copies, for every $s$.
                    Multinomial resampling gives particle 1 exactly {int(_lo[0])} copies only with probability {_p:.2f}.
                    The sliders of section 2 cannot show a likelihood of 0.
                    The setting $({_sliders})$ comes close and gives $n_{{\text{{eff}}}} = {effective_sample_size(_near):.2f}$.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the range of $n_{\text{eff}}$.
            For the copies, reread section 3 and the derivation of the floor and ceiling counts.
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
