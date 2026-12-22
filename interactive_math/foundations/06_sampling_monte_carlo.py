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

    A relative slack of 1e-9 on n absorbs round-off: the target SE(10) / 10 gives 1,000 samples, not 1,001.
    """
    return max(1, math.ceil((sigma / se) ** 2 * (1.0 - 1e-9)))


@app.function
def two_sided_tail(c):
    """P(|Z| > c) for a standard normal Z: the share of averages outside mu +- c SE (central limit theorem)."""
    return math.erfc(c / math.sqrt(2.0))


@app.function
def sd_relative_noise(m):
    """Relative standard deviation of the sample standard deviation s of m normal values: about 1 / sqrt(2 (m - 1)).

    Var(s^2) = 2 sigma^4 / (m - 1), and the delta method gives sd(s) = sd(s^2) / (2 sigma).
    """
    return 1.0 / math.sqrt(2.0 * (m - 1))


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
def cdf_gap(f_sorted):
    """Largest gap D between the empirical CDF of n samples and the true CDF F (Kolmogorov-Smirnov distance).

    f_sorted holds F at the sorted samples, along the last axis: D = max_i max(i/n - F_i, F_i - (i-1)/n).
    """
    f = np.asarray(f_sorted, dtype=float)
    n = f.shape[-1]
    i = np.arange(1, n + 1)
    return np.maximum(np.max(i / n - f, axis=-1), np.max(f - (i - 1) / n, axis=-1))


@app.function
def dkw_bound(n, alpha=0.05):
    """The gap D that n correct samples exceed with a probability of at most alpha: sqrt(ln(2 / alpha) / (2 n)).

    Dvoretzky-Kiefer-Wolfowitz inequality with the tight constant of Massart (1990): P(D > eps) <= 2 exp(-2 n eps^2).
    """
    return math.sqrt(math.log(2.0 / alpha) / (2.0 * n))


@app.function
def box_muller_polar(u1, u2):
    """Radius r = sqrt(-2 ln u1) and angle theta = 2 pi u2 of the Box-Muller point, for u1 in (0, 1].

    Adding 0.0 turns the -0.0 of u1 = 1 into 0.0, so the radius never shows as -0.000.
    """
    r = np.sqrt(-2.0 * np.log(np.asarray(u1, dtype=float)) + 0.0)
    return r, 2.0 * math.pi * np.asarray(u2, dtype=float)


@app.function
def box_muller(u1, u2):
    """Box and Muller (1958): two uniforms give two independent N(0, 1) samples x = r cos(theta), y = r sin(theta).

    Sheet 04 names the two uniforms the other way round. Both are uniform, so the result is the same.
    """
    r, theta = box_muller_polar(u1, u2)
    return r * np.cos(theta), r * np.sin(theta)


@app.function
def u1_for_radius(r):
    """The u1 that gives the Box-Muller radius r: r = sqrt(-2 ln u1) solved for u1 = exp(-r^2 / 2)."""
    return math.exp(-0.5 * r * r)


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


@app.function
def tidy(v, digits=3):
    """v rounded to `digits` decimals, with a negative zero turned into 0.0, so that -0.000 never shows."""
    return round(float(v), digits) + 0.0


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
def log_weight_moment(k, mu, sigma_q, sigma_p=1.0, mu_q=0.0):
    """ln E_q[w^k], with E_q[w^k] = integral of p^k / q^(k-1), for p = N(mu, sigma_p^2) and q = N(mu_q, sigma_q^2).

    Ours, derived below. With r = sigma_q / sigma_p, d = (mu - mu_q) / sigma_p and t = k r^2 - (k - 1):
    E_q[w^k] = r^k / sqrt(t) * exp(k (k - 1) d^2 / (2 t)). The integral diverges for t <= 0 (returns inf).
    """
    r = sigma_q / sigma_p
    d = (mu - mu_q) / sigma_p
    t = k * r * r - (k - 1.0)
    if t <= 0.0:
        return math.inf
    return k * math.log(r) - 0.5 * math.log(t) + 0.5 * k * (k - 1.0) * d * d / t


@app.function
def weight_second_moment(mu, sigma_q, sigma_p=1.0, mu_q=0.0):
    """E_q[w^2] = integral of p^2 / q = r^2 / sqrt(2 r^2 - 1) * exp(d^2 / (2 r^2 - 1)), see log_weight_moment.

    The integral diverges for r <= 1 / sqrt(2): the weights then have no finite variance (returns inf).
    """
    log_m2 = log_weight_moment(2, mu, sigma_q, sigma_p, mu_q)
    return math.exp(log_m2) if log_m2 < 700.0 else math.inf


@app.function
def neff_settle_size(mu, sigma_q, sigma_p=1.0, mu_q=0.0):
    """E_q[w^4] / E_q[w^2]^2. The mean of n values w^2 has the relative standard deviation sqrt((this - 1) / n).

    So n_eff / n settles near its limit only for n far above this number. Returns inf if E_q[w^4] diverges.
    """
    log_ratio = log_weight_moment(4, mu, sigma_q, sigma_p, mu_q) - 2.0 * log_weight_moment(2, mu, sigma_q, sigma_p, mu_q)
    return math.exp(log_ratio) if log_ratio < 700.0 else math.inf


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
def sensor_posterior(z, r, var_q=1.0, mu_q=0.0):
    """Posterior N(mean, var) of the prior N(mu_q, var_q) after a reading z with noise variance r.

    The product of two Gaussians, as in robotics/06_kalman_1d.py: K = var_q / (var_q + r),
    mean = mu_q + K (z - mu_q) and var = (1 - K) var_q.
    """
    k = var_q / (var_q + r)
    return mu_q + k * (z - mu_q), (1.0 - k) * var_q


@app.function
def importance_run(mu, sigma_q, n, seed=31, n_max=2000):
    """n seeded samples of the proposal q = N(0, sigma_q^2), weighted for the target p = N(mu, 1).

    Each call draws the same standard normal table: a larger n adds samples, and sigma_q stretches them.
    Returns the samples, the normalized weights, n_eff, the weighted mean, the largest weight and its sample.
    """
    x = sigma_q * np.random.default_rng(seed).standard_normal(n_max)[:n]
    wt = normalized_weights(log_weights(x, mu, 1.0, 0.0, sigma_q))
    return {
        "x": x,
        "wt": wt,
        "n_eff": effective_sample_size(wt),
        "mean": float(np.sum(wt * x)),
        "w_max": float(np.max(wt)),
        "x_w_max": float(x[np.argmax(wt)]),
    }


@app.function
def weighted_histogram(x, wt, lo, hi, bins):
    """Histogram of samples x with normalized weights wt, as a density on [lo, hi]. Mass outside stays out."""
    counts, edges = np.histogram(x, bins=bins, range=(lo, hi), weights=wt)
    return counts / (edges[1] - edges[0]), edges


@app.function
def spike_share(bin_width, sigma_p=1.0):
    """The weight share above which one sample alone makes a histogram bar taller than the peak of p.

    A sample with the share s adds s / bin_width to the height of its bar. The peak of N(mu, sigma_p^2) is 1 / (sigma_p sqrt(2 pi)).
    """
    return bin_width / (sigma_p * math.sqrt(2.0 * math.pi))


@app.function
def run_vs_limit(share, limit, factor=1.5, gap=0.05):
    """Where n_eff / n of one run lies against its large-n limit, for the live text of section 3: (side, visible).

    visible: the gap |share - limit| exceeds `gap`, 14 px on the 274 px tall plot of n_eff / n.
    side: 'above' or 'below' if the run is off by more than the factor or by a visible gap, else 'near'.
    So 'near' means within 14 px of the curve and within the factor of the limit.
    """
    visible = abs(share - limit) > gap
    if share > factor * limit or (visible and share > limit):
        return "above", visible
    if share * factor < limit or (visible and share < limit):
        return "below", visible
    return "near", False


@app.function
def normal_bin_masses(edges, mu, sigma):
    """Mass of N(mu, sigma^2) in each bin between consecutive edges: differences of the CDF, written with math.erf."""
    cdf = [0.5 * (1.0 + math.erf((e - mu) / (sigma * math.sqrt(2.0)))) for e in np.asarray(edges, dtype=float)]
    return np.diff(cdf)


@app.function
def histogram_distance(h, b):
    """Total variation distance between two sets of bin masses, with one more bin for the mass outside all bins."""
    h, b = np.asarray(h, dtype=float), np.asarray(b, dtype=float)
    return 0.5 * (float(np.sum(np.abs(h - b))) + abs(float(h.sum() - b.sum())))


@app.function
def histogram_verdict(x, wt, mu, sigma_q, edges):
    """What the weighted histogram of section 3 shows on the plot, for the live text: the verdict and its numbers.

    The target is p = N(mu, 1), the proposal q = N(0, sigma_q^2), and the plot spans the bin edges.
    [lo, hi] spans the bins that hold samples, so the plot has no bar outside it. The first rule that holds gives the verdict:
    'spikes': a sample on the plot has a weight above spike_share, so its bar alone is taller than the peak of p.
    'partial': on the plot outside [lo, hi], p has over 1 % of its mass and over 1.5 times the mass of q.
    'follows': the bars are closer to p than to q in total variation, or p and q differ by less than 0.05.
    'noisy': otherwise. test_live_verdicts_hold_on_the_slider_grid checks each verdict.
    """
    x, wt, edges = (np.asarray(a, dtype=float) for a in (x, wt, edges))
    inside = (x >= edges[0]) & (x <= edges[-1])
    bars = np.histogram(x, bins=edges, weights=wt)[0]
    used = np.flatnonzero(np.histogram(x, bins=edges)[0])
    first, last = (used[0], used[-1]) if used.size else (bars.size, bars.size - 1)  # no sample: every bin is empty
    p_bins, q_bins = normal_bin_masses(edges, mu, 1.0), normal_bin_masses(edges, 0.0, sigma_q)
    out = {
        "lo": float(edges[first]),
        "hi": float(edges[last + 1]),
        "p_out": float(p_bins[:first].sum() + p_bins[last + 1:].sum()),
        "q_out": float(q_bins[:first].sum() + q_bins[last + 1:].sum()),
        "tv_p": histogram_distance(bars, p_bins),
        "tv_q": histogram_distance(bars, q_bins),
        "tv_pq": histogram_distance(p_bins, q_bins),
    }
    if inside.any() and wt[inside].max() > spike_share(edges[1] - edges[0]):
        out["verdict"] = "spikes"
    elif out["p_out"] > 0.01 and out["p_out"] > 1.5 * out["q_out"]:
        out["verdict"] = "partial"
    elif out["tv_p"] < out["tv_q"] or out["tv_pq"] < 0.05:
        out["verdict"] = "follows"
    else:
        out["verdict"] = "noisy"
    return out


@app.function
def tex_number(v, digits=3):
    """LaTeX text of a number v > 0 with about `digits` significant digits: 0.452, 54.6, 8124, 8.89 \\times 10^{6}, \\infty."""
    if math.isinf(v):
        return r"\infty"
    text = f"{v:.{digits}g}"
    if v >= 1e4 or (v < 1.0 and "e" in text):
        mantissa, exponent = f"{v:.{digits - 1}e}".split("e")
        return rf"{mantissa} \times 10^{{{int(exponent)}}}"
    return text if "e" not in text else f"{v:.0f}"


@app.function
def percent_text(v):
    """100 v with 3 significant digits, for a share v: 51.5, 93.0, 0.800, 100. Below 0.0001 % it gives LaTeX, such as $1.23 \\times 10^{-28}$."""
    text = f"{100.0 * v:#.3g}"
    if "e" not in text:
        return text.rstrip(".")
    mantissa, exponent = f"{100.0 * v:.2e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("You average n independent samples with standard deviation sigma. What is the standard error, and how do you halve it?",
         "SE = sigma / sqrt(n). Take four times as many samples to halve it. One more decimal digit costs 100 times as many."),
        ("How do you turn a uniform number u into a sample with the CDF F?",
         "Take x = $F^{-1}$(u) with $F^{-1}$(u) = inf{x : F(x) >= u}. Then P(x <= a) = P(u <= F(a)) = F(a). "
         "For the exponential with rate lambda: x = -ln(1 - u) / lambda."),
        ("In Box-Muller, x = sqrt(-2 ln u1) cos(2 pi u2). What do u1 and u2 do?",
         "The angle 2 pi u2 is uniform. The radius comes from u1: $r^{2}$ = -2 ln u1 is exponential with mean 2. "
         "Two standard normals have this law for $x^{2}$ + $y^{2}$."),
        ("Why does a sample from the proposal q need the weight w = p(x) / q(x)?",
         "$E_{p}$[f] = $E_{q}$[f w] with w = p / q. The weight corrects for sampling where q puts its mass, not p. In MCL it is the measurement likelihood, up to a constant."),
        ("What does $n_{\\mathrm{eff}}$ = 1 / (sum of the squared normalized weights) measure? What are its extremes?",
         "How many equally weighted samples the weighted set is worth. It is n for equal weights and 1 when one sample holds all the weight."),
        ("Why is a proposal much narrower than the target dangerous?",
         "For Gaussians, $E_{q}$[$w^{2}$] is infinite when $\\sigma_{q}$ <= $\\sigma_{p}$ / sqrt(2). Then $n_{\\mathrm{eff}}$ / n sinks towards 0 and estimates jump. "
         "A short run can hide this: it misses the rare huge weights, so $n_{\\mathrm{eff}}$ looks too good. Prefer a proposal a bit wider than the target."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Independent variances add",
         r"The variance of a sum of independent random variables is the sum of their variances. "
         r"A constant factor $c$ scales a variance by $c^2$."),
        ("T2", "CDF: probability up to a",
         r"The CDF of $x$ is $F(a) = P(x \le a)$: the probability that $x$ is at most $a$."),
        ("T3", "Uniform: chance below c is c",
         r"A uniform number $u$ on $[0, 1)$ has $P(u \le c) = c$ for every $c$ in $[0, 1]$."),
        ("T4", "Mean: integral of f times p",
         r"The mean of $f(x)$ under a density $p$ is $\int f(x)\,p(x)\,dx$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Standard error shrinks like root n", ["T1"]),
        ("I", "Inverse CDF shapes uniform numbers", ["T2", "T3"]),
        ("B", "Box-Muller: radius and angle", ["I"]),
        ("W", "Weights and effective sample size", ["T4"]),
        ("G", "Particle filter: sample, weight, count", ["S", "B", "W"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    tail1, tail2 = 20.0 * two_sided_tail(1.0), 20.0 * two_sided_tail(2.0)
    median2, mean2 = float(exp_inverse_cdf(0.5, 2.0)), exp_mean(2.0)
    u_r2, u_r1, u_wrong = u1_for_radius(2.0), u1_for_radius(1.0), math.exp(-1.0)
    limit, best = neff_fraction_limit(2.5, 1.0), best_proposal_width(2.5)
    return [
        ("footing", "x and w are independent, each with variance 4. What is the variance of x + w?",
         "8", ["16", "4"],
         "Variances of independent terms add: 4 + 4 = 8. Standard deviations do not add, so (2 + 2)² = 16 is the trap. "
         "If this was new, read [Gaussians](05_gaussians.py), section 3."),
        ("footing", "A density equals 0.5 on the interval from 0 to 2, and 0 elsewhere. What is P(x ≤ 0.5)?",
         "0.25", ["0.5", "0.75"],
         r"A probability is an area under the density: $0.5 \cdot 0.5 = 0.25$. "
         "The answer 0.5 reads the height of the density as a probability. "
         "If this was new, read [Gaussians](05_gaussians.py), section 1."),
        ("footing", "A prior P(x) meets a reading z with the likelihood P(z | x). Up to a constant, what is the posterior?",
         "The likelihood times the prior", ["The likelihood plus the prior", "The likelihood alone"],
         r"Bayes rule: $P(x \mid z) = \eta\,P(z \mid x)\,P(x)$. With a sum, either source could win alone. "
         "Section 3 needs this product: the likelihood becomes the weight of a particle. "
         "If this was new, read [Bayes rule](04_bayes_rule.py), section 1."),
        (1, "σ = 2 and n = 100 give SE = 0.2. How many samples give SE = 0.1?",
         f"{samples_for_error(2.0, 0.1)}", ["200", "10,000"],
         r"$\text{SE} = \sigma/\sqrt{n}$ (T1). Half the SE needs twice the $\sqrt{n}$, so four times the samples. "
         r"The answer 200 treats the SE like $\sigma/n$."),
        (1, "20 runs average n samples each. About how many runs end outside μ ± 2 SE?",
         "About 1", ["None", "About 6"],
         rf"The average is close to normal (central limit theorem). Outside $\pm 2\,\text{{SE}}$ lie {100 * two_sided_tail(2.0):.2f} %: "
         rf"$20 \cdot {two_sided_tail(2.0):.4f} = {tail2:.2f}$. About 6 runs end outside $\pm 1\,\text{{SE}}$: ${tail1:.2f}$."),
        (2, "λ = 2. Which sample x splits the exponential samples in half?",
         f"{median2:.3f}", [f"{mean2:.3f}", f"{math.log(2.0):.3f}", f"{2.0 * math.log(2.0):.3f}"],
         rf"Solve $F(x) = 0.5$ (T2): $x = \ln 2/\lambda = {median2:.3f}$. The mean $1/\lambda = {mean2:.3f}$ lies higher. "
         "The long right tail pulls the mean up, but not the median."),
        (2, "In Box-Muller, which u1 gives the radius r = 2?",
         f"{u_r2:.3f}", [f"{u_wrong:.3f}", f"{u_r1:.3f}"],
         rf"Solve $r = \sqrt{{-2\ln u_1}}$ for $u_1$: $u_1 = e^{{-r^2/2}} = e^{{-2}} = {u_r2:.3f}$. "
         rf"The answer {u_wrong:.3f} forgets the square: $e^{{-r/2}}$. The value {u_r1:.3f} gives the radius 1."),
        (3, "The target sits at μ = 2.5, the proposal is N(0, 1). For large n, which share of n counts in $n_{\\mathrm{eff}}$?",
         f"About {100.0 * limit:.1f} %", ["About 10 %", "About 50 %", "About 2 %"],
         rf"For $\sigma_q = 1$ the last derivation gives $\mathbb{{E}}_q[w^2] = e^{{\mu^2}} = {1.0 / limit:.0f}$. "
         rf"So $n_{{\text{{eff}}}}/n$ tends to {100.0 * limit:.2f} %. Most samples of $q$ lie where $p$ is tiny."),
        (3, "Keep μ = 2.5 and widen q, starting at σq = 1. What does the large-n share $n_{\\mathrm{eff}}$/n do?",
         "It rises, then falls", ["It keeps rising", "It keeps falling", "It stays the same"],
         r"A wider $q$ first reaches the target, so the share rises. Too wide, it wastes samples where $p$ is small. "
         rf"The peak lies at $\sigma_q^* = {best:.2f}$ (last derivation)."),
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
    # Brute force: count n = 1, 2, ... until SE^2 (1 - 1e-9) drops to se^2. This is the relative slack of 1e-9
    # on n that the helper uses, so both sides decide each boundary case in the same way.
    for sigma, se in [(1.0, 0.1), (2.0, 0.15), (0.7, 0.05), (3.0, 1.0), (1.3, 0.021), (0.2, 0.2 / math.sqrt(10.0) / 10.0)]:
        n = 1
        while standard_error(sigma, n) ** 2 * (1.0 - 1e-9) > se * se:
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
def test_sd_noise_matches_the_chi_law():
    # Exact law for m normal values: E[s] = c4 sigma with c4 = sqrt(2/(m-1)) Gamma(m/2) / Gamma((m-1)/2),
    # so sd(s) / sigma = sqrt(1 - c4^2). The delta-method value is within 2 % of it for m >= 10.
    for m in (10, 20, 50):
        c4 = math.sqrt(2.0 / (m - 1)) * math.exp(math.lgamma(m / 2.0) - math.lgamma((m - 1) / 2.0))
        assert abs(sd_relative_noise(m) / math.sqrt(1.0 - c4 * c4) - 1.0) < 0.02
    # 20,000 seeded sets of 20 normal values. The std of their 20,000 values s has a relative error of about 0.5 %,
    # and the delta method is 0.7 % off. The 4 % tolerance is over 6 of those errors: a false failure below 1e-8.
    s = np.std(np.random.default_rng(14).standard_normal((20_000, 20)), axis=1, ddof=1)
    assert abs(np.std(s, ddof=1) / sd_relative_noise(20) - 1.0) < 0.04


@app.function
def test_running_means_extend_the_same_streams():
    # Plumbing test of the UI table, not of a formula: a larger n keeps the first samples,
    # and the last running mean is the plain average of its stream.
    short, long = running_means(5.0, 2.0, 100), running_means(5.0, 2.0, 300)
    assert np.allclose(short, long[:, :100])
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
def test_cdf_gap_matches_a_dense_scan():
    # Brute force: sup |ECDF(x) - F(x)| over a fine grid, plus both sides of every jump. Two samples tie on purpose.
    lam = 0.7
    srt = np.sort(np.array([0.3, 1.7, 0.05, 2.9, 0.8, 0.8, 4.4]))
    probe = np.concatenate([np.linspace(-1.0, 10.0, 100_001), srt, srt - 1e-12])
    ecdf_at = np.searchsorted(srt, probe, side="right") / srt.size
    brute = np.max(np.abs(ecdf_at - exp_cdf(probe, lam)))
    assert abs(float(cdf_gap(exp_cdf(srt, lam))) - brute) < 1e-9


@app.function
def test_dkw_bound_holds_in_seeded_runs():
    # 4,000 seeded runs of 500 uniforms: a correct bound lets at most 5 % of the gaps D exceed it.
    # The bound is nearly tight: Kolmogorov's limit law puts 5.0 % above it, and 40,000 seeded runs put 4.85 %.
    # The share has a binomial standard error of 0.0034. Both bounds lie over 5 of those away from 4.85 %:
    # a false failure below 1e-7.
    n, runs = 500, 4000
    gaps = cdf_gap(np.sort(np.random.default_rng(3).random((runs, n)), axis=1))
    share = float(np.mean(gaps > dkw_bound(n, 0.05)))
    assert 0.03 < share < 0.05 + 0.02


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
def test_weight_moments_match_a_grid_integral():
    # The integral of p^k / q^(k-1) on a fine grid, with both densities written out here (not via the helpers).
    x = np.linspace(-40.0, 40.0, 800_001)
    cases = [(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (1.0, 1.5, 1.0), (2.5, 1.0, 1.0), (-1.5, 0.95, 1.0), (0.5, 6.0, 1.0),
             (2.0, 3.0, 1.0), (1.6, 1.0, math.sqrt(0.2))]
    for k in (1, 2, 3, 4):
        for mu, sigma_q, sigma_p in cases:
            log_p = -0.5 * ((x - mu) / sigma_p) ** 2 - math.log(sigma_p) - 0.5 * math.log(2.0 * math.pi)
            log_q = -0.5 * (x / sigma_q) ** 2 - math.log(sigma_q) - 0.5 * math.log(2.0 * math.pi)
            grid = np.trapezoid(np.exp(k * log_p - (k - 1) * log_q), x)
            assert abs(math.log(grid) - log_weight_moment(k, mu, sigma_q, sigma_p)) < 1e-8
    assert abs(weight_second_moment(1.0, 1.5) - math.exp(log_weight_moment(2, 1.0, 1.5))) < 1e-12
    # For sigma_q = 1, ln w is normal with variance mu^2, so E_q[w^4] / E_q[w^2]^2 = e^(4 mu^2).
    assert abs(neff_settle_size(1.0, 1.0) / math.exp(4.0) - 1.0) < 1e-12
    # Below sigma_q = 1/sqrt(2) the integral for k = 2 diverges, below sqrt(3)/2 the one for k = 4:
    # each keeps growing with the grid range.
    def truncated(half_width, k, sigma_q):
        z = np.linspace(-half_width, half_width, 400_001)
        return np.trapezoid(np.exp(-0.5 * k * z * z + 0.5 * (k - 1) * (z / sigma_q) ** 2), z)
    assert math.isinf(weight_second_moment(0.0, 0.7)) and truncated(40.0, 2, 0.7) > 1e6 * truncated(20.0, 2, 0.7)
    assert math.isinf(neff_settle_size(0.0, 0.85)) and truncated(40.0, 4, 0.85) > 1e6 * truncated(20.0, 4, 0.85)


@app.function
def test_neff_fraction_matches_a_long_monte_carlo_run():
    # 100,000 samples of q = N(0, 1.5^2) for p = N(1, 1). The delta method gives the ratio a relative standard
    # deviation of 0.18 %, and 200 seeds gave 0.17 %. The 2 % tolerance is over 10 of those: a false failure far below 1e-9.
    mu, sigma_q, n = 1.0, 1.5, 100_000
    x = sigma_q * np.random.default_rng(5).standard_normal(n)
    ratio = effective_sample_size(importance_weights(x, mu, 1.0, 0.0, sigma_q)) / n
    assert abs(ratio / neff_fraction_limit(mu, sigma_q) - 1.0) < 0.02


@app.function
def test_neff_of_short_runs_is_too_good_for_heavy_tailed_weights():
    # q = N(0, 1) and p = N(2, 1): w = exp(2 x - 2), written out here. E_q[w^4] / E_q[w^2]^2 = e^16 is far above n.
    # 2,000 seeded runs of n = 1,000. The median n_eff is near 52 (standard error 0.8), the limit is n / e^4 = 18.3.
    # About 9 % of the runs fall below the limit (standard error 0.7 %). Both bounds are over 15 standard errors away.
    n, runs = 1000, 2000
    limit = n * neff_fraction_limit(2.0, 1.0)
    w = np.exp(2.0 * np.random.default_rng(12).standard_normal((runs, n)) - 2.0)
    neff = w.sum(axis=1) ** 2 / np.sum(w * w, axis=1)
    assert np.median(neff) > 2.0 * limit and np.mean(neff < limit) < 0.2
    # Control: at the best width E_q[w^4] / E_q[w^2]^2 = 3.65 is far below n, and the runs center on the limit.
    # The median has a standard error of 0.1 %; the 1 % tolerance is about 10 of those.
    s = best_proposal_width(2.0)
    x = s * np.random.default_rng(13).standard_normal((runs, n))
    w = np.exp(-0.5 * (x - 2.0) ** 2 + 0.5 * (x / s) ** 2 + math.log(s))
    neff = w.sum(axis=1) ** 2 / np.sum(w * w, axis=1)
    assert neff_settle_size(2.0, s) < 4.0
    assert abs(np.median(neff) / (n * neff_fraction_limit(2.0, s)) - 1.0) < 0.01


@app.function
def test_teach_back_count_matches_runs_of_1000_particles():
    # Prior q = N(0, 1) and a reading z = 2 with noise variance r = 0.25. The product of the two densities on a grid
    # gives the posterior without the helper formula.
    z, r = 2.0, 0.25
    x = np.linspace(-10.0, 10.0, 200_001)
    post = np.exp(-0.5 * x * x - 0.5 * (z - x) ** 2 / r)
    post /= np.trapezoid(post, x)
    mean = np.trapezoid(x * post, x)
    var = np.trapezoid((x - mean) ** 2 * post, x)
    m, v = sensor_posterior(z, r)
    assert abs(m - mean) < 1e-9 and abs(v - var) < 1e-9
    # 2,000 seeded runs of 1,000 particles; the weight is the sensor likelihood, written out here.
    # One run scatters by about 6 %, so the median of 2,000 runs has a standard error of about 0.2 %.
    # The 2 % tolerance is about 10 of those: no false failure in practice.
    count = 1000.0 / weight_second_moment(m, 1.0, sigma_p=math.sqrt(v))
    xs = np.random.default_rng(9).standard_normal((2000, 1000))
    w = np.exp(-0.5 * (z - xs) ** 2 / r)
    neff = w.sum(axis=1) ** 2 / np.sum(w * w, axis=1)
    assert abs(np.median(neff) / count - 1.0) < 0.02
    # A sensor twice as precise leaves fewer particles that count.
    m2, v2 = sensor_posterior(z, r / 2.0)
    assert weight_second_moment(m2, 1.0, sigma_p=math.sqrt(v2)) > weight_second_moment(m, 1.0, sigma_p=math.sqrt(v))


@app.function
def test_live_verdicts_hold_on_the_slider_grid():
    # The live text of section 3 picks one sentence for the run and one for the weighted histogram. Check the claim
    # of each sentence on 616 slider states, with |mu| < 1 and n from 20 to 2000. The seed-31 table is fixed, so the
    # test is deterministic. Independent code: weights written out, np.histogram for the bars, the outermost bins
    # with samples from floor(), and trapezoid integrals of the written-out densities for the bin masses.
    edges = np.linspace(-5.0, 5.0, 41)
    peak = 1.0 / math.sqrt(2.0 * math.pi)  # the peak of p = N(mu, 1)

    def mass(a, b, mu, s):  # mass of N(mu, s^2) on one bin [a, b]
        # The trapezoid error is about h^2 / 12 times the change of the slope: at most 3e-10 per bin on this grid.
        t = np.linspace(a, b, 2001)
        return float(np.trapezoid(np.exp(-0.5 * ((t - mu) / s) ** 2), t)) / (s * math.sqrt(2.0 * math.pi))

    def tv(h, b):  # total variation over the 40 bins plus one bin for the mass outside [-5, 5]
        return 0.5 * (np.sum(np.abs(h - b)) + abs(h.sum() - b.sum()))

    z = np.random.default_rng(31).standard_normal(2000)
    seen = set()
    for mu in (-3.0, -1.5, -0.6, -0.2, 0.0, 0.3, 0.8, 1.0, 2.0, 2.5, 3.0):
        for sigma_q in (0.75, 0.9, 1.0, 1.2, 1.5, 2.5, 4.0, 6.0):
            pb = np.array([mass(a, b, mu, 1.0) for a, b in zip(edges[:-1], edges[1:])])
            qb = np.array([mass(a, b, 0.0, sigma_q) for a, b in zip(edges[:-1], edges[1:])])
            limit = neff_fraction_limit(mu, sigma_q)
            for n in (20, 60, 100, 300, 500, 1000, 2000):
                x = sigma_q * z[:n]
                log_w = -0.5 * (x - mu) ** 2 + 0.5 * (x / sigma_q) ** 2
                wt = np.exp(log_w - log_w.max())
                wt /= wt.sum()
                share = 1.0 / np.sum(wt * wt) / n
                side, visible = run_vs_limit(share, limit)
                assert visible == (abs(share - limit) > 0.05)  # 0.05 is 14 px on the 274 px tall plot
                if side == "near":  # 'near' needs a small gap AND a small ratio
                    assert abs(share - limit) <= 0.05 and limit / 1.5 <= share <= 1.5 * limit
                elif side == "above":
                    assert share > limit and (share > 1.5 * limit or visible)
                else:
                    assert share < limit and (share < limit / 1.5 or visible)
                h = histogram_verdict(x, wt, mu, sigma_q, edges)
                bars = np.histogram(x, bins=edges, weights=wt)[0]
                inside = (x >= -5.0) & (x <= 5.0)
                k = np.minimum(np.floor((x[inside] + 5.0) / 0.25).astype(int), 39)  # bin of each sample on the plot
                first, last = k.min(), k.max()
                assert h["lo"] == -5.0 + 0.25 * first and h["hi"] == -5.0 + 0.25 * (last + 1)  # no bar outside [lo, hi]
                p_out, q_out = pb[:first].sum() + pb[last + 1:].sum(), qb[:first].sum() + qb[last + 1:].sum()
                assert abs(h["p_out"] - p_out) < 1e-7 and abs(h["q_out"] - q_out) < 1e-7
                assert abs(h["tv_p"] - tv(bars, pb)) < 1e-7 and abs(h["tv_q"] - tv(bars, qb)) < 1e-7
                big = int(np.argmax(np.where(inside, wt, -1.0)))
                if h["verdict"] == "spikes":  # one weight alone makes its bar taller than the peak of p
                    assert wt[big] / 0.25 > peak and bars[min(int((x[big] + 5.0) / 0.25), 39)] / 0.25 > peak
                    seen.add(("spikes", side, visible))
                    continue
                assert wt[big] / 0.25 <= peak
                if h["verdict"] == "partial":  # the text prints both masses on the plot outside [lo, hi]
                    assert p_out > 0.01 and p_out > 1.5 * q_out
                elif h["verdict"] == "follows":
                    assert not (p_out > 0.01 and p_out > 1.5 * q_out)
                    assert tv(bars, pb) < tv(bars, qb) or tv(pb, qb) < 0.05
                else:
                    assert not (p_out > 0.01 and p_out > 1.5 * q_out)
                    assert tv(bars, pb) >= tv(bars, qb) and tv(pb, qb) >= 0.05  # not yet closer to p than to q
                seen.add((h["verdict"], side, visible))
    assert {v for v, _, _ in seen} == {"spikes", "partial", "follows", "noisy"}
    assert {(s, vis) for _, s, vis in seen} == {("near", False), ("above", True), ("above", False), ("below", True), ("below", False)}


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
    # ecdf, sample_summary, rms_error, weighted_histogram, importance_run, the uniform ranges and the display helpers.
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
    # A sample with exactly the spike share in a bin of width 0.25 makes a bar as tall as the peak of N(0, 1).
    one, _ = weighted_histogram(np.array([0.1]), np.array([spike_share(0.25)]), -5.0, 5.0, 40)
    assert abs(one.max() - float(normal_pdf(0.0, 0.0, 1.0))) < 1e-12
    # Off by a factor above 1.5 but by less than 0.05 on the plot; off by 0.06 but by a factor below 1.5; neither.
    assert run_vs_limit(0.031, 0.02) == ("above", False) and run_vs_limit(0.013, 0.02) == ("below", False)
    assert run_vs_limit(0.70, 0.64) == ("above", True) and run_vs_limit(0.58, 0.64) == ("below", True)
    assert run_vs_limit(0.68, 0.64) == ("near", False) and run_vs_limit(0.93, 0.63) == ("above", True)
    # The total variation distance of two point masses one bin apart is 1. The outer bins hold the two tails.
    assert histogram_distance([1.0, 0.0], [0.0, 1.0]) == 1.0 and abs(histogram_distance([0.5], [0.3]) - 0.2) < 1e-15
    assert np.allclose(normal_bin_masses([-np.inf, -1.0, 1.0, np.inf], 0.0, 1.0)[[0, 2]], 0.5 * two_sided_tail(1.0), rtol=1e-12)
    assert run["x_w_max"] == run["x"][np.argmax(run["wt"])] and run["w_max"] == run["wt"].max()
    # The radius of u1 = exp(-r^2 / 2) is r, and u1 = 1 gives +0.0, not -0.0.
    for r in (0.5, 1.0, 2.5):
        assert abs(float(box_muller_polar(u1_for_radius(r), 0.3)[0]) - r) < 1e-12
    assert math.copysign(1.0, float(box_muller_polar(1.0, 0.6)[0])) == 1.0
    assert f"{tidy(-2.8e-17):.3f}" == "0.000" and f"{tidy(-1.2346):.3f}" == "-1.235"
    assert tex_number(54.598) == "54.6" and tex_number(999.7) == "1000" and tex_number(8.886e6) == r"8.89 \times 10^{6}"
    assert tex_number(math.inf) == r"\infty" and tex_number(0.4519) == "0.452" and tex_number(2.0e-5) == r"2.00 \times 10^{-5}"
    assert percent_text(0.51534) == "51.5" and percent_text(0.0019302) == "0.193" and percent_text(1.0) == "100"
    assert percent_text(0.93) == "93.0" and percent_text(0.008) == "0.800"
    assert percent_text(3.41e-32) == r"$3.41 \times 10^{-30}$"


@app.function
def test_quiz_answers():
    # Footing 1: variance of x + w with variances 4 and 4 from 400,000 seeded draws. The sample variance has a relative
    # standard error of about sqrt(2 / 400,000) = 0.22 %; a 2 % tolerance fails a correct claim with p < 1e-12.
    rng = np.random.default_rng(11)
    total = rng.normal(0.0, 2.0, 400_000) + rng.normal(0.0, 2.0, 400_000)
    assert abs(float(np.var(total)) / 8.0 - 1.0) < 0.02
    # Footing 2: the area of the density 0.5 over [0, 0.5].
    grid = np.linspace(0.0, 0.5, 101)
    assert abs(float(np.trapezoid(np.full_like(grid, 0.5), grid)) - 0.25) < 1e-12
    # Section 1: SE = 0.2 at n = 100, and SE = 0.1 needs 400 samples. Of 20 runs, 0.91 end outside 2 SE, 6.35 outside 1 SE.
    assert abs(standard_error(2.0, 100) - 0.2) < 1e-12 and samples_for_error(2.0, 0.1) == 400
    assert standard_error(2.0, 200) > 0.14 and samples_for_error(2.0, 0.2) == 100  # 200 samples miss the target
    assert round(20 * two_sided_tail(2.0)) == 1 and round(20 * two_sided_tail(1.0)) == 6
    # Section 2: the median of the exponential with rate 2 is ln 2 / 2 = 0.347; its mean 0.5 lies higher.
    # Check the median by bisection of F(x) = 0.5, without a logarithm.
    lo, hi = 0.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(exp_cdf(mid, 2.0)) < 0.5 else (lo, mid)
    median = float(exp_inverse_cdf(0.5, 2.0))
    assert abs(median - 0.5 * (lo + hi)) < 1e-12 and f"{median:.3f}" == "0.347" and exp_mean(2.0) > median
    # Section 2: u1 = exp(-2) = 0.135 gives the Box-Muller radius 2; u1 = exp(-1/2) = 0.607 gives the radius 1.
    assert abs(float(box_muller_polar(u1_for_radius(2.0), 0.0)[0]) - 2.0) < 1e-12
    assert (f"{u1_for_radius(2.0):.3f}", f"{u1_for_radius(1.0):.3f}", f"{math.exp(-1.0):.3f}") == ("0.135", "0.607", "0.368")
    # Section 3: for mu = 2.5 and sigma_q = 1, the limit of n_eff / n is exp(-mu^2) = 0.19 %.
    limit = neff_fraction_limit(2.5, 1.0)
    assert abs(limit - math.exp(-6.25)) < 1e-12 and f"{100 * limit:.1f}" == "0.2" and f"{1 / limit:.0f}" == "518"
    # Section 3: from sigma_q = 1 the limit rises to its peak at the best width, then falls towards sigma_q = 6.
    best = best_proposal_width(2.5)
    assert 1.0 < best < 6.0
    assert neff_fraction_limit(2.5, 1.0) < neff_fraction_limit(2.5, best) > neff_fraction_limit(2.5, 6.0)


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
    | Beam model: a truncated exponential, drawn with the inverse CDF in `BeamModel.sample` | [`fundamentals/mcl/sensor_models.py`](../../fundamentals/mcl/sensor_models.py) |
    | `n_eff` and four resampling schemes as code | [`fundamentals/mcl/resampling.py`](../../fundamentals/mcl/resampling.py) |

    Notation: $\sigma$ is the standard deviation of one sample, and $n$ is the number of samples.
    $p$ is the target density, $q$ the proposal density, and $\tilde w_i = w_i / \sum_j w_j$ a normalized weight.
    $\sigma_p$ and $\sigma_q$ are the standard deviations of $p$ and $q$.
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
    mo.md(r"""
    ## 1. Average many samples: the error shrinks like $1/\sqrt{n}$

    A particle filter can report the robot position as the mean of its particles.
    But how many particles make that mean trustworthy?
    Simple Monte Carlo works this way: draw $n$ independent samples $x_i$ and average them.
    The average $\hat\mu_n$ is random too, so its error has a spread of its own.
    The variances of the $n$ samples add. The factor $1/n$ then scales this variance by $1/n^2$ (T1).
    So the standard deviation of the average is the standard error $\text{SE} = \sigma/\sqrt{n}$.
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
                $\text{{SE}} = \sigma/\sqrt{{n}} = {_sigma:.1f}/\sqrt{{{_n}}} = {run1["se"]:#.3g}$.
                The {run1["runs"]} final estimates have a standard deviation of ${run1["spread"]:#.3g}$, {run1["spread"] / run1["se"]:.2f} times the SE.
                A standard deviation of only {run1["runs"]} values has its own random error of about {100 * sd_relative_noise(run1["runs"]):.0f} %.
                Left: {run1["runs"]} seeded runs (blue) and the band $\mu \pm 2\,\sigma/\sqrt{{m}}$ after $m$ samples (orange).
                Right: the measured error (black dots) follows the orange line $\sigma/\sqrt{{m}}$, with slope $-1/2$ on log axes.
                While you drag $\sigma$, dashed gray lines keep the picture from before the drag.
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

    1. Drag $n$ to 400. Compare the band width at $m = 100$ and at $m = 400$. By what factor does it shrink?
    2. Press Reset under the formula. Then double $\sigma$. How many samples bring the SE back to its old value?
    3. How many of the {run1["runs"]} runs do you expect outside the band at the end?

    **Observe.** Now $\text{{SE}} = {run1["se"]:#.3g}$. Four times as many samples give ${standard_error(run1["sigma"], 4 * run1["n"]):#.3g}$, half of it.
    {run1["runs"] - run1["inside"]} of {run1["runs"]} runs end outside $\mu \pm 2\,\text{{SE}}$; the normal law expects {run1["runs"] * two_sided_tail(2.0):.1f}.
    One more digit, an SE of ${_se10:#.3g}$, needs {_need:,} samples: {_need / run1["n"]:.0f} times as many.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_average = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_average])
    return (check_average,)


@app.cell(hide_code=True)
def _(check_average, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_average.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Make samples of any shape from uniform numbers

    A computer gives uniform numbers $u$ in $[0, 1)$. A filter needs other shapes, such as exponential or normal noise.
    How can a uniform number take another shape?
    The CDF $F(a) = P(x \le a)$ runs from 0 to 1 (T2), over the same range as $u$ (T3).
    So read the CDF backwards: the inverse CDF turns $u$ into $x = F^{-1}(u)$.
    For the exponential with rate $\lambda$, $F(x) = 1 - e^{-\lambda x}$ and $F^{-1}(u) = -\ln(1-u)/\lambda$.
    For the normal, Box-Muller takes a path through polar coordinates.
    It turns two uniforms into two independent normal samples.
    The first one is $x = \sqrt{-2\ln u_1}\,\cos(2\pi u_2)$, and the second one uses the sine.
    Sources: Devroye (1986), *Non-Uniform Random Variate Generation*, chapter II, and Box and Muller (1958).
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
        "gap": float(cdf_gap(exp_cdf(np.sort(_exp_samples), _lam))), "gap95": dkw_bound(_exp_samples.size, 0.05),
        "exp": sample_summary(_exp_samples), "normal": sample_summary(np.concatenate([_cloud_x, _cloud_y])),
    }
    # The black dot (x, 0) sits on the x axis: below the teal point (x, y) for y > 0, above it for y < 0.
    if _py > 5e-4:
        _where = "straight below the teal point"
    elif _py < -5e-4:
        _where = "straight above the teal point"
    else:
        _where = "on top of the teal point"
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
    # Height 386 gives the same scale on both axes (320 px for 7 units), so the circle stays round.
    _box_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginRight: 20, marginTop: 20, marginBottom: 46,
            style: { fontSize: "13px" },
            x: { domain: [-3.5, 3.5], label: "x", labelAnchor: "center", labelOffset: 38 },
            y: { domain: [-3.5, 3.5], grid: true, label: "y" },
            marks: [
                Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.dot(cloud, { x: "x", y: "y", r: 1.6, fill: "#999999", fillOpacity: 0.5, clip: true }),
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
        height=386,
    )
    mo.vstack(
        [
            shapes,
            mo.hstack([_inverse_plot, _box_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: $u = {_u:.2f}$ maps to $x = F^{{-1}}(u) = {_x:.3f}$, and $F({_x:.3f}) = {sampled["F"]:.3f}$ maps back.
                The black steps show the empirical CDF of {sampled["exp"]["n"]} such samples. They stay close to the wide purple curve $F$.
                Their largest gap from $F$ is $D = {sampled["gap"]:.3f}$. A correct sampler stays below {sampled["gap95"]:.3f} in at least 95 % of runs.
                Right: $u_1 = {_u1:.2f}$ sets the radius $r = {tidy(_r):.3f}$, and $u_2 = {_u2:.2f}$ sets the angle $\theta = {sampled["deg"]:.0f}^\circ$.
                The normal sample is $x = r\cos\theta = {tidy(_px):.3f}$, the black dot on the $x$ axis, {_where}.
                The gray cloud holds {sampled["normal"]["n"] // 2} seeded points $(x, y)$.
                While you drag $\lambda$, a dashed gray curve keeps the old $F$.
                While you drag $u_1$ or $u_2$, a hollow gray circle keeps the old point.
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
    **Analogy.** A race result list maps each rank in percent to a finish time.
    Pick a rank $u$ at random: busy finish times hold many ranks, so they come up often.
    Box-Muller throws a dart: one number sets the distance from the center, the other the direction.

    **Do.** Predict first, then drag to check:

    1. Set $u = 0.50$. Which $x$ comes out? Half of all samples lie below it.
    2. Double $\lambda$. What happens to every sample $x$?
    3. Drag $u_1$ towards 1. Does the point move out or in? Which $u_1$ puts it on the unit circle?

    **Observe.** The {_e["n"]} exponential samples have mean {_e["mean"]:.3f}, and the exponential has mean $1/\lambda = {exp_mean(sampled["lam"]):.3f}$.
    Their median is {_e["median"]:.3f}, and $F^{{-1}}(0.5) = \ln 2/\lambda = {float(exp_inverse_cdf(0.5, sampled["lam"])):.3f}$.
    The radius $r = \sqrt{{-2\ln u_1}}$ falls as $u_1$ rises. It is 1 at $u_1 = e^{{-1/2}} = {u1_for_radius(1.0):.3f}$.
    Of the {_g["n"]:,} Box-Muller values, {100 * _g["inside_one"]:.1f} % lie in $[-1, 1]$; the normal law gives {100 * (1 - two_sided_tail(1.0)):.1f} %.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_shapes = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_shapes])
    return (check_shapes,)


@app.cell(hide_code=True)
def _(check_shapes, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_shapes.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Importance sampling: samples from the wrong distribution

    MCL needs samples of the posterior, but it draws its particles from the motion model.
    Often you cannot sample the target $p$, but you can sample a proposal $q$.
    Can samples of $q$ still give averages under $p$? A mean under $p$ is an integral of $f\,p$ (T4).
    Multiply and divide by $q$: it becomes a mean under $q$.
    So give each sample the weight $w = p(x)/q(x)$. Then weighted averages estimate averages under $p$.
    MCL uses this at every step: the motion model is the proposal, and the posterior is the target.
    Their ratio is the measurement likelihood $p(z \mid x)$, up to a constant.

    When $q$ misses $p$, a few samples take almost all the weight. How many samples still matter then?
    The effective sample size $n_{\text{eff}} = 1/\sum_i \tilde w_i^2$ counts the samples that still matter.
    Here the target has standard deviation 1 and the proposal has mean 0.
    Sources: deck `09-pf-mcl`, pages 8 and 22, and deck `15-slam-gridrbpf`, page 34, of the Freiburg course (private copy).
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
    run3.update({"mu": _mu, "sq": _sq, "n": _n, "limit": neff_fraction_limit(_mu, _sq), "best": best_proposal_width(_mu),
                 "settle": neff_settle_size(_mu, _sq)})
    run3["best_limit"] = neff_fraction_limit(_mu, run3["best"])
    _share = run3["n_eff"] / _n
    _xs = np.linspace(-5.0, 5.0, 201)
    _ytop = 0.7  # top of the density axis: if the tallest bar is cut, a label gives its true height

    def _curve(mu, sigma, name):
        return [{"x": float(a), "y": float(b), "curve": name} for a, b in zip(_xs, normal_pdf(_xs, mu, sigma))]

    _heights, _edges = weighted_histogram(run3["x"], run3["wt"], -5.0, 5.0, 40)
    _bin = float(_edges[1] - _edges[0])
    _k = int(np.argmax(_heights))
    _tall = ([{"x": float(0.5 * (_edges[_k] + _edges[_k + 1])), "y": _ytop, "label": f"↑{_heights[_k]:.2f}"}]
             if _heights[_k] > _ytop else [])
    # The sentence on the run states the ratio share / limit, because a gap of a factor 4 near 0 does not show on the plot.
    _side, _visible = run_vs_limit(_share, run3["limit"])
    _ratio = tex_number(_share / run3["limit"]) if run3["limit"] > 0.0 else r"\infty"
    if _side == "near":
        _versus = "This run lies near the curve."
    elif _visible:
        _versus = rf"This run lies {_side} the curve: its share is ${_ratio}$ times the limit."
    else:
        _versus = (rf"This run looks close to the black curve, but its share is {'only ' if _side == 'below' else ''}"
                   rf"${_ratio}$ times the limit.")
    _h = histogram_verdict(run3["x"], run3["wt"], _mu, _sq, _edges)
    _off_plot = "" if abs(run3["x_w_max"]) <= 5.0 else rf", at $x = {run3['x_w_max']:.2f}$ outside the plot"
    _hist = {
        "spikes": (r"Their weighted histogram (magenta) shows spikes, not the shape of $p$. "
                   rf"One weight above {100 * spike_share(_bin):.0f} % makes a bar taller than the peak of $p$ on its own."),
        "partial": (rf"On the plot, their weighted histogram (magenta) has no bars outside $[{_h['lo']:.2f}, {_h['hi']:.2f}]$. "
                    rf"There $p$ has {percent_text(_h['p_out'])} % of its mass, but $q$ only {percent_text(_h['q_out'])} %."),
        "follows": r"Their weighted histogram (magenta) follows $p$.",
        "noisy": r"Their weighted histogram (magenta) is not yet closer to $p$ than to $q$.",
    }[_h["verdict"]]
    _cut = f"The plot cuts bars above {_ytop}. A number at the top gives the height of the tallest one." if _tall else ""
    _grid = np.geomspace(0.75, 6.0, 150)
    _density_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 46,
            style: { fontSize: "13px" },
            color: { legend: true, domain: ["target p", "proposal q", "weighted samples"],
                     range: [c.state, c.uncertainty, c.weight] },
            x: { domain: [-5, 5], label: "x", labelAnchor: "center", labelOffset: 38 },
            y: { domain: [0, ytop], grid: true, label: "density" },
            marks: [
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "y", fill: c.weight, fillOpacity: 0.45, clip: true }),
                Plot.ruleX(rug, { x: "x", y1: "lo", y2: "hi", stroke: c.data, strokeOpacity: 0.35, clip: true }),
                Plot.line(dens0, { x: "x", y: "y", z: "curve", stroke: c.before, strokeDasharray: "4,4" }),
                Plot.line(qline, { x: "x", y: "y", stroke: "curve", strokeWidth: 7, strokeOpacity: 0.4 }),
                Plot.line(pline, { x: "x", y: "y", stroke: "curve", strokeWidth: 2.5 }),
                Plot.text(tall, { x: "x", y: "y", text: "label", lineAnchor: "top", dy: 3, fill: c.weight,
                                  stroke: "white", strokeWidth: 3, paintOrder: "stroke", fontWeight: "bold" }),
            ],
        })
        """,
        variables={
            "pline": _curve(_mu, 1.0, "target p"),
            "qline": _curve(0.0, _sq, "proposal q"),
            "dens0": (_curve(_v0["mu"], 1.0, "target p") + _curve(0.0, _v0["sq"], "proposal q"))
            if (_v0["mu"], _v0["sq"]) != (_mu, _sq) else [],
            "bars": [{"x1": float(a), "x2": float(b), "y": float(h)} for a, b, h in zip(_edges[:-1], _edges[1:], _heights)],
            "rug": [{"x": float(a), "lo": 0.0, "hi": 0.05} for a in run3["x"]],
            "tall": _tall,
            "ytop": _ytop,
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
            "dot": [{"sq": _sq, "f": _share}],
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
                $n_{{\text{{eff}}}} = {run3["n_eff"]:.1f}$ of $n = {_n}$ samples, so $n_{{\text{{eff}}}}/n$ is {percent_text(_share)} %.
                For large $n$ the share tends to {percent_text(run3["limit"])} %, the black curve. {_versus}
                The weighted mean $\sum_i \tilde w_i x_i = {run3["mean"]:.3f}$ estimates the target mean $\mu = {_mu:.1f}$.
                The largest single weight holds {100 * run3["w_max"]:.1f} % of the total{_off_plot}.
                Left: the teal ticks are the samples of $q$. {_hist} {_cut}
                Right: the magenta dot is this run, and the dotted line marks the best width $\sigma_q^* = {run3["best"]:.2f}$.
                While you drag $\mu$ or $\sigma_q$, dashed gray lines keep the curves from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (run3,)


@app.cell(hide_code=True)
def _(mo, run3):
    if math.isinf(run3["settle"]):
        _settle = r"Here even $\mathbb{E}_q[w^4]$ is infinite. One rare huge weight can pull a run far off the curve, also for large $n$."
    else:
        _settle = (rf"The limit needs $n \gg \mathbb{{E}}_q[w^4]/\mathbb{{E}}_q[w^2]^2 = {tex_number(run3['settle'])}$, "
                   rf"and here $n = {run3['n']}$.")
    mo.md(rf"""
    **Analogy.** You poll one city but want the national opinion. Each answer counts with its group's national share over its share in your poll.
    If one answer takes almost all the weight, your poll is worth one answer.

    **Do.** Predict first, then drag to check:

    1. Set $\mu = 0$ and $\sigma_q = 1$. What are the weights, and what is $n_{{\text{{eff}}}}$?
    2. Drag $\mu$ to 2.5 and keep $\sigma_q = 1$. Is $n_{{\text{{eff}}}}/n$ near a half, a tenth, or far less?
    3. Keep $\mu = 2.5$. Does $n_{{\text{{eff}}}}/n$ keep rising as $\sigma_q$ grows? Guess the best width before you drag.

    **Observe.** Now $n_{{\text{{eff}}}}/n$ is {percent_text(run3["n_eff"] / run3["n"])} %, and its large-$n$ limit is {percent_text(run3["limit"])} %.
    {_settle}
    A run with too few samples usually misses the rare huge weights, so its $n_{{\text{{eff}}}}$ looks too good.
    For $\mu = {run3["mu"]:.1f}$ the best width is $\sigma_q^* = {run3["best"]:.2f}$, with a limit of {percent_text(run3["best_limit"])} %.
    A wider proposal wastes samples where $p$ is small. A narrower one misses the target.
    At or below $\sigma_q = 1/\sqrt{{2}}$, below the slider range, the weights have infinite variance.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_weights = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_weights])
    return (check_weights,)


@app.cell(hide_code=True)
def _(check_weights, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_weights.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _inside2 = 100.0 * (1.0 - two_sided_tail(2.0))
    _settle1, _settle2 = neff_settle_size(1.0, 1.0), neff_settle_size(2.0, 1.0)
    mo.accordion(
        {
            "Derivation: the standard error": mo.md(rf"""
            Why work with the variance? Over independent samples variances add (T1), and standard deviations do not.
            The samples are independent, each with variance $\sigma^2$. Variances of independent terms add.
            A constant factor $c$ scales a variance by $c^2$:

            $$\operatorname{{Var}}(\hat\mu_n) = \operatorname{{Var}}\Big(\frac{{1}}{{n}}\sum_{{i=1}}^{{n}} x_i\Big) = \frac{{1}}{{n^2}}\sum_{{i=1}}^{{n}} \sigma^2 = \frac{{\sigma^2}}{{n}}.$$

            The square root gives $\text{{SE}} = \sigma/\sqrt{{n}}$. The proof needs independence and a finite $\sigma$, not a normal shape.
            Why do {_inside2:.1f} % of the runs end inside $\pm 2\,\text{{SE}}$? The variance gives only the width, not the shape.
            The central limit theorem adds the bell shape: {_inside2:.1f} % of the runs end inside $\pm 2\,\text{{SE}}$.
            The test `test_standard_error_matches_the_spread_of_repeated_estimates` checks the formula with uniform samples.
            Why ask how noisy $s$ is? Section 1 compares the spread of a few runs with the SE.
            A standard deviation $s$ of $m$ normal values is random too: $\operatorname{{Var}}(s^2) = 2\sigma^4/(m-1)$.
            The delta method gives $s$ a standard deviation of about $\sigma/\sqrt{{2(m-1)}}$.
            The test `test_sd_noise_matches_the_chi_law` checks this against the exact law of $s$.
            """),
            "Derivation: the inverse CDF": mo.md(r"""
            Why invert $F$? The CDF $F(a) = P(x \le a)$ (T2) takes values in $[0, 1]$, the range of $u$.
            $F$ rises from 0 to 1 and is right-continuous. Define $F^{-1}(u) = \inf\{x : F(x) \ge u\}$.
            Why the infimum? $F$ can jump or stay flat, and then a plain inverse does not exist.
            Then $F^{-1}(u) \le a$ holds exactly when $u \le F(a)$.
            Take $u$ uniform on $[0, 1)$ and $x = F^{-1}(u)$. The last step uses $P(u \le c) = c$ (T3). For every $a$:

            $$P(x \le a) = P\big(F^{-1}(u) \le a\big) = P\big(u \le F(a)\big) = F(a).$$

            So $x$ has the CDF $F$, even if $F$ has jumps or flat parts (Devroye 1986, chapter II, section 2).
            For a continuous and strictly increasing $F$, such as the exponential, $F^{-1}$ is the ordinary inverse.
            Solve $u = 1 - e^{-\lambda x}$ for $x$: $x = -\ln(1-u)/\lambda$.
            Why a bound on the gap? It tells a correct sampler from a broken one.
            The empirical CDF of $n$ correct samples stays within $\sqrt{\ln(2/\alpha)/(2n)}$ of $F$ with a probability of at least $1 - \alpha$.
            This is the Dvoretzky-Kiefer-Wolfowitz inequality with the constant of Massart (1990).
            The test `test_inverse_cdf_inverts_the_cdf_by_bisection` solves $F(x) = u$ without a logarithm.
            The test `test_inverse_transform_samples_follow_the_exponential` measures the largest CDF gap of a long seeded run.
            The tests `test_cdf_gap_matches_a_dense_scan` and `test_dkw_bound_holds_in_seeded_runs` check the gap $D$ and its bound.
            """),
            "Derivation: Box-Muller": mo.md(r"""
            Why go through two dimensions? One normal alone needs the inverse of its CDF, and a pair has a simpler form.
            Two independent standard normals $(x, y)$ have the density $\frac{1}{2\pi}e^{-(x^2+y^2)/2}$.
            Why polar coordinates? This density depends only on the radius $r$.
            Polar coordinates give $dx\,dy = r\,dr\,d\theta$. So $(r, \theta)$ has the density $\frac{1}{2\pi}\cdot r\,e^{-r^2/2}$.
            The density factors. The angle $\theta$ is uniform on $[0, 2\pi)$, so $\theta = 2\pi u_2$.
            Why square the radius? Then the radius part becomes an exponential, and section 2 samples that.
            Set $s = r^2$. Then $ds = 2r\,dr$, so $r\,e^{-r^2/2}\,dr = \tfrac12 e^{-s/2}\,ds$.
            So $s$ has the density $\tfrac12 e^{-s/2}$: an exponential with rate $\lambda = \tfrac12$.
            The inverse CDF of section 2 gives $s = -2\ln(1 - u_1)$.
            Because $1 - u_1$ is uniform too, $r = \sqrt{-2\ln u_1}$ works as well.
            Sheet 04 names the two uniforms the other way round. Both are uniform, so the result is the same.
            The test `test_box_muller_jacobian_gives_the_normal_density` checks the density with finite differences.
            """),
            r"Derivation: importance weights and $n_{\mathrm{eff}}$": mo.md(rf"""
            Why multiply and divide by $q$? A mean under $p$ is an integral of $f\,p$ (T4), but the samples come from $q$.
            For any function $f$, multiply and divide by $q$:

            $$\mathbb{{E}}_p[f(x)] = \int f(x)\,p(x)\,dx = \int f(x)\,\frac{{p(x)}}{{q(x)}}\,q(x)\,dx = \mathbb{{E}}_q[f(x)\,w(x)].$$

            This needs $q(x) > 0$ wherever $p(x) > 0$ (deck `09-pf-mcl`, page 8; Owen 2013, chapter 9).
            Why a count of samples? Equal weights make every sample count, and one dominant weight makes one count.
            The normalized weights give $n_{{\text{{eff}}}} = (\sum_i w_i)^2 / \sum_i w_i^2$.
            For large $n$ the law of large numbers gives the limit, since $\mathbb{{E}}_q[w] = 1$:

            $$\frac{{n_{{\text{{eff}}}}}}{{n}} = \frac{{\big(\frac{{1}}{{n}}\sum_i w_i\big)^2}}{{\frac{{1}}{{n}}\sum_i w_i^2}} \to \frac{{(\mathbb{{E}}_q[w])^2}}{{\mathbb{{E}}_q[w^2]}} = \frac{{1}}{{\mathbb{{E}}_q[w^2]}}.$$

            Why can a run differ from this limit? The mean of $w^2$ over $n$ samples is random too.
            The mean of $w^2$ has the relative standard deviation $\sqrt{{(\mathbb{{E}}_q[w^4]/\mathbb{{E}}_q[w^2]^2 - 1)/n}}$.
            So the limit needs $n \gg \mathbb{{E}}_q[w^4]/\mathbb{{E}}_q[w^2]^2$.
            With fewer samples, a run usually misses the rare huge weights. Then $n_{{\text{{eff}}}}/n$ lies above its limit.
            Why compute $\mathbb{{E}}_q[w^k]$? The limit needs $k = 2$, and the settling size needs $k = 4$.
            For $p = \mathcal{{N}}(\mu, 1)$ and $q = \mathcal{{N}}(0, \sigma_q^2)$, complete the square in $\int p^k/q^{{k-1}}\,dx$:

            $$\mathbb{{E}}_q[w^k] = \frac{{\sigma_q^k}}{{\sqrt{{k\sigma_q^2 - k + 1}}}}\,\exp\Big(\frac{{k(k-1)\,\mu^2}}{{2\,(k\sigma_q^2 - k + 1)}}\Big), \qquad k\sigma_q^2 > k - 1.$$

            For $k = 2$ this gives $\mathbb{{E}}_q[w^2] = \frac{{\sigma_q^2}}{{\sqrt{{2\sigma_q^2 - 1}}}}\exp\big(\frac{{\mu^2}}{{2\sigma_q^2 - 1}}\big)$.
            For $\sigma_q \le 1/\sqrt{{2}}$ the integral diverges: the weights have infinite variance.
            For $\sigma_q = 1$ the ratio $\mathbb{{E}}_q[w^4]/\mathbb{{E}}_q[w^2]^2$ is $e^{{4\mu^2}}$: ${tex_number(_settle1)}$ for $\mu = 1$ and ${tex_number(_settle2)}$ for $\mu = 2$.
            For a target with standard deviation $\sigma_p$, measure $x$ in units of $\sigma_p$: use $\sigma_q/\sigma_p$ and $\mu/\sigma_p$.
            Why set a derivative to zero? The best width makes $\mathbb{{E}}_q[w^2]$ smallest, so the limit $1/\mathbb{{E}}_q[w^2]$ is largest.
            Set the derivative of $\mathbb{{E}}_q[w^2]$ to zero: $t = 2\sigma_q^2 - 1$ solves $t^2 - (1 + 2\mu^2)\,t - 2\mu^2 = 0$.
            Its positive root gives the best width $\sigma_q^*$. For $\mu = 0$ it is $\sigma_q^* = 1$: the proposal equals the target.
            Tests: `test_weight_moments_match_a_grid_integral`, `test_neff_fraction_matches_a_long_monte_carlo_run`,
            `test_neff_of_short_runs_is_too_good_for_heavy_tailed_weights`, `test_best_width_matches_a_brute_force_search`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _n, _z, _r = 1000, 2.0, 0.25
    _mean, _var = sensor_posterior(_z, _r)
    _sp = math.sqrt(_var)
    _m2 = weight_second_moment(_mean, 1.0, sigma_p=_sp)
    _settle = neff_settle_size(_mean, 1.0, sigma_p=_sp)
    _mean2, _var2 = sensor_posterior(_z, _r / 2.0)
    _m2_sharp = weight_second_moment(_mean2, 1.0, sigma_p=math.sqrt(_var2))
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** Your particle filter draws {_n:,} particles from the motion model $q = \mathcal{{N}}(0, 1)$.
            A sensor reads $z = {_z:g}$ with noise variance $r = {_r:g}$. So the posterior is $p = \mathcal{{N}}({_mean:.1f}, {_var:.1f})$.
            About how many particles still count? Does the count rise or fall when the sensor gets twice as precise?
            Explain why to a friend before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    Measure $x$ in units of $\sigma_p = {_sp:.3f}$. Then $\sigma_q/\sigma_p = {1.0 / _sp:.2f}$ and $\mu/\sigma_p = {_mean / _sp:.2f}$.
                    The last derivation gives $\mathbb{{E}}_q[w^2] = {_m2:.2f}$, so about $n/\mathbb{{E}}_q[w^2] \approx {_n / _m2:.0f}$ particles count.
                    The weight $w = p/q$ is the sensor likelihood $\mathcal{{N}}(z; x, r)$ over a constant, so it stays bounded.
                    Here $\mathbb{{E}}_q[w^4]/\mathbb{{E}}_q[w^2]^2 = {_settle:.1f}$ is far below $n$. So one run of {_n:,} particles shows about {_n / _m2:.0f} too.
                    With $r = {_r / 2.0:g}$ the posterior shrinks to $\mathcal{{N}}({_mean2:.2f}, {_var2:.3f})$, and only about {_n / _m2_sharp:.0f} particles count.
                    The count falls: a sharper likelihood covers fewer particles of $q$.
                    Resampling copies those few particles. A proposal that uses the measurement puts more particles there from the start.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and the last derivation.
            The posterior is the product of two Gaussians, as in the notebook `robotics/06_kalman_1d.py`.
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
