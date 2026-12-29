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
def quantile_ranks(n, q, mass=0.95):
    """Ranks (r, s) of the sorted samples x_(1) <= ... <= x_(n) that enclose the true q-quantile x_q.

    The count K of samples at or below x_q is Bin(n, q) for every continuous distribution.
    x_(r) <= x_q < x_(s) holds exactly when r <= K <= s - 1. So the central range (k_lo, k_hi) of score_range
    gives r = k_lo and s = k_hi + 1, with the same probability. r = 0 means no lower end, s = n + 1 no upper end.
    Returns (r, s, coverage).
    """
    k_lo, k_hi, cover = score_range(n, q, mass)
    return k_lo, k_hi + 1, cover


@app.function
def quantile_interval(samples, q, mass=0.95):
    """Interval [x_(r), x_(s)] for the q-quantile of the distribution behind the samples. No distribution is assumed.

    The ranks come from quantile_ranks. A missing end is -inf or inf. Returns (low, high, coverage).
    """
    x = np.sort(np.asarray(samples, dtype=float))
    r, s, cover = quantile_ranks(len(x), q, mass)
    low = float(x[r - 1]) if r >= 1 else -math.inf
    high = float(x[s - 1]) if s <= len(x) else math.inf
    return low, high, cover


@app.function
def samples_for_upper_end(q, mass=0.95):
    """Fewest samples whose largest value can bound the q-quantile from above: the smallest n with q^n <= (1 - mass) / 2.

    q^n is the chance that all n samples lie below the true quantile, the perfect run of section 1.
    """
    tail = (1.0 - mass) / 2.0
    n = max(1, math.ceil(math.log(tail) / math.log(q)))
    while q**n > tail:  # the two loops repair a rounding error of the logarithms at the boundary
        n += 1
    while n > 1 and q ** (n - 1) <= tail:
        n -= 1
    return n


@app.function
def layout_example():
    """The two-level example of section 1: m trials (objects) on each layout, correlation rho of two trials on one layout."""
    return {"m": 5, "rho": 0.25}


@app.function
def design_effect(m, rho):
    """Variance factor 1 + (m - 1) rho of the rate when the trials come in groups of m that share one layout (Kish 1965)."""
    return 1.0 + (m - 1.0) * rho


@app.function
def layout_standard_errors(p, n, m, rho):
    """Standard errors of k/n for n trials on n/m layouts, m trials on each layout, by the law of total variance.

    Layout i has its own success probability p_i with the mean p and the variance rho p (1 - p).
    "within": sqrt(E[Var(k/n | layouts)]) = sqrt(p (1 - p) (1 - rho) / n), the spread of re-runs on fixed layouts.
    "total": sqrt(p (1 - p) (1 + (m - 1) rho) / n), the spread when each run draws new layouts.
    "independent": sqrt(p (1 - p) / n). "worth": n / (1 + (m - 1) rho), independent trials with the same spread.
    """
    v = p * (1.0 - p) / n
    return {"independent": math.sqrt(v), "within": math.sqrt(v * (1.0 - rho)),
            "total": math.sqrt(v * design_effect(m, rho)), "worth": n / design_effect(m, rho)}


@app.function
def layout_rates(p, rho, layouts, seed):
    """Seeded success probabilities of `layouts` layouts: Beta(a, b) with the mean p and a + b = 1/rho - 1.

    Two trials on one layout then correlate by rho. rho = 0 gives the same p on every layout.
    """
    if rho <= 0.0:
        return np.full(layouts, float(p))
    total = 1.0 / rho - 1.0
    return np.random.default_rng(seed).beta(p * total, (1.0 - p) * total, size=layouts)


@app.function
def instance_rate(p, m, rho):
    """P(all m trials of one layout succeed) = E[p_i^m] for the Beta layout rates of layout_rates.

    E[p_i^m] = prod over j < m of (a + j) / (a + b + j), with a = p (1/rho - 1) and b = (1 - p)(1/rho - 1).
    rho = 0 gives p^m: independent objects.
    """
    if rho <= 0.0:
        return p**m
    a, total = p * (1.0 / rho - 1.0), 1.0 / rho - 1.0
    return math.prod((a + j) / (total + j) for j in range(m))


@app.function
def layout_demo(p=0.9, layouts=30, runs=2000, seed=4):
    """The two-level example of the derivation: the spread of the rate k/n over seeded runs, measured two ways.

    "frozen": one draw of the layouts, then `runs` re-runs on these layouts. "fresh": new layouts in each run.
    Also the formulas of layout_standard_errors and the instance rates. n = layouts * m trials in each run.
    """
    ex = layout_example()
    m, rho = ex["m"], ex["rho"]
    n = layouts * m
    rng = np.random.default_rng(seed)
    frozen = layout_rates(p, rho, layouts, seed + 1)
    k_frozen = rng.binomial(m, np.broadcast_to(frozen, (runs, layouts))).sum(axis=1)
    fresh = layout_rates(p, rho, layouts * runs, seed + 2).reshape(runs, layouts)
    k_fresh = rng.binomial(m, fresh).sum(axis=1)
    return {"p": p, "m": m, "rho": rho, "layouts": layouts, "n": n, "runs": runs,
            "frozen": float(np.std(k_frozen / n)), "fresh": float(np.std(k_fresh / n)),
            "frozen_mean": float(np.mean(k_frozen / n)), **layout_standard_errors(p, n, m, rho),
            "instance": instance_rate(p, m, rho), "instance_independent": p**m}


@app.function
def normal_quantile(u):
    """Phi^-1(u) for 0 < u < 1: the threshold z_for(|2u - 1|) with the sign of u - 1/2."""
    return math.copysign(z_for(abs(2.0 * u - 1.0)), u - 0.5)


@app.function
def episode_outcomes(p_a, p_b, rho, n, runs, seed, same=True):
    """Seeded outcomes of two policies in `runs` benchmarks of n episodes. Two bool arrays (runs, n), True = success.

    Episode i has an ease e_i ~ N(0, 1). Policy X succeeds when sqrt(rho) e_i + sqrt(1 - rho) w_iX < Phi^-1(p_X),
    with its own noise w_iX ~ N(0, 1). So X succeeds with the probability p_X, and rho is the share of the
    hidden variance that the episode decides. same=False gives policy B its own episodes.
    """
    rng = np.random.default_rng(seed)
    ease_a = rng.standard_normal((runs, n))
    ease_b = ease_a if same else rng.standard_normal((runs, n))
    own = rng.standard_normal((2, runs, n))
    a = math.sqrt(rho) * ease_a + math.sqrt(1.0 - rho) * own[0] < normal_quantile(p_a)
    b = math.sqrt(rho) * ease_b + math.sqrt(1.0 - rho) * own[1] < normal_quantile(p_b)
    return a, b


@app.function
def paired_score(a, b):
    """McNemar's statistic in score form for two policies on the same episodes (last axis): (w_A - w_B) / sqrt(w_A + w_B).

    w_A counts the episodes that only A solves. This is the score of section 2 for w_A wins in w_A + w_B
    disagreements at the candidate rate 1/2. It is 0 when the policies never disagree.
    """
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    w_a, w_b = np.sum(a & ~b, axis=-1), np.sum(~a & b, axis=-1)
    return np.where(w_a + w_b > 0, (w_a - w_b) / np.sqrt(np.maximum(w_a + w_b, 1)), 0.0)


@app.function
def unpaired_score(a, b):
    """Score of the two-proportion test for two independent runs of n trials each (last axis).

    (p_A - p_B) / sqrt(p (1 - p) 2 / n), with the pooled rate p. 0 when p is 0 or 1.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = a.shape[-1]
    p_a, p_b = a.mean(axis=-1), b.mean(axis=-1)
    pooled = 0.5 * (p_a + p_b)
    se = np.sqrt(pooled * (1.0 - pooled) * 2.0 / n)
    return np.where(se > 0, (p_a - p_b) / np.where(se > 0, se, 1.0), 0.0)


@app.function
def comparison_example():
    """The comparison of section 2: two true rates, episodes in one benchmark, the share rho that the episode decides."""
    return {"p_a": 0.80, "p_b": 0.70, "n": 100, "rho": 0.8, "runs": 2000, "seed": 9}


@app.function
def comparison_power(p_a, p_b, rho, n, runs, seed, z):
    """Share of seeded benchmarks in which each design finds the gap: |score| > z.

    "paired": both policies on the same episodes, paired_score. "unpaired": separate episodes, unpaired_score.
    "disagree": the mean number of episodes that exactly one policy solves.
    """
    a, b = episode_outcomes(p_a, p_b, rho, n, runs, seed, same=True)
    a2, b2 = episode_outcomes(p_a, p_b, rho, n, runs, seed + 1, same=False)
    return {"paired": float(np.mean(np.abs(paired_score(a, b)) > z)),
            "unpaired": float(np.mean(np.abs(unpaired_score(a2, b2)) > z)),
            "disagree": float(np.mean(np.sum(a != b, axis=-1)))}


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
        ("How do n latency samples give a 95 % interval for the p99 latency?",
         "The count of samples below the true p99 is Bin(n, 0.99). Its central range $k_{\\mathrm{lo}}$ to $k_{\\mathrm{hi}}$ gives two ranks: "
         "the p99 lies between the $k_{\\mathrm{lo}}$-th and the ($k_{\\mathrm{hi}}$ + 1)-th fastest sample. "
         f"Below {samples_for_upper_end(0.99)} samples, no sample bounds the p99 from above."),
        ("Each layout of a benchmark carries m objects, and two objects on one layout correlate by ρ. What happens to the error bar?",
         "The variance of the rate grows by the design effect 1 + (m − 1)ρ. So n object trials count as only "
         "n / (1 + (m − 1)ρ) independent trials. Re-runs on the same frozen layouts show only the part (1 − ρ)."),
        ("Two policies run on the same seeded episodes. Which episodes decide the comparison, and how?",
         "Only the episodes that exactly one policy solves. If the policies are equal, A wins each of them with the "
         "probability 1/2. They differ when the Wilson interval of A's wins excludes 1/2: McNemar's test."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A trial: 0 or 1",
         r"A trial with the success probability $p$ is a variable that is 1 with the probability $p$ and 0 otherwise. "
         r"Its mean is $p$ and its variance $p(1-p)$."),
        ("T2", "Independent variances add",
         "The variance of a sum of independent variables is the sum of their variances."),
        ("T3", "Normal band: 95 percent within 1.96",
         r"A standard normal variable $Z$ has $P(\lvert Z \rvert \le 1.96) = 0.950$, to three digits."),
        ("T4", "Total probability: sum over cases",
         "The probability of an event is the sum, over all separate cases, "
         "of the chance of the case times the chance of the event in that case."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Rate spread shrinks like root n", ["T1", "T2"]),
        ("W", "Wilson keeps every unsurprising rate", ["S", "T3"]),
        ("C", "Coverage: an exact sum over counts", ["W", "T4"]),
        ("G", "Honest error bars near 100 percent", ["W", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A trial succeeds with the chance 0.9 and fails otherwise. What is the variance of its 0 or 1 outcome?",
         "0.09", ["0.9", "0.81", "0.3"],
         r"The variance is $p(1-p) = 0.9 \cdot 0.1 = 0.09$ (T1). 0.81 is $p^2$, the square of the mean. "
         "0.3 is the standard deviation, the square root of the variance. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 1."),
        ("footing", "You average 100 independent samples, each with the standard deviation 2. "
                    "What is the standard deviation of the average?",
         "0.2", ["0.02", "2", "20"],
         r"Variances add (T2), so the average has the variance $4/100$ and the standard deviation $2/\sqrt{100} = 0.2$. "
         "0.02 divides by n instead of the square root of n. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        ("footing", "Z is a standard normal variable. With what probability does it land between -1.96 and 1.96?",
         "0.95", ["0.975", "0.68", "0.99"],
         r"$P(|Z| \le 1.96) = 0.95$ (T3). 0.975 is the one-sided $P(Z \le 1.96)$. "
         "0.68 belongs to the band of one standard deviation. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 1."),
        (1, "p = 0.95 and n = 50. You quadruple n to 200. What happens to the standard error?",
         "It halves", ["It falls to a quarter", "It stays the same", "It doubles"],
         r"$\sqrt{p(1-p)/n}$ falls like $1/\sqrt{n}$, so four times the trials halve it. "
         "'A quarter' forgets the square root: that is what happens to the variance."),
        (1, "A policy fails 5 % of its trials. How often does a run of 50 trials score 50 of 50?",
         "About 8 %", ["About 95 %", "Never", "About 50 %"],
         r"$0.95^{50} = 0.077$: each trial must succeed, and the chances multiply. "
         "'About 95 %' reads the rate of one trial as the rate of a perfect run."),
        (2, "A run scores 50 of 50. Where does its 95 % Wilson interval start?",
         "About 93 %", ["At 100 %", "About 98 %"],
         r"$n/(n + z^2) = 50/(50 + 1.96^2) = 0.929$. "
         "'At 100 %' is the Wald interval: it takes the standard error at p̂ = 1, which is 0."),
        (2, "Policies A and B run on the same seeded episodes. Which episodes decide McNemar's test?",
         "Those that exactly one policy solves", ["Those that both policies solve", "All episodes, weighted evenly"],
         r"An episode that both solve, or both fail, says nothing about which policy is better. "
         "In the others, equal policies win with the chance 1/2 each. "
         "'All episodes' ignores that an easy episode helps both policies."),
        (3, "n = 50 trials and the true rate p = 0.99. About how often does the 95 % Wald interval contain p?",
         "About 39 %", ["About 95 %", "About 61 %", "About 99 %"],
         r"A run with 50 of 50 gets the Wald interval [1, 1], which misses p. "
         r"That run has the chance $0.99^{50} = 0.61$. So Wald covers at most $1 - 0.61 = 0.39$. "
         "61 % is the chance of the perfect run itself. 95 % trusts the label of the method."),
        (3, "What does the promise of a 95 % interval say?",
         "About 95 % of runs give an interval with p", ["This one interval holds p with 95 % chance",
                                                         "95 % of the trials succeed", "p lies in the middle 95 % of it"],
         "The promise is about the method over many runs, as section 3 counts them. "
         "One interval either holds p or it does not. "
         "'This one interval holds p with 95 % chance' puts the chance on one interval."),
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


@app.function
def test_quantile_interval_covers_a_lognormal_p99():
    # Seeded lognormal latencies with a known p99: exp(mu + sigma Phi^-1(0.99)). For 10,000 runs of n samples, the
    # share of intervals that contain it must match the coverage of quantile_ranks. The standard error of a share
    # near 0.96 is below 0.002, and the tolerance 0.01 is 5 of them: a correct interval fails with a probability
    # below 1e-6 for each n. With fewer samples than samples_for_upper_end, the upper end must be missing.
    mu, sigma, q = math.log(0.2), 0.25, 0.99
    true_p99 = math.exp(mu + sigma * normal_quantile(q))
    rng = np.random.default_rng(31)
    for n in (400, 1000):
        x = np.sort(rng.lognormal(mu, sigma, size=(10_000, n)), axis=1)
        r, s, cover = quantile_ranks(n, q)
        hit = (x[:, r - 1] <= true_p99) & (true_p99 < x[:, s - 1])
        assert abs(hit.mean() - cover) < 0.01 and cover >= 0.95
        low, high, _ = quantile_interval(x[0], q)
        assert low == x[0, r - 1] and high == x[0, s - 1]
    assert quantile_interval(rng.lognormal(mu, sigma, 300), q)[1] == math.inf


@app.function
def test_samples_for_upper_end_by_brute_force():
    # Brute force with quantile_ranks: n samples have an upper end, n - 1 samples have none. No randomness.
    for q in (0.9, 0.95, 0.99, 0.999):
        for mass in (0.9, 0.95):
            n = samples_for_upper_end(q, mass)
            assert quantile_ranks(n, q, mass)[1] <= n
            assert quantile_ranks(n - 1, q, mass)[1] == n
    assert abs(normal_quantile(0.975) - 1.959964) < 1e-6 and abs(normal_quantile(0.1) + 1.281552) < 1e-6


@app.function
def test_layout_spread_matches_the_law_of_total_variance():
    # Two-level Monte Carlo: Beta layout rates, then Bin(m, p_i) on each layout. 40,000 seeded runs give the spread
    # of k/n with a relative standard error below 0.5 %. The tolerance 3 % is more than 6 of them: a correct formula
    # fails with a probability below 1e-8. The "within" part is the mean of the exact conditional variance
    # sum_i m p_i (1 - p_i) / n^2 over 4,000 frozen draws, with a relative standard error near 1 %; tolerance 6 %.
    for p, m, rho, layouts in [(0.9, 5, 0.25, 30), (0.6, 8, 0.1, 20), (0.95, 2, 0.5, 30)]:
        n = m * layouts
        se = layout_standard_errors(p, n, m, rho)
        rates = layout_rates(p, rho, 40_000 * layouts, seed=7).reshape(40_000, layouts)
        k = np.random.default_rng(8).binomial(m, rates).sum(axis=1)
        assert abs(np.std(k / n) / se["total"] - 1.0) < 0.03
        assert abs(rates.mean() - p) < 0.005 and abs(rates.var() / (rho * p * (1.0 - p)) - 1.0) < 0.03
        within = np.mean(np.sum(m * rates[:4000] * (1.0 - rates[:4000]), axis=1) / n**2)
        assert abs(math.sqrt(within) / se["within"] - 1.0) < 0.06
    # Exact ends: rho = 0 is the binomial law, rho = 1 makes each layout all or nothing (design effect m).
    assert design_effect(5, 0.0) == 1.0 and design_effect(5, 1.0) == 5.0
    assert layout_standard_errors(0.9, 150, 5, 0.0)["total"] == standard_error(0.9, 150)


@app.function
def test_instance_rate_matches_monte_carlo():
    # E[p_i^m] for Beta layout rates against 400,000 seeded layouts (standard error below 0.001, tolerance 0.005).
    for p, m, rho in [(0.9, 5, 0.25), (0.9, 8, 0.1), (0.7, 3, 0.5)]:
        rates = layout_rates(p, rho, 400_000, seed=12)
        assert abs(np.mean(rates**m) - instance_rate(p, m, rho)) < 0.005
        assert instance_rate(p, m, rho) >= p**m  # Jensen: shared difficulty puts the failures on fewer layouts
    assert instance_rate(0.9, 8, 0.0) == 0.9**8


@app.function
def test_paired_score_is_the_wilson_test_at_one_half():
    # Brute force over all win counts: |paired score| > z exactly when 1/2 lies outside the Wilson interval of
    # w_A wins in w_A + w_B disagreements. Both sides are the same score test. No randomness.
    z = z_for(0.95)
    for d in range(1, 61):
        for w_a in range(d + 1):
            a = np.array([True] * w_a + [False] * (d - w_a) + [True, False])  # two concordant episodes
            b = np.array([False] * w_a + [True] * (d - w_a) + [True, False])
            low, high = wilson_interval(w_a, d, z)
            assert (abs(float(paired_score(a, b))) > z) == (not low <= 0.5 <= high)
    # Var(a_i - b_i) = Var(a_i) + Var(b_i) - 2 Cov(a_i, b_i): the identity behind the gain of pairing.
    a, b = (np.random.default_rng(1).random((2, 500)) < 0.7).astype(float)
    assert abs(np.var(a - b) - (np.var(a) + np.var(b) - 2.0 * np.mean((a - a.mean()) * (b - b.mean())))) < 1e-12


@app.function
def test_episode_outcomes_have_the_stated_rates():
    # 200,000 seeded episodes: each rate within 5 standard errors (false failure below 1e-6 per check).
    # The share of disagreements has closed forms at the two ends: p_A (1 - p_B) + p_B (1 - p_A) for independent
    # outcomes (rho = 0 or separate episodes), and |p_A - p_B| when the episode decides everything (rho -> 1).
    p_a, p_b, n = 0.8, 0.7, 200_000
    tol = 5.0 * math.sqrt(0.25 / n)
    for rho, same, disagree in [(0.0, True, p_a * (1 - p_b) + p_b * (1 - p_a)),
                                (0.8, False, p_a * (1 - p_b) + p_b * (1 - p_a)), (0.999999, True, p_a - p_b)]:
        a, b = episode_outcomes(p_a, p_b, rho, n, 1, seed=3, same=same)
        assert abs(a.mean() - p_a) < tol and abs(b.mean() - p_b) < tol
        assert abs(np.mean(a != b) - disagree) < tol + 0.002


@app.function
def test_quiz_answers():
    z = z_for(0.95)
    # Footing 1: one trial with p = 0.9 has the variance 0.09; p^2 = 0.81; the standard deviation 0.3.
    assert abs(standard_error(0.9, 1) ** 2 - 0.09) < 1e-12 and abs(standard_error(0.9, 1) - 0.3) < 1e-12
    # Footing 2: the average of 100 samples with sd 2 has sd 0.2. 20,000 seeded averages estimate it with a relative
    # standard error of 1/sqrt(40,000) = 0.5 %. A 5 % tolerance is 10 standard errors: p < 1e-20.
    averages = np.random.default_rng(41).normal(0.0, 2.0, (20_000, 100)).mean(axis=1)
    assert abs(float(np.std(averages)) / 0.2 - 1.0) < 0.05
    # Footing 3: P(|Z| <= 1.96) = 0.950; one-sided 0.975; one sd 0.68.
    assert abs(confidence_of(1.96) - 0.95) < 1e-4 and abs((1.0 + confidence_of(1.96)) / 2.0 - 0.975) < 1e-4
    assert abs(confidence_of(1.0) - 0.68) < 0.005 and abs(z - 1.96) < 0.001
    # Section 1: quadruple n halves the standard error; 50 of 50 at p = 0.95 has the chance 0.077.
    assert abs(standard_error(0.95, 200) / standard_error(0.95, 50) - 0.5) < 1e-12
    assert abs(float(binomial_pmf(50, 0.95)[-1]) - 0.077) < 0.001
    # Section 2: Wilson starts at 0.929 for 50 of 50; Wald gives [1, 1]; 49/50 = 0.98.
    assert abs(float(wilson_interval(50, 50, z)[0]) - 0.929) < 0.001
    assert float(wald_interval(50, 50, z)[0]) == 1.0 and float(wald_interval(50, 50, z)[1]) == 1.0
    # Section 2: McNemar's score ignores the episodes where both policies agree.
    rng = np.random.default_rng(42)
    a, b = rng.random(200) < 0.8, rng.random(200) < 0.7
    agree = a == b
    a2, b2 = np.where(agree, True, a), np.where(agree, True, b)
    assert float(paired_score(a, b)) == float(paired_score(a2, b2))
    # Section 3: Wald covers p = 0.99 at n = 50 with 0.395; the perfect run has the chance 0.605.
    assert abs(float(coverage(50, z, 0.99, "wald")[0]) - 0.39) < 0.01 and abs(0.99**50 - 0.61) < 0.01
    # Section 3: over many seeded runs, the share of Wilson intervals that hold p matches the exact coverage.
    # 20,000 runs: standard error sqrt(0.94 * 0.06 / 20,000) = 0.0017; the 0.01 tolerance is 5.9 of them, p < 1e-8.
    counts = simulate_runs(0.7, 100, 20_000, seed=3)
    low, high = wilson_interval(counts, 100, z)
    assert abs(float(np.mean((low <= 0.7) & (0.7 <= high))) - float(coverage(100, z, 0.7)[0])) < 0.01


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
    A second run of the same {_n} trials can give another count.
    So the score of {100 * _k / _n:.0f} % is a sample, and a sample needs an error bar.

    | Where this idea lives in the repository | File |
    |---|---|
    | Wilson interval, interval of a difference, exact power | [`vla/vla_lab/benchmark_stats.py`](../../vla/vla_lab/benchmark_stats.py) |
    | Lesson A: error bars for the trial counts of VLA papers | [`vla/tools/iclr26_benchmark_ci.py`](../../vla/tools/iclr26_benchmark_ci.py) |
    | pi0.5 on LIBERO: every success rate with its error bar | [`vla/libero_eval/README.md`](../../vla/libero_eval/README.md) |
    | LIBERO report: `rate_row` gives each task its Wilson interval | [`vla/tools/libero_eval_report.py`](../../vla/tools/libero_eval_report.py) |
    | VABAR lesson, Stages 2 and 4: layouts drawn first, the object or the instance as one trial | [`integrations/vabar/README.md`](../../integrations/vabar/README.md) |
    | RL and VLA policies behind one evaluator. `evaluate_policy_across_regimes` gives each policy the same seeded episodes. | [`integrations/robodojo/README.md`](../../integrations/robodojo/README.md), [`benchmarks/unified_policy_benchmark.py`](../../benchmarks/unified_policy_benchmark.py) |
    | Policy server: p50, p95 and p99 latency from measured requests | [`integrations/serving_reliability/README.md`](../../integrations/serving_reliability/README.md) |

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
    ## 1. One policy, many scores

    A score such as 49 of 50 looks exact. How far would a second run of the same policy move it?
    To answer, model each trial as a coin toss with the heads probability $p$ (T1).
    The count $k$ of successes then follows the binomial distribution $P(k \mid n, p) = \binom{n}{k}\, p^k (1-p)^{n-k}$.
    The observed rate $\hat p = k/n$ scatters around $p$. Variances of independent trials add (T2).
    So its standard deviation is the standard error $\operatorname{SE}(\hat p) = \sqrt{p(1-p)/n}$.
    Source: Wasserman (2004), *All of Statistics*, chapters 2 and 3.

    The same law counts more than successes. Take $n$ latency samples of a policy server and the level $q = 0.99$.
    Each sample lies below the true 99th percentile, the p99, with the probability $q$.
    So the count of samples below the p99 is $\operatorname{Bin}(n, q)$.
    Its central range $k_{lo}$ to $k_{hi}$ gives two ranks in the sorted samples.
    The p99 lies between the $k_{lo}$-th and the $(k_{hi}+1)$-th fastest sample.
    The shape of the latency distribution does not enter (Conover 1999, *Practical Nonparametric Statistics*, chapter 3).

    The law needs independent trials. A benchmark such as VABAR draws a layout first and then runs $m$ trials on it, one for each object.
    Trials on one layout share its difficulty, so they tend to fail together.
    Let $\rho$ be the correlation of two trials on one layout.
    Then the variance of $\hat p$ grows by the design effect $1 + (m - 1)\rho$ (Kish 1965, *Survey Sampling*).
    So $n$ trials carry the information of only $n / (1 + (m-1)\rho)$ independent trials.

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
    # Read p as a quantile level q: the ranks of the sorted samples that enclose the true q-quantile.
    _r, _s, _cover = quantile_ranks(spread["n"], spread["p"])
    _q = f"The true {spread['p']:.2f}-quantile"
    if _r >= 1 and _s <= spread["n"]:
        _ranks = f"{_q} lies between sample {_r} and sample {_s}, with {100 * _cover:.1f} %."
    elif _r >= 1:
        _ranks = (f"{_q} lies above sample {_r}, with {100 * _cover:.1f} %. No sample bounds it from above: "
                  f"that needs at least {samples_for_upper_end(spread['p'])} samples.")
    elif _s <= spread["n"]:
        _ranks = f"{_q} lies below sample {_s}, with {100 * _cover:.1f} %. No sample bounds it from below."
    else:
        _ranks = f"No sample bounds the true {spread['p']:.2f}-quantile from either side."
    _layout = layout_example()
    _se = layout_standard_errors(spread["p"], spread["n"], _layout["m"], _layout["rho"])
    mo.md(rf"""
    **Analogy.** Toss the same bent coin many times, then do it again. The two head counts can differ, but the coin did not change.
    The policy is the coin, and one benchmark run is one series of tosses.

    **Do.** Predict first, then drag to check:

    1. Quadruple $n$ from 50 to 200. By what factor do the dark bars narrow?
    2. Drag $p$ from 0.95 towards 0.50. Does the spread grow or shrink?
    3. Set $p = 0.95$ and $n = 50$. How often does a run score 50 of 50?
    4. Set $p = 0.99$ and $n = 300$. Read each trial as one latency sample below the true p99. Does any sample bound the p99 from above?

    **Observe.** Now $\operatorname{{SE}}(\hat p) = {spread["se"]:.4f}$. With $4n$ trials it is ${spread["se4"]:.4f}$, half as large.
    A perfect run, {spread["n"]} of {spread["n"]}, has the probability $p^n = {spread["perfect"]:.3f}$.
    {_perfect_text}
    The spread peaks at $p = 0.5$, where $p(1-p)$ has its maximum.

    Read $p$ as a quantile level, and sort {spread["n"]} samples from the fastest to the slowest. {_ranks}
    A perfect run means that all samples lie below the quantile. Then even the slowest sample is too fast.

    Now put the {spread["n"]} trials on {spread["n"] // _layout["m"]} layouts of $m = {_layout["m"]}$, with $\rho = {_layout["rho"]}$.
    The standard error grows from ${_se["independent"]:.4f}$ to ${_se["total"]:.4f}$.
    That is the spread of only {_se["worth"]:.0f} independent trials.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_spread = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_spread])
    return (check_spread,)


@app.cell(hide_code=True)
def _(check_spread, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_spread.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _z = z_for(0.95)
    _ex = comparison_example()
    pair = {**_ex, "z": _z,
            "shared": comparison_power(_ex["p_a"], _ex["p_b"], _ex["rho"], _ex["n"], _ex["runs"], _ex["seed"], _z),
            "alone": comparison_power(_ex["p_a"], _ex["p_b"], 0.0, _ex["n"], _ex["runs"], _ex["seed"], _z)}
    mo.md(rf"""
    ## 2. From one score back to the rate: the Wilson interval

    Section 1 went from a true rate to the scores. A benchmark needs the way back: a run gives one count.
    Which true rates $p$ explain it?
    Wilson (1927) keeps every $p$ for which the count is no surprise.
    No surprise means that $\hat p$ lies within $z$ standard errors of $p$: $|\hat p - p| \le z\sqrt{{p(1-p)/n}}$.
    This standard error uses the candidate $p$ itself, not $\hat p$. This test is the score test.
    For large $n$ the score $(\hat p - p)/\sqrt{{p(1-p)/n}}$ is close to a standard normal variable $Z$.
    This is the central limit theorem (Wasserman 2004, chapter 5).
    So the true $p$ passes the test with a probability close to $P(|Z| \le z)$ (T3): {100 * confidence_of(_z):.0f} % for $z = {_z:.2f}$.
    Square both sides, and a quadratic inequality in $p$ appears. Its two roots are the interval ends $p_\pm$.
    The Wald interval $\hat p \pm z\sqrt{{\hat p(1-\hat p)/n}}$ puts $\hat p$ into the standard error instead.
    Brown, Cai and DasGupta (2001) compare the two methods.

    The same test compares two policies A and B. Run both on the same seeded episodes.
    Keep only the episodes that exactly one policy solves. If A and B are equally good, A wins each of them with the probability 1/2.
    So the two policies differ when the Wilson interval of A's wins excludes 1/2. This is McNemar's test (McNemar 1947).
    An easy episode helps both policies, so the luck of the draw cancels.

    Take a seeded model in which both policies feel the difficulty of each episode.
    A solves {100 * pair["p_a"]:.0f} % of all episodes, B {100 * pair["p_b"]:.0f} %, and one benchmark has {pair["n"]} episodes.
    Over {pair["runs"]:,} benchmarks, the paired test finds the gap in {100 * pair["shared"]["paired"]:.0f} % of them.
    Runs on separate episodes find it in {100 * pair["shared"]["unpaired"]:.0f} %.
    Without shared difficulty, the two designs find it about equally often: {100 * pair["alone"]["paired"]:.0f} % and {100 * pair["alone"]["unpaired"]:.0f} %.
    """)
    return (pair,)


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
    check_wilson = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_wilson])
    return (check_wilson,)


@app.cell(hide_code=True)
def _(check_wilson, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_wilson.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Does the 95 % promise hold? Coverage

    Section 2 used a normal approximation, and counts are whole numbers. Does the 95 % promise survive both?
    A 95 % interval makes a promise about the method, not about one interval.
    Repeat the run many times: about 95 % of the intervals must contain the true $p$.
    That share is the coverage $C(p)$. A sum over the $n + 1$ possible counts gives it exactly (T4).
    The coverage is not exactly 95 %: the normal approximation is not exact, and the count $k$ is a whole number.
    Brown, Cai and DasGupta (2001) show that the Wald coverage collapses near $p = 0$ and $p = 1$.
    Wilson swings around 95 %, with deep dips near 0 and 1. The LIBERO rate of this notebook lies near 1.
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
    check_coverage = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_coverage])
    return (check_coverage,)


@app.cell(hide_code=True)
def _(check_coverage, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_coverage.value)})
    return


@app.cell(hide_code=True)
def _(mo, pair):
    _demo = layout_demo()
    _q = 0.99
    _need = samples_for_upper_end(_q)
    _n_small, _n_large = 1000, 25_000  # two sizes of a load test
    _small, _large = quantile_ranks(_n_small, _q), quantile_ranks(_n_large, _q)
    mo.accordion(
        {
            "Derivation: the standard error of the observed rate": mo.md(r"""
            Why start from one trial? The count is a sum of trials, and a sum inherits its moments from its terms.
            One trial is a variable $X_i$ that is 1 with the probability $p$ and 0 otherwise (T1).
            Its mean is $p$. Its variance is $E[X_i^2] - p^2 = p - p^2 = p(1-p)$.
            The count $k = X_1 + \dots + X_n$ adds $n$ independent trials. Means add, and variances of independent variables add too (T2):

            $$E[k] = np, \qquad \operatorname{Var}[k] = np(1-p).$$

            The observed rate is $\hat p = k/n$. A division by $n$ divides the mean by $n$ and the variance by $n^2$:

            $$E[\hat p] = \frac{np}{n} = p, \qquad \operatorname{Var}[\hat p] = \frac{np(1-p)}{n^2} = \frac{p(1-p)}{n}.$$

            The square root $\operatorname{SE}(\hat p) = \sqrt{p(1-p)/n}$ is the standard error.
            The test `test_standard_error_matches_the_binomial_moments` sums the exact distribution and gets the same value.
            """),
            "Derivation: an interval for the p99 latency": mo.md(rf"""
            Why does the binomial law appear here? Each sample is a trial: it lies below the quantile, or it does not.
            Let $x_q$ be the true $q$-quantile of a continuous latency distribution.
            Each sample lies at or below $x_q$ with the probability $q$, independently of the other samples.
            So the count $K$ of such samples is $\operatorname{{Bin}}(n, q)$.
            Sort the samples: $x_{{(1)}} \le \dots \le x_{{(n)}}$.
            The sample $x_{{(r)}}$ lies at or below $x_q$ exactly when at least $r$ samples do, so when $K \ge r$.
            In the same way, $x_q < x_{{(s)}}$ exactly when $K \le s - 1$. So

            $$P\big(x_{{(r)}} \le x_q < x_{{(s)}}\big) = P(r \le K \le s - 1).$$

            The central range of section 1 gives $r = k_{{lo}}$ and $s = k_{{hi}} + 1$.
            An upper end needs $k_{{hi}} \le n - 1$. So the perfect run must be rare: $q^n \le {(1 - 0.95) / 2:.3f}$ for 95 %.
            For $q = {_q}$ this needs {_need} samples.
            With {_n_small:,} samples the ranks are {_small[0]} and {_small[1]}. With {_n_large:,} samples they are {_large[0]:,} and {_large[1]:,}.
            The test `test_quantile_interval_covers_a_lognormal_p99` draws seeded lognormal latencies and counts the hits.
            The test `test_samples_for_upper_end_by_brute_force` checks the smallest $n$.
            """),
            "Derivation: trials that share a layout": mo.md(rf"""
            Why split the variance? Two kinds of luck add up: the luck of the trials and the luck of the layout draw.
            Let layout $i$ have its own success probability $p_i$, with the mean $p$ and the variance $\rho\,p(1-p)$.
            Two trials on one layout then correlate by $\rho$. The law of total variance splits the variance of $\hat p$ in two parts:

            $$\operatorname{{Var}}(\hat p) = \underbrace{{E\big[\operatorname{{Var}}(\hat p \mid \text{{layouts}})\big]}}_{{p(1-p)(1-\rho)/n}}
            + \underbrace{{\operatorname{{Var}}\big(E[\hat p \mid \text{{layouts}}]\big)}}_{{\rho\, p(1-p)\, m/n}}
            = \frac{{p(1-p)}}{{n}}\big(1 + (m-1)\rho\big).$$

            The first part is the luck of the trials on fixed layouts. The second part is the luck of the layout draw.
            A benchmark that freezes its layouts and runs again measures only the first part.
            Source of the law: Wasserman (2004), *All of Statistics*, chapter 3.

            A seeded example has {_demo["layouts"]} layouts of $m = {_demo["m"]}$ objects, $p = {_demo["p"]}$ and $\rho = {_demo["rho"]}$.
            So one run has $n = {_demo["n"]}$ trials.
            Re-runs on one frozen draw of the layouts scatter by ${_demo["frozen"]:.4f}$ around ${_demo["frozen_mean"]:.3f}$.
            Runs with new layouts scatter by ${_demo["fresh"]:.4f}$, and the formula gives ${_demo["total"]:.4f}$.
            The frozen draw misses the true rate $p = {_demo["p"]}$ by ${abs(_demo["frozen_mean"] - _demo["p"]):.3f}$, and no re-run shows this.

            A second unit counts a layout as solved only when all $m$ objects succeed.
            For independent objects this happens with $p^m = {_demo["instance_independent"]:.3f}$, the perfect run of section 1.
            With $\rho = {_demo["rho"]}$ it happens with $E[p_i^m] = {_demo["instance"]:.3f}$. Shared difficulty puts the failures on fewer layouts.
            The tests `test_layout_spread_matches_the_law_of_total_variance` and `test_instance_rate_matches_monte_carlo` check these numbers.
            """),
            "Derivation: the Wilson interval from a quadratic": mo.md(r"""
            Why a quadratic? The candidate $p$ sits on both sides of the score test.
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
            "Derivation: two policies on the same episodes": mo.md(rf"""
            Why the same episodes? An easy episode helps both policies, so its luck cancels in the difference.
            Let $a_i, b_i \in \{{0, 1\}}$ be the outcomes of A and B in episode $i$, and $d_i = a_i - b_i$.
            The difference of the two rates is the mean of the $d_i$. One $d_i$ has the variance

            $$\operatorname{{Var}}(d_i) = \operatorname{{Var}}(a_i) + \operatorname{{Var}}(b_i) - 2\operatorname{{Cov}}(a_i, b_i).$$

            On separate episodes the covariance is 0. On the same episodes an easy episode raises both outcomes.
            So the covariance is positive, and the variance of the difference falls.

            Only the episodes with $d_i \neq 0$ tell the policies apart. Let A win $w_A$ of them and B win $w_B$.
            Given $w_A + w_B$, the count $w_A$ is $\operatorname{{Bin}}(w_A + w_B, \pi)$. Equal policies have $\pi = 1/2$.
            The score test of section 2 at $\pi = 1/2$ gives $(w_A - w_B)/\sqrt{{w_A + w_B}}$, the statistic of McNemar (1947).
            The Wilson interval of $w_A$ excludes 1/2 exactly when this score exceeds $z$ in size.

            In the example of section 2 the policies disagree in {pair["shared"]["disagree"]:.1f} of {pair["n"]} episodes on average.
            Without shared difficulty they disagree in {pair["alone"]["disagree"]:.1f}.
            The expected difference stays the same, so A's share of the disagreements lies further from 1/2.
            The tests `test_paired_score_is_the_wilson_test_at_one_half` and `test_episode_outcomes_have_the_stated_rates` check these steps.
            """),
            "Derivation: exact coverage": mo.md(r"""
            Why sum over counts? The count decides the interval, so each count is one case.
            A run ends with the count $k$ with the probability $P(k \mid n, p)$. Its interval then contains $p$, or it does not.
            The law of total probability (T4) sums over all counts:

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
