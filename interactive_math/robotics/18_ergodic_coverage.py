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
def cosine_shape(k, x):
    """The shape F_k(x) on the corridor [0, 1]: F_0 = 1 and F_k = sqrt(2) cos(k pi x) for k >= 1.

    Sun et al. (4.1) and (4.2) with L = 1. The factor 1/h_k = sqrt(2) gives each shape the integral
    of F_k^2 = 1. k and x broadcast against each other.
    """
    k = np.asarray(k)
    return np.where(k == 0, 1.0, math.sqrt(2.0)) * np.cos(k * math.pi * np.asarray(x, dtype=float))


@app.function
def patrol_path(a, b, n_steps=2000, passes=6):
    """Positions of a robot that patrols between a and b at constant speed, at n_steps equal time steps.

    The robot starts at the smaller end and makes `passes` passes; passes=1 is one sweep to the larger end.
    The samples sit at the midpoints t_j = (j + 1/2) T / n_steps of equal time cells. For a == b the robot stands still.
    """
    lo, hi = min(a, b), max(a, b)
    u = (np.arange(n_steps) + 0.5) / n_steps * passes
    frac = u - np.floor(u)
    forward = np.floor(u).astype(int) % 2 == 0
    return lo + (hi - lo) * np.where(forward, frac, 1.0 - frac)


@app.function
def path_coefficients(xs, n_k):
    """c_k = (1/T) * integral of F_k(x(t)) dt for k = 0 .. n_k - 1. Sun et al. (4.6), where it is named phi_k.

    xs holds the positions at equal time steps, so the time integral becomes the mean over the samples.
    """
    ks = np.arange(n_k)
    return cosine_shape(ks[:, None], np.asarray(xs, dtype=float)[None, :]).mean(axis=1)


@app.function
def running_average(values):
    """(1/t) * integral from 0 to t of a signal at equal time steps: the mean of the first j + 1 samples."""
    values = np.asarray(values, dtype=float)
    return np.cumsum(values) / np.arange(1, len(values) + 1)


@app.function
def band_mean(k, a, b):
    """The mean of F_k over the band [a, b], in closed form. For a == b it is F_k(a): a robot that stands still.

    A patrol at constant speed with a whole number of passes spends the same time at each point of [a, b].
    So its c_k is this mean.
    """
    lo, hi = min(a, b), max(a, b)
    k = np.asarray(k, dtype=float)
    if hi - lo < 1e-9:
        return cosine_shape(k, lo)
    w = np.where(k == 0, 1.0, k * math.pi)  # w = 1 only avoids 0/0; k = 0 gets the mean 1 below
    mean = math.sqrt(2.0) * (np.sin(w * hi) - np.sin(w * lo)) / (w * (hi - lo))
    return np.where(k == 0, 1.0, mean)


@app.function
def target_density(x, mu, sig):
    """The target phi(x): a Gaussian bump with center mu and width sig, cut to [0, 1] and normalized there."""
    x = np.asarray(x, dtype=float)
    r = sig * math.sqrt(2.0)
    inside = 0.5 * (math.erf((1.0 - mu) / r) + math.erf(mu / r))  # share of N(mu, sig^2) inside [0, 1]
    return np.exp(-0.5 * ((x - mu) / sig) ** 2) / (sig * math.sqrt(2.0 * math.pi) * inside)


@app.function
def target_coefficients(mu, sig, n_k, n_grid=4000):
    """phi_k = integral of F_k(x) phi(x) dx over [0, 1], by the midpoint rule. Sun et al. (4.3), named c_k there."""
    x = (np.arange(n_grid) + 0.5) / n_grid
    ks = np.arange(n_k)
    return cosine_shape(ks[:, None], x[None, :]) @ target_density(x, mu, sig) / n_grid


@app.function
def gaussian_coefficients(mu, sig, n_k):
    """phi_k of N(mu, sig^2) over the whole line: sqrt(2) cos(k pi mu) exp(-(k pi sig)^2 / 2) for k >= 1, and 1 for k = 0.

    This is sqrt(2) times the real part of the characteristic function of N(mu, sig^2) at w = k pi.
    The integral is the real part of DLMF 7.7.3. It equals target_coefficients when the bump is far from the walls.
    """
    ks = np.arange(n_k)
    return cosine_shape(ks, mu) * np.exp(-0.5 * (ks * math.pi * sig) ** 2)


@app.function
def flat_coefficients(n_k):
    """phi_k of the flat target phi = 1 on [0, 1]: phi_0 = 1, and every other phi_k is 0."""
    phi = np.zeros(n_k)
    phi[0] = 1.0
    return phi


@app.function
def weights(n_k, s, d=1):
    """Lambda_k = (1 + |k|^2)^(-s) for each index vector k with entries 0 .. n_k - 1. Sun et al. (4.7).

    Sun et al. and Mathew and Mezic (2011) take s = (d + 1) / 2. The result has the shape (n_k,) * d.
    """
    ks = np.arange(n_k, dtype=float)
    grids = np.meshgrid(*([ks] * d), indexing="ij")
    return (1.0 + sum(g**2 for g in grids)) ** (-s)


@app.function
def ergodic_metric(c, phi, lam):
    """E = sum over k of Lambda_k (c_k - phi_k)^2. Sun et al. (4.7), where it is named D."""
    return float(np.sum(np.asarray(lam) * (np.asarray(c) - np.asarray(phi)) ** 2))


@app.function
def best_patrol(mu, sig, n_k=10, s=1.0, step=0.01):
    """The patrol [a, b] with the smallest metric for the Gaussian target, by brute force over a < b on a grid.

    It uses the closed form of band_mean for all pairs at once, so one search takes a few milliseconds.
    """
    phi = target_coefficients(mu, sig, n_k)
    lam = weights(n_k, s)
    grid = np.arange(0.0, 1.0 + step / 2.0, step)
    lo, hi = np.meshgrid(grid, grid, indexing="ij")
    keep = hi > lo + step / 2.0
    lo, hi = lo[keep], hi[keep]
    w = np.arange(1, n_k)[:, None] * math.pi
    c = math.sqrt(2.0) * (np.sin(w * hi) - np.sin(w * lo)) / (w * (hi - lo))
    e = lam[1:] @ (c - phi[1:, None]) ** 2 + lam[0] * (1.0 - phi[0]) ** 2
    i = int(np.argmin(e))
    return {"a": float(lo[i]), "b": float(hi[i]), "E": float(e[i]), "step": step}


@app.function
def slow_patrol(mu, sig, n_steps=2000, n_grid=4000):
    """A robot that slows down where the target is high: one pass from 0 to 1 whose time density is phi.

    At the equal times t_j it stands at the quantile (j + 1/2) / n_steps of phi. So the share of time in each
    region equals the share of phi there. This is the inversion method (Devroye 1986, chapter II, section 2),
    used here as a path. smc.py reaches the same goal with feedback.
    """
    edges = np.linspace(0.0, 1.0, n_grid + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    cdf = np.concatenate([[0.0], np.cumsum(target_density(mid, mu, sig))])
    u = (np.arange(n_steps) + 0.5) / n_steps
    return np.interp(u, cdf / cdf[-1], edges)


@app.function
def still_metric(x0, n_k, s):
    """E of a robot that stands at x0 the whole time, for the flat target phi = 1 on [0, 1].

    Then c_k = F_k(x0), and c_0 = phi_0 = 1 while phi_k = 0 for k >= 1. So E = sum over k >= 1 of Lambda_k F_k(x0)^2.
    """
    ks = np.arange(1, n_k)
    return float(np.sum((1.0 + ks**2.0) ** (-s) * cosine_shape(ks, x0) ** 2))


@app.function
def weight_sum_curve(k_max, s, d):
    """W(K) = sum of Lambda_k over all k != 0 with each entry below K, for K = 1 .. k_max (array index K - 1).

    W is the mean metric of a robot that stands still at a random spot, for the flat target on the unit
    corridor (d = 1) or the unit room (d = 2). The derivation and its tests are in the notebook.
    """
    lam = weights(k_max, s, d)
    ks = np.arange(k_max)
    shell = np.maximum.reduce(np.meshgrid(*([ks] * d), indexing="ij")).ravel() if d > 1 else ks
    totals = np.cumsum(np.bincount(shell, weights=lam.ravel(), minlength=k_max))
    return totals - 1.0  # remove Lambda_0 = 1 of k = 0


@app.function
def blurred_photo(coefficients, s, x):
    """(B p)(x) = the sum over k of sqrt(Lambda_k) c_k F_k(x): the density with coefficients c_k, blurred by the weights."""
    ks = np.arange(len(coefficients))
    amp = (1.0 + ks**2.0) ** (-s / 2.0) * np.asarray(coefficients, dtype=float)
    return amp @ cosine_shape(ks[:, None], np.asarray(x, dtype=float)[None, :])


@app.function
def blurred_robot(x0, x, n_k, s):
    """The blurred photo of a robot that stands at x0. Its coefficients are c_k = F_k(x0), k < n_k.

    The flat target has the blurred photo 1. The mean squared gap between the two photos is still_metric(x0).
    """
    return blurred_photo(cosine_shape(np.arange(n_k), x0), s, x)


@app.function
def tex_number(x, digits=4):
    """LaTeX text for a number: `digits` decimals, or m x 10^e when the decimals would hide a small value."""
    x = float(x)
    if x == 0.0 or abs(x) >= 10.0 ** (1 - digits):
        return f"{x:.{digits}f}"
    mantissa, exponent = f"{x:.1e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the coefficient $c_{k}$ of a robot path?",
         "The time average of the cosine shape $F_{k}$ along the path: $c_{k}$ = (1/T) ∫ $F_{k}$(x(t)) dt."),
        ("The robot visits the same places in the opposite order. Does $c_{k}$ change?",
         "No. $c_{k}$ depends only on the time share of each place, not on the order of the visits."),
        ("What does the ergodic metric E compare?",
         "The path coefficients $c_{k}$ with the target coefficients $\\phi_{k}$: E = Σ $\\Lambda_{k}$ ($c_{k}$ − $\\phi_{k}$)²."),
        ("Why does the weight $\\Lambda_{k}$ fall as the index k grows?",
         "Without the fall, a point and any sampled path get a metric that grows without limit as K grows. "
         "A fall with s > d/2 keeps the sum finite, so coarse coverage decides. "
         "It also damps high-frequency noise (Sun et al., page 43)."),
        ("Which exponent s keeps the metric of a still robot finite as K grows, in d dimensions?",
         "s > d/2. The usual choice s = (d + 1)/2 (Mathew and Mezić 2011) keeps a margin of 1/2."),
        ("This notebook names the path coefficient $c_{k}$. Which names does fundamentals/ergodic_control/metric.py use?",
         "The names of Sun et al., swapped: $c_{k}$ is the target and $\\phi_{k}$ the path. Also lam_k is the weight and D the metric."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Order does not change a mean",
         "A mean of numbers has the same value in every order of the numbers."),
        ("T2", "Shapes are orthonormal on the corridor",
         r"The shapes $F_0 = 1$ and $F_k = \sqrt{2}\cos(k\pi x)$ are orthonormal on $[0, 1]$: "
         r"$\int_0^1 F_j F_k\,dx$ is 1 for $j = k$ and 0 for $j \neq k$."),
        ("T3", "Zero sum of squares: each zero",
         "A square is never negative. So a sum of squares with positive weights is 0 only when every square is 0."),
        ("T4", "Power integral finite only past 1",
         r"The integral $\int_1^\infty r^{-p}\,dr$ is finite exactly when $p > 1$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Coefficients depend on time shares only", ["T1"]),
        ("P", "Coefficients rebuild the time density", ["C", "T2"]),
        ("E", "Zero metric: time spent like target", ["P", "T3"]),
        ("W", "Standing still costs the weight sum", ["E", "T2"]),
        ("G", "Finite price needs s above d/2", ["W", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A target is the Gaussian N(0.45, 0.1²). Which share of it lies between 0.25 and 0.65?",
         "About 95 %", ["About 68 %", "About 50 %"],
         r"The band $0.45 \pm 0.2$ reaches two standard deviations to each side. That band holds about 95 % of a Gaussian. "
         "The answer 68 % belongs to one standard deviation: the band from 0.35 to 0.55. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 1."),
        ("footing", "The shapes F₁ and F₂ are orthonormal on [0, 1], and f = 2 F₁ − 3 F₂. "
                    "What is the integral of f · F₂ over [0, 1]?",
         "It is −3", ["It is 0", "It is −1"],
         r"Expand: $\int f F_2\,dx = 2\int F_1 F_2\,dx - 3\int F_2^2\,dx = 2 \cdot 0 - 3 \cdot 1 = -3$. "
         "With orthonormal shapes, each coefficient is one integral. "
         r"The answer 0 lets orthogonality remove $F_2$ too. The answer $-1$ adds the two coefficients. "
         "If this was new, read [The projection theorem](../math_for_robotics/01_projection_theorem.py), section 2."),
        ("footing", "One reading has the variance 1. What is the variance of the mean of 50 independent readings?",
         "0.02", ["0.14", "1"],
         r"The variances of the 50 readings add up to 50. The factor $1/50$ scales the variance by $1/50^2$. "
         r"So the mean has the variance $1/50 = 0.02$. "
         r"The answer 0.14 is $1/\sqrt{50}$: the standard error, the square root of that variance. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        (1, "Robot B visits the same places as robot A in another order, with the same time at each place. "
            "How do their coefficients cₖ compare?",
         "Equal for every k", ["Equal only for k = 0", "Different for every k ≥ 1"],
         r"Each $c_k$ is a mean of readings at equal time steps. A mean does not depend on the order (T1). "
         r"Only the time share of each place enters. The answer with $k = 0$ alone sees that $c_0 = 1$ for every path. "
         r"It misses that the order never counts. The running averages do differ on the way, as at $t = T/2$."),
        (1, "A robot patrols the whole corridor [0, 1] at constant speed. What is its coefficient c₂?",
         "0", ["1", "1.41"],
         r"The shape $F_2 = \sqrt{2}\cos(2\pi x)$ has as much area above 0 as below it on $[0, 1]$. "
         r"The patrol gives each place the same time, so the readings average out: $c_2 = 0$. "
         r"The answer 1 is the mean of $F_2^2$ (T2), not of $F_2$. "
         r"The answer 1.41 is the reading $F_2(0) = \sqrt{2}$ at a turning point."),
        (2, "The band matches the target on every shape k = 0 to 9 except k = 3, where c₃ − φ₃ = 0.2. "
            "What is E with Λₖ = 1/(1 + k²)?",
         "0.004", ["0.02", "0.04"],
         r"Only one term is not zero: $\Lambda_3\,(c_3 - \phi_3)^2 = \tfrac{1}{10} \cdot 0.2^2 = 0.004$. "
         r"The answer 0.02 forgets the square. The answer 0.04 forgets the weight $\Lambda_3 = 1/10$."),
        (2, "The target is a Gaussian bump at 0.45 with the width 0.1. Which robot reaches the smallest E?",
         "One that slows down where φ is high", ["One that patrols the best band", "One that stands still at the peak"],
         r"A small $\mathcal{E}$ needs every gap $c_k - \phi_k$ small (T3). "
         r"The slow robot spends its time like $\phi$, so it reaches $\mathcal{E} = 3.4 \times 10^{-9}$. "
         r"The best constant-speed band $[0.30, 0.60]$ gets $\mathcal{E} = 0.0029$: a constant speed gives a box, not a bump. "
         r"The still robot at the peak gets $\mathcal{E} = 0.124$. Its fine shapes never average out."),
        (3, "With s = 0, the corridor uses K = 16 shapes. What is W, the mean price of standing still?",
         "15", ["16", "4"],
         r"With $s = 0$ every weight is 1. Each shape $k \neq 0$ adds the mean of $F_k^2$, which is 1 (T2). "
         r"So $W = K - 1 = 15$. The answer 16 counts $k = 0$ too, but $c_0 = \phi_0 = 1$ for every path. "
         r"The answer 4 is $j = \log_2 16$, the number of doublings."),
        (3, "In the room (d = 2), which exponents s keep W finite as K grows?",
         "Every s above 1", ["Every s above 0.5", "Only s = 1.5"],
         r"In the room, the number of index vectors with $\lVert k\rVert \approx r$ grows like $r$. "
         r"So $W$ grows like $\int r \cdot r^{-2s}\,dr$. That is finite exactly when $2s - 1 > 1$ (T4), so for $s > 1$. "
         r"The answer 0.5 uses the corridor rule $s > d/2$ with $d = 1$. "
         r"The usual $s = 1.5$ keeps a margin of 1/2, but it is not the only choice."),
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
def test_shapes_are_orthonormal():
    # Grid integral: the midpoint rule on 4,000 cells integrates these cosine products exactly.
    x = (np.arange(4000) + 0.5) / 4000
    f = cosine_shape(np.arange(12)[:, None], x[None, :])
    assert np.max(np.abs(f @ f.T / len(x) - np.eye(12))) < 1e-12


@app.function
def test_patrol_coefficients_equal_the_band_mean():
    # The time average of 2,000 path samples against the closed-form integral over [a, b].
    # The samples act as a midpoint rule. On the 101 x 101 slider grid its error stays below 3e-6 for k < 10
    # (largest: 2.601e-6 at a = 0.06, b = 0.94), so the tolerance 1e-5 keeps a margin of more than 3.
    ks = np.arange(10)
    for a, b in [(0.2, 0.6), (0.13, 0.91), (0.0, 1.0), (0.7, 0.3), (0.45, 0.45)]:
        assert np.max(np.abs(path_coefficients(patrol_path(a, b), 10) - band_mean(ks, a, b))) < 1e-5


@app.function
def test_time_order_does_not_matter():
    # Four paths give each place of [0.1, 0.7] the same share of time, in different orders: a 6-pass patrol,
    # a 5-pass patrol, one slow sweep from 0.7 down to 0.1, and the patrol samples in a seeded random order.
    # Each must give the closed-form band mean. Their midpoint errors stay below 3e-6. Seeded: deterministic.
    ks = np.arange(10)
    patrol = patrol_path(0.1, 0.7)
    sweep = patrol_path(0.1, 0.7, passes=1)[::-1]
    paths = [patrol, patrol_path(0.1, 0.7, n_steps=4000, passes=5), sweep, np.random.default_rng(0).permutation(patrol)]
    for path in paths:
        assert np.max(np.abs(path_coefficients(path, 10) - band_mean(ks, 0.1, 0.7))) < 1e-5
    # The orders really differ: at T/2 the sweep has seen only [0.4, 0.7], and the running average shows it.
    half = running_average(cosine_shape(2, sweep))[len(sweep) // 2 - 1]
    assert abs(half - band_mean(2, 0.4, 0.7)) < 1e-5
    assert abs(band_mean(2, 0.4, 0.7) - band_mean(2, 0.1, 0.7)) > 0.5


@app.function
def test_gaussian_target_matches_its_fourier_transform():
    # DLMF 7.7.3, real part: the integral of cos(w x) N(x; mu, sig^2) over the line is cos(w mu) exp(-(w sig)^2 / 2).
    # Seven widths from both walls, the cut-off mass is below 1e-11, so [0, 1] acts like the whole line.
    for mu, sig in [(0.5, 0.05), (0.35, 0.05)]:
        assert np.max(np.abs(target_coefficients(mu, sig, 10) - gaussian_coefficients(mu, sig, 10))) < 1e-9


@app.function
def test_metric_is_the_distance_of_two_blurred_densities():
    # Parseval: a grid integral of the squared gap between the two blurred photos equals the weighted sum.
    x = (np.arange(20000) + 0.5) / 20000
    c, phi = band_mean(np.arange(10), 0.2, 0.6), target_coefficients(0.45, 0.1, 10)
    gap = blurred_photo(c, 1.0, x) - blurred_photo(phi, 1.0, x)
    assert abs(np.mean(gap**2) - ergodic_metric(c, phi, weights(10, 1.0))) < 1e-12
    # The same for a robot that stands at 0.3, against the flat target.
    gap = blurred_robot(0.3, x, 10, 1.0) - blurred_photo(flat_coefficients(10), 1.0, x)
    assert abs(np.mean(gap**2) - still_metric(0.3, 10, 1.0)) < 1e-12


@app.function
def test_still_robot_at_the_wall_matches_the_coth_series():
    # DLMF 4.36.3 at z = pi: the sum over k >= 1 of 1 / (1 + k^2) is (pi coth(pi) - 1) / 2. At x0 = 0, F_k(0)^2 = 2.
    # The terms with k >= K add less than 2 / (K - 1).
    k_max = 100_000
    gap = (math.pi / math.tanh(math.pi) - 1.0) - still_metric(0.0, k_max, 1.0)
    assert 0.0 < gap < 2.0 / (k_max - 1)


@app.function
def test_weight_sum_is_the_mean_price_of_standing_still():
    # Grid average over 2,000 spots: on this grid each F_k^2 with k < 40 has the mean 1 exactly.
    spots = (np.arange(2000) + 0.5) / 2000
    for s in (0.0, 0.5, 1.0, 1.5):
        mean = np.mean([still_metric(x0, 40, s) for x0 in spots])
        assert abs(mean - weight_sum_curve(40, s, 1)[-1]) < 1e-9


@app.function
def test_weight_sum_is_the_mean_price_of_standing_still_in_the_room():
    # Grid average over 100 x 100 spots of the unit room. The room shapes are F_k1(x) F_k2(y), Sun et al. (4.1).
    # On this grid each F_k^2 with k < 100 has the mean 1 exactly, so the average must be W for d = 2.
    # K = 5 reads the inside of a longer curve, as the plot does. Deterministic: false-failure probability 0.
    spots = (np.arange(100) + 0.5) / 100
    for s in (0.0, 0.5, 1.0, 1.5):
        curve = weight_sum_curve(12, s, 2)
        for n_k in (5, 12):
            sq = cosine_shape(np.arange(n_k)[None, :], spots[:, None]) ** 2  # F_k(x)^2 for each spot and index
            ks = np.arange(n_k, dtype=float)
            lam = (1.0 + np.add.outer(ks**2, ks**2)) ** (-s)
            price = sq @ lam @ sq.T - 1.0  # E(x0, y0) = sum over k != 0 of Lambda_k F_k1(x0)^2 F_k2(y0)^2
            assert abs(np.mean(price) - curve[n_k - 1]) < 1e-9


@app.function
def test_independent_samples_reach_w_over_n():
    # Monte Carlo: 4,000 sets of N = 50 uniform samples, K = 10, s = 1. The mean metric has a standard error
    # of about 1.3 %. The 6.5 % tolerance is 5 standard errors: a correct W/N fails with a probability below 1e-6.
    samples = np.random.default_rng(1).random((4000, 50))
    phi, lam = flat_coefficients(10), weights(10, 1.0)
    mean = np.mean([ergodic_metric(path_coefficients(xs, 10), phi, lam) for xs in samples])
    assert abs(mean / (weight_sum_curve(10, 1.0, 1)[-1] / 50) - 1.0) < 0.065


@app.function
def test_doubling_k_adds_a_fixed_amount_at_s_equal_d_over_2():
    # Integral test: at s = d/2 the shell between K and 2K adds (orthant share of the unit sphere) * ln 2.
    # That is ln 2 in the corridor and (pi/2) ln 2 in the room; the error falls like 1/K.
    # At s = (d + 1)/2 the same shell adds almost nothing.
    w1, w2 = weight_sum_curve(1024, 0.5, 1), weight_sum_curve(512, 1.0, 2)
    assert abs((w1[1023] - w1[511]) - math.log(2.0)) < 1e-3
    assert abs((w2[511] - w2[255]) - 0.5 * math.pi * math.log(2.0)) < 5e-3
    w1, w2 = weight_sum_curve(1024, 1.0, 1), weight_sum_curve(512, 1.5, 2)
    assert w1[1023] - w1[511] < 2e-3 and w2[511] - w2[255] < 5e-3


@app.function
def test_slow_patrol_reaches_a_tiny_metric():
    # The time density of the slow patrol is phi, so E holds only the error of the 2,000-step sum.
    ks, lam = np.arange(10), weights(10, 1.0)
    for mu, sig in [(0.5, 0.1), (0.3, 0.05), (0.8, 0.25)]:
        phi = target_coefficients(mu, sig, 10)
        best = best_patrol(mu, sig)
        assert abs(best["E"] - ergodic_metric(band_mean(ks, best["a"], best["b"]), phi, lam)) < 1e-12
        assert ergodic_metric(path_coefficients(slow_patrol(mu, sig), 10), phi, lam) < 1e-3 * best["E"]


@app.function
def test_quiz_answers():
    # Footing: N(0.45, 0.1^2) holds 95 % of its mass in [0.25, 0.65] and 68 % in [0.35, 0.55] (midpoint rule on
    # 4,000 cells). With orthonormal shapes the integral of (2 F_1 - 3 F_2) F_2 is -3. The mean of 50 independent
    # readings of variance 1 has the variance 1/50 = 0.02; 1/sqrt(50) = 0.14.
    x = (np.arange(4000) + 0.5) / 4000
    p = target_density(x, 0.45, 0.1)
    assert round(float(np.sum(p[(x > 0.25) & (x < 0.65)])) / 4000, 2) == 0.95
    assert round(float(np.sum(p[(x > 0.35) & (x < 0.55)])) / 4000, 2) == 0.68
    f = 2.0 * cosine_shape(1, x) - 3.0 * cosine_shape(2, x)
    assert abs(float(np.mean(f * cosine_shape(2, x))) + 3.0) < 1e-12
    assert abs(50 * 1.0 / 50**2 - 0.02) < 1e-15 and f"{1.0 / math.sqrt(50):.2f}" == "0.14"
    # The same with the helpers: c_1 of 50 uniform samples, 20,000 seeded sets. F_1 of a uniform sample has the
    # mean 0 and the variance 1, so c_1 has the variance 0.02. The sample variance has a relative standard error
    # of about sqrt(2 / 20,000) = 1 %; the 6 % tolerance is 6 of those, so a correct claim fails with p < 1e-8.
    c1 = np.array([path_coefficients(xs, 2)[1] for xs in np.random.default_rng(3).random((20_000, 50))])
    assert abs(float(np.var(c1)) / 0.02 - 1.0) < 0.06
    # Section 1: a 6-pass patrol of [0.2, 0.6] and one slow sweep down the same band give the same c_k for k < 10
    # (midpoint errors below 3e-6). The whole corridor gives c_2 = 0; F_2^2 has the mean 1; F_2(0) = 1.41.
    sweep = patrol_path(0.2, 0.6, passes=1)[::-1]
    assert np.max(np.abs(path_coefficients(patrol_path(0.2, 0.6), 10) - path_coefficients(sweep, 10))) < 1e-5
    assert abs(float(path_coefficients(patrol_path(0.0, 1.0), 3)[2])) < 1e-9
    assert abs(float(np.mean(cosine_shape(2, x) ** 2)) - 1.0) < 1e-12 and f"{float(cosine_shape(2, 0.0)):.2f}" == "1.41"
    # Section 2: one gap of 0.2 at k = 3 gives E = 0.2^2 / 10 = 0.004 (0.02 without the square, 0.04 without
    # the weight). For the bump at 0.45 with the width 0.1: the slow robot 3.4e-9, the best band [0.30, 0.60]
    # 0.0029, a still robot at the peak 0.124.
    ks, phi, lam = np.arange(10), target_coefficients(0.45, 0.1, 10), weights(10, 1.0)
    c = phi.copy()
    c[3] += 0.2
    assert abs(lam[3] - 0.1) < 1e-15 and abs(ergodic_metric(c, phi, lam) - 0.004) < 1e-15
    best = best_patrol(0.45, 0.1)
    e_slow = ergodic_metric(path_coefficients(slow_patrol(0.45, 0.1), 10), phi, lam)
    e_peak = ergodic_metric(cosine_shape(ks, 0.45), phi, lam)
    assert f"{e_slow:.1e}" == "3.4e-09" and f"{best['E']:.4f}" == "0.0029" and f"{e_peak:.3f}" == "0.124"
    assert f"{best['a']:.2f}" == "0.30" and f"{best['b']:.2f}" == "0.60" and e_slow < best["E"] < e_peak
    # Section 3: with s = 0 and K = 16, W = 15. In the room the gain of one doubling of K grows for s = 0.75,
    # stays near (pi/2) ln 2 for s = 1, and shrinks for s = 1.25: W stays finite only for s > 1.
    assert abs(weight_sum_curve(16, 0.0, 1)[-1] - 15.0) < 1e-12
    for s, trend in [(0.75, 1.0), (1.25, -1.0)]:
        w = weight_sum_curve(512, s, 2)
        assert trend * ((w[511] - w[255]) - (w[255] - w[127])) > 0.0
    w = weight_sum_curve(512, 1.0, 2)
    assert abs((w[511] - w[255]) - 0.5 * math.pi * math.log(2.0)) < 5e-3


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Ergodic coverage: the Fourier metric

    A robot searches a corridor for a lost object. A target map $\phi(x)$ says where the object probably is.
    Ergodic search spends time at each place in proportion to $\phi$.
    Each place with $\phi > 0$ still gets its share of time (Sun et al., pages 32 to 33).
    The Fourier metric $\mathcal{E}$ turns this rule into one number.

    | Where this idea lives in the repository | File |
    |---|---|
    | Ergodic control lesson, stage 1: the metric | [`fundamentals/ergodic_control/README.md`](../../fundamentals/ergodic_control/README.md#6-stage-1-the-ergodic-metric) |
    | Shapes, coefficients and metric in code | [`fundamentals/ergodic_control/metric.py`](../../fundamentals/ergodic_control/metric.py) |
    | Tests of the metric, to run with pytest | [`fundamentals/ergodic_control/tests/test_ergodic_control.py`](../../fundamentals/ergodic_control/tests/test_ergodic_control.py) |
    | A demo that runs the five stages of the lesson | [`fundamentals/ergodic_control/demo.py`](../../fundamentals/ergodic_control/demo.py) |
    | A controller that drives the metric down | [`fundamentals/ergodic_control/smc.py`](../../fundamentals/ergodic_control/smc.py) |

    Notation: $c_k$ belongs to the path and $\phi_k$ to the target, as in Miller et al. (2016).
    Mathew and Mezić (2011) write $\mu_k$ for the target and $\phi(t)$ for the distance $\sqrt{\mathcal{E}}$.
    The lesson code follows Sun et al., arXiv 2609.13295. It swaps the two names: there `c_k` is the target and `phi_k` the path.
    The lesson code also writes `lam_k` for $\Lambda_k$ and `D` for $\mathcal{E}$.
    Positions are fractions of the corridor length, so the corridor is $[0, 1]$.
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
    ## 1. A coefficient is a time average

    A path lives in time, and the target map lives in space. How can one number compare them?
    First describe both with the same list of numbers.
    Lay cosine shapes over the corridor: $F_0(x) = 1$ and $F_k(x) = \sqrt{2}\cos(k\pi x)$ for $k \geq 1$.
    The shapes are orthonormal (T2), so each number is one overlap, like a coordinate along a unit vector.
    Shape $k$ has $k$ half-waves. While the robot drives, it reads the value of each shape at its position.
    The coefficient $c_k$ is the time average of these readings (Sun et al., equation (4.6); Miller et al., 2016).
    A mean does not depend on the order of its terms (T1). So only the time at each place counts.
    Here the robot patrols between $a$ and $b$ at constant speed. It makes six passes in $T = 60$ s.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    coefficient = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"c_k &= \frac{1}{T}\int_0^T F_k\big(x(t)\big)\,dt, \qquad k = \note{kk}{\tangle{k}} \\"
                r"x(t) &\ \text{patrols between}\ \note{aa}{\tangle{a}}\ \text{and}\ \note{bb}{\tangle{b}}"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 2, "min_value": 0, "max_value": 9, "step": 1, "digits": 0, "color": MODEL},
                "a": {"value": 0.2, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
                "b": {"value": 0.6, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
            },
            notes={
                "kk": {"text": "which shape: $k$ half-waves", "side": "top"},
                "aa": {"text": "one turning point of the patrol", "side": "bottom"},
                "bb": {"text": "the other turning point", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (coefficient,)


@app.cell(hide_code=True)
def _(ObservablePlot, coefficient, mo):
    _v, _v0 = coefficient.values, coefficient.committed_values
    k_now, _k0 = int(round(_v["k"])), int(round(_v0["k"]))
    band_lo, band_hi = min(_v["a"], _v["b"]), max(_v["a"], _v["b"])
    _lo0, _hi0 = min(_v0["a"], _v0["b"]), max(_v0["a"], _v0["b"])
    _T = 60.0
    _xs, _xs0 = patrol_path(band_lo, band_hi), patrol_path(_lo0, _hi0)
    _t = (np.arange(len(_xs)) + 0.5) * _T / len(_xs)
    _reading = cosine_shape(k_now, _xs)
    _avg, _avg0 = running_average(_reading), running_average(cosine_shape(_k0, _xs0))
    # One slow sweep from the larger end down to the smaller end: the same places as the patrol, in another order.
    _sweep = patrol_path(band_lo, band_hi, n_steps=len(_xs) // 2, passes=1)[::-1]
    # Rounding to 9 digits and adding 0.0 turns a rounding residue such as -1e-17 into a clean 0.000.
    c_now = round(float(path_coefficients(_xs, k_now + 1)[k_now]), 9) + 0.0
    _c_band = round(float(band_mean(k_now, band_lo, band_hi)), 9) + 0.0
    c_sweep = round(float(path_coefficients(_sweep, k_now + 1)[k_now]), 9) + 0.0
    half_patrol = round(float(_avg[len(_avg) // 2 - 1]), 9) + 0.0
    half_sweep = round(float(running_average(cosine_shape(k_now, _sweep))[len(_sweep) // 2 - 1]), 9) + 0.0
    c_still = round(float(cosine_shape(k_now, band_lo)), 9) + 0.0
    _c0 = float(path_coefficients(_xs0, _k0 + 1)[_k0])
    _rows = [{"t": float(a), "f": float(b), "avg": float(c)} for a, b, c in zip(_t[::4], _reading[::4], _avg[::4])]
    _before = [{"t": float(a), "avg": float(c)} for a, c in zip(_t[::4], _avg0[::4])]
    time_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 44, marginRight: 14, marginTop: 18, marginBottom: 36,
            x: { domain: [0, T], label: "time t (s)" },
            y: { domain: [-1.6, 1.6], grid: true, label: "reading" },
            marks: [
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.line(rows, { x: "t", y: "f", stroke: "#6f5cbd", strokeOpacity: 0.55, strokeWidth: 1.2 }),
                Plot.line(before, { x: "t", y: "avg", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "t", y: "avg", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot([last], { x: "t", y: "c", fill: "#246bce", r: 4 }),
                Plot.text([last], { x: "t", y: "c", text: "label", dy: -13, textAnchor: "end", fill: "#246bce", fontSize: 12 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "T": _T,
                   "last": {"t": _T, "c": c_now, "label": f"c_{k_now} = {c_now:.3f}"}},
        width=380,
        height=250,
    )
    _x = np.linspace(0.0, 1.0, 301)
    band_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 44, marginRight: 14, marginTop: 18, marginBottom: 36,
            x: { domain: [0, 1], label: "position x" },
            y: { domain: [-1.6, 1.6], grid: true, label: "shape value" },
            marks: [
                Plot.rect([band], { x1: "lo", x2: "hi", y1: "bottom", y2: "top", fill: "#246bce", fillOpacity: 0.13 }),
                Plot.ruleX([band.lo, band.hi], { stroke: "#246bce", strokeOpacity: 0.5 }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.line(shape, { x: "x", y: "f", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.link([before], { x1: "lo", x2: "hi", y1: "c", y2: "c", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 2 }),
                Plot.link([now], { x1: "lo", x2: "hi", y1: "c", y2: "c", stroke: "#246bce", strokeWidth: 3.5 }),
                Plot.dot([{ x: now.lo, y: now.c }, { x: now.hi, y: now.c }], { x: "x", y: "y", fill: "#246bce", r: 4 }),
            ],
        })
        """,
        variables={
            "shape": [{"x": float(a), "f": float(b)} for a, b in zip(_x, cosine_shape(k_now, _x))],
            "band": {"lo": band_lo, "hi": band_hi, "bottom": -1.6, "top": 1.6},
            "now": {"lo": band_lo, "hi": band_hi, "c": c_now},
            "before": {"lo": _lo0, "hi": _hi0, "c": _c0},
        },
        width=320,
        height=250,
    )
    mo.vstack(
        [
            coefficient,
            mo.hstack([time_plot, band_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the purple curve is the reading $F_{{{k_now}}}\big(x(t)\big)$. The blue curve is its average so far.
                It ends at $c_{{{k_now}}} = {c_now:.3f}$.
                Right: the same number is the mean height of the purple shape over the blue band.
                The band mean by formula gives ${_c_band:.3f}$. While you drag, dashed gray lines keep the state from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return band_hi, band_lo, c_now, c_still, c_sweep, half_patrol, half_sweep, k_now


@app.cell(hide_code=True)
def _(band_hi, band_lo, c_now, c_still, c_sweep, half_patrol, half_sweep, k_now, mo):
    if band_hi - band_lo < 1e-9:
        _order = (rf"The robot stands still at $x = {band_lo:.2f}$. "
                  rf"It reads $F_{{{k_now}}}({band_lo:.2f}) = {c_still:.3f}$ all the time.")
    else:
        _order = (rf"A robot that drives once from ${band_hi:.2f}$ to ${band_lo:.2f}$, slowly, visits the same places in another order. "
                  rf"Each place gets the same share of time, so it also gives $c_{{{k_now}}} = {c_sweep:.3f}$.")
        if f"{half_sweep:.3f}" != f"{half_patrol:.3f}":
            _order += (rf" At $t = T/2$ its running average is ${half_sweep:.3f}$, and the patrol's is ${half_patrol:.3f}$."
                       " The order changes the way, not the end value.")
    _whole = (r"A patrol of the whole corridor gives each place the same time, so each shape with $k \geq 1$ averages out."
              if band_lo < 1e-9 and band_hi > 1.0 - 1e-9 and k_now >= 1 else "")
    mo.md(rf"""
    **Analogy.** You hike through hilly land with an altimeter. Your mean height depends on where you spent your time.
    The order of your stops does not change it. The shape $F_k$ is the land, and $c_k$ is your mean height.

    **Do.** Predict first, then drag to check:

    1. Set $k = 0$. Predict $c_0$ for any patrol. Then drag $a$ and $b$.
    2. Predict $c_1$ and $c_2$ for a patrol of the whole corridor. Then drag $a$ to 0 and $b$ to 1, and set $k = 1$, then $k = 2$.
    3. Predict $c_k$ for a robot that stands still. Then set $a = 0.2$ and drag $b$ onto $a$.

    **Observe.** Now $c_{{{k_now}}} = {c_now:.3f}$. {_order} {_whole}
    Only the time share of each place counts.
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
    ## 2. The metric compares two lists

    Section 1 turns a path into a list $c_k$. Does the path spend its time like the target?
    The target gets a list too: its own coefficients $\phi_k = \int_0^1 F_k(x)\,\phi(x)\,dx$ (Sun et al., equation (4.3)).
    Compare the two lists shape by shape. Why square the gaps? A square is never negative (T3), so gaps cannot cancel.
    The metric adds the squared gaps, each with a weight $\Lambda_k$ (Sun et al., equation (4.7)).
    With all shapes, $\mathcal{E} = 0$ means that the path spends its time like the target (T2, T3).
    Here the metric uses the shapes $k = 0$ to $9$ and the weights $\Lambda_k = 1/(1 + k^2)$.
    These shapes cannot see detail finer than about a tenth of the corridor. The target is a Gaussian bump.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    compare = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{target}\quad & \phi(x) \propto \mathcal{N}\big(x;\ \note{m}{\tangle{mu}},\ \note{w}{\tangle{sig}}^2\big)\ \text{on}\ [0, 1] \\"
                r"\text{metric}\quad & \mathcal{E} = \sum_{k=0}^{9} \Lambda_k\,\big(c_k - \phi_k\big)^2 \\"
                r"\text{path}\quad & x(t)\ \text{patrols between}\ \note{aa}{\tangle{a}}\ \text{and}\ \note{bb}{\tangle{b}}"
                r"\end{aligned}"
            ),
            parameters={
                "mu": {"value": 0.45, "min_value": 0.05, "max_value": 0.95, "step": 0.01, "digits": 2, "color": DATA},
                "sig": {"value": 0.1, "min_value": 0.02, "max_value": 0.4, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "a": {"value": 0.2, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
                "b": {"value": 0.6, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
            },
            notes={
                "m": {"text": "where the target peaks", "side": "top"},
                "w": {"text": "how wide the target is", "side": "top"},
                "aa": {"text": "one turning point of the patrol", "side": "bottom"},
                "bb": {"text": "the other turning point", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (compare,)


@app.cell(hide_code=True)
def _(ObservablePlot, compare, mo):
    _v, _v0 = compare.values, compare.committed_values
    _ks, _lam = np.arange(10), weights(10, 1.0)
    _lo, _hi = min(_v["a"], _v["b"]), max(_v["a"], _v["b"])
    _lo0, _hi0 = min(_v0["a"], _v0["b"]), max(_v0["a"], _v0["b"])
    _phi = target_coefficients(_v["mu"], _v["sig"], 10)
    _phi0 = target_coefficients(_v0["mu"], _v0["sig"], 10)
    _c = path_coefficients(patrol_path(_lo, _hi), 10)
    _c0 = path_coefficients(patrol_path(_lo0, _hi0), 10)
    e_now, e_before = ergodic_metric(_c, _phi, _lam), ergodic_metric(_c0, _phi0, _lam)
    _gaps = _c - _phi
    _terms = _lam * _gaps**2
    top_gaps = [(int(k), float(abs(_gaps[k]))) for k in np.argsort(np.abs(_gaps))[::-1][:3]]
    top_term = (int(np.argmax(_terms)), float(np.max(_terms)))
    patrol_state = {"lo": _lo, "hi": _hi, "mu": float(_v["mu"]), "c2": float(_c[2]), "phi2": float(_phi[2]),
                    "moving": _v != _v0}
    best = best_patrol(_v["mu"], _v["sig"])
    e_peak = ergodic_metric(cosine_shape(_ks, _v["mu"]), _phi, _lam)
    e_slow = ergodic_metric(path_coefficients(slow_patrol(_v["mu"], _v["sig"]), 10), _phi, _lam)
    _x = np.linspace(0.0, 1.0, 401)
    _p = target_density(_x, _v["mu"], _v["sig"])
    _ymax = float(max(1.25 * _p.max(), 2.5))

    def _box(lo, hi):
        height = 1.0 / (hi - lo) if hi - lo > 1e-6 else 1e6
        return [{"x": x, "p": p} for x, p in [(0.0, 0.0), (lo, 0.0), (lo, height), (hi, height), (hi, 0.0), (1.0, 0.0)]]

    density_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 44, marginRight: 14, marginTop: 18, marginBottom: 36,
            x: { domain: [0, 1], label: "position x" },
            y: { domain: [0, ymax], grid: true, label: "density" },
            marks: [
                Plot.areaY(target, { x: "x", y: "p", fill: "#147a68", fillOpacity: 0.15 }),
                Plot.line(target, { x: "x", y: "p", stroke: "#147a68", strokeWidth: 2 }),
                Plot.line(before, { x: "x", y: "p", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 1.5, clip: true }),
                Plot.line(box, { x: "x", y: "p", stroke: "#246bce", strokeWidth: 2.5, clip: true }),
            ],
        })
        """,
        variables={
            "target": [{"x": float(a), "p": float(b)} for a, b in zip(_x, _p)],
            "box": _box(_lo, _hi),
            "before": _box(_lo0, _hi0),
            "ymax": _ymax,
        },
        width=330,
        height=260,
    )
    list_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 44, marginRight: 14, marginTop: 18, marginBottom: 36,
            x: { domain: [-0.5, 9.5], ticks: 10, tickFormat: "d", label: "shape k" },
            y: { grid: true, label: "coefficient" },
            marks: [
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.link(rows, { x1: "k", x2: "k", y1: "phi", y2: "c", stroke: "#b45b1b", strokeWidth: 3.5, strokeOpacity: 0.85 }),
                Plot.dot(before, { x: "k", y: "c", stroke: "#888888", strokeWidth: 1.5, r: 5.5 }),
                Plot.dot(rows, { x: "k", y: "phi", fill: "#147a68", r: 4.5 }),
                Plot.dot(rows, { x: "k", y: "c", fill: "#246bce", r: 4.5 }),
            ],
        })
        """,
        variables={
            "rows": [{"k": int(k), "c": float(a), "phi": float(b)} for k, a, b in zip(_ks, _c, _phi)],
            "before": [{"k": int(k), "c": float(a)} for k, a in zip(_ks, _c0)],
        },
        width=350,
        height=260,
    )
    mo.vstack(
        [
            compare,
            mo.hstack([density_plot, list_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the target $\phi$ (teal) and the time density of the patrol (blue box).
                Right: $\phi_k$ (teal) and $c_k$ (blue) for each shape. The orange lines are the gaps $c_k - \phi_k$.
                Now $\mathcal{{E}} = {tex_number(e_now)}$. While you drag, the dashed gray box and the gray rings keep the state from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return best, e_before, e_now, e_peak, e_slow, patrol_state, top_gaps, top_term


@app.cell(hide_code=True)
def _(best, e_before, e_now, e_peak, e_slow, mo, patrol_state, top_gaps, top_term):
    _p = patrol_state
    _gaps = ", ".join(rf"$k = {k}$: ${g:.3f}$" for k, g in top_gaps)
    _before = rf" Before the drag it was ${tex_number(e_before)}$." if _p["moving"] else ""
    _why = ""
    if top_gaps[0][0] == 2 and (_p["lo"] + _p["hi"]) / 2 < _p["mu"] and _p["phi2"] < 0 and _p["lo"] < 0.25:
        # F_2 = sqrt(2) cos(2 pi x) is positive on [0, 0.25): a band that starts there reads the high part of F_2.
        _why = (rf" Here $F_2$ is low under the target: $\phi_2 = {_p['phi2']:.2f}$."
                rf" The band also reads its high part near the wall, so $c_2 = {_p['c2']:.2f}$.")
    _near = max(abs(_p["lo"] - best["a"]), abs(_p["hi"] - best["b"])) <= 2 * best["step"] + 1e-9
    _found = (rf" Your band is within {2 * best['step']:.2f} of the best band $[{best['a']:.2f}, {best['b']:.2f}]$."
              if _near else "")
    _still = (rf" Your robot stands still. A still robot at the peak gets ${tex_number(e_peak)}$."
              if _p["hi"] - _p["lo"] < 1e-9 else "")
    # The slow patrol has E below 5e-9 on the whole slider grid: the error of its 2,000-step sum, not a real gap.
    _slow = r"below $10^{-8}$" if e_slow < 1e-8 else rf"${tex_number(e_slow)}$"
    _bump = (" A constant speed gives a box, not a bump, so no band gets that low."
             if best["E"] > 100.0 * max(e_slow, 1e-8) else "")
    mo.md(rf"""
    **Analogy.** Two people describe where time goes: one for the robot, one for the target.
    Each starts coarse, such as more time left than right ($k = 1$), then adds finer detail.
    A judge compares the two descriptions level by level. The judge listens most to the coarse levels: that attention is $\Lambda_k$.

    **Do.** Predict first, then drag to check:

    1. Predict the best band for this target. Then drag $a$ and $b$ to make $\mathcal{{E}}$ small.
    2. Predict which gap $|c_k - \phi_k|$ is largest for the band $[0.05, 0.45]$, left of the target. Then drag the band there.
    3. Predict: does a robot that stands still at the peak beat your best band? Then drag $a$ and $b$ onto the peak.

    **Observe.** Now $\mathcal{{E}} = {tex_number(e_now)}$.{_before}
    The three largest gaps $|c_k - \phi_k|$ are {_gaps}.
    Each gap is the mean of $F_k$ over the band minus its mean under the target. {_why}
    With the weights, the largest term $\Lambda_k (c_k - \phi_k)^2$ is $k = {top_term[0]}$: ${tex_number(top_term[1])}$.
    On a grid of steps of {best["step"]}, the best band reaches $\mathcal{{E}} = {tex_number(best["E"])}$. {_found}{_still}
    A robot that slows down where $\phi$ is high gets $\mathcal{{E}}$ {_slow}.{_bump}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_metric = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_metric])
    return (check_metric,)


@app.cell(hide_code=True)
def _(check_metric, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_metric.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The weights: coarse shapes count more

    Section 2 gave the fine shapes small weights. Why not weigh every shape the same?
    The weight $\Lambda_k = (1 + \lVert k\rVert^2)^{-s}$ falls with the index, so coarse shapes count more than fine detail.
    In $d$ dimensions $k$ is a vector of $d$ indices. The usual exponent is $s = (d+1)/2$ (Mathew and Mezić, 2011).
    Why not $s = 0$? A robot that stands still puts all its time into one point. Its fine shapes never average out.
    $W$ is the metric of such a robot, as a mean over all spots, for the flat target $\phi = 1$.
    With $s = 0$ each shape adds the mean of $F_k^2$, which is 1 (T2). So $W = K - 1$ in the corridor grows without limit.
    A real path is a list of sampled points. Its metric would then grow with $K$, whatever the coverage.
    How fast must the weights fall? The integral test (T4) answers it in the last derivation.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    blur = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\Lambda_k &= \big(1 + \lVert k\rVert^2\big)^{-s}, \qquad s = \note{ss}{\tangle{s}} \\"
                r"\note{wd}{W} &= \sum_{k \neq 0,\ k_i < K} \Lambda_k, \qquad K = 2^{\note{kk}{\tangle{j}}}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 2.0, "min_value": 0.0, "max_value": 2.5, "step": 0.05, "digits": 2, "color": MODEL},
                "j": {"value": 3, "min_value": 1, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "ss": {"text": "how fast fine shapes lose weight", "side": "top"},
                "wd": {"text": "price of standing still, mean over spots", "side": "bottom", "color": UNCERTAINTY},
                "kk": {"text": "doublings: $2^j$ shapes in each direction", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (blur,)


@app.cell(hide_code=True)
def _(ObservablePlot, blur, mo):
    _v, _v0 = blur.values, blur.committed_values
    s_now, big_k = float(_v["s"]), 2 ** int(round(_v["j"]))
    _s0, _k0 = float(_v0["s"]), 2 ** int(round(_v0["j"]))
    robot_x0 = 0.3
    # At least 8 samples for each half-wave of the finest shape, so the plot does not alias.
    _x = np.linspace(0.0, 1.0, max(801, 8 * max(big_k, _k0) + 1))
    _photo = blurred_robot(robot_x0, _x, big_k, s_now)
    _photo0 = blurred_robot(robot_x0, _x, _k0, _s0)
    e_robot = still_metric(robot_x0, big_k, s_now)
    _w1, _w2 = weight_sum_curve(512, s_now, 1), weight_sum_curve(512, s_now, 2)
    _w1b, _w2b = weight_sum_curve(512, _s0, 1), weight_sum_curve(512, _s0, 2)
    w_sums = {"corridor": float(_w1[big_k - 1]), "room": float(_w2[big_k - 1]),
              "gain_corridor": float(_w1[2 * big_k - 1] - _w1[big_k - 1]),
              "gain_room": float(_w2[2 * big_k - 1] - _w2[big_k - 1]),
              "room_usual": float(weight_sum_curve(256, 1.5, 2)[-1])}
    _kk = np.arange(20)
    weight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 44, marginRight: 14, marginTop: 18, marginBottom: 36,
            x: { domain: [-0.5, 19.5], label: "index k" },
            y: { domain: [0, 1.05], grid: true, label: "weight" },
            marks: [
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.dot(before, { x: "k", y: "lam", stroke: "#888888", strokeWidth: 1.5, r: 5 }),
                Plot.link(rows, { x1: "k", x2: "k", y1: "zero", y2: "lam", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(rows, { x: "k", y: "lam", fill: "#a23b78", r: 3.5 }),
            ],
        })
        """,
        variables={
            "rows": [{"k": int(k), "lam": float(w), "zero": 0.0} for k, w in zip(_kk, weights(20, s_now))],
            "before": [{"k": int(k), "lam": float(w)} for k, w in zip(_kk, weights(20, _s0))],
        },
        width=300,
        height=240,
    )
    photo_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 44, marginRight: 14, marginTop: 18, marginBottom: 36,
            x: { domain: [0, 1], label: "position x" },
            y: { domain: [-1, 6], grid: true, label: "blurred photo" },
            marks: [
                Plot.areaY(rows, { x: "x", y1: "one", y2: "b", fill: "#b45b1b", fillOpacity: 0.25, clip: true }),
                Plot.line(before, { x: "x", y: "b", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 1.5, clip: true }),
                Plot.line(rows, { x: "x", y: "one", stroke: "#147a68", strokeWidth: 2 }),
                Plot.line(rows, { x: "x", y: "b", stroke: "#246bce", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={
            "rows": [{"x": float(a), "b": float(b), "one": 1.0} for a, b in zip(_x, _photo)],
            "before": [{"x": float(a), "b": float(b)} for a, b in zip(_x, _photo0)],
        },
        width=380,
        height=240,
    )

    def _curve(w1, w2):
        # x is log2(K): equal steps for each doubling of K.
        return [{"j": math.log2(k), "W": float(w1[k - 1]), "space": "corridor, d = 1"} for k in range(2, 257)] + [
            {"j": math.log2(k), "W": float(w2[k - 1]), "space": "room, d = 2"} for k in range(2, 257)]

    sum_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 44, marginRight: 14, marginTop: 26, marginBottom: 36,
            fx: { label: null },
            x: { domain: [0.75, 8.25], ticks: [1, 2, 3, 4, 5, 6, 7, 8], tickFormat: (d) => String(2 ** d),
                 label: "shapes in each direction K (log scale)" },
            y: { domain: [0, 10], grid: true, label: "W" },
            marks: [
                Plot.frame({ stroke: "#dddddd" }),
                Plot.ruleX([jK], { stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(before, { x: "j", y: "W", fx: "space", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 1.5, clip: true }),
                Plot.line(rows, { x: "j", y: "W", fx: "space", stroke: "#b45b1b", strokeWidth: 2.5, clip: true }),
            ],
        })
        """,
        variables={"rows": _curve(_w1, _w2), "before": _curve(_w1b, _w2b), "jK": math.log2(big_k)},
        width=690,
        height=240,
    )
    mo.vstack(
        [
            blur,
            mo.hstack([weight_plot, photo_plot], justify="start", gap=1),
            sum_plot,
            mo.md(
                rf"""
                Top left: the weights $\Lambda_k$ for $s = {s_now:.2f}$ (magenta). Top right: the blurred photo of a robot
                at $x_0 = {robot_x0}$ (blue) and of the flat target (teal). $\mathcal{{E}}$ is the mean squared orange gap: ${e_robot:.3f}$.
                Bottom: $W$ against $K$ (log scale) in a corridor and in a room. The purple line marks $K = {big_k}$.
                While you drag, dashed gray lines keep the state from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return big_k, e_robot, robot_x0, s_now, w_sums


@app.cell(hide_code=True)
def _(big_k, e_robot, mo, robot_x0, s_now, w_sums):
    mo.md(rf"""
    **Analogy.** Take two photos of the corridor and blur them. Photo 1 shows the target.
    Photo 2 is a long exposure of the robot: bright where it spent much time.
    The metric compares the blurred photos. A larger $s$ blurs more, so fine detail counts less.

    **Do.** Predict first, then drag to check:

    1. Lower $s$ from 2 to 1. Predict: does the blurred robot get wider or narrower?
    2. Set $s = 0$ and drag $j$ up, so that $K$ doubles at each step. Predict $W$ in the corridor.
    3. Set $s = 0.5$, then $s = 1$. Predict: does $W$ level off in the corridor? In the room?

    **Observe.** With $s = {s_now:.2f}$ and $K = {big_k}$, $W = {w_sums["corridor"]:.3f}$ in the corridor and ${w_sums["room"]:.3f}$ in the room.
    Doubling $K$ adds ${w_sums["gain_corridor"]:.3f}$ in the corridor and ${w_sums["gain_room"]:.3f}$ in the room.
    A sum that gains a fixed amount at each doubling never levels off.
    The usual room exponent $s = (d+1)/2 = 1.5$ gives $W = {w_sums["room_usual"]:.3f}$ even at $K = 256$.
    The robot at $x_0 = {robot_x0}$ has $\mathcal{{E}} = {e_robot:.3f}$ with these weights.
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
    mo.accordion(
        {
            "Derivation: a coefficient is a time average": mo.md(r"""
            Why a time density? It records how long the robot stays at each place, and nothing about the order.
            The time density of a path gives each place its share of the time:

            $$p_T(x) = \frac{1}{T}\int_0^T \delta\big(x - x(t)\big)\,dt.$$

            Its coefficient on shape $k$ is the overlap $\int_0^1 F_k(x)\,p_T(x)\,dx$.
            Why swap the two integrals? Then the inner integral runs over $x$, and the delta picks the value at the robot:

            $$c_k = \frac{1}{T}\int_0^T\!\!\int_0^1 F_k(x)\,\delta\big(x - x(t)\big)\,dx\,dt = \frac{1}{T}\int_0^T F_k\big(x(t)\big)\,dt.$$

            Only $p_T$ enters, so the order of the visits does not matter (Sun et al., page 32).
            Why does a patrol give a closed form? A patrol at constant speed with a whole number of passes has $p_T = 1/(b-a)$ on $[a, b]$, for $a < b$.
            So $c_k$ is the band mean:

            $$c_k = \frac{1}{b-a}\int_a^b \sqrt{2}\cos(k\pi x)\,dx = \frac{\sqrt{2}\,\big(\sin k\pi b - \sin k\pi a\big)}{k\pi\,(b-a)}, \qquad k \geq 1.$$

            `test_patrol_coefficients_equal_the_band_mean` compares this formula with the time average of 2,000 samples.
            `test_time_order_does_not_matter` checks four paths with the same time shares in other orders.
            """),
            "Derivation: the shapes are orthonormal": mo.md(r"""
            Why check this (T2)? Orthonormal shapes make each coefficient one overlap integral.
            For $j \neq k$ the integral $\int_0^1 \cos(j\pi x)\cos(k\pi x)\,dx$ is zero. For $j = k \geq 1$ it is $1/2$.
            The factor $\sqrt{2}$ is the $1/h_k$ of Sun et al. (4.2). It gives each shape $\int_0^1 F_k^2\,dx = 1$.
            The shapes are also complete in $L^2[0, 1]$: only the zero function is orthogonal to all of them.
            So the coefficients rebuild a density: $p(x) = \sum_k c_k F_k(x)$, Sun et al. (4.4).
            `test_shapes_are_orthonormal` checks the integrals for $j, k < 12$ on a grid.
            """),
            "Derivation: the coefficients of a Gaussian target": mo.md(r"""
            Why a closed form? It shows how fast $\phi_k$ falls with $k$, and it checks the grid integral.
            Far from the walls, the integral over $[0, 1]$ equals the integral over the whole line.
            Why shift by $\mu$? Then the bump sits at 0. Write $x = \mu + y$. The sine part of $\cos(\omega\mu + \omega y)$ cancels, because $\mathcal{N}(y; 0, \sigma^2)$ is even.
            For the cosine part use the real part of DLMF 7.7.3: $\int_0^\infty e^{-at^2}\cos(2zt)\,dt = \tfrac12\sqrt{\pi/a}\,e^{-z^2/a}$.
            Set $a = 1/(2\sigma^2)$ and $z = \omega/2$:

            $$\int_{-\infty}^{\infty} \cos(\omega x)\,\mathcal{N}(x; \mu, \sigma^2)\,dx = \cos(\omega\mu)\,e^{-\omega^2\sigma^2/2}.$$

            This is the real part of the characteristic function $e^{i\omega\mu - \omega^2\sigma^2/2}$ of the Gaussian.
            Set $\omega = k\pi$ and multiply by $\sqrt{2}$:

            $$\phi_k = \sqrt{2}\cos(k\pi\mu)\,e^{-(k\pi\sigma)^2/2}.$$

            A narrow target keeps large $\phi_k$ up to a high $k$, so it needs many shapes.
            `test_gaussian_target_matches_its_fourier_transform` checks this formula.
            """),
            "Derivation: the metric compares two blurred densities": mo.md(r"""
            Why blur? The blurred densities turn $\mathcal{E}$ into a plain squared distance.
            Blur a density with the weights: $(Bp)(x) = \sum_k \sqrt{\Lambda_k}\,c_k\,F_k(x)$.
            The shapes are orthonormal (T2). So the squared distance of two blurred densities is a sum of squares:

            $$\int_0^1 \big((Bp)(x) - (B\phi)(x)\big)^2\,dx = \sum_k \Lambda_k\,(c_k - \phi_k)^2 = \mathcal{E}.$$

            Large weights keep the coarse shapes. Small weights erase the fine detail.
            `test_metric_is_the_distance_of_two_blurred_densities` checks this with a grid integral.
            """),
            "Derivation: the price of standing still, and the rule $s > d/2$": mo.md(r"""
            Why a robot that stands still? Its time sits in one point, so its fine shapes never average out.
            A robot that stands at $x_0$ has $c_k = F_k(x_0)$. The flat target has $\phi_0 = 1$ and $\phi_k = 0$ otherwise:

            $$\mathcal{E}(x_0) = \sum_{k \neq 0} \Lambda_k\,F_k(x_0)^2.$$

            Each $F_k^2$ has the mean 1 over the corridor or the room (T2). So the mean over all spots is $W = \sum_{k \neq 0}\Lambda_k$.
            $N$ independent samples of the flat target average $N$ such robots. Their metric has the mean $W/N$.

            Why count index vectors? $W$ sums over them, so their number sets how fast $W$ grows.
            The number of index vectors with $\lVert k\rVert \approx r$ grows like $r^{d-1}$. So $W$ grows like

            $$\int^{\infty} r^{d-1}\, r^{-2s}\,dr,$$

            and this integral is finite only for $s > d/2$ (T4 with $p = 2s - d + 1$).
            With these weights, $\mathcal{E}$ is a squared distance in $H^{-s}$, a Sobolev space of negative index.
            Mathew and Mezić (2011) define it in their equation (12). Sun et al. (pages 42 to 43) state that a point has a finite norm there.
            The condition $s > d/2$ for that is our derivation: the integral test above.
            At $s = d/2$ and large $K$, each doubling of $K$ adds about $\ln 2$ in the corridor.
            In the room it adds about $\tfrac{\pi}{2}\ln 2$. The excess over these values falls like $1/K$.
            For $s = 1$ in the corridor, $W$ tends to $\sum_{k \geq 1} 1/(1+k^2) = (\pi\coth\pi - 1)/2$, by DLMF 4.36.3 at $z = \pi$.

            Tests: `test_weight_sum_is_the_mean_price_of_standing_still`, `test_weight_sum_is_the_mean_price_of_standing_still_in_the_room`,
            `test_independent_samples_reach_w_over_n`, `test_doubling_k_adds_a_fixed_amount_at_s_equal_d_over_2`
            and `test_still_robot_at_the_wall_matches_the_coth_series`.
            """),
            "Derivation: a robot that slows down where the target is high": mo.md(r"""
            Why slow down? A slow robot spends more time at a place, so its speed can shape its time density.
            Let $\Phi$ be the cumulative target. At the time $t_j = (j + \tfrac12)\,T/N$ the robot stands at $x_j = \Phi^{-1}\big((j + \tfrac12)/N\big)$.
            Between $x$ and $x + dx$ it then spends the time share $\phi(x)\,dx$. So its time density is $\phi$.
            Its speed $1/\big(T\,\phi(x)\big)$ is low where $\phi$ is high.
            This is the inversion method of random sampling (Devroye 1986, chapter II, section 2). Its use as a robot path is ours.
            The controller in `smc.py` reaches the same goal with feedback, in two dimensions.
            `test_slow_patrol_reaches_a_tiny_metric` shows a metric below 1/1,000 of the best constant-speed patrol.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _ks, _lam = np.arange(10), weights(10, 1.0)
    _c, _phi = path_coefficients(patrol_path(0.2, 0.8), 10), flat_coefficients(10)
    _gap = _c - _phi
    _k = int(np.argmax(np.abs(_gap)))
    _terms = _lam * _gap**2
    _e = ergodic_metric(_c, _phi, _lam)
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A robot patrols $[0.2, 0.8]$ at constant speed. The target is flat: $\phi = 1$.
            Which shape shows the largest gap size $|c_k - \phi_k|$, and why? Is $\mathcal{E}$ zero? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            Shape $k = {_k}$. It is high at both ends and low in the middle. The patrol never visits the ends.
            So $c_{_k} = {_c[_k]:.3f}$, while $\phi_{_k} = 0$. The patrol is symmetric, so $c_1 = {round(_c[1], 9) + 0.0:.3f}$.
            The term $\Lambda_{_k}\,c_{_k}^2 = {_terms[_k]:.3f}$ gives most of $\mathcal{{E}} = {_e:.3f}$. So $\mathcal{{E}}$ is not zero.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read [stage 1 of the lesson README](../../fundamentals/ergodic_control/README.md#6-stage-1-the-ergodic-metric) and pages 44 to 45 of Sun et al.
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
