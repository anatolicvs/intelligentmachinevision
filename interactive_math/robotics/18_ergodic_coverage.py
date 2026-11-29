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

    The robot starts at the smaller end and makes `passes` passes. The samples sit at the midpoints
    t_j = (j + 1/2) T / n_steps of equal time cells. For a == b the robot stands still.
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

    A patrol at constant speed spends the same time at each point of [a, b], so its c_k is this mean.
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

    This is the characteristic function of the Gaussian. It equals target_coefficients when the bump is far from the walls.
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
    region equals the share of phi there. This construction is ours; smc.py reaches the goal with feedback.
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
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the coefficient c_k of a robot path?",
         "The time average of the cosine shape F_k along the path: c_k = (1/T) ∫ F_k(x(t)) dt."),
        ("The robot visits the same places in the opposite order. Does c_k change?",
         "No. c_k depends only on the time share of each place, not on the order of the visits."),
        ("What does the ergodic metric E compare?",
         "The path coefficients c_k with the target coefficients φ_k: E = Σ Λ_k (c_k − φ_k)²."),
        ("Why does the weight Λ_k fall as the index k grows?",
         "Λ_k is (1 + |k|²) to the power −s. Coarse shapes count more than fine detail: s sets the blur."),
        ("Which exponent s keeps the metric of a robot that stands still finite in d dimensions?",
         "s > d/2. The usual choice s = (d + 1)/2 (Mathew and Mezić 2011) keeps a margin of 1/2."),
        ("This notebook names the path coefficient c_k. Which names does fundamentals/ergodic_control/metric.py use?",
         "The names of Sun et al.: c_k for the target, phi_k for the path, lam_k for the weight, D for the metric."),
    ]


@app.function
def test_shapes_are_orthonormal():
    # Grid integral: the midpoint rule on 4,000 cells integrates these cosine products exactly.
    x = (np.arange(4000) + 0.5) / 4000
    f = cosine_shape(np.arange(12)[:, None], x[None, :])
    assert np.max(np.abs(f @ f.T / len(x) - np.eye(12))) < 1e-12


@app.function
def test_patrol_coefficients_equal_the_band_mean():
    # The time average of 2,000 path samples against the closed-form integral over [a, b].
    ks = np.arange(10)
    for a, b in [(0.2, 0.6), (0.13, 0.91), (0.0, 1.0), (0.7, 0.3), (0.45, 0.45)]:
        assert np.max(np.abs(path_coefficients(patrol_path(a, b), 10) - band_mean(ks, a, b))) < 1e-5


@app.function
def test_time_order_does_not_matter():
    xs = patrol_path(0.1, 0.7)
    c = path_coefficients(xs, 10)
    shuffled = np.random.default_rng(0).permutation(xs)
    assert np.allclose(path_coefficients(xs[::-1], 10), c, rtol=0.0, atol=1e-12)
    assert np.allclose(path_coefficients(shuffled, 10), c, rtol=0.0, atol=1e-12)


@app.function
def test_gaussian_target_matches_its_fourier_transform():
    # Textbook value: the integral of cos(w x) N(x; mu, sig^2) over the line is cos(w mu) exp(-(w sig)^2 / 2).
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
    # Textbook series: the sum over k >= 1 of 1 / (1 + k^2) is (pi coth(pi) - 1) / 2. At x0 = 0, F_k(0)^2 = 2.
    # The terms with k >= K add less than 2 / (K - 1).
    k_max = 100_000
    gap = (math.pi / math.tanh(math.pi) - 1.0) - still_metric(0.0, k_max, 1.0)
    assert 0.0 < gap < 2.0 / (k_max - 1)


@app.function
def test_weight_sum_is_the_mean_price_of_standing_still():
    # Grid average over 2,000 spots: on this grid each F_k^2 with k < 40 has the mean 1 exactly.
    spots = (np.arange(2000) + 0.5) / 2000
    for s in (0.5, 1.0, 1.5):
        mean = np.mean([still_metric(x0, 40, s) for x0 in spots])
        assert abs(mean - weight_sum_curve(40, s, 1)[-1]) < 1e-9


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


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Ergodic coverage: the Fourier metric

    A robot searches a corridor for a lost object. A target map $\phi(x)$ says where the object probably is.
    A good search spends time at each place in proportion to $\phi$. The Fourier metric $\mathcal{E}$ turns this rule into one number.

    | Where this idea lives in the repository | File |
    |---|---|
    | Ergodic control lesson, stage 1: the metric | [`fundamentals/ergodic_control/README.md`](../../fundamentals/ergodic_control/README.md) |
    | Shapes, coefficients and metric in code | [`fundamentals/ergodic_control/metric.py`](../../fundamentals/ergodic_control/metric.py) |
    | A controller that drives the metric down | [`fundamentals/ergodic_control/smc.py`](../../fundamentals/ergodic_control/smc.py) |
    | Digest of the paper | [`third_party/_digests/ergodic-control.md`](../../third_party/_digests/ergodic-control.md) |

    Notation: $c_k$ belongs to the path and $\phi_k$ to the target, as in Mathew and Mezić (2011) and Miller et al. (2016).
    The lesson code follows Sun et al., arXiv 2609.13295. It swaps the two names: there `c_k` is the target and `phi_k` the path.
    The lesson code also writes `lam_k` for $\Lambda_k$ and `D` for $\mathcal{E}$.
    Positions are fractions of the corridor length, so the corridor is $[0, 1]$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. A coefficient is a time average

    Lay cosine shapes over the corridor: $F_0(x) = 1$ and $F_k(x) = \sqrt{2}\cos(k\pi x)$ for $k \geq 1$.
    Shape $k$ has $k$ half-waves. While the robot drives, it reads the value of each shape at its position.
    The coefficient $c_k$ is the time average of these readings (Sun et al., equation (4.6); Miller et al., 2016).
    Here the robot patrols the band $[a, b]$ at constant speed. It makes six passes in $T = 60$ s.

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
                r"x(t) &\ \text{patrols}\ \big[\note{aa}{\tangle{a}},\ \note{bb}{\tangle{b}}\big]"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 2, "min_value": 0, "max_value": 9, "step": 1, "digits": 0, "color": MODEL},
                "a": {"value": 0.2, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
                "b": {"value": 0.6, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
            },
            notes={
                "kk": {"text": "which shape: $k$ half-waves", "side": "top"},
                "aa": {"text": "left turning point of the patrol", "side": "bottom"},
                "bb": {"text": "right turning point of the patrol", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (coefficient,)


@app.cell(hide_code=True)
def _(ObservablePlot, coefficient, mo):
    _v, _v0 = coefficient.values, coefficient.committed_values
    k_now, _k0 = int(round(_v["k"])), int(round(_v0["k"]))
    _lo, _hi = min(_v["a"], _v["b"]), max(_v["a"], _v["b"])
    _lo0, _hi0 = min(_v0["a"], _v0["b"]), max(_v0["a"], _v0["b"])
    _T = 60.0
    _xs, _xs0 = patrol_path(_lo, _hi), patrol_path(_lo0, _hi0)
    _t = (np.arange(len(_xs)) + 0.5) * _T / len(_xs)
    _reading = cosine_shape(k_now, _xs)
    _avg, _avg0 = running_average(_reading), running_average(cosine_shape(_k0, _xs0))
    # Rounding to 9 digits and adding 0.0 turns a rounding residue such as -1e-17 into a clean 0.000.
    c_now = round(float(path_coefficients(_xs, k_now + 1)[k_now]), 9) + 0.0
    _c_band = round(float(band_mean(k_now, _lo, _hi)), 9) + 0.0
    c_rev = round(float(path_coefficients(_xs[::-1], k_now + 1)[k_now]), 9) + 0.0
    c_full = round(float(band_mean(k_now, 0.0, 1.0)), 9) + 0.0
    c_still = round(float(cosine_shape(k_now, _lo)), 9) + 0.0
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
            "band": {"lo": _lo, "hi": _hi, "bottom": -1.6, "top": 1.6},
            "now": {"lo": _lo, "hi": _hi, "c": c_now},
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
    return c_full, c_now, c_rev, c_still, k_now


@app.cell(hide_code=True)
def _(c_full, c_now, c_rev, c_still, k_now, mo):
    mo.md(rf"""
    **Analogy.** You hike through hilly land with an altimeter. Your mean height depends on where you spent your time.
    The order of your stops does not change it. The shape $F_k$ is the land, and $c_k$ is your mean height.

    **Do.** Predict first, then drag to check:

    1. Set $k = 0$. Predict $c_0$ for any patrol. Then drag $a$ and $b$.
    2. Drag $a$ to 0 and $b$ to 1. Predict $c_1$ and $c_2$.
    3. Drag $b$ onto $a$. Predict what $c_k$ becomes.

    **Observe.** Now $c_{{{k_now}}} = {c_now:.3f}$. The same positions in reverse time order give ${c_rev:.3f}$.
    So the order of the visits does not matter. Only the time share of each place counts.
    A patrol of the whole corridor gives $c_{{{k_now}}} = {c_full:.3f}$.
    A robot that stands still at the left end of the band reads $F_{{{k_now}}} = {c_still:.3f}$ all the time.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The metric compares two lists

    The target has its own coefficients $\phi_k = \int_0^1 F_k(x)\,\phi(x)\,dx$ (Sun et al., equation (4.3)).
    Compare the two lists shape by shape. The metric adds the squared gaps, each with a weight $\Lambda_k$ (Sun et al., equation (4.7)).
    With all shapes, $\mathcal{E} = 0$ means that the path spends its time like the target.
    Here the metric uses the shapes $k = 0$ to $9$ and the weights $\Lambda_k = 1/(1 + k^2)$.
    These shapes cannot see detail finer than about a tenth of the corridor. The target is a Gaussian bump.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    compare = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{target}\quad & \phi(x) \propto \mathcal{N}\big(x;\ \note{m}{\tangle{mu}},\ \note{w}{\tangle{sig}}^2\big)\ \text{on}\ [0, 1] \\"
                r"\text{metric}\quad & \mathcal{E} = \sum_{k=0}^{9} \Lambda_k\,\big(c_k - \phi_k\big)^2 \\"
                r"\text{path}\quad & x(t)\ \text{patrols}\ \big[\note{aa}{\tangle{a}},\ \note{bb}{\tangle{b}}\big]"
                r"\end{aligned}"
            ),
            parameters={
                "mu": {"value": 0.45, "min_value": 0.05, "max_value": 0.95, "step": 0.01, "digits": 2, "color": DATA},
                "sig": {"value": 0.1, "min_value": 0.02, "max_value": 0.4, "step": 0.01, "digits": 2, "color": DATA},
                "a": {"value": 0.2, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
                "b": {"value": 0.6, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
            },
            notes={
                "m": {"text": "where the target peaks", "side": "top"},
                "w": {"text": "how wide the target is", "side": "top"},
                "aa": {"text": "left turning point of the patrol", "side": "bottom"},
                "bb": {"text": "right turning point of the patrol", "side": "bottom"},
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
    _terms = _lam * (_c - _phi) ** 2
    top_terms = [(int(k), float(_terms[k])) for k in np.argsort(_terms)[::-1][:3]]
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
                Now $\mathcal{{E}} = {e_now:.4f}$. While you drag, the dashed gray box and the gray rings keep the state from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return best, e_before, e_now, e_peak, e_slow, top_terms


@app.cell(hide_code=True)
def _(best, e_before, e_now, e_peak, e_slow, mo, top_terms):
    _top = ", ".join(rf"$k = {k}$: ${t:.4f}$" for k, t in top_terms)
    _mantissa, _exponent = f"{e_slow:.1e}".split("e")
    mo.md(rf"""
    **Analogy.** Two cooks make the same soup. A judge compares the amount of each ingredient: $c_k$ against $\phi_k$.
    The judge cares more about the main ingredients than about the spices. That care is the weight $\Lambda_k$.

    **Do.** Predict first, then drag to check:

    1. Predict the best band for this target. Then drag $a$ and $b$ to make $\mathcal{{E}}$ small.
    2. Shift the band to the left of the target. Predict which gap grows most.
    3. Drag $a$ and $b$ both onto the peak. Predict: does standing still beat your best band?

    **Observe.** Now $\mathcal{{E}} = {e_now:.4f}$. While you drag, ${e_before:.4f}$ is the value from before the drag.
    The three largest terms are {_top}.
    On a grid of steps of {best["step"]}, the best band is $[{best["a"]:.2f}, {best["b"]:.2f}]$ with $\mathcal{{E}} = {best["E"]:.4f}$.
    A robot that stands at the peak gets ${e_peak:.4f}$.
    A robot that slows down where $\phi$ is high gets ${_mantissa} \times 10^{{{int(_exponent)}}}$. A constant speed cannot follow the bump.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The weights: coarse shapes count more

    The weight $\Lambda_k = (1 + \lVert k\rVert^2)^{-s}$ falls with the index, so coarse shapes count more than fine detail.
    In $d$ dimensions $k$ is a vector of $d$ indices. The usual exponent is $s = (d+1)/2$ (Mathew and Mezić, 2011).
    Why not $s = 0$? A robot that stands still puts all its time into one point. Its fine shapes never average out.
    $W$ is the metric of such a robot, as a mean over all spots, for the flat target $\phi = 1$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    blur = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\Lambda_k &= \big(1 + \lVert k\rVert^2\big)^{-s}, \qquad s = \note{ss}{\tangle{s}} \\"
                r"\note{wd}{W} &= \sum_{k \neq 0,\ k_i < K} \Lambda_k, \qquad K = \note{kk}{\tangle{K}}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 1.0, "min_value": 0.0, "max_value": 2.5, "step": 0.05, "digits": 2, "color": MODEL},
                "K": {"value": 10, "min_value": 2, "max_value": 256, "step": 1, "digits": 0, "color": MODEL,
                      "pixels_per_step": 3},
            },
            notes={
                "ss": {"text": "how fast fine shapes lose weight", "side": "top"},
                "wd": {"text": "price of standing still, mean over spots", "side": "bottom",
                       "color": {"light": "#b45b1b", "dark": "#ffad66"}},
                "kk": {"text": "shapes in each direction", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (blur,)


@app.cell(hide_code=True)
def _(ObservablePlot, blur, mo):
    _v, _v0 = blur.values, blur.committed_values
    s_now, big_k = float(_v["s"]), int(round(_v["K"]))
    _s0, _k0 = float(_v0["s"]), int(round(_v0["K"]))
    robot_x0 = 0.3
    _x = np.linspace(0.0, 1.0, 801)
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
            x: { domain: [1, 8], ticks: [1, 2, 3, 4, 5, 6, 7, 8], tickFormat: (d) => String(2 ** d),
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
    **Analogy.** Take two photos of the corridor and blur them. Photo 1 shows the target. Photo 2 shows where the robot was.
    The metric compares the blurred photos. A larger $s$ blurs more, so fine detail counts less.

    **Do.** Predict first, then drag to check:

    1. Raise $s$ from 1 to 2. Predict: does the blurred robot get wider or narrower?
    2. Set $s = 0.5$ and drag $K$ up. Predict how $W$ grows in the corridor.
    3. Set $s = 1$. Predict: does $W$ level off in the corridor? In the room?

    **Observe.** With $s = {s_now:.2f}$ and $K = {big_k}$, $W = {w_sums["corridor"]:.3f}$ in the corridor and ${w_sums["room"]:.3f}$ in the room.
    Doubling $K$ adds ${w_sums["gain_corridor"]:.3f}$ in the corridor and ${w_sums["gain_room"]:.3f}$ in the room.
    A sum that gains a fixed amount at each doubling never levels off.
    The usual room exponent $s = (d+1)/2 = 1.5$ gives $W = {w_sums["room_usual"]:.3f}$ even at $K = 256$.
    The robot at $x_0 = {robot_x0}$ has $\mathcal{{E}} = {e_robot:.3f}$ with these weights.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: a coefficient is a time average": mo.md(r"""
            The time density of a path gives each place its share of the time:

            $$p_T(x) = \frac{1}{T}\int_0^T \delta\big(x - x(t)\big)\,dt.$$

            Its coefficient on shape $k$ is the overlap $\int_0^1 F_k(x)\,p_T(x)\,dx$. Swap the two integrals.
            The delta picks the value at the robot:

            $$c_k = \frac{1}{T}\int_0^T\!\!\int_0^1 F_k(x)\,\delta\big(x - x(t)\big)\,dx\,dt = \frac{1}{T}\int_0^T F_k\big(x(t)\big)\,dt.$$

            Only $p_T$ enters, so the order of the visits does not matter (Sun et al., page 32).
            A patrol at constant speed has $p_T = 1/(b-a)$ on $[a, b]$. So $c_k$ is the band mean:

            $$c_k = \frac{1}{b-a}\int_a^b \sqrt{2}\cos(k\pi x)\,dx = \frac{\sqrt{2}\,\big(\sin k\pi b - \sin k\pi a\big)}{k\pi\,(b-a)}, \qquad k \geq 1.$$

            `test_patrol_coefficients_equal_the_band_mean` compares this formula with the time average of 2,000 samples.
            `test_time_order_does_not_matter` reverses and shuffles the path.
            """),
            "Derivation: the shapes are orthonormal": mo.md(r"""
            For $j \neq k$ the integral $\int_0^1 \cos(j\pi x)\cos(k\pi x)\,dx$ is zero. For $j = k \geq 1$ it is $1/2$.
            The factor $\sqrt{2}$ is the $1/h_k$ of Sun et al. (4.2). It gives each shape $\int_0^1 F_k^2\,dx = 1$.
            So the coefficients rebuild a density: $p(x) = \sum_k c_k F_k(x)$, Sun et al. (4.4).
            `test_shapes_are_orthonormal` checks the integrals for $j, k < 12$ on a grid.
            """),
            "Derivation: the coefficients of a Gaussian target": mo.md(r"""
            Far from the walls, the integral over $[0, 1]$ equals the integral over the whole line.
            For a Gaussian this integral is a textbook value, the characteristic function:

            $$\int_{-\infty}^{\infty} \cos(\omega x)\,\mathcal{N}(x; \mu, \sigma^2)\,dx = \cos(\omega\mu)\,e^{-\omega^2\sigma^2/2}.$$

            Set $\omega = k\pi$ and multiply by $\sqrt{2}$:

            $$\phi_k = \sqrt{2}\cos(k\pi\mu)\,e^{-(k\pi\sigma)^2/2}.$$

            A narrow target keeps large $\phi_k$ up to a high $k$, so it needs many shapes.
            `test_gaussian_target_matches_its_fourier_transform` checks this formula.
            """),
            "Derivation: the metric compares two blurred densities": mo.md(r"""
            Blur a density with the weights: $(Bp)(x) = \sum_k \sqrt{\Lambda_k}\,c_k\,F_k(x)$.
            The shapes are orthonormal. So the squared distance of two blurred densities is a sum of squares:

            $$\int_0^1 \big((Bp)(x) - (B\phi)(x)\big)^2\,dx = \sum_k \Lambda_k\,(c_k - \phi_k)^2 = \mathcal{E}.$$

            Large weights keep the coarse shapes. Small weights erase the fine detail.
            `test_metric_is_the_distance_of_two_blurred_densities` checks this with a grid integral.
            """),
            "Derivation: the price of standing still, and the rule s > d/2": mo.md(r"""
            A robot that stands at $x_0$ has $c_k = F_k(x_0)$. The flat target has $\phi_0 = 1$ and $\phi_k = 0$ otherwise:

            $$\mathcal{E}(x_0) = \sum_{k \neq 0} \Lambda_k\,F_k(x_0)^2.$$

            Each $F_k^2$ has the mean 1 over the corridor or the room. So the mean over all spots is $W = \sum_{k \neq 0}\Lambda_k$.
            $N$ independent samples of the flat target average $N$ such robots. Their metric has the mean $W/N$.

            The number of index vectors with $\lVert k\rVert \approx r$ grows like $r^{d-1}$. So $W$ grows like

            $$\int^{\infty} r^{d-1}\, r^{-2s}\,dr,$$

            and this integral is finite only for $s > d/2$. A point has a norm only in such a negative Sobolev space (Sun et al., pages 42 to 43).
            At $s = d/2$, each doubling of $K$ adds a fixed amount: $\ln 2$ in the corridor and $\tfrac{\pi}{2}\ln 2$ in the room.
            For $s = 1$ in the corridor, the textbook series $\sum_{k \geq 1} 1/(1+k^2) = (\pi\coth\pi - 1)/2$ is the limit of $W$.

            Tests: `test_weight_sum_is_the_mean_price_of_standing_still`, `test_independent_samples_reach_w_over_n`,
            `test_doubling_k_adds_a_fixed_amount_at_s_equal_d_over_2` and `test_still_robot_at_the_wall_matches_the_coth_series`.
            """),
            "Derivation: a robot that slows down where the target is high": mo.md(r"""
            Let $\Phi$ be the cumulative target. At the time $t_j = (j + \tfrac12)\,T/N$ the robot stands at $x_j = \Phi^{-1}\big((j + \tfrac12)/N\big)$.
            Between $x$ and $x + dx$ it then spends the time share $\phi(x)\,dx$. So its time density is $\phi$.
            Its speed $1/\big(T\,\phi(x)\big)$ is low where $\phi$ is high. This construction is ours.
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
            Which shape shows the largest gap $c_k - \phi_k$, and why? Is $\mathcal{E}$ zero? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            Shape $k = {_k}$. It is high at both ends and low in the middle. The patrol never visits the ends.
            So $c_{_k} = {_c[_k]:.3f}$, while $\phi_{_k} = 0$. The patrol is symmetric, so $c_1 = {round(_c[1], 9) + 0.0:.3f}$.
            The term $\Lambda_{_k}\,c_{_k}^2 = {_terms[_k]:.3f}$ gives most of $\mathcal{{E}} = {_e:.3f}$. So $\mathcal{{E}}$ is not zero.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read stage 1 of the lesson README and pages 44 to 45 of Sun et al.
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
