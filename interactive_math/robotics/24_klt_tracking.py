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
def sine_step(d_true, d_est, wavelength):
    """One Lucas-Kanade step on I0(x) = sin(w x), summed over whole periods: d + sin(w (d_true - d)) / w."""
    w = 2.0 * math.pi / wavelength
    return d_est + math.sin(w * (d_true - d_est)) / w


@app.function
def sine_iterates(d_true, wavelength, n=8):
    """The estimates d_0 = 0, d_1, ..., d_n of Lucas-Kanade on a sine of the given wavelength (px)."""
    out = [0.0]
    for _ in range(n):
        out.append(sine_step(d_true, out[-1], wavelength))
    return np.array(out)


@app.function
def lk_step(f0, df0, f1, xs, d):
    """One Lucas-Kanade step for any 1-D brightness: d + sum f0'(x) (f0(x) - f1(x + d)) / sum f0'(x)^2."""
    g = df0(xs)
    e = f0(xs) - f1(xs + d)
    return d + float(np.sum(g * e) / np.sum(g * g))


@app.function
def texture(n=512, blur=2.0, seed=4):
    """A seeded random brightness row, smoothed by a Gaussian of `blur` px (periodic), scaled to [0, 1]."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n)
    s = np.fft.irfft(np.fft.rfft(rng.uniform(-1.0, 1.0, n)) * np.exp(-0.5 * (2.0 * math.pi * f * blur) ** 2), n)
    return (s - s.min()) / (s.max() - s.min())


@app.function
def fourier_shift(sig, d):
    """The periodic row moved by d px to the right, I1(x) = I0(x - d); exact for a band-limited row."""
    n = len(sig)
    f = np.fft.rfftfreq(n)
    return np.fft.irfft(np.fft.rfft(sig) * np.exp(-2j * math.pi * f * d), n)


@app.function
def half_size(sig):
    """Next pyramid level: blur with the kernel (1, 4, 6, 4, 1) / 16, then keep every second sample."""
    kernel = (1.0, 4.0, 6.0, 4.0, 1.0)
    blurred = sum(c / 16.0 * np.roll(sig, s) for c, s in zip(kernel, range(-2, 3)))
    return blurred[::2]


@app.function
def track_1d(i0, i1, centres, half=10, levels=3, iters=30):
    """Pyramidal Lucas-Kanade in 1-D for several centres at once (Bouguet 2001, 1-D form).

    Start with d = 0 on the top level, refine with `iters` steps, pass 2 d down, repeat to level 0.
    half = 10 gives the 21-pixel window of twin_vo (feature_tracker.cpp:15).
    """
    p0, p1 = [np.asarray(i0, float)], [np.asarray(i1, float)]
    for _ in range(levels):
        p0.append(half_size(p0[-1]))
        p1.append(half_size(p1[-1]))
    centres = np.asarray(centres, float)
    d = np.zeros(len(centres))
    for lv in range(levels, -1, -1):
        a, b = p0[lv], p1[lv]
        n = len(a)
        grid = np.arange(n, dtype=float)
        grad = 0.5 * (np.roll(a, -1) - np.roll(a, 1))
        xs = centres[:, None] / 2.0**lv + np.arange(-half, half + 1)[None, :]
        g = np.interp(xs, grid, grad, period=n)
        t = np.interp(xs, grid, a, period=n)
        den = np.maximum(np.sum(g * g, axis=1), 1e-12)
        for _ in range(iters):
            e = t - np.interp(xs + d[:, None], grid, b, period=n)
            d = d + np.sum(g * e, axis=1) / den
        if lv:
            d = 2.0 * d
    return d


@app.function
def capture_curve(levels, shifts=None, tol=0.1, blur=2.0):
    """Share of 12 centres tracked within tol px, for each true shift; the row has a blur of 2 px."""
    shifts = np.arange(0.0, 24.01, 1.0) if shifts is None else np.asarray(shifts, float)
    row = texture(blur=blur)
    centres = np.linspace(40.0, 470.0, 12)
    out = []
    for d in shifts:
        est = track_1d(row, fourier_shift(row, d), centres, levels=levels)
        out.append(float(np.mean(np.abs(est - d) < tol)))
    return shifts, np.array(out)


@app.function
def capture_factor(levels):
    """How much farther a pyramid with L levels above the image reaches than one level: 2^(L+1) - 1."""
    return 2 ** (levels + 1) - 1


@app.function
def edge_energy(contrast, blur, length):
    """Sum of squared gradients across one straight edge c Phi(x / w), along `length` px: length c^2 / (2 sqrt(pi) w)."""
    return length * contrast**2 / (2.0 * math.sqrt(math.pi) * blur)


@app.function
def corner_matrix(alpha_deg, g):
    """The 2 x 2 gradient matrix G of two edges with energy g each, whose normals make the angle alpha."""
    a = math.radians(alpha_deg)
    n1, n2 = np.array([1.0, 0.0]), np.array([math.cos(a), math.sin(a)])
    return g * (np.outer(n1, n1) + np.outer(n2, n2))


@app.function
def corner_eigs(alpha_deg, g):
    """Eigenvalues of corner_matrix: g (1 - |cos alpha|) and g (1 + |cos alpha|)."""
    c = abs(math.cos(math.radians(alpha_deg)))
    return g * (1.0 - c), g * (1.0 + c)


@app.function
def flow_ellipse(alpha_deg, g, sigma, n=73):
    """Points of the 1-sigma ellipse of the flow estimate, covariance sigma^2 G^-1, and its two half-axes (px)."""
    vals, vecs = np.linalg.eigh(corner_matrix(alpha_deg, g))
    axes = sigma / np.sqrt(np.maximum(vals, 1e-12))
    t = np.linspace(0.0, 2.0 * math.pi, n)
    pts = (vecs * axes) @ np.vstack([np.cos(t), np.sin(t)])
    return pts.T, axes


@app.function
def reject_good(s, t):
    """Share of good tracks that fail a round trip of threshold t px, per-axis error s px on each pass.

    The return error is the sum of two independent 2-D Gaussian errors: per-axis variance 2 s^2.
    Its length is Rayleigh distributed, so P(|e| > t) = exp(-t^2 / (4 s^2)).
    """
    return math.exp(-t * t / (4.0 * s * s))


@app.function
def rayleigh_pdf(r, s):
    """Density of the round-trip error length r, for the per-axis error s of one pass."""
    v = 2.0 * s * s
    r = np.asarray(r, float)
    return r / v * np.exp(-r * r / (2.0 * v))


@app.function
def course_lab03():
    """Lab 3 of the Stereo_VO course on KITTI 00, frames 0 to 1: 11 of 300 tracks fail the round trip.

    Source: third_party/Stereo_VO/course/tools/results.json (key lab03.round_trip_bad) and
    course/lessons/0004-optical-flow.html line 166, commit 374efde.
    """
    return {"tracks": 300, "round_trip_bad": 11}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does one Lucas-Kanade step compute in one dimension?",
         "$d_{\\mathrm{new}}$ = d + sum I0'(x) (I0(x) - I1(x + d)) / sum I0'(x)${}^{2}$: a least-squares fit of the linear brightness model."),
        ("On a sine of wavelength lambda, which shifts does Lucas-Kanade find?",
         "Shifts below lambda / 2. A larger shift lands on d - lambda: the iterations lock onto the wrong period."),
        ("Why does a pyramid widen the reach of the tracker?",
         "Each level halves the motion in pixels. With L levels above the image the reach grows $2^{L+1}$ - 1 times."),
        ("What is the aperture problem, in terms of the matrix G?",
         "On a straight edge all gradients are parallel, so G has one eigenvalue 0: the motion along the edge is unknown."),
        ("What is the covariance of the 2-D flow estimate?",
         "$\\sigma^{2}$ $G^{-1}$: the half-axes of its ellipse are sigma / sqrt(lambda) along the eigenvectors of G."),
        ("Which corner score does twin_vo use, and which one does our NumPy tracker use?",
         "twin_vo: FAST with threshold 20. Our NumPy tracker: Shi-Tomasi, the smaller eigenvalue of G."),
        ("What share of good tracks fails a round trip with threshold t?",
         "exp(-$t^{2}$ / (4 $s^{2}$)) for a per-axis error s on each pass: a 2-D Gaussian with variance 2 $s^{2}$ per axis."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Shift d defined by matching",
         "Lucas-Kanade defines the shift d of a window as the one that minimises the sum of $(I_1(x+d) - I_0(x))^2$."),
        ("T2", "Taylor: value plus slope times step",
         "For a differentiable function, $f(x + h) = f(x) + f'(x)\\,h$ plus a rest that shrinks faster than $h$."),
        ("T3", "Least squares: normal equations",
         "The x that minimises $\\lVert J x - r \\rVert^2$ solves $J^\\top J\\, x = J^\\top r$."),
        ("T4", "Independent variances add",
         "The variance of a sum or a difference of two independent random variables is the sum of their variances."),
        ("T5", "Symmetric matrix: orthogonal eigenvectors",
         "A symmetric matrix has orthogonal eigenvectors, and it stretches each one by its eigenvalue."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("L", "One step: slope-weighted brightness gap", ["T1", "T2", "T3"]),
        ("C", "Reach: half a wavelength", ["L"]),
        ("P", "Pyramid: reach grows per level", ["C"]),
        ("A", "Corner: both eigenvalues large", ["L", "T5"]),
        ("R", "Round trip drops bad tracks", ["P", "A", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "f(x) = $x^{2}$. To first order, how much does f change from x = 3 to x = 3.1?",
         "0.6", ["0.09", "6", "0.61"],
         "The slope at 3 is 6, so the change is 6 times 0.1. The exact change is 0.61; first order drops 0.01. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 1."),
        ("footing", "You fit one number d to minimise the sum of ($a_{i}$ d - $r_{i}$)${}^{2}$. Which d is best?",
         "sum(a r) / sum(a²)", ["sum(r) / sum(a)", "mean of r / a", "sum(a²) / sum(a r)"],
         "Set the derivative to zero: sum a (a d - r) = 0. Plain ratios of sums ignore the weights a. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        ("footing", "Two independent errors each have variance 1. What is the standard deviation of their difference?",
         "1.41", ["0.00", "2.00", "1.00"],
         "Variances add for a difference too: 1 + 1 = 2, and the square root is 1.41. The errors do not cancel. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        (1, "A sine has a wavelength of 20 px and moves by 4 px. Where does the first step land?",
         "At 3.03 px", ["At 4.00 px", "At 1.27 px", "At 0.95 px"],
         "One step gives sin(w d) / w with w = 2 pi / 20: 0.951 times 3.18 = 3.03 px. One step is not exact; "
         "the linear model only holds near d. The iterations then close the rest."),
        (1, "The same sine moves by 14 px. Where do the iterations end?",
         "At -6 px", ["At 14 px", "At 0 px", "At 6 px"],
         "14 px is more than half the wavelength. Each step moves towards the nearest copy of the pattern, "
         "which lies at 14 - 20 = -6 px. A pyramid with blur avoids this lock-in."),
        (2, "Both edges of a corner have the same normal. What is the smaller eigenvalue of G?",
         "Zero", ["Half the larger one", "Equal to the larger one"],
         "With alpha = 0 the two edges are one straight edge. All gradients are parallel, so G has rank 1. "
         "The motion along the edge is free: this is the aperture problem."),
        (2, "The angle between the edge normals grows from 30 to 90 degrees. What does the long axis of the ellipse do?",
         "It shrinks", ["It grows", "It stays the same"],
         "The long axis is sigma / sqrt(g (1 - cos alpha)). At 30 degrees 1 - cos alpha = 0.134; at 90 degrees it is 1. "
         "A right angle pins the motion best."),
        (3, "Each pass has a per-axis error of 0.5 px, and the threshold is 1 px. Which share of good tracks fails?",
         "37 %", ["5 %", "0 %", "63 %"],
         "exp(-1 / (4 * 0.25)) = exp(-1) = 0.37. The return error adds two passes (T4), so its spread is larger "
         "than one pass. A per-axis error of 0.5 px is far too large for a 1 px threshold."),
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
def test_sine_step_matches_the_numeric_step():
    # Independent side: lk_step sums over 4 whole wavelengths with exact derivatives. Over whole periods the cross
    # term sum sin cos vanishes, so the numeric step equals the closed form to round-off.
    for lam, d_true, d in [(20.0, 4.0, 0.0), (32.0, 7.5, 2.0), (12.0, -2.0, 1.0)]:
        w = 2.0 * math.pi / lam
        xs = np.linspace(0.0, 4.0 * lam, 400, endpoint=False)
        num = lk_step(lambda x: np.sin(w * x), lambda x: w * np.cos(w * x), lambda x: np.sin(w * (x - d_true)), xs, d)
        assert abs(num - sine_step(d_true, d, lam)) < 1e-10


@app.function
def test_sine_reach_is_half_a_wavelength():
    # Inside lambda / 2 the iterations reach d; beyond it they reach d - lambda (the next copy of the pattern).
    lam = 20.0
    for d_true in (2.0, 6.0, 9.5):
        assert abs(sine_iterates(d_true, lam, 60)[-1] - d_true) < 1e-9
    for d_true in (10.5, 14.0, 19.0):
        assert abs(sine_iterates(d_true, lam, 60)[-1] - (d_true - lam)) < 1e-9


@app.function
def test_pyramid_reaches_farther_than_one_level():
    # Seeded row and Fourier shifts: deterministic. One level loses most centres at 12 px; three levels keep them.
    shifts, one = capture_curve(0, [2.0, 12.0])
    _, three = capture_curve(3, [2.0, 12.0])
    assert one[0] == 1.0 and three[0] == 1.0
    assert one[1] < 0.5 and three[1] == 1.0
    assert capture_factor(3) == 15


@app.function
def test_edge_energy_is_a_grid_integral():
    # Independent side: the derivative of c Phi(x / w) is c / w times the normal density, summed on a fine grid.
    c, w, length = 40.0, 1.3, 21.0
    x = np.linspace(-12.0, 12.0, 200_001)
    slope = c / w * np.exp(-0.5 * (x / w) ** 2) / math.sqrt(2.0 * math.pi)
    integral = float(np.sum(slope**2) * (x[1] - x[0])) * length
    assert abs(integral / edge_energy(c, w, length) - 1.0) < 1e-6


@app.function
def test_corner_eigenvalues_against_numpy():
    for alpha in (0.0, 15.0, 45.0, 90.0, 130.0):
        lo, hi = corner_eigs(alpha, 3.0)
        vals = np.linalg.eigvalsh(corner_matrix(alpha, 3.0))
        assert abs(vals[0] - lo) < 1e-9 and abs(vals[1] - hi) < 1e-9


@app.function
def test_flow_covariance_monte_carlo():
    # The least-squares flow of 441 gradients with brightness noise sigma has covariance sigma^2 G^-1.
    # 20,000 seeded draws: the relative standard error of a variance is sqrt(2 / 20000) = 1 %; 5 % fails a correct
    # formula with a probability below 1e-6.
    rng = np.random.default_rng(7)
    J = rng.normal(0.0, 3.0, (441, 2)) * np.array([1.0, 0.4])
    G, sigma = J.T @ J, 2.0
    noise = rng.normal(0.0, sigma, (20_000, 441))
    flows = np.linalg.solve(G, J.T @ noise.T).T
    cov = np.cov(flows.T)
    ref = sigma**2 * np.linalg.inv(G)
    assert np.allclose(np.diag(cov) / np.diag(ref), 1.0, atol=0.05)


@app.function
def test_round_trip_tail_monte_carlo():
    # 200,000 seeded pairs of passes; the reject share is about 0.37 with a standard error of 0.0011, so the band
    # 0.01 is 9 standard errors wide: a correct formula fails with a probability far below 1e-6.
    rng = np.random.default_rng(8)
    s, t = 0.5, 1.0
    err = rng.normal(0.0, s, (200_000, 2)) + rng.normal(0.0, s, (200_000, 2))
    assert abs(float(np.mean(np.linalg.norm(err, axis=1) > t)) - reject_good(s, t)) < 0.01
    r = np.linspace(0.0, 10.0, 100_001)
    assert abs(float(np.sum(rayleigh_pdf(r, s)) * (r[1] - r[0])) - 1.0) < 1e-6


@app.function
def test_quiz_answers():
    # Footing: first-order change of x^2 at 3 by 0.1 is 0.6; the one-number least-squares fit; sqrt(2) = 1.41.
    assert abs(2.0 * 3.0 * 0.1 - 0.6) < 1e-12 and abs((3.1**2 - 3.0**2) - 0.61) < 1e-12
    a, r = np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 7.0])
    assert abs(np.linalg.lstsq(a[:, None], r, rcond=None)[0][0] - np.sum(a * r) / np.sum(a * a)) < 1e-12
    assert abs(math.sqrt(2.0) - 1.41) < 0.005
    # Section 1: the first step on a 20 px sine moved by 4 px; the end point for a 14 px move.
    assert abs(sine_iterates(4.0, 20.0, 1)[1] - 3.03) < 0.005
    assert abs(sine_iterates(14.0, 20.0, 60)[-1] + 6.0) < 1e-9
    # Section 2: alpha = 0 gives a zero eigenvalue; the long axis at 90 degrees is shorter than at 30 degrees.
    assert corner_eigs(0.0, 5.0)[0] == 0.0
    assert flow_ellipse(90.0, 100.0, 1.0)[1].max() < flow_ellipse(30.0, 100.0, 1.0)[1].max()
    assert abs((1.0 - math.cos(math.radians(30.0))) - 0.134) < 0.0005
    # Section 3: exp(-1) = 0.37.
    assert abs(reject_good(0.5, 1.0) - 0.37) < 0.005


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lucas-Kanade tracking: following a corner from frame to frame

    A drone with a stereo camera sees a few hundred corners in each image.
    Its odometry must find every corner of frame $k-1$ again in frame $k$, to a fraction of a pixel.
    The Lucas-Kanade tracker does this with one small least-squares fit for each corner.
    This notebook builds that fit in one dimension, then in two, and ends with the check that drops bad tracks.

    | Where this idea lives in the repository | File |
    |---|---|
    | Our NumPy tracker: pyramidal Lucas-Kanade, corners, round trip | [`integrations/stereo_vo/numpy_vo/frontend.py`](../../integrations/stereo_vo/numpy_vo/frontend.py) |
    | Stereo VO lesson: twin_vo, our NumPy VO and cuVSLAM on drone flights | [`integrations/stereo_vo/README.md`](../../integrations/stereo_vo/README.md) |
    | cuVSLAM lesson: the drone flights and their ground truth | [`integrations/cuvslam/README.md`](../../integrations/cuvslam/README.md) |

    Upstream: twin_vo tracks with OpenCV's pyramidal KLT in
    [`feature_tracker.cpp`](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/frontend/feature_tracker.cpp#L35-L61)
    (commit `374efde`, MIT license).
    Notation: $I_0$ is the old image, $I_1$ the new one, $d$ the shift in pixels, $I_0'$ the slope of $I_0$.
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
    ## 1. One dimension first: a step, its reach, and the pyramid

    Where did the window of the old row go? The definition (T1) asks for the $d$ that best matches the rows.
    That cost is not quadratic in $d$, so no formula gives $d$ at once.
    Taylor (T2) makes it quadratic near a guess: $I_1(x + d) \approx I_0(x) - I_0'(x)\,(d - d_k)$.
    Least squares (T3) then gives one step:

    $$d_{k+1} = d_k + \frac{\sum_x I_0'(x)\,\big(I_0(x) - I_1(x + d_k)\big)}{\sum_x I_0'(x)^2}.$$

    How far does this reach? A sine $I_0 = \sin(\omega x)$ answers it exactly.
    Over whole periods the step becomes $d_k + \sin(\omega(d - d_k))/\omega$.
    The second plot shows a random row instead, with a pyramid of $L$ half-size levels above it.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    step = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"d_{k+1} &= d_k + \frac{\sin\big(\omega\,(\note{dd}{\tangle{d}} - d_k)\big)}{\omega} \\"
                r"\omega &= 2\pi / \note{ll}{\tangle{lam}},\quad L = \note{lv}{\tangle{levels}}"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 4.0, "min_value": 0.5, "max_value": 24.0, "step": 0.5, "digits": 1, "color": DATA},
                "lam": {"value": 20.0, "min_value": 6.0, "max_value": 60.0, "step": 1.0, "digits": 0, "color": MODEL},
                "levels": {"value": 3, "min_value": 0, "max_value": 3, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "dd": "true shift of the row, px",
                "ll": "wavelength of the sine, px",
                "lv": "pyramid levels above the image",
            },
            theme="light",
        )
    )
    return (step,)


@app.cell(hide_code=True)
def _():
    # The reach curves of the random row do not depend on the widget: compute them once.
    reach = {lv: capture_curve(lv) for lv in range(4)}
    return (reach,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, reach, step):
    _v = step.values
    iterates = sine_iterates(_v["d"], _v["lam"], 8)
    final = float(sine_iterates(_v["d"], _v["lam"], 60)[-1])
    _rows = [{"k": k, "d": float(x)} for k, x in enumerate(iterates)]
    iter_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "iteration k" },
            y: { grid: true, label: "estimate d_k (px)" },
            marks: [
                Plot.ruleY([truth], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.ruleY([truth - lam], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "k", y: "d", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(rows, { x: "k", y: "d", fill: "#246bce", r: 3 }),
            ],
        })
        """,
        variables={"rows": _rows, "truth": _v["d"], "lam": _v["lam"]},
        width=300,
        height=260,
    )
    _sh, _one = reach[0]
    _, _many = reach[int(_v["levels"])]
    _curve = [{"shift": float(s), "share": float(a), "tracker": "one level"} for s, a in zip(_sh, _one)]
    _curve += [{"shift": float(s), "share": float(a), "tracker": f"L = {int(_v['levels'])}"} for s, a in zip(_sh, _many)]
    reach_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: names, range: ["#888888", "#246bce"] },
            x: { label: "true shift of the random row (px)" },
            y: { domain: [0, 1.05], grid: true, label: "share tracked within 0.1 px" },
            marks: [
                Plot.ruleX([shift], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.line(rows, { x: "shift", y: "share", stroke: "tracker", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _curve, "shift": _v["d"], "names": ["one level", f"L = {int(_v['levels'])}"]},
        width=330,
        height=260,
    )
    _half = _v["lam"] / 2.0
    mo.vstack(
        [
            step,
            mo.hstack([iter_plot, reach_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the estimates $d_k$ on the sine (blue), the true shift (teal), and $d - \lambda$ (dashed).
                The first step lands at ${iterates[1]:.2f}$ px; after many steps the estimate is ${final:.2f}$ px.
                The reach on the sine is $\lambda/2 = {_half:.1f}$ px.
                Right: a random row with a blur of 2 px, 12 windows of 21 px, one level against $L$ levels.
                """
            ),
        ],
        gap=0.6,
    )
    return final, iterates


@app.cell(hide_code=True)
def _(final, iterates, mo, step):
    _v = step.values
    _ok = abs(final - _v["d"]) < 1e-3
    mo.md(rf"""
    **Analogy.** You slide a transparency over a striped wall. Near the right place, the stripes pull it home.
    Too far away, the stripes of the next period pull it to the wrong place.

    **Do.** Predict first, then drag to check:

    1. Keep $\lambda = 20$ and drag $d$ from 4 to 14. Where does the blue line end?
    2. Make $\lambda$ larger than $2d$. Does the estimate reach the truth again?
    3. Set $L$ to 0, then to 3. How far does the right plot reach in each case?

    **Observe.** Now the first step gives ${iterates[1]:.2f}$ px for a true shift of ${_v["d"]:.1f}$ px.
    The iterations {"reach the true shift" if _ok else "lock onto a wrong copy of the pattern"}.
    Each pyramid level halves the shift in pixels. With $L$ levels the reach grows ${capture_factor(int(_v["levels"]))}$ times.
    The twin_vo tracker uses 3 levels above the image and a window of 21 px (`feature_tracker.cpp`, lines 15 and 16).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_step = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_step])
    return (check_step,)


@app.cell(hide_code=True)
def _(check_step, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_step.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Two dimensions: the 2 x 2 matrix and the aperture problem

    An image moves in $x$ and in $y$. Each pixel gives one equation $I_x u + I_y v = I_0 - I_1$ for two unknowns.
    One pixel alone cannot fix both, so Lucas and Kanade take all pixels of a window together.
    Least squares (T3) gives $G\,(u, v)^\top = \sum \nabla I\,(I_0 - I_1)$ with $G = \sum \nabla I\, \nabla I^\top$.
    When can we solve it? A corner made of two straight edges answers this exactly.
    Each edge adds $g\, n\, n^\top$ along its normal $n$, with $g = W c^2 / (2\sqrt{\pi}\, w)$.
    Pixel noise $\sigma$ then gives the flow the covariance $\sigma^2 G^{-1}$.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    corner = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"g &= \frac{21 \cdot \note{cc}{\tangle{c}}^2}{2\sqrt{\pi} \cdot 1\ \text{px}},\quad "
                r"\angle(n_1, n_2) = \note{aa}{\tangle{alpha}}^\circ \\"
                r"G &= g\,(n_1 n_1^\top + n_2 n_2^\top),\quad \sigma = \note{ss}{\tangle{sigma}}"
                r"\end{aligned}"
            ),
            parameters={
                "alpha": {"value": 30.0, "min_value": 2.0, "max_value": 90.0, "step": 1.0, "digits": 0, "color": STATE},
                "c": {"value": 20.0, "min_value": 5.0, "max_value": 100.0, "step": 1.0, "digits": 0, "color": STATE},
                "sigma": {"value": 4.0, "min_value": 0.5, "max_value": 20.0, "step": 0.5, "digits": 1,
                          "color": UNCERTAINTY},
            },
            notes={
                "aa": "angle between the two edge normals",
                "cc": "contrast of each edge, gray levels",
                "ss": "pixel noise, gray levels",
            },
            theme="light",
        )
    )
    return (corner,)


@app.cell(hide_code=True)
def _(ObservablePlot, corner, mo):
    _v = corner.values
    g = edge_energy(_v["c"], 1.0, 21.0)
    lo, hi = corner_eigs(_v["alpha"], g)
    pts, axes = flow_ellipse(_v["alpha"], g, _v["sigma"])
    _lim = float(1.15 * axes.max())
    _a = math.radians(_v["alpha"])
    _edges = [
        {"x": -_lim * 0.9, "y": 0.0, "e": "edge 1"}, {"x": _lim * 0.9, "y": 0.0, "e": "edge 1"},
        {"x": -_lim * 0.9 * math.cos(_a), "y": -_lim * 0.9 * math.sin(_a), "e": "edge 2"},
        {"x": _lim * 0.9 * math.cos(_a), "y": _lim * 0.9 * math.sin(_a), "e": "edge 2"},
    ]
    ellipse_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-lim, lim], label: "flow error along x (px)" },
            y: { domain: [-lim, lim], label: "flow error along y (px)" },
            marks: [
                Plot.line(normals, { x: "x", y: "y", z: "e", stroke: "#6f5cbd", strokeDasharray: "4,4" }),
                Plot.line(ell, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", fill: "#222222" }),
            ],
        })
        """,
        variables={"ell": [{"x": float(a), "y": float(b)} for a, b in pts], "normals": _edges, "lim": _lim},
        width=360,
        height=360,
    )
    mo.vstack(
        [
            corner,
            ellipse_plot,
            mo.md(
                rf"""
                Orange: the 1-sigma ellipse of the flow error. Dashed purple: the two edge normals.
                $g = {g:.0f}$, eigenvalues ${lo:.0f}$ and ${hi:.0f}$.
                The half-axes are ${axes[1]:.3f}$ px and ${axes[0]:.3f}$ px.
                """
            ),
        ],
        gap=0.6,
    )
    return axes, hi, lo


@app.cell(hide_code=True)
def _(axes, corner, hi, lo, mo):
    _v = corner.values
    mo.md(rf"""
    **Analogy.** Look at a moving fence through a slot. You see the boards slide across, never along themselves.
    A corner shows two directions at once, so it gives the full motion.

    **Do.** Predict first, then drag to check:

    1. Drag the angle down to 2 degrees. Which way does the ellipse stretch?
    2. Double the contrast. By what factor do the half-axes shrink?
    3. At 90 degrees, are the two eigenvalues equal?

    **Observe.** The smaller eigenvalue is ${lo:.0f}$, the larger one ${hi:.0f}$; their ratio is ${hi / max(lo, 1e-9):.1f}$.
    The long half-axis is ${axes.max():.3f}$ px at an angle of ${_v["alpha"]:.0f}$ degrees.
    A tracker wants corners with a large smaller eigenvalue. Shi and Tomasi rank corners by it, as our `frontend.detect` does.
    The twin_vo tracker detects with FAST, threshold 20 (`feature_tracker.cpp`, lines 11 and 32).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_corner = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_corner])
    return (check_corner,)


@app.cell(hide_code=True)
def _(check_corner, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_corner.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The round trip: track forward, then back

    Some tracks jump to a similar corner, or onto an object that hides the old one. The fit still returns a shift.
    How can the tracker notice? Track the new point back into the old image and compare.
    A good track returns near its start. Each pass adds an independent error with per-axis spread $s$.
    Variances add (T4), so the return error has the per-axis variance $2 s^2$.
    Its length then follows a Rayleigh law, and a threshold $t$ rejects a good track with this probability:

    $$P(\text{reject a good track}) = \exp\big(-t^2 / (4 s^2)\big).$$
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    trip = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"P = \exp\!\Big(-\frac{\note{tt}{\tangle{t}}^2}{4 \cdot \note{ss}{\tangle{s}}^2}\Big)"
            ),
            parameters={
                "t": {"value": 1.0, "min_value": 0.1, "max_value": 3.0, "step": 0.05, "digits": 2, "color": DATA},
                "s": {"value": 0.3, "min_value": 0.02, "max_value": 1.0, "step": 0.01, "digits": 2,
                      "color": UNCERTAINTY},
            },
            notes={"tt": "round-trip threshold, px", "ss": "per-axis error of one pass, px"},
            theme="light",
        )
    )
    return (trip,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, trip):
    _v = trip.values
    p_reject = reject_good(_v["s"], _v["t"])
    _rmax = max(3.0 * _v["t"], 5.0 * _v["s"] * math.sqrt(2.0))
    _r = np.linspace(0.0, _rmax, 241)
    _rows = [{"r": float(a), "p": float(b), "side": "kept" if a <= _v["t"] else "rejected"}
             for a, b in zip(_r, rayleigh_pdf(_r, _v["s"]))]
    trip_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["kept", "rejected"], range: ["#147a68", "#b45b1b"] },
            x: { label: "round-trip error of a good track (px)" },
            y: { grid: true, label: "density" },
            marks: [
                Plot.areaY(rows, { x: "r", y: "p", fill: "side", fillOpacity: 0.35 }),
                Plot.line(rows, { x: "r", y: "p", stroke: "#222222" }),
                Plot.ruleX([t], { stroke: "#147a68", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "t": _v["t"]},
        width=620,
        height=260,
    )
    mo.vstack(
        [
            trip,
            trip_plot,
            mo.md(
                rf"""
                The round-trip error of good tracks (black), kept in teal and rejected in orange.
                The threshold is ${_v["t"]:.2f}$ px; it rejects ${100 * p_reject:.2f}$ % of the good tracks.
                """
            ),
        ],
        gap=0.6,
    )
    return (p_reject,)


@app.cell(hide_code=True)
def _(mo, p_reject, trip):
    _v = trip.values
    _lab = course_lab03()
    mo.md(rf"""
    **Analogy.** You walk to a shop and back with your eyes closed. A small error brings you near your door.
    A wrong turn on the way leaves you in another street.

    **Do.** Predict first, then drag to check:

    1. Halve $s$ at $t = 1$ px. How much does the reject share fall?
    2. Find the $s$ at which a 1 px threshold rejects about half of the good tracks.

    **Observe.** At $s = {_v["s"]:.2f}$ px and $t = {_v["t"]:.2f}$ px, ${100 * p_reject:.2f}$ % of the good tracks fail.
    The twin_vo tracker keeps a track only if it returns within 1 px (`feature_tracker.cpp`, lines 12 and 51).
    Its stereo matcher uses the same check from left to right and back.
    Lab 3 of the Stereo_VO course counts {_lab["round_trip_bad"]} of {_lab["tracks"]} KITTI tracks that fail this check.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_trip = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_trip])
    return (check_trip,)


@app.cell(hide_code=True)
def _(check_trip, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_trip.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: one step on a sine": mo.md(r"""
            Why a sine? It is the simplest pattern that repeats, so it shows how far the linear model reaches.
            Take $I_0 = \sin(\omega x)$ and $I_1(x) = \sin(\omega(x - d))$, and sum over whole periods.
            The step (section 1) needs $\sum I_0'\,(I_0 - I_1(x + d_k))$ and $\sum I_0'^2$.
            Write $\delta = d - d_k$. Then $I_1(x + d_k) = \sin(\omega x)\cos(\omega\delta) - \cos(\omega x)\sin(\omega\delta)$.
            Why sum over whole periods? There $\sum \sin\cos = 0$ and $\sum \cos^2 = \sum \sin^2$.
            Only one term survives: $\omega \sin(\omega\delta) \sum \cos^2$, divided by $\omega^2 \sum \cos^2$.
            So the step is $\sin(\omega\delta)/\omega$. The test `test_sine_step_matches_the_numeric_step` checks it.
            Why half a wavelength? The step points towards $d$ while $\omega\lvert\delta\rvert < \pi$.
            Beyond that the sine changes sign, and the steps run to $d - \lambda$ (`test_sine_reach_is_half_a_wavelength`).
            """),
            "Derivation: the eigenvalues of a corner": mo.md(r"""
            Why split $G$ by edges? Along one straight edge every gradient points along its normal $n$.
            So one edge adds $g\, n n^\top$ with $g = \sum \lvert \nabla I \rvert^2$.
            For the profile $c\,\Phi(x/w)$ the sum across the edge is $c^2/(2\sqrt{\pi}\,w)$ for each pixel along it.
            Two edges give $G = g(n_1 n_1^\top + n_2 n_2^\top)$.
            Why look at $n_1 + n_2$ and $n_1 - n_2$? They are orthogonal (T5), and $G$ only stretches them.
            Their stretch factors are $g(1 + \cos\alpha)$ and $g(1 - \cos\alpha)$.
            The tests `test_corner_eigenvalues_against_numpy` and `test_edge_energy_is_a_grid_integral` check both steps.
            """),
            "Derivation: the covariance of the flow": mo.md(r"""
            Why $\sigma^2 G^{-1}$? The flow is $G^{-1} \sum \nabla I\, e$, a linear map of the noise $e$.
            Noise with variance $\sigma^2$ in each pixel gives $\sigma^2 G^{-1} (\sum \nabla I \nabla I^\top) G^{-1} = \sigma^2 G^{-1}$.
            The half-axes of the ellipse are $\sigma / \sqrt{\lambda}$ along the eigenvectors of $G$.
            The test `test_flow_covariance_monte_carlo` checks this with 20,000 noisy fits.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A feature sits on a long white line on a gray floor. The drone flies along the line.
            Why does the tracker lose this feature, and what would you track instead? Answer aloud first.
            """),
            mo.accordion({"Answer": mo.md(r"""
            On a straight line all gradients are parallel, so $G$ has a near-zero eigenvalue (section 2).
            The motion along the line is unknown, and the error ellipse is long in that direction.
            Track corners where the smaller eigenvalue is large, for example where two lines cross.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the corner derivation.
            Then read Lucas and Kanade (1981), Shi and Tomasi (1994), and Bouguet's note on the pyramidal tracker (2001).
            Module 3 of the [Stereo_VO course](https://tim-hw.github.io/Stereo_VO/) builds the same step in C++.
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
