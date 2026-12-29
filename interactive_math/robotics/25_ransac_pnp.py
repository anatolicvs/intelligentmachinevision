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
def uncapped_iterations(w, s, p):
    """Samples k so that at least one sample of s matches is all-inlier with probability p: log(1-p) / log(1-w^s)."""
    return math.log(1.0 - p) / math.log(1.0 - w**s)


@app.function
def ransac_iterations(w, s, p, cap):
    """The sample count of cv::RANSACUpdateNumIters (OpenCV 4.12.0 calib3d/src/ptsetreg.cpp:55-75):
    log(1-p) / log(1-w^s), rounded to the nearest integer, at most `cap`; 0 when every match is an inlier."""
    num = math.log(max(1.0 - p, 1e-308))
    clean_miss = 1.0 - w**s
    if clean_miss < 1e-308:
        return 0
    denom = math.log(clean_miss)
    if denom >= 0.0 or -num >= cap * (-denom):
        return int(cap)
    return int(round(num / denom))


@app.function
def cap_confidence(w, s, k):
    """Probability that k samples of s matches contain at least one all-inlier sample: 1 - (1 - w^s)^k."""
    return 1.0 - (1.0 - w**s) ** k


@app.function
def clean_sample_rate(w, s, k, trials, seed):
    """Monte Carlo: share of RANSAC runs of k samples with at least one sample of s inliers. Seeded."""
    rng = np.random.default_rng(seed)
    good = rng.random((trials, k, s)) < w
    return float(good.all(axis=2).any(axis=1).mean())


@app.function
def reject_true(t, sigma):
    """Share of true matches with pixel noise N(0, sigma^2) on each axis whose error exceeds t: exp(-t^2 / 2 sigma^2)."""
    return math.exp(-t * t / (2.0 * sigma * sigma))


@app.function
def pass_wrong(t, spread):
    """Share of wrong matches that land within t of the prediction, when they fall uniformly in a disk of radius spread."""
    return min(1.0, (t / spread) ** 2)


@app.function
def wrong_decisions(t, sigma, spread, w, n=100):
    """Expected wrong decisions among n matches: true matches rejected plus wrong matches accepted."""
    return n * (w * reject_true(t, sigma) + (1.0 - w) * pass_wrong(t, spread))


@app.function
def best_threshold(sigma, spread, w):
    """The t that minimizes wrong_decisions, from d/dt = 0: exp(-t^2 / 2 sigma^2) = 2 sigma^2 (1 - w) / (w R^2).

    Returns None when the right side is 1 or more: then no t inside the disk lowers the count below t = 0.
    """
    ratio = 2.0 * sigma * sigma * (1.0 - w) / (w * spread * spread)
    if ratio >= 1.0:
        return None
    t = sigma * math.sqrt(-2.0 * math.log(ratio))
    return t if t < spread else None


@app.function
def kabsch(P, Q):
    """Rotation R and shift t that minimize sum |R p + t - q|^2 (SVD with the reflection guard, as notebook 12)."""
    mp, mq = P.mean(axis=0), Q.mean(axis=0)
    W = (Q - mq).T @ (P - mp)
    U, _, Vt = np.linalg.svd(W)
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
    R = U @ D @ Vt
    return R, mq - R @ mp


@app.function
def rotation_about_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])


@app.function
def project(points, f=240.0, c=(319.5, 239.5)):
    """Pinhole pixels (u, v) of points (X, Y, Z) in a camera frame: u = f X / Z + cx, v = f Y / Z + cy."""
    return np.column_stack([f * points[:, 0] / points[:, 2] + c[0], f * points[:, 1] / points[:, 2] + c[1]])


@app.function
def scale_experiment(scale, step_m=0.5, turn_deg=4.0, seed=4):
    """One frame step of a stereo VO whose baseline (and so every stereo depth) is `scale` times the true one.

    Seeded scene of 200 points 1 to 8 m ahead. The previous and the current camera points are both scaled.
    Returns the fitted step length, the rotation error (deg) and the change of the pixels (px), against scale 1.
    """
    rng = np.random.default_rng(seed)
    P = np.column_stack([rng.uniform(-3, 3, 200), rng.uniform(-1.5, 1.5, 200), rng.uniform(1, 8, 200)])
    R = rotation_about_y(turn_deg)
    t = np.array([0.1 * step_m, 0.0, -step_m])          # previous-camera points into the current camera
    Q = P @ R.T + t
    R_fit, t_fit = kabsch(scale * P, scale * Q)
    pixels_true = project(Q)
    pixels_fit = project((scale * P) @ R_fit.T + t_fit)
    E = R_fit.T @ R
    skew = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    angle = math.degrees(math.atan2(0.5 * float(np.linalg.norm(skew)), 0.5 * (float(np.trace(E)) - 1.0)))
    return {"step_true": float(np.linalg.norm(t)), "step_fit": float(np.linalg.norm(t_fit)),
            "rot_err_deg": angle, "pixel_change": float(np.abs(pixels_fit - pixels_true).max())}


@app.function
def latex_sci(x):
    """A small number as LaTeX: 1.2 x 10^-6; exactly 0 as 0."""
    if x == 0.0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    return f"{x / 10.0**e:.1f} \\times 10^{{{e}}}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How many RANSAC samples give confidence p, with inlier ratio w and samples of s matches?",
         "k = log(1 - p) / log(1 - $w^{s}$): each sample is clean with probability $w^{s}$."),
        ("Why does a minimal solver with fewer points need fewer RANSAC samples?",
         "The clean-sample probability $w^{s}$ falls fast with s. At w = 0.5 a 3-point sample is clean 8 times as "
         "often as a 6-point sample."),
        ("twin_vo caps OpenCV's solvePnPRansac at 100 iterations, with 5-point samples. What does the cap mean at half outliers?",
         "The real confidence is 1 - (1 - $0.5^{5}$)${}^{100}$, about 0.96, not the 0.999 that twin_vo asks for."),
        ("A true match has pixel noise sigma on each axis. What share does a threshold t reject?",
         "exp(-$t^{2}$ / (2 $\\sigma^{2}$)): the squared error over $\\sigma^{2}$ is chi-square with 2 degrees of freedom."),
        ("Wrong matches spread over a disk of radius R. What share passes a threshold t?",
         "(t / R)${}^{2}$: the share of the disk area inside the circle of radius t."),
        ("Why is a stereo VO step in metres while a single camera step has no scale?",
         "Scaling a scene and the motion by one factor leaves every pixel the same. Stereo depth z = f b / d fixes "
         "the factor with the baseline b."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Independent events: multiply the chances",
         "The probability that several independent events all happen is the product of their probabilities."),
        ("T2", "Chi-square with 2 degrees",
         "For a 2-D error with independent N(0, $\\sigma^{2}$) parts, the squared length over $\\sigma^{2}$ exceeds c "
         "with probability exp(-c/2)."),
        ("T3", "Pinhole divides by depth",
         "A pinhole camera maps the point (X, Y, Z) to the pixel (f X / Z + cx, f Y / Z + cy)."),
        ("T4", "SVD gives the best rigid fit",
         "The SVD of the cross-covariance of two matched point sets gives the rotation and shift with the "
         "least squared error (notebook 12)."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("K", "Sample count from the clean chance", ["T1"]),
        ("C", "The cap sets the real confidence", ["K"]),
        ("R", "Threshold trades two kinds of errors", ["T2"]),
        ("M", "Pixels alone hide the scale", ["T3"]),
        ("S", "Stereo points fix the metres", ["M", "T4"]),
        ("G", "Robust motion in metres", ["C", "R", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "You know two matched 3-D point sets. Which computation gives the best rotation between them in one step?",
         "The SVD of their cross-covariance matrix",
         ["The inverse of their cross-covariance matrix", "The difference of their two mean points",
          "Gauss-Newton steps that start at the identity"],
         "Kabsch: the SVD of W = sum q $p^{\\top}$ gives R = U $V^{\\top}$, with a sign guard against a mirror. "
         "The means give only the shift. If this was new, read [ICP and Procrustes](12_icp_procrustes.py), section 2."),
        ("footing", "A pinhole camera with f = 240 px sees a point 4 m deep and 1 m to the side. "
                    "How far from the image centre is its column?",
         "60 px", ["960 px", "15 px", "240 px"],
         "u = f X / Z = 240 x 1 / 4 = 60 px. The answer 960 px multiplies by the depth instead of dividing. "
         "If this was new, read [focal length from motion](22_focal_from_motion.py), section 1."),
        ("footing", "Each of 3 independent draws is good with probability 0.5. How likely are all 3 good?",
         "0.125", ["0.5", "0.25", "0.167"],
         "Independent events multiply: $0.5^{3}$ = 0.125. The answer 0.5 forgets the other two draws. "
         "If this was new, read [sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        (1, "Half the matches are wrong. How many 3-point samples give 99.9 % confidence?",
         "52", ["8", "10", "100"],
         "log(0.001) / log(1 - $0.5^{3}$) = 51.7. The answer 8 is the mean wait for the first clean sample, 1 / 0.125; "
         "10 forgets the power s."),
        (1, "OpenCV draws 5-point samples, and twin_vo stops it at 100. Half the matches are wrong. What confidence does it reach?",
         "about 96 %", ["99.9 %", "above 99.99 %"],
         "1 - (1 - $0.5^{5}$)${}^{100}$ = 0.958. Asking for 0.999 does not lift the cap; above 99.99 % holds for 3-point samples."),
        (2, "The pixel noise is 0.5 px on each axis and the threshold is 1 px. What share of true matches does RANSAC reject?",
         "about 14 %", ["about 5 %", "0 %"],
         "exp(-1 / (2 x 0.25)) = exp(-2) = 0.135. The 5 % of a 2-sigma rule holds for one axis, not for a 2-D error."),
        (2, "You double the spread R of the wrong matches. What happens to the share that passes the threshold?",
         "It falls to a quarter", ["It falls to a half", "It stays the same", "It doubles"],
         "The share is (t / R)${}^{2}$: an area ratio. Double R and the disk area grows 4 times."),
        (3, "The calibration says the baseline is 2 % longer than it is. What does the VO report for a 10 m flight?",
         "10.2 m", ["10 m", "9.8 m", "10.4 m"],
         "Every stereo depth z = f b / d grows by 2 %, and the fitted steps grow with them. The answer 10 m "
         "assumes that PnP corrects the scale."),
        (3, "One camera sees only pixels, in two frames. Which part of the motion can it not find?",
         "The length of the translation", ["The rotation", "The direction of the translation"],
         "Scale the scene and the step by one factor: every pixel stays (T3). Rotation and direction survive."),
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
def test_fischler_bolles_example():
    # Fischler and Bolles (1981), section II.B: w = 0.5, n = 4, z = 0.9 gives log(0.1) / log(15/16) = 35.7 samples.
    # Deterministic: false-failure probability 0.
    assert abs(uncapped_iterations(0.5, 4, 0.9) - 35.68) < 0.01
    assert ransac_iterations(0.5, 4, 0.9, 1000) == 36


@app.function
def test_sample_count_reaches_the_confidence():
    # 20,000 seeded RANSAC runs of k samples at w = 0.6, s = 3, p = 0.99. The Monte Carlo share has a standard error of
    # sqrt(0.01 x 0.99 / 20,000) = 0.0007; a tolerance of 0.004 (5.7 errors) fails a correct helper with p < 1e-7.
    k = ransac_iterations(0.6, 3, 0.99, 1000)
    exact = cap_confidence(0.6, 3, k)
    assert abs(clean_sample_rate(0.6, 3, k, 20_000, seed=1) - exact) < 0.004
    assert abs(exact - 0.99) < 0.002       # rounding k to an integer moves the confidence only a little


@app.function
def test_cap_of_opencv():
    # The cap of twin_vo (100) with OpenCV's 5-point EPnP samples at half outliers: 217.6 samples would be needed.
    # Monte Carlo of 20,000 runs: standard error sqrt(0.958 x 0.042 / 20,000) = 0.0014; tolerance 0.008 (5.6 errors).
    assert abs(uncapped_iterations(0.5, 5, 0.999) - 217.6) < 0.1
    assert ransac_iterations(0.5, 5, 0.999, 100) == 100
    assert abs(clean_sample_rate(0.5, 5, 100, 20_000, seed=2) - cap_confidence(0.5, 5, 100)) < 0.008


@app.function
def test_rejection_matches_a_monte_carlo_and_the_rayleigh_integral():
    # Seeded 2-D Gaussian errors: 400,000 draws estimate a share near 0.135 with a standard error of 0.0005;
    # a tolerance of 0.003 is 6 errors (false failure below 1e-8). The Rayleigh density integrated on a fine grid
    # is an independent closed-form check (trapezoid error far below 1e-6).
    rng = np.random.default_rng(3)
    sigma, t = 0.5, 1.0
    e = rng.normal(0.0, sigma, (400_000, 2))
    assert abs(float(np.mean(np.hypot(e[:, 0], e[:, 1]) > t)) - reject_true(t, sigma)) < 0.003
    r = np.linspace(t, 20 * sigma, 200_001)
    tail = np.trapezoid(r / sigma**2 * np.exp(-r * r / (2 * sigma**2)), r)
    assert abs(tail - reject_true(t, sigma)) < 1e-6


@app.function
def test_wrong_match_share_is_an_area_ratio():
    # 400,000 seeded points uniform in a disk of radius 20 px; the share within 2 px is 0.01 with a standard error
    # of 0.00016; a tolerance of 0.001 (6 errors) fails a correct helper with p < 1e-8.
    rng = np.random.default_rng(5)
    radius = 20.0 * np.sqrt(rng.random(400_000))
    assert abs(float(np.mean(radius <= 2.0)) - pass_wrong(2.0, 20.0)) < 0.001


@app.function
def test_best_threshold_matches_a_grid_search():
    # A grid of 200,001 thresholds finds the minimum of the expected wrong decisions within 1e-4 px of the closed form.
    for sigma, spread, w in [(0.5, 20.0, 0.7), (1.0, 40.0, 0.5), (0.3, 10.0, 0.9)]:
        grid = np.linspace(0.0, spread, 200_001)
        counts = [wrong_decisions(t, sigma, spread, w) for t in grid[::10]]
        coarse = grid[::10][int(np.argmin(counts))]
        fine = np.linspace(max(coarse - 0.01, 0), coarse + 0.01, 20_001)
        best = fine[int(np.argmin([wrong_decisions(t, sigma, spread, w) for t in fine]))]
        assert abs(best - best_threshold(sigma, spread, w)) < 1e-4


@app.function
def test_scaled_points_scale_only_the_translation():
    # Exact data: the Kabsch fit of points scaled by s returns the same rotation and s times the step,
    # and the pixels stay the same to round-off (T3). Deterministic: false-failure probability 0.
    base = scale_experiment(1.0)
    for s in (0.5, 0.98, 1.02, 3.0):
        out = scale_experiment(s)
        assert abs(out["step_fit"] - s * base["step_true"]) < 1e-9
        assert out["rot_err_deg"] < 1e-9 and out["pixel_change"] < 1e-8


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Deterministic: false-failure probability 0.
    assert abs(0.5**3 - 0.125) < 1e-12 and abs(240.0 * 1.0 / 4.0 - 60.0) < 1e-12
    assert ransac_iterations(0.5, 3, 0.999, 1000) == 52 and round(1 / 0.5**3) == 8
    assert round(math.log(0.001) / math.log(0.5)) == 10
    assert round(100 * cap_confidence(0.5, 5, 100)) == 96 and cap_confidence(0.5, 3, 100) > 0.9999
    assert round(100 * reject_true(1.0, 0.5)) == 14
    assert abs(pass_wrong(2.0, 40.0) / pass_wrong(2.0, 20.0) - 0.25) < 1e-12
    assert abs(scale_experiment(1.02)["step_fit"] / scale_experiment(1.0)["step_fit"] * 10.0 - 10.2) < 1e-9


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Motion from stereo points: RANSAC and the inlier threshold

    A drone carries two cameras 7.5 cm apart. Its stereo VO knows the 3-D points of frame $k-1$ in metres.
    It also knows where each point appears in the left image of frame $k$.
    A few of these matches are wrong. The VO must still find the motion between the frames, in metres.
    This notebook opens the three choices behind that step: how many samples, which threshold, and where the metres come from.

    | Where this idea lives in the repository | File |
    |---|---|
    | Stereo VO lesson: twin_vo next to cuVSLAM | [`integrations/stereo_vo/README.md`](../../integrations/stereo_vo/README.md) |
    | Our RANSAC and refinement in NumPy | [`integrations/stereo_vo/numpy_vo/pnp.py`](../../integrations/stereo_vo/numpy_vo/pnp.py) |
    | The drone flights and the cuVSLAM scores | [`integrations/cuvslam/README.md`](../../integrations/cuvslam/README.md) |
    | Best rigid fit with the SVD | [`robotics/12_icp_procrustes.py`](12_icp_procrustes.py) |

    The motion step of twin_vo is
    [`pnp_motion.cpp`](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/motion/pnp_motion.cpp#L18-L50)
    (MIT). It calls OpenCV's
    [`solvePnPRansac`](https://github.com/opencv/opencv/blob/4.12.0/modules/calib3d/src/solvepnp.cpp#L255-L267).
    Notation: $w$ is the share of true matches (the inlier ratio). $s$ is the number of matches in one sample.
    $p$ is the confidence: the wanted chance of at least one clean sample.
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
    ## 1. How many samples: the clean-sample chance

    Least squares over all matches lets each wrong match pull the motion away. How could you avoid the wrong ones
    without knowing them? Draw a few matches at random and fit the motion to them alone.
    A sample of only true matches gives a good motion, and many other matches agree with it.
    Each draw is true with chance $w$, so a sample of $s$ draws is clean with chance $w^s$ (T1).
    After $k$ samples, the chance of no clean sample is $(1-w^s)^k$. Set it to $1-p$ and solve for $k$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    samples = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"k &= \frac{\log(1 - \note{pp}{\tangle{p}})}{\log(1 - \note{ww}{\tangle{w}}^{\,s})} \\"
                r"s &= \note{ss}{\tangle{s}},\quad k \le \note{cc}{\tangle{cap}}"
                r"\end{aligned}"
            ),
            parameters={
                "p": {"value": 0.999, "min_value": 0.5, "max_value": 0.9999, "step": 0.0001, "digits": 4, "color": WEIGHT},
                "w": {"value": 0.5, "min_value": 0.15, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "s": {"value": 5, "min_value": 3, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
                "cap": {"value": 100, "min_value": 10, "max_value": 2000, "step": 10, "digits": 0, "color": MODEL},
            },
            notes={
                "pp": "wanted chance of one clean sample",
                "ww": "share of true matches",
                "ss": "matches in one sample",
                "cc": "most samples RANSAC may draw",
            },
            theme="light",
        )
    )
    return (samples,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, samples):
    _v = samples.values
    _p, _w, _s, _cap = _v["p"], _v["w"], int(_v["s"]), int(_v["cap"])
    k_free = uncapped_iterations(_w, _s, _p)
    k_used = ransac_iterations(_w, _s, _p, _cap)
    reached = cap_confidence(_w, _s, k_used)
    _rows = []
    for _ss in sorted({3, 5, _s}):
        for _x in np.linspace(0.15, 0.99, 85):
            _rows.append({"w": float(_x), "k": float(max(1.0, uncapped_iterations(float(_x), _ss, _p))), "s": f"s = {_ss}"})
    sample_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { type: "log", grid: true, label: "samples k (log scale)" },
            x: { label: "share of true matches w" },
            color: { legend: true },
            marks: [
                Plot.ruleY([cap], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "w", y: "k", stroke: "s", strokeWidth: 2 }),
                Plot.dot([now], { x: "w", y: "k", fill: "#a23b78", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "cap": _cap, "now": {"w": _w, "k": max(1.0, float(k_free))}},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            samples,
            sample_plot,
            mo.md(
                rf"""
                Without a cap, RANSAC needs $k = {k_free:.1f}$ samples of {_s} matches.
                With the cap it draws {k_used}, and the chance of a clean sample is ${reached:.4f}$.
                Each curve is one sample size; the dashed line is the cap; the dot is your setting.
                """
            ),
        ],
        gap=0.6,
    )
    return k_free, k_used, reached


@app.cell(hide_code=True)
def _(k_free, k_used, mo, reached, samples):
    _v = samples.values
    _w, _p = _v["w"], _v["p"]
    mo.md(rf"""
    **Analogy.** You fish for a good handful of matches. Small handfuls come up clean far more often.

    **Do.** Predict first, then drag to check:

    1. Set $s = 3$, then $s = 5$, at $w = 0.5$. How much does $k$ grow?
    2. Keep $s = 5$, $w = 0.5$ and the cap at 100. Is the confidence 0.999?
    3. Raise $w$ to 0.9. How many samples does RANSAC still draw?

    **Observe.** Now $w^s = {_w ** int(_v["s"]):.4f}$, so one sample is clean about once in ${1 / _w ** int(_v["s"]):.0f}$ draws.
    You asked for ${_p:.4f}$ and get ${reached:.4f}$ from {k_used} samples. Without the cap: ${k_free:.1f}$.
    The VO twin_vo asks for 0.999 with a cap of 100 and 5-point samples.
    These are the EPnP samples of OpenCV for `SOLVEPNP_ITERATIVE`.
    Our NumPy VO draws 3-point samples, so the same cap reaches a higher confidence.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_samples = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_samples])
    return (check_samples,)


@app.cell(hide_code=True)
def _(check_samples, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_samples.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Which threshold: two kinds of wrong decisions

    Section 1 needs a way to count the matches that agree with a sample's motion. A match agrees when its
    reprojection error is at most $t$ pixels. Which $t$? A true match still has pixel noise $\sigma$ on each axis.
    Its squared error over $\sigma^2$ exceeds $t^2/\sigma^2$ with chance $e^{-t^2/2\sigma^2}$ (T2).
    A wrong match lands anywhere within $R$ pixels, so it passes with chance $(t/R)^2$: an area ratio.
    A small $t$ throws away true matches; a large $t$ lets wrong ones in.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    threshold = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"P_{\text{reject true}} &= e^{-t^2/2\sigma^2},\ \ t = \note{tt}{\tangle{t}},\ \sigma = \note{sg}{\tangle{sigma}} \\"
                r"P_{\text{pass wrong}} &= (t/R)^2,\ \ R = \note{rr}{\tangle{R}} \\"
                r"w &= \note{ww}{\tangle{w}}"
                r"\end{aligned}"
            ),
            parameters={
                "t": {"value": 2.0, "min_value": 0.1, "max_value": 8.0, "step": 0.1, "digits": 1, "color": MODEL},
                "sigma": {"value": 0.5, "min_value": 0.1, "max_value": 2.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "R": {"value": 20.0, "min_value": 8.0, "max_value": 80.0, "step": 1.0, "digits": 0, "color": UNCERTAINTY},
                "w": {"value": 0.7, "min_value": 0.2, "max_value": 0.98, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={
                "tt": "inlier threshold, px",
                "sg": "pixel noise of a true match",
                "rr": "spread of the wrong matches, px",
                "ww": "share of true matches",
            },
            theme="light",
        )
    )
    return (threshold,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, threshold):
    _v = threshold.values
    _t, _sg, _R, _w = _v["t"], _v["sigma"], _v["R"], _v["w"]
    _ts = np.linspace(0.0, 8.0, 161)
    _rows = []
    for _x in _ts:
        _rows.append({"t": float(_x), "p": reject_true(float(_x), _sg), "curve": "true match rejected"})
        _rows.append({"t": float(_x), "p": pass_wrong(float(_x), _R), "curve": "wrong match passes"})
    _cost = [{"t": float(_x), "n": wrong_decisions(float(_x), _sg, _R, _w)} for _x in _ts]
    t_best = best_threshold(_sg, _R, _w)
    prob_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { domain: [0, 1], grid: true, label: "share" },
            x: { label: "threshold t (px)" },
            color: { legend: true, domain: ["true match rejected", "wrong match passes"], range: ["#b45b1b", "#147a68"] },
            marks: [
                Plot.ruleX([t], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.line(rows, { x: "t", y: "p", stroke: "curve", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "t": _t},
        width=320,
        height=260,
    )
    cost_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { grid: true, label: "wrong decisions per 100 matches" },
            x: { label: "threshold t (px)" },
            marks: [
                Plot.ruleX([t], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.ruleX(best, { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.line(cost, { x: "t", y: "n", stroke: "#222222", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"cost": _cost, "t": _t, "best": [] if t_best is None else [t_best]},
        width=320,
        height=260,
    )
    _best_text = (f"The count is lowest at $t^* = {t_best:.2f}$ px (dashed)." if t_best is not None
                  else "Here no threshold inside the disk beats the count at $t = 0$.")
    mo.vstack(
        [
            threshold,
            mo.hstack([prob_plot, cost_plot], justify="start", gap=1),
            mo.md(
                rf"""
                At $t = {_t:.1f}$ px RANSAC rejects ${100 * reject_true(_t, _sg):.1f}$ % of the true matches
                and lets ${100 * pass_wrong(_t, _R):.2f}$ % of the wrong ones in.
                Out of 100 matches that makes ${wrong_decisions(_t, _sg, _R, _w):.2f}$ wrong decisions. {_best_text}
                Left: the two shares against $t$. Right: the expected wrong decisions. The purple line is your $t$.
                """
            ),
        ],
        gap=0.6,
    )
    return (t_best,)


@app.cell(hide_code=True)
def _(mo, t_best, threshold):
    _v = threshold.values
    _ratio = _v["t"] / _v["sigma"]
    _best = f"${t_best / _v['sigma']:.2f}\\,\\sigma$" if t_best is not None else "none inside the disk"
    mo.md(rf"""
    **Analogy.** A bouncer checks faces against a photo. Too strict, and real guests wait outside. Too loose, and strangers get in.

    **Do.** Predict first, then drag to check:

    1. Set $t = 2\sigma$. What share of true matches is lost?
    2. Double $R$. How does the share of wrong matches that pass change?
    3. Lower $w$ to 0.3. Does the best threshold move up or down?

    **Observe.** Your threshold is ${_ratio:.2f}\,\sigma$. The best one here is {_best}.
    The VO twin_vo uses $t = 2$ px with bundle adjustment and $0.5$ px without it
    ([`pnp_motion.cpp:9`](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/motion/pnp_motion.cpp#L9),
    [`kitti.yaml:38`](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/config/kitti.yaml#L38)).
    OpenCV compares the squared error with $t^2$
    ([`ptsetreg.cpp:93`](https://github.com/opencv/opencv/blob/4.12.0/modules/calib3d/src/ptsetreg.cpp#L93)).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_threshold = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_threshold])
    return (check_threshold,)


@app.cell(hide_code=True)
def _(check_threshold, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_threshold.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Where the metres come from

    Sections 1 and 2 find a motion that the true matches agree with. But in which unit is its translation?
    Pixels cannot tell: scale the scene and the step by one factor, and every ratio $X/Z$ stays (T3).
    The stereo points break this tie. Their depth $z = f\,b/d$ uses the baseline $b$ in metres.
    The best rigid fit of the points (T4) then carries those metres into the step.
    So an error in $b$ becomes the same relative error in every step.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    scale = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\hat b &= \note{kk}{\tangle{k}} \cdot b,\quad \hat z = \tangle{k} \cdot z \\"
                r"\text{flight} &= \note{ll}{\tangle{L}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 1.02, "min_value": 0.8, "max_value": 1.2, "step": 0.005, "digits": 3, "color": WEIGHT},
                "L": {"value": 10.0, "min_value": 1.0, "max_value": 100.0, "step": 1.0, "digits": 0, "color": STATE},
            },
            notes={
                "kk": "calibrated over true baseline",
                "ll": "true length of the flight",
            },
            theme="light",
        )
    )
    return (scale,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, scale):
    _k, _L = scale.values["k"], scale.values["L"]
    scaled = scale_experiment(_k)
    _base = scale_experiment(1.0)
    _ks = np.linspace(0.8, 1.2, 41)
    _rows = [{"k": float(_x), "step": scale_experiment(float(_x))["step_fit"]} for _x in _ks]
    scale_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { grid: true, label: "fitted step (m)" },
            x: { label: "calibrated / true baseline" },
            marks: [
                Plot.ruleY([truth], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "k", y: "step", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot([now], { x: "k", y: "step", fill: "#a23b78", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "truth": _base["step_true"], "now": {"k": _k, "step": scaled["step_fit"]}},
        width=620,
        height=260,
    )
    mo.vstack(
        [
            scale,
            scale_plot,
            mo.md(
                rf"""
                One frame step of a seeded scene: the true step is ${_base["step_true"]:.4f}$ m, the fitted step
                ${scaled["step_fit"]:.4f}$ m. The rotation error is ${latex_sci(scaled["rot_err_deg"])}$ degrees,
                and the pixels move by ${latex_sci(scaled["pixel_change"])}$ px. Over the flight the VO reports
                ${_k * _L:.2f}$ m for ${_L:.0f}$ m. The dashed line is the true step.
                """
            ),
        ],
        gap=0.6,
    )
    return (scaled,)


@app.cell(hide_code=True)
def _(mo, scale, scaled):
    _k = scale.values["k"]
    mo.md(rf"""
    **Analogy.** A map drawn with a wrong ruler has every road the right shape and every length off by one factor.

    **Do.** Predict first, then drag to check:

    1. Set the ratio to 1.05. What does the VO report for 100 m?
    2. Does the rotation error grow with the ratio?
    3. Do the pixels of the fitted motion change at all?

    **Observe.** The step grows by the factor ${scaled["step_fit"] / scale_experiment(1.0)["step_fit"]:.3f}$,
    the same as the baseline ratio ${_k:.3f}$. Rotation and pixels do not move.
    A RANSAC threshold in pixels therefore cannot catch a wrong baseline. Only a calibration or a known length can.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_scale = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_scale])
    return (check_scale,)


@app.cell(hide_code=True)
def _(check_scale, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_scale.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the sample count": mo.md(r"""
            Why a product? The draws of one sample are independent (T1).
            Each is a true match with chance $w$, so all $s$ are true with chance $w^s$.
            Why the complement? Success means at least one clean sample. Its opposite is "no clean sample in $k$ tries".
            That has chance $(1-w^s)^k$, again by T1. Ask for $(1-w^s)^k = 1 - p$ and take logarithms:
            $k = \log(1-p) / \log(1-w^s)$.
            OpenCV rounds $k$ to the nearest integer and keeps it at most the cap
            ([`ptsetreg.cpp:55-75`](https://github.com/opencv/opencv/blob/4.12.0/modules/calib3d/src/ptsetreg.cpp#L55-L75)).
            It also lowers $k$ each time a sample finds more inliers, since $w$ then grows.
            Fischler and Bolles (1981, section II.B) give the example $w = 0.5$, $s = 4$, $p = 0.9$: 35.7 samples.
            The tests `test_fischler_bolles_example` and `test_sample_count_reaches_the_confidence` check both steps.
            """),
            "Derivation: the best threshold": mo.md(r"""
            Why chi-square? A true match has errors $e_x, e_y \sim \mathcal N(0, \sigma^2)$, independent.
            By T2, $P(e_x^2 + e_y^2 > t^2) = e^{-t^2/2\sigma^2}$.
            Why an area? A wrong match falls uniformly in a disk of radius $R$.
            The circle of radius $t$ holds the share $\pi t^2 / \pi R^2 = (t/R)^2$.
            Why a sum? Among $n$ matches, $n w$ are true and $n(1-w)$ are wrong.
            The expected wrong decisions are $n\,[\,w\,e^{-t^2/2\sigma^2} + (1-w)\,t^2/R^2\,]$.
            Set the derivative in $t$ to zero and divide by $t$: $w\,e^{-t^2/2\sigma^2}/\sigma^2 = 2(1-w)/R^2$.
            So $t^* = \sigma\sqrt{-2\log\big(2\sigma^2(1-w)/(wR^2)\big)}$.
            The tests `test_rejection_matches_a_monte_carlo_and_the_rayleigh_integral`,
            `test_wrong_match_share_is_an_area_ratio` and `test_best_threshold_matches_a_grid_search` check each line.
            """),
            "Derivation: scaled points give a scaled step": mo.md(r"""
            Why do pixels hide the scale? Multiply a camera point by $s$: $f\,(sX)/(sZ) = f\,X/Z$ (T3).
            Why does the fit carry the scale? Scale both point sets by $s$. Their means scale by $s$,
            and their cross-covariance $W$ by $s^2$. The SVD of $s^2 W$ has the same $U$ and $V$, so the same $R$ (T4).
            The shift is $\bar q - R \bar p$, which scales by $s$.
            So a baseline that is $s$ times too long gives the true rotation and $s$ times the true step.
            The test `test_scaled_points_scale_only_the_translation` checks it on exact data.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _k3 = ransac_iterations(0.7, 3, 0.999, 1000)
    _k5 = ransac_iterations(0.7, 5, 0.999, 1000)
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** Suppose that 70 % of the drone's matches are true.
            How many samples does a 3-point RANSAC need for 99.9 %, and how many does a 5-point one need?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"A 3-point sample is clean with chance $0.7^3 = {0.7 ** 3:.3f}$, so $k = {_k3}$. "
                rf"A 5-point sample is clean with chance $0.7^5 = {0.7 ** 5:.3f}$, so $k = {_k5}$. "
                "Both stay below the cap of 100.")}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read lesson 0006 (PnP + RANSAC) of the twin_vo course and section II of Fischler and Bolles (1981).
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
