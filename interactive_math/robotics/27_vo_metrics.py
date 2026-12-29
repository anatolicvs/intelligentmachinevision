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
def heading_path(n, step, bias_deg, noise_deg, seed=0):
    """Positions (n + 1, 2) of a robot that should drive straight along x.

    Each step first adds the heading error bias + noise (degrees), then moves `step` metres along the new heading.
    The truth is (k step, 0); the lateral error is the y coordinate.
    """
    rng = np.random.default_rng(seed)
    psi = np.cumsum(np.radians(bias_deg + noise_deg * rng.standard_normal(n)))
    moves = step * np.column_stack([np.cos(psi), np.sin(psi)])
    return np.vstack([np.zeros(2), np.cumsum(moves, axis=0)])


@app.function
def bias_error(n, step, bias_deg):
    """Lateral error after n steps for a constant heading bias, small-angle form: step eps n (n + 1) / 2."""
    return step * math.radians(bias_deg) * n * (n + 1) / 2.0


@app.function
def bias_error_exact(n, step, bias_deg):
    """The same without the small-angle form: step * sum_{k=1..n} sin(k eps)."""
    k = np.arange(1, n + 1)
    return float(step * np.sum(np.sin(k * math.radians(bias_deg))))


@app.function
def noise_error_std(n, step, noise_deg):
    """Standard deviation of the lateral error for a random heading error per step, small-angle form.

    y_n = step sum_j (n - j + 1) eta_j, so its variance is step^2 sigma^2 n (n + 1)(2n + 1) / 6.
    """
    return step * math.radians(noise_deg) * math.sqrt(n * (n + 1) * (2 * n + 1) / 6.0)


@app.function
def kitti00_twin_vo():
    """twin_vo on KITTI 00, 4541 frames, 3724 m (third_party/Stereo_VO/course/tools/results.json, key kitti00).

    drift_pct: KITTI drift over 100 to 800 m segments; ate_m after a rigid fit; ate_raw_m without a fit.
    """
    return {"ba": {"drift_pct": 0.96, "ate_m": 3.94, "ate_raw_m": 12.82},
            "pnp": {"drift_pct": 1.78, "ate_m": 15.92, "ate_raw_m": 39.90}}


@app.function
def compose(a, b):
    """SE(2) composition of poses (x, y, theta): a then b, with b given in the frame of a."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]])


@app.function
def relative(a, b):
    """The pose of b in the frame of a: inverse(a) then b."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, b[2] - a[2]])


@app.function
def straight_truth(n, step):
    """Poses (n + 1, 3) of a straight drive along x."""
    return np.column_stack([np.arange(n + 1) * step, np.zeros(n + 1), np.zeros(n + 1)])


@app.function
def turned_estimate(n, step, k0, delta_deg):
    """The estimate of the straight drive: step k0 adds a wrong turn of delta after its move; all else is right."""
    poses = [np.zeros(3)]
    for k in range(1, n + 1):
        poses.append(compose(poses[-1], np.array([step, 0.0, math.radians(delta_deg) if k == k0 else 0.0])))
    return np.array(poses)


@app.function
def rigid_fit_2d(src, dst):
    """Rotation R and shift t that minimise sum |R src + t - dst|^2 (SVD with the sign guard, notebook 12)."""
    ms, md = src.mean(0), dst.mean(0)
    W = (dst - md).T @ (src - ms)
    U, _, Vt = np.linalg.svd(W)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, md - R @ ms


@app.function
def ate(est, truth, align):
    """RMS position error. align=False: both paths start at the same first frame. align=True: after the best rigid fit."""
    p, q = est[:, :2], truth[:, :2]
    if align:
        R, t = rigid_fit_2d(p, q)
        p = p @ R.T + t
    return float(np.sqrt(np.mean(np.sum((p - q) ** 2, axis=1))))


@app.function
def rpe(est, truth, delta):
    """RMS translation error of the relative motion over `delta` frames (Sturm et al. 2012, eq. 1 and 2)."""
    errs = []
    for i in range(len(est) - delta):
        e = relative(relative(truth[i], truth[i + delta]), relative(est[i], est[i + delta]))
        errs.append(e[0] ** 2 + e[1] ** 2)
    return float(math.sqrt(np.mean(errs)))


@app.function
def turn_metrics(n, step, k0, delta_deg, rpe_delta):
    """ATE without fit, ATE after the rigid fit and RPE for one wrong turn at step k0."""
    truth, est = straight_truth(n, step), turned_estimate(n, step, k0, delta_deg)
    return {"ate_start": ate(est, truth, False), "ate_fit": ate(est, truth, True), "rpe": rpe(est, truth, rpe_delta),
            "est": est, "truth": truth}


@app.function
def turn_ate_start_closed(n, step, k0, delta_deg):
    """Closed form of the ATE without fit: frame k0 + m is off by step m 2 sin(delta / 2), for m = 0 ... n - k0."""
    m = np.arange(0, n - k0 + 1)
    chord = 2.0 * math.sin(math.radians(delta_deg) / 2.0)
    return step * chord * math.sqrt(float(np.sum(m * m)) / (n + 1))


@app.function
def turn_rpe_closed(n, step, delta_deg, rpe_delta):
    """Closed form of the RPE: only the rpe_delta windows that contain the turn count, with m = 0 ... rpe_delta - 1."""
    m = np.arange(rpe_delta)
    chord = 2.0 * math.sin(math.radians(delta_deg) / 2.0)
    return step * chord * math.sqrt(float(np.sum(m * m)) / (n + 1 - rpe_delta))


@app.function
def scale_metrics(scale, n, step, rpe_delta=5):
    """A straight drive measured with a wrong scale: every position is multiplied by `scale`."""
    truth = straight_truth(n, step)
    est = truth.copy()
    est[:, :2] *= scale
    return {"ate_start": ate(est, truth, False), "ate_fit": ate(est, truth, True), "rpe": rpe(est, truth, rpe_delta),
            "drift_pct": 100.0 * abs(scale - 1.0)}


@app.function
def scale_closed(scale, n, step, rpe_delta=5):
    """Closed forms for a scaled straight drive of n steps (n + 1 frames)."""
    e = abs(scale - 1.0) * step
    return {"ate_start": e * math.sqrt(n * (2 * n + 1) / 6.0),
            "ate_fit": e * math.sqrt(((n + 1) ** 2 - 1) / 12.0),
            "rpe": e * rpe_delta,
            "drift_pct": 100.0 * abs(scale - 1.0)}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does the lateral error of a constant heading bias grow with the distance L?",
         "With $L^{2}$: after n steps of length s it is s eps n (n + 1) / 2 for a small bias eps per step."),
        ("How does it grow for a random heading error per step?",
         "Its standard deviation grows like $L^{1}$.5: the variance is $s^{2}$ $\\sigma^{2}$ n (n + 1)(2n + 1) / 6."),
        ("What does the rigid alignment before the ATE forgive?",
         "Any error that turns or shifts the whole path, for example a wrong turn near the start."),
        ("Why does the RPE count a wrong turn only once?",
         "It compares motions over delta frames. Only the windows that contain the turn see an error."),
        ("A path is 2 % too long. Which number shows it directly?",
         "The drift: 2 %. The RPE is 2 % of the motion over delta frames; the ATE grows with the length of the path."),
        ("Why does the KITTI benchmark average over segments of 100 to 800 m?",
         "An end-point error depends on when the error was made. Early rotation errors give larger end-point errors (Geiger et al. 2012)."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A step moves along the heading",
         "A step of length $s$ at heading $\\psi$ moves the position by $s\\,(\\cos\\psi, \\sin\\psi)$."),
        ("T2", "Independent variances add",
         "The variance of a sum of independent random variables is the sum of their variances."),
        ("T3", "Rigid motions keep distances",
         "A rotation followed by a shift keeps the distance between every pair of points."),
        ("T4", "Best rigid fit from an SVD",
         "The rotation that best aligns two centred point sets comes from the SVD of their correlation matrix."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("B", "Bias: error grows with distance squared", ["T1"]),
        ("N", "Noise: error grows faster than distance", ["T1", "T2"]),
        ("A", "Alignment forgives one early turn", ["T3", "T4"]),
        ("R", "RPE counts a turn once", ["T1"]),
        ("S", "Scale error survives rigid fits", ["T3"]),
        ("G", "Quote ATE, RPE and drift together", ["B", "N", "A", "R", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two point sets differ only by a rotation and a shift. What error is left after the best rigid fit?",
         "Zero", ["The size of the shift", "The angle of the rotation"],
         "The SVD fit finds the rotation and the shift exactly, so nothing is left. "
         "If this was new, read [ICP and Procrustes](12_icp_procrustes.py), section 1."),
        ("footing", "Ten independent steps each add a variance of 1. What is the standard deviation after ten steps?",
         "3.16", ["10.0", "1.00", "0.32"],
         "The variances add to 10, and the standard deviation is the square root, 3.16. Standard deviations do not add. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "A robot at the origin heads 90 degrees to the left of x and moves 2 m. Where does it end?",
         "(0, 2)", ["(2, 0)", "(0, -2)", "(2, 2)"],
         "The move is 2 (cos 90, sin 90) = (0, 2). The answer (2, 0) ignores the heading. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        (1, "A heading bias of 0.1 degree per step, with steps of 1 m. What is the lateral error after 100 steps?",
         "8.8 m", ["0.17 m", "17.5 m", "1.7 m"],
         "1 m times 0.00175 rad times 100 * 101 / 2 = 8.8 m. The answer 0.17 m forgets that the heading error "
         "accumulates; 17.5 m drops the factor 1/2."),
        (1, "You drive twice as far with the same heading bias. By what factor does the lateral error grow?",
         "About 4", ["About 2", "About 1.4", "About 8"],
         "The error grows with n (n + 1) / 2, close to $n^{2}$: twice the steps gives about four times the error. "
         "That is why a drift in percent of the distance still grows with the distance."),
        (2, "A wrong turn of 2 degrees happens at frame 10 of 100. Which of the three numbers is the largest?",
         "ATE without a fit", ["ATE after a rigid fit", "RPE over 5 frames"],
         "The early turn bends 90 of the 100 frames, and nothing undoes it without a fit. The rigid fit turns the "
         "whole path back, and the RPE sees only the 5 windows that contain the turn."),
        (2, "The same wrong turn happens at frame 90 instead. What does the ATE without a fit do?",
         "It shrinks", ["It grows", "It stays the same"],
         "Only the frames after the turn are off, and now there are 10 of them instead of 90. "
         "The RPE stays the same: it counts the turn once."),
        (3, "A straight path of 10 m in steps of 0.1 m comes out 2 % too long. What is the ATE after a rigid fit?",
         "5.8 cm", ["20.0 cm", "11.6 cm", "0.0 cm"],
         "The fit centres both paths, so the error is 2 % of the spread of the frames about their mean: 5.8 cm. "
         "11.6 cm is the ATE without a fit; a rigid fit cannot change a length (T3), so 0 cm is wrong."),
        (3, "Same path, same 2 % scale error. What is the RPE over 5 frames?",
         "1.0 cm", ["0.2 cm", "5.8 cm", "0.0 cm"],
         "Five frames span 0.5 m, and 2 % of 0.5 m is 1.0 cm. 0.2 cm is the error of one frame."),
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
def test_bias_small_angle_form_against_the_exact_sum():
    # The small-angle form replaces sin(k eps) by k eps; for k eps below 0.2 rad the relative gap stays under 1 %.
    for n, eps in [(100, 0.1), (50, 0.2), (300, 0.03)]:
        exact, approx = bias_error_exact(n, 1.0, eps), bias_error(n, 1.0, eps)
        assert abs(approx / exact - 1.0) < 0.01
    # And the simulated path without noise ends at the exact sum.
    assert abs(heading_path(100, 1.0, 0.1, 0.0)[-1, 1] - bias_error_exact(100, 1.0, 0.1)) < 1e-9


@app.function
def test_noise_spread_monte_carlo():
    # 4000 seeded paths of 50 steps with 0.05 degree noise: the sample variance has a relative standard error of
    # sqrt(2 / 3999) = 2.2 %; the tolerance 12 % is 5.4 standard errors, so a correct formula fails with p < 1e-7.
    ends = np.array([heading_path(50, 1.0, 0.0, 0.05, seed=s)[-1, 1] for s in range(4000)])
    assert abs(float(np.std(ends)) ** 2 / noise_error_std(50, 1.0, 0.05) ** 2 - 1.0) < 0.12


@app.function
def test_rigid_fit_of_a_rotated_copy_leaves_no_error():
    rng = np.random.default_rng(3)
    truth = np.column_stack([rng.uniform(-5, 5, 40), rng.uniform(-5, 5, 40), np.zeros(40)])
    a = math.radians(23.0)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    est = truth.copy()
    est[:, :2] = truth[:, :2] @ R.T + np.array([3.0, -1.0])
    assert ate(est, truth, True) < 1e-9 and ate(est, truth, False) > 1.0


@app.function
def test_rpe_of_a_rigidly_moved_path_is_zero():
    # Every relative motion of a rigidly moved path is unchanged (T3): the RPE is zero, the ATE without a fit is not.
    truth = turned_estimate(60, 0.2, 20, 7.0)
    moved = np.array([compose(np.array([2.0, -1.0, 0.4]), p) for p in truth])
    assert rpe(moved, truth, 5) < 1e-12 and ate(moved, truth, False) > 1.0


@app.function
def test_turn_closed_forms_against_the_simulation():
    for n, step, k0, delta, d in [(100, 0.1, 10, 2.0, 5), (100, 0.1, 90, 2.0, 5), (80, 0.25, 33, 6.0, 7)]:
        m = turn_metrics(n, step, k0, delta, d)
        assert abs(m["ate_start"] - turn_ate_start_closed(n, step, k0, delta)) < 1e-12
        assert abs(m["rpe"] - turn_rpe_closed(n, step, delta, d)) < 1e-12


@app.function
def test_scale_closed_forms_against_the_fit():
    for s, n, step in [(1.02, 100, 0.1), (0.95, 40, 0.5), (1.1, 7, 1.0)]:
        sim, closed = scale_metrics(s, n, step), scale_closed(s, n, step)
        for key in ("ate_start", "ate_fit", "rpe"):
            assert abs(sim[key] - closed[key]) < 1e-12


@app.function
def test_quiz_answers():
    # Footing: a rigid fit removes a rigid motion; sqrt(10) = 3.16; 2 (cos 90, sin 90) = (0, 2).
    rng = np.random.default_rng(5)
    pts = rng.normal(0.0, 1.0, (10, 2))
    src = pts @ np.array([[0.0, -1.0], [1.0, 0.0]]).T + 1.0
    R, t = rigid_fit_2d(src, pts)
    assert np.allclose(src @ R.T + t, pts, atol=1e-9)
    assert abs(math.sqrt(10.0) - 3.16) < 0.005
    assert np.allclose([2.0 * math.cos(math.pi / 2), 2.0 * math.sin(math.pi / 2)], [0.0, 2.0], atol=1e-12)
    # Section 1: 8.8 m after 100 steps; doubling the steps gives a factor close to 4.
    assert abs(bias_error(100, 1.0, 0.1) - 8.8) < 0.05 and abs(math.radians(0.1) * 100 - 0.17) < 0.01
    assert abs(math.radians(0.1) * 100**2 - 17.5) < 0.05
    assert abs(bias_error(200, 1.0, 0.1) / bias_error(100, 1.0, 0.1) - 4.0) < 0.05
    # Section 2: an early turn makes the ATE without a fit the largest; a late one makes it smaller.
    early, late = turn_metrics(100, 0.1, 10, 2.0, 5), turn_metrics(100, 0.1, 90, 2.0, 5)
    assert early["ate_start"] > max(early["ate_fit"], early["rpe"])
    assert late["ate_start"] < early["ate_start"] and abs(late["rpe"] - early["rpe"]) < 1e-12
    # Section 3: 2 % on 10 m in 0.1 m steps: 5.8 cm after the fit, 11.6 cm without, 1.0 cm RPE over 5 frames.
    m = scale_metrics(1.02, 100, 0.1)
    assert abs(100 * m["ate_fit"] - 5.8) < 0.05 and abs(100 * m["ate_start"] - 11.6) < 0.05
    assert abs(100 * m["rpe"] - 1.0) < 1e-9 and abs(100 * 0.02 * 0.1 - 0.2) < 1e-12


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
    # Measuring a visual odometry: drift, ATE and RPE

    A stereo odometry gives the drone a path, and the simulator gives the true path. They never match exactly.
    Which number says how good the odometry is? Each common number hides a different kind of error.
    This notebook builds three of them from small, exact cases and shows what each one sees.

    | Where this idea lives in the repository | File |
    |---|---|
    | Score of every run: the cuVSLAM protocol plus metric RPE and ATE without a fit | [`integrations/stereo_vo/evaluate.py`](../../integrations/stereo_vo/evaluate.py) |
    | ATE with Umeyama alignment, RPE over 5 frames | [`integrations/vipe/drone/gt_metrics.py`](../../integrations/vipe/drone/gt_metrics.py) |
    | The longest tracked run, then the errors | [`integrations/cuvslam/track.py`](../../integrations/cuvslam/track.py) |
    | Stereo VO lesson: twin_vo, our NumPy VO and cuVSLAM on drone flights | [`integrations/stereo_vo/README.md`](../../integrations/stereo_vo/README.md) |

    Upstream: twin_vo scores KITTI runs with
    [`evaluate_kitti.py`](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/python/evaluate_kitti.py)
    (commit `374efde`, MIT license).
    Notation: $s$ is the step length, $n$ the number of steps, $L = n s$ the distance driven.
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
    ## 1. Drift grows faster than the distance

    Why not quote the error at the end of the path in percent of the distance? Watch how it grows.
    Each step moves along the current heading (T1). A small heading error $\varepsilon$ per step adds up.
    After $k$ steps the heading is off by $k\varepsilon$, and step $k$ moves sideways by about $s\,k\varepsilon$.
    The sum is $s\,\varepsilon\, n(n+1)/2$: the error grows with $L^2$.
    A random heading error per step adds variances (T2), and its spread grows like $L^{1.5}$.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    drift = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"y_n &\approx s\,\varepsilon\,\frac{n(n+1)}{2},\quad \varepsilon = \note{ee}{\tangle{bias}}^\circ \\"
                r"\sigma_y &= s\,\sigma_\psi \sqrt{\tfrac{n(n+1)(2n+1)}{6}},\ \sigma_\psi = \note{nn}{\tangle{noise}}^\circ \\"
                r"s &= \note{ss}{\tangle{step}}\ \text{m},\quad n = \note{kk}{\tangle{n}}"
                r"\end{aligned}"
            ),
            parameters={
                "bias": {"value": 0.02, "min_value": 0.0, "max_value": 0.2, "step": 0.005, "digits": 3, "color": STATE},
                "noise": {"value": 0.05, "min_value": 0.0, "max_value": 0.5, "step": 0.01, "digits": 2,
                          "color": UNCERTAINTY},
                "step": {"value": 1.0, "min_value": 0.1, "max_value": 2.0, "step": 0.1, "digits": 1, "color": STATE},
                "n": {"value": 400, "min_value": 20, "max_value": 1000, "step": 20, "digits": 0, "color": STATE},
            },
            notes={
                "ee": "heading bias of each step",
                "nn": "random heading error of each step",
                "ss": "length of one step",
                "kk": "number of steps",
            },
            theme="light",
        )
    )
    return (drift,)


@app.cell(hide_code=True)
def _(ObservablePlot, drift, mo):
    _v = drift.values
    _n, _s = int(_v["n"]), _v["step"]
    _k = np.unique(np.linspace(0, _n, 81).astype(int))
    _rows = []
    for _kk in _k:
        _d = float(_kk * _s)
        _b = bias_error(int(_kk), _s, _v["bias"])
        _sd = noise_error_std(int(_kk), _s, _v["noise"])
        _rows += [{"L": _d, "y": _b, "curve": "bias alone"}, {"L": _d, "y": _b + 2 * _sd, "curve": "bias + 2 sigma"},
                  {"L": _d, "y": _b - 2 * _sd, "curve": "bias - 2 sigma"}]
    _sims = []
    for _seed in range(5):
        _p = heading_path(_n, _s, _v["bias"], _v["noise"], seed=_seed)
        _sims += [{"L": float(_kk * _s), "y": float(_p[_kk, 1]), "run": _seed} for _kk in _k]
    drift_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["bias alone", "bias + 2 sigma", "bias - 2 sigma"],
                     range: ["#246bce", "#b45b1b", "#b45b1b"] },
            x: { label: "distance driven L (m)" },
            y: { grid: true, label: "lateral error (m)" },
            marks: [
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(sims, { x: "L", y: "y", z: "run", stroke: "#888888", strokeOpacity: 0.7 }),
                Plot.line(rows, { x: "L", y: "y", stroke: "curve", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "sims": _sims},
        width=620,
        height=280,
    )
    end_bias = bias_error(_n, _s, _v["bias"])
    end_sd = noise_error_std(_n, _s, _v["noise"])
    half_bias = bias_error(_n // 2, _s, _v["bias"])
    mo.vstack(
        [
            drift,
            drift_plot,
            mo.md(
                rf"""
                Blue: the error of the bias alone. Orange: plus and minus two standard deviations of the noise.
                Gray: five seeded runs. After $L = {_n * _s:.0f}$ m the bias gives ${end_bias:.2f}$ m.
                The noise gives a spread of ${end_sd:.2f}$ m.
                """
            ),
        ],
        gap=0.6,
    )
    return end_bias, end_sd, half_bias


@app.cell(hide_code=True)
def _(drift, end_bias, end_sd, half_bias, mo):
    _v = drift.values
    _L = _v["n"] * _v["step"]
    _k = kitti00_twin_vo()
    mo.md(rf"""
    **Analogy.** A ship's rudder sits a little off centre. In one hour the ship is a little off course.
    In two hours it is off by four times as much.

    **Do.** Predict first, then drag to check:

    1. Set the noise to 0 and double $n$. By what factor does the end error grow?
    2. Set the bias to 0. Does the gray spread grow faster or slower than the bias line did?
    3. Make the step longer and $n$ smaller with the same $L$. What changes?

    **Observe.** The bias error is ${half_bias:.2f}$ m halfway and ${end_bias:.2f}$ m at the end.
    That is {100 * end_bias / _L:.2f} % of the distance at the end, and {100 * half_bias / (_L / 2):.2f} % halfway.
    The noise alone gives {100 * end_sd / _L:.2f} % at the end.
    So an end error in percent depends on the length of the path.
    The KITTI benchmark averages over all segments of 100 to 800 m (`evaluate_kitti.py`, lines 68 to 84).
    Its paper says that an end-point error depends on when the error was made (Geiger et al. 2012, section 2.5).
    On KITTI sequence 00 twin_vo has a drift of {_k["ba"]["drift_pct"]:.2f} % with bundle adjustment.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_drift = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_drift])
    return (check_drift,)


@app.cell(hide_code=True)
def _(check_drift, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_drift.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. ATE, with and without a fit, and RPE

    The estimate lives in its own frame: the first camera. Where do we put it before we compare positions?
    One choice: start both paths at the same first frame, then take the RMS of the position errors.
    The other choice: first move the estimate by the best rotation and shift (T4), then take the RMS.
    A rigid move keeps all distances (T3), so this fit removes every error that turns the whole path.
    The RPE compares motions instead: the motion from frame $i$ to frame $i + \Delta$, in both paths.
    Here the estimate is right everywhere except one wrong turn $\delta$ at frame $k_0$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    turn = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{turn}\ \delta &= \note{dd}{\tangle{delta}}^\circ\ \text{at frame}\ k_0 = \note{kk}{\tangle{k0}} \\"
                r"\text{RPE over}\ \Delta &= \note{ww}{\tangle{window}}\ \text{frames}"
                r"\end{aligned}"
            ),
            parameters={
                "delta": {"value": 2.0, "min_value": 0.2, "max_value": 10.0, "step": 0.2, "digits": 1,
                          "color": UNCERTAINTY},
                "k0": {"value": 10, "min_value": 1, "max_value": 95, "step": 1, "digits": 0, "color": STATE},
                "window": {"value": 5, "min_value": 1, "max_value": 30, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"dd": "size of the one wrong turn", "kk": "frame of the turn, of 100",
                   "ww": "frames between compared poses"},
            theme="light",
        )
    )
    return (turn,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, turn):
    _v = turn.values
    tm = turn_metrics(100, 0.1, int(_v["k0"]), _v["delta"], int(_v["window"]))
    _R, _t = rigid_fit_2d(tm["est"][:, :2], tm["truth"][:, :2])
    _fit = tm["est"][:, :2] @ _R.T + _t
    _rows = [{"x": float(p[0]), "y": float(p[1]), "path": "truth"} for p in tm["truth"]]
    _rows += [{"x": float(p[0]), "y": float(p[1]), "path": "estimate, same first frame"} for p in tm["est"]]
    _rows += [{"x": float(p[0]), "y": float(p[1]), "path": "estimate after a rigid fit"} for p in _fit]
    turn_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["truth", "estimate, same first frame", "estimate after a rigid fit"],
                     range: ["#222222", "#246bce", "#6f5cbd"] },
            x: { label: "x (m)" },
            y: { grid: true, label: "y (m)" },
            marks: [
                Plot.line(rows, { x: "x", y: "y", stroke: "path", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            turn,
            turn_plot,
            mo.md(
                rf"""
                A straight drive of 10 m in 100 steps (black). The y axis is stretched to show the small error.
                ATE without a fit: ${100 * tm["ate_start"]:.2f}$ cm. ATE after the fit: ${100 * tm["ate_fit"]:.2f}$ cm.
                RPE over {int(_v["window"])} frames: ${100 * tm["rpe"]:.2f}$ cm.
                """
            ),
        ],
        gap=0.6,
    )
    return (tm,)


@app.cell(hide_code=True)
def _(mo, tm, turn):
    _v = turn.values
    _k = kitti00_twin_vo()
    _ratio = _k["ba"]["ate_raw_m"] / _k["ba"]["ate_m"]
    mo.md(rf"""
    **Analogy.** A photo of a street is taken a little crooked. Turn the photo, and the street is straight again.
    Only a bend inside the street stays.

    **Do.** Predict first, then drag to check:

    1. Move the turn from frame 10 to frame 90. Which number changes, and which one stays?
    2. Make $\Delta$ larger. Why does the RPE grow, though the turn stays the same?
    3. Find the frame where the ATE after the fit is largest.

    **Observe.** Now the ATE without a fit is {tm["ate_start"] / max(tm["ate_fit"], 1e-12):.1f} times the ATE after the fit.
    For $\Delta \le k_0 \le n - \Delta + 1$ the RPE does not depend on $k_0$.
    Only the {int(_v["window"])} windows that contain the turn see it.
    On KITTI 00, twin_vo has an ATE of {_k["ba"]["ate_raw_m"]:.2f} m without a fit and {_k["ba"]["ate_m"]:.2f} m with it.
    That is a factor of {_ratio:.1f} for one and the same path. Always say which ATE you quote.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_turn = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_turn])
    return (check_turn,)


@app.cell(hide_code=True)
def _(check_turn, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_turn.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A scale error survives every rigid fit

    A stereo camera claims metres. What if the baseline in its configuration is 2 % too long?
    Then every depth, and every step, comes out 2 % too long. Can a rigid fit hide that?
    No: a rotation and a shift keep every distance (T3), so a longer path stays longer.
    On a straight drive the three numbers have exact forms. Let $e = \lvert \text{scale} - 1 \rvert\, s$:

    $$\text{ATE}_\text{no fit} = e\sqrt{\tfrac{n(2n+1)}{6}},\quad \text{ATE}_\text{fit} = e\sqrt{\tfrac{(n+1)^2 - 1}{12}},\quad \text{RPE} = e\,\Delta.$$

    The drift in percent is the scale error itself.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    scale = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{scale} &= \note{sc}{\tangle{scale}},\quad L = \note{ll}{\tangle{length}}\ \text{m} \\"
                r"s &= 0.1\ \text{m},\quad \Delta = \note{ww}{\tangle{window}}"
                r"\end{aligned}"
            ),
            parameters={
                "scale": {"value": 1.02, "min_value": 0.9, "max_value": 1.1, "step": 0.005, "digits": 3,
                          "color": UNCERTAINTY},
                "length": {"value": 10.0, "min_value": 1.0, "max_value": 100.0, "step": 1.0, "digits": 0,
                           "color": STATE},
                "window": {"value": 5, "min_value": 1, "max_value": 30, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"sc": "estimated length over true length", "ll": "length of the straight drive",
                   "ww": "frames of the RPE"},
            theme="light",
        )
    )
    return (scale,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, scale):
    _v = scale.values
    _n = max(1, int(round(_v["length"] / 0.1)))
    sm = scale_closed(_v["scale"], _n, 0.1, int(_v["window"]))
    _rows = []
    for _L in np.linspace(1.0, 100.0, 100):
        _c = scale_closed(_v["scale"], max(1, int(round(_L / 0.1))), 0.1, int(_v["window"]))
        _rows += [{"L": float(_L), "e": 100 * _c["ate_start"], "number": "ATE without a fit"},
                  {"L": float(_L), "e": 100 * _c["ate_fit"], "number": "ATE after a rigid fit"},
                  {"L": float(_L), "e": 100 * _c["rpe"], "number": "RPE"}]
    scale_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["ATE without a fit", "ATE after a rigid fit", "RPE"],
                     range: ["#246bce", "#6f5cbd", "#147a68"] },
            x: { label: "length of the straight drive L (m)" },
            y: { grid: true, label: "error (cm)" },
            marks: [
                Plot.ruleX([length], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "L", y: "e", stroke: "number", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "length": _v["length"]},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            scale,
            scale_plot,
            mo.md(
                rf"""
                The three numbers for a scale of ${_v["scale"]:.3f}$, against the length of the drive.
                At $L = {_v["length"]:.0f}$ m: ATE without a fit ${100 * sm["ate_start"]:.1f}$ cm, after the fit
                ${100 * sm["ate_fit"]:.1f}$ cm, RPE ${100 * sm["rpe"]:.2f}$ cm. The drift is ${sm["drift_pct"]:.1f}$ %.
                """
            ),
        ],
        gap=0.6,
    )
    return (sm,)


@app.cell(hide_code=True)
def _(mo, scale, sm):
    _v = scale.values
    mo.md(rf"""
    **Analogy.** A ruler that is 2 % too short makes every room 2 % too long. Turning the plan does not fix it.

    **Do.** Predict first, then drag to check:

    1. Double the length. Which of the three numbers doubles, and which one stays?
    2. Set the scale to 1.000. What are all three numbers?
    3. Double $\Delta$. What happens to the RPE?

    **Observe.** At a scale of ${_v["scale"]:.3f}$ the ATE after the fit is ${100 * sm["ate_fit"]:.1f}$ cm.
    It grows with $L$, while the RPE stays at ${100 * sm["rpe"]:.2f}$ cm for every length.
    A stereo VO gets its scale from the baseline. So `evaluate.py` scores our runs without a scale fit (`ate_se3_m`).
    It also reports the RPE without a scale fit (`rpe_metric_m`).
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
            "Derivation: the heading bias": mo.md(r"""
            Why sum sines? Step $k$ moves along the heading $k\varepsilon$ (T1), so its sideways part is $s \sin(k\varepsilon)$.
            The lateral error after $n$ steps is $s \sum_{k=1}^{n} \sin(k\varepsilon)$.
            Why replace the sine? For a small angle $\sin(k\varepsilon) \approx k\varepsilon$, and $\sum k = n(n+1)/2$.
            The test `test_bias_small_angle_form_against_the_exact_sum` compares both forms and the simulated path.
            """),
            "Derivation: the random heading": mo.md(r"""
            Why count each error many times? The error $\eta_j$ of step $j$ turns every later step.
            So it reaches the end $n - j + 1$ times: $y_n \approx s \sum_j (n - j + 1)\, \eta_j$.
            The errors are independent, so their variances add (T2): $s^2\sigma^2 \sum_{m=1}^{n} m^2$.
            That sum is $n(n+1)(2n+1)/6$, close to $n^3/3$. The spread grows like $n^{1.5}$.
            The test `test_noise_spread_monte_carlo` checks it with 4000 seeded paths.
            """),
            "Derivation: one wrong turn": mo.md(r"""
            Why a chord? After the turn, $m$ steps run along the wrong heading.
            The true and the wrong end points both lie $s\,m$ from the turn, $\delta$ apart in angle.
            So they are a chord of $s\,m\,2\sin(\delta/2)$ apart.
            Without a fit, frames $k_0, \dots, n$ carry $m = 0, \dots, n - k_0$.
            The RPE window from $i$ to $i + \Delta$ sees the turn only if it contains frame $k_0$.
            Then it carries $m = 0, \dots, \Delta - 1$, as long as $\Delta \le k_0 \le n - \Delta + 1$.
            The test `test_turn_closed_forms_against_the_simulation` checks both forms.
            """),
            "Derivation: the scale error": mo.md(r"""
            Why can no rigid fit help? Rotations and shifts keep distances (T3), and a scaled path has other distances.
            On a straight line the best fit keeps the direction and matches the centres.
            The error of frame $k$ is then $(\text{scale} - 1)\,s\,(k - n/2)$, the spread of the frames about their mean.
            The variance of $0, 1, \dots, n$ is $((n+1)^2 - 1)/12$.
            The test `test_scale_closed_forms_against_the_fit` compares all three forms with the SVD fit.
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

            **Teach back.** Two odometries drive the same 1 km. One has the smaller RPE over 1 frame.
            The other has the smaller ATE after a fit. Which one do you trust for a long drive, and why?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The RPE over one frame sees the error of each step, but not how heading errors add up (section 1).
            The smaller ATE after a fit, and the smaller drift over long segments, show less accumulated error.
            Trust that one for a long drive. Quote the RPE over several frame counts too: it shows where the gap opens.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2.
            Then read Sturm et al. (2012), section VII, and Zhang and Scaramuzza (2018) on trajectory evaluation.
            Module 6 of the [Stereo_VO course](https://tim-hw.github.io/Stereo_VO/) computes the same three numbers in C++.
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
