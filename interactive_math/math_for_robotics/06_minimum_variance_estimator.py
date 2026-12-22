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
def prior_cov(scale=1.0):
    """Prior covariance of the position error (m^2): std 2 m along 30 deg (along the track), 0.5 m across, times scale."""
    a = math.radians(30.0)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return scale * (R @ np.diag([4.0, 0.25]) @ R.T)


@app.function
def direction_rows(angles_deg):
    """One reading per angle: y_i = (cos a_i, sin a_i) . x + noise, the position along a known direction."""
    a = np.radians(np.asarray(angles_deg, dtype=float))
    return np.column_stack([np.cos(a), np.sin(a)])


@app.function
def reading_set(m):
    """The first m reading directions (deg) of section 2, each with noise std 0.3 m."""
    angles = [0.0, 75.0, 140.0, 30.0][:m]
    return direction_rows(angles), np.diag(np.full(m, 0.3 ** 2))


@app.function
def mve(C, P, Q):
    """Minimum variance estimator x_hat = K y for y = C x + eps, x ~ (0, P), eps ~ (0, Q) uncorrelated.

    K = P C^T (C P C^T + Q)^-1; error covariance P - K C P (ROB 501 textbook, Theorem 5.27).
    """
    G = C @ P @ C.T + Q                               # Gram matrix of the readings: <y_i, y_j> = E[y_i y_j]
    K = np.linalg.solve(G, C @ P).T
    return K, P - K @ C @ P


@app.function
def blue_cov(C, Q):
    """Error covariance of BLUE, (C^T Q^-1 C)^-1, or None if C has fewer independent rows than unknowns."""
    F = C.T @ np.linalg.solve(Q, C)
    return None if np.linalg.matrix_rank(F) < C.shape[1] else np.linalg.inv(F)


@app.function
def ellipse(cov, k=2.0, n=90):
    """Points of the k-sigma ellipse of a 2 x 2 covariance, centered at 0."""
    lam, vec = np.linalg.eigh(cov)
    s = np.linspace(0.0, 2.0 * math.pi, n)
    return (vec @ (k * np.sqrt(np.maximum(lam, 0.0))[:, None] * np.vstack([np.cos(s), np.sin(s)]))).T


@app.function
def draw(P, Q, n, seed):
    """Seeded zero-mean Gaussian draws of the state x (n x 2) and the noise eps (n x m)."""
    rng = np.random.default_rng(seed)
    x = rng.multivariate_normal(np.zeros(2), P, size=n)
    eps = rng.normal(size=(n, Q.shape[0])) * np.sqrt(np.diag(Q))
    return x, eps


@app.function
def trace_vs_angle(P, sigma, angles_deg):
    """Trace of the MVE error covariance for one reading along each angle."""
    Q = np.array([[sigma ** 2]])
    return np.array([np.trace(mve(direction_rows([a]), P, Q)[1]) for a in angles_deg])


@app.function
def sci(value, digits=2):
    """A number as LaTeX for the live text: plain for 0.001 <= |v| < 1000, else m \\times 10^{k}."""
    v = float(value)
    if not math.isfinite(v):
        return r"\infty"
    if v == 0.0:
        return "0"
    if 1e-3 <= abs(v) < 1e3:
        return f"{v:.{digits + 1}g}"
    mantissa, exponent = f"{v:.{digits - 1}e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Which inner product turns minimum variance estimation into a projection?",
         "<u, v> = E[u v] on zero-mean random variables. Then ||u||${}^{2}$ is the variance, and the best estimate of $x_{i}$ "
         "is its projection on span{$y_{1}$, ..., $y_{m}$}."),
        ("Write the MVE gain and error covariance for y = C x + eps, x ~ (0, P), eps ~ (0, Q).",
         "K = P $C^{\\top}$ (C P $C^{\\top}$ + Q)${}^{-1}$. Error covariance P - P $C^{\\top}$ (C P $C^{\\top}$ + Q)${}^{-1}$ C P."),
        ("What is the Gram matrix of the readings in the MVE problem?",
         "$G_{ij}$ = E[$y_{i}$ $y_{j}$] = (C P $C^{\\top}$ + Q)_ij. The readings are linearly independent as random variables exactly when G > 0."),
        ("Why is a linear MVE automatically unbiased?",
         "E[K y - x] = (K C - I) E[x] + K E[eps] = 0, because both means are zero. BLUE must force K C = I instead."),
        ("How are MVE and BLUE related?",
         "In information form, MVE has covariance ($P^{-1}$ + $C^{\\top}$ $Q^{-1}$ C)${}^{-1}$ and BLUE ($C^{\\top}$ $Q^{-1}$ C)${}^{-1}$. "
         "MVE becomes BLUE as $P^{-1}$ goes to 0: no prior knowledge."),
        ("Can MVE use fewer readings than unknowns?",
         "Yes. It needs only C P $C^{\\top}$ + Q > 0. The prior fills the directions that the readings do not see."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Projection theorem: orthogonal error",
         r"In every inner product space, the closest point of a finite-dimensional subspace leaves an error orthogonal to the subspace."),
        ("T2", "Mean of a product: inner product",
         r"On zero-mean random variables, $\langle u, v\rangle = E[uv]$ is an inner product, and $\langle u, u\rangle$ is the variance of $u$."),
        ("T3", "Expectation is linear",
         r"Expectation is linear: $E[K x + b] = K\,E[x] + b$ for every fixed matrix $K$ and vector $b$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("V", "Variance is a squared length", ["T2"]),
        ("P", "MVE estimate is a projection", ["V", "T1"]),
        ("K", "Normal equations give the gain", ["P", "T3"]),
        ("I", "Information adds: prior plus readings", ["K"]),
        ("B", "Prior fades: MVE becomes BLUE", ["I"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "f̂ is the best approximation of f in a subspace M. What holds for the error f - f̂?",
         "It is orthogonal to every element of M",
         ["It is orthogonal to f, not to M", "It is an element of M itself"],
         "The projection theorem: the best error is orthogonal to all of M. An error inside M could still be removed. "
         "If this was new, read [The projection theorem](01_projection_theorem.py), section 1."),
        ("footing", "x has the covariance P. What is the covariance of C x for a fixed matrix C?",
         "C P Cᵀ", ["Cᵀ P C", "C² P"],
         r"$\operatorname{Cov}(Cx) = E[C x x^\top C^\top] = C P C^\top$. The answer $C^\top P C$ puts the transpose on the wrong side. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "One reading of a 2D position arrives. What does BLUE give?",
         "No unique estimate", ["An estimate with zero error", "An estimate of both coordinates"],
         r"BLUE needs $C^\top Q^{-1} C$ to have an inverse. One reading makes it rank 1 for 2 unknowns. "
         "If this was new, read [Weighted least squares and BLUE](03_blue_weighted_least_squares.py), section 1."),
        (1, "The prior has std 2 m along 30° and 0.5 m across. One reading with σ = 0.3 m arrives. "
            "Which direction lowers the trace of the error covariance most?",
         "30°, along the corridor", ["120°, across the corridor", "Every direction does the same"],
         "A reading shrinks the ellipse only along its own direction, so it pays to measure where the prior is weakest. "
         "At 30° the trace falls from 4.25 m² to 0.338 m², at 120° only to 4.07 m². "
         "The answer 120° confirms what the robot already knows."),
        (1, "e = x̂ - x is the MVE error and y a reading. What is E[e y]?",
         "0", ["The variance of y", "The variance of e"],
         r"With $\langle u, v\rangle = E[uv]$ (T2), the projection theorem (T1) makes the error orthogonal to every reading. "
         "If E[e y] were not 0, a multiple of y could still remove some of the error."),
        (2, "Three readings, and you raise the prior scale s to 10⁴. Which covariance does MVE approach?",
         "The BLUE covariance", ["The prior covariance", "The zero matrix"],
         r"In information form the covariance is $(P^{-1} + C^\top Q^{-1} C)^{-1}$. As $s$ grows, $P^{-1} \to 0$. "
         "The answer 'prior covariance' assumes a large prior dominates. A weak prior adds almost no information."),
        (2, "One reading, two unknowns. Which estimator still gives an answer?",
         "MVE only", ["BLUE only", "Both of them", "Neither of them"],
         r"MVE needs only $C P C^\top + Q > 0$. The prior covers the direction that the reading does not see. "
         r"BLUE needs as many independent readings as unknowns."),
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
def test_projection_gain_matches_monte_carlo_gram_matrices():
    # 400,000 seeded draws. Sample Gram matrix and cross terms, then the normal equations; tolerance about 5 standard errors.
    P = prior_cov()
    C, Q = reading_set(3)
    x, eps = draw(P, Q, 400_000, seed=1)
    y = x @ C.T + eps
    G = y.T @ y / len(y)                                   # <y_i, y_j> = E[y_i y_j]
    beta = y.T @ x / len(y)                                # <y_j, x_i> = E[y_j x_i]
    K_mc = np.linalg.solve(G, beta).T
    assert np.allclose(K_mc, mve(C, P, Q)[0], atol=0.01)


@app.function
def test_error_is_orthogonal_to_every_reading():
    P = prior_cov()
    C, Q = reading_set(2)
    K, _ = mve(C, P, Q)
    assert np.allclose(K @ (C @ P @ C.T + Q) - P @ C.T, 0.0, atol=1e-12)          # E[(K y - x) y^T] = 0, exactly
    x, eps = draw(P, Q, 200_000, seed=2)
    y = x @ C.T + eps
    e = y @ K.T - x
    corr = (e.T @ y / len(y)) / np.outer(e.std(axis=0), y.std(axis=0))
    assert np.max(np.abs(corr)) < 0.012                                            # 5 standard errors of a correlation


@app.function
def test_error_covariance_matches_monte_carlo():
    P = prior_cov()
    C, Q = reading_set(1)
    K, S = mve(C, P, Q)
    x, eps = draw(P, Q, 200_000, seed=3)
    e = (x @ C.T + eps) @ K.T - x
    assert np.allclose(np.cov(e.T), S, rtol=0.03, atol=2e-3)


@app.function
def test_information_form_equals_covariance_form():
    for m in (1, 2, 4):
        C, Q = reading_set(m)
        P = prior_cov(3.0)
        info = np.linalg.inv(np.linalg.inv(P) + C.T @ np.linalg.solve(Q, C))
        assert np.allclose(mve(C, P, Q)[1], info, atol=1e-12)


@app.function
def test_mve_beats_every_other_linear_gain():
    rng = np.random.default_rng(4)
    P = prior_cov()
    C, Q = reading_set(3)
    K, S = mve(C, P, Q)
    G = C @ P @ C.T + Q
    for _ in range(50):
        D = 0.3 * rng.normal(size=K.shape)
        Kd = K + D
        cov = (Kd @ C - np.eye(2)) @ P @ (Kd @ C - np.eye(2)).T + Kd @ Q @ Kd.T
        assert abs(np.trace(cov) - np.trace(S) - np.trace(D @ G @ D.T)) < 1e-10     # Pythagoras in E[u v]


@app.function
def test_mve_tends_to_blue_as_the_prior_fades():
    C, Q = reading_set(3)
    gaps = [np.max(np.abs(mve(C, prior_cov(s), Q)[1] - blue_cov(C, Q))) for s in (1e2, 1e4, 1e6)]
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-6


@app.function
def test_best_single_reading_points_along_the_major_axis():
    angles = np.arange(0.0, 180.0, 0.25)
    for sigma in (0.1, 0.5, 2.0):
        assert abs(angles[np.argmin(trace_vs_angle(prior_cov(), sigma, angles))] - 30.0) <= 0.25


@app.function
def test_one_reading_is_enough_for_mve_but_not_for_blue():
    C, Q = reading_set(1)
    assert blue_cov(C, Q) is None
    K, S = mve(C, prior_cov(), Q)
    assert np.all(np.isfinite(K)) and np.trace(S) < np.trace(prior_cov())


@app.function
def test_quiz_answers():
    # Footing: the covariance C P C^T, BLUE with one reading.
    P = prior_cov()
    C1, Q1 = reading_set(1)
    x, _ = draw(P, Q1, 200_000, seed=12)
    Cm = np.array([[1.0, 2.0], [0.5, -1.0]])
    # 200,000 seeded draws: entries of the sample covariance have a relative standard error near 0.5 %;
    # the 5 % tolerance fails a correct formula with a probability far below 1e-9.
    assert np.allclose(np.cov((x @ Cm.T).T), Cm @ P @ Cm.T, rtol=0.05, atol=0.05)
    assert blue_cov(C1, Q1) is None
    # Section 1: the best direction is 30 deg with trace 0.338 m^2; 120 deg gives 4.07 m^2; the prior has 4.25 m^2.
    angles = np.arange(0.0, 180.0, 1.0)
    tr = trace_vs_angle(P, 0.3, angles)
    assert angles[np.argmin(tr)] == 30.0 and abs(float(np.min(tr)) - 0.338) < 5e-4
    assert abs(float(trace_vs_angle(P, 0.3, [120.0])[0]) - 4.07) < 5e-3 and abs(np.trace(P) - 4.25) < 1e-12
    # Section 1: E[e y^T] = K G - P C^T = 0, exactly.
    C2, Q2 = reading_set(2)
    K, _ = mve(C2, P, Q2)
    assert np.allclose(K @ (C2 @ P @ C2.T + Q2) - P @ C2.T, 0.0, atol=1e-12)
    # Section 2: with three readings and s = 10^4 MVE is within 1e-5 of BLUE; with one reading only MVE exists.
    C3, Q3 = reading_set(3)
    assert np.max(np.abs(mve(C3, prior_cov(1e4), Q3)[1] - blue_cov(C3, Q3))) < 1e-5
    assert np.all(np.isfinite(mve(C1, P, Q1)[0]))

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
    return DATA, ObservablePlot, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The minimum variance estimator: projection with $\langle u, v\rangle = E[uv]$

    A delivery robot drives along a corridor at 30°. Its odometry predicts the position well across the corridor and poorly along it.
    One range reading to a wall arrives. In which direction should the robot measure, and how should it blend the reading with its prediction?
    The minimum variance estimator (MVE) answers both. It is the projection theorem in a space of random variables.

    | Where this idea lives in the repository | File |
    |---|---|
    | The Kalman update of a robot and its landmarks | [`fundamentals/landmark_slam/ekf_slam.py`](../../fundamentals/landmark_slam/ekf_slam.py) |
    | The same blend in one dimension | [`robotics/06_kalman_1d.py`](../robotics/06_kalman_1d.py) |
    | Estimation without a prior: BLUE | [`03_blue_weighted_least_squares.py`](03_blue_weighted_least_squares.py) |
    | The error covariance is a Schur complement | [`05_schur_complement.py`](05_schur_complement.py) |
    | The projection theorem and the normal equations | [`01_projection_theorem.py`](01_projection_theorem.py) |

    Notation: $x \in \mathbb{R}^2$ is the error of the predicted position, so $E[x] = 0$ and $E[x x^\top] = P$.
    Each reading is $y_i = c_i^\top x + \varepsilon_i$ with $c_i$ a unit direction. Stacked: $y = C x + \varepsilon$, $E[\varepsilon\varepsilon^\top] = Q$, $E[\varepsilon x^\top] = 0$.
    The prior has std 2 m along the corridor (30°) and 0.5 m across it.

    Source: ROB 501, Mathematics for Robotics, University of Michigan ([course repository](https://github.com/michiganrobotics/rob501)).
    The textbook by J. Grizzle (2022) poses MVE as a minimum-norm problem with this inner product in section 5.3.2 (pages 94 to 96).
    It states the result as Theorem 5.27 (page 96) and compares it with BLUE in Remark 5.28 (page 97).
    Lecture 17 of the 2018 notes covers the same material.
    This notebook copies no text, code or figure of the course. The words, numbers and code are our own.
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
    ## 1. MVE projects each unknown on the span of the readings

    One range reading arrives. How should the robot blend it with its prediction? It wants the error with the smallest variance.
    Zero-mean random variables form an inner product space with $\langle u, v\rangle = E[uv]$ (T2). The squared norm $\langle u, u\rangle$ is the variance.
    So the smallest variance is a shortest distance, and the projection theorem answers it (T1).
    The minimum variance estimate of $x_i$ is the point of $\operatorname{span}\{y_1, \dots, y_m\}$ closest to $x_i$: a projection.
    By linearity of expectation (T3), the normal equations need the Gram matrix $G_{jk} = E[y_j y_k] = (C P C^\top + Q)_{jk}$ and the cross terms $E[y_j\,x] = C_j P$.
    The result is $\hat x = K y$ with $K = P C^\top (C P C^\top + Q)^{-1}$. The error $\hat x - x$ is orthogonal to every reading: $E[(\hat x - x)\,y^\top] = 0$.
    Its covariance is $P - K C P$. The part $K C P$ is what the reading is worth.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    one = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"y &= (\cos\theta, \sin\theta)\,x + \varepsilon,\quad \theta = \note{th}{\tangle{theta}}^\circ \\"
                r"\sigma_\varepsilon &= \note{sg}{\tangle{sigma}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "theta": {"value": 120.0, "min_value": 0.0, "max_value": 179.0, "step": 1.0, "digits": 0, "color": DATA},
                "sigma": {"value": 0.3, "min_value": 0.05, "max_value": 3.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={"th": "direction of the range reading", "sg": "noise of the range reading"},
            theme="light",
        )
    )
    return (one,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, one):
    _th, _sg = one.values["theta"], one.values["sigma"]
    _th0, _sg0 = one.committed_values["theta"], one.committed_values["sigma"]
    _P = prior_cov()
    _C, _Q = direction_rows([_th]), np.array([[_sg ** 2]])
    _K, _S = mve(_C, _P, _Q)
    _S0 = mve(direction_rows([_th0]), _P, np.array([[_sg0 ** 2]]))[1]
    _x, _eps = draw(_P, _Q, 20_000, seed=5)
    _y = _x @ _C.T + _eps
    _e = _y @ _K.T - _x
    _corr = (_e.T @ _y / len(_y)).ravel() / (_e.std(axis=0) * _y.std())
    _angles = np.arange(0.0, 180.0, 2.0)
    _tr = trace_vs_angle(_P, _sg, _angles)
    one1 = {"tr_prior": float(np.trace(_P)), "tr_post": float(np.trace(_S)), "mc_tr": float(np.trace(np.cov(_e.T))),
            "corr": float(np.max(np.abs(_corr))), "K": _K.ravel(),
            "best": float(_angles[np.argmin(_tr)]), "best_tr": float(np.min(_tr))}
    _c = _C.ravel()
    ell_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, inset: 6,
            x: { domain: [-4.5, 4.5], label: "east error (m)" },
            y: { domain: [-4.5, 4.5], grid: true, label: "north error (m)" },
            color: { legend: true, domain: ["prior x", "MVE error x̂ − x"], range: ["#888888", "#246bce"] },
            marks: [
                Plot.dot(prior_pts, { x: "x", y: "y", r: 1.3, fill: "#888888", fillOpacity: 0.4 }),
                Plot.dot(post_pts, { x: "x", y: "y", r: 1.3, fill: "#246bce", fillOpacity: 0.5 }),
                Plot.line(prior_ell, { x: "x", y: "y", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(post_ell, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2 }),
                Plot.arrow([dir], { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#147a68", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={
            "prior_pts": [{"x": float(a), "y": float(b)} for a, b in _x[:400]],
            "post_pts": [{"x": float(a), "y": float(b)} for a, b in _e[:400]],
            "prior_ell": [{"x": float(a), "y": float(b)} for a, b in ellipse(_P)],
            "post_ell": [{"x": float(a), "y": float(b)} for a, b in ellipse(_S)],
            "before": [{"x": float(a), "y": float(b)} for a, b in ellipse(_S0)],
            "dir": {"x": float(3.5 * _c[0]), "y": float(3.5 * _c[1])},
        },
        width=340,
        height=340,
    )
    trace_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            x: { domain: [0, 180], ticks: [0, 30, 60, 90, 120, 150, 180], label: "reading direction θ (deg)" },
            y: { domain: [0, 4.5], grid: true, label: "tr Cov(x̂ − x) (m²)" },
            marks: [
                Plot.ruleY([prior], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.ruleX([30], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(rows, { x: "a", y: "t", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot([now], { x: "a", y: "t", fill: "#147a68", r: 6 }),
            ],
        })
        """,
        variables={"rows": [{"a": float(a), "t": float(t)} for a, t in zip(_angles, _tr)], "prior": one1["tr_prior"],
                   "now": {"a": _th, "t": one1["tr_post"]}},
        width=330,
        height=340,
    )
    mo.vstack(
        [
            one,
            mo.hstack([ell_plot, trace_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Gain $K = ({one1["K"][0]:.3f},\ {one1["K"][1]:.3f})^\top$. The trace of the covariance falls from {one1["tr_prior"]:.3f} m² (prior) to {one1["tr_post"]:.3f} m².
                Monte Carlo with 20,000 seeded draws: trace {one1["mc_tr"]:.3f} m², largest correlation of the error with $y$ {one1["corr"]:.3f}.
                Left: prior errors (gray) and MVE errors (blue) with their $2\sigma$ ellipses; the teal arrow is the reading direction.
                Dashed gray: the MVE ellipse before your last drag. Right: the trace for every direction; the dotted line is the prior.
                """
            ),
        ],
        gap=0.6,
    )
    return (one1,)


@app.cell(hide_code=True)
def _(mo, one1):
    mo.md(rf"""
    **Analogy.** You know your position on a long street to within a block, but your side of the street exactly.
    A house number helps a lot. Asking which side of the street you are on helps almost nothing.

    **Do.** Predict first, then drag to check:

    1. Turn the reading to 30°, along the corridor. What happens to the blue ellipse?
    2. Turn it to 120°, across the corridor. How much does the trace drop now?
    3. Make the reading noisy, with $\sigma_\varepsilon = 3$ m. Does the best direction change?

    **Observe.** The best direction is {one1["best"]:.0f}°, the long axis of the prior, with a trace of {one1["best_tr"]:.3f} m².
    A reading shrinks the ellipse only along its own direction. So it pays to measure where the prior is weakest.
    The error is uncorrelated with the reading (sample correlation {one1["corr"]:.3f}), as the projection theorem demands.
    If the error were correlated with $y$, a multiple of $y$ could still remove some of it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_projection = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_projection])
    return (check_projection,)


@app.cell(hide_code=True)
def _(check_projection, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_projection.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. MVE and BLUE: what the prior adds

    Section 1 used a prior. BLUE in [notebook 03](03_blue_weighted_least_squares.py) used none. How do the two relate?
    The matrix inversion lemma turns the MVE covariance into the information form $(P^{-1} + C^\top Q^{-1} C)^{-1}$.
    The prior information $P^{-1}$ and the reading information $C^\top Q^{-1} C$ add.
    BLUE uses the readings alone: its covariance is $(C^\top Q^{-1} C)^{-1}$. It needs at least as many independent readings as unknowns.
    MVE needs only $C P C^\top + Q > 0$. As the prior fades ($P^{-1} \to 0$), MVE becomes BLUE (textbook Remark 5.28, page 97).
    Below, $P$ is the prior of section 1 times a scale $s$. The readings point along 0°, 75°, 140° and 30°, each with a std of 0.3 m.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    fade = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"P &= 10^{\note{qq}{\tangle{q}}} \cdot P_0 \\"
                r"m &= \note{mm}{\tangle{m}}\ \text{readings}"
                r"\end{aligned}"
            ),
            parameters={
                "q": {"value": 0.0, "min_value": -2.0, "max_value": 4.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "m": {"value": 2, "min_value": 1, "max_value": 4, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"qq": "log10 of the prior scale s", "mm": "number of readings"},
            theme="light",
        )
    )
    return (fade,)


@app.cell(hide_code=True)
def _(ObservablePlot, fade, mo):
    _q, _m = fade.values["q"], int(round(fade.values["m"]))
    _q0, _m0 = fade.committed_values["q"], int(round(fade.committed_values["m"]))
    _C, _Q = reading_set(_m)
    _B = blue_cov(_C, _Q)
    _qs = np.arange(-2.0, 4.01, 0.1)
    _mve_tr = [float(np.trace(mve(_C, prior_cov(10.0 ** q), _Q)[1])) for q in _qs]
    _C0, _Q00 = reading_set(_m0)
    _mve_tr0 = [float(np.trace(mve(_C0, prior_cov(10.0 ** q), _Q00)[1])) for q in _qs]
    _S = mve(_C, prior_cov(10.0 ** _q), _Q)[1]
    fade2 = {"mve": float(np.trace(_S)), "blue": None if _B is None else float(np.trace(_B)),
             "prior": float(np.trace(prior_cov(10.0 ** _q)))}
    _power = 'const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);'
    curve_plot = ObservablePlot(
        _power + """
        return Plot.plot({
            width, height, marginLeft: 50,
            x: { domain: [-2, 4], label: "q = log10 of the prior scale s" },
            y: { type: "log", domain: [1e-3, 1e5], ticks: [1e-3, 1e-1, 10, 1e3, 1e5], tickFormat: power, grid: true, label: "tr Cov (m²)" },
            color: { legend: true, domain: ["prior alone", "BLUE", "MVE"], range: ["#888888", "#222222", "#246bce"] },
            marks: [
                Plot.line(prior, { x: "q", y: "t", stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(blue, { x: "q", y: "t", stroke: "#222222", strokeWidth: 1.5 }),
                Plot.line(before, { x: "q", y: "t", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "q", y: "t", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot([now], { x: "q", y: "t", fill: "#246bce", r: 6 }),
            ],
        });
        """,
        variables={
            "rows": [{"q": float(q), "t": t} for q, t in zip(_qs, _mve_tr)],
            "before": [{"q": float(q), "t": t} for q, t in zip(_qs, _mve_tr0)],
            "prior": [{"q": float(q), "t": float(np.trace(prior_cov(10.0 ** q)))} for q in _qs],
            "blue": [] if _B is None else [{"q": float(q), "t": fade2["blue"]} for q in (-2.0, 4.0)],
            "now": {"q": _q, "t": fade2["mve"]},
        },
        width=380,
        height=320,
    )
    _lim = float(min(max(2.5 * math.sqrt(max(fade2["prior"], 1e-6)), 0.5), 6.0))
    _ells = [{"x": float(a), "y": float(b), "kind": "prior"} for a, b in ellipse(prior_cov(10.0 ** _q))]
    if _B is not None:
        _ells += [{"x": float(a), "y": float(b), "kind": "BLUE"} for a, b in ellipse(_B)]
    _ells += [{"x": float(a), "y": float(b), "kind": "MVE"} for a, b in ellipse(_S)]
    _dirs = [{"x": float(1.2 * _lim * c[0]), "y": float(1.2 * _lim * c[1])} for c in _C]
    shape_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, inset: 6,
            x: { domain: [-lim, lim], label: "east error (m)" },
            y: { domain: [-lim, lim], grid: true, label: "north error (m)" },
            color: { legend: true, domain: ["prior", "BLUE", "MVE"], range: ["#888888", "#222222", "#246bce"] },
            marks: [
                Plot.arrow(dirs, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#147a68", strokeWidth: 1.5, clip: true }),
                Plot.line(ells, { x: "x", y: "y", z: "kind", stroke: "kind", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={"ells": _ells, "dirs": _dirs, "lim": _lim},
        width=300,
        height=320,
    )
    _blue_text = (rf"BLUE {fade2['blue']:.4f} m²" if _B is not None
                  else rf"BLUE does not exist with $m = 1$ reading for 2 unknowns")
    mo.vstack(
        [
            fade,
            mo.hstack([curve_plot, shape_plot], justify="start", gap=1),
            mo.md(
                rf"""
                At $s = {sci(10.0 ** _q)}$ with $m = {_m}$: prior alone ${sci(fade2["prior"])}$ m², MVE ${sci(fade2["mve"])}$ m², {_blue_text}.
                Left: the trace of each covariance against the prior scale; dashed gray is MVE before your last drag.
                Right: the $2\sigma$ ellipses now, and the reading directions (teal arrows).
                """
            ),
        ],
        gap=0.6,
    )
    return (fade2,)


@app.cell(hide_code=True)
def _(fade, fade2, mo):
    _gap = ("no BLUE exists with one reading" if fade2["blue"] is None
            else f"MVE is {100 * (1 - fade2['mve'] / fade2['blue']):.1f} % below BLUE")
    mo.md(rf"""
    **Analogy.** A navigator with a good dead-reckoning plot needs fewer star sightings than one who starts from nothing.
    With no plot at all, the sightings alone must fix the position.

    **Do.** Predict first, then drag to check:

    1. Set one reading. Where does the MVE ellipse stay wide?
    2. Raise the prior scale to $10^4$. Which curve does MVE approach?
    3. Shrink the prior to $10^{{-2}}$. Do the readings still matter?

    **Observe.** The MVE curve lies below both the prior and BLUE for every scale. Here {_gap}.
    With one reading MVE still works: the prior covers the direction that the reading does not see.
    As $s$ grows, MVE meets the BLUE line; as $s$ shrinks, it follows the prior. Now $m = {int(round(fade.values["m"]))}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_prior = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_prior])
    return (check_prior,)


@app.cell(hide_code=True)
def _(check_prior, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_prior.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: MVE from the normal equations": mo.md(r"""
            Why one unknown at a time? The projection theorem (T1) works on one vector, and the rows of $K$ stack afterwards.
            Fix one unknown $x_i$. Its estimate is $\hat x_i = \sum_j \alpha_j y_j$, the projection of $x_i$ on the span of the readings.
            The normal equations read $G\alpha = \beta$ with $G_{jk} = E[y_j y_k]$ and $\beta_j = E[y_j x_i]$.
            Insert $y = Cx + \varepsilon$, use linearity (T3) and $E[\varepsilon x^\top] = 0$: $G = C P C^\top + Q$ and $\beta = C P e_i$.
            So $\alpha^\top = e_i^\top P C^\top G^{-1}$. Stack the rows for all $i$: $K = P C^\top (C P C^\top + Q)^{-1}$.
            The readings are independent vectors in this space exactly when $G > 0$; that is the only condition.
            Test: `test_projection_gain_matches_monte_carlo_gram_matrices` builds $G$ and $\beta$ from samples.
            Source: textbook pages 94 to 96.
            """),
            "Derivation: the error covariance and the Pythagoras rule": mo.md(r"""
            Why compute the covariance? It says what the reading is worth, and it shows why no other gain wins.
            The error is $\hat x - x = (KC - I)\,x + K\varepsilon$, so its covariance is $(KC - I)P(KC - I)^\top + KQK^\top$.
            With the MVE gain this simplifies to $P - KCP = P - PC^\top G^{-1} CP$: the Schur complement of $G$ in the joint covariance of $(x, y)$.
            For any other gain $K + D$ the trace grows by exactly $\operatorname{tr}(D\,G\,D^\top) \ge 0$. The cross term vanishes, because the error is orthogonal to $y$.
            Tests: `test_error_is_orthogonal_to_every_reading`, `test_error_covariance_matches_monte_carlo`, `test_mve_beats_every_other_linear_gain`.
            Source: textbook Theorem 5.27 (page 96) and Remark 5.28 (page 97).
            """),
            "Derivation: information form and the limit BLUE": mo.md(r"""
            Why the information form? It shows the prior and the readings as two terms that add, so the prior can fade.
            The matrix inversion lemma gives $P - PC^\top (CPC^\top + Q)^{-1} CP = (P^{-1} + C^\top Q^{-1} C)^{-1}$ when $P > 0$ and $Q > 0$.
            Replace $P$ by $sP$. As $s \to \infty$, $(sP)^{-1} \to 0$ and the covariance tends to $(C^\top Q^{-1} C)^{-1}$, the BLUE covariance.
            Tests: `test_information_form_equals_covariance_form`, `test_mve_tends_to_blue_as_the_prior_fades`, `test_one_reading_is_enough_for_mve_but_not_for_blue`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 3. Teach back

            **Teach back.** The Kalman filter update is $\hat x^+ = \bar x + K(y - C\bar x)$ with $K = \bar P C^\top (C\bar P C^\top + Q)^{-1}$.
            Explain why this is the MVE of this notebook, although the state mean $\bar x$ is not zero.
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Apply MVE to the deviations. The state error $x - \bar x$ has mean 0 and covariance $\bar P$.
            The reading deviation $y - C\bar x = C(x - \bar x) + \varepsilon$ has mean 0.
            MVE on these deviations gives $\hat x^+ - \bar x = K\,(y - C\bar x)$ with the gain above, and the covariance $\bar P - KC\bar P$.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read Theorem 5.27 of the ROB 501 textbook (page 96).
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 4. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
