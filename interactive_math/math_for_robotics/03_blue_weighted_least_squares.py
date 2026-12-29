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
def wall_normals(n_glass):
    """Unit normals of the walls that the lidar sees: 2 concrete walls (0 and 120 deg), then n_glass glass walls.

    The glass walls spread evenly around the robot, starting at 15 deg. Returns (C, is_glass): one row n_i^T per wall.
    """
    angles = [0.0, 120.0] + [15.0 + 360.0 * k / n_glass for k in range(n_glass)]
    C = np.array([[math.cos(math.radians(a)), math.sin(math.radians(a))] for a in angles])
    return C, np.array([False, False] + [True] * n_glass)


@app.function
def noise_cov(is_glass, sigma_c, sigma_g):
    """Q = E[eps eps^T]: independent readings, std sigma_c on concrete and sigma_g on glass."""
    return np.diag(np.where(is_glass, sigma_g, sigma_c) ** 2)


@app.function
def wls_gain(C, W):
    """K = (C^T W C)^-1 C^T W: the weighted least-squares estimate x_hat = K y. Unbiased: K C = I."""
    return np.linalg.solve(C.T @ W @ C, C.T @ W)


@app.function
def blue_gain(C, Q):
    """The best linear unbiased estimator: K = (C^T Q^-1 C)^-1 C^T Q^-1 (textbook Theorem 5.22)."""
    return wls_gain(C, np.linalg.inv(Q))


@app.function
def estimator_cov(K, Q):
    """Covariance of the error of x_hat = K y when K C = I: x_hat - x = K eps, so E[...] = K Q K^T."""
    return K @ Q @ K.T


@app.function
def glass_weights(is_glass, w):
    """W = diag(1 on concrete, w on glass): one number decides how much the glass readings count."""
    return np.diag(np.where(is_glass, w, 1.0))


@app.function
def estimate_errors(K, Q, n_runs, seed):
    """x_hat - x = K eps for n_runs seeded noise draws. Rows: one error vector (m) per run."""
    eps = np.random.default_rng(seed).normal(size=(n_runs, Q.shape[0])) * np.sqrt(np.diag(Q))
    return eps @ K.T


@app.function
def ellipse(cov, k=2.0, n=90):
    """Points of the k-sigma ellipse of a 2 x 2 covariance, centered at 0."""
    lam, vec = np.linalg.eigh(cov)
    s = np.linspace(0.0, 2.0 * math.pi, n)
    return (vec @ (k * np.sqrt(np.maximum(lam, 0.0))[:, None] * np.vstack([np.cos(s), np.sin(s)]))).T


@app.function
def variance_curve(C, Q, is_glass, qs):
    """tr Cov of the WLS estimate for the glass weights w = 10^q, q in qs."""
    return np.array([np.trace(estimator_cov(wls_gain(C, glass_weights(is_glass, 10.0 ** q)), Q)) for q in qs])


@app.function
def sci(value, digits=2):
    """A number as LaTeX for the live text: 0, plain for 0.001 <= |v| < 1000, else m \\times 10^{k}."""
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
        ("When is a linear estimate $x_{\\mathrm{hat}}$ = K y of x in y = C x + eps unbiased for every x?",
         "Exactly when K C = I. Then $x_{\\mathrm{hat}}$ - x = K eps, and E[eps] = 0 gives E[$x_{\\mathrm{hat}}$ - x] = 0."),
        ("Write the BLUE and its error covariance.",
         "K = ($C^{\\top}$ $Q^{-1}$ C)${}^{-1}$ $C^{\\top}$ $Q^{-1}$ with Q = E[eps $\\epsilon^{\\top}$]. The error covariance is ($C^{\\top}$ $Q^{-1}$ C)${}^{-1}$."),
        ("How are weighted least squares and BLUE related?",
         "They are the same estimate when the weight matrix is the information matrix W = $Q^{-1}$. "
         "A weight W means a silent noise model Q = $W^{-1}$."),
        ("Why can no unbiased linear estimator beat BLUE?",
         "Every unbiased K is $K_{\\mathrm{BLUE}}$ plus a part D with D C = 0. In the inner product <A, B> = tr(A Q $B^{\\top}$) that part "
         "is orthogonal to $K_{\\mathrm{BLUE}}$, so the variances add: tr(K Q $K^{\\top}$) = tr($K_{B}$ Q $K_{B}^{\\top}$) + tr(D Q $D^{\\top}$)."),
        ("Does the best weight of a noisy sensor depend on how many readings it gives?",
         "No. Each reading gets the weight 1/$\\sigma^{2}$ of its own noise. The count changes the result, not the weight."),
        ("How did ROB 501 derive BLUE from a least-squares problem?",
         "Each row $k_{i}$ of K minimizes $k_{i}$ Q $k_{i}^{\\top}$ subject to $C^{\\top}$ $k_{i}^{\\top}$ = $e_{i}$: an underdetermined minimum-norm "
         "problem, solved by the projection theorem."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Expectation is linear",
         r"Expectation is linear: $E[K\varepsilon + b] = K\,E[\varepsilon] + b$ for every fixed matrix $K$ and vector $b$."),
        ("T2", "Covariance through a linear map",
         r"If $\varepsilon$ has the covariance $Q$, then $K\varepsilon$ has the covariance $K\,Q\,K^\top$, for every fixed matrix $K$."),
        ("T3", "Pythagoras in every inner product",
         r"In every inner product space, orthogonal $u$ and $v$ satisfy $\lVert u + v\rVert^2 = \lVert u\rVert^2 + \lVert v\rVert^2$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("U", "Unbiased means K C = I", ["T1"]),
        ("V", "Error covariance is K Q Kᵀ", ["U", "T2"]),
        ("B", "BLUE weighs by inverse variance", ["V"]),
        ("D", "Any unbiased gain: BLUE plus D", ["U", "B"]),
        ("P", "Variances add, so BLUE wins", ["D", "T3"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A reading has the variance 4. What is the variance of 3 times the reading?",
         "36", ["12", "6"],
         r"A linear map scales a variance by the square of the factor: $3^2 \cdot 4 = 36$. "
         "The answer 12 scales the variance like a mean, and 6 is the new standard deviation. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "C has 6 rows and 2 columns. Which system does plain least squares solve for x?",
         "CᵀC x = Cᵀy", ["C x = y", "C Cᵀ x = y"],
         r"$C x = y$ has 6 equations for 2 unknowns, and the noise makes them disagree. "
         r"The normal equations $C^\top C\,x = C^\top y$ pick the $x$ with the smallest squared error. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        ("footing", "u and v are orthogonal, with lengths 3 and 4. What is the length of u + v?",
         "5", ["7", "25", "1"],
         r"Pythagoras: $\lVert u + v\rVert^2 = 9 + 16 = 25$, so the length is 5. The answer 7 adds the lengths as if $u$ and $v$ were parallel. "
         "If this was new, read [The projection theorem](01_projection_theorem.py), section 1."),
        (1, "You make the glass noise equal to the concrete noise. How do BLUE and plain least squares compare?",
         "They give the same estimate", ["BLUE is still better", "Plain least squares is better"],
         r"With $\sigma_c = \sigma_g$, $Q^{-1}$ is a multiple of $I$, and the multiple cancels in $(C^\top Q^{-1} C)^{-1} C^\top Q^{-1}$. "
         r"The answer 'BLUE is still better' forgets that BLUE is least squares with the weight $W = Q^{-1}$."),
        (1, "Two readings of one position have the noise std 1 cm and 2 cm. "
            "Which weight does BLUE give the second reading, relative to the first?",
         "1/4", ["1/2", "2", "4"],
         r"BLUE weighs each reading by $1/\sigma^2$: $1/4$ against $1/1$. The gain is $(0.8, 0.2)$. "
         r"The answer 1/2 weighs by $1/\sigma$, a standard deviation in place of a variance."),
        (2, "You add more glass walls. What happens to the best glass weight w?",
         "It stays the same", ["It grows with the count", "It shrinks with the count"],
         r"Each reading gets the weight $1/\sigma^2$ of its own noise. With $\sigma_c = 0.02$ m and $\sigma_g = 0.15$ m, "
         r"$q^* = \log_{10}(\sigma_c^2/\sigma_g^2) = -1.75$ for every count. The count changes the result, not the weight."),
        (2, "With 4 glass walls, plain least squares has tr Cov = 109.54 cm² and BLUE has 10.07 cm². "
            "What is the detour tr(D Q Dᵀ)?",
         "99.47 cm²", ["119.61 cm²", "53.18 cm²"],
         r"The variances add (T3): $109.54 = 10.07 + 99.47$. "
         r"The answer 119.61 adds the two traces. The answer 53.18 subtracts the standard deviations, $(\sqrt{109.54} - \sqrt{10.07})^2$."),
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
def test_blue_is_unbiased():
    for n_glass in (1, 4, 9):
        C, glass = wall_normals(n_glass)
        K = blue_gain(C, noise_cov(glass, 0.02, 0.15))
        assert np.allclose(K @ C, np.eye(2), atol=1e-12)


@app.function
def test_blue_covariance_matches_a_monte_carlo_run():
    # 40,000 seeded draws: each sample variance has a relative standard error near 0.7 %. The 4 % tolerance is about
    # 5.6 standard errors, so a correct formula fails with a probability below 1e-6.
    C, glass = wall_normals(4)
    Q = noise_cov(glass, 0.02, 0.15)
    K = blue_gain(C, Q)
    errs = estimate_errors(K, Q, 40_000, seed=1)
    assert np.allclose(np.cov(errs.T), np.linalg.inv(C.T @ np.linalg.inv(Q) @ C), rtol=0.04, atol=1e-7)


@app.function
def test_gauss_markov_difference_is_positive_semidefinite():
    # Seeded random geometries and noise levels: deterministic.
    rng = np.random.default_rng(2)
    for _ in range(20):
        C = rng.normal(size=(7, 2))
        Q = np.diag(rng.uniform(0.01, 1.0, 7) ** 2)
        ols = estimator_cov(wls_gain(C, np.eye(7)), Q)
        best = estimator_cov(blue_gain(C, Q), Q)
        assert np.min(np.linalg.eigvalsh(ols - best)) > -1e-15


@app.function
def test_best_glass_weight_is_the_inverse_variance_ratio():
    for n_glass, sc, sg in [(4, 0.02, 0.15), (9, 0.05, 0.08), (2, 0.03, 0.3)]:
        C, glass = wall_normals(n_glass)
        qs = np.linspace(-5.0, 2.0, 70_001)                    # brute force over the weight, step 1e-4 in log10
        q_best = qs[np.argmin(variance_curve(C, noise_cov(glass, sc, sg), glass, qs))]
        assert abs(q_best - math.log10(sc ** 2 / sg ** 2)) < 2e-3


@app.function
def test_variances_add_in_the_q_inner_product():
    C, glass = wall_normals(5)
    Q = noise_cov(glass, 0.02, 0.15)
    KB = blue_gain(C, Q)
    for w in (1.0, 0.1, 1e-3):
        K = wls_gain(C, glass_weights(glass, w))
        D = K - KB
        assert np.allclose(D @ C, 0.0, atol=1e-12)
        assert abs(np.trace(K @ Q @ K.T) - np.trace(KB @ Q @ KB.T) - np.trace(D @ Q @ D.T)) < 1e-15


@app.function
def test_blue_rows_solve_the_minimum_norm_problems():
    # Independent route: the Lagrange (KKT) system of min k Q k^T subject to C^T k^T = e_i, one row at a time.
    C, glass = wall_normals(4)
    Q = noise_cov(glass, 0.02, 0.15)
    m = C.shape[0]
    kkt = np.block([[2.0 * Q, C], [C.T, np.zeros((2, 2))]])
    for i in range(2):
        rhs = np.concatenate([np.zeros(m), np.eye(2)[i]])
        assert np.allclose(np.linalg.solve(kkt, rhs)[:m], blue_gain(C, Q)[i], atol=1e-12)


@app.function
def test_quiz_answers():
    # Footing: the variance of 3 times a reading, the normal equations, Pythagoras.
    assert estimator_cov(np.array([[3.0]]), np.array([[4.0]]))[0, 0] == 36.0
    C, glass = wall_normals(4)
    y = C @ np.array([0.3, -0.2]) + np.array([0.01, -0.02, 0.05, 0.0, -0.04, 0.03])
    assert np.allclose(np.linalg.solve(C.T @ C, C.T @ y), np.linalg.lstsq(C, y, rcond=None)[0], atol=1e-12)
    assert math.hypot(3.0, 4.0) == 5.0
    # Section 1: equal noise makes BLUE plain least squares; two readings with std 1 and 2 get the gain (0.8, 0.2).
    assert np.allclose(blue_gain(C, noise_cov(glass, 0.05, 0.05)), wls_gain(C, np.eye(len(C))), atol=1e-12)
    K = blue_gain(np.array([[1.0], [1.0]]), np.diag([1.0, 4.0]))
    assert np.allclose(K, [[0.8, 0.2]], atol=1e-12) and abs(K[0, 1] / K[0, 0] - 0.25) < 1e-12
    # Section 2: the best log weight is -1.75 for 2 and 9 glass walls; the traces of the quiz (cm^2).
    assert abs(math.log10(0.02 ** 2 / 0.15 ** 2) + 1.75) < 1e-3
    qs = np.linspace(-3.0, 0.0, 30_001)
    for n_glass in (2, 9):
        Cn, gn = wall_normals(n_glass)
        assert abs(qs[np.argmin(variance_curve(Cn, noise_cov(gn, 0.02, 0.15), gn, qs))] + 1.75) < 2e-3
    Q = noise_cov(glass, 0.02, 0.15)
    KB, KL = blue_gain(C, Q), wls_gain(C, np.eye(len(C)))
    ls, best, detour = (1e4 * float(np.trace(M @ Q @ M.T)) for M in (KL, KB, KL - KB))
    assert abs(ls - 109.54) < 0.005 and abs(best - 10.07) < 0.005 and abs(detour - 99.47) < 0.005
    assert abs(ls + best - 119.61) < 0.01 and abs((math.sqrt(ls) - math.sqrt(best)) ** 2 - 53.18) < 0.005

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
    return DATA, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Weighted least squares and BLUE: trust each sensor by its noise

    A robot finds its position from lidar distances to the walls of a room.
    In this room the concrete walls give clean readings and the glass walls give noisy ones.
    Plain least squares trusts every reading the same.
    The best linear unbiased estimator (BLUE) weighs each reading by the inverse of its noise variance.

    | Where this idea lives in the repository | File |
    |---|---|
    | Edge errors weighted by information matrices in graph SLAM | [`mobile_robotics/lecture16_graph_slam/solution.py`](../../mobile_robotics/lecture16_graph_slam/solution.py) |
    | Information-weighted errors in a pose graph | [`robotics/11_pose_graph.py`](../robotics/11_pose_graph.py) |
    | The 1D case: the Kalman gain blends two noisy opinions | [`robotics/06_kalman_1d.py`](../robotics/06_kalman_1d.py) |
    | Covariance ellipses and the Mahalanobis distance | [`foundations/05_gaussians.py`](../foundations/05_gaussians.py) |
    | Weighted least squares, one reading at a time | [`02_recursive_least_squares.py`](02_recursive_least_squares.py) |

    Notation: wall $i$ has the unit normal $n_i$. We subtract the known wall offset, so the reading is $y_i = n_i^\top x + \varepsilon_i$.
    Stacked: $y = C x + \varepsilon$ with $E[\varepsilon] = 0$ and $E[\varepsilon \varepsilon^\top] = Q$. The unknown $x$ is the position, not a random vector.

    Source: ROB 501, Mathematics for Robotics, University of Michigan ([course repository](https://github.com/michiganrobotics/rob501)).
    The textbook by J. Grizzle (2022) states BLUE as Theorem 5.22 (page 93).
    Remark 5.23 (page 94) compares it with weighted least squares.
    Lectures 14 and 15 of the 2018 notes cover the same material.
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
    ## 1. BLUE weighs each reading by its information

    Plain least squares trusts a glass reading as much as a concrete one. Can another gain $K$ do better?
    First, which gains are fair? A linear estimate $\hat x = K y$ is unbiased for every position $x$ exactly when $K C = I$ (T1).
    Then the error is $\hat x - x = K\varepsilon$, and its covariance is $K Q K^\top$ (T2).
    Among the fair gains, take the one with the smallest total variance. BLUE is that gain: $K = (C^\top Q^{-1} C)^{-1} C^\top Q^{-1}$.
    Its error covariance is $(C^\top Q^{-1} C)^{-1}$. Plain least squares uses $K = (C^\top C)^{-1} C^\top$ instead.
    BLUE is weighted least squares with the weight $W = Q^{-1}$, the information matrix of the noise.
    Source: textbook Claim 5.21 and Theorem 5.22 (pages 92 and 93).
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    noise = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"Q &= \operatorname{diag}(\note{sc}{\tangle{sc}}^2 \cdot I_2,\ \note{sg}{\tangle{sg}}^2 \cdot I_4)\ \text{m}^2 \\"
                r"\hat x &= (C^\top Q^{-1} C)^{-1} C^\top Q^{-1} y"
                r"\end{aligned}"
            ),
            parameters={
                "sc": {"value": 0.02, "min_value": 0.005, "max_value": 0.2, "step": 0.005, "digits": 3, "color": UNCERTAINTY},
                "sg": {"value": 0.15, "min_value": 0.005, "max_value": 0.5, "step": 0.005, "digits": 3, "color": UNCERTAINTY},
            },
            notes={"sc": "noise of a concrete wall (m)", "sg": "noise of a glass wall (m)"},
            theme="light",
        )
    )
    return (noise,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, noise):
    _v, _v0 = noise.values, noise.committed_values
    _C, _glass = wall_normals(4)
    _Q = noise_cov(_glass, _v["sc"], _v["sg"])
    _Q0 = noise_cov(_glass, _v0["sc"], _v0["sg"])
    _ols, _blue = wls_gain(_C, np.eye(len(_C))), blue_gain(_C, _Q)
    cov1 = {"ols": estimator_cov(_ols, _Q), "blue": estimator_cov(_blue, _Q)}
    _blue0 = estimator_cov(blue_gain(_C, _Q0), _Q0)
    _e_ols, _e_blue = 100.0 * estimate_errors(_ols, _Q, 300, 3), 100.0 * estimate_errors(_blue, _Q, 300, 3)
    _walls = []
    for _i, (_n, _g) in enumerate(zip(_C, _glass)):
        _mid, _along = 2.0 * _n, np.array([-_n[1], _n[0]])
        _walls.append({"x1": float(_mid[0] - 1.4 * _along[0]), "y1": float(_mid[1] - 1.4 * _along[1]),
                       "x2": float(_mid[0] + 1.4 * _along[0]), "y2": float(_mid[1] + 1.4 * _along[1]),
                       "kind": "glass" if _g else "concrete"})
    room_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, inset: 10,
            x: { domain: [-3.2, 3.2], label: "east (m)" },
            y: { domain: [-3.2, 3.2], label: "north (m)" },
            color: { legend: true, domain: ["concrete", "glass"], range: ["#444444", "#147a68"] },
            marks: [
                Plot.link(walls, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "kind", strokeWidth: 4, clip: true }),
                Plot.dot([{ x: 0, y: 0 }], { x: "x", y: "y", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"walls": _walls},
        width=260,
        height=280,
    )
    _lim = float(max(3.0 * np.sqrt(np.max(np.linalg.eigvalsh(cov1["ols"]))) * 100.0, 0.5))
    cloud_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-lim, lim], label: "east error (cm)" },
            y: { domain: [-lim, lim], grid: true, label: "north error (cm)" },
            color: { legend: true, domain: ["plain least squares", "BLUE"], range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.dot(ols, { x: "x", y: "y", fill: "#b45b1b", r: 1.6, fillOpacity: 0.5 }),
                Plot.dot(blue, { x: "x", y: "y", fill: "#246bce", r: 1.6, fillOpacity: 0.6 }),
                Plot.line(ell0, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(ellOls, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.line(ellBlue, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={
            "lim": _lim,
            "ols": [{"x": float(a), "y": float(b)} for a, b in _e_ols],
            "blue": [{"x": float(a), "y": float(b)} for a, b in _e_blue],
            "ellOls": [{"x": float(a), "y": float(b)} for a, b in 100.0 * ellipse(cov1["ols"])],
            "ellBlue": [{"x": float(a), "y": float(b)} for a, b in 100.0 * ellipse(cov1["blue"])],
            "ell0": [{"x": float(a), "y": float(b)} for a, b in 100.0 * ellipse(_blue0)],
        },
        width=380,
        height=330,
    )
    _std = {k: 100.0 * math.sqrt(np.trace(c)) for k, c in cov1.items()}
    mo.vstack(
        [
            noise,
            mo.hstack([room_plot, cloud_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Total error std $\sqrt{{\operatorname{{tr}}\,\mathrm{{Cov}}}}$: plain least squares {_std["ols"]:.2f} cm, BLUE {_std["blue"]:.2f} cm.
                Left: the room; two concrete walls (gray) and four glass walls (teal) around the robot (blue).
                Right: the errors of 300 seeded scans and the $2\sigma$ ellipses from the formulas.
                The dashed gray ellipse is BLUE before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (cov1,)


@app.cell(hide_code=True)
def _(cov1, mo, noise):
    _gap = np.linalg.eigvalsh(cov1["ols"] - cov1["blue"])
    _ratio = math.sqrt(np.trace(cov1["ols"]) / np.trace(cov1["blue"]))
    _v = noise.values
    mo.md(rf"""
    **Analogy.** Two witnesses describe a car. One stood next to it, the other saw it from far away.
    You do not ignore the far witness, but you give the near one more say.

    **Do.** Predict first, then drag to check:

    1. Make the glass noise equal to the concrete noise. Which cloud is smaller now?
    2. Make the glass walls ten times noisier. Does the BLUE ellipse grow much?
    3. Make the concrete walls the noisy ones. Which estimator follows the glass walls now?

    **Observe.** Plain least squares has {_ratio:.2f} times the error std of BLUE here.
    The eigenvalues of $\mathrm{{Cov}}_{{\text{{LS}}}} - \mathrm{{Cov}}_{{\text{{BLUE}}}}$ are ${10000 * _gap[0]:.3f}$ and ${10000 * _gap[1]:.3f}$ cm².
    Both are zero or above, for every pair of noise levels: no direction gets worse.
    With $\sigma_c = \sigma_g = {_v["sc"]:.3f}$ m both clouds would agree, because then $Q^{{-1}}$ is a multiple of $I$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_blue = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_blue])
    return (check_blue,)


@app.cell(hide_code=True)
def _(check_blue, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_blue.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Every unbiased estimator is BLUE plus a part that $C$ cannot see

    Section 1 says that no unbiased gain beats BLUE. Why must that hold? Test it against a whole family of rivals.
    Give each glass reading the weight $w$ and each concrete reading the weight 1.
    The estimate $K_w = (C^\top W C)^{-1} C^\top W$ is unbiased for every $w$.
    So $D = K_w - K_{\text{BLUE}}$ satisfies $D\,C = 0$. Measure matrices with the inner product $\langle A, B\rangle_Q = \operatorname{tr}(A\,Q\,B^\top)$.
    In it, $D$ is orthogonal to $K_{\text{BLUE}}$. Pythagoras (T3) makes the variances add like the sides of a right triangle:
    $\operatorname{tr}(K_w Q K_w^\top) = \operatorname{tr}(K_B Q K_B^\top) + \operatorname{tr}(D Q D^\top)$.
    ROB 501 derives BLUE this way, row by row, as a minimum-norm problem (textbook pages 92 and 93).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    sweep = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"W &= \operatorname{diag}(1, 1, w, \dots, w),\quad w = 10^{\note{qq}{\tangle{q}}} \\"
                r"&\text{glass readings: } \note{ng}{\tangle{ng}}"
                r"\end{aligned}"
            ),
            parameters={
                "q": {"value": 0.0, "min_value": -4.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "ng": {"value": 4, "min_value": 1, "max_value": 12, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"qq": "log10 of the glass weight", "ng": "number of glass walls"},
            theme="light",
        )
    )
    return (sweep,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sweep):
    _q, _ng = sweep.values["q"], int(round(sweep.values["ng"]))
    _q0, _ng0 = sweep.committed_values["q"], int(round(sweep.committed_values["ng"]))
    _sc, _sg = 0.02, 0.15
    _C, _glass = wall_normals(_ng)
    _Q = noise_cov(_glass, _sc, _sg)
    _qs = np.linspace(-4.0, 1.0, 101)
    _curve = 1e4 * variance_curve(_C, _Q, _glass, _qs)
    _C0, _glass0 = wall_normals(_ng0)
    _curve0 = 1e4 * variance_curve(_C0, noise_cov(_glass0, _sc, _sg), _glass0, _qs)
    _KB = blue_gain(_C, _Q)
    _Kw = wls_gain(_C, glass_weights(_glass, 10.0 ** _q))
    _D = _Kw - _KB
    pyth2 = {"w": 1e4 * float(np.trace(_Kw @ _Q @ _Kw.T)), "blue": 1e4 * float(np.trace(_KB @ _Q @ _KB.T)),
             "d": 1e4 * float(np.trace(_D @ _Q @ _D.T)), "q_star": math.log10(_sc ** 2 / _sg ** 2),
             "dc": float(np.max(np.abs(_D @ _C))), "ols": 1e4 * float(np.trace(estimator_cov(wls_gain(_C, np.eye(len(_C))), _Q)))}
    sweep_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 55,
            x: { domain: [-4, 1], label: "q = log10 of the glass weight w" },
            y: { type: "log", grid: true, label: "tr Cov of the estimate (cm²)" },
            marks: [
                Plot.ruleX([qstar], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "q", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "q", y: "v", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot([now], { x: "q", y: "v", fill: "#a23b78", r: 6 }),
                Plot.dot([best], { x: "q", y: "v", stroke: "#246bce", r: 7, strokeWidth: 2 }),
                Plot.text([best], { x: "q", y: "v", text: () => "BLUE", dy: 16, fill: "#246bce" }),
            ],
        })
        """,
        variables={
            "rows": [{"q": float(a), "v": float(b)} for a, b in zip(_qs, _curve)],
            "before": [{"q": float(a), "v": float(b)} for a, b in zip(_qs, _curve0)],
            "now": {"q": _q, "v": pyth2["w"]},
            "best": {"q": pyth2["q_star"], "v": pyth2["blue"]},
            "qstar": pyth2["q_star"],
        },
        width=560,
        height=300,
    )
    mo.vstack(
        [
            sweep,
            sweep_plot,
            mo.md(
                rf"""
                Concrete $\sigma_c = {_sc:.2f}$ m and glass $\sigma_g = {_sg:.2f}$ m, as at the start of section 1.
                With $w = 10^{{{_q:.2f}}}$: $\operatorname{{tr}}(K_w Q K_w^\top) = {pyth2["w"]:.4f}$ cm².
                The right triangle reads ${pyth2["blue"]:.4f} + {pyth2["d"]:.4f} = {pyth2["blue"] + pyth2["d"]:.4f}$ cm².
                The largest entry of $D\,C$ is ${sci(pyth2["dc"])}$. The dotted line marks $q^* = \log_{{10}}(\sigma_c^2/\sigma_g^2) = {pyth2["q_star"]:.2f}$.
                Dashed gray: the curve before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (pyth2,)


@app.cell(hide_code=True)
def _(mo, pyth2):
    mo.md(rf"""
    **Analogy.** Many roads lead to an unbiased answer. The shortest road goes straight down to the BLUE point.
    Every other road adds a sideways detour, and the detour lengths add as squares.

    **Do.** Predict first, then drag to check:

    1. Drag $q$ to the dotted line. What is the size of the detour $\operatorname{{tr}}(D Q D^\top)$ there?
    2. Change the number of glass walls. Does the best $q$ move?
    3. Drag $q$ to $-4$. Which readings does the estimate still use?

    **Observe.** The minimum of the curve sits at $q^* = {pyth2["q_star"]:.2f}$ for every count of glass walls.
    Each reading gets the weight $1/\sigma^2$ of its own noise; the count does not enter.
    At $q = 0$ the estimate is plain least squares, with ${pyth2["ols"]:.4f}$ cm².
    At $q = -4$ the glass readings almost vanish, and the two concrete walls carry the estimate.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_detour = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_detour])
    return (check_detour,)


@app.cell(hide_code=True)
def _(check_detour, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_detour.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: unbiased means $K C = I$": mo.md(r"""
            Why ask for unbiasedness? We want an estimate that is right on average, wherever the robot stands.
            Insert the model: $\hat x - x = K(Cx + \varepsilon) - x = (KC - I)\,x + K\varepsilon$.
            Its mean is $(KC - I)\,x$ by T1, because $E[\varepsilon] = 0$ and $x$ is fixed.
            This must vanish for every $x$; with $x = e_1, e_2$ it gives $KC = I$.
            Then $\hat x - x = K\varepsilon$ and the covariance is $K Q K^\top$ (T2).
            The test `test_blue_is_unbiased` checks $KC = I$; `test_blue_covariance_matches_a_monte_carlo_run` checks the covariance.
            Source: textbook Claim 5.21 (page 92).
            """),
            "Proof idea: the variances add": mo.md(r"""
            Why split $K$ into $K_B$ plus a rest? Pythagoras (T3) then needs only one cross term to vanish.
            Let $K_B$ be BLUE and $K$ any unbiased gain. Put $D = K - K_B$, so $D\,C = 0$.
            The cross term is $\operatorname{tr}(D\,Q\,K_B^\top) = \operatorname{tr}(D\,C\,(C^\top Q^{-1} C)^{-1})$, because $Q\,K_B^\top = C\,(C^\top Q^{-1} C)^{-1}$.
            With $D\,C = 0$ it is zero. So $\operatorname{tr}(K Q K^\top) = \operatorname{tr}(K_B Q K_B^\top) + \operatorname{tr}(D Q D^\top)$.
            The second term is never negative, and it is zero only for $D = 0$.
            The same argument with $v^\top(\cdot)v$ in place of the trace gives $\mathrm{Cov}_K - \mathrm{Cov}_B \succeq 0$.
            Tests: `test_variances_add_in_the_q_inner_product`, `test_gauss_markov_difference_is_positive_semidefinite`.
            """),
            "Derivation: one minimum-norm problem per row": mo.md(r"""
            Why go row by row? Both the total variance and the constraint split into rows, so each row is a small problem.
            The total variance is $\operatorname{tr}(K Q K^\top) = \sum_i k_i Q k_i^\top$ over the rows $k_i$ of $K$.
            The constraint $KC = I$ splits by rows too: $C^\top k_i^\top = e_i$.
            So each row solves its own problem: the smallest $Q$-norm vector on an affine set.
            The answer is $k_i^\top = Q^{-1}C\,(C^\top Q^{-1} C)^{-1} e_i$. Stack the rows to get BLUE.
            The test `test_blue_rows_solve_the_minimum_norm_problems` solves the Lagrange system of each row.
            Source: textbook page 93 and Proposition 3.95 (page 66).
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

            **Teach back.** A teammate sets all weights of a pose graph to 1, because the edges "look about equally good".
            Which noise model did the teammate assume without saying so, and what does it cost?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            A weight matrix $W$ is the information matrix of an assumed noise: $Q = W^{-1}$.
            Weights of 1 assume that every edge has the same noise variance.
            If some edges are much noisier, the estimate is still unbiased, but its variance is larger than BLUE.
            Section 2 shows the extra variance as the detour $\operatorname{tr}(D Q D^\top)$.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and Remark 5.23 of the ROB 501 textbook (page 94).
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
