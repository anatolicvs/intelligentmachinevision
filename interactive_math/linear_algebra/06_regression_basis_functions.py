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
def terrain(x):
    """Our ground height profile (m) along 8 m of a robot path."""
    x = np.asarray(x, dtype=float)
    return 0.3 * np.sin(0.9 * x) + 0.1 * np.sin(2.3 * x + 0.5) + 0.04 * x


@app.function
def lidar_samples(n, sigma, seed=4):
    """n height readings along the path: evenly spaced with a seeded jitter, plus seeded noise sigma (m)."""
    rng = np.random.default_rng(seed)
    h = 8.0 / n
    x = (np.arange(n) + 0.5) * h + rng.uniform(-0.4 * h, 0.4 * h, n)
    return x, terrain(x) + sigma * rng.normal(size=n)


@app.function
def held_out(sigma, n=400, seed=99):
    """Fresh readings at random places in the same stretch: the test set."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.1, 7.9, n)
    return x, terrain(x) + sigma * rng.normal(size=n)


@app.function
def monomials(x, d):
    """The features 1, t, ..., t^d with t = x/4 - 1 in [-1, 1]: scaling keeps the columns apart."""
    t = np.asarray(x, dtype=float) / 4.0 - 1.0
    return np.vander(t, d + 1, increasing=True)


@app.function
def rbf_features(x, M, s):
    """Gaussian bumps exp(-(x - c_j)^2 / (2 s^2)) with M centers c_j evenly spaced over [0, 8] m."""
    c = np.linspace(0.0, 8.0, M)
    return np.exp(-((np.asarray(x, dtype=float)[:, None] - c[None, :]) ** 2) / (2.0 * s * s))


@app.function
def fit_qr(Phi, y, lam=0.0):
    """Least squares (with ridge lam) by QR of the stacked matrix [Phi; sqrt(lam) I]: R w = Q^T [y; 0].

    More unknowns than readings and no ridge: the minimum-norm solution, from the QR of A^T (notebook 05).
    """
    m = Phi.shape[1]
    A = np.vstack([Phi, math.sqrt(lam) * np.eye(m)]) if lam > 0 else Phi
    rhs = np.concatenate([y, np.zeros(m)]) if lam > 0 else y
    if A.shape[0] < m:
        Q, R = np.linalg.qr(A.T)
        return Q @ np.linalg.solve(R.T, rhs)
    Q, R = np.linalg.qr(A)
    return np.linalg.solve(R, Q.T @ rhs)


@app.function
def rms(r):
    """Root mean square of a residual vector."""
    return float(np.sqrt(np.mean(np.asarray(r) ** 2)))


@app.function
def degree_sweep(n, sigma, dmax=20):
    """Training and held-out RMS of the monomial fit for d = 0 .. dmax. Returns two lists."""
    x, y = lidar_samples(n, sigma)
    xh, yh = held_out(sigma)
    train, test = [], []
    for d in range(dmax + 1):
        w = fit_qr(monomials(x, d), y)
        train.append(rms(monomials(x, d) @ w - y))
        test.append(rms(monomials(xh, d) @ w - yh))
    return train, test


@app.function
def lu_pivot_ratio(G):
    """Smallest over largest |pivot| of LU with partial pivoting: the ROB 101 warning sign for near-dependent columns."""
    rest = np.array(G, dtype=float)
    n = len(rest)
    piv = np.zeros(n)
    for i in range(n):
        p = i + int(np.argmax(np.abs(rest[i:, i])))
        rest[[i, p]] = rest[[p, i]]
        piv[i] = abs(rest[i, i])
        if rest[i, i] != 0.0:
            rest[i + 1:, i:] -= np.outer(rest[i + 1:, i] / rest[i, i], rest[i, i:])
    return float(piv.min() / piv.max())


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does linear regression with basis functions solve?",
         "Least squares Φ w ≈ y, where column j of Φ is basis function j at the data points. The model is linear in w, not in x."),
        ("Why can the training error never rise when you add a basis function?",
         "The old model is still available: set the new weight to 0. So the least-squares minimum can only fall or stay."),
        ("How do you choose the degree or the number of basis functions?",
         "By the error on readings that the fit did not see (held-out data). It falls, reaches a minimum, then rises as the fit follows noise."),
        ("What goes wrong when Gaussian basis functions are too wide?",
         "Neighboring columns of Φ become nearly dependent. κ(Φ) explodes, and LU of ΦᵀΦ shows tiny pivots. "
         "The weights become huge and cancel."),
        ("What does ridge regression add, and how do you solve it stably?",
         "A penalty λ|w|². Solve the stacked least-squares problem [Φ; √λ I] w ≈ [y; 0] by QR."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Least squares: smallest squared error",
         r"Least squares picks the weights $w$ that make the squared error $\lVert \Phi w - y \rVert^2$ smallest."),
        ("T2", "Model: a weighted sum of functions",
         r"A basis-function model is a weighted sum $h(x) = \sum_j w_j \varphi_j(x)$, linear in the weights."),
        ("T3", "More choices: minimum never larger",
         "The minimum over a set is never larger than the minimum over a part of that set."),
        ("T4", "Held-out: readings the fit never saw",
         "Held-out readings are readings that the fit never used."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Training error never rises", ["T1", "T2", "T3"]),
        ("H", "Held-out error picks the degree", ["S", "T4"]),
        ("C", "Wide bumps: nearly equal columns", ["T2"]),
        ("R", "Ridge tames the huge weights", ["T1", "C"]),
        ("G", "A fit that predicts unseen heights", ["H", "R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Least squares fits a line to points. What does it make smallest?",
         "The sum of squared errors",
         ["The largest single error", "The sum of the signed errors", "The number of points off the line"],
         "Squares are never negative, so errors of both signs count (T1). "
         "A sum of signed errors lets large errors cancel, so a bad line could score zero. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        ("footing", "Which equations give the least-squares weights w for Φ w ≈ y?",
         "Φᵀ Φ w = Φᵀ y", ["Φ w = y, solved exactly", "Φ Φᵀ w = y", "w = Φᵀ y"],
         r"The best residual $\Phi w - y$ is perpendicular to every column of $\Phi$: the normal equations. "
         r"$\Phi w = y$ has no exact solution when there are more readings than weights. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        ("footing", "A matrix A has the condition number 1000. What is the condition number of AᵀA?",
         "10⁶", ["10³", "2 × 10³", "31.6"],
         r"$A^\top A$ has the eigenvalues $\sigma_i^2$, so it squares the ratio of the largest to the smallest: $1000^2 = 10^6$. "
         "The answer 10³ expects the product to keep the condition number. "
         "If this was new, read [Rank and null space](03_rank_null_space.py), section 1."),
        (1, "You raise the degree d from 5 to 6. What can the training error do?",
         "Fall or stay the same", ["Rise or stay the same", "Anything, it depends on the data"],
         "Degree 6 can copy every degree-5 fit with the new weight 0 (T3). So its least-squares minimum is never larger. "
         "The data decide how much it falls, not whether it can rise."),
        (1, "20 readings with 3 cm noise. You set d = 19. What is the training error?",
         "Zero, up to rounding", ["About the noise level, 3 cm", "The same as the held-out error"],
         r"With 20 distinct readings, $\Phi$ is square and invertible, so the fit passes through every reading. "
         "It follows the noise too. The held-out error at d = 19 is far larger: the curve swings between the readings."),
        (2, "You widen the bumps from s = 0.5 m to s = 3 m. What happens to κ(Φ)?",
         "It grows by orders of magnitude", ["It shrinks by orders of magnitude", "It stays about the same"],
         r"Wide bumps overlap, so neighboring columns of $\Phi$ become nearly equal. "
         r"Here $\kappa(\Phi)$ goes from about 8 to about $2 \times 10^{12}$. "
         "Smoother bumps give a smoother fit, but not a better conditioned matrix."),
        (2, "Bumps of width 2 m. You raise λ from 10⁻¹² to 10⁻⁶. What happens to the largest weight?",
         "It shrinks", ["It grows", "It stays the same"],
         r"The penalty $\lambda \lVert w \rVert^2$ charges for large weights. Among the many near-equal fits it picks a tame one. "
         "Here the largest weight falls from about 10,000 to about 60."),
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
def test_training_error_never_grows_with_degree():
    train, _ = degree_sweep(25, 0.03)
    assert all(b <= a + 1e-12 for a, b in zip(train, train[1:]))


@app.function
def test_degree_n_minus_one_interpolates():
    x, y = lidar_samples(10, 0.03)
    w = fit_qr(monomials(x, 9), y)
    assert rms(monomials(x, 9) @ w - y) < 1e-9


@app.function
def test_held_out_error_has_an_interior_minimum():
    _, test = degree_sweep(20, 0.03)
    best = int(np.argmin(test))
    assert 6 <= best <= 12 and test[20] > 10.0 * test[best] and test[0] > 3.0 * test[best]


@app.function
def test_qr_fit_matches_lstsq():
    x, y = lidar_samples(30, 0.03)
    for Phi in (monomials(x, 7), rbf_features(x, 12, 0.6)):
        assert np.allclose(fit_qr(Phi, y), np.linalg.lstsq(Phi, y, rcond=None)[0], atol=1e-9)


@app.function
def test_ridge_by_stacked_qr_matches_the_closed_form():
    x, y = lidar_samples(30, 0.03)
    Phi, lam = rbf_features(x, 12, 0.5), 1e-3
    closed = np.linalg.solve(Phi.T @ Phi + lam * np.eye(12), Phi.T @ y)
    assert np.allclose(fit_qr(Phi, y, lam), closed, atol=1e-10)


@app.function
def test_condition_number_grows_with_the_width():
    x, _ = lidar_samples(30, 0.03)
    kappas = [np.linalg.cond(rbf_features(x, 12, s)) for s in (0.3, 0.5, 1.0, 1.5, 2.0, 3.0)]
    assert all(b > a for a, b in zip(kappas, kappas[1:])) and kappas[-1] > 1e10


@app.function
def test_ridge_shrinks_the_weights():
    x, y = lidar_samples(30, 0.03)
    Phi = rbf_features(x, 12, 2.0)
    norms = [np.linalg.norm(fit_qr(Phi, y, 10.0 ** e)) for e in (-12, -9, -6, -3, 0)]
    assert all(b < a for a, b in zip(norms, norms[1:]))


@app.function
def test_wide_basis_hides_huge_cancelling_weights():
    x, y = lidar_samples(30, 0.03)
    Phi = rbf_features(x, 12, 3.0)
    w = fit_qr(Phi, y)
    assert np.max(np.abs(w)) > 1e5 and rms(Phi @ w - y) < 0.03 and np.max(np.abs(Phi @ w)) < 1.0
    assert lu_pivot_ratio(Phi.T @ Phi) < 1e-12                    # the warning sign of ROB 101 Project 2 (rounding floors it near 1e-14)
    assert lu_pivot_ratio(rbf_features(x, 12, 0.5).T @ rbf_features(x, 12, 0.5)) > 1e-3


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). The readings are seeded, so no check can fail by chance.
    x, y = lidar_samples(30, 0.03)
    Phi = monomials(x, 3)
    normal = np.linalg.solve(Phi.T @ Phi, Phi.T @ y)                                # footing 2: normal equations
    assert np.allclose(fit_qr(Phi, y), normal, atol=1e-9)
    A = np.diag([1.0, 1e-3])                                                        # footing 3: kappa squared
    assert abs(np.linalg.cond(A) - 1e3) < 1e-6 and abs(np.linalg.cond(A.T @ A) - 1e6) < 1e-3
    train, test = degree_sweep(20, 0.03)
    assert train[6] <= train[5] + 1e-12                                             # section 1: 5 -> 6 cannot rise
    assert train[19] < 1e-8 and test[19] > 100.0 * 0.03                              # d = 19 interpolates
    kappa = [np.linalg.cond(rbf_features(x, 12, s)) for s in (0.5, 3.0)]           # section 2: kappa grows
    assert 5.0 < kappa[0] < 12.0 and 1e12 < kappa[1] < 4e12
    Phi = rbf_features(x, 12, 2.0)
    w12, w6 = (np.max(np.abs(fit_qr(Phi, y, lam))) for lam in (1e-12, 1e-6))
    assert 5e3 < w12 < 2e4 and 40.0 < w6 < 90.0                                     # the largest weight shrinks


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


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Regression with basis functions: a terrain profile from sparse LiDAR

    A robot drives along a path and its LiDAR returns a few ground heights. It needs the height everywhere, for its footholds or its wheels.
    Regression writes the height as a weighted sum of basis functions, $h(x) \approx \sum_j w_j \varphi_j(x)$, and picks the weights by least squares.
    Two choices decide the result: how many basis functions, and which ones.

    | Where this idea lives in the repository | File |
    |---|---|
    | Least squares, the normal equations, Gauss-Newton | [`07_least_squares.py`](../foundations/07_least_squares.py) |
    | QR solves least squares without squaring the condition number | [`04_qr_least_squares.py`](../math_for_robotics/04_qr_least_squares.py) |
    | The choice of basis decides the rounding (monomials against Legendre polynomials) | [`01_projection_theorem.py`](../math_for_robotics/01_projection_theorem.py) |
    | Independence of columns through the LU of $A^\top A$ | [`03_rank_null_space.py`](03_rank_null_space.py) |

    | Source | Formulas in this notebook |
    |---|---|
    | ROB 101 textbook (Grizzle 2021), sections 8.2 and 8.3; ROB 101 Julia homework 5 | least squares, regression with a chosen degree |
    | ROB 101 Project 2 | monomials against Gaussian basis functions; the warning about tiny LU pivots. Our data, terrain and code are new. |
    | Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* (2009), sections 3.4.1 and 7.2 | ridge regression; test error against model complexity |
    | Schaback (1995), *Advances in Computational Mathematics* 3, 251 to 264 | wider Gaussian bumps: a smoother fit, a worse condition number |

    The ROB 101 material is GPL-3.0 code and CC BY-NC 4.0 text. This notebook copies none of it: the examples and the code are our own.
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
    ## 1. Polynomials: training error against held-out error

    The robot needs heights between its readings. Which function should it fit? Start with the simplest family, polynomials.
    Take the basis $1, t, t^2, \dots, t^d$, with $t$ the position scaled to $[-1, 1]$. Column $j$ of $\Phi$ holds $t^j$ at every reading.
    The model is a weighted sum of these functions (T2).
    Least squares picks $w$ to minimize $\lVert \Phi w - y \rVert^2$ (T1). We solve it by QR, as in the previous notebooks.
    How high a degree? A higher degree contains every lower one, so it always fits the readings at least as well (T3).
    So the training error cannot choose the degree. The real test is the error on readings that the fit never saw (T4).
    Source: ROB 101 textbook, sections 8.2 and 8.3; Hastie et al. (2009), section 7.2.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    poly = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"h(x) &\approx \textstyle\sum_{j=0}^{\note{dd}{\tangle{d}}} w_j\, t^j \\"
                r"n &= \note{nn}{\tangle{n}},\quad \sigma = \note{ss}{\tangle{sigma}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 5, "min_value": 0, "max_value": 20, "step": 1, "digits": 0, "color": MODEL},
                "n": {"value": 20, "min_value": 8, "max_value": 80, "step": 1, "digits": 0, "color": DATA},
                "sigma": {"value": 0.03, "min_value": 0.0, "max_value": 0.15, "step": 0.005, "digits": 3, "color": UNCERTAINTY},
            },
            notes={
                "dd": "polynomial degree",
                "nn": "LiDAR readings",
                "ss": "height noise",
            },
            theme="light",
        )
    )
    return (poly,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, poly):
    _v, _v0 = poly.values, poly.committed_values
    _d, _n, _sigma = int(_v["d"]), int(_v["n"]), float(_v["sigma"])
    _x, _y = lidar_samples(_n, _sigma)
    _grid = np.linspace(0.0, 8.0, 241)
    _w = fit_qr(monomials(_x, _d), _y)
    _x0, _y0 = lidar_samples(int(_v0["n"]), float(_v0["sigma"]))
    _w0 = fit_qr(monomials(_x0, int(_v0["d"])), _y0)
    _curves = ([{"x": float(_g), "h": float(_h), "c": "true ground"} for _g, _h in zip(_grid, terrain(_grid))]
               + [{"x": float(_g), "h": float(_h), "c": "fit"} for _g, _h in zip(_grid, monomials(_grid, _d) @ _w)])
    _prev = [{"x": float(_g), "h": float(_h)} for _g, _h in zip(_grid, monomials(_grid, int(_v0["d"])) @ _w0)]
    _fit_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 8], label: "position along the path (m)" },
            y: { domain: [-0.7, 1.0], grid: true, label: "ground height (m)" },
            color: { legend: true, domain: ["true ground", "fit", "LiDAR readings"], range: ["#444444", "#6f5cbd", "#147a68"] },
            marks: [
                Plot.line(prev, { x: "x", y: "h", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(curves, { x: "x", y: "h", stroke: "c", strokeWidth: 2, clip: true }),
                Plot.dot(pts, { x: "x", y: "h", fill: "#147a68", r: 3.5 }),
            ],
        })
        """,
        variables={"curves": _curves, "prev": _prev, "pts": [{"x": float(_a), "h": float(_b)} for _a, _b in zip(_x, _y)]},
        width=600,
        height=260,
    )
    _train, _test = degree_sweep(_n, _sigma)
    _rows = ([{"d": _k, "e": max(_e, 1e-6), "c": "training readings"} for _k, _e in enumerate(_train)]
             + [{"d": _k, "e": max(_e, 1e-6), "c": "held-out readings"} for _k, _e in enumerate(_test)])
    _err_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 55,
            x: { domain: [0, 20], label: "degree d" },
            y: { type: "log", domain: [1e-3, 10], grid: true, label: "RMS error (m, log scale)" },
            color: { legend: true, domain: ["training readings", "held-out readings"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.ruleY([sigma > 0 ? sigma : 1e-3], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.ruleX([d], { stroke: "#6f5cbd" }),
                Plot.line(rows, { x: "d", y: "e", stroke: "c", strokeWidth: 2, clip: true }),
                Plot.dot(rows.filter((r) => r.d === d), { x: "d", y: "e", fill: "c", r: 4 }),
            ],
        })
        """,
        variables={"rows": _rows, "d": _d, "sigma": _sigma},
        width=600,
        height=240,
    )
    _best = int(np.argmin(_test))
    mo.vstack(
        [
            poly,
            _fit_plot,
            _err_plot,
            mo.md(
                rf"""
                Top: the readings, the true ground and the fit. While you drag, a dashed gray curve shows the fit from before the drag.
                Bottom: the RMS error on the {_n} readings and on 400 held-out readings, for every degree. Dotted gray: the noise level $\sigma$.
                At $d = {_d}$: training error {100 * _train[_d]:.1f} cm, held-out error {100 * _test[_d]:.1f} cm.
                The held-out error is smallest at $d = {_best}$, with {100 * _test[_best]:.1f} cm.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, poly):
    _n, _sigma = int(poly.values["n"]), float(poly.values["sigma"])
    _train, _test = degree_sweep(_n, _sigma)
    _best = int(np.argmin(_test))
    mo.md(rf"""
    **Analogy.** A student who memorizes the answers of last year's exam. A perfect score on old questions says nothing about new ones.

    **Do.** Predict first, then drag to check:

    1. Raise $d$ step by step. Does the training error ever rise? Does the held-out error?
    2. Set $d = n - 1$. What is the training error, and what does the curve do between the readings?
    3. Double $n$. Where does the best degree move?

    **Observe.** The training error falls with every degree: a larger model contains the smaller one.
    The held-out error falls until $d = {_best}$, then climbs to {_test[-1]:.2g} m at $d = 20$.
    Past the minimum the fit follows the noise and swings between the readings. Pick the degree by held-out error, never by training error.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_degree = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_degree])
    return (check_degree,)


@app.cell(hide_code=True)
def _(check_degree, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_degree.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Gaussian bumps: width, condition number and ridge

    A monomial is nonzero almost everywhere, so each weight moves the whole curve. Can a basis act locally instead?
    Now use $M$ bumps $\varphi_j(x) = \exp(-(x - c_j)^2 / (2 s^2))$ with centers $c_j$ spread over the path.
    Narrow bumps act locally. Wide bumps overlap, and neighboring columns of $\Phi$ become nearly equal.
    Then $\kappa(\Phi)$ explodes, and the LU of $\Phi^\top \Phi$ shows tiny pivots: ROB 101 Project 2 warns about exactly this.
    The fit can still look fine, while the weights grow huge and cancel each other.
    How can we pick a tame weight vector among the many that fit? Ridge regression adds the penalty $\lambda \lVert w \rVert^2$ to the squared error (T1).
    We solve it by QR of $[\Phi;\ \sqrt\lambda\, I]$.
    Source: ROB 101 Project 2; Hastie et al. (2009), section 3.4.1; Schaback (1995).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    bumps = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"M &= \note{mm}{\tangle{M}},\quad s = \note{ss}{\tangle{s}}\ \text{m} \\"
                r"\lambda &= 10^{\note{ll}{\tangle{l}}}"
                r"\end{aligned}"
            ),
            parameters={
                "M": {"value": 12, "min_value": 3, "max_value": 30, "step": 1, "digits": 0, "color": MODEL},
                "s": {"value": 0.5, "min_value": 0.1, "max_value": 3.0, "step": 0.05, "digits": 2, "color": MODEL},
                "l": {"value": -12.0, "min_value": -16.0, "max_value": 0.0, "step": 0.5, "digits": 1, "color": WEIGHT},
            },
            notes={
                "mm": "number of bumps",
                "ss": "bump width",
                "ll": "ridge penalty",
            },
            theme="light",
        )
    )
    return (bumps,)


@app.cell(hide_code=True)
def _(ObservablePlot, bumps, mo):
    _v, _v0 = bumps.values, bumps.committed_values
    _M, _s, _lam = int(_v["M"]), float(_v["s"]), 10.0 ** float(_v["l"])
    _x, _y = lidar_samples(30, 0.03)
    _xh, _yh = held_out(0.03)
    _Phi = rbf_features(_x, _M, _s)
    _w = fit_qr(_Phi, _y, _lam)
    _w0 = fit_qr(rbf_features(_x, int(_v0["M"]), float(_v0["s"])), _y, 10.0 ** float(_v0["l"]))
    _grid = np.linspace(0.0, 8.0, 241)
    _G = rbf_features(_grid, _M, _s)
    _curves = ([{"x": float(_g), "h": float(_h), "c": "true ground"} for _g, _h in zip(_grid, terrain(_grid))]
               + [{"x": float(_g), "h": float(_h), "c": "fit"} for _g, _h in zip(_grid, _G @ _w)])
    _prev = [{"x": float(_g), "h": float(_h)} for _g, _h in zip(_grid, rbf_features(_grid, int(_v0["M"]), float(_v0["s"])) @ _w0)]
    _fit_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 8], label: "position along the path (m)" },
            y: { domain: [-0.7, 1.0], grid: true, label: "ground height (m)" },
            color: { legend: true, domain: ["true ground", "fit", "LiDAR readings"], range: ["#444444", "#6f5cbd", "#147a68"] },
            marks: [
                Plot.line(prev, { x: "x", y: "h", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(curves, { x: "x", y: "h", stroke: "c", strokeWidth: 2, clip: true }),
                Plot.dot(pts, { x: "x", y: "h", fill: "#147a68", r: 3.5 }),
            ],
        })
        """,
        variables={"curves": _curves, "prev": _prev, "pts": [{"x": float(_a), "h": float(_b)} for _a, _b in zip(_x, _y)]},
        width=600,
        height=240,
    )
    _parts = [{"x": float(_g), "y": float(_G[_i, _j] * _w[_j]), "j": _j} for _j in range(_M) for _i, _g in enumerate(_grid) if _i % 3 == 0]
    _parts_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 60,
            x: { domain: [0, 8], label: "position along the path (m)" },
            y: { grid: true, label: "weighted bumps w_j φ_j(x)" },
            marks: [
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(parts, { x: "x", y: "y", z: "j", stroke: "#a23b78", strokeOpacity: 0.7 }),
            ],
        })
        """,
        variables={"parts": _parts},
        width=600,
        height=220,
    )
    _kappa = float(np.linalg.cond(_Phi))
    _ratio = lu_pivot_ratio(_Phi.T @ _Phi + _lam * np.eye(_M))
    mo.vstack(
        [
            bumps,
            _fit_plot,
            _parts_plot,
            mo.md(
                rf"""
                Top: 30 readings with 3 cm noise, the true ground and the fit. While you drag, a dashed gray curve shows the fit from before the drag.
                Bottom: each bump times its weight. The fit is their sum. Watch the scale of the vertical axis.
                $\kappa(\Phi) = {_kappa:.1e}$. The LU pivots of $\Phi^\top \Phi + \lambda I$ span a ratio of ${_ratio:.1e}$.
                The largest weight is $|w|_{{\max}} = {np.max(np.abs(_w)):.2g}$.
                Training error {100 * rms(_Phi @ _w - _y):.2f} cm, held-out error {100 * rms(rbf_features(_xh, _M, _s) @ _w - _yh):.2f} cm.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(bumps, mo):
    _M, _s = int(bumps.values["M"]), float(bumps.values["s"])
    _x, _y = lidar_samples(30, 0.03)
    _Phi = rbf_features(_x, _M, _s)
    _w_plain = fit_qr(_Phi, _y, 1e-16)
    _w_ridge = fit_qr(_Phi, _y, 1e-6)
    mo.md(rf"""
    **Analogy.** Two people push a cart from the same spot. One pushes with 1000 N, the other pulls with 999 N. The cart moves fine, but a small slip of either one moves it a lot.

    **Do.** Predict first, then drag to check:

    1. Widen the bumps from 0.5 m to 2 m. Does the fit change much? Does the bottom plot?
    2. With wide bumps, raise $\lambda$ from $10^{{-12}}$ to $10^{{-6}}$. What happens to the weights, and to the held-out error?
    3. Make the bumps narrow, $s = 0.1$ m. What does the fit do between the readings?

    **Observe.** For $M = {_M}$ and $s = {_s:.2f}$ m: almost no penalty gives $|w|_{{\max}} = {np.max(np.abs(_w_plain)):.2g}$. With $\lambda = 10^{{-6}}$ it is {np.max(np.abs(_w_ridge)):.2g}.
    Wide bumps make the columns nearly dependent, so many weight vectors fit almost equally well. Least squares picks a wild one.
    A small ridge penalty picks a tame one at almost no cost in fit. Narrow bumps cannot bridge the gaps between readings.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bumps = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_bumps])
    return (check_bumps,)


@app.cell(hide_code=True)
def _(check_bumps, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_bumps.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why training error cannot rise": mo.md(r"""
            Why compare the two minima? Degree $d + 1$ offers every choice of degree $d$, and more (T3).
            Let $\Phi_d$ have the columns $t^0, \dots, t^d$. Every $w$ for degree $d$ is also a valid $w$ for degree $d + 1$, with $w_{d+1} = 0$.
            So $\min_w \lVert \Phi_{d+1} w - y \rVert \le \min_w \lVert \Phi_d w - y \rVert$. With $n$ distinct readings and $d = n - 1$, $\Phi$ is square and invertible: the fit interpolates.

            Why does the held-out error behave differently? The fit never used those readings (T4), so no minimum covers them.
            The held-out error has no such bound. Past some degree the fit spends its freedom on the noise of the $n$ readings.

            Tests: `test_training_error_never_grows_with_degree`, `test_degree_n_minus_one_interpolates`, `test_held_out_error_has_an_interior_minimum`,
            `test_qr_fit_matches_lstsq`.
            Source: ROB 101 textbook, sections 8.2 and 8.3; Hastie et al. (2009), section 7.2.
            """),
            "Derivation: ridge as one more least-squares problem": mo.md(r"""
            Why stack the matrices? Then the penalty becomes part of one squared error (T1), and QR applies as before.
            $\lVert \Phi w - y \rVert^2 + \lambda \lVert w \rVert^2 = \left\lVert \begin{bmatrix} \Phi \\ \sqrt\lambda\, I \end{bmatrix} w - \begin{bmatrix} y \\ 0 \end{bmatrix} \right\rVert^2$.
            Its normal equations are $(\Phi^\top \Phi + \lambda I) w = \Phi^\top y$. QR of the stacked matrix solves it without forming $\Phi^\top \Phi$.
            Why does the penalty help? It works on exactly the small singular values that cause the trouble.
            The singular values of the stacked matrix are $\sqrt{\sigma_i^2 + \lambda}$. So the penalty lifts the tiny ones and caps the condition number.

            Why do wide bumps cause that trouble? Two neighbors overlap more and more.
            Wide Gaussian bumps: the difference of two neighbors shrinks as $s$ grows. So their columns become nearly equal, and $\kappa(\Phi)$ grows fast.

            Tests: `test_ridge_by_stacked_qr_matches_the_closed_form`, `test_condition_number_grows_with_the_width`, `test_ridge_shrinks_the_weights`,
            `test_wide_basis_hides_huge_cancelling_weights`.
            Source: Hastie et al. (2009), section 3.4.1; Schaback (1995); ROB 101 Project 2.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _train, _test = degree_sweep(20, 0.03)
    _best = int(np.argmin(_test))
    mo.vstack(
        [
            mo.md(r"""
            ## 3. Teach back

            **Teach back.** A colleague fits a degree-19 polynomial to 20 LiDAR heights and reports a training error near zero.
            What do you ask for, and what do you expect it to show? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            Ask for the error on readings that the fit did not see. With 20 readings and 3 cm noise, our sweep gives the best held-out error at degree {_best}: {100 * _test[_best]:.1f} cm.
            At degree 19 the held-out error is {_test[19]:.2g} m: the polynomial swings wildly between the readings.
            A near-zero training error only shows that the model has enough freedom to pass through every reading.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation of the training error.
            Then read ROB 101 textbook, section 8.3, and Hastie et al. (2009), section 7.2.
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
