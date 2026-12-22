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
def beacons():
    """Two radio beacons (m) and the true robot position that produced the ranges."""
    return np.array([[0.0, 0.0], [4.0, 0.0]]), np.array([2.5, 2.0])


@app.function
def ranges():
    """The two measured ranges r_i = |x_true - b_i| (noise free)."""
    B, truth = beacons()
    return np.linalg.norm(truth - B, axis=1)


@app.function
def f_range(x):
    """f(x) = (|x - b_1| - r_1, |x - b_2| - r_2): zero at a position that matches both ranges."""
    B, _ = beacons()
    return np.linalg.norm(np.asarray(x, dtype=float) - B, axis=1) - ranges()


@app.function
def jac_range(x):
    """Jacobian of f_range: row i is the unit vector from beacon i to x."""
    B, _ = beacons()
    D = np.asarray(x, dtype=float) - B
    return D / np.linalg.norm(D, axis=1)[:, None]


@app.function
def newton_2d(x0, eps=1.0, iters=14):
    """Damped Newton-Raphson x <- x - eps J^-1 f. Returns the iterates and a status string."""
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for _ in range(iters):
        J = jac_range(x)
        if abs(np.linalg.det(J)) < 1e-12:
            return np.array(path), "singular"
        x = x - eps * np.linalg.solve(J, f_range(x))
        path.append(x.copy())
    return np.array(path), "ok"


@app.function
def torque(i):
    """Motor torque with saturation (N m): tau(i) = 2 tanh(i / 1.5), current i in A."""
    return 2.0 * np.tanh(np.asarray(i, dtype=float) / 1.5)


@app.function
def current_target():
    """The torque we want (N m) and the exact current (A) that gives it."""
    tau = 1.2
    return tau, 1.5 * math.atanh(tau / 2.0)


@app.function
def newton_1d(i0, eps=1.0, iters=14):
    """Damped Newton on g(i) = tau(i) - tau_target. An iterate beyond 1e6 A is stored as +-1e6 A, and the run stops."""
    tau, _ = current_target()
    i = float(i0)
    path = [i]
    for _ in range(iters):
        g = float(torque(i)) - tau
        dg = (2.0 / 1.5) / math.cosh(min(abs(i) / 1.5, 350.0)) ** 2
        i = i - eps * g / dg
        if not abs(i) < 1e6:
            path.append(math.copysign(1e6, i))
            break
        path.append(i)
    return np.array(path)


@app.function
def plain_newton_interval():
    """The interval of starts (A) around the root from which plain Newton (eps = 1) converges. Grid step 0.001 A."""
    _, i_star = current_target()
    starts = np.round(np.arange(-6.0, 6.0005, 0.001), 3)
    ok = np.array([abs(newton_1d(s, 1.0, 60)[-1] - i_star) < 1e-9 for s in starts])
    k = int(np.argmin(np.abs(starts - i_star)))
    lo, hi = k, k
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(starts) - 1 and ok[hi + 1]:
        hi += 1
    return float(starts[lo]), float(starts[hi])


@app.function
def order_estimates(errors):
    """Estimated convergence order p from three successive errors: log(e2/e1) / log(e1/e0)."""
    e = [v for v in errors if 1e-14 < v < 1.0]
    return [math.log(e[k + 2] / e[k + 1]) / math.log(e[k + 1] / e[k]) for k in range(len(e) - 2)]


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
        ("Write one Newton-Raphson step for f(x) = 0.",
         "Linearize: f($x_{k}$) + J($x_{k}$) dx = 0. Solve J($x_{k}$) dx = -f($x_{k}$), then $x_{k+1}$ = $x_{k}$ + dx."),
        ("What is quadratic convergence, and when does Newton have it?",
         "$e_{k+1}$ <= M $e_{k}^{2}$: the correct digits about double per step. Newton has it near a root where J is invertible "
         "and Lipschitz, with M about L |$J^{-1}$| / 2."),
        ("What does damping $x_{k+1}$ = $x_{k}$ + eps dx do near the root?",
         "The error shrinks by about (1 - eps) per step: linear convergence. Damping trades speed near the root "
         "for safety far from it."),
        ("Name the three conditions that Newton-Raphson rests on.",
         "f differentiable; the Jacobian invertible at the iterates; the linearization a good model of f over the step."),
        ("Why does plain Newton diverge on a saturating curve such as tanh?",
         "Far out, the slope is tiny, so the tangent hits zero far away. The step overshoots to the other flat side, "
         "where the slope is even smaller."),
        ("Why must trilateration from two beacons stay off the line through the beacons?",
         "On that line both rows of the Jacobian are parallel, so J is singular. The two mirror solutions meet there."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Tangent: same value, same slope",
         r"The tangent of $f$ at $x_k$ is $f(x_k) + J(x_k)(x - x_k)$: it has the value and the slope of $f$ at $x_k$."),
        ("T2", "Invertible J: one solution",
         r"For every invertible matrix $J$, the system $J\,\Delta x = -f$ has exactly one solution, $\Delta x = -J^{-1} f$."),
        ("T3", "Taylor: the gap is quadratic",
         r"If $J$ is $L$-Lipschitz, then $\lVert f(y) - f(x) - J(x)(y - x)\rVert \le \tfrac{L}{2}\lVert y - x\rVert^2$ for all $x, y$."),
        ("T4", "Gradient of a distance",
         r"For every $x \neq b$, the gradient of $\lVert x - b\rVert$ is the unit vector $(x - b)/\lVert x - b\rVert$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Newton step: solve the tangent", ["T1", "T2"]),
        ("Q", "Near the root the error squares", ["S", "T3"]),
        ("B", "Beacon line makes J singular", ["S", "T4"]),
        ("O", "Flat slope: the tangent overshoots", ["S"]),
        ("G", "Damping trades speed for safety", ["Q", "B", "O"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "f(x) = x². What does the tangent at x = 1 predict for f(1.1)?",
         "1.2", ["1.21", "1.1", "0.2"],
         r"The tangent is $f(1) + f'(1)\cdot 0.1 = 1 + 2 \cdot 0.1 = 1.2$. The answer 1.21 is $f(1.1)$ itself, not the tangent. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 1."),
        ("footing", "f(x, y) = (x + y, x y). What is the Jacobian at (1, 2)?",
         "[[1, 1], [2, 1]]", ["[[1, 1], [1, 2]]", "[[1, 2], [1, 1]]"],
         r"Row $i$ holds the partial derivatives of $f_i$. For $xy$ they are $(y, x) = (2, 1)$. "
         "The answer [[1, 1], [1, 2]] swaps the two partial derivatives of x y. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 2."),
        ("footing", "Newton on x² - 2 = 0 starts at x0 = 1. What is x1?",
         "1.5", ["0.5", "1.414", "2"],
         r"$x_1 = x_0 - f(x_0)/f'(x_0) = 1 - (1 - 2)/2 = 1.5$. The answer 0.5 adds the step with the wrong sign. "
         "If this was new, read [Root finding](../linear_algebra/07_root_finding.py), section 1."),
        (1, "Plain Newton from (1.0, 0.5) has the error 7.5 × 10⁻³ m after three steps. What is the error after the fourth?",
         "About 9 × 10⁻⁶ m", ["About 8 × 10⁻⁴ m", "About 4 × 10⁻³ m"],
         r"Near the root $e_{k+1} \approx M e_k^2$ (T3), here with $M \approx 0.16$. So $0.16 \cdot (7.5 \times 10^{-3})^2 \approx 9 \times 10^{-6}$: "
         r"the exponent doubles. The answer $8 \times 10^{-4}$ assumes one more digit per step, a linear rate."),
        (1, "Damping ε = 0.8 near the root. By which factor does the error shrink per step?",
         "0.2", ["0.8", "0.04"],
         r"With damping, $x_{k+1} - x^\star \approx (1 - \varepsilon)(x_k - x^\star)$: the factor is $1 - 0.8 = 0.2$. "
         "The answer 0.04 squares it, as if the rate were still quadratic."),
        (2, "You move the start of plain Newton on the torque curve from 2 A to 3 A. What happens to the run?",
         "It runs away", ["It converges in more steps", "It converges in fewer steps"],
         r"From 3 A the first tangent lands at $-4.73$ A on the far flat side, and the next step at 324 A. "
         "Plain Newton converges only for starts between -1.298 and 2.513 A. Farther out the tangent lies."),
        (2, "The start of 3 A fails with ε = 1. What does ε = 0.3 do from the same start?",
         "It converges, at a linear rate near the root",
         ["It converges, at a quadratic rate near the root", "It runs away as well"],
         r"Short steps keep the iterates on the steep part, so the run reaches $i^\star$. "
         r"Near the root the error then shrinks by $1 - \varepsilon = 0.7$ per step, not quadratically."),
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
def test_the_root_matches_both_ranges():
    _, truth = beacons()
    assert np.allclose(f_range(truth), 0.0, atol=1e-15)
    assert np.allclose(f_range(truth * np.array([1.0, -1.0])), 0.0, atol=1e-15)


@app.function
def test_jacobian_matches_central_differences():
    x, h = np.array([1.3, 0.7]), 1e-6
    fd = np.column_stack([(f_range(x + h * e) - f_range(x - h * e)) / (2 * h) for e in np.eye(2)])
    assert np.allclose(jac_range(x), fd, atol=1e-9)


@app.function
def test_newton_converges_quadratically():
    _, truth = beacons()
    path, status = newton_2d([1.0, 0.5])
    err = np.linalg.norm(path - truth, axis=1)
    p = order_estimates(err)
    assert status == "ok" and err[-1] < 1e-14
    assert len(p) >= 2 and 1.7 < p[-1] < 2.3 and all(v > 1.3 for v in p)


@app.function
def test_damped_newton_converges_linearly_with_rate_one_minus_eps():
    _, truth = beacons()
    for eps in (0.3, 0.5, 0.8):
        path, _ = newton_2d([1.0, 0.5], eps, iters=60)
        err = np.linalg.norm(path - truth, axis=1)
        k = int(np.argmax(err < 1e-7))                      # a step near the root, far above rounding
        assert 0 < k and abs(err[k] / err[k - 1] - (1.0 - eps)) < 1e-3


@app.function
def test_the_jacobian_is_singular_on_the_beacon_line():
    for x in (-1.0, 1.0, 2.0, 5.0):
        assert abs(np.linalg.det(jac_range([x, 0.0]))) < 1e-15
    assert newton_2d([1.0, 0.0])[1] == "singular"


@app.function
def test_start_side_decides_the_solution():
    # Seeded starts: Newton keeps the sign of y on this problem, so each half plane is one basin.
    _, truth = beacons()
    rng = np.random.default_rng(1)
    for x0 in rng.uniform([-1.0, -3.0], [5.0, 3.0], size=(300, 2)):
        if abs(x0[1]) < 0.05:
            continue
        end = newton_2d(x0, 1.0, 40)[0][-1]
        assert np.allclose(end, truth * np.array([1.0, np.sign(x0[1])]), atol=1e-9)


@app.function
def test_plain_newton_diverges_far_out_on_the_torque_curve():
    _, i_star = current_target()
    lo, hi = plain_newton_interval()
    assert -6.0 < lo < 0.0 < i_star < hi < 6.0
    assert abs(newton_1d(hi - 0.01, 1.0, 60)[-1] - i_star) < 1e-9
    assert abs(newton_1d(hi + 0.2, 1.0, 60)[-1]) > 1e3                        # flung far away
    assert abs(newton_1d(hi + 0.2, 0.3, 200)[-1] - i_star) < 1e-9              # damping rescues it


@app.function
def test_newton_on_a_square_root_doubles_the_digits():
    # Independent check on a known case: x^2 - 2 = 0 from x = 1, against math.sqrt(2).
    x, errs = 1.0, []
    for _ in range(6):
        x = x - (x * x - 2.0) / (2.0 * x)
        errs.append(abs(x - math.sqrt(2.0)))
    assert errs[3] < 1e-11 and errs[2] < 10 * errs[1] ** 2 / (2 * math.sqrt(2.0)) + 1e-16


@app.function
def test_quiz_answers():
    # Footing: the tangent of x^2 at 1, a Jacobian by central differences, one Newton step on x^2 - 2.
    assert abs((1.0 + 2.0 * 0.1) - 1.2) < 1e-12 and abs(1.1 ** 2 - 1.21) < 1e-12
    g = lambda v: np.array([v[0] + v[1], v[0] * v[1]])
    x, h = np.array([1.0, 2.0]), 1e-6
    J = np.column_stack([(g(x + h * e) - g(x - h * e)) / (2 * h) for e in np.eye(2)])
    assert np.allclose(J, [[1.0, 1.0], [2.0, 1.0]], atol=1e-8)
    assert 1.0 - (1.0 - 2.0) / 2.0 == 1.5
    # Section 1: plain Newton from (1.0, 0.5): error 7.5e-3 after 3 steps, about 9e-6 after 4; damping 0.8 gives 0.2.
    _, truth = beacons()
    err = np.linalg.norm(newton_2d([1.0, 0.5])[0] - truth, axis=1)
    assert abs(err[3] - 7.5e-3) < 5e-5 and 8e-6 < err[4] < 1e-5 and abs(err[4] / err[3] ** 2 - 0.16) < 0.01
    err = np.linalg.norm(newton_2d([1.0, 0.5], 0.8, iters=60)[0] - truth, axis=1)
    k = int(np.argmax(err < 1e-7))
    assert abs(err[k] / err[k - 1] - 0.2) < 1e-3
    # Section 2: from 3 A plain Newton runs away (-4.73 A, then 324 A); the interval is [-1.298, 2.513] A;
    # with eps = 0.3 the run converges with the rate 0.7.
    _, i_star = current_target()
    run = newton_1d(3.0, 1.0)
    assert abs(run[1] + 4.73) < 5e-3 and abs(run[2] - 324.0) < 0.5 and abs(newton_1d(3.0, 1.0, 60)[-1]) >= 1e6
    assert plain_newton_interval() == (-1.298, 2.513) and abs(newton_1d(2.0, 1.0, 60)[-1] - i_star) < 1e-9
    slow = np.abs(newton_1d(3.0, 0.3, 200) - i_star)
    k = int(np.argmax(slow < 1e-7))
    assert slow[-1] < 1e-9 and abs(slow[k] / slow[k - 1] - 0.7) < 1e-3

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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Newton-Raphson: fast near the root, risky far from it

    A warehouse robot measures its distance to two radio beacons and must find its position. That is a nonlinear system $f(x) = 0$.
    Newton-Raphson replaces $f$ by its tangent, solves the linear system, and repeats.
    Near the root it doubles the correct digits at each step. Far from the root the tangent can send it anywhere.

    | Where this idea lives in the repository | File |
    |---|---|
    | Gauss-Newton loops with a stop rule in graph SLAM | [`mobile_robotics/lecture16_graph_slam/solution.py`](../../mobile_robotics/lecture16_graph_slam/solution.py) |
    | Gauss-Newton on least-squares errors | [`foundations/07_least_squares.py`](../foundations/07_least_squares.py) |
    | Inverse kinematics with damped least squares | [`robotics/02_arm_kinematics.py`](../robotics/02_arm_kinematics.py) |
    | Jacobians and their finite-difference checks | [`foundations/03_derivatives_jacobians.py`](../foundations/03_derivatives_jacobians.py) |
    | Why iterations converge at all: contraction mappings | [`09_contraction_mapping.py`](09_contraction_mapping.py) |

    Notation: the beacons stand at $b_1 = (0, 0)$ and $b_2 = (4, 0)$ m. The ranges are $r_i = \|x^\star - b_i\|$ for the true position $x^\star = (2.5, 2.0)$ m.
    We solve $f(x) = (\|x - b_1\| - r_1,\ \|x - b_2\| - r_2) = 0$. Row $i$ of the Jacobian $J(x)$ is the unit vector from $b_i$ to $x$.
    The error is $e_k = \|x_k - x^\star\|$.

    Source: ROB 501, Mathematics for Robotics, University of Michigan ([course repository](https://github.com/michiganrobotics/rob501)).
    The textbook by J. Grizzle (2022) gives the Newton-Raphson algorithm and its damped form in section 6.2 (pages 121 and 122).
    Lecture 22 of the 2018 notes and its handout cover the same material.
    The course does not prove the convergence rate. Our source for it is Nocedal and Wright, Numerical Optimization (2nd edition, 2006), section 11.1.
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
    ## 1. Near the root, the correct digits double

    The two ranges give a nonlinear system $f(x) = 0$. A linear system we can solve in one step (T2). Can we use that?
    Near $x_k$, $f$ stays close to its tangent (T1). So one step linearizes $f$ at $x_k$: $f(x_k) + J(x_k)\,\Delta x = 0$.
    Solve for $\Delta x$, then set $x_{k+1} = x_k + \varepsilon\,\Delta x$. With $\varepsilon = 1$ this is plain Newton-Raphson.
    How good is the step? The gap between $f$ and its tangent is quadratic (T3).
    So if $J$ is invertible at the root and does not change too fast, then $e_{k+1} \le M e_k^2$ near the root.
    That is quadratic convergence: an error of $10^{-3}$ becomes about $10^{-6}$, then $10^{-12}$.
    The damped form with $\varepsilon < 1$ takes shorter steps. Near the root its error shrinks only by the factor $1 - \varepsilon$ per step.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    start = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_0 &= (\note{sx}{\tangle{x0}},\ \note{sy}{\tangle{y0}})\ \text{m} \\"
                r"x_{k+1} &= x_k - \note{ee}{\tangle{eps}} \cdot J(x_k)^{-1} f(x_k)"
                r"\end{aligned}"
            ),
            parameters={
                "x0": {"value": 0.5, "min_value": -1.0, "max_value": 5.0, "step": 0.1, "digits": 1, "color": STATE},
                "y0": {"value": 0.5, "min_value": -2.5, "max_value": 3.5, "step": 0.1, "digits": 1, "color": STATE},
                "eps": {"value": 1.0, "min_value": 0.1, "max_value": 1.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={"sx": "start east", "sy": "start north", "ee": "damping: 1 is plain Newton"},
            theme="light",
        )
    )
    return (start,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, start):
    _v, _v0 = start.values, start.committed_values
    _B, _truth = beacons()
    _r = ranges()
    _path, _status = newton_2d([_v["x0"], _v["y0"]], _v["eps"])
    _path0, _ = newton_2d([_v0["x0"], _v0["y0"]], _v0["eps"])
    _plain, _ = newton_2d([_v["x0"], _v["y0"]], 1.0)
    _mirror = _truth * np.array([1.0, -1.0])
    _goal = _truth if _path[-1][1] >= 0 else _mirror
    _err = np.linalg.norm(_path - _goal, axis=1)
    _errp = np.linalg.norm(_plain - (_truth if _plain[-1][1] >= 0 else _mirror), axis=1)
    _ang = np.linspace(0.0, 2.0 * math.pi, 181)
    _circles = [{"x": float(b[0] + r * math.cos(a)), "y": float(b[1] + r * math.sin(a)), "c": str(i)}
                for i, (b, r) in enumerate(zip(_B, _r)) for a in _ang]
    _pts = lambda P: [{"x": float(a), "y": float(b)} for a, b in P if abs(a) < 50 and abs(b) < 50]
    map_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, inset: 6,
            x: { domain: [-2, 6], label: "east (m)" },
            y: { domain: [-4, 4], grid: true, label: "north (m)" },
            marks: [
                Plot.ruleY([0], { stroke: "#b45b1b", strokeDasharray: "3,3" }),
                Plot.line(circles, { x: "x", y: "y", z: "c", stroke: "#888888", clip: true }),
                Plot.dot(beacons, { x: "x", y: "y", fill: "#222222", r: 5, symbol: "square" }),
                Plot.dot(roots, { x: "x", y: "y", stroke: "#147a68", r: 7, strokeWidth: 2 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(path, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot(path, { x: "x", y: "y", fill: "#246bce", r: 3, clip: true }),
            ],
        })
        """,
        variables={
            "circles": _circles,
            "beacons": [{"x": float(a), "y": float(b)} for a, b in _B],
            "roots": [{"x": float(a), "y": float(b)} for a, b in (_truth, _mirror)],
            "path": _pts(_path),
            "before": _pts(_path0),
        },
        width=330,
        height=330,
    )
    _rows = [{"k": k, "e": float(max(e, 1e-17)), "run": "ε as set"} for k, e in enumerate(_err)]
    _rows += [{"k": k, "e": float(max(e, 1e-17)), "run": "ε = 1"} for k, e in enumerate(_errp)]
    _power = 'const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);'
    err_plot = ObservablePlot(
        _power + """
        return Plot.plot({
            width, height, marginLeft: 50,
            x: { domain: [0, 14], label: "iteration k" },
            y: { type: "log", domain: [1e-17, 100], ticks: [1e-16, 1e-12, 1e-8, 1e-4, 1], tickFormat: power, grid: true, label: "error e_k (m)" },
            color: { legend: true, domain: ["ε as set", "ε = 1"], range: ["#246bce", "#888888"] },
            marks: [
                Plot.line(rows, { x: "k", y: "e", stroke: "run", strokeWidth: 2, marker: "dot" }),
            ],
        });
        """,
        variables={"rows": _rows},
        width=330,
        height=330,
    )
    _p = order_estimates(_err)
    newton1 = {"status": _status, "steps": int(np.argmax(_err < 1e-12)) if np.any(_err < 1e-12) else None,
               "p": _p[-1] if _p else None, "upper": bool(_path[-1][1] >= 0), "err": _err, "eps": _v["eps"]}
    _side = "the upper solution (2.5, 2.0)" if newton1["upper"] else "the mirror solution (2.5, −2.0)"
    if _status == "singular":
        _msg = "The start lies on the beacon line: $J$ is singular, and the first step is not defined."
    elif newton1["steps"] is None:
        _msg = rf"After 14 steps the error is ${sci(_err[-1])}$ m, still above $10^{{-12}}$ m."
    else:
        _msg = rf"The run reaches {_side} with an error below $10^{{-12}}$ m after {newton1['steps']} steps."
    _order = "" if newton1["p"] is None else rf" The estimated order from the last three errors is $p = {newton1['p']:.2f}$."
    mo.vstack(
        [
            start,
            mo.hstack([map_plot, err_plot], justify="start", gap=1),
            mo.md(
                rf"""
                {_msg}{_order}
                Left: the beacons (black squares), the range circles, the two roots (teal rings) and the iterates (blue).
                The orange dashed line is the beacon line, where $J$ is singular. Dashed gray: the run before your last drag.
                Right: the error per step for your $\varepsilon$ and for plain Newton from the same start.
                """
            ),
        ],
        gap=0.6,
    )
    return (newton1,)


@app.cell(hide_code=True)
def _(mo, newton1):
    _e = newton1["err"]
    _small = [float(v) for v in _e if 1e-15 < v < 1e-1]
    _seq = ", ".join(f"${sci(v)}$" for v in _small[:4]) if _small else "none in range"
    mo.md(rf"""
    **Analogy.** Newton is a hiker who reads the local slope and walks straight to where that slope would reach sea level.
    On a smooth hill near the coast this is fast. On a plateau, the slope points far away.

    **Do.** Predict first, then drag to check:

    1. Start below the beacon line. Which root does the run find?
    2. Set the damping to 0.5. How many more steps does the run need?
    3. Put the start exactly on the beacon line. What happens?

    **Observe.** The errors between $10^{{-1}}$ and $10^{{-15}}$ m here are: {_seq}.
    With $\varepsilon = 1$ each exponent roughly doubles. With $\varepsilon = {newton1["eps"]:.2f}$ the error falls by the factor $1 - \varepsilon$ near the root.
    Each half plane is the basin of one root: the start side decides the answer. On the beacon line the two roots merge, and $J$ is singular.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_near = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_near])
    return (check_near,)


@app.cell(hide_code=True)
def _(check_near, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_near.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Far from the root the tangent lies: overshoot and damping

    Section 1 started close to the root. What happens far from it?
    The course lists three conditions for Newton-Raphson. $f$ is differentiable, the Jacobian is invertible, and the linearization is a good model.
    The third condition fails on a saturating curve. A motor gives the torque $\tau(i) = 2\tanh(i/1.5)$ N m, and we want $\tau = 1.2$ N m.
    Far out on the flat part, the slope is tiny. The tangent then reaches zero far away, on the other flat side, where the slope is even smaller.
    So plain Newton runs away. Damping with a small $\varepsilon$ shortens the first steps and keeps the iterates on the steep part.
    Line search methods choose $\varepsilon$ at each step (Nocedal and Wright, chapter 11).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    motor = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"i_0 &= \note{ii}{\tangle{i0}}\ \text{A} \\"
                r"i_{k+1} &= i_k - \note{ed}{\tangle{eps}} \cdot \frac{\tau(i_k) - 1.2}{\tau'(i_k)}"
                r"\end{aligned}"
            ),
            parameters={
                "i0": {"value": 2.5, "min_value": -4.0, "max_value": 4.0, "step": 0.05, "digits": 2, "color": STATE},
                "eps": {"value": 1.0, "min_value": 0.1, "max_value": 1.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={"ii": "start current", "ed": "damping"},
            theme="light",
        )
    )
    return (motor,)


@app.cell(hide_code=True)
def _():
    interval = plain_newton_interval()
    return (interval,)


@app.cell(hide_code=True)
def _(ObservablePlot, interval, motor, mo):
    _i0, _eps = motor.values["i0"], motor.values["eps"]
    _i00, _eps0 = motor.committed_values["i0"], motor.committed_values["eps"]
    _tau, _istar = current_target()
    _path = newton_1d(_i0, _eps)
    _path0 = newton_1d(_i00, _eps0)
    _grid = np.linspace(-6.0, 6.0, 241)
    _zig = []
    for _a, _b in zip(_path[:-1], _path[1:]):
        _g = float(torque(_a)) - _tau
        _zig += [{"x": float(_a), "y": 0.0}, {"x": float(_a), "y": _g}, {"x": float(_b), "y": 0.0}]
    _zig0 = []
    for _a, _b in zip(_path0[:-1], _path0[1:]):
        _zig0 += [{"x": float(_a), "y": 0.0}, {"x": float(_a), "y": float(torque(_a)) - _tau}, {"x": float(_b), "y": 0.0}]
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            x: { domain: [-6, 6], label: "current i (A)" },
            y: { domain: [-3.5, 1.2], grid: true, label: "τ(i) − 1.2 (N m)" },
            marks: [
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(curve, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(zig, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1.5, clip: true }),
                Plot.dot([root], { x: "x", y: "y", stroke: "#147a68", r: 7, strokeWidth: 2 }),
            ],
        })
        """,
        variables={
            "curve": [{"x": float(a), "y": float(torque(a)) - _tau} for a in _grid],
            "zig": _zig,
            "before": _zig0,
            "root": {"x": _istar, "y": 0.0},
        },
        width=340,
        height=300,
    )
    _err = np.abs(_path - _istar)
    _err1 = np.abs(newton_1d(_i0, 1.0) - _istar)
    _rows = [{"k": k, "e": float(np.clip(e, 1e-17, 1e6)), "run": "ε as set"} for k, e in enumerate(_err)]
    _rows += [{"k": k, "e": float(np.clip(e, 1e-17, 1e6)), "run": "ε = 1"} for k, e in enumerate(_err1)]
    _power = 'const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);'
    run_plot = ObservablePlot(
        _power + """
        return Plot.plot({
            width, height, marginLeft: 50,
            x: { domain: [0, 14], label: "iteration k" },
            y: { type: "log", domain: [1e-17, 1e6], ticks: [1e-16, 1e-12, 1e-8, 1e-4, 1, 1e4], tickFormat: power, grid: true, label: "|i_k − i*| (A)" },
            color: { legend: true, domain: ["ε as set", "ε = 1"], range: ["#246bce", "#888888"] },
            marks: [Plot.line(rows, { x: "k", y: "e", stroke: "run", strokeWidth: 2, marker: "dot" })],
        });
        """,
        variables={"rows": _rows},
        width=330,
        height=300,
    )
    motor2 = {"end": float(_path[-1]), "ok": bool(_err[-1] < 1e-9), "plain_ok": bool(_err1[-1] < 1e-9),
              "first": float(_path[1]) if len(_path) > 1 else float(_path[0]), "interval": interval, "istar": _istar}
    if motor2["ok"]:
        _fate = r"converges to $i^\star$"
    elif abs(motor2["end"]) >= 1e6:
        _fate = "runs away beyond $10^6$ A"
    else:
        _fate = rf"ends at $i = {sci(motor2['end'])}$ A after 14 steps, not at $i^\star$"
    mo.vstack(
        [
            motor,
            mo.hstack([curve_plot, run_plot], justify="start", gap=1),
            mo.md(
                rf"""
                The root is $i^\star = 1.5\,\operatorname{{atanh}}(0.6) = {_istar:.4f}$ A. From $i_0 = {_i0:.2f}$ A the first step lands at $i_1 = {sci(motor2["first"])}$ A, and the run {_fate}.
                Left: the curve (purple) and the Newton steps (blue): up to the curve, along the tangent, back to zero. Dashed gray: the run before your last drag.
                Right: the error per step for your $\varepsilon$ and for plain Newton from the same start.
                """
            ),
        ],
        gap=0.6,
    )
    return (motor2,)


@app.cell(hide_code=True)
def _(mo, motor2):
    _plain = "converges" if motor2["plain_ok"] else "fails"
    mo.md(rf"""
    **Analogy.** On a nearly flat road, a small slope suggests the sea is a hundred kilometers away. Walking all the way there on that guess is a bad idea.

    **Do.** Predict first, then drag to check:

    1. Move the start from 0 A outwards. At which start does plain Newton first fail?
    2. Keep a start of 3 A and lower the damping. Which value first rescues the run?
    3. With a rescued run, watch the last steps. Is the convergence still quadratic?

    **Observe.** Plain Newton converges only for starts between ${motor2["interval"][0]:.3f}$ and ${motor2["interval"][1]:.3f}$ A; from your start it {_plain}.
    Past that point the first tangent lands on the far flat side, and each later step is longer.
    Damping rescues far starts, but near the root it costs the quadratic rate.
    The error then falls only by the factor $1 - \varepsilon$ per step.
    A line search gets both: it damps far away and takes full steps near the root.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_far = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_far])
    return (check_far,)


@app.cell(hide_code=True)
def _(check_far, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_far.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Proof idea: why the error squares": mo.md(r"""
            Why compare with Taylor? The Newton step follows the tangent, and Taylor (T3) bounds how far $f$ leaves its tangent.
            Taylor at $x_k$ with the root $x^\star$: $0 = f(x^\star) = f(x_k) + J(x_k)(x^\star - x_k) + R_k$, with $\|R_k\| \le \tfrac{L}{2} e_k^2$ if $J$ is $L$-Lipschitz.
            The Newton step solves $f(x_k) + J(x_k)(x_{k+1} - x_k) = 0$. Subtract the two equations: $J(x_k)(x_{k+1} - x^\star) = R_k$.
            So $e_{k+1} \le \|J(x_k)^{-1}\|\,\tfrac{L}{2}\,e_k^2$. Near the root $\|J^{-1}\|$ stays bounded, and the error squares.
            With damping, $x_{k+1} - x^\star = (1 - \varepsilon)(x_k - x^\star) + \varepsilon J^{-1} R_k$: the first term dominates, a linear rate.
            Tests: `test_newton_converges_quadratically`, `test_damped_newton_converges_linearly_with_rate_one_minus_eps`, `test_newton_on_a_square_root_doubles_the_digits`.
            Source: Nocedal and Wright (2006), section 11.1.
            """),
            "Derivation: the Jacobian of range readings": mo.md(r"""
            Why care about $J$? Every Newton step solves a system with it (T2), so a singular $J$ stops the method.
            The gradient of $\|x - b\|$ is $(x - b)/\|x - b\|$ (T4): the unit vector from the beacon to $x$.
            So the rows of $J$ are two unit vectors. They are parallel exactly when $x$ lies on the line through both beacons; then $\det J = 0$.
            Close to that line, $J$ is nearly singular: range noise then moves the solution a lot. Navigation calls this a poor geometry.
            Tests: `test_jacobian_matches_central_differences`, `test_the_jacobian_is_singular_on_the_beacon_line`, `test_start_side_decides_the_solution`.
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

            **Teach back.** An inverse kinematics solver uses plain Newton steps. It works in tests but sometimes flings the arm far away in the field.
            Explain the likely cause with the three conditions of Newton-Raphson, and name two fixes.
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Near a singular posture the Jacobian is almost singular, so $J^{-1}f$ is huge: the second condition nearly fails.
            Far from the target, the linearization is a poor model of the arm: the third condition fails.
            Fixes: damp or limit the step (a line search, or a trust region), and regularize the solve near singularities.
            Damped least squares does the second; see the inverse kinematics notebook in the table above.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the first derivation.
            Then read section 6.2 of the ROB 501 textbook (pages 121 and 122).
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
