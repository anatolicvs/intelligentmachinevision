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
def pendulum():
    """g / l (1/s^2) of a 0.5 m pendulum joint, and the state at the start of the step: angle (rad), rate (rad/s)."""
    return 9.81 / 0.5, np.array([1.0, 0.0])


@app.function
def dynamics(x, b):
    """f(x) = (omega, -(g/l) sin theta - b omega) for x = (theta, omega) and viscous damping b (1/s)."""
    gl, _ = pendulum()
    return np.array([x[1], -gl * math.sin(x[0]) - b * x[1]])


@app.function
def step_map(x, h, b):
    """T(x) = x_k + h f(x): its fixed point is the implicit (backward) Euler step from x_k."""
    return pendulum()[1] + h * dynamics(x, b)


@app.function
def contraction_constant(h, b):
    """A Lipschitz constant of T in the max norm: h max(1, g/l + b), from the row sums of the Jacobian of f."""
    gl, _ = pendulum()
    return h * max(1.0, gl + b)


@app.function
def implicit_step_newton(h, b, iters=30):
    """The fixed point of T by Newton on x - T(x) = 0 (a reference that works for every step size)."""
    gl, x = pendulum()
    x = x.copy()
    for _ in range(iters):
        J = np.eye(2) - h * np.array([[0.0, 1.0], [-gl * math.cos(x[0]), -b]])
        x = x - np.linalg.solve(J, x - step_map(x, h, b))
    return x


@app.function
def local_rate(h, b):
    """Spectral radius of the Jacobian of T at its fixed point: the true local rate of the iteration."""
    gl, _ = pendulum()
    x = implicit_step_newton(h, b)
    return float(np.max(np.abs(np.linalg.eigvals(h * np.array([[0.0, 1.0], [-gl * math.cos(x[0]), -b]])))))


@app.function
def fixed_point_run(h, b, n=40):
    """Iterates x_(j+1) = T(x_j) from x_0 = x_k. Stops early if they leave |x| < 1e6."""
    x = pendulum()[1].copy()
    xs = [x.copy()]
    for _ in range(n):
        x = step_map(x, h, b)
        if not np.all(np.abs(x) < 1e6):
            break
        xs.append(x.copy())
    return np.array(xs)


@app.function
def logcosh(x):
    """log(cosh(x)) without overflow."""
    a = np.abs(np.asarray(x, dtype=float))
    return a + np.log1p(np.exp(-2.0 * a)) - math.log(2.0)


@app.function
def l1_gap(n, k):
    """||tanh(k n t) - tanh(n t)||_1 on [-1, 1], in closed form: (2/n) (logcosh(k n)/k - logcosh(n))."""
    return float(2.0 / n * (logcosh(k * n) / k - logcosh(n)))


@app.function
def sup_gap(n, k, grid=20001):
    """max over [-1, 1] of |tanh(k n t) - tanh(n t)|, on a fine grid in s = n t (the gap is below 1e-8 for s > 10)."""
    s = np.linspace(0.0, min(float(n), 10.0), grid)
    return float(np.max(np.tanh(k * s) - np.tanh(s)))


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
        ("State the contraction mapping theorem.",
         "If T maps a complete set S into itself and |T(x) - T(y)| <= c |x - y| with c < 1, then T has exactly one "
         "fixed point in S, and $x_{n+1}$ = T($x_{n}$) converges to it from every start in S."),
        ("Give the a priori error bound of a contraction.",
         "|$x_{n}$ - x*| <= $c^{n}$ / (1 - c) |$x_{1}$ - $x_{0}$|. It tells in advance how many steps reach a tolerance."),
        ("Give the a posteriori error bound of a contraction.",
         "|$x_{n}$ - x*| <= c / (1 - c) |$x_{n}$ - $x_{n-1}$|. It uses the last step, so it is a stop rule."),
        ("When does fixed-point iteration solve an implicit Euler step x = $x_{k}$ + h f(x)?",
         "When h L < 1 with L a Lipschitz constant of f: then T(x) = $x_{k}$ + h f(x) is a contraction. "
         "A stiff joint has a large L, so the step must be small; Newton has no such limit."),
        ("What is a Cauchy sequence, and why is completeness needed?",
         "Terms get arbitrarily close to each other. In a complete space every Cauchy sequence has a limit in the space; "
         "without completeness the limit can lie outside."),
        ("Give a Cauchy sequence of continuous functions without a continuous limit.",
         "tanh(n t) on [-1, 1] in the 1-norm: it is Cauchy and tends to the step sign(t). "
         "In the max norm the gaps stay near 0.3 (for k = 2), so it is not Cauchy there."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Contraction: distances shrink by c",
         r"$T$ is a contraction when $\lVert T(x) - T(y)\rVert \le c\,\lVert x - y\rVert$ for one $c < 1$ and all $x, y$."),
        ("T2", "Geometric series: 1/(1-c)",
         r"The geometric series $1 + c + c^2 + \dots$ sums to $1/(1 - c)$ for every $c$ with $0 \le c < 1$."),
        ("T3", "Triangle inequality",
         r"For all $x, y, z$: $\lVert x - z\rVert \le \lVert x - y\rVert + \lVert y - z\rVert$."),
        ("T4", "Complete: Cauchy sequences converge",
         r"A space is complete when every Cauchy sequence in it has a limit in the space. "
         r"The terms of a Cauchy sequence get arbitrarily close to each other."),
        ("T5", "Spectral radius at most a norm",
         r"For every square matrix $A$ and every induced norm: $\rho(A) \le \lVert A\rVert$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Iterates form a Cauchy sequence", ["T1", "T2", "T3"]),
        ("F", "Complete space: a unique fixed point", ["C", "T4"]),
        ("B", "A priori and a posteriori bounds", ["C", "T2"]),
        ("G", "Stop rule and safe step size", ["F", "B", "T5"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "What is 1 + 0.5 + 0.25 + 0.125 + ... without end?",
         "2", ["1.875", "Infinity"],
         r"A geometric series with ratio $c = 0.5$ sums to $1/(1 - c) = 2$. The answer 1.875 stops after four terms. "
         "If this was new, read [Recursive least squares](02_recursive_least_squares.py), section 2: "
         "its weights form the same series."),
        ("footing", "What is the smallest L with |f(x) - f(y)| <= L |x - y| for all x, y, for f(x) = 2 sin(x/4)?",
         "0.5", ["2", "0.25"],
         r"By the mean value theorem, $L$ is the largest slope: $\max \lvert f'\rvert = 2 \cdot \tfrac14 = 0.5$. "
         "The answer 2 uses the height of the curve, not its slope. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 1."),
        ("footing", "The matrix [[0, 1], [-4, 0]] has the eigenvalues 2i and -2i. What is its spectral radius?",
         "2", ["0", "4"],
         r"The spectral radius is the largest $\lvert\lambda\rvert$, here $\lvert \pm 2i\rvert = 2$. The answer 0 reads only the real parts. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 2."),
        (1, "c = 0.5, and the first iteration moves x by 1. At most how far is x3 from the fixed point?",
         "0.25", ["0.125", "2"],
         r"A priori: $\frac{c^n}{1 - c}\lVert x_1 - x_0\rVert = \frac{0.125}{0.5} \cdot 1 = 0.25$. "
         r"The answer 0.125 drops the factor $1/(1 - c)$ that collects all later steps (T2)."),
        (1, "b = 20 s⁻¹ and g/l = 19.62 s⁻². Below which time step h does the guarantee c < 1 hold?",
         "Below 0.0252 s", ["Below 0.0510 s", "Below 0.0500 s"],
         r"$c = h\,\max(1, g/l + b) < 1$ gives $h < 1/39.62 = 0.0252$ s. "
         "The answer 0.0510 s forgets the damping. Stiff damping shrinks the safe step."),
        (2, "You double n. What happens to the 1-norm gap between $f_{n}$ and $f_{2n}$, for large n?",
         "It halves", ["It stays the same", "It doubles"],
         r"The gap is about $\frac{2\ln 2}{n}(1 - \tfrac1k)$ (third derivation), so it halves when $n$ doubles. "
         "The answer 'It stays the same' describes the max-norm gap."),
        (2, "In which norm do the ramps tanh(n t) form a Cauchy sequence?",
         "In the 1-norm only", ["In the max norm only", "In both norms"],
         r"The 1-norm gaps shrink like $1/n$. The max-norm gap stays at 0.300 for $k = 2$ and every large $n$. "
         "In the 1-norm the limit sign(t) is not continuous, so that space is not complete (T4)."),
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
def test_the_fixed_point_is_the_implicit_euler_step():
    for h, b in [(0.01, 5.0), (0.05, 40.0)]:
        x = implicit_step_newton(h, b)
        assert np.allclose(x, step_map(x, h, b), atol=1e-13)


@app.function
def test_the_lipschitz_constant_bounds_every_pair():
    # 2,000 seeded random pairs near the start state.
    rng = np.random.default_rng(1)
    for h, b in [(0.01, 5.0), (0.03, 20.0)]:
        c = contraction_constant(h, b)
        for _ in range(1000):
            x, y = rng.normal(0.0, 1.0, 2), rng.normal(0.0, 1.0, 2)
            assert np.max(np.abs(step_map(x, h, b) - step_map(y, h, b))) <= c * np.max(np.abs(x - y)) + 1e-14


@app.function
def test_a_priori_and_a_posteriori_bounds_hold():
    h, b = 0.02, 10.0
    c = contraction_constant(h, b)
    assert c < 1.0
    xs = fixed_point_run(h, b)
    xstar = implicit_step_newton(h, b)
    d1 = np.max(np.abs(xs[1] - xs[0]))
    for n in range(1, len(xs)):
        err = np.max(np.abs(xs[n] - xstar))
        assert err <= c ** n / (1.0 - c) * d1 + 1e-15
        assert err <= c / (1.0 - c) * np.max(np.abs(xs[n] - xs[n - 1])) + 1e-15


@app.function
def test_iteration_diverges_when_the_local_rate_exceeds_one():
    for h, b in [(0.05, 40.0), (0.04, 60.0)]:
        assert local_rate(h, b) > 1.0
        assert len(fixed_point_run(h, b)) < 41 or np.max(np.abs(fixed_point_run(h, b)[-1])) > 1e3


@app.function
def test_the_guarantee_is_sufficient_not_necessary():
    # c >= 1 here, but the true local rate is below 1, so the iteration still converges.
    h, b = 0.02, 40.0
    assert contraction_constant(h, b) > 1.0 and local_rate(h, b) < 1.0
    assert np.allclose(fixed_point_run(h, b, 200)[-1], implicit_step_newton(h, b), atol=1e-10)


@app.function
def test_every_start_reaches_the_same_fixed_point():
    h, b = 0.01, 5.0
    rng = np.random.default_rng(2)
    target = implicit_step_newton(h, b)
    for _ in range(20):
        x = rng.normal(0.0, 2.0, 2)
        for _ in range(200):
            x = step_map(x, h, b)
        assert np.allclose(x, target, atol=1e-12)


@app.function
def test_tanh_ramps_are_cauchy_in_l1_but_not_in_the_max_norm():
    # Closed form against a fine trapezoid rule, then the two behaviours.
    t = np.linspace(-1.0, 1.0, 400_001)
    for n, k in [(3.0, 2.0), (20.0, 4.0)]:
        quad = np.trapezoid(np.abs(np.tanh(k * n * t) - np.tanh(n * t)), t)
        assert abs(quad - l1_gap(n, k)) < 1e-6
    assert l1_gap(1000.0, 2.0) < 1e-3 and l1_gap(4000.0, 2.0) < l1_gap(1000.0, 2.0) / 3.9
    sups = [sup_gap(n, 2.0) for n in (16.0, 128.0, 1024.0)]
    assert max(sups) - min(sups) < 1e-6 and min(sups) > 0.29


@app.function
def test_quiz_answers():
    # Footing: the geometric series, the Lipschitz constant of 2 sin(x/4), the spectral radius 2.
    assert abs(sum(0.5 ** j for j in range(60)) - 2.0) < 1e-12 and abs(sum(0.5 ** j for j in range(4)) - 1.875) < 1e-12
    x = np.linspace(-10.0, 10.0, 200_001)
    f = 2.0 * np.sin(x / 4.0)
    assert abs(float(np.max(np.abs(np.diff(f) / np.diff(x)))) - 0.5) < 1e-6
    assert abs(float(np.max(np.abs(np.linalg.eigvals(np.array([[0.0, 1.0], [-4.0, 0.0]]))))) - 2.0) < 1e-12
    # Section 1: the a priori bound 0.125 / 0.5 = 0.25; the safe step 1 / (19.62 + 20) = 0.0252 s.
    assert abs(0.5 ** 3 / (1.0 - 0.5) - 0.25) < 1e-12
    gl, _ = pendulum()
    assert abs(1.0 / (gl + 20.0) - 0.0252) < 5e-5 and abs(1.0 / gl - 0.0510) < 5e-5
    assert contraction_constant(0.0252, 20.0) < 1.0 < contraction_constant(0.0253, 20.0)
    # Section 2: the 1-norm gap halves when n doubles; the max-norm gap stays 0.300 for k = 2.
    assert abs(l1_gap(2048.0, 2.0) / l1_gap(1024.0, 2.0) - 0.5) < 1e-6
    assert all(abs(sup_gap(n, 2.0) - 0.300) < 5e-4 for n in (16.0, 128.0, 1024.0))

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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Contraction mappings: when an iteration must converge

    A physics engine steps a stiff, damped robot joint with the implicit Euler rule $x_{k+1} = x_k + h f(x_{k+1})$.
    The new state appears on both sides. The simplest solver repeats $x \leftarrow x_k + h f(x)$ until nothing changes.
    Does that loop converge, how fast, and when must we stop? The contraction mapping theorem answers all three.

    | Where this idea lives in the repository | File |
    |---|---|
    | Implicit against explicit integration of a robot arm in MuJoCo | [`fundamentals/mujoco_basics/tests/test_mujoco_basics.py`](../../fundamentals/mujoco_basics/tests/test_mujoco_basics.py) |
    | The Bellman operator is a contraction | [`rl/02_value_iteration.py`](../rl/02_value_iteration.py) |
    | Newton-Raphson: the fast solver for the same step | [`08_newton_raphson.py`](08_newton_raphson.py) |

    Notation: the joint is a pendulum with $g/l = 19.62$ s⁻² and viscous damping $b$. The state is $x = (\theta, \omega)$.
    $f(x) = (\omega,\ -(g/l)\sin\theta - b\,\omega)$, and the step starts at $x_k = (1, 0)$. We use the max norm $\|x\|_\infty = \max(|\theta|, |\omega|)$.

    Source: ROB 501, Mathematics for Robotics, University of Michigan ([course repository](https://github.com/michiganrobotics/rob501)).
    The textbook by J. Grizzle (2022) defines Cauchy sequences (Definition 6.29, page 124) and complete spaces (Definition 6.34, page 126).
    It states the contraction mapping theorem as Theorem 6.41 and proves it with a geometric series (page 127).
    Lecture 23 of the 2018 notes covers the same material.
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
    ## 1. A contraction converges, and it tells you when to stop

    The implicit step needs the $x$ with $x = T(x)$. Does repeating $T$ find it, and when can we stop?
    $T$ is a contraction if $\|T(x) - T(y)\| \le c\,\|x - y\|$ for some $c < 1$ (T1). Then each step shrinks the gap between successive iterates by $c$.
    The gaps form a geometric series (T2), and the triangle inequality (T3) bounds every later distance by their sum.
    So the iterates are a Cauchy sequence. In a complete space (T4) it has a limit $x^\star$, and $T(x^\star) = x^\star$.
    Two bounds follow. A priori: $\|x_n - x^\star\| \le \frac{c^n}{1 - c}\|x_1 - x_0\|$. A posteriori: $\|x_n - x^\star\| \le \frac{c}{1 - c}\|x_n - x_{n-1}\|$.
    For $T(x) = x_k + h f(x)$, $c = h\,\max(1, g/l + b)$ is a valid constant. So a stiff joint (large $b$) forces a small step $h$.
    The constant is only sufficient: the true local rate is the spectral radius $\rho$ of $h\,\partial f/\partial x$ at the fixed point.
    A spectral radius never exceeds a norm (T5), so $\rho \le c$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    joint = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x &\leftarrow x_k + \note{hh}{\tangle{h}} \cdot f(x)\ \ (\text{s}) \\"
                r"b &= \note{bb}{\tangle{b}}\ \text{s}^{-1}"
                r"\end{aligned}"
            ),
            parameters={
                "h": {"value": 0.01, "min_value": 0.002, "max_value": 0.06, "step": 0.001, "digits": 3, "color": MODEL},
                "b": {"value": 20.0, "min_value": 0.0, "max_value": 80.0, "step": 1.0, "digits": 0, "color": MODEL},
            },
            notes={"hh": "time step", "bb": "joint damping"},
            theme="light",
        )
    )
    return (joint,)


@app.cell(hide_code=True)
def _(ObservablePlot, joint, mo):
    _h, _b = joint.values["h"], joint.values["b"]
    _h0, _b0 = joint.committed_values["h"], joint.committed_values["b"]
    _c, _rho = contraction_constant(_h, _b), local_rate(_h, _b)
    _xs = fixed_point_run(_h, _b)
    _xstar = implicit_step_newton(_h, _b)
    _err = np.max(np.abs(_xs - _xstar), axis=1)
    _xs0 = fixed_point_run(_h0, _b0)
    _err0 = np.max(np.abs(_xs0 - implicit_step_newton(_h0, _b0)), axis=1)
    _d1 = float(np.max(np.abs(_xs[1] - _xs[0])))
    _prior = [{"n": n, "e": float(min(_c ** n / (1 - _c) * _d1, 1e6))} for n in range(41)] if _c < 1 else []
    _power = 'const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);'
    run_plot = ObservablePlot(
        _power + """
        return Plot.plot({
            width, height, marginLeft: 50,
            x: { domain: [0, 40], label: "iteration n" },
            y: { type: "log", domain: [1e-17, 1e6], ticks: [1e-16, 1e-12, 1e-8, 1e-4, 1, 1e4], tickFormat: power, grid: true, label: "‖xₙ − x*‖∞" },
            marks: [
                Plot.line(prior, { x: "n", y: "e", stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "n", y: "e", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "n", y: "e", stroke: "#246bce", strokeWidth: 2, marker: "dot" }),
            ],
        });
        """,
        variables={
            "rows": [{"n": n, "e": float(np.clip(e, 1e-17, 1e6))} for n, e in enumerate(_err)],
            "before": [{"n": n, "e": float(np.clip(e, 1e-17, 1e6))} for n, e in enumerate(_err0)],
            "prior": _prior,
        },
        width=340,
        height=300,
    )
    _hs = np.linspace(0.002, 0.06, 59)
    _rows = ([{"h": float(h), "v": float(contraction_constant(h, _b)), "kind": "guarantee c"} for h in _hs]
             + [{"h": float(h), "v": float(local_rate(h, _b)), "kind": "true rate ρ"} for h in _hs])
    rate_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            x: { domain: [0, 0.06], label: "time step h (s)" },
            y: { domain: [0, 3], grid: true, label: "rate per iteration" },
            color: { legend: true, domain: ["guarantee c", "true rate ρ"], range: ["#6f5cbd", "#246bce"] },
            marks: [
                Plot.ruleY([1], { stroke: "#b45b1b", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "h", y: "v", stroke: "kind", strokeWidth: 2, clip: true }),
                Plot.ruleX([h], { stroke: "#6f5cbd", strokeOpacity: 0.6 }),
            ],
        })
        """,
        variables={"rows": _rows, "h": _h},
        width=330,
        height=300,
    )
    _tol = 1e-10
    _need = None if _c >= 1 else math.ceil(math.log(_tol * (1 - _c) / max(_d1, 1e-300)) / math.log(_c))
    _hit = np.nonzero(_err < _tol)[0]
    fp1 = {"c": _c, "rho": _rho, "need": _need, "hit": int(_hit[0]) if len(_hit) else None,
           "hmax": 1.0 / max(1.0, pendulum()[0] + _b), "b": _b}
    if _c < 1:
        _verdict = rf"$c = {_c:.3f} < 1$: a contraction. The a priori bound needs {_need} iterations for $10^{{-10}}$"
    else:
        _verdict = rf"$c = {_c:.3f} \ge 1$: no guarantee from this constant"
    _real = (f"the run reaches 10⁻¹⁰ after {fp1['hit']} iterations" if fp1["hit"] is not None
             else "the run does not reach 10⁻¹⁰ within 40 iterations")
    mo.vstack(
        [
            joint,
            mo.hstack([run_plot, rate_plot], justify="start", gap=1),
            mo.md(
                rf"""
                {_verdict}; {_real}. The true local rate is $\rho = {_rho:.3f}$.
                The guarantee holds for $h < 1/\max(1, g/l + b) = {fp1["hmax"]:.4f}$ s.
                Left: the error of each iterate (blue) and the a priori bound (dotted, only when $c < 1$).
                Dashed gray: the run before your last drag.
                Right: the guaranteed constant $c$ and the true rate $\rho$ against the step; the orange line is rate 1.
                """
            ),
        ],
        gap=0.6,
    )
    return (fp1,)


@app.cell(hide_code=True)
def _(fp1, mo):
    _gap = "fits" if fp1["c"] < 1 else ("misses, although the loop converges" if fp1["rho"] < 1 else "misses, and the loop diverges")
    mo.md(rf"""
    **Analogy.** Fold a map of the city and drop it on a table in that city. If each fold shrinks the distances, one point of the map lies exactly above its real place.
    Repeated shrinking finds it.

    **Do.** Predict first, then drag to check:

    1. Raise the damping $b$ at a fixed step. When does the guarantee $c$ pass 1?
    2. Raise $h$ until the blue curve turns up. Is $\rho$ then above or below 1?
    3. Find a setting with $c > 1$ that still converges. What does that say about $c$?

    **Observe.** Here the guarantee {_gap}. The a priori bound always lies above the blue curve, as the theorem promises.
    The true rate $\rho$ is never above $c$, because a spectral radius never exceeds a norm.
    Stiff damping ($b = {fp1["b"]:.0f}$ s⁻¹) shrinks the safe step. Newton-Raphson has no such limit, which is why physics engines use it for stiff joints.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_contraction = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_contraction])
    return (check_contraction,)


@app.cell(hide_code=True)
def _(check_contraction, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_contraction.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Completeness: a Cauchy sequence needs somewhere to land

    Section 1 needed a complete space (T4). Is that a real condition, or a formality?
    The proof shows that the iterates are a Cauchy sequence: their gaps shrink to zero. A limit then exists only if the space is complete.
    $\mathbb{R}^n$ with any norm is complete. Spaces of functions depend on the norm.
    Take smooth torque commands $f_n(t) = \tanh(n t)$ on $[-1, 1]$, which approach a bang-bang command $\operatorname{sign}(t)$ as $n$ grows.
    In the 1-norm $\|g\|_1 = \int |g|\,dt$, the gaps $\|f_{kn} - f_n\|_1$ shrink like $1/n$: the sequence is Cauchy, but its limit is not continuous.
    In the max norm the gaps stay the same for every $n$, so the sequence is not even Cauchy there.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    ramps = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"f_n(t) &= \tanh(n t),\quad n = 2^{\note{jj}{\tangle{j}}} \\"
                r"\text{compare } f_n &\text{ with } f_{\note{kk}{\tangle{k}} \cdot n}"
                r"\end{aligned}"
            ),
            parameters={
                "j": {"value": 3, "min_value": 0, "max_value": 12, "step": 1, "digits": 0, "color": DATA},
                "k": {"value": 2, "min_value": 2, "max_value": 8, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"jj": "log2 of the sharpness", "kk": "ratio of the sharpness"},
            theme="light",
        )
    )
    return (ramps,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ramps):
    _j, _k = int(round(ramps.values["j"])), int(round(ramps.values["k"]))
    _j0 = int(round(ramps.committed_values["j"]))
    _n = 2.0 ** _j
    _t = np.linspace(-1.0, 1.0, 801)
    _fun = ([{"t": float(a), "y": float(np.tanh(_n * a)), "f": "f_n"} for a in _t]
            + [{"t": float(a), "y": float(np.tanh(_k * _n * a)), "f": "f_kn"} for a in _t]
            + [{"t": float(a), "y": float(np.sign(a)), "f": "sign(t)"} for a in _t])
    _before = [{"t": float(a), "y": float(np.tanh(2.0 ** _j0 * a))} for a in _t]
    fun_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40,
            x: { domain: [-1, 1], label: "time t (s)" },
            y: { domain: [-1.2, 1.2], grid: true, label: "torque command" },
            color: { legend: true, domain: ["f_n", "f_kn", "sign(t)"], range: ["#246bce", "#6f5cbd", "#888888"] },
            marks: [
                Plot.line(before, { x: "t", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(fun, { x: "t", y: "y", z: "f", stroke: "f", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"fun": _fun, "before": _before},
        width=320,
        height=300,
    )
    _js = np.arange(0, 13)
    _rows = ([{"j": int(j), "d": l1_gap(2.0 ** j, _k), "norm": "1-norm"} for j in _js]
             + [{"j": int(j), "d": sup_gap(2.0 ** j, _k), "norm": "max norm"} for j in _js])
    ramp2 = {"l1": l1_gap(_n, _k), "sup": sup_gap(_n, _k), "n": _n, "k": _k}
    gap_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { domain: [0, 12], ticks: [0, 3, 6, 9, 12], tickFormat: (d) => String(2 ** d), label: "sharpness n (log scale)" },
            y: { type: "log", domain: [1e-4, 2], ticks: [1e-4, 1e-3, 1e-2, 1e-1, 1], tickFormat: (d) => String(d), grid: true, label: "gap between f_n and f_kn" },
            color: { legend: true, domain: ["1-norm", "max norm"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.line(rows, { x: "j", y: "d", stroke: "norm", strokeWidth: 2, marker: "dot" }),
                Plot.ruleX([j], { stroke: "#246bce", strokeOpacity: 0.6 }),
            ],
        })
        """,
        variables={"rows": _rows, "j": _j},
        width=340,
        height=300,
    )
    mo.vstack(
        [
            ramps,
            mo.hstack([fun_plot, gap_plot], justify="start", gap=1),
            mo.md(
                rf"""
                With $n = {_n:.0f}$ and $k = {_k}$: $\|f_{{kn}} - f_n\|_1 = {sci(ramp2["l1"])}$ and $\|f_{{kn}} - f_n\|_\infty = {ramp2["sup"]:.3f}$.
                Left: $f_n$, $f_{{kn}}$ and the bang-bang limit; dashed gray is $f_n$ before your last drag.
                Right: both gaps against $n$. The blue line marks your $n$.
                """
            ),
        ],
        gap=0.6,
    )
    return (ramp2,)


@app.cell(hide_code=True)
def _(mo, ramp2):
    mo.md(rf"""
    **Analogy.** Steps that get ever shorter bring you to a door. If the floor has a hole exactly at that door, you arrive nowhere. Completeness says the floor has no holes.

    **Do.** Predict first, then drag to check:

    1. Double $n$ a few times. How does the 1-norm gap change per doubling?
    2. Watch the max-norm gap while you raise $n$. Does it move?
    3. Raise $k$. Which gap grows, and why can it not pass 1?

    **Observe.** The 1-norm gap is ${sci(ramp2["l1"])}$ and halves with each doubling of $n$: the sequence is Cauchy in the 1-norm.
    The max-norm gap stays at {ramp2["sup"]:.3f} for every large $n$, because the ramp only gets narrower, never lower.
    So the continuous functions with the 1-norm are not complete: the limit $\operatorname{{sign}}(t)$ is missing.
    A contraction argument on such a space can fail. With the max norm the space is complete, and the theorem holds there.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_complete = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_complete])
    return (check_complete,)


@app.cell(hide_code=True)
def _(check_complete, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_complete.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Proof idea: the contraction mapping theorem": mo.md(r"""
            Why bound the gaps? A Cauchy sequence needs all later distances small, and the gaps add up to those distances (T3).
            By induction with T1, $\|x_{n+1} - x_n\| \le c^n\,\|x_1 - x_0\|$.
            For $m > n$ the triangle inequality and the geometric series (T2) give $\|x_m - x_n\| \le (c^n + \dots + c^{m-1})\|x_1 - x_0\| \le \frac{c^n}{1 - c}\|x_1 - x_0\|$.
            The right side tends to 0, so the sequence is Cauchy. Completeness (T4) gives a limit $x^\star$ in the set.
            $T$ is continuous (Lipschitz), so $T(x^\star) = \lim T(x_n) = \lim x_{n+1} = x^\star$.
            Two fixed points would satisfy $\|x^\star - y^\star\| = \|T(x^\star) - T(y^\star)\| \le c\,\|x^\star - y^\star\|$, so they agree.
            Let $m \to \infty$ in the second line: that is the a priori bound. Start the same sum at $x_{n-1}$: that is the a posteriori bound.
            Tests: `test_a_priori_and_a_posteriori_bounds_hold`, `test_every_start_reaches_the_same_fixed_point`.
            Source: textbook Theorem 6.41 and its proof (page 127).
            """),
            "Derivation: the constant of the implicit Euler map": mo.md(r"""
            Why the Jacobian? The mean value theorem turns a bound on the slope of $f$ into a Lipschitz constant of $T$.
            $T(x) - T(y) = h\,(f(x) - f(y))$. The Jacobian of $f$ is $\begin{bmatrix} 0 & 1 \\ -(g/l)\cos\theta & -b \end{bmatrix}$.
            Its max-norm (largest absolute row sum) is at most $\max(1, g/l + b)$. The mean value theorem then gives $c = h\,\max(1, g/l + b)$.
            Near the fixed point the error obeys $e_{n+1} \approx h\,J\,e_n$, so the true rate is the spectral radius $\rho(hJ) \le c$ (T5).
            Tests: `test_the_lipschitz_constant_bounds_every_pair`, `test_the_guarantee_is_sufficient_not_necessary`, `test_iteration_diverges_when_the_local_rate_exceeds_one`.
            """),
            "Derivation: the gaps of the tanh ramps": mo.md(r"""
            Why a closed form? For a large $n$ the ramp is narrow, and a coarse grid would miss it.
            For $t > 0$ and $k > 1$, $\tanh(knt) > \tanh(nt)$. So $\|f_{kn} - f_n\|_1 = 2\int_0^1 (\tanh(knt) - \tanh(nt))\,dt = \frac{2}{n}\big(\tfrac{\ln\cosh(kn)}{k} - \ln\cosh(n)\big)$.
            For large $n$, $\ln\cosh(x) \approx x - \ln 2$, so the gap is about $\frac{2\ln 2}{n}(1 - \tfrac1k)$: it halves when $n$ doubles.
            The max gap: substitute $s = nt$. The function $\tanh(ks) - \tanh(s)$ does not depend on $n$, so its maximum stays fixed once it lies inside $[0, n]$.
            Test: `test_tanh_ramps_are_cauchy_in_l1_but_not_in_the_max_norm`. Source: textbook Definitions 6.29 and 6.34 (pages 124 and 126).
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

            **Teach back.** Value iteration for a robot task uses the discount $\gamma = 0.99$. After 300 sweeps, two successive value functions differ by $10^{-3}$ in the max norm.
            How far can the current values still be from the true ones?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The Bellman operator is a contraction in the max norm with $c = \gamma = 0.99$.
            The a posteriori bound gives $\|V_n - V^\star\|_\infty \le \frac{0.99}{0.01} \cdot 10^{-3} = 0.099$.
            So a small change between sweeps does not mean a small error when $c$ is close to 1.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read Theorem 6.41 of the ROB 501 textbook (page 127).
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
