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
def throw_range(theta, v=6.0, h0=0.8, g=9.81):
    """Landing distance (m) of a ball thrown at angle theta (rad) with speed v (m/s) from the height h0 (m), no drag."""
    s, c = math.sin(theta), math.cos(theta)
    return v * c * (v * s + math.sqrt(v * v * s * s + 2.0 * g * h0)) / g


@app.function
def miss(theta_deg, D, h0=0.8):
    """f(theta) = range - D, with theta in degrees: its roots are the angles that hit the target."""
    return throw_range(math.radians(theta_deg), h0=h0) - D


@app.function
def symmetric_slope(f, x, h=1e-5):
    """(f(x + h) - f(x - h)) / (2h): the symmetric difference, error O(h^2)."""
    return (f(x + h) - f(x - h)) / (2.0 * h)


@app.function
def bisection(f, a, b, steps=40):
    """Bisection on [a, b]. Returns the list of midpoints, or None if f(a) and f(b) have the same sign."""
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        return None
    mids = []
    for _ in range(steps):
        m = 0.5 * (a + b)
        fm = f(m)
        mids.append(m)
        if fm == 0.0:
            break
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return mids


@app.function
def newton_1d(f, x0, steps=40, tol=1e-13):
    """Newton x <- x - f(x)/f'(x) with a symmetric-difference slope. Stops at |f| < tol or a flat slope."""
    xs = [x0]
    for _ in range(steps):
        x = xs[-1]
        fx = f(x)
        if abs(fx) < tol:
            break
        slope = symmetric_slope(f, x)
        if abs(slope) < 1e-14:
            break
        xs.append(x - fx / slope)
    return xs


@app.function
def linkage():
    """Our four-bar: ground a, crank b, rocker d (m). The coupler c is the slider of section 2."""
    return {"a": 4.0, "b": 1.2, "d": 2.5}


@app.function
def loop_residual(t2, c, t3, t4):
    """The loop-closure equations b e^{i t2} + c e^{i t3} - d e^{i t4} - a = 0, split in x and y. Works on arrays."""
    L = linkage()
    return (L["b"] * np.cos(t2) + c * np.cos(t3) - L["d"] * np.cos(t4) - L["a"],
            L["b"] * np.sin(t2) + c * np.sin(t3) - L["d"] * np.sin(t4))


@app.function
def loop_jacobian(c, t3, t4):
    """d(residual)/d(t3, t4) = [[-c sin t3, d sin t4], [c cos t3, -d cos t4]]; det = c d sin(t3 - t4)."""
    d = linkage()["d"]
    return np.array([[-c * math.sin(t3), d * math.sin(t4)], [c * math.cos(t3), -d * math.cos(t4)]])


@app.function
def assemblies(t2, c):
    """Both closed-form solutions (t3, t4): intersect the circle of radius c about the crank tip
    with the circle of radius d about the rocker pivot. Returns [] when no assembly exists.
    The first solution has the coupler joint left of the line from the crank tip to the rocker pivot.
    """
    L = linkage()
    tip = np.array([L["b"] * math.cos(t2), L["b"] * math.sin(t2)])
    pivot = np.array([L["a"], 0.0])
    v = pivot - tip
    dist = float(np.linalg.norm(v))
    if dist > c + L["d"] or dist < abs(c - L["d"]):
        return []
    along = (dist * dist + c * c - L["d"] ** 2) / (2.0 * dist)
    h = math.sqrt(max(c * c - along * along, 0.0))
    u = v / dist
    n = np.array([-u[1], u[0]])
    out = []
    for side in (1.0, -1.0):
        B = tip + along * u + side * h * n
        out.append((math.atan2(B[1] - tip[1], B[0] - tip[0]), math.atan2(B[1], B[0] - L["a"])))
    return out


@app.function
def newton_loop(t2, c, t3, t4, steps=30):
    """Newton-Raphson on the loop closure from the guess (t3, t4). Returns the list of iterates."""
    path = [(t3, t4)]
    for _ in range(steps):
        r = np.array(loop_residual(t2, c, t3, t4))
        if np.linalg.norm(r) < 1e-13:
            break
        J = loop_jacobian(c, t3, t4)
        if abs(np.linalg.det(J)) < 1e-12:
            break
        t3, t4 = np.array([t3, t4]) - np.linalg.solve(J, r)
        path.append((float(t3), float(t4)))
    return path


@app.function
def wrap(a):
    """An angle (rad) wrapped to [-pi, pi). Works on arrays."""
    return (np.asarray(a) + math.pi) % (2.0 * math.pi) - math.pi


@app.function
def basin_map(t2, c, n=61, steps=30):
    """Run Newton from an n x n grid of guesses in [-pi, pi]^2, all at once with arrays.

    Returns (labels as a flat list, rows from the top: 1 = first assembly, 2 = second, 0 = no convergence).
    """
    L = linkage()
    g = np.linspace(-math.pi, math.pi, n)
    T3, T4 = np.meshgrid(g, g[::-1])
    t3, t4 = T3.ravel().copy(), T4.ravel().copy()
    for _ in range(steps):
        r1, r2 = loop_residual(t2, c, t3, t4)
        j11, j12 = -c * np.sin(t3), L["d"] * np.sin(t4)
        j21, j22 = c * np.cos(t3), -L["d"] * np.cos(t4)
        det = j11 * j22 - j12 * j21
        safe = np.abs(det) > 1e-12
        det = np.where(safe, det, 1.0)
        t3 = np.where(safe, t3 - (j22 * r1 - j12 * r2) / det, t3)
        t4 = np.where(safe, t4 - (-j21 * r1 + j11 * r2) / det, t4)
    r1, r2 = loop_residual(t2, c, t3, t4)
    ok = np.hypot(r1, r2) < 1e-9
    labels = np.zeros(len(t3), dtype=int)
    for k, (s3, s4) in enumerate(assemblies(t2, c)):
        hit = ok & (np.abs(wrap(t4 - s4)) < 1e-6) & (np.abs(wrap(t3 - s3)) < 1e-6)
        labels[hit] = k + 1
    return labels.tolist()


@app.function
def joints(t2, c, t3):
    """The four joint positions O2, crank tip, coupler joint, O4 of the linkage."""
    L = linkage()
    tip = np.array([L["b"] * math.cos(t2), L["b"] * math.sin(t2)])
    B = tip + c * np.array([math.cos(t3), math.sin(t3)])
    return np.array([[0.0, 0.0], tip, B, [L["a"], 0.0]])


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does bisection need, and what does it guarantee?",
         "A bracket [a, b] with a sign change of a continuous f. Each step halves the bracket, so after k steps the root is within (b − a)/$2^{k+1}$."),
        ("How fast does Newton converge near a simple root?",
         "Quadratically: $e_{k+1}$ ≈ |f''/(2f')| $e_{k}$². The number of correct digits roughly doubles per step."),
        ("When does Newton fail on a scalar equation?",
         "Near a flat spot, f' ≈ 0: the tangent step is huge and can leave the region. It can also converge to a different root than the one you want."),
        ("What is the loop-closure equation of a four-bar linkage?",
         "b $e^{i\\theta ₂}$ + c $e^{i\\theta ₃}$ − d $e^{i\\theta ₄}$ − a = 0: walking around the loop returns to the start. Two real equations for θ₃ and θ₄."),
        ("When is the four-bar Jacobian singular?",
         "det J = c d sin(θ₃ − θ₄) = 0: coupler and rocker lie on one line. That is the toggle position, where the two assemblies meet."),
        ("Which assembly does Newton-Raphson find?",
         "The one whose basin holds the initial guess. A robot that tracks a linkage starts each solve from the previous solution."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Root: where f is zero",
         r"A root of $f$ is a point $x$ with $f(x) = 0$."),
        ("T2", "Sign change: a root between",
         r"Every continuous $f$ with opposite signs at $a$ and $b$ has a root between $a$ and $b$."),
        ("T3", "Tangent: the line of the slope",
         r"The tangent of $f$ at $x_k$ is the line $f(x_k) + f'(x_k)\,(x - x_k)$."),
        ("T4", "Closed loop: vectors sum to zero",
         "Walking around a closed chain of links returns to the start, so the link vectors add up to zero."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("B", "Bisection: halve the bracket", ["T1", "T2"]),
        ("N", "Newton: root of the tangent", ["T1", "T3"]),
        ("Q", "Quadratic near roots, wild on flats", ["N"]),
        ("L", "Loop closure: two equations", ["T4"]),
        ("R", "Newton-Raphson: Jacobian replaces slope", ["N", "L"]),
        ("G", "Pick the solver and the start", ["B", "Q", "R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "f(x) = x². What is the slope of its tangent at x = 3?",
         "6", ["9", "3", "2"],
         r"$f'(x) = 2x$, so the slope at 3 is 6. The answer 9 is the value $f(3)$, not the slope. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 1."),
        ("footing", "The symmetric difference (f(x+h) − f(x−h)) / 2h: its truncation error shrinks like which power of h?",
         "h²", ["h", "h³", "It does not shrink"],
         r"In $f(x+h) - f(x-h)$ the even terms of the two Taylor series cancel. "
         r"Divided by $2h$, the first error term is $h^2 f^{(3)}/6$. "
         "The answer h belongs to the one-sided difference (f(x+h) − f(x)) / h. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 3."),
        ("footing", "A 2 x 2 system J Δ = r has det J = 0. What does that mean for Δ?",
         "No unique solution exists", ["Δ = 0 is the only solution", "Δ is unique but large"],
         r"With $\det J = 0$ the two rows are parallel lines: they never meet or they coincide. "
         r"A unique but large $\Delta$ belongs to a small, nonzero $\det J$. "
         "If this was new, read [Linear systems](01_linear_systems.py), section 1."),
        (1, "How many bisection steps buy one more correct decimal digit?",
         "About 3.3", ["About 1", "About 10", "About 2"],
         r"Each step halves the bracket, and $2^{3.3} \approx 10$. "
         "One decimal digit means a factor 10 in the error. The answer about 10 confuses that factor with a count of steps."),
        (1, "Newton starts at 39.5 degrees, near the top of the range curve. Where does the first step land?",
         "Far outside 0 to 90 degrees", ["Close to the flat throw", "Close to the lob", "Exactly at the top"],
         r"Near the top $f' \approx 0$, so the step $f/f'$ is huge. "
         "Here it lands near -637 degrees, which is no throw. Close to a root is where Newton is fast, not near a flat spot."),
        (2, "Where is the loop Jacobian singular?",
         "Coupler and rocker on one line", ["Crank and coupler on one line", "Crank and ground on one line"],
         r"$\det J = c\, d \sin(\theta_3 - \theta_4)$ vanishes when $\theta_3 - \theta_4$ is 0 or 180 degrees. "
         r"The crank angle $\theta_2$ does not appear in $J$, so a line through the crank does not make $J$ singular."),
        (2, "You start Newton-Raphson close to the cross of assembly 1. Which assembly does it reach?",
         "Assembly 1", ["Assembly 2", "Either one, by chance"],
         "Newton is deterministic, and near a solution it converges to that solution quadratically. "
         "The colors of the map change only near the boundary where J is singular."),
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
def test_hits_the_target_at_both_roots():
    D = 3.5
    lo, hi = bisection(lambda t: miss(t, D), 0.0, 39.8)[-1], bisection(lambda t: miss(t, D), 39.8, 90.0)[-1]
    assert abs(throw_range(math.radians(lo)) - D) < 1e-9 and abs(throw_range(math.radians(hi)) - D) < 1e-9
    assert lo < 39.8 < hi


@app.function
def test_complementary_angles_from_ground_level():
    # From h0 = 0 the range is v^2 sin(2 theta) / g, so the two roots add up to 90 degrees (an independent closed form).
    D = 2.0
    f = lambda t: miss(t, D, h0=0.0)
    lo, hi = bisection(f, 0.0, 45.0)[-1], bisection(f, 45.0, 90.0)[-1]
    assert abs(lo + hi - 90.0) < 1e-9
    assert abs(lo - math.degrees(0.5 * math.asin(D * 9.81 / 36.0))) < 1e-9


@app.function
def test_bisection_halves_the_bracket():
    D, a, b = 3.5, 0.0, 39.8
    mids = bisection(lambda t: miss(t, D), a, b, steps=30)
    root = mids[-1]
    for k, m in enumerate(mids[:25]):
        assert abs(m - root) <= (b - a) / 2 ** (k + 1) + 1e-9
    assert bisection(lambda t: miss(t, D), 50.0, 60.0) is None          # no sign change: bisection refuses


@app.function
def test_newton_converges_quadratically():
    f = lambda t: miss(t, 3.5)
    xs = newton_1d(f, 25.0)
    root = xs[-1]
    e = [abs(x - root) for x in xs[:-1]]
    # e_{k+1} / e_k^2 tends to C = |f''/(2 f')| at the root. Measured: 0.021, 0.0072, 0.0087 against C = 0.0087.
    ratios = [e[k + 1] / e[k] ** 2 for k in range(len(e) - 1) if e[k] > 1e-5 and e[k + 1] > 0]
    h = 1e-4
    C = abs((f(root + h) - 2 * f(root) + f(root - h)) / (h * h) / (2 * symmetric_slope(f, root)))
    assert len(ratios) >= 3 and abs(ratios[-1] / C - 1.0) < 0.05
    assert all(0.5 * C < q < 3.0 * C for q in ratios)


@app.function
def test_newton_near_the_flat_top_jumps_far():
    xs = newton_1d(lambda t: miss(t, 3.5), 39.5, steps=1)
    assert abs(xs[1] - xs[0]) > 100.0                                   # one step leaves the range 0..90 degrees


@app.function
def test_closed_form_assemblies_close_the_loop():
    for t2 in np.radians([0.0, 50.0, 170.0, 290.0]):
        for s3, s4 in assemblies(t2, 3.5):
            assert np.hypot(*loop_residual(t2, 3.5, s3, s4)) < 1e-12
    assert assemblies(math.radians(180.0), 2.6) == []                   # the coupler is too short at this crank angle


@app.function
def test_jacobian_matches_finite_differences_and_its_determinant():
    rng = np.random.default_rng(3)
    for _ in range(20):
        t2, c, t3, t4 = rng.uniform(-3, 3), rng.uniform(2.0, 4.0), rng.uniform(-3, 3), rng.uniform(-3, 3)
        h = 1e-6
        fd = np.column_stack([
            (np.array(loop_residual(t2, c, t3 + h, t4)) - np.array(loop_residual(t2, c, t3 - h, t4))) / (2 * h),
            (np.array(loop_residual(t2, c, t3, t4 + h)) - np.array(loop_residual(t2, c, t3, t4 - h))) / (2 * h)])
        J = loop_jacobian(c, t3, t4)
        assert np.allclose(J, fd, atol=1e-8)
        assert abs(np.linalg.det(J) - c * linkage()["d"] * math.sin(t3 - t4)) < 1e-12


@app.function
def test_newton_raphson_converges_quadratically_on_the_loop():
    t2, c = math.radians(40.0), 3.5
    s3, s4 = assemblies(t2, c)[0]
    path = newton_loop(t2, c, s3 + 0.3, s4 - 0.2)
    e = [math.hypot(p[0] - s3, p[1] - s4) for p in path]
    assert e[-1] < 1e-12
    for k in range(len(e) - 1):
        if 1e-6 < e[k] < 0.1:
            assert e[k + 1] < 5.0 * e[k] ** 2


@app.function
def test_basin_map_agrees_with_single_runs():
    t2, c, n = math.radians(40.0), 3.5, 21
    labels = basin_map(t2, c, n=n)
    g = np.linspace(-math.pi, math.pi, n)
    sols = assemblies(t2, c)
    for i in (2, 7, 13, 18):
        for j in (3, 10, 17):
            t3, t4 = float(g[j]), float(g[::-1][i])
            end = newton_loop(t2, c, t3, t4)[-1]
            ok = np.hypot(*loop_residual(t2, c, *end)) < 1e-9
            want = 0
            for k, (s3, s4) in enumerate(sols):
                if ok and abs(wrap(end[1] - s4)) < 1e-6 and abs(wrap(end[0] - s3)) < 1e-6:
                    want = k + 1
            assert labels[i * n + j] == want
    assert 1 in labels and 2 in labels


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(), all deterministic: no random draw, so no false failure.
    assert abs(symmetric_slope(lambda x: x * x, 3.0) - 6.0) < 1e-8                  # footing 1: slope 6
    e1, e2 = (abs(symmetric_slope(math.sin, 0.7, h) - math.cos(0.7)) for h in (1e-2, 5e-3))
    assert abs(e1 / e2 - 4.0) < 0.01                                                 # footing 2: h^2
    assert abs(np.linalg.det(loop_jacobian(3.5, 0.4, 0.4))) < 1e-12                  # footing 3: det J = 0
    assert np.linalg.matrix_rank(loop_jacobian(3.5, 0.4, 0.4)) == 1
    assert abs(math.log2(10.0) - 3.3) < 0.03                                         # section 1: 3.3 steps a digit
    step = newton_1d(lambda t: miss(t, 3.5), 39.5, steps=1)[1]
    assert step < -600.0                                                             # far outside 0 to 90 degrees
    for t3 in (0.4, 2.0, -1.3):                                                      # section 2: singular at t3 = t4
        assert abs(np.linalg.det(loop_jacobian(3.5, t3, t3))) < 1e-12
        assert abs(np.linalg.det(loop_jacobian(3.5, t3, t3 + math.pi))) < 1e-12
    t2, c = math.radians(40.0), 3.5
    assert abs(np.linalg.det(loop_jacobian(c, t2, 1.0))) > 1.0                        # crank along the coupler: fine
    s3, s4 = assemblies(t2, c)[0]
    end = newton_loop(t2, c, s3 + 0.1, s4 - 0.1)[-1]
    assert abs(wrap(end[0] - s3)) < 1e-9 and abs(wrap(end[1] - s4)) < 1e-9            # reaches assembly 1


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

    # One color for each role, the same in every chapter (AUTHORING.md).
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Root finding: bisection, Newton, and closing a linkage

    Many robot questions end in a nonlinear equation $f(x) = 0$. At which angle must an arm throw to hit a target?
    Where does a linkage sit for a given crank angle? This notebook solves both.
    Bisection is slow but safe. Newton is fast near a root and reckless far from it. Newton-Raphson extends Newton to systems.

    | Where this idea lives in the repository | File |
    |---|---|
    | Derivatives, Jacobians and finite differences | [`03_derivatives_jacobians.py`](../foundations/03_derivatives_jacobians.py) |
    | Newton-Raphson for range-based localization: quadratic rate, overshoot, damping | [`08_newton_raphson.py`](../math_for_robotics/08_newton_raphson.py) |
    | Inverse kinematics of an arm by damped least squares | [`02_arm_kinematics.py`](../robotics/02_arm_kinematics.py) |
    | Newton steps on a cost: the next notebook | [`08_hessian_optimization.py`](08_hessian_optimization.py) |

    | Source | Formulas in this notebook |
    |---|---|
    | ROB 101 textbook (Grizzle 2021), sections 11.2 to 11.4; ROB 101 Julia homework 8 | bisection, symmetric differences, Newton's method |
    | ROB 101 textbook, sections 11.5 and 11.6 | the Jacobian and Newton-Raphson for vector functions |
    | Norton, *Design of Machinery* (5th edition, 2012), chapter 4 | the loop-closure equation of a four-bar linkage |
    | Nocedal and Wright, *Numerical Optimization* (2006), section 11.1 | quadratic convergence of Newton's method |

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
    ## 1. Bisection against Newton: the angle of a throw

    A robot arm releases a ball 0.8 m above the ground at 6 m/s. It must land $D$ meters away. Which release angle hits?
    The right angle makes the miss $f(\theta) = R(\theta) - D$ zero: it is a root of $f$ (T1).
    The miss has two roots: a flat throw and a lob. The range peaks near 40°. How can a program close in on one?
    A sign change of $f$ on $[a, b]$ traps a root inside (T2). So bisection needs a bracket $[a, b]$ where $f$ changes sign.
    Each step keeps the half that still holds the sign change.
    Can the slope get us there faster? Near a point, $f$ is close to its tangent, and a line has an easy root (T3).
    Newton follows the tangent: $\theta \leftarrow \theta - f(\theta)/f'(\theta)$, with $f'$ from a symmetric difference.
    Source: ROB 101 textbook, sections 11.2 to 11.4.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    throw = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"&R(\theta) = D = \note{dd}{\tangle{D}}\ \text{m} \\"
                r"&[\note{aa}{\tangle{a}}^\circ, \note{bb}{\tangle{b}}^\circ],\quad \theta_0 = \note{tt}{\tangle{t0}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "D": {"value": 3.5, "min_value": 0.5, "max_value": 4.6, "step": 0.05, "digits": 2, "color": DATA},
                "a": {"value": 0.0, "min_value": 0.0, "max_value": 90.0, "step": 1, "digits": 0, "color": MODEL},
                "b": {"value": 39.0, "min_value": 0.0, "max_value": 90.0, "step": 1, "digits": 0, "color": MODEL},
                "t0": {"value": 30.0, "min_value": 0.0, "max_value": 90.0, "step": 0.5, "digits": 1, "color": STATE},
            },
            notes={
                "dd": "target distance",
                "aa": "bracket start",
                "bb": "bracket end",
                "tt": "Newton start",
            },
            theme="light",
        )
    )
    return (throw,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, throw):
    _v, _v0 = throw.values, throw.committed_values
    _D, _a, _b, _t0 = (float(_v[_k]) for _k in ("D", "a", "b", "t0"))
    _f = lambda _t: miss(_t, _D)
    _curve = [{"t": float(_t), "f": _f(float(_t))} for _t in np.linspace(0.0, 90.0, 181)]
    _prev = [{"t": float(_t), "f": miss(float(_t), float(_v0["D"]))} for _t in np.linspace(0.0, 90.0, 91)]
    _mids = bisection(_f, min(_a, _b), max(_a, _b))
    _newton = newton_1d(_f, _t0)
    _nsteps = [{"t": float(_x), "f": _f(_x) if 0.0 <= _x <= 90.0 else None, "k": _k} for _k, _x in enumerate(_newton[:8])]
    _bis = [] if _mids is None else [{"t": float(_m), "f": _f(_m), "k": _k} for _k, _m in enumerate(_mids[:8])]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 90], label: "release angle θ (degrees)" },
            y: { domain: [-4, 2], grid: true, label: "miss f(θ) = R(θ) − D (m)" },
            marks: [
                Plot.rectX([{x1: lo, x2: hi}], { x1: "x1", x2: "x2", y1: -4, y2: 2, fill: "#6f5cbd", fillOpacity: 0.08 }),
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(prev, { x: "t", y: "f", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "t", y: "f", stroke: "#147a68", strokeWidth: 2 }),
                Plot.dot(bis, { x: "t", y: "f", fill: "#6f5cbd", r: 4 }),
                Plot.text(bis, { x: "t", y: "f", text: "k", dy: 12, fontSize: 9, fill: "#6f5cbd" }),
                Plot.line(newton.filter((d) => d.f !== null), { x: "t", y: "f", stroke: "#246bce", strokeDasharray: "2,2", curve: "step-after" }),
                Plot.dot(newton.filter((d) => d.f !== null), { x: "t", y: "f", fill: "#246bce", symbol: "diamond", r: 4 }),
            ],
        })
        """,
        variables={"curve": _curve, "prev": _prev, "bis": _bis, "newton": _nsteps, "lo": min(_a, _b), "hi": max(_a, _b)},
        width=600,
        height=280,
    )
    _rows = []
    if _mids is not None:
        _r = _mids[-1]
        _rows += [{"k": _k, "e": max(abs(_m - _r), 1e-16), "m": "bisection"} for _k, _m in enumerate(_mids[:-1])]
    _rn = _newton[-1]
    _rows += [{"k": _k, "e": max(abs(_x - _rn), 1e-16), "m": "Newton"} for _k, _x in enumerate(_newton[:-1])]
    _err = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 55,
            x: { domain: [0, 40], label: "step k" },
            y: { type: "log", domain: [1e-16, 1e3], grid: true, label: "|θ_k − root| (degrees, log)",
                 ticks: [1e-15, 1e-10, 1e-5, 1], tickFormat: (d) => "1e" + Math.round(Math.log10(d)) },
            color: { legend: true, domain: ["bisection", "Newton"], range: ["#6f5cbd", "#246bce"] },
            marks: [
                Plot.line(rows, { x: "k", y: "e", stroke: "m", strokeWidth: 2 }),
                Plot.dot(rows, { x: "k", y: "e", fill: "m", r: 2.5 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=600,
        height=230,
    )
    if _mids is None:
        _bt = f"Bisection refuses: $f$ has the same sign at {min(_a, _b):.0f}° and {max(_a, _b):.0f}°."
    else:
        _bt = f"Bisection ends at {_mids[-1]:.6f}° after {len(_mids)} halvings."
    _inside = 0.0 <= _rn <= 90.0 and abs(_f(_rn)) < 1e-9
    _nt = (f"Newton from {_t0:.1f}° ends at {_rn:.6f}° after {len(_newton) - 1} steps." if _inside
           else f"Newton from {_t0:.1f}° leaves the range of angles: it ends at {_rn:.3g}°, which is no throw.")
    mo.vstack(
        [
            throw,
            _plot,
            _err,
            mo.md(
                rf"""
                Top: the miss against the angle. The shaded band is the bracket. Purple dots: the first 8 bisection midpoints, numbered.
                Blue diamonds: the first Newton iterates inside 0 to 90°. While you drag, a dashed gray curve shows $f$ from before the drag.
                Bottom: the distance of each iterate to the root that the method finally reaches.
                {_bt} {_nt}
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, throw):
    _D, _t0 = float(throw.values["D"]), float(throw.values["t0"])
    _f = lambda _t: miss(_t, _D)
    _xs = newton_1d(_f, _t0)
    _r = _xs[-1]
    _shown = ", ".join(f"{abs(_x - _r):.1e}" for _x in _xs[:-1][:6])
    mo.md(rf"""
    **Analogy.** Bisection is a game of "higher or lower": slow, but it always wins. Newton is a sniper. Close to the target it never misses, but a bad first guess sends the shot far off.

    **Do.** Predict first, then drag to check:

    1. How many bisection steps buy one more correct decimal digit?
    2. Move the Newton start to 39.5°, near the top of the curve. Where does the first step go?
    3. Raise $D$ above the largest range, 4.4 m. What does each method do?

    **Observe.** Bisection gains one decimal digit every 3.3 steps, because $2^{{3.3}} \approx 10$.
    Newton's errors in degrees run {_shown}. Near the root the exponent roughly doubles at each step.
    Near the top of the curve $f' \approx 0$, and the tangent step shoots past every root. Bisection never leaves its bracket.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_throw = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_throw])
    return (check_throw,)


@app.cell(hide_code=True)
def _(check_throw, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_throw.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Newton-Raphson closes a linkage: which assembly do you get?

    A four-bar linkage has a fixed ground link $a$, a crank $b$, a coupler $c$ and a rocker $d$.
    A motor sets the crank angle $\theta_2$. Where do the coupler and the rocker sit?
    Walking once around the loop must return to the start (T4):
    $b\, e^{i\theta_2} + c\, e^{i\theta_3} - d\, e^{i\theta_4} - a = 0$, two real equations for $\theta_3$ and $\theta_4$.
    For one crank angle there are two solutions. The coupler joint sits on either side of the line from crank tip to rocker pivot.
    Section 1 had one unknown and one slope. Here two equations meet two unknowns, so the Jacobian $J$ takes the place of the slope (T3).
    Newton-Raphson solves $J\, \Delta = -f$ and repeats, with $\det J = c\, d \sin(\theta_3 - \theta_4)$.
    Which assembly does it reach? The map colors every start guess by the assembly that Newton reaches.
    Source: ROB 101 textbook, sections 11.5 and 11.6; Norton (2012), chapter 4.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\theta_2 &= \note{t2}{\tangle{t2}}^\circ,\quad c = \note{cc}{\tangle{c}}\ \text{m} \\"
                r"(\theta_3, \theta_4)_0 &= (\note{g3}{\tangle{g3}}^\circ, \note{g4}{\tangle{g4}}^\circ)"
                r"\end{aligned}"
            ),
            parameters={
                "t2": {"value": 40, "min_value": 0, "max_value": 360, "step": 2, "digits": 0, "color": DATA},
                "c": {"value": 3.5, "min_value": 1.6, "max_value": 5.0, "step": 0.05, "digits": 2, "color": MODEL},
                "g3": {"value": 0, "min_value": -180, "max_value": 180, "step": 2, "digits": 0, "color": STATE},
                "g4": {"value": 60, "min_value": -180, "max_value": 180, "step": 2, "digits": 0, "color": STATE},
            },
            notes={
                "t2": "crank angle",
                "cc": "coupler length",
                "g3": "first guess of the coupler angle",
                "g4": "first guess of the rocker angle",
            },
            theme="light",
        )
    )
    return (loop,)


@app.cell(hide_code=True)
def _(ObservablePlot, loop, mo):
    _v, _v0 = loop.values, loop.committed_values
    _t2, _c = math.radians(float(_v["t2"])), float(_v["c"])
    _g3, _g4 = math.radians(float(_v["g3"])), math.radians(float(_v["g4"]))
    _n = 61
    _labels = basin_map(_t2, _c, n=_n)
    _path = newton_loop(_t2, _c, _g3, _g4)
    _sols = assemblies(_t2, _c)
    _end = _path[-1]
    _ok = math.hypot(*loop_residual(_t2, _c, *_end)) < 1e-9
    _which = 0
    for _k, (_s3, _s4) in enumerate(_sols):
        if _ok and abs(float(wrap(_end[1] - _s4))) < 1e-6 and abs(float(wrap(_end[0] - _s3))) < 1e-6:
            _which = _k + 1
    _pts = [{"x": math.degrees(float(wrap(_p[0]))), "y": math.degrees(float(wrap(_p[1])))} for _p in _path[:8]]
    _map = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-180, 180], label: "first guess θ3 (degrees)" },
            y: { domain: [-180, 180], label: "first guess θ4 (degrees)" },
            color: { type: "ordinal", domain: [0, 1, 2], range: ["#dddddd", "#246bce", "#a23b78"], legend: true,
                     tickFormat: (d) => ["no convergence", "assembly 1", "assembly 2"][d] },
            marks: [
                Plot.raster(v, { width: n, height: n, x1: -180, y1: 180, x2: 180, y2: -180, imageRendering: "pixelated" }),
                Plot.dot(sols, { x: "x", y: "y", symbol: "times", stroke: "#222222", r: 8, strokeWidth: 2.5 }),
                Plot.line(pts, { x: "x", y: "y", stroke: "#222222", strokeWidth: 1.5 }),
                Plot.dot(pts.slice(0, 1), { x: "x", y: "y", fill: "#6f5cbd", stroke: "white", r: 6 }),
            ],
        })
        """,
        variables={"v": _labels, "n": _n, "pts": _pts,
                   "sols": [{"x": math.degrees(_s[0]), "y": math.degrees(_s[1])} for _s in _sols]},
        width=360,
        height=360,
    )
    _bars = []
    for _k, (_s3, _s4) in enumerate(_sols):
        _J = joints(_t2, _c, _s3)
        _bars += [{"x": float(_p[0]), "y": float(_p[1]), "id": f"assembly {_k + 1}"} for _p in _J]
    _J0 = assemblies(math.radians(float(_v0["t2"])), float(_v0["c"]))
    _before = [] if not _J0 else [{"x": float(_p[0]), "y": float(_p[1])} for _p in joints(math.radians(float(_v0["t2"])), float(_v0["c"]), _J0[0][0])]
    _draw = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-2, 6], label: "x (m)" },
            y: { domain: [-4, 4], grid: true, label: "y (m)" },
            color: { domain: ["assembly 1", "assembly 2"], range: ["#246bce", "#a23b78"] },
            marks: [
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(bars, { x: "x", y: "y", z: "id", stroke: "id", strokeWidth: 3 }),
                Plot.dot(bars, { x: "x", y: "y", fill: "id", r: 4 }),
                Plot.dot([{x: 0, y: 0}, {x: 4, y: 0}], { x: "x", y: "y", symbol: "triangle", fill: "#444444", r: 7 }),
            ],
        })
        """,
        variables={"bars": _bars, "before": _before},
        width=330,
        height=330,
    )
    _share = [100.0 * _labels.count(_k) / len(_labels) for _k in (1, 2, 0)]
    if not _sols:
        _text = f"At this crank angle a coupler of {_c:.2f} m cannot reach the rocker: no assembly exists, and Newton cannot converge."
    else:
        _dets = [_c * 2.5 * math.sin(_s[0] - _s[1]) for _s in _sols]
        _found = {0: "no assembly: it did not converge", 1: "assembly 1", 2: "assembly 2"}[_which]
        _text = (f"From your guess, Newton reaches {_found} after {len(_path) - 1} steps. "
                 f"The guesses split {_share[0]:.0f} % to assembly 1, {_share[1]:.0f} % to assembly 2 and {_share[2]:.0f} % to no convergence. "
                 f"$\\det J$ is {_dets[0]:.2f} at assembly 1 and {_dets[-1]:.2f} at assembly 2.")
    mo.vstack(
        [
            loop,
            mo.hstack([_map, _draw], justify="start", gap=1),
            mo.md(
                rf"""
                Left: every first guess, colored by the assembly that Newton-Raphson reaches in 30 steps. Black crosses: the two solutions.
                The purple dot is your guess, the black line its first Newton steps. Right: both assemblies of the linkage.
                While you drag, a dashed gray outline shows assembly 1 from before the drag.
                {_text}
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(loop, mo):
    _c = float(loop.values["c"])
    _reach = [_d for _d in range(0, 360, 2) if assemblies(math.radians(_d), _c)]
    _full = len(_reach) == 180
    _span = "every crank angle" if _full else f"{len(_reach) * 2}° of the 360° crank circle"
    mo.md(rf"""
    **Analogy.** Two hikers set out to the nearest of two huts in fog. Each reaches the hut whose valley they start in. Near the ridge between the valleys, a small step changes the hut.

    **Do.** Predict first, then drag to check:

    1. Move your guess close to one black cross. Which assembly does Newton find, and in how many steps?
    2. Shorten the coupler to 2.6 m and turn the crank to 180°. What happens to the map?
    3. Turn the crank slowly. Do the two colored regions keep their shape?

    **Observe.** With $c = {_c:.2f}$ m the linkage assembles for {_span}.
    Where the two assemblies meet, coupler and rocker lie on one line, $\sin(\theta_3 - \theta_4) = 0$, and $J$ is singular.
    The boundary between the colors is where Newton is unsure. A tracker avoids it: it starts each solve from the solution at the previous crank angle.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_loop = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_loop])
    return (check_loop,)


@app.cell(hide_code=True)
def _(check_loop, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_loop.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the rates of bisection and Newton": mo.md(r"""
            Why can bisection promise a bound? The root stays inside the bracket (T2), and the bracket halves at each step.
            Bisection keeps a bracket that holds a root and halves it. After $k$ steps the midpoint is within $(b - a) / 2^{k+1}$ of a root.
            One decimal digit needs $\log_2 10 \approx 3.3$ steps, whatever $f$ looks like.

            Why expand around the root? The tangent step (T3) ignores the curvature, and the Taylor rest term measures what it ignores.
            Newton: Taylor at the root $r$ gives $0 = f(x_k) + f'(x_k)(r - x_k) + \tfrac12 f''(\xi)(r - x_k)^2$.
            Divide by $f'(x_k)$ and use $x_{k+1} = x_k - f(x_k)/f'(x_k)$: $x_{k+1} - r = \tfrac{f''(\xi)}{2 f'(x_k)} (x_k - r)^2$.
            So $e_{k+1} \approx |f''/(2f')|\, e_k^2$ near a simple root, and a flat $f'$ makes the step huge.

            Tests: `test_hits_the_target_at_both_roots`, `test_complementary_angles_from_ground_level`, `test_bisection_halves_the_bracket`,
            `test_newton_converges_quadratically`, `test_newton_near_the_flat_top_jumps_far`.
            Source: ROB 101 textbook, sections 11.2 and 11.4; Nocedal and Wright (2006), section 11.1.
            """),
            "Derivation: the loop closure and its Jacobian": mo.md(r"""
            Why split the complex equation? Newton-Raphson works on real equations, and one complex equation holds two of them.
            Real and imaginary parts of the loop equation: $f_1 = b \cos\theta_2 + c \cos\theta_3 - d \cos\theta_4 - a$ and $f_2 = b \sin\theta_2 + c \sin\theta_3 - d \sin\theta_4$.
            $J = \begin{bmatrix} -c \sin\theta_3 & d \sin\theta_4 \\ c \cos\theta_3 & -d \cos\theta_4 \end{bmatrix}$, so $\det J = c\,d\,(\sin\theta_3 \cos\theta_4 - \cos\theta_3 \sin\theta_4) = c\,d \sin(\theta_3 - \theta_4)$.

            Why a closed form as well? It gives both assemblies exactly, so it checks where Newton lands.
            The coupler joint lies at distance $c$ from the crank tip and at distance $d$ from the rocker pivot.
            The closed form intersects two circles: radius $c$ about the crank tip, radius $d$ about the rocker pivot. Two points, one point (toggle) or none.

            Tests: `test_closed_form_assemblies_close_the_loop`, `test_jacobian_matches_finite_differences_and_its_determinant`,
            `test_newton_raphson_converges_quadratically_on_the_loop`, `test_basin_map_agrees_with_single_runs`.
            Source: ROB 101 textbook, sections 11.5 and 11.6; Norton (2012), chapter 4.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _D = 3.0
    _f = lambda _t: miss(_t, _D)
    _mids = bisection(_f, 0.0, 39.0)
    _k = next(_i for _i in range(len(_mids)) if 39.0 / 2 ** (_i + 1) < 1e-6) + 1
    mo.vstack(
        [
            mo.md(rf"""
            ## 3. Teach back

            **Teach back.** The robot must hit a target {_D:.0f} m away with a flat throw. You bracket the angle in [0°, 39°].
            How many bisection steps guarantee an error below $10^{{-6}}$ degrees? Why might Newton from 39° fail?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            Bisection needs $39 / 2^{{k+1}} < 10^{{-6}}$, so $k + 1 \ge 26$: {_k} steps. The flat throw is {_mids[-1]:.4f}°.
            At 39° the range is near its peak, so $f' \approx 0$. The first Newton step then jumps far outside 0 to 90°.
            Start Newton inside the bracket, or let bisection shrink the bracket first and finish with Newton.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation of the rates.
            Then read ROB 101 textbook, sections 11.2 and 11.4.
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
