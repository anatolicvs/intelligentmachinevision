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
def offset(theta, d):
    """Sideways offset f(theta) = d sin(theta) of a robot that drives d meters at heading theta (theta can be an array)."""
    return d * np.sin(theta)


@app.function
def offset_slope(theta, d):
    """The derivative J = df/dtheta = d cos(theta): the 1 x 1 Jacobian of offset()."""
    return d * np.cos(theta)


@app.function
def tangent_error(theta0, h, d):
    """Error of the tangent at theta0 after a step h: f(theta0 + h) - (f(theta0) + J h). h can be an array."""
    return offset(theta0 + h, d) - offset(theta0, d) - offset_slope(theta0, d) * h


@app.function
def tangent_error_series(theta0, h, d):
    """Reference for the tests: the error of tangent_error() for one float step h, computed without cancellation.

    error = d [sin(theta0) (cos h - 1) + cos(theta0) (sin h - h)], with cos h - 1 = -2 sin^2(h/2)
    and sin h - h from its Taylor series -h^3/3! + h^5/5! - h^7/7! + ...
    """
    series, term, n = 0.0, -(h**3) / 6.0, 1
    while abs(term) > 1e-30:
        series += term
        term *= -h * h / ((2 * n + 2) * (2 * n + 3))
        n += 1
    return d * (-2.0 * math.sin(theta0) * math.sin(h / 2.0) ** 2 + math.cos(theta0) * series)


@app.function
def lagrange_bound(h, d):
    """Taylor's theorem with the Lagrange remainder: |error| <= max|f''| h^2 / 2 = d h^2 / 2, because |f''| <= d."""
    return d * np.asarray(h, dtype=float) ** 2 / 2.0


@app.function
def linearize_1d(theta0, h, d):
    """The numbers of section 1 for f(theta) = d sin(theta), with the tangent at theta0 and a step h > 0.

    "quadratic" and "cubic" are the first two Taylor terms of the error: f''(theta0) h^2 / 2 and f'''(theta0) h^3 / 6.
    """
    slope = float(offset_slope(theta0, d))
    exact = float(offset(theta0 + h, d))
    linear = float(offset(theta0, d)) + slope * h
    error = exact - linear
    return {
        "J": slope,
        "exact": exact,
        "linear": linear,
        "error": error,
        "ratio": abs(error) / h**2,
        "half_second_derivative": d * abs(math.sin(theta0)) / 2.0,  # |f''(theta0)| / 2: the limit of ratio for h -> 0
        "quadratic": -d * math.sin(theta0) * h**2 / 2.0,
        "cubic": -d * math.cos(theta0) * h**3 / 6.0,
        "bound": float(lagrange_bound(h, d)),
        "error_half_step": float(tangent_error(theta0, h / 2.0, d)),
    }


@app.function
def drive(d, theta):
    """End point p = (d cos theta, d sin theta) of a straight drive of length d at heading theta from the origin.

    d and theta can be arrays of one shape; the result then has the shape (2, ...).
    """
    return np.array([d * np.cos(theta), d * np.sin(theta)])


@app.function
def drive_jacobian(d, theta):
    """J = dp / d(d, theta). Column 0: dp/dd = (cos, sin). Column 1: dp/dtheta = d (-sin, cos)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -d * s], [s, d * c]])


@app.function
def patch_outline(d0, theta0, sd, sth, n=48):
    """Border of the input patch [d0 - sd, d0 + sd] x [theta0 - sth, theta0 + sth], mapped two ways.

    Returns (exact, linear), two arrays of shape (2, 4n + 1): p(x0 + h) and p(x0) + J h along the border.
    """
    t = np.linspace(-1.0, 1.0, n, endpoint=False)
    one = np.ones(n)
    a = np.concatenate([t, one, -t, -one, [-1.0]]) * sd  # step in d, counterclockwise around the patch
    b = np.concatenate([-one, t, one, -t, [-1.0]]) * sth  # step in theta
    exact = drive(d0 + a, theta0 + b)
    linear = drive(d0, theta0)[:, None] + drive_jacobian(d0, theta0) @ np.vstack([a, b])
    return exact, linear


@app.function
def patch_corners(d0, theta0, sd, sth):
    """The four corner steps h = (+-sd, +-sth) of the patch, mapped two ways.

    Returns (exact, linear, gaps): p(x0 + h) and p(x0) + J h with the shape (2, 4), and the four distances between them.
    """
    a = np.array([-sd, sd, sd, -sd])
    b = np.array([-sth, -sth, sth, sth])
    exact = drive(d0 + a, theta0 + b)
    linear = drive(d0, theta0)[:, None] + drive_jacobian(d0, theta0) @ np.vstack([a, b])
    return exact, linear, np.hypot(exact[0] - linear[0], exact[1] - linear[1])


@app.function
def longest_corners(gaps, rtol=1e-9):
    """Indices of the corner gaps within rtol (relative) of the largest gap: the thick links of the section 2 plot.

    The mirror steps (a, b) and (a, -b) give gaps of one length, so two corners tie. Rounding splits the tied pair by
    less than rtol / 10, and the other pair is shorter by more than rtol (test_mirror_corners_tie).
    """
    gaps = np.asarray(gaps, dtype=float)
    return [int(i) for i in np.flatnonzero(gaps >= gaps.max() * (1.0 - rtol))]


@app.function
def patch_gap(d0, theta0, sd, sth, n=41):
    """Largest distance between p(x0 + h) and p(x0) + J h over an n x n grid of steps h in the patch (brute force)."""
    a, b = np.meshgrid(np.linspace(-sd, sd, n), np.linspace(-sth, sth, n))
    exact = drive(d0 + a, theta0 + b)
    J = drive_jacobian(d0, theta0)
    p0 = drive(d0, theta0)
    gap_x = exact[0] - (p0[0] + J[0, 0] * a + J[0, 1] * b)
    gap_y = exact[1] - (p0[1] + J[1, 0] * a + J[1, 1] * b)
    return float(np.max(np.hypot(gap_x, gap_y)))


@app.function
def gap_parts(d0, a, b):
    """Exact gap p(x0 + h) - p(x0) - J h for the step h = (a, b), as (part along the heading u, part sideways along n).

    Derived in the second derivation. The parts do not depend on theta0: the whole picture turns with the heading.
    """
    return (d0 + a) * (np.cos(b) - 1.0), d0 * (np.sin(b) - b) + a * np.sin(b)


@app.function
def gap_second_order(d0, sd, sth):
    """Second-order Taylor terms of the gap at a corner of the patch: d0 sth^2 / 2 back along the heading, sd sth sideways.

    "total" is their length, sth sqrt(sd^2 + (d0 sth / 2)^2).
    """
    along, side = d0 * sth**2 / 2.0, sd * sth
    return {"along": along, "side": side, "total": math.hypot(along, side)}


@app.function
def numerical_jacobian(f, x, h, central=True, dtype=np.float64):
    """Finite-difference Jacobian of f at x, one column per input, with the arithmetic in the float type dtype.

    central: (f(x + h e_j) - f(x - h e_j)) / (2h), truncation error O(h^2).
    forward: (f(x + h e_j) - f(x)) / h, truncation error O(h).
    The central form in float64 is the one of numerical_jacobian in mobile_robotics/sheet07_ekf/helpers.py.
    """
    x = np.asarray(x, dtype=dtype)
    f0 = np.atleast_1d(f(x))
    J = np.empty((f0.size, x.size))
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h
        if central:
            J[:, j] = (np.atleast_1d(f(x + e)) - np.atleast_1d(f(x - e))) / (2.0 * h)
        else:
            J[:, j] = (np.atleast_1d(f(x + e)) - f0) / h
    return J


@app.function
def difference_errors(d, theta, hs, dtype=np.float64):
    """Largest entry error |J_num - J| of the forward and the central Jacobian of drive() at (d, theta), per step h.

    The differences run in the float type dtype; the exact J is float64. Returns (forward errors, central errors).
    """
    exact = drive_jacobian(d, theta)
    x = np.array([d, theta])
    forward, central = [], []
    for h in hs:
        forward.append(np.max(np.abs(numerical_jacobian(lambda v: drive(v[0], v[1]), x, h, False, dtype) - exact)))
        central.append(np.max(np.abs(numerical_jacobian(lambda v: drive(v[0], v[1]), x, h, True, dtype) - exact)))
    return np.array(forward), np.array(central)


@app.function
def step_rules(dtype=np.float64):
    """Machine epsilon of a float type and the rules of thumb for the step: sqrt(eps) forward, eps^(1/3) central.

    Source: Nocedal and Wright, Numerical Optimization, 2nd ed., section 8.1. They write the unit roundoff
    u = eps / 2 in place of eps. For a rule of thumb the factor 2 does not matter.
    """
    eps = float(np.finfo(dtype).eps)
    return {"eps": eps, "forward": math.sqrt(eps), "central": eps ** (1.0 / 3.0)}


@app.function
def sign_bug_level(d, theta):
    """Entry error of a J with one sign bug: J[0, 1] = +d sin(theta) instead of -d sin(theta) is off by 2 d |sin theta|."""
    return 2.0 * d * abs(math.sin(theta))


@app.function
def tex_sci(x, digits=1):
    """A number in scientific notation as a LaTeX string: mantissa, a times sign and a power of ten."""
    if x == 0:
        return "0"
    exponent = int(math.floor(math.log10(abs(x))))
    mantissa = x / 10.0**exponent
    if abs(round(mantissa, digits)) >= 10.0:  # 9.96 rounds up to 10.0: move one decade up
        mantissa /= 10.0
        exponent += 1
    return f"{mantissa:.{digits}f}" + r" \times 10^{" + str(exponent) + "}"


@app.function
def tex_num(x, digits=3):
    """A number with `digits` significant digits as a LaTeX string: plain from 0.001 to 1000, else scientific.

    Unlike a fixed number of decimals, it never prints a small nonzero number as -0.0000.
    """
    if x == 0:
        return "0"
    r = float(f"{x:.{digits}g}")  # round first, so that 9.996 becomes 10.0
    if 1e-3 <= abs(r) < 1e3:
        return f"{r:.{max(digits - 1 - math.floor(math.log10(abs(r))), 0)}f}"
    return tex_sci(r, digits - 1)


@app.function
def tex_power(x, digits=2):
    """A positive number x as a LaTeX power of ten, 10^{log10 x}, with `digits` decimals in the exponent.

    Two decimals keep the rule steps of section 3 apart from the grid steps: eps^(1/3) = 10^{-5.22}, not 10^{-5.20}.
    """
    return rf"10^{{{math.log10(x):.{digits}f}}}"


@app.function
def log_ticks(lo, hi, every=1):
    """Powers of ten from lo to hi (both included when they are powers), every `every` decades, for log axes."""
    first, last = math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9)
    return [10.0**k for k in range(first, last + 1) if (k - first) % every == 0]


@app.function
def teach_back_case():
    """The numbers of the teach-back question: f = d sin(theta) at theta0 = 0.5 with d = 2, steps 0.1 and 0.2.

    "plus" holds the steps +0.1 and +0.2, "minus" the steps -0.1 and -0.2: the sizes of both errors and their ratio.
    """
    theta0, d, h1, h2 = 0.5, 2.0, 0.1, 0.2
    case = {"theta0": theta0, "d": d, "h1": h1, "h2": h2}
    for name, sign in (("plus", 1.0), ("minus", -1.0)):
        e1 = abs(float(tangent_error(theta0, sign * h1, d)))
        e2 = abs(float(tangent_error(theta0, sign * h2, d)))
        case[name] = {"e1": e1, "e2": e2, "ratio": e2 / e1}
    return case


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    rules = step_rules()
    return [
        ("What does the Jacobian J of a map f from $R^{n}$ to $R^{m}$ hold?",
         "The m x n matrix of partial derivatives $J_{ij}$ = $df_{i}$ / $dx_{j}$. Column j says how the output moves per unit of input j."),
        ("Write the first-order model of f near x. How fast does its error shrink?",
         "f(x + h) ~ f(x) + J h. The error is O($h^{2}$): halve h, and the error drops about 4 times. "
         "Where the second derivative along h is zero, it drops faster: 8 times for d sin(theta) at theta = 0."),
        ("Why is the central difference more accurate than the forward difference?",
         "In (f(x+h) - f(x-h)) / (2h) the even Taylor terms cancel. The error is f''' $h^{2}$ / 6 instead of f'' h / 2."),
        ("Which step h suits a central-difference check in float64? Why not a smaller one?",
         f"About eps^(1/3) = {rules['central']:.1e}. A smaller h divides the rounding error eps |f| by h, so the error grows again."),
        ("A robot drives d meters at heading theta. What is dp/dtheta, and what does it mean?",
         "d (-sin theta, cos theta): a heading step dtheta moves the end point about d dtheta sideways."),
        ("Where do $G_{t}$ and $H_{t}$ of the EKF in sheet 07 come from, and how do you test them?",
         "$G_{t}$ = dg/dx at the old mean, $H_{t}$ = dh/dx at the predicted mean. Central differences test both."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Derivative: slope of the tangent",
         r"The derivative $f'(x)$ is the limit of $\big(f(x + h) - f(x)\big)/h$ for $h \to 0$: the slope of the tangent at $x$."),
        ("T2", "Taylor: curvature sets the remainder",
         r"Taylor's theorem: every smooth $f$ has $f(x + h) = f(x) + f'(x)\,h + \tfrac12 f''(\xi)\,h^2$ "
         r"at some $\xi$ between $x$ and $x + h$."),
        ("T3", "Partial derivative: other inputs fixed",
         r"A partial derivative $\partial f_i / \partial x_j$ is the derivative of output $i$ in input $j$, "
         r"with every other input held fixed."),
        ("T4", "Float64: eps, the gap after 1",
         r"The machine epsilon $\varepsilon = 2^{-52}$ of float64 is the gap between 1 and the next float64 number (IEEE 754)."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("L", "Tangent error shrinks like h squared", ["T1", "T2"]),
        ("J", "Jacobian: one tangent per input", ["T3", "L"]),
        ("C", "Central difference cancels even terms", ["T1", "T2"]),
        ("S", "Step size: cube root of eps", ["C", "T4"]),
        ("K", "Check a Jacobian by differences", ["J", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "What does the derivative f'(x0) of a curve tell you?",
         "The slope of the tangent at x0",
         ["The height of the curve at x0", "The area under the curve up to x0", "The mean slope from 0 to x0"],
         r"The derivative is the limit of $\big(f(x_0 + h) - f(x_0)\big)/h$ for $h \to 0$ (T1). "
         r"That limit is the slope of the tangent. The height is $f(x_0)$ itself. "
         "If this was new, read Strang, *Calculus* (1991), sections 2.1 and 2.3."),
        ("footing", "f(θ) = 2 sin θ. What is f'(θ)?",
         "2 cos θ", ["-2 cos θ", "cos θ", "-2 sin θ"],
         r"The derivative of $\sin$ is $\cos$, and a constant factor stays: $f'(\theta) = 2\cos\theta$. "
         r"The answer $\cos\theta$ drops the factor 2. The answer $-2\sin\theta$ is the second derivative. "
         "If this was new, read Strang, *Calculus* (1991), section 2.4."),
        ("footing", "J has the rows (1, 2) and (3, 4), and h = (1, 0). What is J h?",
         "(1, 3)", ["(1, 2)", "(3, 7)", "(4, 6)"],
         r"With $h = (1, 0)$, the product $J\,h$ picks the first column of $J$: $(1, 3)$. "
         r"The answer $(1, 2)$ reads the first row instead. "
         "If this was new, read [Matrices as maps](01_linear_maps.py), section 1."),
        (1, "At θ0 = 0.6, the step h halves from 0.2 to 0.1. How much smaller does the tangent error get?",
         "About 4 times", ["About 2 times", "About 8 times", "It stays the same"],
         r"The error is $\tfrac12 f''(\xi)\,h^2$ (T2). Half the step gives about a quarter of the error: here 4.18 times less. "
         r"The answer 2 treats the error like the step itself, as $O(h)$."),
        (1, "At θ0 = 0, the step h halves from 0.2 to 0.1. How much smaller does the tangent error get?",
         "About 8 times", ["About 4 times", "About 2 times", "It stays the same"],
         r"At $\theta_0 = 0$ the second derivative $-d\sin\theta_0$ is zero. So the $h^3$ term sets the error. "
         r"Half the step gives an eighth: here 7.99 times less. The answer 4 applies the $h^2$ rule where its term vanishes."),
        (2, "A robot drives d = 2 m. Its heading changes by 0.01 rad. To first order, how does the end point move?",
         "2 cm sideways", ["1 cm sideways", "2 cm along the heading"],
         r"Column 2 of $J$ is $d\,(-\sin\theta, \cos\theta)$: length $d$, at a right angle to the heading (T3). "
         r"So the end point moves $2 \cdot 0.01 = 0.02$ m sideways. The answer 1 cm forgets the factor $d$."),
        (2, "You halve both sizes of a small patch of steps. How much smaller does the largest gap get?",
         "About 4 times", ["About 2 times", "About 8 times", "It stays the same"],
         r"The gap is second order: about $s_\theta\sqrt{s_d^2 + (d\,s_\theta/2)^2}$ (second derivation). "
         r"Halving both sizes gives a quarter. The answer 2 treats the gap like the step itself."),
        (3, "A central-difference check moves its step from 0.01 to 0.001. How does the error change?",
         "It drops about 100 times", ["It drops about 10 times", "It drops about 1000 times", "It grows about 10 times"],
         r"The central error is $\tfrac16 f'''\,h^2$. Ten times less $h$ gives a hundred times less error. "
         r"The answer 10 is the order of the forward difference."),
        (3, "In float64 you shrink the central step from 1e-5 to 1e-12. What happens to the error?",
         "It grows by a factor near 10⁷", ["It falls by a factor near 10¹⁴", "It stays near the same level"],
         r"Rounding adds an error near $\varepsilon\,|p|/h$ (T4). That error grows as $h$ shrinks. "
         r"The answer $10^{14}$ counts only the $h^2$ term and forgets the rounding."),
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
def test_slope_matches_a_central_difference():
    # Independent: a central difference with step 1e-6 (truncation near 1e-12, rounding near 1e-10).
    k = 1e-6
    for theta, d in [(0.6, 2.0), (-1.2, 0.5), (2.5, 4.0)]:
        numeric = (offset(theta + k, d) - offset(theta - k, d)) / (2.0 * k)
        assert abs(numeric - offset_slope(theta, d)) < 1e-8


@app.function
def test_tangent_error_approaches_half_the_second_derivative():
    # Independent: f'' from a second difference (f(x+k) - 2 f(x) + f(x-k)) / k^2, not from the formula -d sin.
    theta0, d, h, k = 0.7, 2.0, 1e-3, 1e-4
    second = (offset(theta0 + k, d) - 2.0 * offset(theta0, d) + offset(theta0 - k, d)) / k**2
    ratio = abs(float(tangent_error(theta0, h, d))) / h**2
    assert abs(ratio / (abs(second) / 2.0) - 1.0) < 2e-3
    assert abs(linearize_1d(theta0, h, d)["half_second_derivative"] - abs(second) / 2.0) < 1e-6


@app.function
def test_tangent_error_obeys_the_lagrange_bound():
    # Brute force: 401 tangent points times 400 steps (h = 0 is not on the grid), for three drive lengths.
    theta0 = np.linspace(-math.pi, math.pi, 401)[:, None]
    h = np.linspace(-2.0, 2.0, 400)[None, :]
    for d in (0.5, 2.0, 4.0):
        assert np.all(np.abs(tangent_error(theta0, h, d)) <= lagrange_bound(h, d) + 1e-12)


@app.function
def test_section_1_numbers_match_a_cancellation_free_error():
    # Independent reference: tangent_error_series. A coarse grid over the widget range of section 1 (27 settings).
    for theta0 in (0.0, 0.6, 1.5):
        for h in (0.05, 0.8, 1.5):
            for d in (0.5, 2.0, 3.0):
                lin = linearize_1d(theta0, h, d)
                ref = tangent_error_series(theta0, h, d)
                assert abs(lin["error"] - ref) < 1e-14
                assert abs(lin["error_half_step"] - tangent_error_series(theta0, h / 2.0, d)) < 1e-14
                assert abs(lin["ratio"] - abs(ref) / h**2) < 1e-11 and abs(lin["bound"] - d * h**2 / 2.0) < 1e-15
                # Taylor's theorem to fourth order: |error - h^2 term - h^3 term| <= max|f''''| h^4 / 24 = d h^4 / 24.
                assert abs(ref - lin["quadratic"] - lin["cubic"]) <= d * h**4 / 24.0 + 1e-15
                # f is linear in d, so J / d and error / d do not depend on d.
                twice = linearize_1d(theta0, h, 2.0 * d)
                assert abs(twice["J"] - 2.0 * lin["J"]) < 1e-14 and abs(twice["error"] - 2.0 * lin["error"]) < 1e-14


@app.function
def test_error_keeps_its_sign_on_the_widget_range():
    # Brute force over the widget range of section 1: theta0 in [0, 1.5], h in [0.05, 1.5]. The tangent lies above
    # the concave curve, so the error stays negative and error(h) / error(h/2) never divides by zero.
    theta0 = np.linspace(0.0, 1.5, 31)[:, None]
    h = np.linspace(0.05, 1.5, 30)[None, :]
    assert np.all(tangent_error(theta0, h, 1.0) < 0.0) and np.all(tangent_error(theta0, h / 2.0, 1.0) < 0.0)


@app.function
def test_halving_h_quarters_the_error():
    # O(h^2): error(h) / error(h/2) tends to 4. At theta0 = 0 the second derivative vanishes, and the ratio tends to 8.
    for theta0 in (0.6, -1.2):
        assert abs(tangent_error(theta0, 1e-3, 2.0) / tangent_error(theta0, 5e-4, 2.0) - 4.0) < 1e-2
    assert abs(tangent_error(0.0, 1e-2, 2.0) / tangent_error(0.0, 5e-3, 2.0) - 8.0) < 1e-2


@app.function
def test_teach_back_ratios_follow_the_taylor_terms():
    # Independent: tangent_error_series and the two Taylor terms written out here. The h^2 term alone gives the
    # ratio 4. The h^3 term flips its sign with the step, so +h lands above 4 and -h below 4.
    # The dropped h^4 term moves each ratio by about 0.010, so the tolerance 0.02 has a margin of 2.
    case = teach_back_case()
    t0, d = case["theta0"], case["d"]
    for name, sign in (("plus", 1.0), ("minus", -1.0)):
        h1, h2 = sign * case["h1"], sign * case["h2"]
        assert abs(case[name]["e1"] - abs(tangent_error_series(t0, h1, d))) < 1e-14
        assert abs(case[name]["e2"] - abs(tangent_error_series(t0, h2, d))) < 1e-14
        terms1 = -d * math.sin(t0) * h1**2 / 2.0 - d * math.cos(t0) * h1**3 / 6.0
        terms2 = -d * math.sin(t0) * h2**2 / 2.0 - d * math.cos(t0) * h2**3 / 6.0
        assert abs(case[name]["ratio"] - terms2 / terms1) < 0.02
    assert case["plus"]["ratio"] > 4.0 > case["minus"]["ratio"]


@app.function
def test_drive_jacobian_matches_central_differences():
    # 200 seeded random points: deterministic, so a correct J never fails. Independent: differences written out here.
    rng = np.random.default_rng(0)
    k = 1e-6
    for d, theta in zip(rng.uniform(0.5, 5.0, 200), rng.uniform(-math.pi, math.pi, 200)):
        numeric = np.column_stack([(drive(d + k, theta) - drive(d - k, theta)) / (2.0 * k),
                                   (drive(d, theta + k) - drive(d, theta - k)) / (2.0 * k)])
        assert np.max(np.abs(numeric - drive_jacobian(d, theta))) < 1e-8
        # The columns of the numeric J: length 1 along the heading, length d sideways, at a right angle.
        assert abs(np.hypot(*numeric[:, 0]) - 1.0) < 1e-8 and abs(np.hypot(*numeric[:, 1]) - d) < 1e-8
        assert abs(numeric[:, 0] @ numeric[:, 1]) < 1e-8


@app.function
def test_gap_formula_matches_direct_evaluation():
    # 500 seeded random points and steps: deterministic, so a correct formula never fails.
    rng = np.random.default_rng(1)
    for d, theta, a, b in rng.uniform([0.5, -math.pi, -0.6, -0.8], [5.0, math.pi, 0.6, 0.8], size=(500, 4)):
        along, side = gap_parts(d, a, b)
        u, n = np.array([math.cos(theta), math.sin(theta)]), np.array([-math.sin(theta), math.cos(theta)])
        direct = drive(d + a, theta + b) - drive(d, theta) - drive_jacobian(d, theta) @ np.array([a, b])
        assert np.max(np.abs(along * u + side * n - direct)) < 1e-12
    # Second order at a corner of a small patch: d sth^2 / 2 back along u, sd sth sideways. Deviations near 4e-4.
    d, sd, sth = 2.0, 7e-4, 9e-4
    along, side = gap_parts(d, sd, sth)
    second = gap_second_order(d, sd, sth)
    assert abs(-along / second["along"] - 1.0) < 2e-3 and abs(side / second["side"] - 1.0) < 2e-3


@app.function
def test_largest_gap_sits_at_a_corner():
    # Brute force: an 81 x 81 grid of steps for 81 widget settings of section 2. The grid holds the four corners,
    # so its maximum is at least the corner maximum. The test asserts that the two agree to 1e-9 in both directions:
    # no grid step beats the corners, and patch_corners neither overstates nor understates the largest gap.
    for d in (1.0, 2.0, 3.0):
        for theta in (0.0, 0.3, 0.6):
            for sd in (0.05, 0.25, 0.5):
                for sth in (0.02, 0.36, 0.7):
                    exact, linear, gaps = patch_corners(d, theta, sd, sth)
                    assert abs(patch_gap(d, theta, sd, sth, n=81) / float(np.max(gaps)) - 1.0) < 1e-9
                    # The orange links end on the corners of the black band and of the blue rectangle.
                    band, rectangle = patch_outline(d, theta, sd, sth, n=48)
                    assert np.allclose(exact, band[:, [0, 48, 96, 144]], rtol=0.0, atol=1e-12)
                    assert np.allclose(linear, rectangle[:, [0, 48, 96, 144]], rtol=0.0, atol=1e-12)


@app.function
def test_mirror_corners_tie():
    # Second derivation: the gap is even in the heading step b, so the corners (a, -sth) and (a, sth) tie.
    # Direct evaluation must show it. The far corners a = +sd win, because gap^2(+sd) - gap^2(-sd)
    # = 4 d sd (2 (1 - cos b) - b sin b) = 4 d sd sin b (2 tan(b/2) - b) > 0 for 0 < b < pi. So two links are thick.
    for d in (1.0, 2.0, 3.0):
        for theta in (0.0, 0.3, 0.6):
            for sd in (0.05, 0.25, 0.5):
                for sth in (0.02, 0.36, 0.7):
                    gaps = patch_corners(d, theta, sd, sth)[2]  # corners (-sd, -sth), (sd, -sth), (sd, sth), (-sd, sth)
                    assert abs(gaps[1] / gaps[2] - 1.0) < 1e-10 and abs(gaps[0] / gaps[3] - 1.0) < 1e-10
                    assert longest_corners(gaps) == [1, 2]


@app.function
def test_patch_gap_is_second_order():
    # Brute-force grid maximum against the closed-form second-order term; the ratio tends to 1 as the patch shrinks.
    for s in (0.1, 0.01):
        brute = patch_gap(2.0, 0.3, 0.3 * s, 0.3 * s)
        assert abs(brute / gap_second_order(2.0, 0.3 * s, 0.3 * s)["total"] - 1.0) < 0.05 * s
    assert abs(patch_gap(2.0, 0.3, 0.02, 0.02) / patch_gap(2.0, 0.3, 0.01, 0.01) - 4.0) < 0.01


@app.function
def test_difference_quotients_have_orders_one_and_two():
    # Textbook leading terms from Taylor: forward error f'' h / 2, central error f''' h^2 / 6 (theta column).
    d, theta, h = 2.0, 0.5, 1e-3
    x = np.array([d, theta])
    exact = drive_jacobian(d, theta)
    forward = numerical_jacobian(lambda v: drive(v[0], v[1]), x, h, central=False) - exact
    central = numerical_jacobian(lambda v: drive(v[0], v[1]), x, h, central=True) - exact
    second = np.array([-d * math.cos(theta), -d * math.sin(theta)])  # d^2 p / d theta^2
    third = np.array([d * math.sin(theta), -d * math.cos(theta)])  # d^3 p / d theta^3
    assert np.allclose(forward[:, 1], second * h / 2.0, rtol=2e-3, atol=0.0)
    assert np.allclose(central[:, 1], third * h**2 / 6.0, rtol=2e-3, atol=0.0)
    # difference_errors gives the table of section 3: the largest entry error. p is linear in d, so the d column
    # carries only rounding error. The largest entry of the terms above wins: d max(|cos|, |sin|) times h / 2 or h^2 / 6.
    # At the two headings each row wins once, for both quotients.
    for heading in (0.5, 1.2):
        largest = d * max(abs(math.cos(heading)), abs(math.sin(heading)))
        forward_max, central_max = difference_errors(d, heading, [h])
        assert abs(forward_max[0] / (largest * h / 2.0) - 1.0) < 2e-3
        assert abs(central_max[0] / (largest * h**2 / 6.0) - 1.0) < 2e-3


@app.function
def test_best_steps_scale_with_eps():
    # Deterministic: no random numbers. The minimum of a rounding-noise curve wanders by a few grid points,
    # so the test allows a factor of 10 around the textbook steps of Nocedal and Wright, section 8.1.
    # Two float types check the scaling: eps^(1/3) moves 812 times and sqrt(eps) 23,000 times between them.
    for dtype, hs in ((np.float64, np.logspace(-14.0, -1.0, 131)), (np.float32, np.logspace(-6.0, -1.0, 51))):
        forward, central = difference_errors(2.0, 0.5, hs, dtype)
        rules = step_rules(dtype)
        assert rules["central"] / 10.0 < hs[np.argmin(central)] < rules["central"] * 10.0
        assert rules["forward"] / 10.0 < hs[np.argmin(forward)] < rules["forward"] * 10.0
        assert central.min() * 10.0 < forward.min()
    # IEEE 754: eps = 2^-52 for float64 and 2^-23 for float32.
    assert step_rules(np.float64)["eps"] == 2.0**-52 and step_rules(np.float32)["eps"] == 2.0**-23


@app.function
def test_tex_numbers_and_log_ticks_round_trip():
    # Parse the LaTeX back into a float: it must equal x to the printed digits. No small number prints as zero.
    def parse(text):
        mantissa, _, power = text.partition(r" \times 10^{")
        return float(mantissa) * 10.0 ** int(power.rstrip("}") or 0)

    for x in (9.3e-3, -3.14159e-5, 9.96e2, 1.0, 6.055e-6):
        assert abs(parse(tex_sci(x, 2)) / x - 1.0) < 1e-2
    for x in (-0.4789, 1.04e-5, -1.3e-6, 0.00508, 9.996, 0.02145, 123.456, 2.5e3):
        assert abs(parse(tex_num(x)) / x - 1.0) < 5e-3
    assert tex_num(-0.0) == "0" and tex_num(0.0) == "0"
    assert log_ticks(1e-14, 1e-1, 2) == [10.0**k for k in range(-14, 0, 2)]
    # tex_power: two decimals in the exponent, so 10^(+-0.005) - 1 < 1.2 % off. No rule step prints like a grid step.
    for x in (1e-2, 6.055e-6, 1.49e-8, 0.5):
        assert abs(10.0 ** float(tex_power(x).removeprefix("10^{").removesuffix("}")) / x - 1.0) < 1.2e-2
    grid = {tex_power(h) for h in np.logspace(-14.0, -1.0, 131)}
    assert tex_power(step_rules()["forward"]) not in grid and tex_power(step_rules()["central"]) not in grid


@app.function
def test_sign_bug_level_matches_a_central_difference_check():
    # A J with a flipped sign in entry (0, 1): central differences find exactly the predicted entry error.
    d, theta = 2.0, 1.2
    buggy = drive_jacobian(d, theta)
    buggy[0, 1] = -buggy[0, 1]
    numeric = numerical_jacobian(lambda v: drive(v[0], v[1]), np.array([d, theta]), 1e-5)
    assert abs(np.max(np.abs(numeric - buggy)) - sign_bug_level(d, theta)) < 1e-8


@app.function
def test_quiz_answers():
    # Footing: the slope of 2 sin at a few headings, against a central difference; the first column of J.
    for theta in (-1.0, 0.3, 1.4):
        numeric = (offset(theta + 1e-6, 2.0) - offset(theta - 1e-6, 2.0)) / 2e-6
        assert abs(offset_slope(theta, 2.0) - 2.0 * math.cos(theta)) < 1e-15 and abs(numeric - 2.0 * math.cos(theta)) < 1e-8
    assert np.allclose(np.array([[1.0, 2.0], [3.0, 4.0]]) @ np.array([1.0, 0.0]), [1.0, 3.0])
    # Section 1: halving h from 0.2 to 0.1 at theta0 = 0.6 gives 4.18; at theta0 = 0 it gives 7.99 (d drops out).
    assert f"{tangent_error(0.6, 0.2, 2.0) / tangent_error(0.6, 0.1, 2.0):.2f}" == "4.18"
    assert f"{tangent_error(0.0, 0.2, 2.0) / tangent_error(0.0, 0.1, 2.0):.2f}" == "7.99"
    # Section 2: a heading step of 0.01 rad at d = 2 m moves the end point 0.02 m, at a right angle to the heading.
    for theta in (0.0, 0.3, 1.1):
        move = drive_jacobian(2.0, theta) @ np.array([0.0, 0.01])
        assert abs(np.hypot(*move) - 0.02) < 1e-15 and abs(move @ np.array([math.cos(theta), math.sin(theta)])) < 1e-15
    assert abs(patch_gap(2.0, 0.3, 0.02, 0.02) / patch_gap(2.0, 0.3, 0.01, 0.01) - 4.0) < 0.01
    # Section 3: the central error drops 100 times from h = 0.01 to 0.001, and grows about 10^7 times from 1e-5 to 1e-12.
    _, central = difference_errors(2.0, 1.2, [1e-2, 1e-3, 1e-5, 1e-12])
    assert abs(central[0] / central[1] - 100.0) < 0.5
    assert round(math.log10(central[3] / central[2])) == 7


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Derivatives, Jacobians and linearization

    A robot pose depends on its heading through sines and cosines. The Kalman filter handles only linear maps.
    So the EKF replaces each curve by its tangent at the current estimate. Here you move that tangent and see where it fails.

    | Where this idea lives in the repository | File |
    |---|---|
    | EKF lesson, Freiburg sheet 07: the Jacobians $G_t$ and $H_t$ | [`mobile_robotics/sheet07_ekf/`](../../mobile_robotics/sheet07_ekf/README.md) |
    | Your tasks `motion_jacobian` and `range_jacobian` | [`mobile_robotics/sheet07_ekf/exercise.py`](../../mobile_robotics/sheet07_ekf/exercise.py) |
    | The central-difference check `numerical_jacobian` | [`mobile_robotics/sheet07_ekf/helpers.py`](../../mobile_robotics/sheet07_ekf/helpers.py) |

    Notation: $J$ is the Jacobian and $h$ is a small step of the input. Sheet 07 uses $h$ for the sensor model instead.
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
    ## 1. Zoom in: a curve becomes a line

    The Kalman filter needs a linear model, but the offset of a robot bends with its heading.
    How wrong is a straight line near one heading, and how fast does the mistake shrink?
    A robot drives a distance $d$ at heading $\theta$. Its sideways offset is $f(\theta) = d\sin\theta$.
    Near a heading $\theta_0$ the curve looks straight. The tangent predicts the offset after a small step $h$:
    $f(\theta_0 + h) \approx f(\theta_0) + J\,h$, with the slope $J = f'(\theta_0) = d\cos\theta_0$ (T1).
    Taylor's theorem (T2) sizes the gap between curve and tangent. It shrinks with the square of the step: $\text{error} = O(h^2)$.
    The EKF uses this first-order Taylor expansion (Thrun, Burgard and Fox, "Probabilistic Robotics", section 3.3.2).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, WEIGHT, mo):
    tangent = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"f(\theta) &= \note{dd}{\tangle{d}} \cdot \sin\theta \\"
                r"f(\note{th}{\tangle{theta0}} + \tangle{h}) &\approx f(\tangle{theta0}) + J \cdot \note{hh}{\tangle{h}}"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 2.0, "min_value": 0.5, "max_value": 3.0, "step": 0.1, "digits": 1, "color": MODEL},
                # theta0 >= 0 and theta0 + h <= 3 < pi: the error keeps one sign, so error(h) / error(h/2) stays finite.
                "theta0": {"value": 0.6, "min_value": 0.0, "max_value": 1.5, "step": 0.05, "digits": 2, "color": STATE},
                "h": {"value": 0.8, "min_value": 0.05, "max_value": 1.5, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "dd": "drive length in meters",
                "th": "heading where the tangent touches",
                "hh": "step away from that heading",
            },
            theme="light",
        )
    )
    return (tangent,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tangent):
    _v, _v0 = tangent.values, tangent.committed_values
    lin1 = linearize_1d(_v["theta0"], _v["h"], _v["d"])
    _xs = np.linspace(-1.7, 3.1, 241)
    _f0 = float(offset(_v["theta0"], _v["d"]))
    _curve = [{"x": float(x), "y": float(y)} for x, y in zip(_xs, offset(_xs, _v["d"]))]
    _line = [{"x": float(x), "y": _f0 + lin1["J"] * float(x - _v["theta0"])} for x in _xs]
    _f00, _j00 = float(offset(_v0["theta0"], _v0["d"])), float(offset_slope(_v0["theta0"], _v0["d"]))
    _before = [{"x": float(x), "y": _f00 + _j00 * float(x - _v0["theta0"])} for x in _xs]
    _t1 = _v["theta0"] + _v["h"]
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 40,
            x: { domain: [-1.7, 3.1], label: "heading θ [rad]", labelOffset: 36 },
            y: { domain: [-3.3, 3.3], grid: true, label: "sideways offset f(θ) [m]" },
            marks: [
                Plot.ruleY([0], { stroke: "#cccccc" }),
                Plot.ruleX([gap.x], { stroke: "#a23b78", strokeOpacity: 0.35 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(curve, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2 }),
                Plot.line(tline, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.link([gap], { x1: "x", y1: "y1", x2: "x", y2: "y2", stroke: "#b45b1b", strokeWidth: 4 }),
                Plot.link([step], { x1: "x1", y1: "y", x2: "x2", y2: "y", stroke: "#a23b78", strokeWidth: 3, markerEnd: "arrow" }),
                Plot.text([step], { x: "x2", y: "y", text: () => "h", dx: 10, fill: "#a23b78", fontSize: 14 }),
                Plot.dot([point], { x: "x", y: "y", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={
            "curve": _curve,
            "tline": _line,
            "before": _before,
            "gap": {"x": _t1, "y1": lin1["exact"], "y2": lin1["linear"]},
            "step": {"x1": _v["theta0"], "x2": _t1, "y": -2.9},
            "point": {"x": _v["theta0"], "y": _f0},
        },
        width=540,
        height=330,
    )
    _hs = np.geomspace(1e-3, 1.5, 90)
    _err = np.abs(tangent_error(_v["theta0"], _hs, _v["d"]))
    _bound = lagrange_bound(_hs, _v["d"])
    _ylo = 10.0 ** math.floor(math.log10(max(float(np.min(_err[_err > 0])), 1e-15)))
    _yhi = 10.0 ** math.ceil(math.log10(float(np.max(_bound))))
    _yticks = log_ticks(_ylo, _yhi, max(1, math.ceil(len(log_ticks(_ylo, _yhi)) / 6)))
    error_plot = ObservablePlot(
        """
        const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);
        return Plot.plot({
            width, height, marginBottom: 40, style: { fontSize: "12px" },
            x: { type: "log", domain: [1e-3, 1.5], ticks: [1e-3, 1e-2, 1e-1, 1], tickFormat: power, label: "step h [rad]", labelOffset: 36 },
            y: { type: "log", domain: ydomain, ticks: yticks, tickFormat: power, grid: true, label: "|error| [m]" },
            marks: [
                Plot.line(rows, { x: "h", y: "e", stroke: "#b45b1b", strokeWidth: 2.5 }),
                // The bound lies on top: near theta0 = pi/2 the error runs along it.
                Plot.line(bound, { x: "h", y: "e", stroke: "#444444", strokeWidth: 1.25 }),
                Plot.text([bound[40]], { x: "h", y: "e", text: () => "bound d·h²/2", dx: -4, dy: -10, textAnchor: "end", fill: "#444444" }),
                Plot.ruleX([now.h], { stroke: "#a23b78", strokeOpacity: 0.6 }),
                Plot.dot([now], { x: "h", y: "e", fill: "#b45b1b", r: 5 }),
            ],
        });
        """,
        variables={
            "rows": [{"h": float(h), "e": float(e)} for h, e in zip(_hs, _err) if e > 0],
            "bound": [{"h": float(h), "e": float(b)} for h, b in zip(_hs, _bound)],
            "now": {"h": _v["h"], "e": abs(lin1["error"])},
            "ydomain": [_ylo, _yhi],
            "yticks": _yticks,
        },
        width=420,
        height=330,
    )
    mo.vstack(
        [
            tangent,
            mo.hstack([curve_plot, error_plot], justify="start", gap=1),
            mo.md(
                rf"""
                $J = d\cos\theta_0 = {lin1["J"]:.3f}$. The curve gives $f(\theta_0 + h) = {lin1["exact"]:.3f}$.
                The tangent gives $f(\theta_0) + J\,h = {lin1["linear"]:.3f}$, so the error is ${tex_num(lin1["error"])}$.
                Left: the curve (black), the tangent (blue), the error (orange) and the step $h$ (magenta).
                While you drag, a dashed gray line keeps the tangent from before the drag.
                Right: the size of the error for every step on log axes, under the bound $d\,h^2/2$ (dark gray).
                On log axes a slope of 2 means $O(h^2)$: ten times less $h$ gives a hundred times less error.
                """
            ),
        ],
        gap=0.6,
    )
    return (lin1,)


@app.cell(hide_code=True)
def _(lin1, mo, tangent):
    _d = tangent.values["d"]
    mo.md(rf"""
    **Analogy.** The ground under your feet looks flat, but the Earth is round.
    A flat street map works for one town, not for a flight around the world.

    **Do.** Predict first, then drag to check:

    1. Predict the error at half the step. Then halve $h$ and compare.
    2. Drag $\theta_0$ to 0. Does halving $h$ still divide the error by about 4?
    3. Set $d$ to 1.5 (click and type), then drag it to 3.0. What happens to $J$ and to the error?

    **Observe.** At $h/2$ the error shrinks {lin1["error"] / lin1["error_half_step"]:.2f} times, to ${tex_num(lin1["error_half_step"])}$.
    The first two Taylor terms of the error are $-\tfrac12 d\sin\theta_0\,h^2 = {tex_num(lin1["quadratic"])}$
    and $-\tfrac16 d\cos\theta_0\,h^3 = {tex_num(lin1["cubic"])}$.
    Halving $h$ divides the first term by 4 and the second by 8. For a large $h$ the later terms count too.
    Now $|\text{{error}}|/h^2 = {tex_num(lin1["ratio"])}$.
    For small $h$ it tends to $|f''(\theta_0)|/2 = d\,|\sin\theta_0|/2 = {tex_num(lin1["half_second_derivative"])}$.
    Both $J$ and the error carry the factor $d$: $J/d = {lin1["J"] / _d:.3f}$ and $\text{{error}}/d = {tex_num(lin1["error"] / _d)}$.
    The bound $d\,h^2/2 = {tex_num(lin1["bound"])}$ holds at every $\theta_0$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_tangent = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_tangent])
    return (check_tangent,)


@app.cell(hide_code=True)
def _(check_tangent, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_tangent.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Many inputs, many outputs: the Jacobian matrix

    The end point of a drive depends on two inputs, length and heading, and it has two coordinates.
    One slope cannot describe that map. How do we build its tangent?
    Hold every input but one fixed (T3). Each output is then a curve in one input, and section 1 gives its slope.
    Now take the end point of the drive: $p(d, \theta) = (p_1, p_2) = (d\cos\theta,\ d\sin\theta)$. Two inputs give two outputs.
    The Jacobian $J = \partial p / \partial (d, \theta)$ holds one partial derivative for each pair of output and input.
    Column $j$ says how the end point moves per unit of input $j$.
    The model is again $p(x + h) \approx p(x) + J\,h$, now with a step vector $h = (\Delta d,\ \Delta\theta)$.
    The widget sets the point $x = (d, \theta)$ and the largest steps $s_d$ and $s_\theta$ of a patch around it.
    Sheet 07, Ex 2 (a), finds the same $\partial p / \partial\theta$ in the heading column of the motion Jacobian $G_t$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, WEIGHT, mo):
    patch = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"x = (d, \theta) = (\note{nd}{\tangle{d}},\ \note{nt}{\tangle{theta}}) \\"
                r"J = \frac{\partial p}{\partial (d, \theta)}"
                r" = \begin{bmatrix} \cos\theta & -d\sin\theta \\ \sin\theta & d\cos\theta \end{bmatrix} \\"
                r"|\Delta d| \le s_d = \note{nsd}{\tangle{sd}}, \quad |\Delta\theta| \le s_\theta = \note{nst}{\tangle{sth}}"
                r"\end{gathered}"
            ),
            parameters={
                "d": {"value": 2.5, "min_value": 1.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": MODEL},
                "theta": {"value": 0.3, "min_value": 0.0, "max_value": 0.6, "step": 0.05, "digits": 2, "color": STATE},
                "sd": {"value": 0.4, "min_value": 0.05, "max_value": 0.5, "step": 0.05, "digits": 2, "color": WEIGHT},
                "sth": {"value": 0.4, "min_value": 0.02, "max_value": 0.7, "step": 0.02, "digits": 2, "color": WEIGHT},
            },
            notes={
                "nd": "drive length",
                "nt": "heading of the drive",
                "nsd": "largest step in drive length",
                "nst": "largest step in heading",
            },
            theme="light",
        )
    )
    return (patch,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, patch):
    _v, _v0 = patch.values, patch.committed_values
    _exact, _linear = patch_outline(_v["d"], _v["theta"], _v["sd"], _v["sth"])
    _, _linear0 = patch_outline(_v0["d"], _v0["theta"], _v0["sd"], _v0["sth"])
    _corner_exact, _corner_linear, _gaps = patch_corners(_v["d"], _v["theta"], _v["sd"], _v["sth"])
    jac = drive_jacobian(_v["d"], _v["theta"])
    _p0 = drive(_v["d"], _v["theta"])
    gap = float(np.max(_gaps))
    gap_half = float(np.max(patch_corners(_v["d"], _v["theta"], _v["sd"] / 2.0, _v["sth"] / 2.0)[2]))
    second = gap_second_order(_v["d"], _v["sd"], _v["sth"])

    def _rows(points):
        return [{"x": float(a), "y": float(b)} for a, b in zip(points[0], points[1])]

    _tip = {"x": float(_p0[0]), "y": float(_p0[1])}
    _columns = [
        {"x1": _tip["x"], "y1": _tip["y"], "x2": float(_p0[0] + jac[0, 0] * _v["sd"]),
         "y2": float(_p0[1] + jac[1, 0] * _v["sd"]), "label": "∂p/∂d"},
        {"x1": _tip["x"], "y1": _tip["y"], "x2": float(_p0[0] + jac[0, 1] * _v["sth"]),
         "y2": float(_p0[1] + jac[1, 1] * _v["sth"]), "label": "∂p/∂θ"},
    ]
    _links = [{"x1": float(ex), "y1": float(ey), "x2": float(lx), "y2": float(ly)}
              for ex, ey, lx, ly in zip(_corner_exact[0], _corner_exact[1], _corner_linear[0], _corner_linear[1])]
    # Equal scales on both axes: the domains span 4.5 m by 6.2 m and hold both images at every widget setting.
    _width = 380
    _height = int(round((_width - 60) * 6.2 / 4.5 + 50))
    map_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginRight: 15, marginTop: 15, marginBottom: 35,
            x: { domain: [-0.3, 4.2], grid: true, label: "p₁ [m]" },
            y: { domain: [-2.4, 3.8], grid: true, label: "p₂ [m]" },
            marks: [
                Plot.link([ray], { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#444444", strokeOpacity: 0.6 }),
                Plot.dot([ray], { x: "x1", y: "y1", fill: "#222222", r: 4 }),
                Plot.text([ray], { x: "x1", y: "y1", text: () => "robot", dy: 14, fill: "#444444" }),
                Plot.line(exact, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, fill: "#222222", fillOpacity: 0.08, clip: true }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(linear, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, fill: "#246bce", fillOpacity: 0.08, clip: true }),
                Plot.arrow(columns, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeWidth: 2 }),
                // Column 1 is named below right of its tip, column 2 above left, so the names never overlap.
                Plot.text([columns[0]], { x: "x2", y: "y2", text: "label", dx: 8, dy: 12, textAnchor: "start", fill: "#6f5cbd",
                                          stroke: "white", strokeWidth: 4, paintOrder: "stroke", fontSize: 12 }),
                Plot.text([columns[1]], { x: "x2", y: "y2", text: "label", dx: -6, dy: -10, textAnchor: "end", fill: "#6f5cbd",
                                          stroke: "white", strokeWidth: 4, paintOrder: "stroke", fontSize: 12 }),
                // Each orange link joins p(x + h) and p(x) + J h for one corner step h. The thick links are the longest:
                // the mirror corners (Δd, Δθ) and (Δd, -Δθ) tie, so both are thick and none jumps during a drag.
                Plot.link(links, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#b45b1b", strokeWidth: 1.5 }),
                Plot.link(longest, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#b45b1b", strokeWidth: 3.5 }),
                Plot.dot(links, { x: "x1", y: "y1", fill: "#222222", r: 2.5 }),
                Plot.dot(links, { x: "x2", y: "y2", fill: "#246bce", r: 2.5 }),
                Plot.dot([tip], { x: "x", y: "y", fill: "#246bce", r: 4 }),
            ],
        })
        """,
        variables={
            "exact": _rows(_exact),
            "linear": _rows(_linear),
            "before": _rows(_linear0),
            "columns": _columns,
            "links": _links,
            "longest": [_links[i] for i in longest_corners(_gaps)],
            "tip": _tip,
            "ray": {"x1": 0.0, "y1": 0.0, "x2": _tip["x"], "y2": _tip["y"]},
        },
        width=_width,
        height=_height,
    )
    # One vstack keeps the side text in one column: inside an hstack, each markdown paragraph becomes its own column.
    _side = mo.vstack(
        [
            mo.md(rf"At $x = ({_v['d']:.1f},\ {_v['theta']:.2f})$ the Jacobian is"),
            mo.md(
                rf"$$J = \begin{{bmatrix}} {jac[0, 0]:.3f} & {jac[0, 1]:.3f} \\ {jac[1, 0]:.3f} & {jac[1, 1]:.3f} \end{{bmatrix}}.$$"
            ),
            mo.md(
                r"""
                Black: the true end points $p(x + h)$ of all steps in the patch, a curved band.
                Blue: the model points $p(x) + J\,h$, a rectangle.
                Orange: for each corner step $h$, a link from $p(x + h)$ to $p(x) + J\,h$.
                Purple arrows: the columns of $J$, times $s_d$ and $s_\theta$.
                While you drag, a dashed gray outline keeps the blue rectangle from before the drag.
                """
            ),
        ],
        gap=0.8,
    )
    mo.vstack([patch, mo.hstack([map_plot, _side], justify="start", gap=2, align="center")], gap=0.6)
    return gap, gap_half, jac, second


@app.cell(hide_code=True)
def _(gap, gap_half, jac, mo, patch, second):
    mo.md(rf"""
    **Analogy.** A crane extends or turns its arm: a small turn swings the hook sideways by arm length times angle.
    The two columns of $J$ are these two hook moves.

    **Do.** Predict first, then drag to check:

    1. Shrink $s_\theta$ to its smallest value. Do the black and blue shapes still differ?
    2. Drag $s_\theta$ up to 0.7. In which direction does the black band leave the blue rectangle?
    3. Set $d$ to 1.5 (click and type), then drag it to 3.0. What happens to column 2 of $J$?

    **Observe.** The two thick orange links are the longest: ${tex_num(gap)}$ m, the largest gap over the patch.
    Two corners tie: the steps $(\Delta d, \Delta\theta)$ and $(\Delta d, -\Delta\theta)$ give mirror-image gaps of the same length.
    Along the heading the band bends back toward the robot by about $\tfrac12 d\,s_\theta^2 = {tex_num(second["along"])}$ m.
    Sideways it shears by about $s_d\,s_\theta = {tex_num(second["side"])}$ m.
    Both parts carry the factor $s_\theta$, because along a fixed heading the drive is a straight line in $d$.
    Together they predict $s_\theta\sqrt{{s_d^2 + (d\,s_\theta/2)^2}} = {tex_num(second["total"])}$ m.
    Halve $s_d$ and $s_\theta$, and the gap drops {gap / gap_half:.2f} times, to ${tex_num(gap_half)}$ m.
    Column 2 of $J$ has length {np.hypot(*jac[:, 1]):.2f} m/rad, and $d = {patch.values["d"]:.1f}$ m.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_jacobian = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_jacobian])
    return (check_jacobian,)


@app.cell(hide_code=True)
def _(check_jacobian, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_jacobian.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Check a Jacobian with central differences

    A Jacobian derived by hand can hide a wrong sign or a missing factor.
    How can a program catch such a bug without a second derivation? It takes the definition (T1) with a small finite step.
    So sheet 07 tests $G_t$ and $H_t$ against central differences. For the drive $p$, column $j$ of the check reads:

    $$J_{:,j} \approx \frac{p(x + h\,e_j) - p(x - h\,e_j)}{2h}.$$

    Here $e_j$ is the unit vector of input $j$, and $J_{:,j}$ is column $j$ of $J$.
    Why a step to both sides? The even terms of the two Taylor series (T2) cancel, so the error is $O(h^2)$.
    The forward difference $\big(p(x + h\,e_j) - p(x)\big)/h$ keeps an $O(h)$ error.
    A tiny step fails too. Each value of $p$ carries a rounding error near $\varepsilon\,|p|$ (T4).
    The quotient divides that error by $h$. Here $\varepsilon$ is the machine epsilon of float64.
    Nocedal and Wright, "Numerical Optimization", section 8.1, derive both effects.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, WEIGHT, mo):
    check = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"J_{:,j} \approx \frac{p(x + h\,e_j) - p(x - h\,e_j)}{2h} \\"
                r"h = 10^{\note{kk}{\tangle{k}}}, \quad x = (\note{nd}{\tangle{d}},\ \note{nt}{\tangle{theta}})"
                r"\end{gathered}"
            ),
            parameters={
                "k": {"value": -2.0, "min_value": -14.0, "max_value": -1.0, "step": 0.5, "digits": 1, "color": WEIGHT},
                "d": {"value": 2.0, "min_value": 0.5, "max_value": 4.0, "step": 0.1, "digits": 1, "color": MODEL},
                "theta": {"value": 1.2, "min_value": -1.5, "max_value": 1.5, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={
                "kk": "exponent of the step size",
                "nd": "drive length",
                "nt": "heading where we check",
            },
            theme="light",
        )
    )
    return (check,)


@app.cell(hide_code=True)
def _(ObservablePlot, check, mo):
    _v = check.values
    _hs = np.logspace(-14.0, -1.0, 131)
    _fwd, _cen = difference_errors(_v["d"], _v["theta"], _hs)
    _step = 10.0 ** _v["k"]
    _now_fwd, _now_cen = difference_errors(_v["d"], _v["theta"], [_step])
    rules = step_rules()
    _rule_fwd, _rule_cen = difference_errors(_v["d"], _v["theta"], [rules["forward"], rules["central"]])
    bug = sign_bug_level(_v["d"], _v["theta"])
    # (forward, central) pairs for the table of the Observe text.
    steps = {
        "now": (float(_now_fwd[0]), float(_now_cen[0])),
        "best_h": (float(_hs[np.argmin(_fwd)]), float(_hs[np.argmin(_cen)])),
        "best_e": (float(_fwd.min()), float(_cen.min())),
        "rule_h": (rules["forward"], rules["central"]),
        "rule_e": (float(_rule_fwd[0]), float(_rule_cen[1])),
    }
    _floor = 1e-16  # an exact zero cannot sit on a log axis
    # Name each curve on its straight part: forward at h = 1e-6, central at h = 10^-3.5.
    _at_f = int(np.argmin(np.abs(np.log10(_hs) + 6.0)))
    _at_c = int(np.argmin(np.abs(np.log10(_hs) + 3.5)))
    diff_plot = ObservablePlot(
        """
        const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);
        return Plot.plot({
            width, height, style: { fontSize: "12px" },
            x: { type: "log", domain: [1e-14, 1e-1], ticks: xticks, tickFormat: power, label: "step h" },
            y: { type: "log", domain: [1e-13, 30], ticks: yticks, tickFormat: power, grid: true, label: "largest entry error of J" },
            marks: [
                Plot.ruleX(guides, { x: "h", stroke: "#bbbbbb" }),
                // The guide names sit at the bottom: the sign-bug line can run along the top.
                Plot.text(guides, { x: "h", y: 1e-13, text: "label", dy: -9, dx: 4, textAnchor: "start", fill: "#444444" }),
                Plot.ruleY(bug, { y: "e", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.text(bug, { x: 1e-14, y: "e", text: () => "error of a J with one sign bug", dy: -8, dx: 4, textAnchor: "start", fill: "#444444" }),
                Plot.line(forward, { x: "h", y: "e", stroke: "#b45b1b", strokeWidth: 1.5, strokeDasharray: "6,3", clip: true }),
                Plot.line(central, { x: "h", y: "e", stroke: "#b45b1b", strokeWidth: 2.5, clip: true }),
                Plot.text([labels[0]], { x: "h", y: "e", text: "label", dy: -12, fill: "#b45b1b", fontSize: 12,
                                         stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
                Plot.text([labels[1]], { x: "h", y: "e", text: "label", dy: 14, fill: "#b45b1b", fontSize: 12,
                                         stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
                Plot.ruleX([now], { stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(points, { x: "h", y: "e", fill: "#b45b1b", stroke: "white", r: 5 }),
            ],
        });
        """,
        variables={
            "forward": [{"h": float(h), "e": float(max(e, _floor))} for h, e in zip(_hs, _fwd)],
            "central": [{"h": float(h), "e": float(max(e, _floor))} for h, e in zip(_hs, _cen)],
            "labels": [
                {"h": float(_hs[_at_f]), "e": float(max(_fwd[_at_f], _floor)), "label": "forward"},
                {"h": float(_hs[_at_c]), "e": float(max(_cen[_at_c], _floor)), "label": "central"},
            ],
            "xticks": log_ticks(1e-14, 1e-1, 2),
            "yticks": log_ticks(1e-12, 1.0, 2),
            "guides": [{"h": rules["forward"], "label": "√ε"}, {"h": rules["central"], "label": "∛ε"}],
            "bug": [{"e": bug}] if bug > 1e-13 else [],
            "now": _step,
            "points": [{"h": _step, "e": max(steps["now"][0], _floor)}, {"h": _step, "e": max(steps["now"][1], _floor)}],
        },
        width=720,
        height=380,
    )
    # At theta = 0 the buggy entry -d sin(theta) is zero, so the sign bug leaves no error and its line leaves the plot.
    bug_seen = bug > 1e-9
    _bug_caption = (r"Dark gray: the error of a $J$ whose entry $J_{12}$ has the wrong sign." if bug_seen
                    else r"The dark gray sign-bug line is gone: at $\theta = 0$ that bug leaves no error.")
    mo.vstack(
        [
            check,
            diff_plot,
            mo.md(
                rf"""
                Solid orange: the central difference. Dashed orange: the forward difference. Magenta: your step $h$.
                {_bug_caption} Light gray: the rules of thumb $\sqrt{{\varepsilon}}$ and $\varepsilon^{{1/3}}$.
                """
            ),
        ],
        gap=0.6,
    )
    return bug, bug_seen, rules, steps


@app.cell(hide_code=True)
def _(bug, bug_seen, check, mo, rules, steps):
    _bug_text = (f"A sign bug leaves an error of {bug:.2f}. At a good step both curves lie far below it." if bug_seen
                 else r"A sign bug leaves no error here: the entry $-d\sin\theta$ is zero at $\theta = 0$. Check at a generic point.")
    mo.md(rf"""
    **Analogy.** For the slope of a hill, read an altimeter one step uphill and one step downhill: a steady bend cancels.
    Long steps still miss a bend that changes, and tiny steps drown in the altimeter noise.

    **Do.** Predict first, then drag to check:

    1. Drag the exponent from −2 to −4. By how much does the central error drop?
    2. Drag the exponent below −10. Does the error keep falling?
    3. Drag $\theta$ to 0. Can the check still see the sign bug?

    **Observe.** The table compares your step with the best step on the grid and with the rule of thumb.

    | | forward | central |
    |:---|---:|---:|
    | error at your step $h = 10^{{{check.values["k"]:.1f}}}$ | ${tex_sci(steps["now"][0])}$ | ${tex_sci(steps["now"][1])}$ |
    | best step on the grid | ${tex_power(steps["best_h"][0])}$ | ${tex_power(steps["best_h"][1])}$ |
    | error at the best step | ${tex_sci(steps["best_e"][0])}$ | ${tex_sci(steps["best_e"][1])}$ |
    | rule of thumb for the step | $\sqrt{{\varepsilon}} = {tex_power(steps["rule_h"][0])}$ | $\varepsilon^{{1/3}} = {tex_power(steps["rule_h"][1])}$ |
    | error at the rule step | ${tex_sci(steps["rule_e"][0])}$ | ${tex_sci(steps["rule_e"][1])}$ |

    Above the rounding floor the dashed line has slope 1 and the solid line slope 2: $O(h)$ and $O(h^2)$.
    The floor is rounding noise, so its minimum wanders. On the floor, a small change of $h$ can change the error several times.
    The rule steps give the order of magnitude of the best step.
    Here $\varepsilon = {tex_sci(rules["eps"])}$. {_bug_text}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_difference = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_difference])
    return (check_difference,)


@app.cell(hide_code=True)
def _(check_difference, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_difference.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the tangent and its error": mo.md(r"""
            Why Taylor's theorem? The slope alone does not say how far the curve leaves the tangent.
            Taylor's theorem (T2) with the Lagrange remainder gives, for some $\xi$ between $\theta_0$ and $\theta_0 + h$:

            $$f(\theta_0 + h) = f(\theta_0) + f'(\theta_0)\,h + \tfrac12 f''(\xi)\,h^2.$$

            Source: Nocedal and Wright, "Numerical Optimization", 2nd edition, Theorem 2.1.
            The tangent keeps the first two terms. So the error is the last term: $\text{error} = \tfrac12 f''(\xi)\,h^2 = O(h^2)$.
            For $f = d\sin\theta$ the second derivative, the rate at which the slope turns, is $f'' = -d\sin\theta$.
            So $|f''| \le d$, and $|\text{error}| \le d\,h^2/2$ at every $\theta_0$.
            For small $h$ the point $\xi$ tends to $\theta_0$, and $|\text{error}|/h^2$ tends to $|f''(\theta_0)|/2$.
            Why go further? The second derivative can be zero, and then the next term sets the error.
            Taylor's theorem to fourth order, with $f''' = -d\cos\theta$ and $|f''''| \le d$, splits the error further:

            $$\text{error} = -\tfrac12 d\sin\theta_0\,h^2 - \tfrac16 d\cos\theta_0\,h^3 + R_4, \qquad |R_4| \le d\,h^4/24.$$

            The $h^2$ term keeps its sign when the step changes sign. The $h^3$ term flips its sign.
            At $\theta_0 = 0$ the second derivative vanishes, so the $h^3$ term rules. Halving $h$ then divides the error by 8.
            The tests `test_tangent_error_obeys_the_lagrange_bound`, `test_tangent_error_approaches_half_the_second_derivative`,
            `test_section_1_numbers_match_a_cancellation_free_error`, `test_halving_h_quarters_the_error`
            and `test_teach_back_ratios_follow_the_taylor_terms` check these lines.
            """),
            "Derivation: the Jacobian of the drive and the gap of the patch": mo.md(r"""
            Why one derivative for each pair? With the other input held fixed, each output is a curve in one input (T3).
            So differentiate each output by each input, and hold the other input fixed:

            $$J = \begin{bmatrix} \partial p_1/\partial d & \partial p_1/\partial\theta \\ \partial p_2/\partial d & \partial p_2/\partial\theta \end{bmatrix}
              = \begin{bmatrix} \cos\theta & -d\sin\theta \\ \sin\theta & d\cos\theta \end{bmatrix}.$$

            Sheet 07, Ex 2 (a), has the same two entries in the heading column of $G_t$.
            They are $-\delta_{trans}\sin(\mu_\theta + \delta_{rot1})$ and $\delta_{trans}\cos(\mu_\theta + \delta_{rot1})$.
            Set $d = \delta_{trans}$ and $\theta = \mu_\theta + \delta_{rot1}$ to get column 2 of $J$.

            Why split the gap into two directions? The whole picture turns with the heading.
            So the parts along the heading and sideways do not depend on $\theta$.
            For the gap, write the step as $h = (a, b)$, with $a = \Delta d$ and $b = \Delta\theta$.
            Let $u = (\cos\theta, \sin\theta)$ point along the heading. Let $n = (-\sin\theta, \cos\theta)$ point sideways.
            The angle addition formulas give $(\cos(\theta + b), \sin(\theta + b)) = \cos b\,u + \sin b\,n$.
            So $p(x + h) = (d + a)(\cos b\,u + \sin b\,n)$, $p(x) = d\,u$ and $J\,h = a\,u + d\,b\,n$. Subtract:

            $$p(x + h) - p(x) - J\,h = (d + a)(\cos b - 1)\,u + \big(d\,(\sin b - b) + a\sin b\big)\,n.$$

            This notebook derives this exact formula. The test `test_gap_formula_matches_direct_evaluation` checks it.
            When $b$ changes sign, the part along $u$ stays the same, and the part along $n$ flips its sign.
            So the mirror steps $(a, b)$ and $(a, -b)$ give gaps of the same length.
            To second order the gap is $-\tfrac12 d\,b^2$ along $u$ and $a\,b$ along $n$.
            At a corner of the patch, $|a| = s_d$ and $|b| = s_\theta$. So $|\text{gap}| \approx s_\theta\sqrt{s_d^2 + (d\,s_\theta/2)^2}$.
            For a fixed $b$ the squared gap is a convex function of $a$, so its largest value lies at $a = \pm s_d$.
            A grid search over the widget range finds the largest value at $|b| = s_\theta$ too, so at a corner.
            The tests `test_drive_jacobian_matches_central_differences`, `test_patch_gap_is_second_order`,
            `test_largest_gap_sits_at_a_corner` and `test_mirror_corners_tie` check the Jacobian, the second-order term,
            the corner and the tie.
            """),
            "Derivation: central against forward differences": mo.md(r"""
            Why expand in both directions? A one-sided step keeps the $h^2$ term of Taylor's theorem (T2).
            A second step to the other side can cancel it. Expand $f$ around $x$ in both directions:

            $$f(x \pm h) = f(x) \pm f'(x)\,h + \tfrac12 f''(x)\,h^2 \pm \tfrac16 f'''(x)\,h^3 + \tfrac1{24} f''''(x)\,h^4 + O(h^5).$$

            Subtract the two lines. All even terms cancel, the $h^4$ term too:

            $$f(x+h) - f(x-h) = 2 f'(x)\,h + \tfrac13 f'''(x)\,h^3 + O(h^5).$$

            Divide by $2h$: $\big(f(x+h) - f(x-h)\big)/(2h) = f'(x) + \tfrac16 f'''(x)\,h^2 + O(h^4)$.
            The forward difference keeps the even term: $\big(f(x+h) - f(x)\big)/h = f'(x) + \tfrac12 f''(x)\,h + O(h^2)$.
            Why not take a tiny step? Rounding adds an error near $\varepsilon\,|f|/h$ to both quotients (T4).
            Balance $|f'''|\,h^2/6$ against $\varepsilon\,|f|/h$: the best central step scales as $\varepsilon^{1/3}$.
            The same balance for the forward difference gives $\varepsilon^{1/2}$ (Nocedal and Wright, section 8.1).
            Nocedal and Wright write the unit roundoff $u = \varepsilon/2$ in place of $\varepsilon$.
            For a rule of thumb, the factor 2 does not matter.
            The tests `test_difference_quotients_have_orders_one_and_two` and `test_best_steps_scale_with_eps`
            check both results. The second test runs in float64 and in float32.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    _plus, _minus = _c["plus"], _c["minus"]
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** An EKF linearizes the drive at its heading estimate $\theta_0 = {_c["theta0"]}$, with $d = {_c["d"]}$ m.
            The true heading lies a step $h$ away from $\theta_0$. The step doubles from {_c["h1"]} rad to {_c["h2"]} rad.
            How much larger does the error of the tangent get? Does the sign of the step matter?
            Explain it aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            About 4 times larger. The tangent drops the term $-\tfrac12 d\sin\theta_0\,h^2$, which grows with the square of the step.
            The next term, $-\tfrac16 d\cos\theta_0\,h^3$, flips its sign with the step. So the sign matters a little:

            | step $h$ | size of the error [m] | ratio |
            |:---|:---|---:|
            | {_c["h1"]} to {_c["h2"]} rad | ${tex_num(_plus["e1"])}$ to ${tex_num(_plus["e2"])}$ | {_plus["ratio"]:.2f} |
            | −{_c["h1"]} to −{_c["h2"]} rad | ${tex_num(_minus["e1"])}$ to ${tex_num(_minus["e2"])}$ | {_minus["ratio"]:.2f} |

            At $\theta_0 = 0$ the $h^2$ term vanishes. Then the $h^3$ term rules, and the error grows 8 times.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read section 3.3.2 of "Probabilistic Robotics" by Thrun, Burgard and Fox.
            Deck `11-ekf` page 9 of the Freiburg course (private copy) shows the same expansion.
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
