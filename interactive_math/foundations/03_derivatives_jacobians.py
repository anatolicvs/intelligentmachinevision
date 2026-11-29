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
    """Sideways offset y = d sin(theta) of a robot that drives d meters at heading theta (theta can be an array)."""
    return d * np.sin(theta)


@app.function
def offset_slope(theta, d):
    """The derivative J = dy/dtheta = d cos(theta): the 1 x 1 Jacobian of offset()."""
    return d * np.cos(theta)


@app.function
def tangent_error(theta0, h, d):
    """Error of the tangent at theta0 after a step h: f(theta0 + h) - (f(theta0) + J h). h can be an array."""
    return offset(theta0 + h, d) - offset(theta0, d) - offset_slope(theta0, d) * h


@app.function
def lagrange_bound(h, d):
    """Taylor's theorem with the Lagrange remainder: |error| <= max|f''| h^2 / 2 = d h^2 / 2, because |f''| <= d."""
    return d * np.asarray(h, dtype=float) ** 2 / 2.0


@app.function
def linearize_1d(theta0, h, d):
    """The numbers of section 1 for f(theta) = d sin(theta), with the tangent at theta0 and a step h > 0."""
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
        "half_curvature": d * abs(math.sin(theta0)) / 2.0,  # |f''(theta0)| / 2: the limit of ratio for h -> 0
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
def patch_outline(d0, theta0, dd, dth, n=48):
    """Border of the input patch [d0 - dd, d0 + dd] x [theta0 - dth, theta0 + dth], mapped two ways.

    Returns (exact, linear), two arrays of shape (2, 4n + 1): p(x0 + h) and p(x0) + J h along the border.
    """
    t = np.linspace(-1.0, 1.0, n, endpoint=False)
    one = np.ones(n)
    a = np.concatenate([t, one, -t, -one, [-1.0]]) * dd  # step in d, counterclockwise around the patch
    b = np.concatenate([-one, t, one, -t, [-1.0]]) * dth  # step in theta
    exact = drive(d0 + a, theta0 + b)
    linear = drive(d0, theta0)[:, None] + drive_jacobian(d0, theta0) @ np.vstack([a, b])
    return exact, linear


@app.function
def patch_gap(d0, theta0, dd, dth, n=41):
    """Largest distance between p(x0 + h) and p(x0) + J h over an n x n grid of steps h in the patch (brute force)."""
    a, b = np.meshgrid(np.linspace(-dd, dd, n), np.linspace(-dth, dth, n))
    exact = drive(d0 + a, theta0 + b)
    J = drive_jacobian(d0, theta0)
    p0 = drive(d0, theta0)
    gap_x = exact[0] - (p0[0] + J[0, 0] * a + J[0, 1] * b)
    gap_y = exact[1] - (p0[1] + J[1, 0] * a + J[1, 1] * b)
    return float(np.max(np.hypot(gap_x, gap_y)))


@app.function
def gap_leading_term(d0, dd, dth):
    """Second-order Taylor term of the gap at a corner of the patch: dth * sqrt(dd^2 + (d0 dth / 2)^2)."""
    return dth * math.sqrt(dd**2 + (d0 * dth / 2.0) ** 2)


@app.function
def numerical_jacobian(f, x, h, central=True):
    """Finite-difference Jacobian of f at x, one column per input.

    central: (f(x + h e_j) - f(x - h e_j)) / (2h), truncation error O(h^2).
    forward: (f(x + h e_j) - f(x)) / h, truncation error O(h).
    The central form is the one of numerical_jacobian in mobile_robotics/sheet07_ekf/helpers.py.
    """
    x = np.asarray(x, dtype=float)
    f0 = np.atleast_1d(np.asarray(f(x), dtype=float))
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
def difference_errors(d, theta, hs):
    """Largest entry error |J_num - J| of the forward and the central Jacobian of drive() at (d, theta), per step h.

    Returns (forward errors, central errors), two arrays with one value per step in hs.
    """
    exact = drive_jacobian(d, theta)
    x = np.array([d, theta])
    forward, central = [], []
    for h in hs:
        forward.append(np.max(np.abs(numerical_jacobian(lambda v: drive(v[0], v[1]), x, h, central=False) - exact)))
        central.append(np.max(np.abs(numerical_jacobian(lambda v: drive(v[0], v[1]), x, h, central=True) - exact)))
    return np.array(forward), np.array(central)


@app.function
def step_rules():
    """Machine epsilon of float64 and the rules of thumb for the step: sqrt(eps) forward, eps^(1/3) central.

    Source: Nocedal and Wright, Numerical Optimization, 2nd ed., section 8.1.
    """
    eps = float(np.finfo(float).eps)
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
def log_ticks(lo, hi, every=1):
    """Powers of ten from lo to hi (both included when they are powers), every `every` decades, for log axes."""
    first, last = math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9)
    return [10.0**k for k in range(first, last + 1) if (k - first) % every == 0]


@app.function
def teach_back_case():
    """The numbers of the teach-back question: f = d sin(theta) at theta0 = 0.5 with d = 2, steps 0.1 and 0.2."""
    theta0, d, h1, h2 = 0.5, 2.0, 0.1, 0.2
    e1 = abs(float(tangent_error(theta0, h1, d)))
    e2 = abs(float(tangent_error(theta0, h2, d)))
    return {"theta0": theta0, "d": d, "h1": h1, "h2": h2, "e1": e1, "e2": e2, "ratio": e2 / e1}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    rules = step_rules()
    return [
        ("What does the Jacobian J of a map f from R^n to R^m hold?",
         "The m x n matrix of partial derivatives J_ij = df_i / dx_j. Column j says how the output moves per unit of input j."),
        ("Write the first-order model of f near x. How fast does its error shrink?",
         "f(x + h) ~ f(x) + J h. The error is O(h^2): halve h, and the error drops about four times."),
        ("Why is the central difference more accurate than the forward difference?",
         "In (f(x+h) - f(x-h)) / (2h) the even Taylor terms cancel. The error is f''' h^2 / 6 instead of f'' h / 2."),
        ("Which step h suits a central-difference check in float64? Why not a smaller one?",
         f"About eps^(1/3) = {rules['central']:.1e}. A smaller h divides the rounding error eps |f| by h, so the error grows again."),
        ("A robot drives d meters at heading theta. What is dp/dtheta, and what does it mean?",
         "d (-sin theta, cos theta): a heading error of dtheta moves the end point about d dtheta sideways."),
        ("Where do G_t and H_t of the EKF in sheet 07 come from, and how do you test them?",
         "G_t = dg/dx at the old mean, H_t = dh/dx at the predicted mean. Central differences test both."),
    ]


@app.function
def test_slope_matches_a_central_difference():
    # Independent: a central difference with step 1e-6 (truncation near 1e-12, rounding near 1e-10).
    k = 1e-6
    for theta, d in [(0.6, 2.0), (-1.2, 0.5), (2.5, 4.0)]:
        numeric = (offset(theta + k, d) - offset(theta - k, d)) / (2.0 * k)
        assert abs(numeric - offset_slope(theta, d)) < 1e-8


@app.function
def test_tangent_error_approaches_half_the_curvature():
    # Independent: f'' from a second difference (f(x+k) - 2 f(x) + f(x-k)) / k^2, not from the formula -d sin.
    theta0, d, h, k = 0.7, 2.0, 1e-3, 1e-4
    second = (offset(theta0 + k, d) - 2.0 * offset(theta0, d) + offset(theta0 - k, d)) / k**2
    ratio = abs(float(tangent_error(theta0, h, d))) / h**2
    assert abs(ratio / (abs(second) / 2.0) - 1.0) < 2e-3
    assert abs(linearize_1d(theta0, h, d)["half_curvature"] - abs(second) / 2.0) < 1e-6


@app.function
def test_tangent_error_obeys_the_lagrange_bound():
    # Brute force: 401 tangent points times 400 steps (h = 0 is not on the grid), for three drive lengths.
    theta0 = np.linspace(-math.pi, math.pi, 401)[:, None]
    h = np.linspace(-2.0, 2.0, 400)[None, :]
    for d in (0.5, 2.0, 4.0):
        assert np.all(np.abs(tangent_error(theta0, h, d)) <= lagrange_bound(h, d) + 1e-12)


@app.function
def test_error_keeps_its_sign_on_the_widget_range():
    # Brute force over the widget range of section 1: theta0 in [0, 1.5], h in [0.05, 1.5]. The tangent lies above
    # the concave curve, so the error stays negative and error(h) / error(h/2) never divides by zero.
    theta0 = np.linspace(0.0, 1.5, 31)[:, None]
    h = np.linspace(0.05, 1.5, 30)[None, :]
    assert np.all(tangent_error(theta0, h, 1.0) < 0.0) and np.all(tangent_error(theta0, h / 2.0, 1.0) < 0.0)


@app.function
def test_halving_h_quarters_the_error():
    # O(h^2): error(h) / error(h/2) tends to 4. At theta0 = 0 the curvature vanishes, and the ratio tends to 8.
    for theta0 in (0.6, -1.2):
        assert abs(tangent_error(theta0, 1e-3, 2.0) / tangent_error(theta0, 5e-4, 2.0) - 4.0) < 1e-2
    assert abs(tangent_error(0.0, 1e-2, 2.0) / tangent_error(0.0, 5e-3, 2.0) - 8.0) < 1e-2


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
def test_patch_gap_is_second_order():
    # Brute-force grid maximum against the closed-form second-order term; the ratio tends to 1 as the patch shrinks.
    for s in (0.1, 0.01):
        brute = patch_gap(2.0, 0.3, 0.3 * s, 0.3 * s)
        assert abs(brute / gap_leading_term(2.0, 0.3 * s, 0.3 * s) - 1.0) < 0.05 * s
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


@app.function
def test_best_central_step_is_near_the_cube_root_of_eps():
    # Deterministic: no random numbers. The minimum of a rounding-noise curve wanders by a few grid points,
    # so the test allows a factor of 10 around the textbook steps of Nocedal and Wright, section 8.1.
    hs = np.logspace(-14.0, -1.0, 131)
    forward, central = difference_errors(2.0, 0.5, hs)
    rules = step_rules()
    assert rules["central"] / 10.0 < hs[np.argmin(central)] < rules["central"] * 10.0
    assert rules["forward"] / 10.0 < hs[np.argmin(forward)] < rules["forward"] * 10.0
    assert central.min() < 1e-9 < forward.min()


@app.function
def test_tex_sci_and_log_ticks_round_trip():
    # Parse the LaTeX back into a float: it must equal x to the printed digits.
    for x in (9.3e-3, -3.14159e-5, 9.96e2, 1.0, 6.055e-6):
        mantissa, power = tex_sci(x, 2).split(r" \times 10^{")
        assert abs(float(mantissa) * 10.0 ** int(power.rstrip("}")) / x - 1.0) < 1e-2
    assert log_ticks(1e-14, 1e-1, 2) == [10.0**k for k in range(-14, 0, 2)]


@app.function
def test_sign_bug_level_matches_a_central_difference_check():
    # A J with a flipped sign in entry (0, 1): central differences find exactly the predicted entry error.
    d, theta = 2.0, 1.2
    buggy = drive_jacobian(d, theta)
    buggy[0, 1] = -buggy[0, 1]
    numeric = numerical_jacobian(lambda v: drive(v[0], v[1]), np.array([d, theta]), 1e-5)
    assert abs(np.max(np.abs(numeric - buggy)) - sign_bug_level(d, theta)) < 1e-8


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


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
    mo.md(r"""
    ## 1. Zoom in: a curve becomes a line

    A robot drives a distance $d$ at heading $\theta$. Its sideways offset is $f(\theta) = d\sin\theta$.
    Near a heading $\theta_0$ the curve looks straight. The tangent predicts the offset after a small step $h$:
    $f(\theta_0 + h) \approx f(\theta_0) + J\,h$, with the slope $J = f'(\theta_0) = d\cos\theta_0$.
    The gap between curve and tangent shrinks with the square of the step: $\text{error} = O(h^2)$.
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
            width, height,
            x: { domain: [-1.7, 3.1], label: "heading θ [rad]" },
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
            width, height, style: { fontSize: "12px" },
            x: { type: "log", domain: [1e-3, 1.5], ticks: [1e-3, 1e-2, 1e-1, 1], tickFormat: power, label: "step h [rad]" },
            y: { type: "log", domain: ydomain, ticks: yticks, tickFormat: power, grid: true, label: "|error| [m]" },
            marks: [
                Plot.line(bound, { x: "h", y: "e", stroke: "#444444", strokeWidth: 1 }),
                Plot.text([bound[40]], { x: "h", y: "e", text: () => "bound d·h²/2", dx: -4, dy: -10, textAnchor: "end", fill: "#444444" }),
                Plot.line(rows, { x: "h", y: "e", stroke: "#b45b1b", strokeWidth: 2 }),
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
                The tangent gives $f(\theta_0) + J\,h = {lin1["linear"]:.3f}$, so the error is ${lin1["error"]:.4f}$.
                Left: the curve (black), the tangent (blue), the error (orange) and the step $h$ (magenta).
                The dashed gray line is the tangent before your last drag.
                Right: the error for every step on log axes, under the bound $d\,h^2/2$ (gray).
                """
            ),
        ],
        gap=0.6,
    )
    return (lin1,)


@app.cell(hide_code=True)
def _(lin1, mo):
    mo.md(rf"""
    **Analogy.** The ground under your feet looks flat, but the Earth is round.
    A flat street map works for one town. It fails for a flight around the world.

    **Do.** Predict first, then drag to check:

    1. Halve $h$. How much smaller does the orange error get?
    2. Drag $\theta_0$ to 0. Does the tangent still leave the curve as fast?
    3. Drag $d$ from 1.5 to 3.0. What happens to the slope $J$ and to the error?

    **Observe.** Now $\text{{error}}/h^2 = {lin1["ratio"]:.3f}$.
    For small $h$ it tends to $|f''(\theta_0)|/2 = d\,|\sin\theta_0|/2 = {lin1["half_curvature"]:.3f}$.
    Half the step gives the error ${lin1["error_half_step"]:.4f}$: {lin1["error"] / lin1["error_half_step"]:.2f} times smaller.
    The bound $d\,h^2/2 = {lin1["bound"]:.4f}$ holds at every $\theta_0$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Many inputs, many outputs: the Jacobian matrix

    Now take the end point of the drive: $p(d, \theta) = (d\cos\theta,\ d\sin\theta)$. Two inputs give two outputs.
    The Jacobian $J = \partial p / \partial (d, \theta)$ holds one partial derivative for each pair of output and input.
    Column $j$ says how the end point moves per unit of input $j$.
    The model is again $p(x + h) \approx p(x) + J\,h$, now with a step vector $h = (\Delta d,\ \Delta\theta)$.
    The widget sets the point $x = (d, \theta)$ and the size of a patch of steps around it.
    Sheet 07, Ex 2 (a), finds the same $\partial p / \partial\theta$ in the heading column of the motion Jacobian $G_t$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    patch = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"x = (d, \theta) = (\note{nd}{\tangle{d}},\ \note{nt}{\tangle{theta}}) \\"
                r"J = \frac{\partial p}{\partial (d, \theta)}"
                r" = \begin{bmatrix} \cos\theta & -d\sin\theta \\ \sin\theta & d\cos\theta \end{bmatrix} \\"
                r"|\Delta d| \le \note{sd}{\tangle{dd}}, \quad |\Delta\theta| \le \note{st}{\tangle{dth}}"
                r"\end{gathered}"
            ),
            parameters={
                "d": {"value": 2.5, "min_value": 1.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": MODEL},
                "theta": {"value": 0.3, "min_value": 0.0, "max_value": 0.6, "step": 0.05, "digits": 2, "color": STATE},
                "dd": {"value": 0.4, "min_value": 0.05, "max_value": 0.5, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "dth": {"value": 0.4, "min_value": 0.02, "max_value": 0.7, "step": 0.02, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "nd": "drive length",
                "nt": "heading of the drive",
                "sd": "spread of the drive length",
                "st": "spread of the heading",
            },
            theme="light",
        )
    )
    return (patch,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, patch):
    _v, _v0 = patch.values, patch.committed_values
    _exact, _linear = patch_outline(_v["d"], _v["theta"], _v["dd"], _v["dth"])
    _, _linear0 = patch_outline(_v0["d"], _v0["theta"], _v0["dd"], _v0["dth"])
    jac = drive_jacobian(_v["d"], _v["theta"])
    _p0 = drive(_v["d"], _v["theta"])
    gap = patch_gap(_v["d"], _v["theta"], _v["dd"], _v["dth"])
    gap_half = patch_gap(_v["d"], _v["theta"], _v["dd"] / 2.0, _v["dth"] / 2.0)
    lead = gap_leading_term(_v["d"], _v["dd"], _v["dth"])

    def _rows(points):
        return [{"x": float(a), "y": float(b)} for a, b in zip(points[0], points[1])]

    _tip = {"x": float(_p0[0]), "y": float(_p0[1])}
    _columns = [
        {"x1": _tip["x"], "y1": _tip["y"], "x2": float(_p0[0] + jac[0, 0] * _v["dd"]),
         "y2": float(_p0[1] + jac[1, 0] * _v["dd"]), "label": "∂p/∂d · Δd"},
        {"x1": _tip["x"], "y1": _tip["y"], "x2": float(_p0[0] + jac[0, 1] * _v["dth"]),
         "y2": float(_p0[1] + jac[1, 1] * _v["dth"]), "label": "∂p/∂θ · Δθ"},
    ]
    # Equal scales on both axes: the domains span 4.5 m by 6.2 m and hold both images at every widget setting.
    _width = 380
    _height = int(round((_width - 60) * 6.2 / 4.5 + 50))
    map_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginRight: 15, marginTop: 15, marginBottom: 35,
            x: { domain: [-0.3, 4.2], grid: true, label: "x [m]" },
            y: { domain: [-2.4, 3.8], grid: true, label: "y [m]" },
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
                Plot.dot([tip], { x: "x", y: "y", fill: "#246bce", r: 4 }),
            ],
        })
        """,
        variables={
            "exact": _rows(_exact),
            "linear": _rows(_linear),
            "before": _rows(_linear0),
            "columns": _columns,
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
                rf"""
                Column 1, $\partial p/\partial d$, has length {np.hypot(*jac[:, 0]):.2f}. It points along the heading.
                Column 2, $\partial p/\partial\theta$, has length {np.hypot(*jac[:, 1]):.2f}, equal to $d$. It points sideways.
                """
            ),
            mo.md(
                r"""
                Black: the true image of all steps in the patch, a curved band.
                Blue: the image under the model $p(x) + J\,h$, a rectangle.
                Purple arrows: the columns of $J$, times $\Delta d$ and $\Delta\theta$.
                The dashed gray outline is the blue rectangle before your last drag.
                """
            ),
            mo.md(f"The largest gap between black and blue is {gap:.3f} m."),
        ],
        gap=0.8,
    )
    mo.vstack([patch, mo.hstack([map_plot, _side], justify="start", gap=2, align="center")], gap=0.6)
    return gap, gap_half, lead


@app.cell(hide_code=True)
def _(gap, gap_half, lead, mo):
    mo.md(rf"""
    **Analogy.** A crane turns its arm and extends it. A small turn swings the hook sideways by arm length times angle.
    The two columns of $J$ are these two hook moves.

    **Do.** Predict first, then drag to check:

    1. Shrink $\Delta\theta$ to its smallest value. Do the black and blue shapes still differ?
    2. Drag $\Delta\theta$ up to 0.7. In which direction does the black band leave the blue box?
    3. Drag $d$ from 1.5 to 3.0. What happens to the second column of $J$?

    **Observe.** The largest gap is {gap:.3f} m. The second-order term predicts
    $\Delta\theta\sqrt{{\Delta d^2 + (d\,\Delta\theta/2)^2}} = {lead:.3f}$ m.
    Halve both spreads, and the gap drops to {gap_half:.4f} m: {gap / gap_half:.2f} times smaller.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Check a Jacobian with central differences

    A Jacobian derived by hand can hide a wrong sign or a missing factor.
    So sheet 07 tests $G_t$ and $H_t$ against central differences, one column $j$ at a time:

    $$J_{:,j} \approx \frac{f(x + h\,e_j) - f(x - h\,e_j)}{2h}.$$

    The even terms of the two Taylor series cancel, so the error is $O(h^2)$.
    The forward difference $\big(f(x + h\,e_j) - f(x)\big)/h$ keeps an $O(h)$ error.
    A tiny step fails too. Each value of $f$ carries a rounding error near $\varepsilon\,|f|$.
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
    step_h = 10.0 ** _v["k"]
    _now_fwd, _now_cen = difference_errors(_v["d"], _v["theta"], [step_h])
    now_fwd, now_cen = float(_now_fwd[0]), float(_now_cen[0])
    rules = step_rules()
    bug = sign_bug_level(_v["d"], _v["theta"])
    best_fwd, best_cen = float(_hs[np.argmin(_fwd)]), float(_hs[np.argmin(_cen)])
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
                Plot.text(guides, { x: "h", y: 30, text: "label", dy: 12, dx: 4, textAnchor: "start", fill: "#444444" }),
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
            "now": step_h,
            "points": [{"h": step_h, "e": max(now_fwd, _floor)}, {"h": step_h, "e": max(now_cen, _floor)}],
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
                At $h = 10^{{{_v["k"]:.1f}}}$ the forward error is ${tex_sci(now_fwd)}$ and the central error is ${tex_sci(now_cen)}$.
                Solid orange: the central difference. Dashed orange: the forward difference. Magenta: your step $h$.
                {_bug_caption} Light gray: the rules of thumb $\sqrt{{\varepsilon}}$ and $\varepsilon^{{1/3}}$.
                """
            ),
        ],
        gap=0.6,
    )
    return best_cen, best_fwd, bug, bug_seen, now_cen, now_fwd, rules, step_h


@app.cell(hide_code=True)
def _(best_cen, best_fwd, bug, bug_seen, mo, now_cen, now_fwd, rules, step_h):
    _bug_text = (f"A sign bug leaves an error of {bug:.2f}. At a good step both curves lie far below it." if bug_seen
                 else r"A sign bug leaves no error here: the entry $-d\sin\theta$ is zero at $\theta = 0$. Check at a generic point.")
    mo.md(rf"""
    **Analogy.** You measure the slope of a hill with an altimeter. You step a little uphill and a little downhill.
    Long steps miss the bend of the hill. Tiny steps drown in the noise of the altimeter.

    **Do.** Predict first, then drag to check:

    1. Drag the exponent from −2 to −4. By how much does the central error drop?
    2. Drag the exponent below −10. Does the error keep falling?
    3. Drag $\theta$ to 0. Can the check still see the sign bug?

    **Observe.** At $h = {tex_sci(step_h)}$ the forward error is ${tex_sci(now_fwd)}$ and the central error is ${tex_sci(now_cen)}$.
    On this grid the best steps are ${tex_sci(best_fwd)}$ (forward) and ${tex_sci(best_cen)}$ (central).
    The rules of thumb give $\sqrt{{\varepsilon}} = {tex_sci(rules["forward"])}$ and $\varepsilon^{{1/3}} = {tex_sci(rules["central"])}$.
    Here $\varepsilon = {tex_sci(rules["eps"])}$. {_bug_text}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the tangent and its error": mo.md(r"""
            Taylor's theorem with the Lagrange remainder gives, for some $\xi$ between $\theta_0$ and $\theta_0 + h$:

            $$f(\theta_0 + h) = f(\theta_0) + f'(\theta_0)\,h + \tfrac12 f''(\xi)\,h^2.$$

            Source: Nocedal and Wright, "Numerical Optimization", 2nd edition, Theorem 2.1.
            The tangent keeps the first two terms. So the error is the last term: $\text{error} = \tfrac12 f''(\xi)\,h^2 = O(h^2)$.
            For $f = d\sin\theta$ the curvature is $f'' = -d\sin\theta$, and $|f''| \le d$.
            So $|\text{error}| \le d\,h^2/2$ at every $\theta_0$.
            For small $h$ the point $\xi$ tends to $\theta_0$, and $|\text{error}|/h^2$ tends to $|f''(\theta_0)|/2$.
            At $\theta_0 = 0$ the curvature vanishes. Then the next term rules: $\text{error} \approx -d\,h^3/6$.
            Halving $h$ then divides the error by 8.
            The tests `test_tangent_error_obeys_the_lagrange_bound`, `test_tangent_error_approaches_half_the_curvature`
            and `test_halving_h_quarters_the_error` check these lines.
            """),
            "Derivation: the Jacobian of the drive and the gap of the patch": mo.md(r"""
            Differentiate each output by each input, and hold the other input fixed:

            $$J = \begin{bmatrix} \partial p_x/\partial d & \partial p_x/\partial\theta \\ \partial p_y/\partial d & \partial p_y/\partial\theta \end{bmatrix}
              = \begin{bmatrix} \cos\theta & -d\sin\theta \\ \sin\theta & d\cos\theta \end{bmatrix}.$$

            Sheet 07, Ex 2 (a), has the same two entries in the heading column of $G_t$.
            They are $-\delta_{trans}\sin(\mu_\theta + \delta_{rot1})$ and $\delta_{trans}\cos(\mu_\theta + \delta_{rot1})$.
            Set $d = \delta_{trans}$ and $\theta = \mu_\theta + \delta_{rot1}$ to get column 2 of $J$.

            For the gap, write the step as $h = (a, b)$. Let $u = (\cos\theta, \sin\theta)$ point along the heading.
            Let $n = (-\sin\theta, \cos\theta)$ point sideways. Then, exactly:

            $$p(x + h) - p(x) - J\,h = (d + a)(\cos b - 1)\,u + \big(d\,(\sin b - b) + a\sin b\big)\,n.$$

            To second order the gap is $-\tfrac12 d\,b^2$ along $u$ and $a\,b$ along $n$.
            At a corner of the patch this gives $|\text{gap}| \approx \Delta\theta\sqrt{\Delta d^2 + (d\,\Delta\theta/2)^2}$.
            The tests `test_drive_jacobian_matches_central_differences` and `test_patch_gap_is_second_order` check both results.
            """),
            "Derivation: central against forward differences": mo.md(r"""
            Expand $f$ around $x$ in both directions:

            $$f(x \pm h) = f(x) \pm f'(x)\,h + \tfrac12 f''(x)\,h^2 \pm \tfrac16 f'''(x)\,h^3 + O(h^4).$$

            Subtract the two lines. The even terms cancel:

            $$\frac{f(x+h) - f(x-h)}{2h} = f'(x) + \tfrac16 f'''(x)\,h^2 + O(h^4).$$

            The forward difference keeps the even term: $\big(f(x+h) - f(x)\big)/h = f'(x) + \tfrac12 f''(x)\,h + O(h^2)$.
            Rounding adds an error near $\varepsilon\,|f|/h$ to both quotients.
            Balance $|f'''|\,h^2/6$ against $\varepsilon\,|f|/h$: the best central step scales as $\varepsilon^{1/3}$.
            The same balance for the forward difference gives $\varepsilon^{1/2}$ (Nocedal and Wright, section 8.1).
            The tests `test_difference_quotients_have_orders_one_and_two` and `test_best_central_step_is_near_the_cube_root_of_eps`
            check both results.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** An EKF linearizes the drive at its heading estimate $\theta_0 = {_c["theta0"]}$, with $d = {_c["d"]}$ m.
            The heading uncertainty doubles from {_c["h1"]} rad to {_c["h2"]} rad.
            How much larger does the linearization error get, and why? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            About {_c["ratio"]:.1f} times larger: the error grows from {_c["e1"]:.4f} m to {_c["e2"]:.4f} m.
            The tangent drops the term $\tfrac12 f''\,h^2$, so the error grows with the square of the step.
            The ratio is not exactly 4, because the next term, of order $h^3$, adds a little.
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
