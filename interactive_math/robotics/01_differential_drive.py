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
def body_rates(v_l, v_r, l):
    """Forward speed v [m/s] of the axle middle and turn rate omega [rad/s] (deck 03-locomotion p4).

    v = (v_l + v_r) / 2 and omega = (v_r - v_l) / l. A positive omega turns the robot counterclockwise.
    """
    return 0.5 * (v_l + v_r), (v_r - v_l) / l


@app.function
def turn_radius(v_l, v_r, l):
    """Signed distance R [m] from the axle middle to the ICC: R = (l/2) (v_l + v_r) / (v_r - v_l) = v / omega.

    R > 0 puts the ICC on the left of the robot. Equal wheel speeds give math.inf: a straight line, no ICC.
    """
    if v_r == v_l:
        return math.inf
    return 0.5 * l * (v_l + v_r) / (v_r - v_l)


@app.function
def icc(x, y, theta, radius):
    """Instantaneous centre of curvature (x - R sin(theta), y + R cos(theta)) of the pose (x, y, theta).

    (-sin(theta), cos(theta)) is the unit vector to the left of the heading. An infinite R has no centre: None.
    """
    if not math.isfinite(radius):
        return None
    return x - radius * math.sin(theta), y + radius * math.cos(theta)


@app.function
def axle_speed(s, v_l, v_r, l):
    """Forward speed of the axle point at the signed offset s [m] from the middle (left is positive): v - omega s.

    The robot is rigid, so the speed is linear in s: v_l at s = l/2, v_r at s = -l/2, and zero at s = R (the ICC).
    """
    v, w = body_rates(v_l, v_r, l)
    return v - w * np.asarray(s, dtype=float)


@app.function
def drive(x, y, theta, v_l, v_r, l, t):
    """Pose after t seconds at constant wheel speeds (t can be an array): a turn by omega t about the ICC.

    Chord form, as in sheet 02 solution.py: the middle moves 2 R sin(omega t / 2) = v t sinc(omega t / 2) along the
    heading theta + omega t / 2. It never divides by v_r - v_l, so v_l == v_r gives the straight line.
    """
    t = np.asarray(t, dtype=float)
    v, w = body_rates(v_l, v_r, l)
    turn = w * t
    chord = v * t * np.sinc(turn / (2.0 * math.pi))  # np.sinc(z) = sin(pi z) / (pi z)
    mid = theta + 0.5 * turn
    return x + chord * np.cos(mid), y + chord * np.sin(mid), theta + turn


@app.function
def rotate_about_icc(x, y, theta, v_l, v_r, l, t):
    """The same motion in its textbook form (deck 03-locomotion p5): turn (x, y) by omega t about the ICC.

    Needs v_l != v_r. Near v_l == v_r it divides by a tiny v_r - v_l and loses digits; drive() does not.
    """
    t = np.asarray(t, dtype=float)
    _, w = body_rates(v_l, v_r, l)
    cx, cy = icc(x, y, theta, turn_radius(v_l, v_r, l))
    c, s = np.cos(w * t), np.sin(w * t)
    return c * (x - cx) - s * (y - cy) + cx, s * (x - cx) + c * (y - cy) + cy, theta + w * t


@app.function
def euler_steps(t, dt):
    """Number of Euler steps n = max(1, round(t / dt)) and their length h = t / n, as in sheet 02 solution.py."""
    n = max(1, int(round(t / dt)))
    return n, t / n


@app.function
def euler_path(x, y, theta, v_l, v_r, l, t, dt):
    """Euler integration of one command (sheet 02 extension): n steps of length h, see euler_steps.

    Each step moves v h along the current heading, then turns by omega h. Returns the n + 1 poses, shape (n + 1, 3).
    """
    v, w = body_rates(v_l, v_r, l)
    n, h = euler_steps(t, dt)
    poses = [(x, y, theta)]
    for _ in range(n):
        x, y, theta = x + v * math.cos(theta) * h, y + v * math.sin(theta) * h, theta + w * h
        poses.append((x, y, theta))
    return np.array(poses)


@app.function
def euler_end_error(x, y, theta, v_l, v_r, l, t, dt):
    """Distance [m] between the end of the Euler path and the exact end position after t seconds."""
    end = euler_path(x, y, theta, v_l, v_r, l, t, dt)[-1]
    ex, ey, _ = drive(x, y, theta, v_l, v_r, l, t)
    return math.hypot(end[0] - ex, end[1] - ey)


@app.function
def euler_error_law(v_l, v_r, l, t, h):
    """First-order end error of Euler steps of length h: the chord |p(t) - p_0| times |omega| h / 2.

    Each Euler step points omega h / 2 behind the exact chord of its step. So the Euler path is the exact path,
    turned by -omega h / 2 about the start (derivation 3). The relative gap to the true error is (omega h)^2 / 72.
    """
    v, w = body_rates(v_l, v_r, l)
    chord = abs(v * t * float(np.sinc(w * t / (2.0 * math.pi))))
    return chord * abs(w) * h / 2.0


@app.function
def integrate_pose(x, y, theta, v_l, v_r, l, t, n=2000):
    """Test reference: x(t) = x + int_0^t v cos(theta + omega s) ds, and y(t) with sin (deck 03-locomotion p5-6).

    Simpson's rule on 2 n intervals. It uses neither R nor the ICC.
    """
    v, w = body_rates(v_l, v_r, l)
    s = np.linspace(0.0, t, 2 * n + 1)
    weights = np.ones(2 * n + 1)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    weights *= t / (6.0 * n)
    heading = theta + w * s
    return x + v * float(weights @ np.cos(heading)), y + v * float(weights @ np.sin(heading)), theta + w * t


@app.function
def sheet02():
    """Numbers of sheet 02, Ex 2b, as in mobile_robotics/sheet02_locomotion/helpers.py.

    l: wheel distance [m]. start: pose (x [m], y [m], theta [rad]). c1, c2, c3: (v_l [m/s], v_r [m/s], t [s]).
    """
    return {"l": 0.5, "start": (1.5, 2.0, 0.5 * math.pi),
            "commands": [(0.3, 0.3, 3.0), (0.1, -0.1, 1.0), (0.2, 0.0, 2.0)]}


@app.function
def sheet_poses():
    """The start pose of sheet 02, Ex 2b, and the exact pose after c1, after c2 and after c3 (by drive)."""
    sheet = sheet02()
    poses = [sheet["start"]]
    for v_l, v_r, t in sheet["commands"]:
        poses.append(tuple(float(p) for p in drive(*poses[-1], v_l, v_r, sheet["l"], t)))
    return poses


@app.function
def fmt(a, digits=2):
    """A number for a formula in the text. A negative number gets parentheses, so a - (-b) stays readable."""
    return f"({a:.{digits}f})" if a < 0 else f"{a:.{digits}f}"


@app.function
def path_rows(x, y, theta, v_l, v_r, l, t_end, n=121):
    """Plot rows {x, y, part}: the paths of the axle middle and of both wheels during t_end seconds."""
    cx, cy, th = drive(x, y, theta, v_l, v_r, l, np.linspace(0.0, t_end, n))
    rows = []
    for part, offset in (("middle", 0.0), ("left wheel", 0.5 * l), ("right wheel", -0.5 * l)):
        px, py = cx - offset * np.sin(th), cy + offset * np.cos(th)
        rows += [{"x": float(a), "y": float(b), "part": part} for a, b in zip(px, py)]
    return rows


@app.function
def robot_rows(x, y, theta, l, tag, wheel=0.14):
    """Plot rows {x, y, part, kind} that draw the robot from above: the axle and two wheels `wheel` metres long."""
    hx, hy, nx, ny = math.cos(theta), math.sin(theta), -math.sin(theta), math.cos(theta)
    rows = [{"x": x + s * 0.5 * l * nx, "y": y + s * 0.5 * l * ny, "part": f"{tag} axle", "kind": "axle"}
            for s in (1.0, -1.0)]
    for side, s in (("left", 1.0), ("right", -1.0)):
        wx, wy = x + s * 0.5 * l * nx, y + s * 0.5 * l * ny
        rows += [{"x": wx + k * 0.5 * wheel * hx, "y": wy + k * 0.5 * wheel * hy, "part": f"{tag} {side}", "kind": "wheel"}
                 for k in (-1.0, 1.0)]
    return rows


@app.function
def wheel_arrows(x, y, theta, v_l, v_r, l, seconds=1.0):
    """Plot rows {x1, y1, x2, y2}: each wheel velocity as the distance the wheel rolls in `seconds`. No zero arrows."""
    hx, hy, nx, ny = math.cos(theta), math.sin(theta), -math.sin(theta), math.cos(theta)
    rows = []
    for speed, s in ((v_l, 1.0), (v_r, -1.0)):
        wx, wy = x + s * 0.5 * l * nx, y + s * 0.5 * l * ny
        if abs(speed) > 1e-9:
            rows.append({"x1": wx, "y1": wy, "x2": wx + seconds * speed * hx, "y2": wy + seconds * speed * hy})
    return rows


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("A differential drive has the wheel speeds v_l, v_r and the wheel distance l. Write v and omega.",
         "v = (v_l + v_r)/2 and omega = (v_r - v_l)/l. The sum of the speeds moves the robot, their difference turns it."),
        ("Where is the ICC of a differential drive, and what is R?",
         "R = (l/2)(v_l + v_r)/(v_r - v_l) = v/omega. The ICC lies on the axle line, R from the middle: "
         "ICC = (x - R sin theta, y + R cos theta). R > 0 puts it on the left."),
        ("What are R and the ICC for v_l = v_r, for v_l = -v_r, and for v_l = 0?",
         "With v_l = v_r, R is infinite: a straight line, no ICC. With v_l = -v_r, R = 0: a turn on the spot. "
         "With v_l = 0, R = l/2: a pivot on the left wheel."),
        ("Why is each wheel speed proportional to its distance from the ICC?",
         "The robot is rigid and turns about the ICC at one rate omega. So v_l = omega (R - l/2) and v_r = omega (R + l/2)."),
        ("How does Euler integration fail on a constant-speed turn, and by how much?",
         "Each step goes along the old heading, omega h/2 behind the exact chord. So the Euler path is the exact path, "
         "turned by -omega h/2 about the start. End error = chord * |omega| h/2: first order in h."),
        ("Why should code not use the ICC formula with an exact test v_l == v_r?",
         "Near v_l = v_r the ICC form divides by a tiny v_r - v_l and loses digits. The chord form "
         "v t sinc(omega t/2) along theta + omega t/2 needs no division."),
    ]


@app.function
def test_axle_points_move_at_v_minus_omega_s():
    # Central differences of drive(): each axle point moves along the heading at v - omega s, the ICC point not at all.
    # Seeded commands, so the test is deterministic: no false failure.
    l, eps = 0.5, 1e-6
    rng = np.random.default_rng(1)

    def axle_point(pose, s):
        x, y, theta = (float(c) for c in pose)
        return np.array([x - s * math.sin(theta), y + s * math.cos(theta)])

    for v_l, v_r, t in zip(rng.uniform(-0.5, 0.5, 25), rng.uniform(-0.5, 0.5, 25), rng.uniform(0.2, 6.0, 25)):
        offsets = [0.5 * l, -0.5 * l, float(rng.uniform(-1.0, 1.0))]
        radius = turn_radius(v_l, v_r, l)
        if abs(radius) < 5.0:
            offsets.append(radius)
        before = drive(0.3, -0.2, 0.8, v_l, v_r, l, t - eps)
        after = drive(0.3, -0.2, 0.8, v_l, v_r, l, t + eps)
        theta = float(drive(0.3, -0.2, 0.8, v_l, v_r, l, t)[2])
        heading = np.array([math.cos(theta), math.sin(theta)])
        for s in offsets:
            velocity = (axle_point(after, s) - axle_point(before, s)) / (2.0 * eps)
            assert np.allclose(velocity, axle_speed(s, v_l, v_r, l) * heading, atol=1e-6)


@app.function
def test_icc_is_the_centre_of_the_driven_circle():
    # Three points of the integrated motion (Simpson's rule, no R or ICC inside) fix a circle. Its centre is the ICC.
    l, x, y = 0.5, 0.4, -1.3
    for v_l, v_r, theta in [(0.1, 0.3, 0.0), (0.4, -0.1, 2.0), (-0.2, 0.35, -1.2), (0.0, 0.25, 0.7)]:
        p = [np.array(integrate_pose(x, y, theta, v_l, v_r, l, t)[:2]) for t in (0.0, 1.1, 2.7)]
        a = 2.0 * np.array([p[1] - p[0], p[2] - p[0]])
        b = np.array([p[1] @ p[1] - p[0] @ p[0], p[2] @ p[2] - p[0] @ p[0]])
        assert np.allclose(np.linalg.solve(a, b), icc(x, y, theta, turn_radius(v_l, v_r, l)), atol=1e-9)


@app.function
def test_drive_matches_the_integrals():
    # The chord form against Simpson's rule on the integrals of deck 03-locomotion p5-6. Seeded: deterministic.
    rng = np.random.default_rng(2)
    commands = zip(rng.uniform(-0.5, 0.5, 20), rng.uniform(-0.5, 0.5, 20), rng.uniform(0.1, 8.0, 20),
                   rng.uniform(-3.0, 3.0, 20))
    for v_l, v_r, t, theta in commands:
        ours = drive(0.4, -1.3, theta, v_l, v_r, 0.5, t)
        assert np.allclose(ours, integrate_pose(0.4, -1.3, theta, v_l, v_r, 0.5, t), atol=1e-10)


@app.function
def test_rotation_about_the_icc_matches_the_chord_form():
    # Two closed forms of the same motion: the textbook turn about the ICC and the chord of drive(). Seeded.
    rng = np.random.default_rng(3)
    for v_l, v_r, t in zip(rng.uniform(-0.5, 0.5, 20), rng.uniform(-0.5, 0.5, 20), rng.uniform(0.1, 8.0, 20)):
        if abs(v_r - v_l) > 1e-3:
            ours = rotate_about_icc(1.0, 2.0, 0.3, v_l, v_r, 0.5, t)
            assert np.allclose(ours, drive(1.0, 2.0, 0.3, v_l, v_r, 0.5, t), atol=1e-9)


@app.function
def test_sheet_commands_match_the_official_poses():
    # Textbook value: solution 02 p4 of the Freiburg course prints the poses after c1, c2, c3 with 6 decimals.
    # mobile_robotics/sheet02_locomotion/helpers.py keeps them as OFFICIAL_POSES.
    official = [(1.5, 2.9, 1.570796), (1.5, 2.9, 1.170796), (1.639676, 3.035655, 0.370796)]
    for ours, theirs in zip(sheet_poses()[1:], official):
        assert np.allclose(ours, theirs, atol=1e-6)


@app.function
def test_euler_polygon_is_the_exact_path_turned_about_the_start():
    # Brute-force Euler loop against derivation 3: each Euler point is the exact point at the same time, turned by
    # -omega h / 2 about the start and stretched by (omega h / 2) / sin(omega h / 2). An identity: tolerance 1e-12.
    x0, y0, theta0, l = 0.3, -0.7, 0.9, 0.5
    for v_l, v_r, t, dt in [(0.2, 0.0, 6.0, 0.5), (0.1, 0.45, 3.7, 0.2), (-0.3, 0.2, 5.0, 0.25), (0.5, 0.1, 9.0, 1.0)]:
        poses = euler_path(x0, y0, theta0, v_l, v_r, l, t, dt)
        n, h = euler_steps(t, dt)
        a = body_rates(v_l, v_r, l)[1] * h
        ex, ey, _ = drive(x0, y0, theta0, v_l, v_r, l, h * np.arange(n + 1))
        start = complex(x0, y0)
        turned = start + (0.5 * a) / math.sin(0.5 * a) * np.exp(-0.5j * a) * (ex + 1j * ey - start)
        assert np.allclose(turned, poses[:, 0] + 1j * poses[:, 1], rtol=0.0, atol=1e-12)


@app.function
def test_euler_error_follows_the_first_order_law():
    # Brute-force Euler error against chord * |omega| h / 2. Derivation 3 gives the relative gap (omega h)^2 / 72,
    # below 0.4 % here. Halving the step halves the error.
    for v_l, v_r, t in [(0.2, 0.0, 6.0), (0.1, 0.45, 3.7), (-0.3, 0.2, 5.0)]:
        for dt in (0.5, 0.1, 0.02):
            error = euler_end_error(0.3, -0.7, 0.9, v_l, v_r, 0.5, t, dt)
            assert abs(error / euler_error_law(v_l, v_r, 0.5, t, euler_steps(t, dt)[1]) - 1.0) < 0.01
        ratio = euler_end_error(0.3, -0.7, 0.9, v_l, v_r, 0.5, t, 0.1) / euler_end_error(0.3, -0.7, 0.9, v_l, v_r, 0.5, t, 0.05)
        assert 1.9 < ratio < 2.1


@app.function
def test_chord_form_stays_exact_near_a_straight_line():
    # Trap of sheet 02: v_r - v_l = 1e-13. The true end lies within 1e-12 m of the straight line of 0.9 m.
    # The chord form keeps that; the ICC form divides by 1e-13 and misses by about 1e-4 m (IEEE arithmetic, deterministic).
    straight = (1.3 + 0.9 * math.cos(1.0), 2.1 + 0.9 * math.sin(1.0))
    assert np.allclose(drive(1.3, 2.1, 1.0, 0.3, 0.3, 0.5, 3.0)[:2], straight, rtol=0.0, atol=1e-15)
    x, y, theta = drive(1.3, 2.1, 1.0, 0.3, 0.3 + 1e-13, 0.5, 3.0)
    assert math.hypot(x - straight[0], y - straight[1]) < 1e-9 and abs(theta - 1.0) < 1e-9
    rx, ry, _ = rotate_about_icc(1.3, 2.1, 1.0, 0.3, 0.3 + 1e-13, 0.5, 3.0)
    assert math.hypot(rx - straight[0], ry - straight[1]) > 1e-6


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    DRIVE_TIME = 4.0  # seconds of driving in the plot of section 1
    return DRIVE_TIME, MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Differential drive and the instantaneous centre of curvature

    Many indoor robots steer like a wheelchair: two driven wheels on one axle, and no steering wheel.
    The motors set two wheel speeds, but a planner thinks in forward speed, turn rate and arcs.
    This notebook connects the two through one point: the centre that the robot turns about.

    | Where this idea lives in the repository | File |
    |---|---|
    | Sheet 02 lesson: exercise, solution, runner and tests | [`mobile_robotics/sheet02_locomotion/`](../../mobile_robotics/sheet02_locomotion/) |
    | `diffdrive`, the exact pose after one command (Ex 2a) | [`mobile_robotics/sheet02_locomotion/solution.py`](../../mobile_robotics/sheet02_locomotion/solution.py) |
    | The ICC form with $R$, and a SciPy reference of the motion | [`mobile_robotics/sheet02_locomotion/helpers.py`](../../mobile_robotics/sheet02_locomotion/helpers.py) |
    | The same circle centre in the velocity motion model | [`fundamentals/mcl/motion.py`](../../fundamentals/mcl/motion.py) |
    | Wheel speeds to $(v, \omega)$ in the Isaac Sim robot lab | [`isaac-sim/lime_lab/kinematics.py`](../../isaac-sim/lime_lab/kinematics.py) |

    Notation: $v_l$ and $v_r$ are the wheel speeds in m/s, and $l$ is the distance between the wheels in m.
    The pose $(x, y, \theta)$ belongs to the middle of the axle, and $\theta = 0$ faces along $+x$.
    A positive $\omega$ turns the robot counterclockwise. A positive $R$ puts the ICC on its left.

    Sources: deck `03-locomotion` pages 4 to 6 of the Freiburg course (private copy).
    Siegwart et al. derive the rates in *Introduction to Autonomous Mobile Robots*, section 3.2.
    Their $l$ is half of our wheel distance.
    Thrun et al. use the same circle centre with $R = v/\omega$ in *Probabilistic Robotics*, section 5.3.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Two wheel speeds become one speed and one turn rate

    Each wheel rolls straight ahead along the heading, at its own speed.
    The middle of the axle moves at the mean speed $v = (v_l + v_r)/2$.
    The difference of the two speeds turns the robot at the rate $\omega = (v_r - v_l)/l$.
    A wide robot turns slower than a narrow one with the same speed difference.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    rates = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{speed}\quad & v = \frac{\note{nl}{\tangle{vl}} + \note{nr}{\tangle{vr}}}{2} \\"
                r"\text{turn rate}\quad & \omega = \frac{\tangle{vr} - \tangle{vl}}{\note{nw}{\tangle{l}}}"
                r"\end{aligned}"
            ),
            parameters={
                "vl": {"value": 0.20, "min_value": -0.5, "max_value": 0.5, "step": 0.01, "digits": 2, "color": STATE},
                "vr": {"value": 0.40, "min_value": -0.5, "max_value": 0.5, "step": 0.01, "digits": 2, "color": STATE},
                "l": {"value": 0.50, "min_value": 0.1, "max_value": 1.0, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={
                "nl": "left wheel speed in m/s",
                "nr": "right wheel speed in m/s",
                "nw": "distance between the wheels in m",
            },
            theme="light",
        )
    )
    return (rates,)


@app.cell(hide_code=True)
def _(DRIVE_TIME, ObservablePlot, mo, rates):
    _v, _v0 = rates.values, rates.committed_values
    _start = (0.0, 0.0, 0.5 * math.pi)
    _speed, _rate = body_rates(_v["vl"], _v["vr"], _v["l"])
    _end = [float(p) for p in drive(*_start, _v["vl"], _v["vr"], _v["l"], DRIVE_TIME)]
    _before = [r for r in path_rows(*_start, _v0["vl"], _v0["vr"], _v0["l"], DRIVE_TIME) if r["part"] == "middle"]
    _head = [{"x1": _end[0], "y1": _end[1], "x2": _end[0] + 0.2 * math.cos(_end[2]), "y2": _end[1] + 0.2 * math.sin(_end[2])}]
    drive_plot = ObservablePlot(
        """
        Plot.plot({
            width: width,
            aspectRatio: 1,
            x: { domain: [-1.5, 1.5], grid: true, label: "x [m]" },
            y: { domain: [-1.5, 1.5], grid: true, label: "y [m]" },
            marks: [
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(paths.filter((d) => d.part !== "middle"),
                          { x: "x", y: "y", z: "part", stroke: "#246bce", strokeWidth: 1, clip: true }),
                Plot.line(paths.filter((d) => d.part === "middle"),
                          { x: "x", y: "y", stroke: "#246bce", strokeWidth: 3, clip: true }),
                Plot.line(robots.filter((d) => d.kind === "axle"),
                          { x: "x", y: "y", z: "part", stroke: "#6f5cbd", strokeWidth: 2.5, clip: true }),
                Plot.line(robots.filter((d) => d.kind === "wheel"),
                          { x: "x", y: "y", z: "part", stroke: "#444444", strokeWidth: 6, clip: true }),
                Plot.arrow(arrows, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.arrow(head, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#444444", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={
            "paths": path_rows(*_start, _v["vl"], _v["vr"], _v["l"], DRIVE_TIME),
            "before": _before,
            "robots": robot_rows(*_start, _v["l"], "start") + robot_rows(*_end, _v["l"], "end"),
            "arrows": wheel_arrows(*_start, _v["vl"], _v["vr"], _v["l"]),
            "head": _head,
        },
        width=440,
        height=440,
    )
    _caption = mo.md(
        rf"""
        $v = \dfrac{{{_v["vl"]:.2f} + {fmt(_v["vr"])}}}{{2}} = {_speed:.3f}$ m/s and
        $\omega = \dfrac{{{_v["vr"]:.2f} - {fmt(_v["vl"])}}}{{{_v["l"]:.2f}}} = {_rate:.3f}$ rad/s.

        In $T = {DRIVE_TIME:.0f}$ s the robot turns by $\omega T = {_rate * DRIVE_TIME:.2f}$ rad, or ${math.degrees(_rate * DRIVE_TIME):.0f}^\circ$.
        The middle travels ${abs(_speed) * DRIVE_TIME:.2f}$ m.
        The left wheel rolls ${abs(_v["vl"]) * DRIVE_TIME:.2f}$ m and the right wheel ${abs(_v["vr"]) * DRIVE_TIME:.2f}$ m.

        The robot starts at the origin and faces up. Blue arrows: the wheel speeds, as the distance per second.
        Thick blue: the path of the middle. Thin blue: the paths of the wheels.
        Violet: the axle of length $l$. The gray arrow shows the heading at the end.
        Dashed gray: the path before your last drag.
        """
    )
    s1 = {"v": _speed, "w": _rate}
    mo.vstack(
        [rates, mo.hstack([drive_plot, _caption.style({"max-width": "36rem"})], justify="start", align="center", gap=1.5)],
        gap=0.6,
    )
    return (s1,)


@app.cell(hide_code=True)
def _(mo, rates, s1):
    _v = rates.values
    mo.md(rf"""
    **Analogy.** A wheelchair has no steering wheel. Push the right rim harder than the left one, and the chair turns left.
    Push both rims equally, and it rolls straight.

    **Do.** Predict first, then drag to check:

    1. Make $v_l$ equal to $v_r$. Which path do you expect?
    2. Make $v_l = -v_r$. Where does the middle of the axle go?
    3. Double $l$ and keep both speeds. What happens to $\omega$ and to the curve?

    **Observe.** Now $v_r - v_l = {_v["vr"] - _v["vl"]:.2f}$ m/s, so $\omega = {s1["w"]:.3f}$ rad/s and $v = {s1["v"]:.3f}$ m/s.
    The sum of the wheel speeds moves the robot. Only their difference turns it.
    With $v_l = -v_r$ the middle stands still, and the robot turns on the spot.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _l = sheet02()["l"]
    mo.md(rf"""
    ## 2. One point stands still: the instantaneous centre of curvature

    The robot is rigid. So the forward speed of its axle points changes linearly along the axle.
    One point on the axle line has speed zero, and the whole robot turns about it at the rate $\omega$.
    This point is the instantaneous centre of curvature (ICC). Its signed distance from the middle is $R = v/\omega$:

    $$R = \frac{{l}}{{2}}\,\frac{{v_l + v_r}}{{v_r - v_l}}, \qquad \mathrm{{ICC}} = (x - R\sin\theta,\ y + R\cos\theta).$$

    The vector $(-\sin\theta, \cos\theta)$ points to the left of the heading, so the ICC lies $R$ to the left.
    Here the robot stands at the origin. Its wheels sit $l = {_l:.2f}$ m apart, as on sheet 02.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    centre = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{radius}\quad & R = \frac{l}{2}\cdot"
                r"\frac{\note{nl}{\tangle{vl}} + \note{nr}{\tangle{vr}}}{\tangle{vr} - \tangle{vl}} \\"
                r"\text{centre}\quad & \mathrm{ICC} = (x - R\sin\note{nt}{\tangle{th}},\ y + R\cos\tangle{th})"
                r"\end{aligned}"
            ),
            parameters={
                "vl": {"value": 0.10, "min_value": -0.5, "max_value": 0.5, "step": 0.01, "digits": 2, "color": STATE},
                "vr": {"value": 0.30, "min_value": -0.5, "max_value": 0.5, "step": 0.01, "digits": 2, "color": STATE},
                "th": {"value": 0.0, "min_value": -3.15, "max_value": 3.15, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={
                "nl": "left wheel speed in m/s",
                "nr": "right wheel speed in m/s",
                "nt": "heading in rad: where the robot faces",
            },
            theme="light",
        )
    )
    return (centre,)


@app.cell(hide_code=True)
def _(ObservablePlot, centre, mo):
    _v, _v0 = centre.values, centre.committed_values
    _l = sheet02()["l"]
    _speed, _rate = body_rates(_v["vl"], _v["vr"], _l)
    _R = turn_radius(_v["vl"], _v["vr"], _l)
    _c = icc(0.0, 0.0, _v["th"], _R)

    def _path(vals):
        """The path of the middle for the values of one drag state: a circle about the ICC, or a straight line."""
        speed, _ = body_rates(vals["vl"], vals["vr"], _l)
        radius = turn_radius(vals["vl"], vals["vr"], _l)
        point = icc(0.0, 0.0, vals["th"], radius)
        if point is None:
            if speed == 0.0:
                return []
            return [{"x": k * math.cos(vals["th"]), "y": k * math.sin(vals["th"])} for k in (-3.0, 3.0)]
        return [{"x": point[0] + abs(radius) * math.cos(a), "y": point[1] + abs(radius) * math.sin(a)}
                for a in np.linspace(0.0, 2.0 * math.pi, 181)]

    _hx, _hy, _nx, _ny = math.cos(_v["th"]), math.sin(_v["th"]), -math.sin(_v["th"]), math.cos(_v["th"])
    _speed_line = [{"x": s * _nx + float(axle_speed(s, _v["vl"], _v["vr"], _l)) * _hx,
                    "y": s * _ny + float(axle_speed(s, _v["vl"], _v["vr"], _l)) * _hy} for s in (-3.0, 3.0)]
    icc_plot = ObservablePlot(
        """
        Plot.plot({
            width: width,
            aspectRatio: 1,
            x: { domain: [-1.25, 1.25], grid: true, label: "x [m]" },
            y: { domain: [-1.25, 1.25], grid: true, label: "y [m]" },
            marks: [
                Plot.line(axle, { x: "x", y: "y", stroke: "#bbbbbb", strokeWidth: 1.5, clip: true }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(path, { x: "x", y: "y", stroke: "#444444", strokeWidth: 1.5, clip: true }),
                Plot.line(speed, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1, clip: true }),
                Plot.line(radius, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2.5, clip: true }),
                Plot.line(robot.filter((d) => d.kind === "axle"),
                          { x: "x", y: "y", z: "part", stroke: "#6f5cbd", strokeWidth: 2.5 }),
                Plot.line(robot.filter((d) => d.kind === "wheel"),
                          { x: "x", y: "y", z: "part", stroke: "#444444", strokeWidth: 6 }),
                Plot.arrow(arrows, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(centres, { x: "x", y: "y", r: 5, fill: "#222222", clip: true }),
                Plot.text(centres, { x: "x", y: "y", text: "text", dy: -13, fill: "#222222", fontWeight: "bold", clip: true }),
            ],
        })
        """,
        variables={
            "axle": [{"x": s * _nx, "y": s * _ny} for s in (-3.0, 3.0)],
            "before": _path(_v0),
            "path": _path(_v),
            "speed": _speed_line,
            "radius": [] if _c is None else [{"x": 0.0, "y": 0.0}, {"x": _c[0], "y": _c[1]}],
            "robot": robot_rows(0.0, 0.0, _v["th"], _l, "robot"),
            "arrows": wheel_arrows(0.0, 0.0, _v["th"], _v["vl"], _v["vr"], _l),
            "centres": [] if _c is None else [{"x": _c[0], "y": _c[1], "text": "ICC"}],
        },
        width=440,
        height=440,
    )
    if _c is None and _speed == 0.0:
        _caption = mo.md("Both wheels stand still. The robot does not move, so it has no ICC.")
    elif _c is None:
        _caption = mo.md(
            r"""
            Both wheels run at the same speed, so $\omega = 0$ and $R = \infty$.
            The thin blue line through the arrow tips runs parallel to the axle and never meets it.
            The robot drives straight and has no ICC.
            """
        )
    else:
        _caption = mo.md(
            rf"""
            $R = {_l / 2:.2f} \cdot \dfrac{{{_v["vl"]:.2f} + {fmt(_v["vr"])}}}{{{_v["vr"]:.2f} - {fmt(_v["vl"])}}} = {_R:.3f}$ m,
            so the ICC sits at $({_c[0]:.3f}, {_c[1]:.3f})$.

            Blue arrows: the wheel speeds, as the distance per second.
            The thin blue line through their tips gives the speed of every axle point.
            It meets the gray axle line at the ICC, where the speed is zero.

            Black: $R$. Dark gray circle: the path of the middle. Dashed gray: the circle before your last drag.
            """
        )
    s2 = {"v": _speed, "w": _rate, "R": _R, "l": _l}
    mo.vstack(
        [centre, mo.hstack([icc_plot, _caption.style({"max-width": "36rem"})], justify="start", align="center", gap=1.5)],
        gap=0.6,
    )
    return (s2,)


@app.cell(hide_code=True)
def _(mo, s2):
    _R, _w, _l = s2["R"], s2["w"], s2["l"]
    if math.isfinite(_R):
        _observe = mo.md(rf"""
        **Observe.** Now $R = {_R:.3f}$ m. The left wheel sits $R - l/2 = {_R - _l / 2:.3f}$ m from the ICC.
        The right wheel sits $R + l/2 = {_R + _l / 2:.3f}$ m from it.
        Times $\omega = {_w:.3f}$ rad/s, this gives ${_w * (_R - _l / 2):.3f}$ and ${_w * (_R + _l / 2):.3f}$ m/s: the two wheel speeds.
        Each wheel speed is $\omega$ times the signed distance from the wheel to the ICC.
        """)
    else:
        _observe = mo.md(rf"""
        **Observe.** Now $\omega = 0$: every axle point moves at $v = {s2["v"]:.3f}$ m/s, and the robot never turns.
        Bring $v_l$ a little below $v_r$. Then $R$ becomes large, and the ICC appears far away on the axle line.
        """)
    _analogy_do = mo.md(r"""
    **Analogy.** A door turns about its hinge. The handle moves fast, the middle of the door slower, and the hinge stands still.
    The ICC is the hinge of the robot, for as long as the wheel speeds stay the same.

    **Do.** Predict first, then drag to check:

    1. Stop the left wheel. Where do you expect the ICC?
    2. Make $v_l = -v_r$. What is $R$ now?
    3. Drag $\theta$ around. Which path does the ICC take?
    4. Bring $v_l$ close to $v_r$. What happens to $R$?
    """)
    # A block div around each part keeps normal paragraph spacing inside the flex column of vstack.
    mo.vstack([_analogy_do.style({"display": "block"}), _observe.style({"display": "block"})], gap=0)
    return


@app.cell(hide_code=True)
def _(mo):
    _v_l, _v_r, _t = sheet02()["commands"][2]
    mo.md(rf"""
    ## 3. Drive for $t$ seconds: a turn about the ICC

    With constant wheel speeds, the ICC stays in place. So the middle of the axle moves on a circle about it.
    After $t$ seconds the pose is the start pose, turned by $\omega t$ about the ICC.
    Many simulators take Euler steps instead: move straight along the current heading for $\Delta t$, then turn.
    This section drives command $c_3$ of sheet 02, Ex 2b: $v_l = {_v_l:.1f}$ m/s and $v_r = {_v_r:.1f}$ m/s.
    The sheet drives it for ${_t:.0f}$ s from the pose after $c_1$ and $c_2$.
    Drag $t$ to ${_t:.0f}$ s to see the answer of Ex 2b, then compare it with your `diffdrive`.
    Sources: deck `03-locomotion` pages 5 to 6 and the Euler extension of sheet 02.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    steps = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{exact}\quad & p(t) = \mathrm{ICC} + \mathrm{Rot}(\omega\cdot\note{nt}{\tangle{t}})\,(p_0 - \mathrm{ICC}) \\"
                r"\text{Euler}\quad & p_{k+1} = p_k + v\cdot\note{nh}{\tangle{dt}}\cdot(\cos\theta_k,\ \sin\theta_k)"
                r"\end{aligned}"
            ),
            parameters={
                "t": {"value": 6.0, "min_value": 0.5, "max_value": 16.0, "step": 0.5, "digits": 1, "color": MODEL},
                "dt": {"value": 0.5, "min_value": 0.05, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={"nt": "seconds of driving", "nh": "Euler step: seconds per straight move"},
            theme="light",
        )
    )
    return (steps,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, steps):
    _t, _dt = steps.values["t"], steps.values["dt"]
    _t0, _dt0 = steps.committed_values["t"], steps.committed_values["dt"]
    _sheet = sheet02()
    _l = _sheet["l"]
    _v_l, _v_r, _ = _sheet["commands"][2]
    _p0 = sheet_poses()[2]
    _speed, _rate = body_rates(_v_l, _v_r, _l)
    _c = icc(*_p0, turn_radius(_v_l, _v_r, _l))
    _n, _h = euler_steps(_t, _dt)
    _ex, _ey, _eth = rotate_about_icc(*_p0, _v_l, _v_r, _l, np.linspace(0.0, _t, 181))
    _euler = euler_path(*_p0, _v_l, _v_r, _l, _t, _dt)
    _before = euler_path(*_p0, _v_l, _v_r, _l, _t0, _dt0)
    _miss = euler_end_error(*_p0, _v_l, _v_r, _l, _t, _dt)
    _grid = []
    for _d in np.arange(0.05, 1.0 + 1e-9, 0.05):
        _grid.append({"h": euler_steps(_t, float(_d))[1], "err": 100.0 * euler_end_error(*_p0, _v_l, _v_r, _l, _t, float(_d))})
    _law = [{"h": float(_x), "err": 100.0 * euler_error_law(_v_l, _v_r, _l, _t, float(_x))} for _x in np.geomspace(0.04, 1.2, 40)]
    _box = 0.55
    path_plot = ObservablePlot(
        """
        Plot.plot({
            width: width,
            aspectRatio: 1,
            x: { domain: xdomain, grid: true, label: "x [m]" },
            y: { domain: ydomain, grid: true, label: "y [m]" },
            marks: [
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(exact, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2 }),
                Plot.line(euler, { x: "x", y: "y", stroke: "#a23b78", strokeWidth: 1.5 }),
                Plot.dot(euler, { x: "x", y: "y", fill: "#a23b78", r: 2.5 }),
                Plot.line(miss, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 3 }),
                Plot.line(robot.filter((d) => d.kind === "axle"),
                          { x: "x", y: "y", z: "part", stroke: "#6f5cbd", strokeWidth: 2.5 }),
                Plot.line(robot.filter((d) => d.kind === "wheel"),
                          { x: "x", y: "y", z: "part", stroke: "#444444", strokeWidth: 6 }),
                Plot.arrow(arrows, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(centres, { x: "x", y: "y", r: 5, fill: "#222222" }),
                Plot.text(centres, { x: "x", y: "y", text: "text", dx: 12, textAnchor: "start", fill: "#222222", fontWeight: "bold" }),
            ],
        })
        """,
        variables={
            "xdomain": [_c[0] - _box, _c[0] + _box],
            "ydomain": [_c[1] - _box, _c[1] + _box],
            "before": [{"x": float(p[0]), "y": float(p[1])} for p in _before],
            "exact": [{"x": float(a), "y": float(b)} for a, b in zip(_ex, _ey)],
            "euler": [{"x": float(p[0]), "y": float(p[1])} for p in _euler],
            "miss": [{"x": float(_ex[-1]), "y": float(_ey[-1])}, {"x": float(_euler[-1, 0]), "y": float(_euler[-1, 1])}],
            "robot": robot_rows(*_p0, _l, "start"),
            "arrows": wheel_arrows(*_p0, _v_l, _v_r, _l),
            "centres": [{"x": _c[0], "y": _c[1], "text": "ICC"}],
        },
        width=430,
        height=430,
    )
    error_plot = ObservablePlot(
        """
        Plot.plot({
            width: width,
            height: height,
            x: { type: "log", domain: [0.04, 1.2], grid: true, tickFormat: "~g", label: "Euler step h [s]" },
            y: { type: "log", grid: true, tickFormat: "~g", label: "miss at the end [cm]" },
            marks: [
                Plot.line(law, { x: "h", y: "err", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.dot(grid, { x: "h", y: "err", fill: "#b45b1b", r: 3 }),
                Plot.dot(now, { x: "h", y: "err", stroke: "#b45b1b", strokeWidth: 2, r: 8 }),
            ],
        })
        """,
        variables={"law": _law, "grid": _grid, "now": [{"h": _h, "err": 100.0 * _miss}]},
        width=380,
        height=330,
    )
    _caption = mo.md(
        rf"""
        Left, dark gray: the exact arc about the ICC. Magenta: Euler with $n = {_n}$ steps of $h = t/n = {_h:.3f}$ s.
        Orange: the miss at the end, ${100 * _miss:.2f}$ cm. Dashed gray: the Euler path before your last drag.
        At $t = {_t:.1f}$ s the exact pose is $(x, y, \theta) = ({_ex[-1]:.4f}, {_ey[-1]:.4f}, {_eth[-1]:.4f})$.
        Right: the miss against the step $h$, on log axes. Orange dots: Euler runs. The ring marks your $h$.
        Gray line: the first-order law of the Observe paragraph below.
        """
    )
    s3 = {
        "chord": math.hypot(float(_ex[-1]) - _p0[0], float(_ey[-1]) - _p0[1]),
        "angle": abs(_rate) * _h / 2.0,
        "law": euler_error_law(_v_l, _v_r, _l, _t, _h),
        "miss": _miss,
        "half": euler_end_error(*_p0, _v_l, _v_r, _l, _t, _h / 2.0),
        "full_turn": 2.0 * math.pi / abs(_rate),
    }
    mo.vstack([steps, mo.hstack([path_plot, error_plot], justify="start", gap=1), _caption], gap=0.6)
    return (s3,)


@app.cell(hide_code=True)
def _(mo, s3):
    mo.md(rf"""
    **Analogy.** You walk along a curve, but you look at it only once per step.
    Each step goes straight in the old direction. So your whole route swings outward, away from the centre of the curve.

    **Do.** Predict first, then drag to check:

    1. Double $\Delta t$. Predict the new miss at the end first.
    2. Drag $t$ close to one full turn, $2\pi/|\omega| = {s3["full_turn"]:.1f}$ s. Does the miss grow or shrink?
    3. Find the ICC of $c_3$ in the plot. Which part of the robot sits there, and why?

    **Observe.** The exact chord from start to end has the length $|p(t) - p_0| = {s3["chord"]:.3f}$ m.
    Each Euler step points $|\omega| h/2 = {s3["angle"]:.3f}$ rad away from the exact chord of the same step.
    So the whole Euler path is the exact path, turned by this angle about the start.
    That turn moves the end by about ${s3["chord"]:.3f} \cdot {s3["angle"]:.3f}$ m, or ${100 * s3["law"]:.2f}$ cm.
    Euler misses by ${100 * s3["miss"]:.2f}$ cm. With half the step it misses by ${100 * s3["half"]:.2f}$ cm: first order in $h$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation 1: speed and turn rate from the two wheels": mo.md(r"""
            Let $s$ be the offset of an axle point from the middle, positive to the left.
            The heading is $\hat h = (\cos\theta, \sin\theta)$, and $\hat n = (-\sin\theta, \cos\theta)$ points left.
            The robot is rigid. The point at $s$ moves with the velocity of the middle plus $\omega\,\hat z \times s\,\hat n$:

            $$v\,\hat h + \omega\,\hat z \times s\,\hat n = (v - \omega s)\,\hat h.$$

            In a left turn the points on the left fall behind. The left wheel sits at $s = l/2$, the right wheel at $s = -l/2$:

            $$v_l = v - \omega\,\frac{l}{2}, \qquad v_r = v + \omega\,\frac{l}{2}.$$

            Add the two equations: $v = (v_l + v_r)/2$. Subtract them: $\omega = (v_r - v_l)/l$.
            The test `test_axle_points_move_at_v_minus_omega_s` drives the robot and differentiates each axle point numerically.
            """),
            "Derivation 2: the radius and the ICC": mo.md(r"""
            The ICC is the axle point that stands still: $v - \omega R = 0$, so $R = v/\omega$. Insert the two rates:

            $$R = \frac{(v_l + v_r)/2}{(v_r - v_l)/l} = \frac{l}{2}\,\frac{v_l + v_r}{v_r - v_l}.$$

            From the middle $(x, y)$, go the signed distance $R$ along $\hat n$: $\mathrm{ICC} = (x - R\sin\theta,\ y + R\cos\theta)$.
            Every point $p$ of the robot then has the velocity $\omega\,\hat z \times (p - \mathrm{ICC})$: a pure turn about the ICC.
            The test `test_icc_is_the_centre_of_the_driven_circle` integrates the motion and fits a circle through three of its points.
            """),
            "Derivation 3: the exact pose and the Euler error": mo.md(r"""
            Write a position as a complex number $z = x + iy$. Then $\dot z = v\,e^{i\theta}$ with $\theta(t) = \theta_0 + \omega t$.
            Integrate:

            $$z(t) - z_0 = \frac{v}{i\omega}\,e^{i\theta_0}\big(e^{i\omega t} - 1\big) = v t\,\frac{\sin(\omega t/2)}{\omega t/2}\,e^{i(\theta_0 + \omega t/2)}.$$

            The first form is a turn by $\omega t$ about the ICC. The second form is the chord of `drive`.
            It has the length $2R\sin(\omega t/2)$ and the direction $\theta_0 + \omega t/2$.
            It never divides by $v_r - v_l$, so it stays exact near a straight line.

            Euler takes $n$ steps of length $h = t/n$ along $\theta_k = \theta_0 + k\omega h$. Sum the geometric series:

            $$z_n - z_0 = v h\,e^{i\theta_0}\,\frac{e^{i\omega t} - 1}{e^{i\omega h} - 1} = \frac{\omega h/2}{\sin(\omega h/2)}\,e^{-i\omega h/2}\,\big(z(t) - z_0\big).$$

            So each Euler point is the exact point at the same time, turned by $-\omega h/2$ about the start.
            The stretch $(\omega h/2)/\sin(\omega h/2)$ is about $1 + (\omega h)^2/24$.
            The end error is the chord times $|\omega| h/2$, to first order in $h$.
            Tests: `test_drive_matches_the_integrals`, `test_euler_polygon_is_the_exact_path_turned_about_the_start`.
            Also `test_euler_error_follows_the_first_order_law` and `test_chord_form_stays_exact_near_a_straight_line`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _l, _v_l, _v_r = 0.4, -0.1, 0.3
    _v, _w = body_rates(_v_l, _v_r, _l)
    _R = turn_radius(_v_l, _v_r, _l)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A robot has $l = {_l:.1f}$ m, $v_l = {_v_l:.1f}$ m/s and $v_r = {_v_r:.1f}$ m/s.
            Explain to a friend where its ICC lies: outside the wheels, or between them? How fast does the robot turn?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The speed changes linearly across the axle: ${_v_l:.1f}$ m/s at the left wheel, ${_v_r:.1f}$ m/s at the right wheel.
                    The two signs differ, so the speed crosses zero between the wheels.
                    It does so $R = {_R:.2f}$ m to the left of the middle: there lies the ICC.
                    The robot turns at $\omega = {_w:.1f}$ rad/s, once around in ${2 * math.pi / _w:.1f}$ s, and its middle moves at $v = {_v:.1f}$ m/s.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the first two derivations.
            Then read deck `03-locomotion` pages 4 to 6 of the Freiburg course (private copy), or Thrun et al., section 5.3.
            Then solve Ex 2a of sheet 02 in `mobile_robotics/sheet02_locomotion/exercise.py`.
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
