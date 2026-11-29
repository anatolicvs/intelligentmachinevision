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
def wrap_angle(a):
    """Map angles (a number or an array) to [-pi, pi)."""
    return (np.asarray(a, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


@app.function
def odometry_to_motion(before, after):
    """The move between two odometry poses as (delta_rot1, delta_trans, delta_rot2).

    Thrun, Burgard and Fox (2005), table 5.6, lines 2-4; Freiburg deck 06-motion-models p11.
    Both turns wrap to [-pi, pi). A pure turn (delta_trans = 0) has no drive direction:
    then delta_rot1 = 0, as in fundamentals/mcl/motion.py.
    """
    x0, y0, th0 = (float(v) for v in before)
    x1, y1, th1 = (float(v) for v in after)
    trans = math.hypot(x1 - x0, y1 - y0)
    rot1 = float(wrap_angle(math.atan2(y1 - y0, x1 - x0) - th0)) if trans > 1e-12 else 0.0
    rot2 = float(wrap_angle(th1 - th0 - rot1))
    return rot1, trans, rot2


@app.function
def replay(pose, rot1, trans, rot2):
    """Turn, drive, turn from pose = (x, y, theta) (deck p24, lines 5-7). Arrays broadcast.

    Returns (x', y', theta') with theta' wrapped to [-pi, pi).
    """
    x, y, theta = pose
    heading = np.asarray(theta, dtype=float) + rot1
    return x + trans * np.cos(heading), y + trans * np.sin(heading), wrap_angle(heading + rot2)


@app.function
def noise_std(motion, alpha):
    """Standard deviations (sigma_rot1, sigma_trans, sigma_rot2) of the three errors (deck p13 and p15).

    motion = (delta_rot1, delta_trans, delta_rot2) and alpha = (alpha1, alpha2, alpha3, alpha4).
    """
    r1, t, r2 = (abs(float(v)) for v in motion)
    a1, a2, a3, a4 = (float(v) for v in alpha)
    return a1 * r1 + a2 * t, a3 * t + a4 * (r1 + r2), a1 * r2 + a2 * t


@app.function
def sample_noisy_motion(motion, alpha, n, seed):
    """n draws of each noisy number: delta_hat = delta + eps(sigma), with eps(b) ~ N(0, b^2). Seeded."""
    z = np.random.default_rng(seed).standard_normal((3, n))
    return tuple(float(m) + s * row for m, s, row in zip(motion, noise_std(motion, alpha), z))


@app.function
def sample_motion_model(pose, motion, alpha, n, seed):
    """sample_motion_model_odometry: n new poses (x', y', theta') (deck p24; Thrun et al. 2005, table 5.6)."""
    return replay(pose, *sample_noisy_motion(motion, alpha, n, seed))


@app.function
def cloud_mean(pose, motion, alpha):
    """Exact mean of (x', y'). Ours: for a ~ N(m, s^2), E cos a = cos(m) exp(-s^2/2) and E sin a = sin(m) exp(-s^2/2)."""
    s1 = noise_std(motion, alpha)[0]
    m = float(pose[2]) + float(motion[0])
    reach = float(motion[1]) * math.exp(-0.5 * s1 * s1)
    return float(pose[0]) + reach * math.cos(m), float(pose[1]) + reach * math.sin(m)


@app.function
def path_frame_std(trans, sigma_rot1, sigma_trans):
    """Exact standard deviations (along, across) of the end point around the mean heading. Ours.

    The end point is t (cos b, sin b), with b ~ N(0, sigma_rot1^2) and t ~ N(trans, sigma_trans^2) independent.
    Var across = E[t^2] E[sin^2 b]. Var along = E[t^2] E[cos^2 b] - (trans E[cos b])^2. The covariance is 0.
    The same moments as banana_moments in mobile_robotics/sheet04_sampling_motion/helpers.py.
    """
    e1, e2 = math.exp(-0.5 * sigma_rot1**2), math.exp(-2.0 * sigma_rot1**2)
    t2 = trans**2 + sigma_trans**2
    var_along = t2 * 0.5 * (1.0 + e2) - (trans * e1) ** 2
    var_across = t2 * 0.5 * (1.0 - e2)
    return math.sqrt(max(var_along, 0.0)), math.sqrt(max(var_across, 0.0))


@app.function
def mean_standard_error(trans, sigma_rot1, sigma_trans, n):
    """Upper bound on the standard error of each coordinate of the mean of n sampled poses.

    Each coordinate has a variance between Var along and Var across, so its spread is at most the larger one.
    """
    return max(path_frame_std(trans, sigma_rot1, sigma_trans)) / math.sqrt(n)


@app.function
def spread_growth_on_double_drive(rot1, trans, alpha1, alpha2):
    """Factor by which the spread across the path grows when the drive doubles. Turn noise only.

    Returns None when there is no spread to compare (alpha1 = alpha2 = 0).
    """
    def across(t):
        return path_frame_std(t, noise_std((rot1, t, 0.0), (alpha1, alpha2, 0.0, 0.0))[0], 0.0)[1]

    now = across(trans)
    return None if now == 0.0 else across(2.0 * trans) / now


@app.function
def straight_drive_std(distance, steps, alpha3):
    """Spread of the end point after `steps` equal straight drives, with drive noise only. Ours.

    Each step has sigma = alpha3 * distance / steps. Independent errors add their variances.
    """
    return alpha3 * distance / math.sqrt(steps)


@app.function
def sheet04_ex2c():
    """Inputs of sheet 04 Ex 2c, in the order of the motion (mobile_robotics/sheet04_sampling_motion/solution.py)."""
    return {"start": (2.0, 4.0, 0.0), "motion": (math.pi / 2, 1.0, 0.0), "alpha": (0.1, 0.1, 0.01, 0.01)}


@app.function
def arc_points(center, radius, start_angle, sweep, n=40):
    """Points of a circular arc, for the plots."""
    return [{"x": float(center[0] + radius * math.cos(a)), "y": float(center[1] + radius * math.sin(a))}
            for a in start_angle + np.linspace(0.0, sweep, n)]


@app.function
def ellipse_points(center, heading, half_along, half_across, n=73):
    """Points of an ellipse whose axes run along and across `heading`, for the plots."""
    c, s = math.cos(heading), math.sin(heading)
    out = []
    for t in np.linspace(0.0, 2.0 * math.pi, n):
        a, b = half_along * math.cos(t), half_across * math.sin(t)
        out.append({"x": float(center[0] + c * a - s * b), "y": float(center[1] + s * a + c * b)})
    return out


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Which three numbers does the odometry model take from two odometry poses?",
         "The first turn delta_rot1 = atan2(y' - y, x' - x) - theta, the drive delta_trans (the distance), "
         "and the second turn delta_rot2 = theta' - theta - delta_rot1."),
        ("Write the noisy first turn of the odometry model. What is b in eps(b)?",
         "delta_rot1_hat = delta_rot1 + eps(alpha1 |delta_rot1| + alpha2 delta_trans). "
         "In the Freiburg deck, b is a standard deviation. Thrun's table 5.6 puts a variance there."),
        ("Why does the sample cloud bend into a banana?",
         "Turn noise swings the end point along a circle around the start. Drive noise slides it along the path."),
        ("Where does the mean of the cloud lie?",
         "Inside the circle: delta_trans * exp(-sigma_rot1^2 / 2) from the start, short of the noise-free end point."),
        ("The odometry reports a short move backwards. What does the model make of it?",
         "Two turns near pi around a forward drive. The turn noise alpha1 |delta_rot1| becomes large."),
        ("Does one 2 m drive give the same spread as two 1 m drives?",
         "No. With drive noise alone, one step gives sigma = 2 alpha3 and two steps give sqrt(2) alpha3. "
         "Tune the alphas for the odometry rate."),
    ]


@app.function
def test_decomposition_matches_known_moves():
    # Sheet 04 Ex 2c: from (2, 4, 0), the noise-free move (pi/2, 1, 0) ends at (2, 5, pi/2).
    r1, t, r2 = odometry_to_motion((2.0, 4.0, 0.0), (2.0, 5.0, math.pi / 2))
    assert abs(r1 - math.pi / 2) < 1e-12 and abs(t - 1.0) < 1e-12 and abs(r2) < 1e-12
    # A move backwards: a turn of pi, a forward drive, a second turn of pi.
    r1, t, r2 = odometry_to_motion((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0))
    assert abs(abs(r1) - math.pi) < 1e-12 and abs(t - 1.0) < 1e-12 and abs(abs(r2) - math.pi) < 1e-12
    # A pure turn has no drive direction: the whole turn goes into delta_rot2.
    r1, t, r2 = odometry_to_motion((1.0, 1.0, 0.3), (1.0, 1.0, 1.0))
    assert r1 == 0.0 and t == 0.0 and abs(r2 - 0.7) < 1e-12


@app.function
def test_replay_inverts_the_decomposition():
    # Brute force over 1,000 random pose pairs: decompose, replay, and land on the second pose.
    rng = np.random.default_rng(1)
    for _ in range(1000):
        before = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-math.pi, math.pi))
        after = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-math.pi, math.pi))
        x, y, th = replay(before, *odometry_to_motion(before, after))
        assert abs(x - after[0]) < 1e-9 and abs(y - after[1]) < 1e-9
        assert abs(float(wrap_angle(th - after[2]))) < 1e-9


@app.function
def test_noise_grows_linearly_with_the_move():
    # Sheet 04 Ex 2c by hand from deck p13: (0.1 pi/2 + 0.1, 0.01 + 0.01 pi/2, 0.1).
    s1, st, s2 = noise_std(sheet04_ex2c()["motion"], sheet04_ex2c()["alpha"])
    assert abs(s1 - (0.1 * math.pi / 2 + 0.1)) < 1e-12 and abs(st - (0.01 + 0.01 * math.pi / 2)) < 1e-12
    assert abs(s2 - 0.1) < 1e-12
    # A move k times as large has k times the standard deviation; no move has no noise.
    motion, alpha = (-0.9, 1.3, 0.4), (0.2, 0.15, 0.1, 0.05)
    for k in (0.5, 2.0, 7.0):
        scaled = noise_std(tuple(k * v for v in motion), alpha)
        assert all(abs(a - k * b) < 1e-12 for a, b in zip(scaled, noise_std(motion, alpha)))
    assert noise_std((0.0, 0.0, 0.0), alpha) == (0.0, 0.0, 0.0)


@app.function
def test_sampled_noise_has_the_model_spread():
    # Monte Carlo, 400,000 draws. The mean tolerance is 6 standard errors, the spread tolerance 1 % (9 standard
    # errors). A correct sampler fails with a probability below 1e-8.
    motion, alpha, n = (0.7, 1.5, -0.4), (0.1, 0.2, 0.05, 0.03), 400_000
    for draws, mean, sigma in zip(sample_noisy_motion(motion, alpha, n, seed=5), motion, noise_std(motion, alpha)):
        assert abs(np.mean(draws) - mean) < 6.0 * sigma / math.sqrt(n)
        assert abs(np.std(draws) / sigma - 1.0) < 0.01


@app.function
def test_cloud_formulas_match_grid_integrals():
    # Independent: integrate cos, sin, cos^2 and sin^2 against the Gaussian heading on a fine grid.
    pose, motion, alpha = (1.0, -2.0, 0.4), (0.8, 1.7, -0.5), (0.25, 0.15, 0.1, 0.05)
    s1, st, _ = noise_std(motion, alpha)
    m = pose[2] + motion[0]
    a = np.linspace(m - 12.0 * s1, m + 12.0 * s1, 200_001)
    w = np.exp(-0.5 * ((a - m) / s1) ** 2) / (s1 * math.sqrt(2.0 * math.pi))
    mx, my = cloud_mean(pose, motion, alpha)
    assert abs(mx - (pose[0] + motion[1] * np.trapezoid(np.cos(a) * w, a))) < 1e-9
    assert abs(my - (pose[1] + motion[1] * np.trapezoid(np.sin(a) * w, a))) < 1e-9
    b, t2 = a - m, motion[1] ** 2 + st**2
    along, across = path_frame_std(motion[1], s1, st)
    var_along = t2 * np.trapezoid(np.cos(b) ** 2 * w, a) - (motion[1] * np.trapezoid(np.cos(b) * w, a)) ** 2
    assert abs(along**2 - var_along) < 1e-9
    assert abs(across**2 - t2 * np.trapezoid(np.sin(b) ** 2 * w, a)) < 1e-9


@app.function
def test_cloud_matches_monte_carlo():
    # Monte Carlo of the full sampler, 400,000 poses each. Means: 6 standard errors. Spreads: 2 %, at least
    # 8 standard errors even for the skewed spread along the path. False failure: below 1e-8.
    n = 400_000
    cases = [(sheet04_ex2c()["start"], sheet04_ex2c()["motion"], sheet04_ex2c()["alpha"]),
             ((-1.0, 0.5, 2.0), (-0.6, 2.5, 1.1), (0.3, 0.2, 0.1, 0.05))]
    for k, (pose, motion, alpha) in enumerate(cases):
        x, y, _ = sample_motion_model(pose, motion, alpha, n, seed=20 + k)
        mx, my = cloud_mean(pose, motion, alpha)
        s1, st, _ = noise_std(motion, alpha)
        along, across = path_frame_std(motion[1], s1, st)
        se = mean_standard_error(motion[1], s1, st, n)
        assert max(np.std(x), np.std(y)) / math.sqrt(n) < 1.02 * se
        assert abs(np.mean(x) - mx) < 6.0 * se and abs(np.mean(y) - my) < 6.0 * se
        m = pose[2] + motion[0]
        dx, dy = x - pose[0], y - pose[1]
        assert abs(np.std(dx * math.cos(m) + dy * math.sin(m)) / along - 1.0) < 0.02
        assert abs(np.std(-dx * math.sin(m) + dy * math.cos(m)) / across - 1.0) < 0.02


@app.function
def test_across_spread_is_lever_times_turn_noise():
    # Small turn noise: across = trans * sigma * (1 - sigma^2 / 2 + ...), so the ratio is within sigma^2 of 1.
    for trans, sigma in [(1.0, 1e-3), (2.5, 1e-2), (0.7, 0.1)]:
        assert abs(path_frame_std(trans, sigma, 0.0)[1] / (trans * sigma) - 1.0) < sigma**2
    # Doubling the drive: exactly 2 without alpha2; close to 4 without alpha1 and with small noise.
    assert abs(spread_growth_on_double_drive(0.8, 1.0, 0.2, 0.0) - 2.0) < 1e-12
    assert abs(spread_growth_on_double_drive(0.0, 0.5, 0.0, 0.002) - 4.0) < 1e-3
    assert spread_growth_on_double_drive(0.5, 1.0, 0.0, 0.0) is None


@app.function
def test_more_steps_give_less_spread():
    # Monte Carlo of k straight steps, drive noise only, 200,000 runs: 2 % is 12 standard errors of a spread.
    # A correct model fails with a probability below 1e-9.
    distance, alpha3, n = 2.0, 0.1, 200_000
    for k in (1, 2, 4):
        pose = (np.zeros(n), np.zeros(n), np.zeros(n))
        for step in range(k):
            pose = sample_motion_model(pose, (0.0, distance / k, 0.0), (0.0, 0.0, alpha3, 0.0), n, seed=40 + step)
        assert abs(np.std(pose[0]) / straight_drive_std(distance, k, alpha3) - 1.0) < 0.02


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    return DATA, ObservablePlot, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The odometry motion model and its sample cloud

    A robot counts wheel turns to know how far it moved. Wheels slip, so this odometry drifts away from the truth.
    The odometry motion model turns one odometry reading into a cloud of possible poses.
    A particle filter moves each of its particles with this model at every step.

    | Where this idea lives in the repository | File |
    |---|---|
    | Sheet 04 lesson: samplers and the odometry model | [`mobile_robotics/sheet04_sampling_motion/`](../../mobile_robotics/sheet04_sampling_motion/) |
    | Sheet 04 Ex 2: the sampler in the reference solution | [`mobile_robotics/sheet04_sampling_motion/solution.py`](../../mobile_robotics/sheet04_sampling_motion/solution.py) |
    | Exact moments of the cloud: `banana_moments` | [`mobile_robotics/sheet04_sampling_motion/helpers.py`](../../mobile_robotics/sheet04_sampling_motion/helpers.py) |
    | Odometry model of the MCL lesson | [`fundamentals/mcl/motion.py`](../../fundamentals/mcl/motion.py) |

    Notation: a bar marks an odometry reading, and a hat marks a noisy draw. Angles are in radians, lengths in meters.
    This notebook orders the odometry as $(\delta_{rot1}, \delta_{trans}, \delta_{rot2})$, the order of the motion.
    Sheet 04 writes $(\delta_{rot1}, \delta_{rot2}, \delta_{trans})$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One move, three numbers: turn, drive, turn

    The wheel encoders report an odometry pose $(\bar x, \bar y, \bar\theta)$ before the move and $(\bar x', \bar y', \bar\theta')$ after it.
    The odometry frame drifts, so only the relative move carries information.
    The model describes that move as a first turn, a straight drive and a second turn:

    $$\delta_{rot1} = \operatorname{atan2}(\bar y' - \bar y,\ \bar x' - \bar x) - \bar\theta, \qquad
      \delta_{trans} = \sqrt{(\bar x' - \bar x)^2 + (\bar y' - \bar y)^2}, \qquad
      \delta_{rot2} = \bar\theta' - \bar\theta - \delta_{rot1}.$$

    The code wraps both turns to $[-\pi, \pi)$. A pure turn has $\delta_{trans} = 0$ and no drive direction, so the code sets $\delta_{rot1} = 0$.
    The filter then replays the three numbers from its own pose $(x, y, \theta)$:

    $$x' = x + \delta_{trans}\cos(\theta + \delta_{rot1}), \qquad y' = y + \delta_{trans}\sin(\theta + \delta_{rot1}), \qquad
      \theta' = \theta + \delta_{rot1} + \delta_{rot2}.$$

    Sources: Thrun, Burgard and Fox, *Probabilistic Robotics* (2005), section 5.4 and table 5.6.
    Freiburg deck `06-motion-models`, pages 11 and 24 (private copy), shows the same model.
    The widget puts the odometry start at $\bar x = \bar y = 0$. Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    odometry = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\delta_{rot1} &= \operatorname{atan2}(\note{py}{\tangle{ye}},\ \note{px}{\tangle{xe}}) - \tangle{th0} \\"
                r"\delta_{trans} &= \sqrt{(\tangle{xe})^2 + (\tangle{ye})^2} \\"
                r"\delta_{rot2} &= \note{h1}{\tangle{th1}} - \note{h0}{\tangle{th0}} - \delta_{rot1}"
                r"\end{aligned}"
            ),
            parameters={
                "xe": {"value": 1.0, "min_value": -2.5, "max_value": 2.5, "step": 0.05, "digits": 2, "color": DATA},
                "ye": {"value": 1.5, "min_value": -2.5, "max_value": 2.5, "step": 0.05, "digits": 2, "color": DATA},
                "th0": {"value": 0.3, "min_value": -3.1, "max_value": 3.1, "step": 0.05, "digits": 2, "color": DATA},
                "th1": {"value": 1.6, "min_value": -3.1, "max_value": 3.1, "step": 0.05, "digits": 2, "color": DATA},
            },
            notes={
                "py": r"$\bar y'$: odometry y after the move",
                "px": r"$\bar x'$: odometry x after the move",
                "h1": r"$\bar\theta'$: heading after the move",
                "h0": r"$\bar\theta$: heading before the move",
            },
            theme="light",
        )
    )
    return (odometry,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, odometry):
    def _num(value, digits=2):
        return f"{round(float(value), digits) + 0.0:.{digits}f}"

    _v, _v0 = odometry.values, odometry.committed_values
    move = odometry_to_motion((0.0, 0.0, _v["th0"]), (_v["xe"], _v["ye"], _v["th1"]))
    _rot1, _trans, _rot2 = move
    _end = replay((0.0, 0.0, _v["th0"]), *move)
    _drive = _v["th0"] + _rot1
    _side = 0.38 if _rot1 >= 0 else -0.38  # put the drive label on the side away from the first arc
    _labels = [
        {"x": 1.1 * math.cos(_v["th0"] + 0.5 * _rot1), "y": 1.1 * math.sin(_v["th0"] + 0.5 * _rot1), "text": "δrot1"},
        {"x": 0.5 * _v["xe"] - _side * math.sin(_drive), "y": 0.5 * _v["ye"] + _side * math.cos(_drive), "text": "δtrans"},
        {"x": _v["xe"] + 1.1 * math.cos(_drive + 0.5 * _rot2), "y": _v["ye"] + 1.1 * math.sin(_drive + 0.5 * _rot2),
         "text": "δrot2"},
    ]
    _before = [
        {"x": 0.0, "y": 0.0, "seg": "path"},
        {"x": _v0["xe"], "y": _v0["ye"], "seg": "path"},
        {"x": _v0["xe"], "y": _v0["ye"], "seg": "head"},
        {"x": _v0["xe"] + 0.7 * math.cos(_v0["th1"]), "y": _v0["ye"] + 0.7 * math.sin(_v0["th1"]), "seg": "head"},
    ]
    _path_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginRight: 16, marginTop: 30, marginBottom: 40,
            x: { domain: [-3, 3], grid: true, label: "x (m)" },
            y: { domain: [-3, 3], grid: true, label: "y (m)" },
            marks: [
                Plot.line(before, { x: "x", y: "y", z: "seg", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4" }),
                Plot.line(arc1, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2 }),
                Plot.line(arc2, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2 }),
                Plot.line(path, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 3 }),
                Plot.arrow(start, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#444444", strokeWidth: 2.5 }),
                Plot.arrow(finish, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#147a68", strokeWidth: 2.5 }),
                Plot.dot(path.slice(0, 1), { x: "x", y: "y", fill: "#444444", r: 4 }),
                Plot.dot(path.slice(1), { x: "x", y: "y", fill: "#147a68", r: 4 }),
                Plot.text(labels, { x: "x", y: "y", text: "text", fill: "#147a68", fontSize: 13, fontWeight: "bold",
                                    stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={
            "before": _before,
            "arc1": arc_points((0.0, 0.0), 0.6, _v["th0"], _rot1),
            "arc2": arc_points((_v["xe"], _v["ye"]), 0.6, _drive, _rot2),
            "path": [{"x": 0.0, "y": 0.0}, {"x": _v["xe"], "y": _v["ye"]}],
            "start": [{"x1": 0.0, "y1": 0.0, "x2": 0.7 * math.cos(_v["th0"]), "y2": 0.7 * math.sin(_v["th0"])}],
            "finish": [{"x1": _v["xe"], "y1": _v["ye"],
                        "x2": _v["xe"] + 0.7 * math.cos(_v["th1"]), "y2": _v["ye"] + 0.7 * math.sin(_v["th1"])}],
            "labels": _labels,
        },
        width=400,
        height=410,
    )
    # mo.md renders with display: contents, so a vstack keeps its paragraphs in one column next to the plot.
    _numbers = mo.vstack(
        [
            mo.md(
                rf"""
                | Part of the move | Value |
                |---|---|
                | first turn $\delta_{{rot1}}$ | {_num(_rot1, 3)} rad = {_num(math.degrees(_rot1), 1)}° |
                | drive $\delta_{{trans}}$ | {_num(_trans, 3)} m |
                | second turn $\delta_{{rot2}}$ | {_num(_rot2, 3)} rad = {_num(math.degrees(_rot2), 1)}° |
                """
            ),
            mo.md(
                rf"The replay from $(0, 0, \bar\theta)$ ends at $({_num(_end[0])}, {_num(_end[1])}, {_num(_end[2])})$. "
                "That is the odometry pose after the move."
            ),
            mo.md(
                "Gray arrow: the heading before the move. Teal: the two turns, the drive and the heading after it. "
                "Dashed gray: the move before your last drag."
            ),
        ],
        gap=0.8,
    )
    mo.vstack([odometry, mo.hstack([_path_plot, _numbers], justify="start", align="center", gap=2)], gap=0.6)
    return (move,)


@app.cell(hide_code=True)
def _(mo, move, odometry):
    _v = odometry.values
    _turns = float(wrap_angle(move[0] + move[2]))
    _change = float(wrap_angle(_v["th1"] - _v["th0"]))
    mo.md(rf"""
    **Analogy.** You guide a friend across a room: turn towards the door, walk to it, then turn to face the hall.
    Any trip between two spots on a floor needs only these three numbers.

    **Do.** Predict first, then drag to check:

    1. Set $\bar\theta$ to 0 and $\bar y'$ to 0, with $\bar x' > 0$. What are the two turns?
    2. Drag $\bar x'$ below 0 for a move backwards. Predict $\delta_{{rot1}}$ first.
    3. Change only $\bar\theta'$. Which of the three numbers change?

    **Observe.** The two turns add up to ${_turns:.3f}$ rad, and the heading change $\bar\theta' - \bar\theta$ is ${_change:.3f}$ rad.
    Both values wrap to $[-\pi, \pi)$, and they always agree. Now $|\delta_{{rot1}}| = {abs(move[0]):.3f}$ rad.
    A move backwards needs two turns near $\pi$, because the model only drives forward.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Noise grows with the size of the move

    Wheels slip, so the true move differs from the odometry reading.
    The model adds a random error with mean zero to each of the three numbers.
    The standard deviation of each error grows linearly with the move:

    $$\begin{aligned}
    \hat\delta_{rot1} &= \delta_{rot1} + \varepsilon(\alpha_1|\delta_{rot1}| + \alpha_2\,\delta_{trans}) \\
    \hat\delta_{trans} &= \delta_{trans} + \varepsilon(\alpha_3\,\delta_{trans} + \alpha_4(|\delta_{rot1}| + |\delta_{rot2}|)) \\
    \hat\delta_{rot2} &= \delta_{rot2} + \varepsilon(\alpha_1|\delta_{rot2}| + \alpha_2\,\delta_{trans})
    \end{aligned}$$

    Here $\varepsilon(b)$ draws one sample of $\mathcal N(0, b^2)$, so $b$ is a standard deviation.
    Source: Freiburg deck `06-motion-models`, pages 13 and 15 (private copy).
    The factor $\alpha_1$ adds turn noise for each radian turned. The factor $\alpha_2$ adds turn noise for each meter driven.
    The factor $\alpha_3$ adds drive noise for each meter driven, and $\alpha_4$ for each radian turned.
    The widget holds the first line. With turn noise alone, all end points lie on a circle of radius $\delta_{trans}$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    turn_noise = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\hat\delta_{rot1} = \note{r}{\tangle{r1}} + \varepsilon(\note{a}{\tangle{a1}} \cdot |\tangle{r1}|"
                r" + \note{b}{\tangle{a2}} \cdot \note{t}{\tangle{tr}})"
            ),
            parameters={
                "r1": {"value": 1.57, "min_value": -3.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": DATA},
                "a1": {"value": 0.1, "min_value": 0.0, "max_value": 0.5, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "a2": {"value": 0.1, "min_value": 0.0, "max_value": 0.5, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "tr": {"value": 1.0, "min_value": 0.05, "max_value": 2.0, "step": 0.05, "digits": 2, "color": DATA},
            },
            notes={
                "r": {"text": r"odometry turn $\delta_{rot1}$", "side": "top"},
                "a": {"text": "turn noise per radian turned", "side": "bottom"},
                "b": {"text": "turn noise per meter driven", "side": "top"},
                "t": {"text": r"odometry drive $\delta_{trans}$", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (turn_noise,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, turn_noise):
    _v, _v0 = turn_noise.values, turn_noise.committed_values
    _n, _shown = 2000, 200
    _motion, _alpha = (_v["r1"], _v["tr"], 0.0), (_v["a1"], _v["a2"], 0.0, 0.0)
    sigma_turn = noise_std(_motion, _alpha)[0]
    _sigma0 = noise_std((_v0["r1"], _v0["tr"], 0.0), (_v0["a1"], _v0["a2"], 0.0, 0.0))[0]
    _rot1_hat = sample_noisy_motion(_motion, _alpha, _n, seed=4)[0]
    across_turn = path_frame_std(_v["tr"], sigma_turn, 0.0)[1]
    _reach, _reach0 = 1.12 * _v["tr"], 1.12 * _v0["tr"]
    _tips = [{"x1": 0.0, "y1": 0.0, "x": _v["tr"] * math.cos(a), "y": _v["tr"] * math.sin(a)} for a in _rot1_hat[:_shown]]
    _edges = [{"x1": 0.0, "y1": 0.0, "x": _reach * math.cos(_v["r1"] + k * sigma_turn), "y": _reach * math.sin(_v["r1"] + k * sigma_turn)}
              for k in (-2.0, 2.0)]
    _edges0 = [{"x1": 0.0, "y1": 0.0, "x": _reach0 * math.cos(_v0["r1"] + k * _sigma0), "y": _reach0 * math.sin(_v0["r1"] + k * _sigma0)}
               for k in (-2.0, 2.0)]
    _fan_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginRight: 16, marginTop: 30, marginBottom: 40,
            x: { domain: [-2.3, 2.3], grid: true, label: "x (m)" },
            y: { domain: [-2.3, 2.3], grid: true, label: "y (m)" },
            marks: [
                Plot.line(circle, { x: "x", y: "y", stroke: "#cccccc", strokeWidth: 1 }),
                Plot.link(edges0, { x1: "x1", y1: "y1", x2: "x", y2: "y", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4" }),
                Plot.link(tips, { x1: "x1", y1: "y1", x2: "x", y2: "y", stroke: "#246bce", strokeOpacity: 0.12 }),
                Plot.dot(tips, { x: "x", y: "y", fill: "#246bce", r: 2.2, fillOpacity: 0.6 }),
                Plot.link(edges, { x1: "x1", y1: "y1", x2: "x", y2: "y", stroke: "#b45b1b", strokeWidth: 2, strokeDasharray: "7,4" }),
                Plot.line(arc, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2 }),
                Plot.link(odo, { x1: "x1", y1: "y1", x2: "x", y2: "y", stroke: "#147a68", strokeWidth: 3 }),
                Plot.dot(odo, { x: "x", y: "y", fill: "#147a68", r: 5 }),
                Plot.arrow([{x1: 0, y1: 0, x2: 0.8, y2: 0}], { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#444444", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={
            "circle": arc_points((0.0, 0.0), _v["tr"], 0.0, 2.0 * math.pi, 121),
            "edges0": _edges0,
            "tips": _tips,
            "edges": _edges,
            "arc": arc_points((0.0, 0.0), 0.5, 0.0, _v["r1"]),
            "odo": [{"x1": 0.0, "y1": 0.0, "x": _v["tr"] * math.cos(_v["r1"]), "y": _v["tr"] * math.sin(_v["r1"])}],
        },
        width=400,
        height=410,
    )
    _numbers = mo.vstack(
        [
            mo.md(
                rf"$\sigma_{{rot1}} = {_v['a1']:.2f} \cdot {abs(_v['r1']):.2f} + {_v['a2']:.2f} \cdot {_v['tr']:.2f}"
                rf" = {sigma_turn:.3f}$ rad, or {math.degrees(sigma_turn):.1f}°."
            ),
            mo.md(rf"The {_n:,} draws of $\hat\delta_{{rot1}}$ have a standard deviation of {float(np.std(_rot1_hat)):.3f} rad."),
            mo.md(rf"Across the path, the end points spread {across_turn:.3f} m (one standard deviation)."),
            mo.md(
                rf"Gray arrow: the start heading. Teal: the odometry turn and drive. Blue: {_shown} of the noisy moves. "
                r"Orange dashes: $\delta_{rot1} \pm 2\sigma_{rot1}$. Gray dashes: the same before your last drag. "
                r"Light gray circle: radius $\delta_{trans}$."
            ),
        ],
        gap=0.8,
    )
    mo.vstack([turn_noise, mo.hstack([_fan_plot, _numbers], justify="start", align="center", gap=2)], gap=0.6)
    return across_turn, sigma_turn


@app.cell(hide_code=True)
def _(across_turn, mo, sigma_turn, turn_noise):
    _v = turn_noise.values
    _growth = spread_growth_on_double_drive(_v["r1"], _v["tr"], _v["a1"], _v["a2"])
    if _growth is None:
        _double = "With both factors at 0, the odometry is exact and the fan shrinks to one line."
    else:
        _double = (f"At twice the distance, this spread grows by a factor of {_growth:.2f}. "
                   r"The longer lever alone doubles it. The $\alpha_2$ term adds the rest.")
    mo.md(rf"""
    **Analogy.** You point a laser at a wall. A small shake of your hand moves the dot more on a far wall.
    The shake is the turn error, and the distance to the wall is the drive.

    **Do.** Predict first, then drag to check:

    1. Set $\alpha_1$ and $\alpha_2$ to 0. What does the fan look like?
    2. Double $\delta_{{trans}}$. By what factor does the spread across the path grow?
    3. Set $\delta_{{rot1}}$ to 0 for a straight drive. Does the heading still get noise?

    **Observe.** Now $\sigma_{{rot1}} = {sigma_turn:.3f}$ rad, and the end points spread {across_turn:.3f} m across the path.
    {_double}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _s = sheet04_ex2c()
    _alpha_text = ", ".join(f"{a:g}" for a in _s["alpha"])
    mo.vstack(
        [
            mo.md(r"""
            ## 3. The sample cloud bends into a banana

            A particle filter moves each particle with its own noisy draw of the three numbers.
            Each draw is one call of `sample_motion_model_odometry`: Thrun's table 5.6, and deck page 24.
            Turn noise swings the end point along a circle around the start. Drive noise slides it along the path.
            Together they bend the cloud into a banana (deck page 17).
            The mean of the cloud lies inside the circle, short of the noise-free end point:

            $$\mathbb E[x'] = x + \delta_{trans}\cos(\theta + \delta_{rot1})\,e^{-\sigma_{rot1}^2/2}, \qquad
              \mathbb E[y'] = y + \delta_{trans}\sin(\theta + \delta_{rot1})\,e^{-\sigma_{rot1}^2/2}.$$
            """),
            mo.md(
                rf"""
                The widget runs sheet 04 Ex 2c. The start is $({_s["start"][0]:g}, {_s["start"][1]:g}, {_s["start"][2]:g})$,
                and the odometry is $(\delta_{{rot1}}, \delta_{{trans}}, \delta_{{rot2}}) = ({_s["motion"][0]:.3f}, {_s["motion"][1]:g}, {_s["motion"][2]:g})$.
                The sheet asks for $\alpha = ({_alpha_text})$.
                """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    _a = sheet04_ex2c()["alpha"]
    _spec = {"min_value": 0.0, "max_value": 0.5, "step": 0.01, "digits": 2, "color": UNCERTAINTY}
    cloud_noise = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\sigma_{rot1} &= \note{a}{\tangle{a1}} \cdot |\delta_{rot1}| + \note{b}{\tangle{a2}} \cdot \delta_{trans} \\"
                r"\sigma_{rot2} &= \tangle{a1} \cdot |\delta_{rot2}| + \tangle{a2} \cdot \delta_{trans} \\"
                r"\sigma_{trans} &= \note{c}{\tangle{a3}} \cdot \delta_{trans}"
                r" + \note{d}{\tangle{a4}} \cdot (|\delta_{rot1}| + |\delta_{rot2}|)"
                r"\end{aligned}"
            ),
            parameters={
                "a1": {"value": _a[0], **_spec},
                "a2": {"value": _a[1], **_spec},
                "a3": {"value": _a[2], **_spec},
                "a4": {"value": _a[3], **_spec},
            },
            notes={
                "a": "turn noise per radian turned",
                "b": "turn noise per meter driven",
                "c": "drive noise per meter driven",
                "d": "drive noise per radian turned",
            },
            theme="light",
        )
    )
    return (cloud_noise,)


@app.cell(hide_code=True)
def _(ObservablePlot, cloud_noise, mo):
    _s = sheet04_ex2c()
    _n = 2000
    _v, _v0 = cloud_noise.values, cloud_noise.committed_values
    _alpha = (_v["a1"], _v["a2"], _v["a3"], _v["a4"])
    _alpha0 = (_v0["a1"], _v0["a2"], _v0["a3"], _v0["a4"])
    _heading = _s["start"][2] + _s["motion"][0]
    cloud_sigma = noise_std(_s["motion"], _alpha)
    _x, _y, _ = sample_motion_model(_s["start"], _s["motion"], _alpha, _n, seed=11)
    cloud_mu = cloud_mean(_s["start"], _s["motion"], _alpha)
    cloud_spread = path_frame_std(_s["motion"][1], cloud_sigma[0], cloud_sigma[1])
    _sigma0 = noise_std(_s["motion"], _alpha0)
    _spread0 = path_frame_std(_s["motion"][1], _sigma0[0], _sigma0[1])
    _end = replay(_s["start"], *_s["motion"])
    _cloud_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginRight: 16, marginTop: 30, marginBottom: 40,
            x: { domain: [0.8, 3.2], grid: true, label: "x (m)" },
            y: { domain: [3.4, 5.8], grid: true, label: "y (m)" },
            marks: [
                Plot.dot(cloud, { x: "x", y: "y", fill: "#246bce", r: 1.6, fillOpacity: 0.35, clip: true }),
                Plot.line(ring0, { x: "x", y: "y", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4", clip: true }),
                Plot.line(ring, { x: "x", y: "y", stroke: "#222222", strokeWidth: 1.5, clip: true }),
                Plot.line(path, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2 }),
                Plot.arrow(start, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#444444", strokeWidth: 2.5 }),
                Plot.dot(path.slice(0, 1), { x: "x", y: "y", fill: "#444444", r: 4 }),
                Plot.dot(path.slice(1), { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2.5, r: 9 }),
                Plot.dot(mean, { x: "x", y: "y", symbol: "times", stroke: "#222222", strokeWidth: 3, r: 6 }),
            ],
        })
        """,
        variables={
            "cloud": [{"x": float(a), "y": float(b)} for a, b in zip(_x, _y)],
            "ring0": ellipse_points(cloud_mean(_s["start"], _s["motion"], _alpha0), _heading, 2 * _spread0[0], 2 * _spread0[1]),
            "ring": ellipse_points(cloud_mu, _heading, 2 * cloud_spread[0], 2 * cloud_spread[1]),
            "path": [{"x": _s["start"][0], "y": _s["start"][1]}, {"x": float(_end[0]), "y": float(_end[1])}],
            "start": [{"x1": _s["start"][0], "y1": _s["start"][1],
                       "x2": _s["start"][0] + 0.45 * math.cos(_s["start"][2]), "y2": _s["start"][1] + 0.45 * math.sin(_s["start"][2])}],
            "mean": [{"x": cloud_mu[0], "y": cloud_mu[1]}],
        },
        width=400,
        height=410,
    )
    _numbers = mo.vstack(
        [
            mo.md(
                rf"$\sigma_{{rot1}} = {cloud_sigma[0]:.3f}$ rad, $\sigma_{{trans}} = {cloud_sigma[1]:.3f}$ m, "
                rf"$\sigma_{{rot2}} = {cloud_sigma[2]:.3f}$ rad."
            ),
            mo.md(
                rf"Exact mean: $({cloud_mu[0]:.3f}, {cloud_mu[1]:.3f})$. "
                rf"The {_n:,} samples have the mean $({float(np.mean(_x)):.3f}, {float(np.mean(_y)):.3f})$. "
                rf"Its standard error is at most "
                rf"{mean_standard_error(_s['motion'][1], cloud_sigma[0], cloud_sigma[1], _n):.3f} m per coordinate."
            ),
            mo.md(rf"Spread along the path: {cloud_spread[0]:.3f} m. Spread across the path: {cloud_spread[1]:.3f} m."),
            mo.md(
                rf"Blue: {_n:,} sampled poses. Gray arrow: the start heading. Teal: the drive, and a ring at the noise-free end point. "
                "Black cross: the exact mean. Black ellipse: a Gaussian with the same mean and spread, at two standard deviations. "
                "Gray dashes: that ellipse before your last drag."
            ),
        ],
        gap=0.8,
    )
    mo.vstack([cloud_noise, mo.hstack([_cloud_plot, _numbers], justify="start", align="center", gap=2)], gap=0.6)
    return cloud_mu, cloud_sigma, cloud_spread


@app.cell(hide_code=True)
def _(cloud_mu, cloud_sigma, cloud_spread, mo):
    _s = sheet04_ex2c()
    _end = replay(_s["start"], *_s["motion"])
    _short = math.dist((float(_end[0]), float(_end[1])), cloud_mu)
    mo.md(rf"""
    **Analogy.** A blindfolded person walks towards a door. A small turn error at the start moves the end point sideways along a circle.
    A stride error moves it nearer or farther.

    **Do.** Predict first, then drag to check:

    1. Set $\alpha_1$ and $\alpha_2$ to 0. What shape does the cloud take?
    2. Set $\alpha_3$ and $\alpha_4$ to 0, and raise $\alpha_1$. What shape does it take now?
    3. Raise $\alpha_1$ to 0.4. Does the mean (black cross) stay at the end point (teal ring)?

    **Observe.** The mean lies {_short:.3f} m short of the end point, because $e^{{-\sigma_{{rot1}}^2/2}} = {math.exp(-0.5 * cloud_sigma[0] ** 2):.3f}$.
    Along the path the cloud spreads {cloud_spread[0]:.3f} m, and across it {cloud_spread[1]:.3f} m.
    For a large $\sigma_{{rot1}}$, the black ellipse covers empty space inside the banana. A single Gaussian, as in an EKF, misses that shape.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the replay undoes the decomposition": mo.md(r"""
            Write $\Delta x = \bar x' - \bar x$ and $\Delta y = \bar y' - \bar y$, so $\delta_{trans} = \sqrt{\Delta x^2 + \Delta y^2}$.
            After the first turn the robot faces $\phi = \bar\theta + \delta_{rot1} = \operatorname{atan2}(\Delta y, \Delta x)$, up to a multiple of $2\pi$.
            That direction has $\cos\phi = \Delta x / \delta_{trans}$ and $\sin\phi = \Delta y / \delta_{trans}$. So the replay gives

            $$\bar x + \delta_{trans}\cos\phi = \bar x + \Delta x = \bar x', \qquad \bar y + \delta_{trans}\sin\phi = \bar y + \Delta y = \bar y'.$$

            The turns add up too: $\bar\theta + \delta_{rot1} + \delta_{rot2} = \bar\theta'$.
            The test `test_replay_inverts_the_decomposition` checks this on 1,000 random pose pairs.
            """),
            "Derivation: the mean of the cloud": mo.md(r"""
            After the first turn the heading is $a = \theta + \hat\delta_{rot1}$. It is Gaussian, with mean $m = \theta + \delta_{rot1}$ and variance $\sigma_{rot1}^2$.
            A Gaussian has the characteristic function $\mathbb E[e^{ia}] = e^{im - \sigma_{rot1}^2/2}$. Take its real part and its imaginary part:

            $$\mathbb E[\cos a] = \cos(m)\,e^{-\sigma_{rot1}^2/2}, \qquad \mathbb E[\sin a] = \sin(m)\,e^{-\sigma_{rot1}^2/2}.$$

            The drive $\hat\delta_{trans}$ does not depend on $a$, and its mean is $\delta_{trans}$.
            So $\mathbb E[x'] = x + \delta_{trans}\,\mathbb E[\cos a]$. Any turn noise makes the factor $e^{-\sigma_{rot1}^2/2}$ smaller than one.
            That factor pulls the mean inside the circle.
            The tests `test_cloud_formulas_match_grid_integrals` and `test_cloud_matches_monte_carlo` check both steps.
            """),
            "Derivation: the spread along and across the path": mo.md(r"""
            Turn the frame so that its first axis points along $m$. The end point is then $t\,(\cos b, \sin b)$.
            Here $t = \hat\delta_{trans}$ and $b = a - m \sim \mathcal N(0, \sigma_{rot1}^2)$ do not depend on each other.
            With $\mathbb E[t^2] = \delta_{trans}^2 + \sigma_{trans}^2$:

            $$\operatorname{Var}_{across} = \mathbb E[t^2]\,\frac{1 - e^{-2\sigma_{rot1}^2}}{2}, \qquad
              \operatorname{Var}_{along} = \mathbb E[t^2]\,\frac{1 + e^{-2\sigma_{rot1}^2}}{2} - \delta_{trans}^2\,e^{-\sigma_{rot1}^2}.$$

            The two parts have zero covariance, because $\sin b$ is an odd function of $b$.
            For small noise, $\operatorname{Var}_{across} \approx (\delta_{trans}\,\sigma_{rot1})^2$: the lever times the turn noise.
            The tests `test_cloud_matches_monte_carlo` and `test_across_spread_is_lever_times_turn_noise` check these forms.
            """),
            "Derivation: the spread depends on the step size": mo.md(r"""
            Drive a distance $d$ straight ahead, with drive noise only. One step has $\sigma = \alpha_3 d$.
            Now split the drive into $k$ steps of $d/k$. Each step draws its own error with $\sigma = \alpha_3 d / k$.
            Independent errors add their variances:

            $$\sigma_k^2 = k\,(\alpha_3 d / k)^2 \quad\Rightarrow\quad \sigma_k = \alpha_3 d / \sqrt{k}.$$

            So the same $\alpha$ values give less spread when the odometry reports more often. Tune them for the odometry rate of your robot.
            The test `test_more_steps_give_less_spread` checks $k = 1, 2, 4$ by Monte Carlo.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _distance, _alpha = 2.0, sheet04_ex2c()["alpha"]
    _alpha_text = ", ".join(f"{a:g}" for a in _alpha)
    _sigma = noise_std((0.0, _distance, 0.0), _alpha)
    _along, _across = path_frame_std(_distance, _sigma[0], _sigma[1])
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A robot drives {_distance:g} m straight ahead with $\alpha = ({_alpha_text})$.
            Its odometry reports no turn. Does its cloud spread more along the path or across it?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(
                        rf"Across. The drive alone adds turn noise $\sigma_{{rot1}} = \alpha_2\,\delta_{{trans}} = {_sigma[0]:.2f}$ rad. "
                        rf"That swings the end point {_across:.3f} m sideways. Along the path the spread is only {_along:.3f} m."
                    )
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the spread.
            Then read Thrun's book, section 5.4, or the Freiburg deck `06-motion-models`, pages 11 to 24 (private copy).
            Two traps remain. Thrun's table 5.6 uses $\alpha_1\delta_{rot1}^2 + \alpha_2\delta_{trans}^2$ as a variance.
            So equal $\alpha$ values give a different cloud there.
            The model also has no reverse gear: a short move backwards gets two turns near $\pi$ and large turn noise.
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
