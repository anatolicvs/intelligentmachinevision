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
    """Map angles (a number or an array) to [-pi, pi).

    Float rounding can make the remainder equal 2 pi, which gives +pi. The last step maps that case to -pi.
    """
    w = (np.asarray(a, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi
    return np.where(w >= math.pi, w - 2.0 * math.pi, w)


@app.function
def num_text(value, digits=2):
    """A number as text with `digits` decimals. It rounds first and adds 0.0, so it never shows -0.000."""
    return f"{round(float(value), digits) + 0.0:.{digits}f}"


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
    """Standard deviations (sigma_rot1, sigma_trans, sigma_rot2) of the three errors.

    Deck p13 gives the terms. The deck's algorithms on p15, p22 and p24 read them as standard deviations.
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
    """sample_motion_model of deck p24: n new poses (x', y', theta').

    Thrun et al. (2005), table 5.6, has the same steps (lines 2-4 and 8-10), but other noise (lines 5-7):
    variances such as alpha1 delta_rot1^2 + alpha2 delta_trans^2.
    """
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
    Var across = E[t^2] E[sin^2 b]. Var along = E[t^2] E[cos^2 b] - (trans E[cos b])^2.
    The covariance is 0: b is symmetric about 0, and sin b and sin b cos b are odd functions of b.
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
def spread_ratio(rot1, trans, alpha1, alpha2, reference):
    """Spread across the path at the drive `trans`, divided by the spread at the drive `reference`. Turn noise only.

    Returns None when sigma_rot1 = alpha1 |rot1| + alpha2 delta_trans = 0, that is alpha2 = 0 and alpha1 |rot1| = 0.
    Then both spreads are 0 for every drive.
    """
    def sigma(t):
        return noise_std((rot1, t, 0.0), (alpha1, alpha2, 0.0, 0.0))[0]

    if sigma(reference) == 0.0:
        return None
    return path_frame_std(trans, sigma(trans), 0.0)[1] / path_frame_std(reference, sigma(reference), 0.0)[1]


@app.function
def turn_noise_case(rot1, trans, alpha1, alpha2):
    """Which sentence fits the fan of section 2: 'exact', 'straight', 'wraps' or 'fan'.

    'exact': alpha1 = alpha2 = 0. 'straight': sigma_rot1 = 0 although alpha1 > 0, because rot1 = 0 and alpha2 = 0.
    'wraps': 2 sigma_rot1 >= pi, so the edges at +-2 sigma_rot1 meet behind the start.
    """
    sigma = noise_std((rot1, trans, 0.0), (alpha1, alpha2, 0.0, 0.0))[0]
    if sigma == 0.0:
        return "exact" if alpha1 == 0.0 and alpha2 == 0.0 else "straight"
    return "wraps" if 2.0 * sigma >= math.pi else "fan"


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
def filter_pose():
    """The pose (x, y, theta) of a particle filter in section 1. Its frame differs from the odometry frame."""
    return (-1.0, -2.0, 0.9)


@app.function
def samples_within(x, y, point, radius):
    """How many sampled positions (x, y) lie closer than `radius` to `point`."""
    return int(np.count_nonzero(np.hypot(np.asarray(x) - point[0], np.asarray(y) - point[1]) < radius))


@app.function
def cloud_gap_case(near_mean, near_end, enough=20):
    """Which sentence fits the cloud of section 3: 'gap', 'wide' or 'filled'.

    near_mean and near_end count the samples near the mean and near the noise-free end point.
    'gap': at most a quarter as many near the mean, and at least `enough` near the end point.
    'wide': fewer than `enough` near both points. 'filled': all other cases.
    """
    if near_end >= enough and 4 * near_mean <= near_end:
        return "gap"
    return "wide" if near_end < enough and near_mean < enough else "filled"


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
def square_window(xs, ys, base, pad=0.1):
    """The smallest square window (x_lo, x_hi, y_lo, y_hi) that holds `base` and all points plus a pad. For the plots.

    A square window in a square plot keeps circles round.
    """
    x_lo, x_hi = min(base[0], min(xs) - pad), max(base[1], max(xs) + pad)
    y_lo, y_hi = min(base[2], min(ys) - pad), max(base[3], max(ys) + pad)
    half = 0.5 * max(x_hi - x_lo, y_hi - y_lo)
    cx, cy = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
    return float(cx - half), float(cx + half), float(cy - half), float(cy + half)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Which three numbers does the odometry model take from two odometry poses?",
         "The first turn $\\delta_{\\mathrm{rot1}}$ = atan2($y_{\\mathrm{bar}}$' - $y_{\\mathrm{bar}}$, $x_{\\mathrm{bar}}$' - $x_{\\mathrm{bar}}$) - $\\theta_{\\mathrm{bar}}$. "
         "The drive $\\delta_{\\mathrm{trans}}$ is the distance. The second turn is $\\delta_{\\mathrm{rot2}}$ = $\\theta_{\\mathrm{bar}}$' - $\\theta_{\\mathrm{bar}}$ - $\\delta_{\\mathrm{rot1}}$."),
        ("Write the noisy first turn of the odometry model. What is b in eps(b)?",
         "delta_rot1_hat = $\\delta_{\\mathrm{rot1}}$ + eps(alpha1 |$\\delta_{\\mathrm{rot1}}$| + alpha2 $\\delta_{\\mathrm{trans}}$). Here b is a standard deviation. "
         "The deck's algorithms (p15, p22, p24) use it so, although p14 writes a variance. "
         "Thrun's table 5.6 uses the variance alpha1 $\\delta_{\\mathrm{rot1}}^{2}$ + alpha2 $\\delta_{\\mathrm{trans}}^{2}$ instead."),
        ("Why does the sample cloud bend into a banana?",
         "Turn noise swings the end point along a circle around the start: that bends the cloud. "
         "Drive noise makes the arc thicker along the radius. "
         "The bend also spreads the cloud along the path, because the tips of the arc curve back."),
        ("Where does the mean of the cloud lie?",
         "Inside the circle: $\\delta_{\\mathrm{trans}}$ * exp(-$\\sigma_{\\mathrm{rot1}}^{2}$ / 2) from the start, short of the noise-free end point."),
        ("The odometry reports a short move backwards. What does the model make of it?",
         "A move straight backwards, with the same heading, becomes two turns near pi around a forward drive. "
         "The turn noise alpha1 |$\\delta_{\\mathrm{rot1}}$| becomes large."),
        ("Does one 2 m drive give the same spread as two 1 m drives?",
         "No. With drive noise alone, one step gives sigma = 2 alpha3 and two steps give sqrt(2) alpha3. "
         "Tune the alphas for the odometry rate."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Every move: turn, drive, turn",
         "Every move between two poses in the plane is a turn, then a straight drive, then a second turn."),
        ("T2", "A point in polar form",
         r"A point at the distance $d$ from the start, in the direction $a$, lies at $d\,(\cos a, \sin a)$ from it."),
        ("T3", "Model: zero-mean Gaussian errors",
         "The model adds to each of the three numbers its own independent Gaussian error with mean zero."),
        ("T4", "Independent variances add",
         "The variance of a sum of two independent random variables is the sum of their variances."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("D", "Three numbers from two poses", ["T1", "T2"]),
        ("N", "Noise grows with the move", ["D", "T3"]),
        ("B", "Turn noise bends the cloud", ["N", "T2"]),
        ("S", "More steps, less end spread", ["N", "T4"]),
        ("G", "Sample cloud, tuned for the rate", ["B", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A robot at (1, 2) faces theta = pi/2 and drives 3 m straight ahead. Where does it end?",
         "(1, 5)", ["(4, 2)", "(1, -1)"],
         r"The drive moves the robot by $3\,(\cos\theta, \sin\theta) = (0, 3)$. "
         "The answer (4, 2) drives along x and ignores the heading. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "Which heading points from (0, 0) to the point (-1, 1)?",
         "3 pi/4", ["-pi/4", "pi/4"],
         r"The direction $(-1, 1)/\sqrt{2}$ equals $(\cos\theta, \sin\theta)$ for $\theta = 3\pi/4$. "
         r"$\operatorname{atan2}(1, -1)$ gives it, since it reads the signs of both coordinates. "
         r"The answer $-\pi/4$ comes from $\arctan(1/(-1))$, which loses the sign of $x$. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "A sampler draws eps ~ N(0, $b^{2}$). What is b?",
         "The standard deviation, sigma", ["The variance, sigma squared", "The mean of the error"],
         r"$\mathcal N(\mu, \sigma^2)$ writes the variance second, so $b$ is the standard deviation. "
         "Deck page 14 writes a variance there, but the samplers of the deck take the standard deviation (section 2). "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 1."),
        (1, "The odometry reports a 1 m move straight backwards, same heading. What does the model make of it?",
         "Half turn, 1 m drive, half turn", ["No turn, a drive of -1 m", "Half turn, 1 m drive, no turn"],
         r"$\delta_{trans}$ is a distance and never negative: the model only drives forward. "
         r"The first turn of $\pi$ points the robot at the end point. The second turn of $\pi$ restores the heading. "
         "The answer without a second turn forgets that the heading did not change."),
        (1, "You change only the heading after the move. Which of the three numbers change?",
         "Only the second turn", ["All three numbers", "The first turn and the drive"],
         r"$\delta_{rot1}$ and $\delta_{trans}$ use only the positions and the heading before the move. "
         r"Only $\delta_{rot2} = \bar\theta' - \bar\theta - \delta_{rot1}$ reads $\bar\theta'$."),
        (2, "alpha2 = 0 and no drive noise. You double the drive. By what factor does the spread across the path grow?",
         "2", ["4", "1", "sqrt(2)"],
         r"With $\alpha_2 = 0$ the turn noise $\sigma_{rot1}$ stays the same. "
         r"The end points lie on a circle of radius $\delta_{trans}$ (T2): the same angle on a twice as long lever. "
         r"The answer 4 holds near $\alpha_1 = 0$, where $\alpha_2$ also doubles $\sigma_{rot1}$."),
        (2, "$\\delta_{\\mathrm{rot1}}$ = 0, alpha1 = 0.1 and alpha2 = 0.1. Does a straight 1 m drive get turn noise?",
         "Yes: sigmaᵣₒₜ₁ = 0.1 rad", ["No: sigmaᵣₒₜ₁ = 0 rad", "Yes: sigmaᵣₒₜ₁ = 0.2 rad"],
         r"$\sigma_{rot1} = \alpha_1 \cdot 0 + \alpha_2 \cdot 1 = 0.1$ rad. The $\alpha_2$ term adds turn noise for each meter driven. "
         r"The answer 0.2 rad adds $\alpha_1$ although the turn is 0."),
        (3, "Turn noise is large and drive noise is small. Where does the mean of the cloud lie?",
         "Inside the arc, short of the end", ["On the arc, at the end point", "Outside the arc, past the end"],
         r"The factor $\exp(-\sigma_{rot1}^2/2) < 1$ shortens the reach of the mean. "
         "The tips of the arc curve back towards the start, and the mean averages them. "
         "The answer at the end point treats the noise as if it only moved samples sideways."),
        (3, "Drive noise alpha3 only. Which gives the larger end spread: one 2 m drive or two 1 m drives?",
         "The single 2 m drive", ["The two 1 m drives", "Both give the same spread"],
         r"One step gives $\sigma = 2\alpha_3$, two steps give $\sqrt{2}\,\alpha_3$ (last derivation, T4). "
         "The answer 'the same' would hold if the variance of a step grew with its length, not its standard deviation."),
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
def test_decomposition_matches_known_moves():
    # Sheet 04 Ex 2c: from (2, 4, 0), the noise-free move (pi/2, 1, 0) ends at (2, 5, pi/2).
    r1, t, r2 = odometry_to_motion((2.0, 4.0, 0.0), (2.0, 5.0, math.pi / 2))
    assert abs(r1 - math.pi / 2) < 1e-12 and abs(t - 1.0) < 1e-12 and abs(r2) < 1e-12
    # A move straight backwards: a turn of pi, a forward drive, a second turn of pi.
    r1, t, r2 = odometry_to_motion((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0))
    assert abs(abs(r1) - math.pi) < 1e-12 and abs(t - 1.0) < 1e-12 and abs(abs(r2) - math.pi) < 1e-12
    # A pure turn has no drive direction: the whole turn goes into delta_rot2.
    r1, t, r2 = odometry_to_motion((1.0, 1.0, 0.3), (1.0, 1.0, 1.0))
    assert r1 == 0.0 and t == 0.0 and abs(r2 - 0.7) < 1e-12


@app.function
def test_wrap_angle_stays_in_range():
    # Just below -pi, the remainder rounds to 2 pi, and the plain formula returns +pi. The range is [-pi, pi).
    edge = [np.nextafter(-math.pi, -math.inf), -math.pi - 1e-15, -math.pi, math.pi, 3.0 * math.pi]
    # Brute force: 100,000 random angles land in [-pi, pi) and keep their cosine and sine. These are exact
    # properties, so a correct wrap never fails.
    a = np.concatenate([edge, np.random.default_rng(2).uniform(-50.0, 50.0, 100_000)])
    w = wrap_angle(a)
    assert np.all(w >= -math.pi) and np.all(w < math.pi)
    assert np.allclose(np.cos(w), np.cos(a), rtol=0.0, atol=1e-12) and np.allclose(np.sin(w), np.sin(a), rtol=0.0, atol=1e-12)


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
    # 8 standard errors even for the skewed spread along the path. Covariance of the two parts: 8 standard errors,
    # because their product has heavy tails (kurtosis up to 45). False failure: below 1e-8.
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
        u, v = dx * math.cos(m) + dy * math.sin(m), -dx * math.sin(m) + dy * math.cos(m)
        assert abs(np.std(u) / along - 1.0) < 0.02 and abs(np.std(v) / across - 1.0) < 0.02
        product = (u - np.mean(u)) * (v - np.mean(v))
        assert abs(np.mean(product)) < 8.0 * np.std(product) / math.sqrt(n)


@app.function
def test_across_spread_is_lever_times_turn_noise():
    # Small turn noise: across = trans * sigma * (1 - sigma^2 / 2 + ...), so the ratio is within sigma^2 of 1.
    for trans, sigma in [(1.0, 1e-3), (2.5, 1e-2), (0.7, 0.1)]:
        assert abs(path_frame_std(trans, sigma, 0.0)[1] / (trans * sigma) - 1.0) < sigma**2
    # The bend alone, without drive noise: Var along = trans^2 (1 - exp(-sigma^2))^2 / 2, by hand from the moments.
    for trans, sigma in [(1.0, 0.2571), (2.0, 0.2), (0.3, 1.3)]:
        assert abs(path_frame_std(trans, sigma, 0.0)[0] - trans * (1.0 - math.exp(-sigma**2)) / math.sqrt(2.0)) < 1e-12
    # Doubling the drive: exactly 2 without alpha2; close to 4 without alpha1 and with small noise.
    assert abs(spread_ratio(0.8, 2.0, 0.2, 0.0, 1.0) - 2.0) < 1e-12
    assert abs(spread_ratio(0.0, 1.0, 0.0, 0.002, 0.5) - 4.0) < 1e-3


@app.function
def test_fan_sentence_names_the_cause():
    # The sentence "both factors at 0" belongs only to alpha1 = alpha2 = 0. Brute force over slider values,
    # with sigma_rot1 by hand. delta_rot1 = 0 and alpha2 = 0 also give no turn noise, even with alpha1 > 0.
    for r1 in (-3.0, -0.03, 0.0, 0.02, 1.57, 3.0):
        for a1 in (0.0, 0.01, 0.1, 0.5):
            for a2 in (0.0, 0.01, 0.1, 0.5):
                for tr in (0.05, 1.0, 2.0):
                    case, sigma = turn_noise_case(r1, tr, a1, a2), a1 * abs(r1) + a2 * tr
                    assert (case == "exact") == (a1 == 0.0 and a2 == 0.0)
                    assert (case == "straight") == (a1 > 0.0 and r1 == 0.0 and a2 == 0.0)
                    assert (case == "wraps") == (2.0 * sigma >= math.pi)
                    assert (spread_ratio(r1, tr, a1, a2, 1.0) is None) == (sigma == 0.0)


@app.function
def test_mean_falls_into_empty_space_only_with_small_drive_noise():
    # Monte Carlo, 400,000 poses each, radius 0.1 m. A sample within 0.1 m of the mean has |t - rho| < 0.1, with
    # rho = delta_trans exp(-sigma_rot1^2 / 2) (triangle inequality). At alpha = (0.4, 0.1, 0.01, 0.01) this bounds
    # its chance by Phi(-5.2) = 1.2e-7: 0.05 samples expected, and 6 or more come with a probability of 1.3e-11.
    s, n, r = sheet04_ex2c(), 400_000, 0.1
    end = tuple(float(v) for v in replay(s["start"], *s["motion"])[:2])
    alpha = (0.4, 0.1, 0.01, 0.01)
    x, y, _ = sample_motion_model(s["start"], s["motion"], alpha, n, seed=60)
    assert samples_within(x, y, cloud_mean(s["start"], s["motion"], alpha), r) <= 5
    assert samples_within(x, y, end, r) > 0.05 * n
    # Large drive noise fills the space inside the arc: more samples lie near the mean than near the end point.
    # About 0.7 % and 0.3 % of the samples: the difference is about 23 standard errors.
    alpha = (0.5, 0.5, 0.5, 0.5)
    x, y, _ = sample_motion_model(s["start"], s["motion"], alpha, n, seed=61)
    assert samples_within(x, y, cloud_mean(s["start"], s["motion"], alpha), r) > samples_within(x, y, end, r)
    # The sentence of the widget follows the counts: the same seed and sample size as the widget, no chance involved.
    for alpha, case in [(s["alpha"], "filled"), ((0.4, 0.1, 0.01, 0.01), "gap"), ((0.4, 0.0, 0.0, 0.0), "gap")]:
        x, y, _ = sample_motion_model(s["start"], s["motion"], alpha, 2000, seed=11)
        mean = cloud_mean(s["start"], s["motion"], alpha)
        assert cloud_gap_case(samples_within(x, y, mean, r), samples_within(x, y, end, r)) == case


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


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Only the last check draws random numbers; its false-failure chance is stated there.
    x, y, _ = replay((1.0, 2.0, math.pi / 2), 0.0, 3.0, 0.0)
    assert abs(x - 1.0) < 1e-12 and abs(y - 5.0) < 1e-12
    assert abs(odometry_to_motion((0.0, 0.0, 0.0), (-1.0, 1.0, 0.0))[0] - 0.75 * math.pi) < 1e-12
    r1, t, r2 = odometry_to_motion((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0))  # straight backwards: half turns
    assert abs(abs(r1) - math.pi) < 1e-12 and abs(t - 1.0) < 1e-12 and abs(abs(r2) - math.pi) < 1e-12
    a = odometry_to_motion((0.0, 0.0, 0.3), (1.0, 1.5, 1.6))
    b = odometry_to_motion((0.0, 0.0, 0.3), (1.0, 1.5, -0.8))  # only the heading after the move differs
    assert a[0] == b[0] and a[1] == b[1] and abs(a[2] - b[2]) > 0.1
    assert abs(spread_ratio(1.57, 2.0, 0.1, 0.0, 1.0) - 2.0) < 1e-12
    assert abs(noise_std((0.0, 1.0, 0.0), (0.1, 0.1, 0.0, 0.0))[0] - 0.1) < 1e-12
    s = sheet04_ex2c()
    alpha = (0.4, 0.1, 0.01, 0.01)
    end = replay(s["start"], *s["motion"])
    reach = math.dist(cloud_mean(s["start"], s["motion"], alpha), s["start"][:2])
    assert reach < s["motion"][1] and math.dist(cloud_mean(s["start"], s["motion"], alpha), end[:2]) > 0.1
    assert straight_drive_std(2.0, 1, 0.1) > straight_drive_std(2.0, 2, 0.1)
    # b is a standard deviation: 400,000 seeded draws of eps(0.3). The sample spread has a relative standard
    # error of about sqrt(1 / 800,000) = 0.11 %; a 2 % tolerance fails a correct sampler with p < 1e-12.
    draws = sample_noisy_motion((0.0, 1.0, 0.0), (0.0, 0.3, 0.0, 0.0), 400_000, seed=9)[0]
    assert abs(float(np.std(draws)) / 0.3 - 1.0) < 0.02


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
    # The odometry motion model and its sample cloud

    A robot counts wheel turns to know how far it moved. Wheels slip, so this odometry drifts away from the truth.
    The odometry motion model turns one odometry reading into a cloud of possible poses.
    A particle filter moves each of its particles with this model at every step.

    | Where this idea lives in the repository | File |
    |---|---|
    | Sheet 04 lesson: samplers and the odometry model | [`mobile_robotics/sheet04_sampling_motion/`](../../mobile_robotics/sheet04_sampling_motion/) |
    | Sheet 04 Ex 2: your file to fill in | [`mobile_robotics/sheet04_sampling_motion/exercise.py`](../../mobile_robotics/sheet04_sampling_motion/exercise.py) |
    | Sheet 04 Ex 2c: the script that draws the sample cloud | [`mobile_robotics/sheet04_sampling_motion/run.py`](../../mobile_robotics/sheet04_sampling_motion/run.py) |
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
    ## 1. One move, three numbers: turn, drive, turn

    A particle filter holds its own pose, but the robot reports odometry poses. What can the filter take from them?
    The wheel encoders report an odometry pose $(\bar x, \bar y, \bar\theta)$ before the move and $(\bar x', \bar y', \bar\theta')$ after it.
    The odometry frame drifts, so only the relative move carries information.
    Every move in the plane is a turn, a drive and a turn (T1).
    So the model describes that move as a first turn, a straight drive and a second turn:

    $$\delta_{rot1} = \operatorname{atan2}(\bar y' - \bar y,\ \bar x' - \bar x) - \bar\theta, \qquad
      \delta_{trans} = \sqrt{(\bar x' - \bar x)^2 + (\bar y' - \bar y)^2}, \qquad
      \delta_{rot2} = \bar\theta' - \bar\theta - \delta_{rot1}.$$

    The code wraps both turns to $[-\pi, \pi)$. A pure turn has $\delta_{trans} = 0$ and no drive direction, so the code sets $\delta_{rot1} = 0$.
    The filter then replays the three numbers from its own pose $(x, y, \theta)$, with the drive in polar form (T2):

    $$x' = x + \delta_{trans}\cos(\theta + \delta_{rot1}), \qquad y' = y + \delta_{trans}\sin(\theta + \delta_{rot1}), \qquad
      \theta' = \theta + \delta_{rot1} + \delta_{rot2}.$$

    Sources: Thrun, Burgard and Fox, *Probabilistic Robotics* (2005), section 5.4 and table 5.6.
    Freiburg deck `06-motion-models`, pages 11 and 24 (private copy), shows the same model.
    The widget puts the odometry start at $\bar x = \bar y = 0$. The plot replays the move from a filter pose too.
    Drag the colored numbers sideways. Click a number, type a value and press Enter.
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
    _v, _v0 = odometry.values, odometry.committed_values
    move = odometry_to_motion((0.0, 0.0, _v["th0"]), (_v["xe"], _v["ye"], _v["th1"]))
    _rot1, _trans, _rot2 = move
    _pose = filter_pose()
    _end = replay(_pose, *move)
    _drive, _fdrive = _v["th0"] + _rot1, _pose[2] + _rot1
    _side = 0.38 if _rot1 >= 0 else -0.38  # put the drive label on the side away from the first arc
    # A label sits 1 m out on the middle of its turn, past the arrows. A part near 0 gets no label.
    # Each label stays inside the plot.
    _labels = [
        {"x": math.cos(_v["th0"] + 0.5 * _rot1), "y": math.sin(_v["th0"] + 0.5 * _rot1), "text": "δrot1",
         "show": abs(_rot1) >= 0.05},
        {"x": 0.5 * _v["xe"] - _side * math.sin(_drive), "y": 0.5 * _v["ye"] + _side * math.cos(_drive), "text": "δtrans",
         "show": _trans >= 0.05},
        {"x": _v["xe"] + math.cos(_drive + 0.5 * _rot2), "y": _v["ye"] + math.sin(_drive + 0.5 * _rot2), "text": "δrot2",
         "show": abs(_rot2) >= 0.05},
    ]
    _labels = [{"x": min(max(_l["x"], -2.6), 2.6), "y": min(max(_l["y"], -2.8), 2.8), "text": _l["text"]}
               for _l in _labels if _l["show"]]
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
                Plot.line(fpath, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2.5, clip: true }),
                Plot.arrow(fstart, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeOpacity: 0.5, strokeWidth: 2, clip: true }),
                Plot.arrow(ffinish, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 2.5, clip: true }),
                Plot.dot(fpath.slice(0, 1), { x: "x", y: "y", fill: "#246bce", r: 4, clip: true }),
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
            "fpath": [{"x": _pose[0], "y": _pose[1]}, {"x": float(_end[0]), "y": float(_end[1])}],
            "fstart": [{"x1": _pose[0], "y1": _pose[1],
                        "x2": _pose[0] + 0.7 * math.cos(_pose[2]), "y2": _pose[1] + 0.7 * math.sin(_pose[2])}],
            "ffinish": [{"x1": float(_end[0]), "y1": float(_end[1]),
                         "x2": float(_end[0]) + 0.7 * math.cos(_fdrive + _rot2), "y2": float(_end[1]) + 0.7 * math.sin(_fdrive + _rot2)}],
            "arc1": arc_points((0.0, 0.0), 0.4, _v["th0"], _rot1),
            "arc2": arc_points((_v["xe"], _v["ye"]), 0.4, _drive, _rot2),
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
                | first turn $\delta_{{rot1}}$ | {num_text(_rot1, 3)} rad = {num_text(math.degrees(_rot1), 1)}° |
                | drive $\delta_{{trans}}$ | {num_text(_trans, 3)} m |
                | second turn $\delta_{{rot2}}$ | {num_text(_rot2, 3)} rad = {num_text(math.degrees(_rot2), 1)}° |
                """
            ),
            mo.md(
                rf"Blue: a particle filter holds the pose $({num_text(_pose[0])}, {num_text(_pose[1])}, {num_text(_pose[2])})$. "
                rf"It replays the same three numbers and ends at $({num_text(_end[0])}, {num_text(_end[1])}, {num_text(_end[2])})$."
            ),
            mo.md(
                "Gray arrow: the heading before the move. Teal: the two turns, the drive and the heading after it. "
                "Dashed gray: the move when the drag started. It shows while you drag."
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
    2. Keep $\bar\theta = \bar y' = 0$, and set $\bar\theta'$ to 0 too, so the heading stays the same.
       Then drag $\bar x'$ below 0 for a move straight backwards. Predict both turns first.
    3. Change only $\bar\theta'$. Which of the three numbers change?

    **Observe.** The two turns add up to ${num_text(_turns, 3)}$ rad, and the heading change $\bar\theta' - \bar\theta$ is ${num_text(_change, 3)}$ rad.
    Both values wrap to $[-\pi, \pi)$, and they always agree. Now $|\delta_{{rot1}}| = {num_text(abs(move[0]), 3)}$ rad.
    A move straight backwards with the same heading needs two turns near $\pi$, because the model only drives forward.
    The blue copy starts at another pose but uses the same three numbers: only the relative move counts.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_move = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_move])
    return (check_move,)


@app.cell(hide_code=True)
def _(check_move, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_move.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Noise grows with the size of the move

    Section 1 replays the move exactly. But wheels slip, so the true move differs from the odometry reading.
    How large is the error? Should a 1 cm move get the same error as a 1 m move?
    The model adds a random error with mean zero to each of the three numbers (T3).
    The standard deviation of each error grows linearly with the move:

    $$\begin{aligned}
    \hat\delta_{rot1} &= \delta_{rot1} + \varepsilon(\alpha_1|\delta_{rot1}| + \alpha_2\,\delta_{trans}) \\
    \hat\delta_{trans} &= \delta_{trans} + \varepsilon(\alpha_3\,\delta_{trans} + \alpha_4(|\delta_{rot1}| + |\delta_{rot2}|)) \\
    \hat\delta_{rot2} &= \delta_{rot2} + \varepsilon(\alpha_1|\delta_{rot2}| + \alpha_2\,\delta_{trans})
    \end{aligned}$$

    Here $\varepsilon(b)$ draws one sample of $\mathcal N(0, b^2)$, so $b$ is a standard deviation.
    Source: Freiburg deck `06-motion-models` (private copy), page 13.
    The deck's algorithms on pages 15, 22 and 24 use $b$ as a standard deviation.
    Page 14 writes the subscript of $\varepsilon$ as a variance $\sigma^2$, so the deck does not agree with itself.
    This notebook, the official solution of sheet 04 and `solution.py` use the standard deviation. Thrun's table 5.6 uses a variance.
    The factor $\alpha_1$ adds turn noise for each radian turned. The factor $\alpha_2$ adds turn noise for each meter driven.
    The factor $\alpha_3$ adds drive noise for each meter driven, and $\alpha_4$ for each radian turned.
    The widget holds the first line. With turn noise alone, all end points lie on a circle of radius $\delta_{trans}$ (T2).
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
    # The edges at +-2 sigma would cross behind the start when 2 sigma >= pi, so the plot leaves them out then.
    _edges = [{"x1": 0.0, "y1": 0.0, "x": _reach * math.cos(_v["r1"] + k * sigma_turn), "y": _reach * math.sin(_v["r1"] + k * sigma_turn)}
              for k in (-2.0, 2.0) if 2.0 * sigma_turn < math.pi]
    _edges0 = [{"x1": 0.0, "y1": 0.0, "x": _reach0 * math.cos(_v0["r1"] + k * _sigma0), "y": _reach0 * math.sin(_v0["r1"] + k * _sigma0)}
               for k in (-2.0, 2.0) if 2.0 * _sigma0 < math.pi]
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
                r"Orange dashes: $\delta_{rot1} \pm 2\sigma_{rot1}$, while $2\sigma_{rot1} < \pi$. "
                r"Gray dashes: the same when the drag started. They show while you drag. "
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
    _ref = 1.0  # the start value of delta_trans in the widget: task 2 doubles it
    _case = turn_noise_case(_v["r1"], _v["tr"], _v["a1"], _v["a2"])
    _ratio = spread_ratio(_v["r1"], _v["tr"], _v["a1"], _v["a2"], _ref)
    _lever = _v["tr"] / _ref
    if _case == "exact":
        _compare = "With both factors at 0, the odometry is exact and the fan shrinks to one line."
    elif _case == "straight":
        _compare = (r"Here $\delta_{rot1} = 0$ and $\alpha_2 = 0$, so both terms of $\sigma_{rot1}$ are 0. "
                    r"Without turn noise the fan is one line, although $\alpha_1 > 0$.")
    elif abs(_v["tr"] - _ref) < 1e-9:
        _compare = rf"At $\delta_{{trans}} = {_ref:.2f}$ m, this is the reference spread for task 2."
    elif _v["a2"] == 0.0:
        _compare = (rf"This spread is {_ratio:.2f} times the spread at $\delta_{{trans}} = {_ref:.2f}$ m. "
                    rf"With $\alpha_2 = 0$, $\sigma_{{rot1}}$ stays the same, so the lever alone gives this factor.")
    else:
        _compare = (rf"This spread is {_ratio:.2f} times the spread at $\delta_{{trans}} = {_ref:.2f}$ m. "
                    rf"The lever alone gives the factor {_lever:.2f}. "
                    rf"The $\alpha_2$ term changes $\sigma_{{rot1}}$ with the drive and gives the factor {_ratio / _lever:.2f}.")
    if _case == "wraps":
        _compare += r" Now $2\sigma_{rot1} \ge \pi$: the fan wraps around the whole circle."
    mo.md(rf"""
    **Analogy.** You point a laser at a wall. A small shake of your hand moves the dot more on a far wall.
    The shake is the turn error, and the distance to the wall is the drive.

    **Do.** Predict first, then drag to check:

    1. Set $\alpha_1$ and $\alpha_2$ to 0. What does the fan look like?
    2. Click Reset, then double $\delta_{{trans}}$ from {_ref:.2f} to {2 * _ref:.2f}. By what factor does the spread across the path grow?
    3. Click $\delta_{{rot1}}$, type 0 and press Enter. Does a straight drive still get turn noise?

    **Observe.** Now $\sigma_{{rot1}} = {sigma_turn:.3f}$ rad, and the end points spread {across_turn:.3f} m across the path.
    {_compare}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_noise = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_noise])
    return (check_noise,)


@app.cell(hide_code=True)
def _(check_noise, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_noise.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = sheet04_ex2c()
    _alpha_text = ", ".join(f"{a:g}" for a in _s["alpha"])
    mo.vstack(
        [
            mo.md(r"""
            ## 3. The sample cloud bends into a banana

            Section 2 gives the noise of one draw. A filter holds many particles: what shape does their cloud take?
            A particle filter moves each particle with its own noisy draw of the three numbers.
            Each draw is one call of `sample_motion_model` on deck page 24.
            Thrun's table 5.6 has the same steps, but other noise. Its first turn gets the variance $\alpha_1\delta_{rot1}^2 + \alpha_2\delta_{trans}^2$.
            Turn noise swings the end point along a circle around the start (T2). That bends the cloud into a banana (deck page 17).
            Drive noise makes the arc thicker along the radius.
            The bend alone also spreads the cloud along the path. This is because the tips of the arc curve back towards the start.
            The mean of the cloud lies inside the circle, short of the noise-free end point:

            $$\mathbb E[x'] = x + \delta_{trans}\cos(\theta + \delta_{rot1})\exp(-\sigma_{rot1}^2/2), \qquad
              \mathbb E[y'] = y + \delta_{trans}\sin(\theta + \delta_{rot1})\exp(-\sigma_{rot1}^2/2).$$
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
    _n, _radius = 2000, 0.1
    _v, _v0 = cloud_noise.values, cloud_noise.committed_values
    _alpha = (_v["a1"], _v["a2"], _v["a3"], _v["a4"])
    _alpha0 = (_v0["a1"], _v0["a2"], _v0["a3"], _v0["a4"])
    _heading = _s["start"][2] + _s["motion"][0]
    cloud_sigma = noise_std(_s["motion"], _alpha)
    _x, _y, _ = sample_motion_model(_s["start"], _s["motion"], _alpha, _n, seed=11)
    cloud_mu = cloud_mean(_s["start"], _s["motion"], _alpha)
    cloud_spread = path_frame_std(_s["motion"][1], cloud_sigma[0], cloud_sigma[1])
    _bend = path_frame_std(_s["motion"][1], cloud_sigma[0], 0.0)[0]
    _sigma0 = noise_std(_s["motion"], _alpha0)
    _spread0 = path_frame_std(_s["motion"][1], _sigma0[0], _sigma0[1])
    _end = replay(_s["start"], *_s["motion"])
    _end = (float(_end[0]), float(_end[1]))
    cloud_near = {"n": _n, "radius": _radius, "mean": samples_within(_x, _y, cloud_mu, _radius),
                  "end": samples_within(_x, _y, _end, _radius)}
    _ring = ellipse_points(cloud_mu, _heading, 2 * cloud_spread[0], 2 * cloud_spread[1])
    # The window holds the ellipse and the middle 98 % of the samples in x and in y. It never shrinks below the
    # window of the default cloud, so a small cloud keeps its scale.
    _win = square_window([p["x"] for p in _ring] + [float(q) for q in np.percentile(_x, [1, 99])],
                         [p["y"] for p in _ring] + [float(q) for q in np.percentile(_y, [1, 99])],
                         (0.8, 3.2, 3.4, 5.8))
    _cloud_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginRight: 16, marginTop: 30, marginBottom: 40,
            x: { domain: xdomain, grid: true, label: "x (m)" },
            y: { domain: ydomain, grid: true, label: "y (m)" },
            marks: [
                Plot.dot(cloud, { x: "x", y: "y", fill: "#246bce", r: 1.6, fillOpacity: 0.35, clip: true }),
                Plot.line(ring0, { x: "x", y: "y", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4", clip: true }),
                Plot.line(ring, { x: "x", y: "y", stroke: "#222222", strokeWidth: 1.5, clip: true }),
                Plot.line(path, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2 }),
                Plot.arrow(start, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#444444", strokeWidth: 2.5 }),
                Plot.dot(path.slice(0, 1), { x: "x", y: "y", fill: "#444444", r: 4 }),
                Plot.dot(path.slice(1), { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2, r: 7 }),
                Plot.dot(mean, { x: "x", y: "y", symbol: "times", stroke: "#222222", strokeWidth: 2.5, r: 5 }),
            ],
        })
        """,
        variables={
            "xdomain": [_win[0], _win[1]],
            "ydomain": [_win[2], _win[3]],
            "cloud": [{"x": float(a), "y": float(b)} for a, b in zip(_x, _y)],
            "ring0": ellipse_points(cloud_mean(_s["start"], _s["motion"], _alpha0), _heading, 2 * _spread0[0], 2 * _spread0[1]),
            "ring": _ring,
            "path": [{"x": _s["start"][0], "y": _s["start"][1]}, {"x": _end[0], "y": _end[1]}],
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
            mo.md(
                rf"Spread along the path: {cloud_spread[0]:.3f} m. Without drive noise, the bend alone gives {_bend:.3f} m. "
                rf"Spread across the path: {cloud_spread[1]:.3f} m."
            ),
            mo.md(
                rf"Blue: {_n:,} sampled poses. Gray arrow: the start heading. Teal: the drive, and a ring at the noise-free end point. "
                "Black cross: the exact mean. Black ellipse: a Gaussian with the same mean and spread, at two standard deviations. "
                "Gray dashes: that ellipse when the drag started. They show while you drag. "
                "The plot zooms out when the cloud outgrows it."
            ),
        ],
        gap=0.8,
    )
    mo.vstack([cloud_noise, mo.hstack([_cloud_plot, _numbers], justify="start", align="center", gap=2)], gap=0.6)
    return cloud_mu, cloud_near, cloud_sigma, cloud_spread


@app.cell(hide_code=True)
def _(cloud_mu, cloud_near, cloud_sigma, cloud_spread, mo):
    _s = sheet04_ex2c()
    _end = replay(_s["start"], *_s["motion"])
    _short = math.dist((float(_end[0]), float(_end[1])), cloud_mu)
    _verdict = {
        "gap": "Few samples lie near the mean, so the black ellipse covers empty space inside the banana. "
               "A single Gaussian, as in an EKF, misses that shape.",
        "filled": r"Samples still lie near the mean. The gap opens for a large $\sigma_{rot1}$ with small drive noise ($\alpha_3$, $\alpha_4$).",
        "wide": "The cloud is so wide that few samples lie near either point.",
    }[cloud_gap_case(cloud_near["mean"], cloud_near["end"])]
    mo.md(rf"""
    **Analogy.** A blindfolded person walks towards a door. A small turn error at the start moves the end point sideways along a circle.
    A stride error moves it nearer or farther.

    **Do.** Predict first, then drag to check:

    1. Set $\alpha_1$ and $\alpha_2$ to 0, then raise $\alpha_3$ to 0.3. What shape does the cloud take?
    2. Set $\alpha_3$ and $\alpha_4$ to 0, and raise $\alpha_1$. What shape does it take now?
    3. Raise $\alpha_1$ to 0.4. Does the mean (black cross) stay at the end point (teal ring)?

    **Observe.** The mean lies {_short:.3f} m short of the end point, because $\exp(-\sigma_{{rot1}}^2/2) = {math.exp(-0.5 * cloud_sigma[0] ** 2):.3f}$.
    Along the path the cloud spreads {cloud_spread[0]:.3f} m, and across it {cloud_spread[1]:.3f} m.
    Of the {cloud_near["n"]:,} samples, {cloud_near["mean"]:,} lie within {cloud_near["radius"]:g} m of the mean.
    Within {cloud_near["radius"]:g} m of the end point lie {cloud_near["end"]:,}.
    {_verdict}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cloud = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_cloud])
    return (check_cloud,)


@app.cell(hide_code=True)
def _(check_cloud, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_cloud.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the replay undoes the decomposition": mo.md(r"""
            Why check the replay? The three numbers are useful only if they rebuild the move (section 1).
            Write $\Delta x = \bar x' - \bar x$ and $\Delta y = \bar y' - \bar y$, so $\delta_{trans} = \sqrt{\Delta x^2 + \Delta y^2}$.
            First take $\delta_{trans} > 0$.
            After the first turn the robot faces $\phi = \bar\theta + \delta_{rot1} = \operatorname{atan2}(\Delta y, \Delta x)$, up to a multiple of $2\pi$.
            That direction has $\cos\phi = \Delta x / \delta_{trans}$ and $\sin\phi = \Delta y / \delta_{trans}$. So the replay gives

            $$\bar x + \delta_{trans}\cos\phi = \bar x + \Delta x = \bar x', \qquad \bar y + \delta_{trans}\sin\phi = \bar y + \Delta y = \bar y'.$$

            A pure turn has $\delta_{trans} = 0$ and $\delta_{rot1} = 0$, so the replay keeps $\bar x$ and $\bar y$.
            In both cases the turns add up: $\bar\theta + \delta_{rot1} + \delta_{rot2} = \bar\theta'$, up to a multiple of $2\pi$.
            The test `test_replay_inverts_the_decomposition` checks this on 1,000 random pose pairs. It compares the headings after `wrap_angle`.
            """),
            "Derivation: the mean of the cloud": mo.md(r"""
            Why start with the heading? The end point is the drive times $(\cos a, \sin a)$ (T2).
            So its mean needs the means of $\cos a$ and $\sin a$. After the first turn the heading is $a = \theta + \hat\delta_{rot1}$. It is Gaussian, with mean $m = \theta + \delta_{rot1}$ and variance $\sigma_{rot1}^2$.
            A Gaussian has the characteristic function $\mathbb E[e^{ia}] = \exp(im - \sigma_{rot1}^2/2)$. Take its real part and its imaginary part:

            $$\mathbb E[\cos a] = \cos(m)\exp(-\sigma_{rot1}^2/2), \qquad \mathbb E[\sin a] = \sin(m)\exp(-\sigma_{rot1}^2/2).$$

            The drive $\hat\delta_{trans}$ does not depend on $a$, and its mean is $\delta_{trans}$.
            So $\mathbb E[x'] = x + \delta_{trans}\,\mathbb E[\cos a]$. Any turn noise makes the factor $\exp(-\sigma_{rot1}^2/2)$ smaller than one.
            That factor pulls the mean inside the circle.
            The tests `test_cloud_formulas_match_grid_integrals` and `test_cloud_matches_monte_carlo` check both steps.
            """),
            "Derivation: the spread along and across the path": mo.md(r"""
            Why turn the frame? In the frame of the mean heading, the covariance of the two parts is 0.
            Turn the frame so that its first axis points along $m$. The end point is then $t\,(\cos b, \sin b)$.
            Here $t = \hat\delta_{trans}$ and $b = a - m \sim \mathcal N(0, \sigma_{rot1}^2)$ do not depend on each other.
            With $\mathbb E[t^2] = \delta_{trans}^2 + \sigma_{trans}^2$:

            $$\operatorname{Var}_{across} = \mathbb E[t^2]\,\frac{1 - \exp(-2\sigma_{rot1}^2)}{2}, \qquad
              \operatorname{Var}_{along} = \mathbb E[t^2]\,\frac{1 + \exp(-2\sigma_{rot1}^2)}{2} - \delta_{trans}^2\exp(-\sigma_{rot1}^2).$$

            The covariance of the two parts is $\mathbb E[t^2]\,\mathbb E[\sin b\cos b] - \mathbb E[t]^2\,\mathbb E[\cos b]\,\mathbb E[\sin b]$.
            The turn error $b$ is symmetric about 0, and $\sin b$ and $\sin b\cos b = \tfrac{1}{2}\sin 2b$ are odd functions of $b$.
            So both expectations are 0, and the covariance is 0.
            For small noise, $\operatorname{Var}_{across} \approx (\delta_{trans}\,\sigma_{rot1})^2$: the lever times the turn noise.
            Without drive noise the along part is still $\delta_{trans}\,(1 - \exp(-\sigma_{rot1}^2))/\sqrt{2}$, because the tips of the arc curve back.
            The tests `test_cloud_matches_monte_carlo` and `test_across_spread_is_lever_times_turn_noise` check these forms.
            """),
            "Derivation: the spread depends on the step size": mo.md(r"""
            Why split the drive? The odometry reports at its own rate, so one drive can arrive as several steps.
            Drive a distance $d$ straight ahead, with drive noise only. One step has $\sigma = \alpha_3 d$.
            Now split the drive into $k$ steps of $d/k$. Each step draws its own error with $\sigma = \alpha_3 d / k$.
            Independent errors add their variances (T4):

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
    _bend = path_frame_std(_distance, _sigma[0], 0.0)[0]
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
                        rf"That swings the end point {_across:.3f} m sideways. Along the path the spread is only {_along:.3f} m. "
                        rf"Without drive noise, the bend of the arc alone still gives {_bend:.3f} m of it. "
                        rf"Drive noise alone would give only $\sigma_{{trans}} = {_sigma[1]:.3f}$ m."
                    )
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and "Derivation: the spread along and across the path".
            Then read Thrun's book, section 5.4, or the Freiburg deck `06-motion-models`, pages 11 to 24.
            Three traps remain. Thrun's table 5.6 uses $\alpha_1\delta_{rot1}^2 + \alpha_2\delta_{trans}^2$ as a variance.
            So equal $\alpha$ values give a different cloud there.
            Deck page 14 writes the noise as $\varepsilon_{\sigma^2}$, but its samplers on pages 22 and 24 take the standard deviation.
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
