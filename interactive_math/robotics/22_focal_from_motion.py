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
def pixels(n, width):
    """n pixel columns, evenly spread over one image row; column 0 is the principal point."""
    return (np.arange(n) + 0.5) / n * width - width / 2.0


@app.function
def depths(n, seed, z_min=2.0, z_max=12.0):
    """Seeded depths in metres, one for each pixel column."""
    return np.random.default_rng(seed).uniform(z_min, z_max, n)


@app.function
def move_points(u, z, f, theta, tx=0.0, tz=0.0):
    """Exact pixel columns in a second camera, through the 3D points.

    The first camera sees column u at depth z. The second camera sits at (tx, tz) metres in the frame of
    the first camera and is turned to the right by theta radians. Returns (u2, depth in the second camera).
    """
    x = np.asarray(u, dtype=float) * z / f
    dx, dz = x - tx, z - tz
    c, s = math.cos(theta), math.sin(theta)
    x2 = c * dx - s * dz
    z2 = s * dx + c * dz
    return f * x2 / z2, z2


@app.function
def turn_flow(u, f, theta):
    """Pixel column after a pure turn by theta radians: u2 = f tan(arctan(u / f) - theta). No depth in it."""
    arg = np.clip(np.arctan(np.asarray(u, dtype=float) / f) - theta, -1.55, 1.55)
    return f * np.tan(arg)


@app.function
def observe_turn(f, theta_deg, sigma, n=40, width=640.0, seed=0):
    """Tracks of a pure turn with pixel noise sigma. Only columns that stay in the image count."""
    u = pixels(n, width)
    true_u2 = turn_flow(u, f, math.radians(theta_deg))
    noisy = true_u2 + np.random.default_rng(seed).normal(0.0, sigma, n)
    keep = np.abs(true_u2) < width / 2.0
    return {"u": u[keep], "u2": noisy[keep], "true_u2": true_u2[keep], "kept": int(keep.sum()), "n": n}


@app.function
def fit_turn(u, u2, f_hats, iters=10):
    """For each focal length in f_hats: the turn that explains the tracks best, by Gauss-Newton.

    Returns (turn in radians, RMS residual in pixels), one value for each focal length.
    """
    f = np.asarray(f_hats, dtype=float)[:, None]
    a = np.arctan(u[None, :] / f)
    k = int(np.argmin(np.abs(u)))
    theta = a[:, k] - np.arctan(u2[k] / f[:, 0])
    for _ in range(iters):
        arg = np.clip(a - theta[:, None], -1.55, 1.55)
        r = u2[None, :] - f * np.tan(arg)
        jac = f / np.cos(arg) ** 2
        theta = theta - np.sum(r * jac, axis=1) / np.sum(jac * jac, axis=1)
    arg = np.clip(a - theta[:, None], -1.55, 1.55)
    r = u2[None, :] - f * np.tan(arg)
    return theta, np.sqrt(np.mean(r * r, axis=1))


@app.function
def turn_profile(f, theta_deg, sigma, guess_pct, n=40, width=640.0, seed=0):
    """Best residual for each focal guess from -40 % to +60 %, and the numbers at one guess."""
    obs = observe_turn(f, theta_deg, sigma, n, width, seed)
    pct = np.linspace(-40.0, 60.0, 201)
    _, rms = fit_turn(obs["u"], obs["u2"], f * (1.0 + pct / 100.0))
    th, rms_at = fit_turn(obs["u"], obs["u2"], [f * (1.0 + guess_pct / 100.0)])
    best = float(pct[int(np.argmin(rms))])
    return {"obs": obs, "pct": pct, "rms": rms, "best_pct": best, "theta_at": float(th[0]),
            "rms_at": float(rms_at[0]), "spread": float(rms.max() - rms.min())}


@app.function
def explain_translation(u, z, f, tx, tz, f_hat):
    """Explain the tracks of a pure move with a wrong focal length f_hat and a metric depth network.

    The network turns image size into distance with f_hat, so each depth grows by k = f_hat / f.
    Then the move (tx, k tz) and the depths k z reproduce every track exactly.
    Returns the depths, the move, the lateral positions and the RMS reprojection error (pixels).
    """
    k = f_hat / f
    u2, _ = move_points(u, z, f, 0.0, tx, tz)
    z_hat, tx_hat, tz_hat = k * z, tx, k * tz
    u2_hat, _ = move_points(u, z_hat, f_hat, 0.0, tx_hat, tz_hat)
    rms = float(np.sqrt(np.mean((u2_hat - u2) ** 2)))
    return {"z": z_hat, "x": u * z_hat / f_hat, "tx": tx_hat, "tz": tz_hat, "rms": rms,
            "path_ratio": math.hypot(tx_hat, tz_hat) / max(math.hypot(tx, tz), 1e-12)}


@app.function
def path_ratio(guess_pct, tx, tz):
    """Size of the estimated path over the true path, for a focal guess off by guess_pct per cent."""
    k = 1.0 + guess_pct / 100.0
    return math.hypot(tx, k * tz) / max(math.hypot(tx, tz), 1e-12)


@app.function
def turn_jacobian(u, f, theta):
    """Derivatives of u2 = f tan(arctan(u / f) - theta) by f and by theta; shape (len(u), 2)."""
    a = np.arctan(u / f)
    arg = a - theta
    sec2 = 1.0 / np.cos(arg) ** 2
    d_f = np.tan(arg) + f * sec2 * (-u / (f * f + u * u))
    d_theta = -f * sec2
    return np.stack([d_f, d_theta], axis=1)


@app.function
def focal_sigma(f, theta_deg, sigma, n=40, width=640.0):
    """Cramér-Rao bound of the focal length (pixels) when the turn is unknown too.

    Fisher information = J^T J / sigma^2; the bound is sigma / sqrt(I_ff - I_ft^2 / I_tt), with I = J^T J.
    Only columns that stay in the image count.
    """
    theta = math.radians(theta_deg)
    u = pixels(n, width)
    u = u[np.abs(turn_flow(u, f, theta)) < width / 2.0]
    jac = turn_jacobian(u, f, theta)
    info = jac.T @ jac
    schur = info[0, 0] - info[0, 1] ** 2 / info[1, 1]
    return sigma / math.sqrt(schur) if schur > 0 else math.inf


@app.function
def focal_sigma_small_turn(f, theta_deg, sigma, n=40, width=640.0):
    """The same bound with the small-turn flow u2 - u = -theta (f + u^2 / f): it falls as 1 / theta."""
    theta = math.radians(theta_deg)
    u = pixels(n, width)
    d_f = -theta * (1.0 - u * u / (f * f))
    d_theta = -(f + u * u / f)
    schur = d_f @ d_f - (d_f @ d_theta) ** 2 / (d_theta @ d_theta)
    return sigma / math.sqrt(schur)


@app.function
def turn_for_target(f, sigma, n, target_pct, width=640.0):
    """Smallest turn on a grid from 0.05 to 25 degrees with sigma_f / f below target_pct; None if none."""
    for deg in np.linspace(0.05, 25.0, 500):
        if 100.0 * focal_sigma(f, float(deg), sigma, n, width) / f <= target_pct:
            return float(deg)
    return None


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why does a pure turn of the camera show the focal length?",
         "A turn moves column u to f tan(arctan(u/f) - theta). No depth is in it. "
         "The edge moves (1 + $u^{2}$/$f^{2}$) times as far as the centre, and that ratio fixes f."),
        ("Why can a pure forward or sideways move not show the focal length?",
         "u2 = (uZ - f $t_{x}$) / (Z - $t_{z}$). The depths are unknown, so k f, k Z, k $t_{z}$ and $t_{x}$ explain the same tracks "
         "for every k."),
        ("A metric depth network gets a focal length 20 % too long. What happens to a forward flight?",
         "Every depth grows by 20 %, so the forward path grows by 20 %. Lateral positions stay right, because X = uZ/f."),
        ("A metric depth network gets a focal length 20 % too long. What happens to a sideways flight?",
         "The path keeps its true size: f $t_{x}$ / Z stays the same when f and Z both grow by k. The depth map is still 20 % too deep."),
        ("How does the best possible focal error scale with the turn and the pixel noise?",
         "$\\sigma_{f}$ is proportional to sigma / theta for small turns: twice the turn, half the error."),
        ("Where does ViPE give the focal length to its metric depth network?",
         "vipe/priors/depth/moge.py L147-L164: MoGe-2 gets fov_x from the current focal length."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Pinhole: u is fX over Z",
         r"A pinhole camera has the focal length $f$. It shows a point at the side offset $X$ and the depth $Z$ "
         r"in the column $u = f\,X/Z$."),
        ("T2", "A turn shifts every direction",
         r"Take the plane of the image row. A turn of the camera by $\theta$ about its centre "
         r"shifts the direction angle of every point by $\theta$."),
        ("T3", "A common factor cancels",
         r"Multiplying the numerator and the denominator of a fraction by the same number $k \neq 0$ keeps its value."),
        ("T4", "Inverse of a 2x2 matrix",
         r"Let $a\,d \neq b^2$. The matrix with the rows $(a, b)$ and $(b, d)$ has the inverse with the rows "
         r"$(d, -b)$ and $(-b, a)$, divided by $a\,d - b^2$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("A", "Turn flow has no depth", ["T1", "T2"]),
        ("E", "Only true f fits a turn", ["A"]),
        ("C", "A move fits every focal length", ["T1", "T3"]),
        ("S", "Wrong f stretches forward paths", ["C"]),
        ("K", "Focal spread falls as turn grows", ["A", "T4"]),
        ("G", "Turn the camera to fix f", ["E", "S", "K"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A pinhole camera with f = 240 px sees a point 4 m deep and 1 m to the side. "
                    "In which column is it?",
         "60 px", ["240 px", "960 px"],
         r"$u = f\,X/Z = 240 \cdot 1/4 = 60$ px (T1). The answer 240 px forgets the depth. "
         "The answer 960 px swaps the side offset and the depth. "
         "If this was new, read [the EKF linearization](07_ekf_linearization.py), section 2 and its camera derivation."),
        ("footing", "The camera turns 10° about its centre. Point A is 2 m away, point B is 20 m away. "
                    "How do their direction angles change?",
         "Both by 10°", ["A by more than 10°", "B by more than 10°"],
         "A rotation turns every point about the centre by the same angle and keeps its distance. "
         "So the distance does not enter. The near point A moves more only when the camera moves, not when it turns. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "An information matrix has the rows (4, 2) and (2, 2). "
                    "What is the smallest variance of the first unknown?",
         "0.5", ["0.25", "4"],
         r"The inverse has the top-left entry $2/(4 \cdot 2 - 2^2) = 0.5$ (T4). "
         r"The answer 0.25 is $1/4$: it treats the second unknown as known. The answer 4 reads the information as a variance. "
         "If this was new, read [Schur complements](../math_for_robotics/05_schur_complement.py), section 2 "
         "and its derivation of the information form."),
        (1, "f = 240 px, and the camera turns a little. How far does the column u = 240 px shift, "
            "compared with the centre column?",
         "2 times as far", ["Equally far", "1.41 times as far"],
         r"For a small turn the shift is $\theta\,(f + u^2/f) = \theta f\,(1 + u^2/f^2)$. At $u = f$ the factor is 2. "
         "The answer equally far treats a turn like a shift of the whole image. "
         r"The answer 1.41 is $1/\cos 45^\circ$, but the shift goes with its square."),
        (1, "You set the turn θ to 0. What does the profile of the best residual do?",
         "It goes flat", ["It keeps its valley at 0 %", "It rises for every guess"],
         r"Without a turn, $\hat\theta = 0$ explains the tracks for every guess: $\hat f\tan(\arctan(u/\hat f)) = u$. "
         r"So every guess leaves only the noise. At $\sigma = 1$ px the profile then spans less than 0.01 px. "
         "The valley needs the edge-to-centre ratio, and only a turn makes that ratio."),
        (2, "A drone flies 10 m straight forward. The depth network gets a focal guess 20 % too long. "
            "How long is the estimated path?",
         "12 m", ["10 m", "8.3 m"],
         "The tracks fit every focal length (T3), so they cannot correct the guess. "
         "The network then returns depths 1.2 times too large, and the forward move grows with them. "
         "The answer 10 m assumes that the tracks fix the scale. "
         "The answer 8.3 m scales the wrong way: a longer focal guess makes every depth larger."),
        (2, "The same drone flies 10 m sideways instead, with the same 20 % error. How long is the estimated path?",
         "10 m", ["12 m", "8.3 m"],
         r"The side move keeps its size: $f\,t_x/Z$ stays when $f$ and $Z$ both grow by 1.2. "
         "The depth map is still 20 % too deep. "
         "The answer 12 m scales every move, but the factor reaches only the depths and the forward move."),
        (3, "The turn doubles from 1° to 2°. What happens to the smallest spread of f?",
         "It falls to half", ["It falls to a quarter", "It stays the same"],
         r"The focal column of $J$ grows with $\theta$, so the information about $f$ grows with $\theta^2$. "
         r"The spread is one over its square root: it falls as $1/\theta$. "
         "The answer a quarter mixes up the spread and the variance. The exact bound gives the factor 2.00 here."),
        (3, "Take σ = 1 px and 40 columns. At f = 240 px, a 1 % spread of f needs a turn of 7.15°. "
            "What does a narrow lens with f = 900 px need?",
         "A larger turn", ["A smaller turn", "The same turn"],
         r"A narrow lens sees small $u/f$, so the edge shifts almost as far as the centre. "
         r"Then the focal column of $J$ is nearly proportional to the turn column. "
         r"The Schur complement $I_{ff} - I_{f\theta}^2/I_{\theta\theta}$ (T4) becomes small. "
         "At f = 900 px no turn up to 25° reaches 1 %."),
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
def test_turn_flow_matches_the_3d_rotation_for_any_depth():
    u = pixels(25, 640.0)
    for f, deg in [(240.0, 7.0), (500.0, -12.0), (900.0, 20.0)]:
        for seed in range(3):
            u2, z2 = move_points(u, depths(25, seed), f, math.radians(deg))
            ok = z2 > 0
            assert np.allclose(u2[ok], turn_flow(u, f, math.radians(deg))[ok], atol=1e-9)


@app.function
def test_a_wrong_focal_length_explains_any_move_exactly():
    u, z = pixels(30, 640.0), depths(30, 4)
    for tx, tz in [(0.0, 1.0), (0.8, 0.0), (0.5, -0.7)]:
        for pct in (-30.0, 0.0, 50.0):
            out = explain_translation(u, z, 240.0, tx, tz, 240.0 * (1.0 + pct / 100.0))
            assert out["rms"] < 1e-9
            assert np.allclose(out["x"], u * z / 240.0)


@app.function
def test_the_turn_profile_has_its_minimum_at_the_true_focal_length():
    out = turn_profile(240.0, 5.0, 0.0, 20.0)
    assert abs(out["best_pct"]) < 0.51
    assert out["rms_at"] > 1.0 and abs(math.degrees(fit_turn(out["obs"]["u"], out["obs"]["u2"], [240.0])[0][0]) - 5.0) < 1e-6


@app.function
def test_jacobian_matches_finite_differences():
    u, f, th, h = pixels(15, 640.0), 300.0, math.radians(8.0), 1e-6
    jac = turn_jacobian(u, f, th)
    d_f = (turn_flow(u, f + h, th) - turn_flow(u, f - h, th)) / (2 * h)
    d_t = (turn_flow(u, f, th + h) - turn_flow(u, f, th - h)) / (2 * h)
    assert np.allclose(jac[:, 0], d_f, atol=1e-5) and np.allclose(jac[:, 1], d_t, atol=1e-3)


@app.function
def test_bound_matches_monte_carlo_fits():
    # 400 seeded joint fits of (f, theta). The spread of 400 samples has a relative standard error near 3.5 %;
    # a 15 % tolerance fails a correct bound with a probability below 1e-4.
    f, deg, sigma, n = 240.0, 3.0, 1.0, 40
    u = pixels(n, 640.0)
    true_u2 = turn_flow(u, f, math.radians(deg))
    noise = np.random.default_rng(11).normal(0.0, sigma, (400, n))
    est_f, est_t = np.full(400, f * 1.1), np.full(400, math.radians(deg) * 0.9)
    for _ in range(30):
        a = np.arctan(u[None, :] / est_f[:, None])
        arg = a - est_t[:, None]
        r = true_u2[None, :] + noise - est_f[:, None] * np.tan(arg)
        sec2 = 1.0 / np.cos(arg) ** 2
        j_f = np.tan(arg) - est_f[:, None] * sec2 * u[None, :] / (est_f[:, None] ** 2 + u[None, :] ** 2)
        j_t = -est_f[:, None] * sec2
        a11, a12, a22 = (j_f * j_f).sum(1), (j_f * j_t).sum(1), (j_t * j_t).sum(1)
        b1, b2 = (j_f * r).sum(1), (j_t * r).sum(1)
        det = a11 * a22 - a12 * a12
        est_f = est_f + (a22 * b1 - a12 * b2) / det
        est_t = est_t + (a11 * b2 - a12 * b1) / det
    assert abs(np.std(est_f, ddof=1) / focal_sigma(f, deg, sigma, n) - 1.0) < 0.15


@app.function
def test_small_turn_bound_agrees_and_falls_as_one_over_the_turn():
    exact, small = focal_sigma(240.0, 0.2, 1.0), focal_sigma_small_turn(240.0, 0.2, 1.0)
    assert abs(exact / small - 1.0) < 0.01
    assert abs(focal_sigma_small_turn(240.0, 1.0, 1.0) / focal_sigma_small_turn(240.0, 2.0, 1.0) - 2.0) < 1e-12


@app.function
def test_metric_prior_scales_forward_paths_only():
    assert abs(path_ratio(20.0, 0.0, 1.0) - 1.2) < 1e-12
    assert abs(path_ratio(20.0, 1.0, 0.0) - 1.0) < 1e-12
    out = explain_translation(pixels(10, 640.0), depths(10, 1), 240.0, 0.0, 2.0, 288.0)
    assert abs(out["path_ratio"] - 1.2) < 1e-12


@app.function
def test_quiz_answers():
    # Footing: the column 60 px at f = 240 px and the depth 4 m lies 1 m to the side (960 px swaps X and Z).
    # A turn by 10 degrees shifts the direction angle of near and far points by exactly 10 degrees.
    # The matrix with rows (4, 2) and (2, 2) has the top-left inverse entry 0.5, against 1/4 = 0.25.
    # All checks are deterministic: false-failure probability 0.
    f = 240.0
    assert abs(explain_translation(np.array([60.0]), np.array([4.0]), f, 0.0, 0.5, f)["x"][0] - 1.0) < 1e-12
    assert abs(f * 4.0 / 1.0 - 960.0) < 1e-12
    u = np.array([0.0, 120.0, -300.0])
    for z in (2.0, 20.0):
        u2, _ = move_points(u, np.full(3, z), f, math.radians(10.0))
        assert np.allclose(np.degrees(np.arctan(u / f) - np.arctan(u2 / f)), 10.0, atol=1e-9)
    assert abs(np.linalg.inv(np.array([[4.0, 2.0], [2.0, 2.0]]))[0, 0] - 0.5) < 1e-12
    # Section 1: for a small turn the column u = f shifts 2 times as far as the centre column (1 / cos 45 = 1.41).
    # Without a turn the profile spans less than 0.01 px at sigma = 1 px; with 5 degrees it has a valley.
    t = math.radians(0.001)
    ratio = (turn_flow(np.array([f]), f, t)[0] - f) / turn_flow(np.array([0.0]), f, t)[0]
    assert abs(ratio - 2.0) < 1e-3 and abs(1.0 / math.cos(math.radians(45.0)) - 1.41) < 0.005
    assert turn_profile(f, 0.0, 1.0, 20.0)["spread"] < 0.01 and turn_profile(f, 5.0, 1.0, 20.0)["spread"] > 1.0
    # Section 2: with a focal guess 20 % too long, 10 m forward come out as 12 m and 10 m sideways stay 10 m.
    # Both maps fit the tracks exactly, and every depth grows by 1.2.
    assert abs(10.0 * path_ratio(20.0, 0.0, 10.0) - 12.0) < 1e-12
    assert abs(10.0 * path_ratio(20.0, 10.0, 0.0) - 10.0) < 1e-12
    uu, zz = pixels(24, 640.0), depths(24, 2)
    for tx, tz in ((0.0, 1.5), (1.5, 0.0)):
        out = explain_translation(uu, zz, f, tx, tz, 1.2 * f)
        assert out["rms"] < 1e-9 and np.allclose(out["z"] / zz, 1.2)
    # Section 3: from 1 to 2 degrees the exact bound falls by 2.00 (the small-turn formula by exactly 2).
    # A 1 % spread needs 7.15 degrees at f = 240 px; at f = 900 px no turn up to 25 degrees reaches it.
    assert abs(focal_sigma(f, 1.0, 1.0, 40) / focal_sigma(f, 2.0, 1.0, 40) - 2.0) < 0.005
    assert abs(focal_sigma_small_turn(f, 1.0, 1.0, 40) / focal_sigma_small_turn(f, 2.0, 1.0, 40) - 2.0) < 1e-12
    assert abs(turn_for_target(f, 1.0, 40, 1.0) - 7.15) < 0.005 and turn_for_target(900.0, 1.0, 40, 1.0) is None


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
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Which camera motion shows the focal length

    A drone films its flight. A video pose engine such as ViPE must find the focal length from the video alone.
    Some flights show the focal length. Other flights hide it, and then the size of the map goes wrong too.
    This notebook shows why, with one row of pixels and exact formulas.

    | Where this idea lives in the repository | File |
    |---|---|
    | ViPE lesson, Task 5 and Task 11 | [`integrations/vipe/README.md`](../../integrations/vipe/README.md) |
    | Lesson bundle adjustment with a free focal length | [`integrations/vipe/ba.py`](../../integrations/vipe/ba.py) |
    | Drone videos with ground truth | [`integrations/vipe/drone/flights.py`](../../integrations/vipe/drone/flights.py) |
    | Least squares and Gauss-Newton | [`foundations/07_least_squares.py`](../foundations/07_least_squares.py) |

    Notation: $u$ is a pixel column, 0 at the image centre. $f$ is the focal length in pixels.
    $Z$ is the depth of a point in metres. The image is 640 pixels wide, as on the drone camera of the ViPE lesson.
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
    ## 1. A turn shows the focal length

    A video gives tracks of pixels, but no focal length. Which motion of the camera makes $f$ visible?
    Try a turn by $\theta$. The pinhole (T1) puts a pixel at the angle $\arctan(u/f)$ from the axis.
    The turn shifts that angle to $\arctan(u/f) - \theta$ (T2).
    The new column is $u' = f\tan(\arctan(u/f) - \theta)$. The depth of the point is not in this formula.
    So a bundle adjustment can test a focal guess $\hat f$. It fits the best turn $\hat\theta$ and reads the residual.
    The edge of the image moves more than the centre. Only the right $f$ gets this ratio right.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    turn = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\hat f &= \note{ff}{\tangle{f}} \cdot (1 + \note{ee}{\tangle{err}}\,\%) \\"
                r"u' &= \hat f\,\tan\big(\arctan(u/\hat f) - \hat\theta\big) \\"
                r"\theta &= \note{th}{\tangle{theta}}^\circ,\quad \sigma = \note{sg}{\tangle{sigma}}\ \text{px}"
                r"\end{aligned}"
            ),
            parameters={
                "f": {"value": 240, "min_value": 200, "max_value": 900, "step": 10, "digits": 0, "color": MODEL},
                "err": {"value": 20, "min_value": -40, "max_value": 60, "step": 1, "digits": 0, "color": STATE},
                "theta": {"value": 5.0, "min_value": 0.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": STATE},
                "sigma": {"value": 1.0, "min_value": 0.1, "max_value": 5.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={
                "ff": "true focal length, pixels",
                "ee": "error of the focal guess",
                "th": "true turn of the camera",
                "sg": "pixel noise of the tracks",
            },
            theme="light",
        )
    )
    return (turn,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, turn):
    _v, _v0 = turn.values, turn.committed_values
    prof = turn_profile(_v["f"], _v["theta"], _v["sigma"], _v["err"])
    _prof0 = turn_profile(_v0["f"], _v0["theta"], _v0["sigma"], _v0["err"])
    _obs = prof["obs"]
    _f_hat = _v["f"] * (1.0 + _v["err"] / 100.0)
    _fit = turn_flow(_obs["u"], _f_hat, prof["theta_at"])
    _rows = [{"u": float(a), "obs": float(b - a), "truth": float(c - a), "fit": float(d - a)}
             for a, b, c, d in zip(_obs["u"], _obs["u2"], _obs["true_u2"], _fit)]
    shift_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "pixel column u (0 = centre)" },
            y: { grid: true, label: "shift u' - u (px)" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(rows, { x: "u", y: "truth", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "u", y: "fit", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(rows, { x: "u", y: "obs", fill: "#147a68", r: 2.5 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=330,
        height=270,
    )
    _curve = [{"p": float(p), "rms": float(r)} for p, r in zip(prof["pct"], prof["rms"])]
    _before = [{"p": float(p), "rms": float(r)} for p, r in zip(_prof0["pct"], _prof0["rms"])]
    profile_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "error of the focal guess (%)" },
            y: { type: "log", grid: true, label: "best RMS residual (px)" },
            marks: [
                Plot.ruleY([sigma], { stroke: "#b45b1b", strokeDasharray: "4,4" }),
                Plot.line(before, { x: "p", y: "rms", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "p", y: "rms", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot([here], { x: "p", y: "rms", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"curve": _curve, "before": _before, "sigma": _v["sigma"],
                   "here": {"p": _v["err"], "rms": prof["rms_at"]}},
        width=330,
        height=270,
    )
    mo.vstack(
        [
            turn,
            mo.hstack([shift_plot, profile_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: shift of each tracked column. Teal dots: tracks with noise. Gray: truth. Blue: best turn for $\hat f$.
                Right: the best residual for each focal guess. The orange line is the pixel noise $\sigma$.
                {_obs["kept"]} of {_obs["n"]} columns stay in the image.
                With $\hat f = {_f_hat:.0f}$ px the best turn is ${math.degrees(prof["theta_at"]):.2f}^\circ$,
                and the residual is {prof["rms_at"]:.2f} px. The profile has its lowest point at {prof["best_pct"]:+.1f} %.
                """
            ),
        ],
        gap=0.6,
    )
    return (prof,)


@app.cell(hide_code=True)
def _(mo, prof, turn):
    _v = turn.values
    mo.md(rf"""
    **Analogy.** Turn your head in front of a fence. Near and far posts move by the same angle.
    The posts at the edge of your view move further across your view than the posts in the middle.

    **Do.** Predict first, then drag to check:

    1. Drag $\theta$ to 0. What happens to the profile on the right?
    2. Drag $\theta$ to 20. How deep is the valley of the profile now?
    3. Drag $\sigma$ up to 5. Does the lowest point of the profile move away from 0 %?

    **Observe.** Now the profile rises {prof["spread"]:.2f} px from its lowest to its highest point.
    The pixel noise is {_v["sigma"]:.1f} px. A focal guess is testable only if its residual rises well above the noise.
    With no turn, every guess fits equally well.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_turn = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_turn])
    return (check_turn,)


@app.cell(hide_code=True)
def _(check_turn, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_turn.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. A move hides the focal length, and a depth network turns it into a size error

    Section 1 needed a turn. What do the tracks show when the camera moves without a turn?
    Move the camera by $t_x$ to the side and $t_z$ forward. A point at column $u$ and depth $Z$
    sits at $X = uZ/f$ (T1). The new column is $u' = (uZ - f\,t_x)/(Z - t_z)$.
    Multiply $f$, every $Z$ and $t_z$ by the same factor $k$. The numerator and the denominator both grow by $k$.
    So the column $u'$ stays the same (T3), and the tracks cannot tell $f$ from $k f$.

    Why does a hidden $f$ matter? A metric depth network, such as MoGe-2 in ViPE, uses the focal length to turn image size into metres.
    This notebook takes the rule of the ViPE lesson, Task 6: a guess $k f$ gives depths $k Z$.
    The forward move then grows by $k$, and the side move stays.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    move = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"u' &= \frac{u\,Z - f\,t_x}{Z - t_z} \\"
                r"t_x &= \note{tx}{\tangle{tx}}\ \text{m},\quad t_z = \note{tz}{\tangle{tz}}\ \text{m} \\"
                r"\hat f &= f \cdot (1 + \note{ee}{\tangle{err}}\,\%)"
                r"\end{aligned}"
            ),
            parameters={
                "tx": {"value": 0.0, "min_value": -2.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": STATE},
                "tz": {"value": 1.5, "min_value": -1.5, "max_value": 1.5, "step": 0.1, "digits": 1, "color": STATE},
                "err": {"value": 20, "min_value": -40, "max_value": 60, "step": 1, "digits": 0, "color": STATE},
            },
            notes={
                "tx": "sideways move of the camera",
                "tz": "forward move of the camera",
                "ee": "error of the focal guess",
            },
            theme="light",
        )
    )
    return (move,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, move):
    _v = move.values
    _f, _n = 240.0, 24
    _u, _z = pixels(_n, 640.0), depths(_n, 2)
    _f_hat = _f * (1.0 + _v["err"] / 100.0)
    recon = explain_translation(_u, _z, _f, _v["tx"], _v["tz"], _f_hat)
    _true = [{"x": float(a * b / _f), "z": float(b)} for a, b in zip(_u, _z)]
    _est = [{"x": float(a), "z": float(b)} for a, b in zip(recon["x"], recon["z"])]
    _links = [{"x1": t["x"], "y1": t["z"], "x2": e["x"], "y2": e["z"]} for t, e in zip(_true, _est)]
    _cams = [{"x": 0.0, "z": 0.0, "who": "truth"}, {"x": _v["tx"], "z": _v["tz"], "who": "truth"},
             {"x": recon["tx"], "z": recon["tz"], "who": "estimate"}]
    map_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "sideways x (m)", domain: [-12, 12] },
            y: { label: "forward z (m)", domain: [-2, 20], grid: true },
            marks: [
                Plot.link(links, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#bbbbbb" }),
                Plot.dot(truth, { x: "x", y: "z", fill: "#444444", r: 2.5 }),
                Plot.dot(est, { x: "x", y: "z", stroke: "#246bce", r: 3.5 }),
                Plot.link([path], { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#444444", strokeWidth: 2 }),
                Plot.link([epath], { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 2,
                                     strokeDasharray: "5,3" }),
                Plot.dot(cams, { x: "x", y: "z", symbol: "square", fill: d => d.who == "truth" ? "#444444" : "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"truth": _true, "est": _est, "links": _links, "cams": _cams,
                   "path": {"x1": 0.0, "y1": 0.0, "x2": _v["tx"], "y2": _v["tz"]},
                   "epath": {"x1": 0.0, "y1": 0.0, "x2": recon["tx"], "y2": recon["tz"]}},
        width=330,
        height=300,
    )
    _pct = np.linspace(-40.0, 60.0, 101)
    _rows = []
    for _name, _tx, _tz in [("forward only", 0.0, 1.0), ("sideways only", 1.0, 0.0), ("this move", _v["tx"], _v["tz"])]:
        _rows += [{"p": float(p), "ratio": path_ratio(float(p), _tx, _tz), "move": _name} for p in _pct]
    ratio_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["forward only", "sideways only", "this move"],
                     range: ["#6f5cbd", "#147a68", "#246bce"] },
            x: { label: "error of the focal guess (%)" },
            y: { grid: true, label: "path size / true size" },
            marks: [
                Plot.ruleX([err], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "p", y: "ratio", stroke: "move", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "err": _v["err"]},
        width=330,
        height=300,
    )
    mo.vstack(
        [
            move,
            mo.hstack([map_plot, ratio_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left, seen from above: true points (gray) and the map from $\hat f = {_f_hat:.0f}$ px (blue rings).
                Squares: the cameras. The reprojection error of the blue map is {recon["rms"]:.1e} px.
                Right: size of the estimated path over the true path. The estimated path is {recon["path_ratio"]:.3f} times the true one.
                """
            ),
        ],
        gap=0.6,
    )
    return (recon,)


@app.cell(hide_code=True)
def _(mo, move, recon):
    _v = move.values
    mo.md(rf"""
    **Analogy.** A photo of a toy car close up looks like a photo of a real car far away.
    A wider or narrower lens changes the same guess, unless the camera turns.

    **Do.** Predict first, then drag to check:

    1. Set $t_x$ to 0 and drag the focal error. What does the path size do?
    2. Set $t_z$ to 0 and drag the focal error. Does the path size change?
    3. Look at the blue map. Which coordinate stretches, $x$ or $z$?

    **Observe.** The blue map fits the tracks with a reprojection error of {recon["rms"]:.1e} px, for every guess.
    A guess {_v["err"]:+.0f} % off stretches every depth by {1 + _v["err"] / 100:.2f}. The lateral positions $x$ stay right.
    The estimated path is {recon["path_ratio"]:.3f} times the true path.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_move = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_move])
    return (check_move,)


@app.cell(hide_code=True)
def _(check_move, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_move.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. How much turn is enough

    A turn shows $f$ (section 1), but pixel noise $\sigma$ limits every estimate. How large must the turn be?
    The Cramér-Rao bound gives the smallest possible spread of an unbiased $\hat f$.
    The turn is unknown too, so the bound uses the Schur complement of the information matrix $I = J^\top J$ (T4).
    For a small turn the flow is $u' - u \approx -\theta\,(f + u^2/f)$. The focal part grows with $\theta$.
    So the spread of $\hat f$ falls as $1/\theta$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    bound = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\theta &= \note{th}{\tangle{theta}}^\circ,\quad \sigma = \note{sg}{\tangle{sigma}}\ \text{px} \\"
                r"\sigma_f &\ge \sigma \Big/ \sqrt{I_{ff} - I_{f\theta}^2 / I_{\theta\theta}} \\"
                r"N &= \note{nn}{\tangle{n}},\quad f = \note{ff}{\tangle{f}}\ \text{px}"
                r"\end{aligned}"
            ),
            parameters={
                "theta": {"value": 2.0, "min_value": 0.5, "max_value": 20.0, "step": 0.5, "digits": 1, "color": STATE},
                "sigma": {"value": 1.0, "min_value": 0.1, "max_value": 5.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "n": {"value": 40, "min_value": 5, "max_value": 400, "step": 5, "digits": 0, "color": DATA},
                "f": {"value": 240, "min_value": 200, "max_value": 900, "step": 10, "digits": 0, "color": MODEL},
            },
            notes={
                "th": "camera turn",
                "sg": "pixel noise of the tracks",
                "nn": "tracked columns",
                "ff": "true focal length, pixels",
            },
            theme="light",
        )
    )
    return (bound,)


@app.cell(hide_code=True)
def _(ObservablePlot, bound, mo):
    _v = bound.values
    _f, _s, _n = float(_v["f"]), float(_v["sigma"]), int(_v["n"])
    _degs = np.geomspace(0.25, 20.0, 60)
    _rows = []
    for _d in _degs:
        _rows.append({"deg": float(_d), "pct": 100.0 * focal_sigma(_f, float(_d), _s, _n) / _f, "curve": "exact bound"})
        _rows.append({"deg": float(_d), "pct": 100.0 * focal_sigma_small_turn(_f, float(_d), _s, _n) / _f,
                      "curve": "small-turn formula"})
    spread_pct = 100.0 * focal_sigma(_f, float(_v["theta"]), _s, _n) / _f
    need_1 = turn_for_target(_f, _s, _n, 1.0)
    bound_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["exact bound", "small-turn formula"], range: ["#b45b1b", "#888888"] },
            x: { type: "log", tickFormat: "~g", label: "turn of the camera (degrees)" },
            y: { type: "log", tickFormat: "~g", grid: true, label: "smallest spread of f (% of f)" },
            marks: [
                Plot.ruleY([1], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.ruleX([theta], { stroke: "#246bce" }),
                Plot.line(rows, { x: "deg", y: "pct", stroke: "curve", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "theta": float(_v["theta"])},
        width=620,
        height=280,
    )
    _need = f"{need_1:.2f} degrees" if need_1 is not None else "more than 25 degrees"
    mo.vstack(
        [
            bound,
            bound_plot,
            mo.md(
                rf"""
                At a turn of {_v["theta"]:.1f} degrees the focal length cannot be better than {spread_pct:.3f} % (one standard deviation).
                A spread of 1 % needs a turn of {_need}. The dashed black line marks 1 %.
                The exact curve has small steps: at each step, one more column leaves the image.
                """
            ),
        ],
        gap=0.6,
    )
    return need_1, spread_pct


@app.cell(hide_code=True)
def _(bound, mo, need_1, spread_pct):
    _v = bound.values
    _need = f"{need_1:.2f}" if need_1 is not None else "more than 25"
    mo.md(rf"""
    **Analogy.** You measure the width of a room with a short tape many times. A longer tape gives a better answer.
    A bigger turn is a longer tape for the focal length.

    **Do.** Predict first, then drag to check:

    1. Double the turn. What happens to the spread?
    2. Quadruple $N$. Does the spread fall by half?
    3. Drag $f$ to 900. Does a narrow lens need more turn or less?

    **Observe.** Now the bound is {spread_pct:.3f} % at {_v["theta"]:.1f} degrees with {_v["n"]:.0f} columns.
    A spread of 1 % needs {_need} degrees. The two curves meet for small turns.
    A narrow lens has small $u^2/f$ terms, so it needs a larger turn.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bound = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_bound])
    return (check_bound,)


@app.cell(hide_code=True)
def _(check_bound, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_bound.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the turn has no depth in it": mo.md(r"""
            Why work with angles? The pinhole ties each column to a direction (T1), and a turn shifts directions (T2).
            A point at depth $Z$ in column $u$ has the direction angle $\alpha = \arctan(u/f)$.
            A turn by $\theta$ changes only the direction: the new angle is $\alpha - \theta$.
            The new column is $u' = f\tan(\alpha - \theta)$, and $Z$ cancels.
            Why expand for a small turn? The first-order form shows how far each column moves.
            For a small turn, $\tan(\alpha - \theta) \approx \tan\alpha - \theta\,(1 + \tan^2\alpha)$.
            So $u' - u \approx -\theta\,(f + u^2/f)$.
            The test `test_turn_flow_matches_the_3d_rotation_for_any_depth` turns 3D points and compares.
            """),
            "Derivation: the move fits every focal length": mo.md(r"""
            Why scale everything by one factor? Each new column is a fraction, and a common factor cancels (T3).
            The point is $X = uZ/f$. After the move, $u' = f\,(X - t_x)/(Z - t_z) = (uZ - f t_x)/(Z - t_z)$.
            Put $\hat f = k f$, $\hat Z = k Z$, $\hat t_z = k t_z$ and $\hat t_x = t_x$.
            Then $(u\,kZ - kf\,t_x)/(kZ - k t_z) = u'$. Every track fits, for every $k$.
            The lateral position $\hat X = u\hat Z/\hat f = X$ stays right.
            The test `test_a_wrong_focal_length_explains_any_move_exactly` checks this with a 3D projection.
            """),
            "Derivation: the bound with an unknown turn": mo.md(r"""
            Why not $\sigma/\sqrt{I_{ff}}$? The turn is unknown too, and part of the focal signal looks like a turn.
            The top-left entry of the inverse (T4) removes that part.
            Stack the derivatives of each track $u'_i$ by $f$ and by $\theta$ into $J$. Gaussian noise gives the information $J^\top J/\sigma^2$.
            The inverse of a 2 x 2 matrix has the entry $1/(I_{ff} - I_{f\theta}^2/I_{\theta\theta})$ at the top left.
            The small-turn flow makes the $f$ column proportional to $\theta$. So the bound is proportional to $\sigma/\theta$.
            `test_jacobian_matches_finite_differences` checks $J$. `test_bound_matches_monte_carlo_fits` fits 400 noisy rows.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A dash camera drives straight down a road. Its first focal guess is 20 % too long.
            Can the bundle adjustment repair the guess? How long is the map of a 100 m drive?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            No. A pure forward move fits every focal length, so the tracks cannot correct the guess.
            The metric depth network gets the long focal length and returns depths 20 % too large.
            The map of the drive is then about 120 m long. Lateral positions stay right.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and its derivation.
            Then read Task 5 and Task 11 of the ViPE lesson. Task 11 measures this effect on MuJoCo drone videos.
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
