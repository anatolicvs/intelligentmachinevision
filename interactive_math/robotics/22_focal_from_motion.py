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
         "The edge moves (1 + u^2/f^2) times as far as the centre, and that ratio fixes f."),
        ("Why can a pure forward or sideways move not show the focal length?",
         "u2 = (uZ - f t_x) / (Z - t_z). The depths are unknown, so k f, k Z, k t_z and t_x explain the same tracks "
         "for every k."),
        ("A metric depth network gets a focal length 20 % too long. What happens to a forward flight?",
         "Every depth grows by 20 %, so the forward path grows by 20 %. Lateral positions stay right, because X = uZ/f."),
        ("A metric depth network gets a focal length 20 % too long. What happens to a sideways flight?",
         "The path keeps its true size: f t_x / Z stays the same when f and Z both grow by k. The depth map is still 20 % too deep."),
        ("How does the best possible focal error scale with the turn and the pixel noise?",
         "sigma_f is proportional to sigma / theta for small turns: twice the turn, half the error."),
        ("Where does ViPE give the focal length to its metric depth network?",
         "vipe/priors/depth/moge.py L147-L164: MoGe-2 gets fov_x from the current focal length."),
    ]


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


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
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
    mo.md(r"""
    ## 1. A turn shows the focal length

    Turn the camera by $\theta$. A pixel at angle $\arctan(u/f)$ from the axis then sits at angle $\arctan(u/f) - \theta$.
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
    mo.md(r"""
    ## 2. A move hides the focal length, and a depth network turns it into a size error

    Move the camera by $t_x$ to the side and $t_z$ forward, with no turn. A point at column $u$ and depth $Z$
    sits at $X = uZ/f$. The new column is $u' = (uZ - f\,t_x)/(Z - t_z)$.
    Multiply $f$, every $Z$ and $t_z$ by the same factor $k$. The column $u'$ stays the same.
    So the tracks cannot tell $f$ from $k f$.

    A metric depth network, such as MoGe-2 in ViPE, needs the focal length to turn image size into metres.
    With a guess $k f$, it returns depths $k Z$. The forward move then grows by $k$, and the side move stays.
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
    mo.md(r"""
    ## 3. How much turn is enough

    Pixel noise $\sigma$ limits every estimate. The Cramér-Rao bound gives the smallest possible spread of $\hat f$.
    The turn is unknown too, so the bound uses the Schur complement of the information matrix $I = J^\top J$.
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
    mo.accordion(
        {
            "Derivation: the turn has no depth in it": mo.md(r"""
            A point at depth $Z$ in column $u$ has the direction angle $\alpha = \arctan(u/f)$.
            A turn by $\theta$ changes only the direction: the new angle is $\alpha - \theta$.
            The new column is $u' = f\tan(\alpha - \theta)$, and $Z$ cancels.
            For a small turn, $\tan(\alpha - \theta) \approx \tan\alpha - \theta\,(1 + \tan^2\alpha)$.
            So $u' - u \approx -\theta\,(f + u^2/f)$.
            The test `test_turn_flow_matches_the_3d_rotation_for_any_depth` turns 3D points and compares.
            """),
            "Derivation: the move fits every focal length": mo.md(r"""
            The point is $X = uZ/f$. After the move, $u' = f\,(X - t_x)/(Z - t_z) = (uZ - f t_x)/(Z - t_z)$.
            Put $\hat f = k f$, $\hat Z = k Z$, $\hat t_z = k t_z$ and $\hat t_x = t_x$.
            Then $(u\,kZ - kf\,t_x)/(kZ - k t_z) = u'$. Every track fits, for every $k$.
            The lateral position $\hat X = u\hat Z/\hat f = X$ stays right.
            The test `test_a_wrong_focal_length_explains_any_move_exactly` checks this with a 3D projection.
            """),
            "Derivation: the bound with an unknown turn": mo.md(r"""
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
            No. A pure forward move fits every focal length, so the guess stays.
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
