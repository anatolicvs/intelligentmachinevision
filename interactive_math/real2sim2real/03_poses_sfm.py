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
def measured():
    """Numbers of the kitchen scan, from real2sim2real/results/public_scan_kitchen.json (key in each comment)."""
    return {
        "frames": 25,  # stages["capture.images"].result.frames
        "registered": 24,  # stages["poses.colmap"].result.registered
        "points": 1905,  # stages["poses.colmap"].result.points
        "mean_error_px": 0.35934478819511245,  # stages["poses.colmap"].result.mean_reprojection_error_px
        "focal_px": 808.8805256953618,  # stages["poses.colmap"].result.focal_px
    }


@app.function
def colmap_defaults():
    """COLMAP options that this notebook names: pycolmap 3.12.6, IncrementalPipelineOptions().mapper."""
    return {
        "filter_max_reproj_error": 4.0,  # px: observations with a larger error leave the model
    }


@app.function
def arc_cameras(distance, angles_deg):
    """Cameras on a circle of radius `distance` around the origin, all looking at it.

    OpenCV axes, world x right, y down, z forward. Returns a list of (R_cw, t_cw).
    """
    cams = []
    for a in np.radians(angles_deg):
        c = distance * np.array([math.sin(a), 0.0, -math.cos(a)])
        R_wc = np.array([[math.cos(a), 0.0, -math.sin(a)], [0.0, 1.0, 0.0], [math.sin(a), 0.0, math.cos(a)]])
        cams.append((R_wc.T, -R_wc.T @ c))
    return cams


@app.function
def project(f, R_cw, t_cw, X, cx=0.0, cy=0.0):
    """Pixel of world point X in the camera (R_cw, t_cw): the pinhole of T1, (f x/z + cx, f y/z + cy)."""
    p = R_cw @ np.asarray(X, float) + t_cw
    return np.array([f * p[0] / p[2] + cx, f * p[1] / p[2] + cy])


@app.function
def residuals(dx_mm, dz_mm, distance, f, angles_deg=(-20.0, -10.0, 0.0, 10.0, 20.0)):
    """Reprojection residuals r_k = pi(K, T_k, X_hat) - x_k when the estimate X_hat sits (dx, 0, dz) mm off the point."""
    X = np.zeros(3)
    X_hat = np.array([dx_mm, 0.0, dz_mm]) / 1000.0
    return np.array([project(f, R, t, X_hat) - project(f, R, t, X) for R, t in arc_cameras(distance, angles_deg)])


@app.function
def pixel_angle_deg(error_px, f):
    """The angle that an image error spans: error / f radians, in degrees."""
    return math.degrees(error_px / f)


@app.function
def depth_sigma(Z, b, sigma_d, f):
    """First-order depth error of two parallel cameras: Z = f b / d, so sigma_Z = Z^2 sigma_d / (f b)."""
    return Z * Z * sigma_d / (f * b)


@app.function
def depth_samples(Z, b, sigma_d, f, n=4000, seed=0):
    """Seeded depths f b / (d + e) with the true disparity d = f b / Z and noise e ~ N(0, sigma_d^2)."""
    rng = np.random.default_rng(seed)
    d = f * b / Z + rng.normal(0.0, sigma_d, n)
    return f * b / d[d > 0]


@app.function
def triangulation_angle_deg(Z, b):
    """Angle between the two rays that meet at depth Z on the middle line of a baseline b."""
    return math.degrees(2.0 * math.atan(b / (2.0 * Z)))


@app.function
def midpoint_triangulate(c1, d1, c2, d2):
    """The point closest to two rays c + s d (least squares in s1, s2), as the middle of the shortest link."""
    d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
    A = np.array([[d1 @ d1, -d1 @ d2], [d1 @ d2, -d2 @ d2]])
    rhs = np.array([(c2 - c1) @ d1, (c2 - c1) @ d2])
    s1, s2 = np.linalg.solve(A, rhs)
    return 0.5 * ((c1 + s1 * d1) + (c2 + s2 * d2))


@app.function
def similarity(s, theta_deg, tx):
    """A similarity y = s R x + t: R turns about the vertical axis (y, down), t shifts along x."""
    a = math.radians(theta_deg)
    R = np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])
    return s, R, np.array([tx, 0.0, 0.0])


@app.function
def demo_scene():
    """Three cameras (centre, R_wc) and six points of a small seeded scene, world x right, y down, z forward."""
    rng = np.random.default_rng(4)
    points = np.column_stack([rng.uniform(-0.6, 0.6, 6), rng.uniform(-0.2, 0.2, 6), rng.uniform(1.6, 2.4, 6)])
    cams = []
    for cx in (-0.8, 0.0, 0.8):
        c = np.array([cx, 0.0, 0.0])
        z = np.array([-0.4 * cx, 0.0, 2.0])
        z /= np.linalg.norm(z)
        x = np.cross([0.0, 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        cams.append((c, np.stack([x, np.cross(z, x), z], axis=1)))
    return cams, points


@app.function
def scene_pixels(cams, points, f):
    """All pixels: one row for each (camera, point) pair."""
    return np.array([project(f, R_wc.T, -R_wc.T @ c, X) for c, R_wc in cams for X in points])


@app.function
def transform_scene(cams, points, s, R, t):
    """Apply y = s R x + t to points and camera centres; camera rotations turn with R."""
    return [(s * R @ c + t, R @ R_wc) for c, R_wc in cams], points @ (s * R).T + t


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the reprojection residual of one observation?",
         "r = pi(K, T, X) - x: the predicted pixel of the 3D point minus the pixel where the photo shows the feature."),
        ("What does bundle adjustment minimize?",
         "The sum of squared reprojection residuals over all observations, by moving poses and points together."),
        ("How does the depth error of two parallel cameras grow with depth Z and baseline b?",
         "$\\sigma_{Z}$ = $Z^{2}$ $\\sigma_{d}$ / (f b): with the square of the depth, and inversely with the baseline."),
        ("Why does structure from motion return no metres?",
         "Scale points and camera centres by s: every camera point scales by s, and X/Z keeps every pixel."),
        ("How many numbers of the world can SfM never fix from photos alone?",
         "Seven: one scale, three for the rotation, three for the shift. A similarity keeps every pixel."),
        ("What did COLMAP report on the kitchen photos?",
         "24 of 25 photos registered, 1905 points, mean reprojection error 0.359 px (public_scan_kitchen.json)."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Pinhole: divide by depth",
         "The pinhole model maps a camera point (X, Y, Z) with Z > 0 to the pixel (f X/Z + cx, f Y/Z + cy)."),
        ("T2", "Least squares: sum of squares",
         "Least squares picks the parameters that make the sum of squared residuals smallest."),
        ("T3", "Two lines meet once",
         "Two distinct straight lines meet in at most one point."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("R", "Residual: predicted minus seen pixel", ["T1"]),
        ("M", "Mean residual grades the fit", ["R", "T2"]),
        ("D", "Depth error grows with distance squared", ["T1", "T3"]),
        ("L", "Scaled scene, same pixels", ["T1"]),
        ("G", "Read the COLMAP result", ["M", "D", "L"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A point moves from 2 m to 4 m ahead of a camera, at the same sideways offset. "
                    "What happens to its pixel distance from the principal point?",
         "It halves", ["It doubles", "It stays the same", "It shrinks to a quarter"],
         "The pinhole divides the offset by the depth (T1): twice the depth, half the distance. "
         "A quarter would need the square of the depth. "
         "If this was new, read [Cameras and frames](02_cameras_frames.py), section 1."),
        ("footing", "A fit has many residuals. What does least squares make smallest?",
         "The sum of the squared residuals",
         ["The largest single residual", "The plain sum of the residuals", "The count of residuals above a limit"],
         "Least squares minimizes the sum of squares (T2). The plain sum lets positive and negative residuals cancel. "
         "If this was new, read [Least squares, Gauss-Newton and gradient descent](../foundations/07_least_squares.py), section 1."),
        (1, "The point estimate slides along the optical axis of the middle camera. What does that camera see?",
         "No residual at all", ["A residual that grows with the slide",
                                "The largest residual of all cameras", "A residual of half the slide"],
         "The estimate stays on the ray of that camera, so it projects to the same pixel (T1). "
         "Only the side cameras see the slide. One photo cannot measure depth."),
        (1, "COLMAP reports a mean error of 0.359 px at f = 808.9 px. Which angle does that span?",
         "0.025 degrees", ["0.25 degrees", "0.36 degrees", "2.5 degrees"],
         "An image error e spans e / f radians: 0.359 / 808.9 = 0.00044 rad = 0.025 degrees. "
         "The answer 0.36 degrees reads pixels as degrees."),
        (2, "You double the depth Z and keep the baseline. What happens to the depth error?",
         "It grows 4 times", ["It doubles", "It stays the same", "It halves"],
         "$\\sigma_{Z}$ = $Z^{2}$ $\\sigma_{d}$ / (f b) holds the square of the depth. Twice the depth gives 4 times the error. "
         "Doubling is the first-power guess."),
        (2, "Which change halves the depth error of a point 3 m away?",
         "Double the baseline", ["Halve the baseline", "Double the depth", "Halve the focal length"],
         "The baseline b sits in the denominator of $Z^{2}$ $\\sigma_{d}$ / (f b). A shorter baseline makes the rays almost parallel."),
        (3, "You scale every point and every camera centre of an SfM result by 10. How do the pixels change?",
         "They stay the same", ["They move 10 times farther out", "They move 10 times closer in",
                                "They shift by 10 pixels"],
         "Every camera point scales by 10, and the pinhole divides X by Z (T1). The 10 cancels. "
         "So SfM cannot see the scale."),
        (3, "How many numbers can a similarity change in an SfM result without changing any pixel?",
         "7", ["6", "3", "1"],
         "One scale, three for the rotation and three for the shift. The answer 6 forgets the scale."),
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
def test_residual_is_zero_at_the_truth():
    # By hand: the estimate equals the point, so every camera predicts the observed pixel.
    assert np.abs(residuals(0.0, 0.0, 2.0, 800.0)).max() < 1e-12
    # A slide along the axis of the middle camera (angle 0) leaves its residual at 0, not the others.
    r = residuals(0.0, 50.0, 2.0, 800.0)
    assert abs(r[2, 0]) < 1e-12 and abs(r[0, 0]) > 1.0


@app.function
def test_midpoint_triangulation_recovers_the_point():
    # Two noise-free rays through one point (T3) must give that point. Seeded: deterministic.
    rng = np.random.default_rng(5)
    for _ in range(20):
        X = rng.uniform(-1, 1, 3) + [0, 0, 4]
        c1, c2 = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
        assert np.allclose(midpoint_triangulate(c1, X - c1, c2, X - c2), X, atol=1e-9)


@app.function
def test_depth_error_matches_monte_carlo():
    # 200,000 seeded draws at Z = 3 m, b = 0.3 m, sigma_d = 0.5 px, f = 808.9 px: disparity 80.9 px.
    # The sample standard deviation has a relative standard error of 1/sqrt(2n) = 0.16 %. The bias of the
    # first-order formula is about (sigma_d/d)^2 = 4e-5. A 3 % tolerance fails a correct formula with p < 1e-9.
    Z, b, sd, f = 3.0, 0.3, 0.5, 808.88
    z = depth_samples(Z, b, sd, f, n=200_000, seed=6)
    assert abs(float(np.std(z)) / depth_sigma(Z, b, sd, f) - 1.0) < 0.03


@app.function
def test_depth_error_by_finite_difference():
    # Central difference of Z(d) = f b / d: dZ/dd = -f b / d^2 = -Z^2 / (f b).
    f, b = 808.88, 0.2
    for Z in (0.5, 2.0, 6.0):
        d, h = f * b / Z, 1e-4
        slope = (f * b / (d + h) - f * b / (d - h)) / (2 * h)
        assert abs(abs(slope) - depth_sigma(Z, b, 1.0, f)) < 1e-6 * depth_sigma(Z, b, 1.0, f)


@app.function
def test_reprojection_is_invariant_under_a_similarity():
    # Pixels of the scene before and after y = s R x + t, for seeded similarities: equal to round-off.
    cams, pts = demo_scene()
    base = scene_pixels(cams, pts, 808.88)
    rng = np.random.default_rng(7)
    for _ in range(10):
        s, R, t = similarity(rng.uniform(0.1, 10), rng.uniform(-180, 180), rng.uniform(-5, 5))
        c2, p2 = transform_scene(cams, pts, s, R, t)
        assert np.abs(scene_pixels(c2, p2, 808.88) - base).max() < 1e-8


@app.function
def test_measured_numbers_agree():
    # Relations inside the results file and COLMAP: registered photos are a subset of the frames; COLMAP drops
    # observations above filter_max_reproj_error, so the mean error of the kept points lies below it.
    m, c = measured(), colmap_defaults()
    assert m["registered"] <= m["frames"] and m["points"] > 0
    assert 0.0 < m["mean_error_px"] < c["filter_max_reproj_error"]


@app.function
def test_quiz_answers():
    # Footing: offset 1 m at 2 m and at 4 m: 400 px and 200 px at f = 800.
    K = 800.0
    assert abs(K * 1.0 / 4.0 / (K * 1.0 / 2.0) - 0.5) < 1e-12
    # Section 1: 0.359 px at 808.9 px is 0.0254 degrees.
    assert abs(pixel_angle_deg(measured()["mean_error_px"], measured()["focal_px"]) - 0.025) < 0.001
    # Section 2: twice the depth gives 4 times the error; twice the baseline halves it.
    assert abs(depth_sigma(6, 0.3, 0.5, 800) / depth_sigma(3, 0.3, 0.5, 800) - 4.0) < 1e-12
    assert abs(depth_sigma(3, 0.6, 0.5, 800) / depth_sigma(3, 0.3, 0.5, 800) - 0.5) < 1e-12
    # Section 3: scale by 10 keeps the pixels; a similarity has 1 + 3 + 3 = 7 numbers.
    cams, pts = demo_scene()
    s, R, t = similarity(10.0, 0.0, 0.0)
    assert np.abs(scene_pixels(*transform_scene(cams, pts, s, R, t), 800.0) - scene_pixels(cams, pts, 800.0)).max() < 1e-8
    assert 1 + 3 + 3 == 7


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
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Poses from photos: reprojection error, triangulation and the lost scale

    A public scan has photos and nothing else: no poses, no depth, no metres.
    Structure from motion (SfM) finds the camera poses and a cloud of 3D points from the photos alone.
    This notebook explains what its output means: the error number, the depth error, and the missing scale.

    | Where this idea lives in the repository | File |
    |---|---|
    | COLMAP poses plugin | [`real2sim2real/plugins/poses_colmap.py`](../../real2sim2real/plugins/poses_colmap.py) |
    | Plugin defaults (`poses.colmap`) | [`real2sim2real/plugins.yaml`](../../real2sim2real/plugins.yaml) |
    | Pinhole projection | [`real2sim2real/core/frames.py`](../../real2sim2real/core/frames.py) |
    | Kitchen scan numbers | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json) |

    How COLMAP finds matches and grows its model is the topic of [COLMAP structure from motion](21_colmap_sfm.py).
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
    _m = measured()
    mo.md(rf"""
    ## 1. The reprojection residual

    COLMAP grades its whole result with one number, the mean reprojection error. What does it measure?
    Take a 3D point $X$ and a camera pose $T$. The pinhole (T1) predicts a pixel $\pi(K, T, X)$.
    The photo shows the feature at the pixel $x$. The residual is the 2D gap $r = \pi(K, T, X) - x$, in pixels.
    Bundle adjustment moves all poses and points to make $\sum \lVert r \rVert^2$ smallest (T2).
    This is equation 1 of Schönberger and Frahm, "Structure-from-Motion Revisited", CVPR 2016, there with a robust loss on each term.
    On the kitchen photos COLMAP registered {_m["registered"]} of {_m["frames"]} photos.
    It kept {_m["points"]} points with a mean error of {_m["mean_error_px"]:.3f} px.

    In the widget, five cameras look at one point from a circle. The estimate $\hat X$ sits a few millimetres off.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    resid = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r_k &= \pi(K, T_k, \hat X) - x_k \\[4pt]"
                r"\hat X &= X + (\note{dx}{\tangle{dx}},\ 0,\ \note{dz}{\tangle{dz}})\ \text{mm} \\[4pt]"
                r"\lVert c_k - X \rVert &= \note{dd}{\tangle{D}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "dx": {"value": 1.0, "min_value": -10, "max_value": 10, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "dz": {"value": 0.0, "min_value": -40, "max_value": 40, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
                "D": {"value": 2.0, "min_value": 0.5, "max_value": 6, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={
                "dx": "sideways error",
                "dz": "depth error",
                "dd": "camera distance to the point",
            },
            theme="light",
        )
    )
    return (resid,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, resid):
    _v = resid.values
    _m = measured()
    _angles = (-20.0, -10.0, 0.0, 10.0, 20.0)
    _r = residuals(_v["dx"], _v["dz"], _v["D"], _m["focal_px"], _angles)
    mean_resid = float(np.mean(np.linalg.norm(_r, axis=1)))
    _rows = [{"camera": f"{a:+.0f} deg", "r": float(r[0])} for a, r in zip(_angles, _r)]
    resid_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: names, label: "camera position on the circle" },
            y: { grid: true, label: "residual r (px)", domain: [-lim, lim] },
            marks: [
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.ruleY([kitchen, -kitchen], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.barY(rows, { x: "camera", y: "r", fill: "#b45b1b" }),
            ],
        })
        """,
        variables={"rows": _rows, "names": [row["camera"] for row in _rows], "kitchen": _m["mean_error_px"],
                   "lim": max(1.0, 1.15 * float(np.abs(_r).max()))},
        width=560,
        height=260,
    )
    mo.vstack(
        [
            resid,
            resid_plot,
            mo.md(
                rf"""
                Orange bars: the horizontal residual of each camera. Dashed lines: the kitchen mean, ±{_m["mean_error_px"]:.3f} px.
                Mean $\lVert r \rVert$ here: {mean_resid:.3f} px at $f = {_m["focal_px"]:.1f}$ px.
                The middle camera sees {abs(_r[2, 0]):.3f} px.
                """
            ),
        ],
        gap=0.6,
    )
    return (mean_resid,)


@app.cell(hide_code=True)
def _(mean_resid, mo, resid):
    _v = resid.values
    _m = measured()
    _ang = pixel_angle_deg(_m["mean_error_px"], _m["focal_px"])
    mo.md(rf"""
    **Analogy.** Five friends point at a ball from around a table. If you hide the ball off the spot, each finger misses by a different amount.
    The friend who looks along the miss sees no miss at all.

    **Do.** Predict first, then drag to check:

    1. Set $dx$ to 0 and drag $dz$. Which camera keeps a zero bar?
    2. Double the distance $D$. What happens to the bars for the same $dx$?
    3. Find a $dx$ that matches the kitchen mean at $D = 2$ m.

    **Observe.** Now the mean residual is {mean_resid:.3f} px. A pixel error is an angle: error divided by $f$.
    The kitchen mean {_m["mean_error_px"]:.3f} px spans {_ang:.4f} degrees.
    At the widget distance of {_v["D"]:.1f} m that angle spans {1000 * _v["D"] * math.radians(_ang):.2f} mm sideways.
    A depth error shows up only in cameras that look from the side. That is why the next section needs a second viewpoint.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_resid = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_resid])
    return (check_resid,)


@app.cell(hide_code=True)
def _(check_resid, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_resid.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Triangulation: the baseline sets the depth error

    Section 1 showed it: one photo fixes a ray, not a depth. A second photo from another centre gives a second ray.
    Two distinct lines meet in at most one point (T3), so the crossing fixes the point.
    But each pixel carries noise, so each ray tilts a little. How far does the crossing move?
    Take two parallel cameras a baseline $b$ apart. The disparity $d$ is the pixel shift of the point between the photos.
    The pinhole (T1) gives $d = f\,b/Z$, so $Z = f\,b/d$.
    A disparity error $\sigma_d$ moves the depth by $\lvert dZ/dd \rvert\,\sigma_d = Z^2 \sigma_d/(f\,b)$.
    [Stereo depth](../robotics/23_stereo_depth.py) derives this square law for a stereo camera in more depth.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    tri = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\sigma_Z \approx \frac{\note{zz}{\tangle{Z}}^2 \cdot \note{sd}{\tangle{sd}}}"
                r"{f \cdot \note{bb}{\tangle{b}}}"
            ),
            parameters={
                "Z": {"value": 2.0, "min_value": 0.3, "max_value": 8, "step": 0.1, "digits": 1, "color": STATE},
                "sd": {"value": 0.5, "min_value": 0.05, "max_value": 3, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "b": {"value": 0.20, "min_value": 0.02, "max_value": 1.5, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={
                "zz": "depth of the point (m)",
                "sd": "disparity noise (px)",
                "bb": "baseline between the cameras (m)",
            },
            theme="light",
        )
    )
    return (tri,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tri):
    _v = tri.values
    _f = measured()["focal_px"]
    sigma_z = depth_sigma(_v["Z"], _v["b"], _v["sd"], _f)
    _z = depth_samples(_v["Z"], _v["b"], _v["sd"], _f, n=4000, seed=1)
    _lo, _hi = _v["Z"] - 4 * sigma_z, _v["Z"] + 4 * sigma_z
    # Half the width of the middle 68 % of the draws: equals sigma for a normal law and stays finite in a long tail.
    mc_sigma = 0.5 * float(np.percentile(_z, 84.13) - np.percentile(_z, 15.87))
    _counts, _bins = np.histogram(_z, bins=40, range=(_lo, _hi))
    _width = (_hi - _lo) / 40
    _bars = [{"x1": float(a), "x2": float(b), "y": float(c) / len(_z)} for a, b, c in zip(_bins[:-1], _bins[1:], _counts)]
    _xs = np.linspace(_lo, _hi, 121)
    _pdf = np.exp(-0.5 * ((_xs - _v["Z"]) / sigma_z) ** 2) / (sigma_z * math.sqrt(2 * math.pi))
    hist_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "triangulated depth (m)", domain: [lo, hi] },
            y: { grid: true, label: "share of the draws in each bin" },
            marks: [
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "y", fill: "#246bce", fillOpacity: 0.35 }),
                Plot.line(curve, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"bars": _bars,
                   "curve": [{"x": float(a), "y": float(b * _width)} for a, b in zip(_xs, _pdf)],
                   "lo": _lo, "hi": _hi},
        width=330,
        height=260,
    )
    _zz = np.linspace(0.3, 8.0, 78)
    _curve = [{"Z": float(z), "s": 100 * depth_sigma(z, _v["b"], _v["sd"], _f)} for z in _zz]
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "depth Z (m)" },
            y: { grid: true, label: "depth error (cm)", type: "log", tickFormat: "~g" },
            marks: [
                Plot.line(curve, { x: "Z", y: "s", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(now, { x: "Z", y: "s", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"curve": _curve, "now": [{"Z": _v["Z"], "s": 100 * sigma_z}]},
        width=330,
        height=260,
    )
    mo.vstack(
        [
            tri,
            mo.hstack([hist_plot, curve_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: 4000 seeded noisy disparities give 4000 depths (blue). The black curve is the normal law with $\sigma_Z$ of the formula.
                Right: the formula over all depths for this baseline, on a log scale. The blue dot is the widget depth.
                Formula: $\sigma_Z = {100 * sigma_z:.2f}$ cm. Monte Carlo: {100 * mc_sigma:.2f} cm, half the width of the middle 68 % of the draws.
                """
            ),
        ],
        gap=0.6,
    )
    return mc_sigma, sigma_z


@app.cell(hide_code=True)
def _(mc_sigma, mo, sigma_z, tri):
    _v = tri.values
    _f = measured()["focal_px"]
    _d = _f * _v["b"] / _v["Z"]
    mo.md(rf"""
    **Analogy.** Two people far apart can judge the distance to a tree by where they point. Two people side by side point almost the same way.
    A small aim error then moves the crossing far.

    **Do.** Predict first, then drag to check:

    1. Double $Z$. By what factor does $\sigma_Z$ grow?
    2. Shrink $b$ to 0.05 m. Does the histogram stay symmetric?
    3. Find the baseline that keeps $\sigma_Z$ below 1 cm at 4 m.

    **Observe.** The disparity is {_d:.1f} px and the rays cross at {triangulation_angle_deg(_v["Z"], _v["b"]):.2f} degrees.
    Formula {100 * sigma_z:.2f} cm, Monte Carlo {100 * mc_sigma:.2f} cm.
    The two agree while $\sigma_d$ is small against $d$. With a short baseline the far side of the histogram grows a tail.
    A depth from a tiny angle is not trustworthy; COLMAP drops such points (see [COLMAP structure from motion](21_colmap_sfm.py)).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_tri = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_tri])
    return (check_tri,)


@app.cell(hide_code=True)
def _(check_tri, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_tri.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The lost scale

    Sections 1 and 2 used metres. But COLMAP sees only pixels. Can it find the metres?
    Scale all points and all camera centres by $s$, turn them by $R$ and shift them by $t$.
    Each camera point becomes $s$ times the old one: $X_c' = s\,X_c$. The pinhole divides $X$ by $Z$ (T1), and the $s$ cancels.
    So every pixel and every residual stays. Seven numbers stay free: one scale, three angles, three shifts.
    COLMAP has to pick them. Its world has no metres and no known up direction.
    The plugin says so: `metric: false` and `world: unknown` in cameras.json (poses_colmap.py, lines 73 to 75).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    gauge = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"X' &= \note{ss}{\tangle{s}}\cdot R(\note{th}{\tangle{th}}^\circ)\,X + (\note{tx}{\tangle{tx}},\ 0,\ 0) \\[4pt]"
                r"c' &= s\,R\,c + t"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 1.6, "min_value": 0.2, "max_value": 3, "step": 0.05, "digits": 2, "color": MODEL},
                "th": {"value": 25.0, "min_value": -180, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
                "tx": {"value": 1.0, "min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={
                "ss": "scale of the whole scene",
                "th": "turn of the whole scene",
                "tx": "shift of the whole scene",
            },
            theme="light",
        )
    )
    return (gauge,)


@app.cell(hide_code=True)
def _(ObservablePlot, gauge, mo):
    _v = gauge.values
    _f = measured()["focal_px"]
    _cams, _pts = demo_scene()
    _s, _R, _t = similarity(_v["s"], _v["th"], _v["tx"])
    _cams2, _pts2 = transform_scene(_cams, _pts, _s, _R, _t)
    pixel_change = float(np.abs(scene_pixels(_cams2, _pts2, _f) - scene_pixels(_cams, _pts, _f)).max())

    def _rays(cams, pts, tag):
        return [{"x1": float(c[0]), "y1": float(c[2]), "x2": float(p[0]), "y2": float(p[2]), "scene": tag}
                for c, _ in cams for p in pts]

    def _dots(arr, tag):
        return [{"x": float(p[0]), "y": float(p[2]), "scene": tag} for p in arr]

    _all = np.vstack([_pts, _pts2, [c for c, _ in _cams], [c for c, _ in _cams2]])[:, [0, 2]]
    _mid = 0.5 * (_all.min(axis=0) + _all.max(axis=0))
    _half = 0.6 * float((_all.max(axis=0) - _all.min(axis=0)).max()) + 0.3

    gauge_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [mid[0] - half, mid[0] + half], grid: true, label: "x" },
            y: { domain: [mid[1] - half, mid[1] + half], grid: true, label: "z" },
            color: { legend: true, domain: ["SfM result", "turned, scaled, shifted"], range: ["#888888", "#246bce"] },
            marks: [
                Plot.link(rays, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "scene", strokeOpacity: 0.35 }),
                Plot.dot(pts, { x: "x", y: "y", fill: "scene", r: 3.5 }),
                Plot.dot(cams, { x: "x", y: "y", fill: "scene", r: 6, symbol: "triangle" }),
            ],
        })
        """,
        variables={
            "rays": _rays(_cams, _pts, "SfM result") + _rays(_cams2, _pts2, "turned, scaled, shifted"),
            "pts": _dots(_pts, "SfM result") + _dots(_pts2, "turned, scaled, shifted"),
            "cams": _dots([c for c, _ in _cams], "SfM result") + _dots([c for c, _ in _cams2], "turned, scaled, shifted"),
            "mid": [float(_mid[0]), float(_mid[1])], "half": _half,
        },
        width=420,
        height=420,
    )
    _w0 = float(np.linalg.norm(_cams[2][0] - _cams[0][0]))
    mo.vstack(
        [
            gauge,
            gauge_plot,
            mo.md(
                rf"""
                Top view. Triangles: cameras. Dots: points. Lines: the rays from each camera to each point.
                The outer cameras stand {_w0:.2f} units apart in the gray scene and {_s * _w0:.2f} units in the blue one.
                The largest pixel change over all 18 camera-point pairs is {pixel_change:.1e} px: round-off only.
                """
            ),
        ],
        gap=0.6,
    )
    return (pixel_change,)


@app.cell(hide_code=True)
def _(gauge, mo, pixel_change):
    _v = gauge.values
    mo.md(rf"""
    **Analogy.** A photo of a toy car and a photo of a real car can look the same. The photo alone does not tell the size.

    **Do.** Predict first, then drag to check:

    1. Drag $s$ from 0.2 to 3. Does any pixel move?
    2. Turn the scene by 180 degrees. Do the cameras still see the points?
    3. Which drag would change the pixels? None of these three: try to find one.

    **Observe.** The blue scene is {_v["s"]:.2f} times the size of the gray one, turned by {_v["th"]:.0f} degrees.
    The pixels differ by at most {pixel_change:.1e} px.
    Photos alone fix the shape of the scene, never its size or its place.
    The metric stage brings in the metres from outside: ARKit poses or a depth network ([The metric world](04_metric_world.py)).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gauge = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_gauge])
    return (check_gauge,)


@app.cell(hide_code=True)
def _(check_gauge, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_gauge.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: a slide along a ray costs nothing in that camera": mo.md(r"""
            Why can one photo not see depth? Points on one ray differ only by a factor: $X_c$ and $\lambda X_c$.
            The pinhole divides $X$ and $Y$ by $Z$ (T1), so the factor cancels and the pixel stays.
            Bundle adjustment therefore needs residuals from cameras that look from the side (T2).
            The test `test_residual_is_zero_at_the_truth` checks the zero residual of the middle camera.
            """),
            "Derivation: the depth error of two parallel cameras": mo.md(r"""
            Why the square of the depth? The disparity is $d = f\,b/Z$ (T1, applied in both cameras).
            So $Z = f\,b/d$ and $dZ/dd = -f\,b/d^2 = -Z^2/(f\,b)$.
            A small error $\sigma_d$ moves the depth by $Z^2\sigma_d/(f\,b)$ to first order.
            Far points have a small $d$, and a fixed pixel error is a large share of it.
            The tests `test_depth_error_by_finite_difference` and `test_depth_error_matches_monte_carlo` check both steps.
            The midpoint of the shortest link between two rays generalizes this to any two cameras (T3); `test_midpoint_triangulation_recovers_the_point` checks it.
            """),
            "Derivation: why a similarity keeps every pixel": mo.md(r"""
            Why exactly seven free numbers? A camera point is $X_c = R_{wc}^\top (X - c)$.
            After $X' = s R X + t$, $c' = s R c + t$ and $R_{wc}' = R\,R_{wc}$:
            $X_c' = R_{wc}^\top R^\top\, s R\,(X - c) = s\,X_c$.
            The pinhole divides by $Z$ (T1), so the pixel stays. A similarity has 1 + 3 + 3 = 7 numbers.
            The test `test_reprojection_is_invariant_under_a_similarity` checks ten seeded similarities.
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

            **Teach back.** A friend says: "COLMAP reports 0.36 px, so the kitchen model is accurate to a fraction of a millimetre."
            What is right and what is wrong in that sentence? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Right: the rays agree to about 0.025 degrees on average. Wrong: SfM has no metres, so no millimetre follows (section 3).
            Also, the depth error grows with the square of the distance (section 2). A small residual does not show that error.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 3 and the third derivation.
            For the least-squares view of many poses, read [Pose-graph SLAM as least squares](../robotics/11_pose_graph.py).
            For pose from 2D-3D matches with outliers, read [Motion from stereo points](../robotics/25_ransac_pnp.py).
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
