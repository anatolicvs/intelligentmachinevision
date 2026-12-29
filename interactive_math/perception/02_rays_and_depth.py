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
def focal_px(fov, n_pixels):
    """Focal length in pixels from the angle of view (degrees) across n_pixels."""
    return n_pixels / (2.0 * math.tan(math.radians(fov) / 2.0))


@app.function
def pixel_ray(u, v, f, cx, cy):
    """Direction of the ray of pixel (u, v) in the camera frame (x right, y down, z forward), scaled to z = 1."""
    return np.array([(u - cx) / f, (v - cy) / f, 1.0])


@app.function
def stretch(r, f):
    """Length of the ray per metre of z-depth, for a pixel r pixels away from the image centre: sqrt(1 + (r/f)^2)."""
    return np.sqrt(1.0 + (np.asarray(r, dtype=float) / f) ** 2)


@app.function
def point_from_z(u, v, z, f, cx, cy):
    """The 3D point of a pixel with z-depth z."""
    return z * pixel_ray(u, v, f, cx, cy)


@app.function
def point_from_range(u, v, t, f, cx, cy):
    """The 3D point of a pixel with the distance t along the ray."""
    ray = pixel_ray(u, v, f, cx, cy)
    return t * ray / np.linalg.norm(ray)


@app.function
def mixup_error(r, f, z):
    """Distance in metres between the true point and the point from a range that is read as z-depth."""
    s = stretch(r, f)
    return (s - 1.0) * s * z


@app.function
def safe_radius(f, z, margin):
    """The pixel radius at which mixup_error reaches `margin` metres: s^2 - s = margin / z."""
    s = (1.0 + math.sqrt(1.0 + 4.0 * margin / z)) / 2.0
    return f * math.sqrt(s * s - 1.0)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Which direction does the ray of pixel (u, v) have?",
         "((u - $c_{x}$)/f, (v - $c_{y}$)/f, 1) in the camera frame. Every point that the pixel can show lies on it."),
        ("You know the z-depth Z of a pixel. Where is the 3D point?",
         "Z times ((u - $c_{x}$)/f, (v - $c_{y}$)/f, 1)."),
        ("How do the distance along the ray t and the z-depth Z of a pixel relate?",
         "t = Z sqrt(1 + (r/f)${}^{2}$), where r is the pixel distance from the image centre."),
        ("A flat wall faces the camera. What shape appears if you read ray distances as z-depths?",
         "A bowl: the centre is right, and the edges bend away from the camera."),
        ("Where in the image does a mix-up of the two depths do no harm?",
         "At the image centre. The error grows roughly with the square of the distance from the centre."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Pinhole projection",
         "A pinhole camera draws the point (X, Y, Z) at u = $c_{x}$ + f X / Z and v = $c_{y}$ + f Y / Z."),
        ("T2", "Pythagoras",
         "In a right-angled triangle, the square of the long side is the sum of the squares of the other two."),
        ("T3", "Scaling stays on the line",
         "Every positive multiple of a direction lies on the same ray from the origin."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("R", "A pixel is a ray", ["T1", "T3"]),
        ("D", "Two depths, one stretch factor", ["R", "T2"]),
        ("G", "Error of a grasp point", ["R", "D"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "f is 500 pixels. A point sits 0.2 m to the right at a depth of 1 m. How far right of the centre is its pixel?",
         "100 pixels", ["500 pixels", "2,500 pixels", "20 pixels"],
         "The offset is f X / Z = 500 times 0.2. "
         "If this was new, read [The pinhole camera](01_pinhole_camera.py), section 3."),
        ("footing", "A right-angled triangle has short sides of 3 m and 4 m. How long is the long side?",
         "5 m", ["7 m", "3.5 m", "25 m"],
         "The root of 9 + 16 is 5. The answer 7 adds the sides, and 25 forgets the root."),
        (1, "A pixel sits 250 pixels right of the centre, and f is 500. The z-depth is 2 m. How far right is the point?",
         "1 m", ["0.5 m", "2 m", "4 m"],
         "The ray gains 250/500 = 0.5 m to the right per metre of depth, so 2 m of depth give 1 m."),
        (1, "One color image, no depth. What does a single pixel tell you about its 3D point?",
         "The ray on which it lies", ["Its exact position", "Its distance but not its direction", "Nothing at all"],
         "All points on the ray share the pixel. The direction is known, and the distance is the missing number."),
        (2, "A flat wall is 1 m in front of a camera with a 90 degree view. What is the ray distance at the left or right edge?",
         "1.41 m", ["1 m", "2 m", "1.22 m"],
         "At 45 degrees the ray is the diagonal of a square with side 1, so its length is the root of 2. "
         "The z-depth stays 1 m there."),
        (2, "Which camera suffers most if the code mixes up the two depths?",
         "A camera with a wide view", ["A camera with a narrow view", "A camera with more pixels and the same view"],
         "The stretch factor uses r/f, the tangent of the angle to the axis. More pixels raise r and f together."),
        (3, "The code reads ray distances as z-depths. Where does the hand end up for an object near the edge?",
         "Behind the object, on the same ray", ["In front of the object, on the same ray",
                                               "Beside the object, at the right depth"],
         "The ray distance is the larger number, so the point slides outwards along its ray. The direction stays right."),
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
def test_back_projection_inverts_the_projection():
    rng = np.random.default_rng(2)
    f, cx, cy = 520.0, 320.0, 240.0
    for _ in range(100):
        p = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.3, 4.0)])
        u, v = cx + f * p[0] / p[2], cy + f * p[1] / p[2]
        assert np.allclose(point_from_z(u, v, p[2], f, cx, cy), p, atol=1e-12)
        assert np.allclose(point_from_range(u, v, float(np.linalg.norm(p)), f, cx, cy), p, atol=1e-12)


@app.function
def test_stretch_is_one_over_the_cosine():
    # Independent path: the angle between the pixel ray and the optical axis from a dot product.
    f = 400.0
    for u, v in [(0.0, 0.0), (320.0, 240.0), (600.0, 10.0)]:
        ray = pixel_ray(u, v, f, 320.0, 240.0)
        cosine = float(ray @ np.array([0.0, 0.0, 1.0]) / np.linalg.norm(ray))
        assert abs(float(stretch(math.hypot(u - 320.0, v - 240.0), f)) - 1.0 / cosine) < 1e-12


@app.function
def test_mixup_error_is_a_real_distance():
    f, cx, cy, z = 450.0, 320.0, 240.0, 0.8
    for u, v in [(320.0, 240.0), (500.0, 100.0), (639.0, 479.0)]:
        true = point_from_z(u, v, z, f, cx, cy)
        wrong = point_from_z(u, v, float(np.linalg.norm(true)), f, cx, cy)
        r = math.hypot(u - cx, v - cy)
        assert abs(np.linalg.norm(wrong - true) - float(mixup_error(r, f, z))) < 1e-12


@app.function
def test_safe_radius_matches_a_scan():
    f, z, margin = 500.0, 0.5, 0.01
    radii = np.linspace(0.0, 400.0, 400_001)
    first = radii[np.argmax(mixup_error(radii, f, z) > margin)]
    assert abs(first - safe_radius(f, z, margin)) < 2e-3


@app.function
def test_a_wall_becomes_a_bowl():
    f = focal_px(70.0, 640)
    r = np.arange(-320, 321)
    read_as_z = 1.5 * stretch(r, f)
    assert abs(read_as_z[320] - 1.5) < 1e-12
    assert np.all(np.diff(read_as_z[320:]) > 0) and np.allclose(read_as_z, read_as_z[::-1])


@app.function
def test_quiz_answers():
    assert abs(500 * 0.2 / 1.0 - 100.0) < 1e-12 and abs(math.hypot(3, 4) - 5.0) < 1e-12
    assert abs(point_from_z(250.0, 0.0, 2.0, 500.0, 0.0, 0.0)[0] - 1.0) < 1e-12
    assert abs(float(stretch(320, focal_px(90.0, 640))) - 1.41) < 0.005
    assert float(stretch(320, focal_px(90.0, 640))) > float(stretch(320, focal_px(40.0, 640)))
    assert abs(float(stretch(640, focal_px(60.0, 1280))) - float(stretch(320, focal_px(60.0, 640)))) < 1e-12
    assert float(mixup_error(300.0, 500.0, 0.6)) > 0.0


@app.function
def test_teach_back_numbers():
    s = float(stretch(math.hypot(300, 0), 400.0))
    assert abs(s - 1.25) < 1e-12
    assert np.allclose(point_from_range(300.0, 0.0, 1.0, 400.0, 0.0, 0.0), [0.6, 0.0, 0.8])
    assert abs(float(mixup_error(300.0, 400.0, 0.8)) - 0.25) < 1e-12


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Rays and depth: from a pixel to a point in space

    A robot arm sees a cup in a depth image. It knows the pixel and a distance. Where must the hand go?
    The answer needs one ray and one multiplication. It also needs care: "depth" names two different numbers.
    A LiDAR beam or a cast ray gives the length of the ray. The depth image of our SO-101 lesson holds the distance along the optical axis.

    | Where this idea lives in the repository | File |
    |---|---|
    | A depth image from rays: length divided by the stretch factor | [`fundamentals/gpu_physics/so101.py`](../../fundamentals/gpu_physics/so101.py) |
    | An exercise that returns both depths, `depth` and `forward` | [`physical_ai/lesson07_sensors/exercise.py`](../../physical_ai/lesson07_sensors/exercise.py) |
    | The mobile robot that turns ray lengths into z-depth | [`isaac-sim/lime_lab/sim_backend.py`](../../isaac-sim/lime_lab/sim_backend.py) |
    | Many depth images become one 3D map | [`fundamentals/tsdf_mapping/`](../../fundamentals/tsdf_mapping/README.md) |
    | Camera frames, axes and the half-pixel rule | [`real2sim2real/02_cameras_frames.py`](../real2sim2real/02_cameras_frames.py) |
    | Depth from two cameras, and its noise | [`robotics/23_stereo_depth.py`](../robotics/23_stereo_depth.py) |

    Images to try this on: [our rendered fly-throughs](https://huggingface.co/datasets/anatolicvs/mujoco-flythroughs-depth-poses) store the z-depth of every frame and the camera matrix.

    Notation: the camera looks along $z$, with $x$ to the right and $y$ down. $f$ is the focal length in pixels.
    $(c_x, c_y)$ is the image centre. $Z$ is the z-depth, and $t$ is the distance along the ray.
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
    ## 1. A pixel is a ray

    The camera turned a 3D point into two numbers, so one number is lost. What is left?
    Solve the projection (T1) for the point: $X = Z\,(u - c_x)/f$ and $Y = Z\,(v - c_y)/f$.
    The depth $Z$ only scales the point. So all candidates lie on one ray from the camera (T3).
    The pixel gives the direction. The depth picks one point on it.

    Drag the colored numbers sideways. Click a number to type a value. The image is 640 pixels wide and 480 high.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    pixel = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"P = \note{zz}{\tangle{z}}\,\text{m} \cdot \left("
                r"\frac{\note{uu}{\tangle{u}} - 320}{\note{ff}{\tangle{f}}},\ "
                r"\frac{\note{vv}{\tangle{v}} - 240}{\tangle{f}},\ 1\right)"
            ),
            parameters={
                "z": {"value": 1.0, "min_value": 0.2, "max_value": 2.0, "step": 0.05, "digits": 2, "color": STATE},
                "u": {"value": 520, "min_value": 0, "max_value": 640, "step": 5, "digits": 0, "color": DATA},
                "v": {"value": 330, "min_value": 0, "max_value": 480, "step": 5, "digits": 0, "color": DATA},
                "f": {"value": 450, "min_value": 250, "max_value": 900, "step": 10, "digits": 0, "color": MODEL},
            },
            notes={"zz": "z-depth", "uu": "pixel column", "vv": "pixel row", "ff": "focal length in pixels"},
            theme="light",
        )
    )
    return (pixel,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pixel):
    _v, _v0 = pixel.values, pixel.committed_values
    point = point_from_z(_v["u"], _v["v"], _v["z"], _v["f"], 320.0, 240.0)
    _old = point_from_z(_v0["u"], _v0["v"], _v0["z"], _v0["f"], 320.0, 240.0)

    def _panel(axis, limit, label):
        _ray = pixel_ray(_v["u"], _v["v"], _v["f"], 320.0, 240.0)
        return ObservablePlot(
            """
            Plot.plot({
                width, height,
                x: { domain: [0, 2.1], label: "z, along the optical axis (m)" },
                y: { domain: flip ? [limit, -limit] : [-limit, limit], grid: true, label },
                marks: [
                    Plot.ruleY([0], { stroke: "#cccccc" }),
                    Plot.line(ray, { x: "z", y: "s", stroke: "#147a68", strokeWidth: 2, clip: true }),
                    Plot.dot(old, { x: "z", y: "s", stroke: "#888888", r: 6, clip: true }),
                    Plot.dot(now, { x: "z", y: "s", fill: "#246bce", r: 6, clip: true }),
                    Plot.dot([[0, 0]], { fill: "#222222", r: 5 }),
                ],
            })
            """,
            variables={
                "limit": limit, "label": label, "flip": axis == 1,
                "ray": [{"z": 0.0, "s": 0.0}, {"z": 2.1, "s": float(2.1 * _ray[axis])}],
                "now": [{"z": float(point[2]), "s": float(point[axis])}],
                "old": [{"z": float(_old[2]), "s": float(_old[axis])}],
            },
            width=340,
            height=260,
        )

    t_point = float(np.linalg.norm(point))
    mo.vstack(
        [
            pixel,
            mo.hstack([_panel(0, 1.5, "x, to the right (m)"), _panel(1, 1.5, "y, down (m)")], justify="start", gap=1),
            mo.md(
                rf"""
                Left: seen from above. Right: seen from the side. The teal line is the ray of the pixel.
                The blue point is $P = ({point[0]:.2f},\ {point[1]:.2f},\ {point[2]:.2f})$ m. The gray ring is the point before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return point, t_point


@app.cell(hide_code=True)
def _(mo, pixel, point, t_point):
    _v = pixel.values
    mo.md(rf"""
    **Analogy.** You point at a plane in the sky. Your arm shows the direction, and nobody can read the distance from it.
    The pixel is the arm. The depth value is the missing distance.

    **Do.** Predict first, then drag to check:

    1. Drag only $Z$. Which line does the blue point follow?
    2. Set $u = 320$ and $v = 240$. Where does the ray go?
    3. Double $f$. Does the ray turn towards the axis or away from it?

    **Observe.** The hand is told to go {abs(point[0]) * 100:.0f} cm sideways for a pixel {abs(_v["u"] - 320):.0f} columns from the centre.
    The point is {t_point:.3f} m from the camera, but its z-depth is only {_v["z"]:.2f} m. Section 2 explains the gap.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ray = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_ray])
    return (check_ray,)


@app.cell(hide_code=True)
def _(check_ray, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_ray.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Two numbers with one name

    A depth value of 1.2 m arrives. Is it the length of the ray, or the distance along the optical axis?
    Both are called depth, and both are in metres. At the image centre they agree, so a quick test shows nothing.
    Take the ray of section 1 and look at its triangle. One side is $Z$ along the axis.
    The other side is $Z\,r/f$ across it, where $r$ is the pixel distance from the centre.
    Pythagoras (T2) gives the length of the ray: $t = Z \sqrt{1 + (r/f)^2}$. The root is the stretch factor.

    Below, a flat wall faces the camera at z-depth $Z$. The code reads the ray lengths as z-depths.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    wall = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"t(r) &= \note{zz}{\tangle{z}}\,\text{m} \cdot \sqrt{1 + (r/f)^2} \\[6pt]"
                r"f &= \frac{640}{2 \tan(\note{aa}{\tangle{a}}^\circ / 2)}"
                r"\end{aligned}"
            ),
            parameters={
                "a": {"value": 70, "min_value": 20, "max_value": 120, "step": 1, "digits": 0, "color": MODEL},
                "z": {"value": 1.5, "min_value": 0.3, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={"aa": "horizontal angle of view", "zz": "true distance of the wall"},
            theme="light",
        )
    )
    return (wall,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, wall):
    _v, _v0 = wall.values, wall.committed_values
    f_wall = focal_px(_v["a"], 640)
    _r = np.arange(-320, 321, 8)

    def _shape(vals):
        # The points that the code builds: ray length read as z-depth, back-projected with the pinhole model.
        _f = focal_px(vals["a"], 640)
        _z = vals["z"] * stretch(_r, _f)
        return [{"x": float(_zz * _rr / _f), "z": float(_zz)} for _rr, _zz in zip(_r, _z)]

    _half = _v["z"] * 320 / f_wall
    s_edge, s_corner = float(stretch(320, f_wall)), float(stretch(math.hypot(320, 240), f_wall))
    wall_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "x (m), seen from above" },
            y: { domain: [0, top], grid: true, label: "z (m)" },
            marks: [
                Plot.line(old, { x: "x", y: "z", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(truth, { x: "x", y: "z", stroke: "#444444", strokeWidth: 3 }),
                Plot.line(bowl, { x: "x", y: "z", stroke: "#b45b1b", strokeWidth: 3 }),
                Plot.dot([[0, 0]], { fill: "#222222", r: 5 }),
            ],
        })
        """,
        variables={
            "bowl": _shape(_v), "old": _shape(_v0), "top": 1.1 * _v["z"] * s_edge,
            "truth": [{"x": -_half, "z": _v["z"]}, {"x": _half, "z": _v["z"]}],
        },
        width=620,
        height=300,
    )
    mo.vstack(
        [
            wall,
            wall_plot,
            mo.md(
                rf"""
                Dark gray: the real wall at {_v["z"]:.2f} m. Orange: the wall that the code builds. The dot is the camera.
                Dashed: the orange line before your last drag. The focal length is {f_wall:.0f} pixels.
                At the left and right edge the ray is {(s_edge - 1) * 100:.1f} % longer than the z-depth. In a corner of the 640 x 480 image it is {(s_corner - 1) * 100:.1f} %.
                """
            ),
        ],
        gap=0.6,
    )
    return s_corner, s_edge


@app.cell(hide_code=True)
def _(mo, s_corner, s_edge, wall):
    _z = wall.values["z"]
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Make the view 20 degrees wide. Would you notice the bowl?
    2. Make it 120 degrees wide. How far behind the wall is the edge of the bowl?
    3. Drag $Z$. Does the error in percent change? Does the error in centimetres change?

    **Observe.** At the edge the wall seems {(s_edge - 1) * _z * 100:.1f} cm too far, in the corner {(s_corner - 1) * _z * 100:.1f} cm.
    A map from such images shows curved walls. If a flat floor bends up or down at the image edge, check the depth convention first.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_depths = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_depths])
    return (check_depths,)


@app.cell(hide_code=True)
def _(check_depths, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_depths.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Does the hand still close on the cup?

    A few percent sound harmless. A gripper has a small margin, though. When does the mix-up make a grasp fail?
    The code takes the ray length $t = s Z$ and uses it as z-depth. So it multiplies the true point by the stretch factor $s$.
    The wrong point stays on the ray (section 1) and slides outwards by $(s - 1)\,t = (s - 1)\,s\,Z$ (section 2).
    The grasp fails where this error exceeds the margin $m$ of the fingers.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    grasp = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\left(s - 1\right) s \cdot \note{zz}{\tangle{z}}\,\text{m} \le \note{mm}{\tangle{m}}\,\text{mm},"
                r"\quad s = \sqrt{1 + (r / \note{ff}{\tangle{f}})^2}"
            ),
            parameters={
                "z": {"value": 0.60, "min_value": 0.2, "max_value": 2.0, "step": 0.01, "digits": 2, "color": STATE},
                "m": {"value": 10, "min_value": 1, "max_value": 50, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "f": {"value": 450, "min_value": 250, "max_value": 900, "step": 10, "digits": 0, "color": MODEL},
            },
            notes={"zz": "z-depth of the cup", "mm": "margin of the fingers", "ff": "focal length in pixels"},
            theme="light",
        )
    )
    return (grasp,)


@app.cell(hide_code=True)
def _(ObservablePlot, grasp, mo):
    _v, _v0 = grasp.values, grasp.committed_values
    r_safe = safe_radius(_v["f"], _v["z"], _v["m"] / 1000.0)
    _uu, _vv = np.meshgrid(np.arange(10, 640, 20), np.arange(10, 480, 20))
    _err = 1000.0 * mixup_error(np.hypot(_uu - 320, _vv - 240), _v["f"], _v["z"])
    share_ok = float(np.mean(_err <= _v["m"]))
    err_corner = float(1000.0 * mixup_error(400.0, _v["f"], _v["z"]))
    _cells = [{"u": int(_a), "v": int(_b), "ok": "inside the margin" if _e <= _v["m"] else "grasp fails"}
              for _a, _b, _e in zip(_uu.ravel(), _vv.ravel(), _err.ravel())]
    _ang = np.linspace(0, 2 * math.pi, 121)
    _r0 = safe_radius(_v0["f"], _v0["z"], _v0["m"] / 1000.0)
    grasp_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["inside the margin", "grasp fails"], range: ["#cfe3f7", "#e8b48c"] },
            x: { domain: [0, 640], label: "u (pixels)" },
            y: { domain: [480, 0], label: "v (pixels)" },
            marks: [
                Plot.rect(cells, { x1: d => d.u - 10, x2: d => d.u + 10, y1: d => d.v - 10, y2: d => d.v + 10, fill: "ok", stroke: "ok" }),
                Plot.line(old, { x: "u", y: "v", stroke: "#666666", strokeDasharray: "4,4", clip: true }),
                Plot.line(ring, { x: "u", y: "v", stroke: "#222222", strokeWidth: 2, clip: true }),
                Plot.frame({ stroke: "#222222" }),
            ],
        })
        """,
        variables={
            "cells": _cells,
            "ring": [{"u": float(320 + r_safe * math.cos(_a)), "v": float(240 + r_safe * math.sin(_a))} for _a in _ang],
            "old": [{"u": float(320 + _r0 * math.cos(_a)), "v": float(240 + _r0 * math.sin(_a))} for _a in _ang],
        },
        width=520,
        height=410,
    )
    mo.vstack(
        [
            grasp,
            grasp_plot,
            mo.md(
                rf"""
                The frame is the depth image. A cup inside the black circle is still grasped with the wrong depth.
                The circle has a radius of {r_safe:.0f} pixels and holds {share_ok * 100:.0f} % of the image. Dashed: before your last drag.
                In a corner the hand misses by {err_corner:.0f} mm.
                """
            ),
        ],
        gap=0.6,
    )
    return err_corner, r_safe, share_ok


@app.cell(hide_code=True)
def _(err_corner, grasp, mo, r_safe, share_ok):
    _v = grasp.values
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Move the cup twice as far away. Does the safe circle grow or shrink?
    2. Give the fingers a margin of 50 mm. Does the bug disappear, or does it hide?
    3. Double $f$. Why does a narrow view forgive the mix-up?

    **Observe.** With a margin of {_v["m"]:.0f} mm the grasp works on {share_ok * 100:.0f} % of the image. The limit is {r_safe:.0f} pixels from the centre.
    Tests with the cup in the middle all pass, and the corner is off by {err_corner:.0f} mm. So test a depth camera at the image edge.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_grasp = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_grasp])
    return (check_grasp,)


@app.cell(hide_code=True)
def _(check_grasp, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_grasp.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the stretch factor": mo.md(r"""
            Why use the ray with $z = 1$? Its length then says how many metres of ray belong to one metre of z-depth.
            The ray is $\big((u-c_x)/f,\ (v-c_y)/f,\ 1\big)$. Let $r^2 = (u-c_x)^2 + (v-c_y)^2$.
            Pythagoras (T2), used twice, gives its length: $\sqrt{(r/f)^2 + 1}$.
            The point is $Z$ times this ray (T3), so its distance from the camera is

            $$t = Z\,\sqrt{1 + (r/f)^2} = \frac{Z}{\cos\alpha},$$

            where $\alpha$ is the angle between the ray and the optical axis.
            The test `test_stretch_is_one_over_the_cosine` gets the cosine from a dot product instead.
            Hartley and Zisserman, *Multiple View Geometry*, section 6.2, treat back-projection for a general camera.
            """),
            "Derivation: the safe circle": mo.md(r"""
            Why solve for $s$ first? The condition is a quadratic in $s$, and $r$ follows from $s$ in one step.
            The edge of the circle has $(s - 1)\,s\,Z = m$, so $s^2 - s - m/Z = 0$. The positive root is

            $$s = \tfrac{1}{2}\left(1 + \sqrt{1 + 4m/Z}\right), \qquad r = f \sqrt{s^2 - 1}.$$

            For small $r/f$ the factor is close to $1 + r^2/(2f^2)$. So the error grows with the square of $r$ near the centre.
            The test `test_safe_radius_matches_a_scan` finds the same radius by a scan over the pixels.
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

            **Teach back.** A pixel sits 300 pixels right of the centre, and $f = 400$. The sensor reports 1.0 m along the ray.
            Where is the point? Where does the code put it if it reads 1.0 m as z-depth? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                r"The stretch factor is $\sqrt{1 + 0.75^2} = 1.25$, so $Z = 1.0 / 1.25 = 0.8$ m. The point is $(0.6, 0, 0.8)$ m. "
                r"The wrong code gives $(0.75, 0, 1.0)$ m. That is 0.25 m too far along the ray.")}),
            mo.md(r"""
            **Gap check.** If the point did not come, reread section 1. If the factor did not come, open the first derivation.
            The next notebook asks which surface a pixel sees: [Visibility and the depth buffer](03_visibility_z_buffer.py).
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
