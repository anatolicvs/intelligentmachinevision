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
def fov_deg(f_mm, sensor_mm):
    """Full angle of view in degrees of a pinhole camera: 2 atan(s / 2f)."""
    return math.degrees(2.0 * math.atan(sensor_mm / (2.0 * f_mm)))


@app.function
def scene_width(z, f_mm, sensor_mm):
    """Width of the flat scene that fills the sensor at distance z, in the unit of z."""
    return z * sensor_mm / f_mm


@app.function
def pixels_on(size_mm, z_mm, f_mm, pitch_um):
    """How many pixels an object of size_mm covers at distance z_mm. The pixel pitch is in micrometres."""
    return size_mm * f_mm / (z_mm * pitch_um * 1e-3)


@app.function
def lens_for(size_mm, pixels, z_mm, pitch_um):
    """The focal length in mm that puts `pixels` pixels on an object of size_mm at distance z_mm."""
    return pixels * pitch_um * 1e-3 * z_mm / size_mm


@app.function
def focal_px(fov, n_pixels):
    """Focal length in pixels from the angle of view (degrees) across n_pixels."""
    return n_pixels / (2.0 * math.tan(math.radians(fov) / 2.0))


@app.function
def closest_distance(size, fov):
    """The distance at which a centred object of this size fills the whole angle of view."""
    return size / (2.0 * math.tan(math.radians(fov) / 2.0))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("An object of size D stands at distance Z. How large is its picture on the sensor?",
         "D f / Z, with the focal length f. Twice the distance gives half the picture."),
        ("Which two numbers fix the angle of view of a pinhole camera?",
         "The sensor size s and the focal length f: the angle is 2 atan(s / 2f)."),
        ("How many pixels cover an object of size D at distance Z?",
         "n = f D / (Z p), with the pixel pitch p. The focal length in pixels is f / p, so n = f_px D / Z."),
        ("Why can no lens give a wider scene and more pixels on a defect at once?",
         "W = N D / n. The pixel count N of the row is fixed, so a larger W means a smaller n."),
        ("A renderer gives a vertical angle of view and an image height H. What is the focal length in pixels?",
         "f_px = H / (2 tan(angle / 2))."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Light travels straight",
         "In a pinhole camera, each ray of light goes in a straight line through one point, the pinhole."),
        ("T2", "Similar triangles share ratios",
         "Two triangles with the same angles have the same ratios of their sides."),
        ("T3", "Pixels tile the sensor",
         "A row of N pixels with pitch p is N times p long."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("V", "Field of view from f, s", ["T1", "T2"]),
        ("N", "Pixels on a defect", ["V", "T3"]),
        ("W", "Pixels that a gripper sees", ["V", "N"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A post of 2 m throws a shadow of 3 m. How long is the shadow of a 4 m post beside it?",
         "6 m", ["5 m", "3 m", "12 m"],
         "Both triangles have the same angles, so the ratio stays: 4 times 3/2 is 6. The answer 5 m adds 2 instead of scaling."),
        ("footing", "A sensor row has 2,000 pixels with a pitch of 5 micrometres. How wide is it?",
         "10 mm", ["0.4 mm", "2.5 mm", "100 mm"],
         "2,000 times 0.005 mm is 10 mm. A division instead of a product gives 0.4."),
        (1, "You swap a 25 mm lens for a 50 mm lens at the same place. What happens to the scene width?",
         "It falls to half", ["It doubles", "It stays the same", "It falls to a quarter"],
         "The width is Z s / f, so twice the focal length gives half the width. The area falls to a quarter, not the width."),
        (1, "Two cameras have the same 16 mm lens. One sensor is twice as wide. What differs?",
         "The wide sensor sees a wider scene", ["The wide sensor makes objects larger in mm",
                                               "The wide sensor sees a narrower scene"],
         "The picture of an object is D f / Z, and s is not in it. A wider sensor only catches more rays at the sides."),
        (2, "A scratch covers 4 pixels at 1 m. You move the camera to 2 m. How many pixels remain?",
         "2", ["4", "1", "8"],
         "The pixel count is f D / (Z p), so twice the distance gives half the pixels. The answer 1 squares the ratio."),
        (2, "You need 4 pixels on 0.2 mm and a scene 200 mm wide. How many pixels must one row have?",
         "4,000", ["1,000", "800", "40,000"],
         "Each pixel covers 0.05 mm, and 200 / 0.05 is 4,000. No lens changes this number."),
        (3, "The hand halves its distance to a cube. What happens to the width of the cube in the image?",
         "It doubles", ["It grows by half", "It grows fourfold", "It stays the same"],
         "The width in pixels is f_px D / Z. Half the distance doubles it. The area grows fourfold."),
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
def test_scene_width_equals_traced_rays():
    # Independent path: shoot the two edge rays of the sensor through the pinhole and meet the wall at distance z.
    for z, f, s in [(500.0, 16.0, 8.8), (1200.0, 35.0, 12.0), (80.0, 6.0, 4.8)]:
        hits = []
        for edge in (-s / 2.0, s / 2.0):
            direction = np.array([0.0, 0.0]) - np.array([edge, -f])  # from the sensor point to the pinhole
            hits.append(direction[0] * z / direction[1])
        assert abs(abs(hits[0] - hits[1]) - scene_width(z, f, s)) < 1e-9


@app.function
def test_fov_equals_the_angle_between_the_edge_rays():
    for f, s in [(16.0, 8.8), (4.0, 6.4), (50.0, 36.0)]:
        a, b = np.array([-s / 2.0, f]), np.array([s / 2.0, f])
        angle = math.degrees(math.acos(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
        assert abs(angle - fov_deg(f, s)) < 1e-9


@app.function
def test_pixels_on_counts_pixel_centres():
    # Count the pixel centres that fall inside the picture of the object. The count differs by less than 1.
    for size, z, f, pitch in [(5.0, 400.0, 25.0, 3.45), (30.0, 700.0, 12.0, 5.0)]:
        centres = (np.arange(-4000, 4000) + 0.5) * pitch * 1e-3
        half = 0.5 * size * f / z
        assert abs(int(np.sum(np.abs(centres) < half)) - pixels_on(size, z, f, pitch)) < 1.0


@app.function
def test_lens_for_inverts_pixels_on():
    f = lens_for(0.2, 4.0, 600.0, 3.45)
    assert abs(pixels_on(0.2, 600.0, f, 3.45) - 4.0) < 1e-12


@app.function
def test_width_times_pixels_does_not_depend_on_the_lens():
    # W n = N D for every lens and distance: a seeded sweep of 200 random cameras.
    rng = np.random.default_rng(5)
    for f, z, pitch in zip(rng.uniform(4, 75, 200), rng.uniform(100, 3000, 200), rng.uniform(1.5, 8, 200)):
        width = scene_width(z, f, 2000 * pitch * 1e-3)
        assert abs(width * pixels_on(0.2, z, f, pitch) / (2000 * 0.2) - 1.0) < 1e-12


@app.function
def test_focal_px_agrees_with_the_lens_in_mm():
    f_mm, pitch_um, n = 16.0, 4.0, 1200
    assert abs(focal_px(fov_deg(f_mm, n * pitch_um * 1e-3), n) - f_mm / (pitch_um * 1e-3)) < 1e-9
    z = closest_distance(0.03, 60.0)
    assert abs(focal_px(60.0, 480) * 0.03 / z - 480) < 1e-9


@app.function
def test_quiz_answers():
    assert abs(4.0 * 3.0 / 2.0 - 6.0) < 1e-12
    assert abs(2000 * 5e-3 - 10.0) < 1e-12
    assert abs(scene_width(1.0, 50.0, 10.0) / scene_width(1.0, 25.0, 10.0) - 0.5) < 1e-12
    near = pixels_on(1.0, 1000.0, 20.0, 5.0)
    assert abs(near - 4.0) < 1e-12 and abs(pixels_on(1.0, 2000.0, 20.0, 5.0) - 2.0) < 1e-12
    assert abs(4.0 * 200.0 / 0.2 - 4000.0) < 1e-9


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


@app.function
def test_teach_back_numbers():
    assert abs(lens_for(0.1, 4.0, 500.0, 4.0) - 80.0) < 1e-12
    assert abs(3000 * 0.1 / 4.0 - 75.0) < 1e-12
    assert abs(scene_width(500.0, 80.0, 3000 * 4e-3) - 75.0) < 1e-12


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The pinhole camera: which lens sees the scratch?

    A camera checks metal parts on a belt. It must find scratches of 0.2 mm. Which lens do you buy?
    A second camera sits on the wrist of a robot arm. How close can the hand come before the object fills the image?
    One ratio of triangles answers both questions.

    | Where this idea lives in the repository | File |
    |---|---|
    | Focal length in pixels from the angle of view, checked against rendered markers | [`integrations/drone_mujoco/perception/camera.py`](../../integrations/drone_mujoco/perception/camera.py) |
    | Overview and wrist camera of the SO-101 arm | [`fundamentals/gpu_physics/so101.py`](../../fundamentals/gpu_physics/so101.py) |
    | The full camera matrix, the frames and the half-pixel rule | [`real2sim2real/02_cameras_frames.py`](../real2sim2real/02_cameras_frames.py) |
    | A focal length that nobody told you | [`robotics/22_focal_from_motion.py`](../robotics/22_focal_from_motion.py) |

    Images to try this on: [our drone gate images](https://huggingface.co/datasets/anatolicvs/drone-gate-keypoints-mujoco) come with the camera matrix.

    Notation: $f$ is the focal length, $s$ the sensor width, $Z$ the distance, $D$ the size of the object.
    $p$ is the pixel pitch: the distance between two pixel centres. $N$ is the number of pixels in a row.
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
    ## 1. Two triangles make a picture

    A bare sensor sees nothing useful: light from every part of the scene reaches every pixel.
    A small hole sorts the light. Only one straight ray joins a scene point, the hole and the sensor (T1).
    That gives two triangles that meet at the hole. The large one lies in the scene, the small one in the camera.
    They have the same angles, so they share their ratios (T2). The scene width $W$ relates to $Z$ as $s$ relates to $f$.
    A real lens collects more light than a hole, but in focus it keeps this geometry.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    view = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"W = \note{zz}{\tangle{z}}\,\text{mm} \cdot "
                r"\frac{\note{ss}{\tangle{s}}\,\text{mm}}{\note{ff}{\tangle{f}}\,\text{mm}}"
            ),
            parameters={
                "z": {"value": 600, "min_value": 100, "max_value": 1000, "step": 10, "digits": 0, "color": STATE},
                "s": {"value": 8.8, "min_value": 3.0, "max_value": 36.0, "step": 0.2, "digits": 1, "color": MODEL},
                "f": {"value": 25.0, "min_value": 6.0, "max_value": 75.0, "step": 0.5, "digits": 1, "color": MODEL},
            },
            notes={"zz": "distance to the scene", "ss": "sensor width", "ff": "focal length"},
            theme="light",
        )
    )
    return (view,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, view):
    _v, _v0 = view.values, view.committed_values
    width_mm = scene_width(_v["z"], _v["f"], _v["s"])
    angle = fov_deg(_v["f"], _v["s"])
    _w0 = scene_width(_v0["z"], _v0["f"], _v0["s"])
    _far = 1000.0
    _cone = [{"z": 0.0, "x": 0.0, "side": _s} for _s in ("a", "b")]
    _cone += [{"z": _far, "x": _k * scene_width(_far, _v["f"], _v["s"]) / 2.0, "side": _s} for _k, _s in ((-1, "a"), (1, "b"))]
    view_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 1050], label: "distance from the pinhole (mm)" },
            y: { domain: [-500, 500], grid: true, label: "scene (mm)" },
            marks: [
                Plot.line(cone, { x: "z", y: "x", z: "side", stroke: "#888888", clip: true }),
                Plot.ruleX(before, { x: "z", y1: "lo", y2: "hi", stroke: "#888888", strokeWidth: 3, strokeDasharray: "4,4", clip: true }),
                Plot.ruleX(wall, { x: "z", y1: "lo", y2: "hi", stroke: "#246bce", strokeWidth: 5, clip: true }),
                Plot.dot([[0, 0]], { fill: "#222222", r: 5 }),
            ],
        })
        """,
        variables={
            "cone": _cone,
            "wall": [{"z": _v["z"], "lo": -width_mm / 2, "hi": width_mm / 2}],
            "before": [{"z": _v0["z"], "lo": -_w0 / 2, "hi": _w0 / 2}],
        },
        width=620,
        height=300,
    )
    mo.vstack(
        [
            view,
            view_plot,
            mo.md(
                rf"""
                Blue: the part of the scene that fits on the sensor. It is $W = {width_mm:.0f}$ mm wide.
                Gray lines: the two outer rays. Dashed: the scene before your last drag.
                The angle of view is $2\,\operatorname{{atan}}(s / 2f) = {angle:.1f}$ degrees.
                """
            ),
        ],
        gap=0.6,
    )
    return angle, width_mm


@app.cell(hide_code=True)
def _(angle, mo, view, width_mm):
    _v = view.values
    mo.md(rf"""
    **Analogy.** Look through a cardboard tube. A long tube shows a small patch, a short tube shows a wide one.
    The focal length is the length of the tube, and the sensor width is its opening.

    **Do.** Predict first, then drag to check:

    1. Double $f$. What happens to $W$?
    2. Halve $Z$ and halve $f$. Does $W$ change? Does the angle change?
    3. Make the sensor 36 mm wide. What does the camera gain?

    **Observe.** Now $W / Z = {width_mm / _v["z"]:.3f}$ and $s / f = {_v["s"] / _v["f"]:.3f}$: one ratio, two triangles.
    The angle of {angle:.1f} degrees belongs to the camera alone. The distance does not change it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_view = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_view])
    return (check_view,)


@app.cell(hide_code=True)
def _(check_view, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_view.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. How many pixels land on the scratch?

    The scene fits on the sensor, but can the camera see the scratch? A scratch inside one pixel is only a slightly
    darker pixel. The software needs several pixels on it. This notebook asks for 4, our own choice.
    The two triangles (section 1) give the size of the scratch on the sensor: $D f / Z$.
    Pixels tile the sensor with pitch $p$ (T3). So divide by $p$ to count them.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    defect = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"n = \frac{\note{ff}{\tangle{f}}\,\text{mm} \cdot \note{dd}{\tangle{d}}\,\text{mm}}"
                r"{\note{zz}{\tangle{z}}\,\text{mm} \cdot \note{pp}{\tangle{p}}\,\mu\text{m}}"
            ),
            parameters={
                "f": {"value": 25.0, "min_value": 6.0, "max_value": 100.0, "step": 0.5, "digits": 1, "color": MODEL},
                "d": {"value": 0.2, "min_value": 0.05, "max_value": 2.0, "step": 0.01, "digits": 2, "color": DATA},
                "z": {"value": 600, "min_value": 100, "max_value": 1500, "step": 10, "digits": 0, "color": STATE},
                "p": {"value": 3.5, "min_value": 1.5, "max_value": 9.0, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={"ff": "focal length", "dd": "size of the scratch", "zz": "distance", "pp": "pixel pitch"},
            theme="light",
        )
    )
    return (defect,)


@app.cell(hide_code=True)
def _(ObservablePlot, defect, mo):
    _v, _v0 = defect.values, defect.committed_values
    ROW, NEED = 2000, 4.0
    n_defect = pixels_on(_v["d"], _v["z"], _v["f"], _v["p"])
    row_width = scene_width(_v["z"], _v["f"], ROW * _v["p"] * 1e-3)
    best_lens = lens_for(_v["d"], NEED, _v["z"], _v["p"])
    _zs = np.linspace(100, 1500, 141)
    _curve = [{"z": float(_z), "n": pixels_on(_v["d"], _z, _v["f"], _v["p"])} for _z in _zs]
    _old = [{"z": float(_z), "n": pixels_on(_v0["d"], _z, _v0["f"], _v0["p"])} for _z in _zs]
    defect_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [100, 1500], label: "distance (mm)" },
            y: { domain: [0, 16], grid: true, label: "pixels on the scratch" },
            marks: [
                Plot.ruleY([need], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(old, { x: "z", y: "n", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(curve, { x: "z", y: "n", stroke: "#147a68", strokeWidth: 2, clip: true }),
                Plot.dot(now, { x: "z", y: "n", fill: "#246bce", r: 6, clip: true }),
            ],
        })
        """,
        variables={"curve": _curve, "old": _old, "need": NEED, "now": [{"z": _v["z"], "n": n_defect}]},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            defect,
            defect_plot,
            mo.md(
                rf"""
                The scratch covers $n = {n_defect:.2f}$ pixels. The dotted line marks the {NEED:.0f} pixels that we want.
                Dashed gray: the curve before your last drag.
                At this distance a lens of $f = {best_lens:.0f}$ mm gives exactly {NEED:.0f} pixels.
                With {ROW:,} pixels in a row, the camera now sees a strip of $W = {row_width:.0f}$ mm.
                """
            ),
        ],
        gap=0.6,
    )
    return NEED, ROW, n_defect, row_width


@app.cell(hide_code=True)
def _(NEED, ROW, defect, mo, n_defect, row_width):
    _d = defect.values["d"]
    mo.md(rf"""
    **Analogy.** You cut one loaf of bread for a whole table. Thicker slices serve fewer guests.
    The row of {ROW:,} pixels is the loaf. Pixels on the scratch are the thickness of a slice.

    **Do.** Predict first, then drag to check:

    1. Choose $f$ so that the dot sits on the dotted line. What happened to $W$?
    2. Now move the camera to half the distance and halve $f$. Do $n$ and $W$ change?
    3. Halve the pitch $p$. What do you gain, and what do you lose?

    **Observe.** The product $W \cdot n = {row_width * n_defect:.0f}$ mm equals $N D = {ROW * _d:.0f}$ mm for every lens and distance.
    So with {NEED:.0f} pixels on {_d:.2f} mm, this row can never see more than {ROW * _d / NEED:.0f} mm.
    A wider belt needs more pixels or more cameras. A new lens cannot solve it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_defect = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_defect])
    return (check_defect,)


@app.cell(hide_code=True)
def _(check_defect, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_defect.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The camera on the wrist

    A simulator does not ask for a lens in mm. It asks for a vertical angle of view and an image height $H$.
    How do we count pixels then? Measure the focal length in pixels: $f_{px} = f / p$.
    The triangles of section 1, read backwards, give $f_{px} = H / (2 \tan(\theta / 2))$.
    An object of size $D$ then covers $f_{px} D / Z$ pixels (section 2).
    This count grows without limit as the hand comes closer. At one distance the object fills the image.
    Closer than that, the camera cannot see both edges of the object.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    wrist = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"n = \frac{\note{hh}{\tangle{h}}}{2 \tan(\note{aa}{\tangle{a}}^\circ / 2)} \cdot "
                r"\frac{\note{dd}{\tangle{d}}\,\text{cm}}{\note{zz}{\tangle{z}}\,\text{cm}}"
            ),
            parameters={
                "h": {"value": 240, "min_value": 64, "max_value": 720, "step": 8, "digits": 0, "color": MODEL},
                "a": {"value": 60, "min_value": 20, "max_value": 110, "step": 1, "digits": 0, "color": MODEL},
                "d": {"value": 3.0, "min_value": 1.0, "max_value": 8.0, "step": 0.1, "digits": 1, "color": DATA},
                "z": {"value": 15.0, "min_value": 2.0, "max_value": 40.0, "step": 0.5, "digits": 1, "color": STATE},
            },
            notes={"hh": "image height in pixels", "aa": "vertical angle of view", "dd": "cube size", "zz": "distance"},
            theme="light",
        )
    )
    return (wrist,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, wrist):
    _v, _v0 = wrist.values, wrist.committed_values
    f_wrist = focal_px(_v["a"], _v["h"])
    n_cube = f_wrist * _v["d"] / _v["z"]
    z_fill = closest_distance(_v["d"], _v["a"])
    _n0 = focal_px(_v0["a"], _v0["h"]) * _v0["d"] / _v0["z"]
    _h, _w = _v["h"], _v["h"] * 4 / 3
    frame_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, w], label: "u (pixels)" },
            y: { domain: [h, 0], label: "v (pixels)" },
            marks: [
                Plot.rect(cube, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#147a68", fillOpacity: 0.75, clip: true }),
                Plot.rect(old, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.frame({ stroke: "#222222" }),
            ],
        })
        """,
        variables={
            "w": _w, "h": _h,
            "cube": [{"x1": (_w - n_cube) / 2, "x2": (_w + n_cube) / 2, "y1": (_h - n_cube) / 2, "y2": (_h + n_cube) / 2}],
            "old": [{"x1": (_w - _n0) / 2, "x2": (_w + _n0) / 2, "y1": (_h - _n0) / 2, "y2": (_h + _n0) / 2}],
        },
        width=440,
        height=350,
    )
    mo.vstack(
        [
            wrist,
            frame_plot,
            mo.md(
                rf"""
                The frame is the wrist image. The teal square is the front face of the cube, {n_cube:.0f} pixels wide.
                The dashed square is the cube before your last drag. The focal length is $f_{{px}} = {f_wrist:.0f}$ pixels.
                The cube fills the image height at $Z = {z_fill:.1f}$ cm.
                """
            ),
        ],
        gap=0.6,
    )
    return f_wrist, n_cube, z_fill


@app.cell(hide_code=True)
def _(f_wrist, mo, n_cube, wrist, z_fill):
    _v = wrist.values
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Halve $Z$. How does the width of the cube change?
    2. Double $H$. Does the distance change at which the cube fills the image?
    3. Choose an angle that keeps the cube in view down to 2 cm. What does it cost at 40 cm?

    **Observe.** One pixel now covers {10 * _v["z"] / f_wrist:.2f} mm of the cube, and the cube covers {100 * n_cube / _v["h"]:.0f} % of the height.
    The closest useful distance of {z_fill:.1f} cm depends on the cube and the angle, not on the pixels.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_wrist = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_wrist])
    return (check_wrist,)


@app.cell(hide_code=True)
def _(check_wrist, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_wrist.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the scene width": mo.md(r"""
            Why look at half the scene? The optical axis cuts the figure into right-angled triangles, and those have a tangent.
            The outer ray goes through the hole in a straight line (T1). It makes the angle $\theta/2$ with the axis on both sides.
            In the camera, $\tan(\theta/2) = (s/2) / f$. In the scene, $\tan(\theta/2) = (W/2) / Z$.
            The angles agree, so the ratios agree (T2):

            $$\frac{W}{Z} = \frac{s}{f}, \qquad \theta = 2\,\operatorname{atan}\frac{s}{2f}.$$

            The test `test_scene_width_equals_traced_rays` shoots both outer rays and measures the gap on the wall.
            The model is the basic pinhole camera of Hartley and Zisserman, *Multiple View Geometry*, section 6.1.
            """),
            "Derivation: why no lens beats W n = N D": mo.md(r"""
            Why multiply the two results? Each one contains $Z / f$, once above and once below the line.
            The sensor is $s = N p$ wide (T3), so $W = Z N p / f$. The scratch covers $n = f D / (Z p)$ pixels.
            In the product, the lens, the distance and the pitch all cancel:

            $$W \cdot n = \frac{Z N p}{f} \cdot \frac{f D}{Z p} = N D.$$

            The test `test_width_times_pixels_does_not_depend_on_the_lens` tries 200 random cameras.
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

            **Teach back.** A camera has 3,000 pixels in a row with a pitch of 4 micrometres. It hangs 500 mm above a belt.
            You want 4 pixels on a crack of 0.1 mm. Which lens do you need, and how wide is the strip?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                r"The lens needs $f = n p Z / D = 4 \cdot 0.004 \cdot 500 / 0.1 = 80$ mm. "
                r"The strip is $N D / n = 3000 \cdot 0.1 / 4 = 75$ mm wide. A belt of 150 mm needs two such cameras.")}),
            mo.md(r"""
            **Gap check.** If the lens did not come, reread section 2. If the strip did not come, open the second derivation.
            The next notebook turns a pixel back into a point: [Rays and depth](02_rays_and_depth.py).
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
