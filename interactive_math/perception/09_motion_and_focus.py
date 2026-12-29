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
def camera():
    """The example camera (ours): lens of 4 mm, pixels of 3 micrometres, 1280 columns. Lengths in metres."""
    return {"lens": 0.004, "pixel": 3e-6, "columns": 1280}


@app.function
def smear_px(speed, exposure, z):
    """Path of a point in the image while the shutter is open, in pixels. Sideways motion at depth z."""
    return camera()["lens"] / camera()["pixel"] * speed * exposure / z


@app.function
def turn_smear_px(deg_per_s, exposure):
    """The same for a camera that turns, at the image center. The depth plays no role."""
    return camera()["lens"] / camera()["pixel"] * math.radians(deg_per_s) * exposure


@app.function
def contrast(travel, period):
    """Contrast left of stripes with this period after they travel this far during the exposure (same unit)."""
    return abs(float(np.sinc(travel / period)))


@app.function
def blur_circle_px(z, z_focus, f_number):
    """Diameter of the blur circle of a thin lens, in pixels, for a point at depth z."""
    lens, pixel = camera()["lens"], camera()["pixel"]
    return lens / f_number * lens * np.abs(z - z_focus) / (z * (z_focus - lens)) / pixel


@app.function
def sharp_range(z_focus, f_number, limit=1.0):
    """Nearest and farthest depth with a blur circle of at most `limit` pixels. The far end can be infinite."""
    lens, pixel = camera()["lens"], camera()["pixel"]
    k = lens * lens / (f_number * pixel * limit * (z_focus - lens))
    return z_focus / (1.0 + 1.0 / k), z_focus / (1.0 - 1.0 / k) if k > 1.0 else math.inf


@app.function
def photons(per_ms, exposure_ms, f_number):
    """Mean photon count of a white pixel. `per_ms` holds at f/2; the opening counts with its area."""
    return per_ms * exposure_ms * (2.0 / f_number) ** 2


@app.function
def clarity(speed, period, exposure, count):
    """Signal over noise of the stripes, up to a fixed factor: contrast times the square root of the count."""
    return contrast(speed * exposure, period) * math.sqrt(count)


@app.function
def best_share():
    """The travel, as a share of the stripe period, with the best clarity. It solves tan(y) = 2 y, y = pi share."""
    y = 1.2
    for _ in range(60):
        y = math.atan(2.0 * y)
    return y / math.pi


@app.function
def label(x_px, period, z, smear=0.0, circle=0.0):
    """Brightness 0 to 1 of a striped label at image columns x_px, with smear and blur circle in pixels.

    The label (ours) has 24 fields, each half a period wide. White surrounds it.
    """
    dark = np.array([int(c) for c in "101100101011010010101101"])
    field = period / 2.0 * camera()["lens"] / camera()["pixel"] / z
    edges = (np.arange(25) - 12) * field
    area = np.concatenate([[0.0], np.cumsum(dark) * field])
    angle = (np.arange(24) + 0.5) * math.pi / 24
    disk = np.sin(angle) ** 2 / np.sum(np.sin(angle) ** 2)     # a disk, seen from the side
    width = max(smear, 1e-3)
    out = np.zeros(len(x_px))
    for shift, weight in zip(circle / 2.0 * np.cos(angle), disk):
        for part in (-0.375, -0.125, 0.125, 0.375):            # four points inside each pixel
            x = np.asarray(x_px, dtype=float) + shift + part
            out += weight / 4.0 * (np.interp(x + width / 2, edges, area) - np.interp(x - width / 2, edges, area)) / width
    return 1.0 - out


@app.function
def measured_errors():
    """Median position error in cm, 20 seeds: (tracker, sharp images, blurred images).

    integrations/cuvslam/results/cuvslam_room.json, conditions fast2x and blur, key ate_m / median.
    """
    return [("Two cameras", 4.046, 7.801), ("Two cameras and motion sensor", 1.914, 4.269),
            ("One camera, scale fitted", 10.639, 50.291)]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How many pixels does a moving point smear?",
         "The focal length in pixels times the travel during the exposure, divided by the depth: $f_{px}\\,v\\,t/Z$."),
        ("A label with stripes of the period D moves past a camera. When do the stripes vanish?",
         "When the label travels exactly one period while the shutter is open: $v\\,t = D$."),
        ("Why does a larger distance not save a smeared label?",
         "The smear and the stripes shrink by the same factor, so their ratio $v\\,t/D$ stays."),
        ("What sets the size of the blur circle of a point out of focus?",
         "The width of the lens opening, and how far the point lies from the focus distance."),
        ("Which side of the focus distance blurs faster?",
         "The near side. Toward the camera the circle grows without limit, far away it reaches a fixed size."),
        ("Which exposure time shows moving stripes best when only photon noise counts?",
         "The time in which they travel 0.37 of their period. The amount of light does not change it."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Pinhole projection",
         "A pinhole camera draws a point with the side position X and the depth Z at x = f X / Z."),
        ("T2", "A pixel adds up light",
         "A pixel adds up all the light that reaches it while the shutter is open."),
        ("T3", "Thin lens: one meeting point",
         "A thin lens joins all rays from the depth Z at one distance q behind it, with 1/Z + 1/q = 1/F."),
        ("T4", "Photon counts scatter",
         "A photon count with the mean n scatters with the standard deviation $\\sqrt{n}$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Smear: travel during the exposure", ["T1", "T2"]),
        ("C", "Blur circle away from the focus", ["T3"]),
        ("E", "Best exposure: light against blur", ["S", "C", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A cup moves from 0.3 m to 0.6 m depth. What happens to its width in the image?",
         "It halves", ["It doubles", "It stays the same", "It falls to a quarter"],
         "The width in the image is f X / Z, so twice the depth gives half the width. "
         "If this was new, read [The pinhole camera](01_pinhole_camera.py), section 1."),
        ("footing", "One stop more exposure: how much light does the sensor collect?",
         "Twice as much", ["The same amount", "Half as much", "Ten times as much"],
         "One stop is a factor of two. See [Color and gamma](06_color_and_gamma.py), section 2."),
        (1, "The hand moves twice as fast. Which exposure time keeps the smear equal?",
         "Half the time", ["The same time", "Twice the time", "A quarter of the time"],
         "The smear depends on the product v t. Twice the speed needs half the time."),
        (1, "A moving label is smeared until no stripe is left. You move the camera back to twice the distance. What do you see?",
         "Still no stripes", ["Clear stripes again", "Stripes at half contrast"],
         "The smear halves, and so does the stripe width in the image. Only v t / D counts."),
        (2, "The lens is focused at 0.5 m. Which point has the larger blur circle?",
         "The one at 0.25 m", ["The one at 1 m", "Both are equal"],
         "The circle follows |Z - Z_f| / Z: this is 1 at 0.25 m and 0.5 at 1 m."),
        (2, "You change the aperture number from 2 to 4. What happens to every blur circle?",
         "It halves", ["It doubles", "It stays the same", "It falls to a quarter"],
         "The opening is F / N wide, and the circle is in proportion to this width. The light falls to a quarter, the circle does not."),
        (3, "The lamp gets four times brighter. How does the best exposure time for moving stripes change?",
         "Not at all", ["It falls to a quarter", "It halves", "It doubles"],
         "Light multiplies the clarity of every exposure time by the same factor. The best travel stays 0.37 of a period."),
        (3, "Four times more photons reach a pixel. How does the noise change, as a share of the signal?",
         "It halves", ["It doubles", "It stays the same", "It falls to a quarter"],
         "The scatter is the square root of n, so its share is 1 / sqrt(n). Four times n gives half the share."),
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
def test_smear_equals_two_projections():
    # Independent path: project the point at the start and at the end of the exposure.
    f = camera()["lens"] / camera()["pixel"]
    for v, t, z in np.random.default_rng(0).uniform([0.05, 5e-4, 0.1], [2.0, 0.04, 1.0], size=(200, 3)):
        assert abs((f * (0.1 + v * t) / z - f * 0.1 / z) - smear_px(v, t, z)) < 1e-6
    # A turn: a point straight ahead leaves the image center by f tan(angle). For a small angle this is f times the angle.
    assert abs(f * math.tan(math.radians(30) * 0.005) - turn_smear_px(30, 0.005)) < 1e-4


@app.function
def test_contrast_equals_a_mean_of_moments():
    # Average many still pictures of a wave, as the shutter does. The amplitude that is left is the contrast.
    s = (np.arange(20_000) + 0.5) / 20_000
    for travel in (0.2, 0.5, 1.0, 1.4, 2.7):
        assert abs(abs(np.mean(np.exp(2j * math.pi * travel * s / 1.3))) - contrast(travel, 1.3)) < 1e-6


@app.function
def test_contrast_does_not_depend_on_the_distance():
    f = camera()["lens"] / camera()["pixel"]
    for z in (0.1, 0.3, 1.0):
        assert abs(contrast(smear_px(0.4, 0.004, z), f * 0.003 / z) - contrast(0.4 * 0.004, 0.003)) < 1e-12


@app.function
def test_blur_circle_against_traced_rays():
    # Bend the two rays through the rim of the lens (T3), and measure their gap on the sensor.
    lens = camera()["lens"]
    for z, zf, n in np.random.default_rng(1).uniform([0.1, 0.1, 1.4], [3.0, 2.0, 16.0], size=(200, 3)):
        sensor = 1.0 / (1.0 / lens - 1.0 / zf)
        rim = np.array([-0.5, 0.5]) * lens / n
        slope = 0.0 - rim * (1.0 / lens - 1.0 / z)      # a thin lens turns a ray at height h by -h / F
        gap = abs(np.diff(rim + slope * sensor)[0]) / camera()["pixel"]
        assert abs(gap - blur_circle_px(z, zf, n)) < 1e-6


@app.function
def test_sharp_range_matches_a_scan():
    z = np.linspace(0.05, 20.0, 400_000)
    for zf, n in ((0.3, 2.0), (0.5, 8.0), (1.0, 4.0), (2.0, 4.0)):
        sharp = z[blur_circle_px(z, zf, n) <= 1.0]
        near, far = sharp_range(zf, n)
        assert abs(sharp[0] - near) < 1e-3 and abs(sharp[-1] - min(far, 20.0)) < 1e-3


@app.function
def test_best_share_matches_a_scan():
    x = np.linspace(1e-4, 5.0, 500_001)
    assert abs(x[np.argmax(np.abs(np.sinc(x)) * np.sqrt(x))] - best_share()) < 2e-5
    # Fixed sensor noise only: the signal grows with the time itself, and the best travel is half a period.
    assert abs(x[np.argmax(np.abs(np.sinc(x[x < 1])) * x[x < 1])] - 0.5) < 2e-5
    # The light does not move the best time.
    t = np.linspace(1e-4, 0.03, 3000)
    best = [t[np.argmax([clarity(0.3, 0.003, q, light * q) for q in t])] for light in (1.0, 50.0)]
    assert best[0] == best[1] and abs(best[0] - best_share() * 0.003 / 0.3) < 2e-5


@app.function
def test_photon_noise():
    # 400,000 seeded counts: the standard error of the spread is about 0.1 %, the tolerance is 1 %.
    counts = np.random.default_rng(2).poisson(photons(4.0, 5.0, 2.0), 400_000)
    assert abs(counts.std() / math.sqrt(20.0) - 1.0) < 0.01


@app.function
def test_label_keeps_its_light():
    # Blur moves light, it does not remove it: the dark area is the same in every version.
    x = np.arange(-400, 401)
    still = np.sum(1.0 - label(x, 0.003, 0.3))
    assert abs(still - 13 * 0.5 * smear_px(0.003, 1.0, 0.3)) < 1.0
    for smear, circle in ((20.0, 0.0), (0.0, 15.0), (9.0, 30.0)):
        assert abs(np.sum(1.0 - label(x, 0.003, 0.3, smear, circle)) - still) < 0.5


@app.function
def test_quiz_answers():
    assert smear_px(0.6, 0.005, 0.3) == 2 * smear_px(0.3, 0.005, 0.3) and contrast(3.0, 3.0) < 1e-12
    assert abs(blur_circle_px(0.25, 0.5, 2.0) / blur_circle_px(1.0, 0.5, 2.0) - 2.0) < 1e-9
    assert abs(blur_circle_px(1.0, 0.5, 4.0) / blur_circle_px(1.0, 0.5, 2.0) - 0.5) < 1e-9
    assert photons(1.0, 1.0, 4.0) == photons(1.0, 1.0, 2.0) / 4
    assert abs(best_share() - 0.371) < 5e-4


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Motion and focus: how fast may the hand move?

    A robot hand swings toward a box and must read the label on it. In the simulator every image is sharp.
    On the real robot the stripes of the label melt into gray, and the reader fails.
    A real camera needs time to collect light, and its lens is sharp at one distance only. This notebook puts numbers on both.

    | Where this idea lives in the repository | File |
    |---|---|
    | Motion blur as the mean of several renders | [`render.py`](../../integrations/cuvslam/render.py), condition `blur` |
    | What blur does to a camera that tracks its own motion | [`integrations/cuvslam/`](../../integrations/cuvslam/README.md) |
    | Random blur in the training images of a drone | [`keypoint_data.py`](../../integrations/drone_mujoco/perception/keypoint_data.py) |

    Notation: $v$ is the speed, $t$ the exposure time, $Z$ the depth and $D$ the stripe period of the label.
    $F$ is the focal length, $N$ the aperture number and $Z_f$ the focus distance.
    Our example camera has a lens of 4 mm, pixels of 3 micrometres and 1280 columns.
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
    ## 1. The shutter is open, and the world moves on

    Think of a pen that slides while it touches the paper. A dot becomes a line.
    A point does the same on the sensor. The shutter stays open for the time $t$, and the point travels $v\,t$ to the side.
    The projection (T1) turns this travel into $b$ pixels. The pixel adds up all the light on the way (T2).
    So each pixel shows the mean over a piece of the label, $b$ pixels long.
    The formula holds for motion parallel to the image. Predict before you drag: does more distance make the label readable?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    move = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"b &= \frac{F}{\text{pixel}}\cdot\frac{v\,t}{Z} = 1333\cdot"
                r"\frac{\note{vv}{\tangle{v}}\ \text{m/s}\cdot\note{tt}{\tangle{t}}\ \text{ms}}{\note{zz}{\tangle{z}}\ \text{m}} \\[6pt]"
                r"D &= \note{dd}{\tangle{d}}\ \text{mm}"
                r"\end{aligned}"
            ),
            parameters={
                "v": {"value": 0.3, "min_value": 0.05, "max_value": 2.0, "step": 0.05, "digits": 2, "color": STATE},
                "t": {"value": 5.0, "min_value": 0.5, "max_value": 40, "step": 0.5, "digits": 1, "color": MODEL},
                "z": {"value": 0.3, "min_value": 0.1, "max_value": 1.0, "step": 0.05, "digits": 2, "color": STATE},
                "d": {"value": 3.0, "min_value": 1.0, "max_value": 10, "step": 0.5, "digits": 1, "color": DATA},
            },
            notes={"vv": "speed", "tt": "exposure time", "zz": "depth", "dd": "stripe period"},
            theme="light",
        )
    )
    return (move,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, move):
    _v, _t, _z, _d = (move.values[k] for k in ("v", "t", "z", "d"))
    move_result = {"b": smear_px(_v, _t / 1000, _z), "stripe": smear_px(_d / 1000, 1.0, _z), "travel": _v * _t,
                   "left": contrast(_v * _t, _d), "small": smear_px(_v, _t / 1000, _z) * 224 / camera()["columns"],
                   "turn": turn_smear_px(30, _t / 1000)}
    _x = np.arange(-120, 121)

    def _strip(img, title):
        return ObservablePlot(
            """
            Plot.plot({
                title, width, height, marginTop: 4, marginLeft: 20, marginRight: 20, y: { axis: null },
                x: { domain: [-120.5, 120.5], label: "image column, pixels from the center" },
                color: { type: "linear", scheme: "greys", reverse: true, domain: [0, 1] },
                marks: [ Plot.raster(z, { width: 241, height: 1, x1: -120.5, x2: 120.5, y1: 0, y2: 1, imageRendering: "pixelated" }) ],
            })
            """,
            variables={"z": [round(float(q), 3) for q in img], "title": title},
            width=640, height=110,
        )

    still_plot = _strip(label(_x, _d / 1000, _z), "At rest")
    move_plot = _strip(label(_x, _d / 1000, _z, move_result["b"]), "In motion")
    mo.vstack(
        [
            move,
            still_plot,
            move_plot,
            mo.md(rf"""
            Top: the label at rest. Bottom: the label in motion. The smear is $b = {move_result["b"]:.1f}$ pixels.
            One stripe period covers {move_result["stripe"]:.1f} pixels. The contrast left is {move_result["left"] * 100:.0f} %.
            """),
        ],
        gap=0.6,
    )
    return (move_result,)


@app.cell(hide_code=True)
def _(mo, move_result):
    mo.md(rf"""
    **Analogy.** You read a street sign from a train. A far sign glides past slowly, but its letters are small too.

    **Do.** Predict first, then drag to check:

    1. Drag $Z$ from 0.1 to 1. Does the contrast change?
    2. Set $v = 0.3$, $t = 10$ and $D = 3$. How far does the label travel, and what is left of the finest stripes?
    3. Go on to $t = 14$. Do new stripes appear? Are they real?

    **Observe.** The label travels {move_result["travel"]:.1f} mm during the exposure. Only this travel over the period counts:
    the contrast is $\lvert\sin(\pi x)/(\pi x)\rvert$ with $x = v\,t/D$. The distance cancels.
    A frame that shrinks to 224 columns for a policy still has a smear of {move_result["small"]:.1f} pixels.
    A camera that turns is different. At 30 degrees per second and your $t$, a point at the image center smears {move_result["turn"]:.1f} pixels at any depth.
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
    ## 2. A lens is sharp at one distance

    A pinhole is sharp everywhere, but it lets in almost no light. A lens has a wide opening and collects much more.
    The price: it joins the rays of a point at one distance behind the lens only (T3). The sensor sits at one fixed place.
    For a point at the focus distance $Z_f$, the rays meet exactly on the sensor.
    For any other depth they meet before it or behind it, and the sensor cuts a cone of light. The point becomes a circle.
    The cone starts as wide as the opening, which is $F/N$. So a wider opening makes a larger circle.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    focus = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"c &= \frac{F}{N}\cdot\frac{F\,\lvert Z - Z_f\rvert}{Z\,(Z_f - F)},\qquad N = \note{nn}{\tangle{n}} \\[6pt]"
                r"Z_f &= \note{ff}{\tangle{zf}}\ \text{m},\qquad Z = \note{zz}{\tangle{z}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 2.0, "min_value": 1.4, "max_value": 16, "step": 0.2, "digits": 1, "color": MODEL},
                "zf": {"value": 0.5, "min_value": 0.1, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "z": {"value": 0.2, "min_value": 0.1, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={"nn": "aperture number", "ff": "focus distance", "zz": "depth of the label"},
            theme="light",
        )
    )
    return (focus,)


@app.cell(hide_code=True)
def _(ObservablePlot, focus, mo):
    _n, _zf, _z = (focus.values[k] for k in ("n", "zf", "z"))
    _near, _far = sharp_range(_zf, _n)
    focus_result = {"c": float(blur_circle_px(_z, _zf, _n)), "near": _near, "far": _far,
                    "limit": camera()["lens"] ** 2 / (_n * (_zf - camera()["lens"]) * camera()["pixel"])}
    _depth = np.geomspace(0.1, 3.0, 160)
    circle_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            x: { type: "log", domain: [0.1, 3], label: "depth, m", ticks: [0.1, 0.2, 0.5, 1, 2, 3], tickFormat: d => String(d) },
            y: { label: "blur circle, pixels", domain: [0, 20], grid: true },
            marks: [
                Plot.rect([0], { x1: near, x2: far, y1: 0, y2: 20, fill: "#147a68", fillOpacity: 0.15 }),
                Plot.line(curve, { x: "z", y: "c", stroke: "#b45b1b", strokeWidth: 2, clip: true }),
                Plot.dot(dot, { x: "z", y: "c", r: 6, fill: "#246bce", clip: true }),
            ],
        })
        """,
        variables={"curve": [{"z": float(q), "c": float(blur_circle_px(q, _zf, _n))} for q in _depth],
                   "dot": [{"z": _z, "c": focus_result["c"]}], "near": min(max(_near, 0.1), 3.0), "far": max(min(_far, 3.0), 0.1)},
        width=400, height=240,
    )
    _x = np.arange(-100, 101)
    _img = label(_x, 0.01 * _z, _z, 0.0, focus_result["c"])
    label_plot = ObservablePlot(
        """
        Plot.plot({
            title: "The label at your depth", width, height, y: { axis: null }, x: { label: "image column" },
            color: { type: "linear", scheme: "greys", reverse: true, domain: [0, 1] },
            marks: [ Plot.raster(z, { width: 201, height: 1, x1: -100.5, x2: 100.5, y1: 0, y2: 1, imageRendering: "pixelated" }) ],
        })
        """,
        variables={"z": [round(float(q), 3) for q in _img]},
        width=240, height=150,
    )
    _end = f"{_far:.2f} m" if math.isfinite(_far) else "infinity"
    mo.vstack(
        [
            focus,
            mo.hstack([circle_plot, label_plot], justify="start", align="center", gap=1),
            mo.md(rf"""
            Green band: depths with a circle of at most one pixel, here from {_near:.2f} m to {_end}. Blue dot: your label.
            Its blur circle is {focus_result["c"]:.1f} pixels wide. The label grows with the depth here, so its stripes always cover 13 pixels.
            """),
        ],
        gap=0.6,
    )
    return (focus_result,)


@app.cell(hide_code=True)
def _(focus_result, mo):
    mo.md(rf"""
    **Analogy.** Hold a finger close to one eye and look at the wall. The finger gets soft edges. Look at the finger, and the wall gets them.

    **Do.** Predict first, then drag to check:

    1. Put the label at half the focus distance, then at twice. Which one is worse?
    2. Raise $N$ to 8. How does the green band change?
    3. Keep $N = 2$ and find a focus distance that keeps everything from 1.4 m to 3 m sharp.

    **Observe.** Toward the camera the circle grows without limit. Far away it only approaches {focus_result["limit"]:.1f} pixels.
    During a grasp the object comes close to a wrist camera. Closer than the focus distance is the bad side.
    A larger $N$ helps everywhere, but it closes the opening. The next section counts the lost light.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_focus = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_focus])
    return (check_focus,)


@app.cell(hide_code=True)
def _(check_focus, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_focus.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Why not use a very short exposure?

    A short time removes the smear, and a small opening removes the blur circle. Both also remove light.
    Light arrives as photons, one by one, like rain drops in a cup. A count of $n$ scatters by $\sqrt{n}$ (T4).
    With 10,000 photons this is 1 %. With 10 photons it is 32 %, and the image is full of grain.
    So a long exposure gives smear (section 1), and a short one gives grain. Between them lies a best time.
    We measure the clarity of the stripes as signal over noise: the contrast that is left, times $\sqrt{n}$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    shot = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{clarity} &= \sqrt{n}\ \left\lvert\frac{\sin \pi x}{\pi x}\right\rvert,\qquad"
                r" x = \frac{v\,t}{D} = \frac{\note{vv}{\tangle{v}}\cdot\note{tt}{\tangle{t}}}{D} \\[6pt]"
                r"n &= \note{ll}{\tangle{l}}\cdot t\cdot\left(\frac{2}{\note{nn}{\tangle{n}}}\right)^{2},\qquad D = \note{dd}{\tangle{d}}"
                r"\end{aligned}"
            ),
            parameters={
                "v": {"value": 0.3, "min_value": 0.05, "max_value": 2.0, "step": 0.05, "digits": 2, "color": STATE},
                "t": {"value": 8.0, "min_value": 0.5, "max_value": 40, "step": 0.1, "digits": 1, "color": MODEL},
                "d": {"value": 3.0, "min_value": 1.0, "max_value": 10, "step": 0.5, "digits": 1, "color": DATA},
                "l": {"value": 4.0, "min_value": 1.0, "max_value": 50, "step": 1, "digits": 0, "color": DATA},
                "n": {"value": 2.0, "min_value": 1.4, "max_value": 8, "step": 0.2, "digits": 1, "color": MODEL},
            },
            notes={"vv": "speed, m/s", "tt": "time, ms", "dd": "period, mm", "ll": "photons per ms at N = 2", "nn": "aperture number"},
            theme="light",
        )
    )
    return (shot,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, shot):
    _v, _t, _d, _l, _n = (shot.values[k] for k in ("v", "t", "d", "l", "n"))
    _best = best_share() * _d / _v
    _near, _far = sharp_range(0.3, _n)
    shot_result = {"best": _best, "count": photons(_l, _t, _n), "near": _near, "far": _far,
                   "yours": clarity(_v, _d, _t, photons(_l, _t, _n)), "top": clarity(_v, _d, _best, photons(_l, _best, _n))}

    def _photo(time, title):
        count = photons(_l, time, _n)
        line = label(np.arange(-90, 90), _d / 1000, 0.3, smear_px(_v, time / 1000, 0.3))
        z = np.random.default_rng(7).poisson(np.maximum(line, 0.0) * count, size=(30, 180)) / count
        return ObservablePlot(
            """
            Plot.plot({
                title, width, height, margin: 4, x: { axis: null }, y: { axis: null },
                color: { type: "linear", scheme: "greys", reverse: true, domain: [0, 1.3], clamp: true },
                marks: [ Plot.raster(z, { width: 180, height: 30, imageRendering: "pixelated" }) ],
            })
            """,
            variables={"z": [round(float(q), 2) for q in z.ravel()], "title": title},
            width=320, height=120,
        )

    _times = np.geomspace(0.1, 60.0, 240)
    clarity_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            x: { type: "log", label: "exposure time, ms", ticks: [0.1, 1, 10, 60], tickFormat: d => String(d) },
            y: { label: "clarity", grid: true, zero: true },
            marks: [
                Plot.ruleX([best], { stroke: "#147a68", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "t", y: "s", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(dot, { x: "t", y: "s", r: 6, fill: "#6f5cbd" }),
            ],
        })
        """,
        variables={"curve": [{"t": float(q), "s": clarity(_v, _d, q, photons(_l, q, _n))} for q in _times],
                   "dot": [{"t": _t, "s": shot_result["yours"]}], "best": _best},
        width=640, height=220,
    )
    mo.vstack(
        [
            shot,
            mo.hstack([_photo(_t, f"Your time: {_t:.1f} ms"), _photo(_best, f"Best time: {_best:.1f} ms")], justify="start", gap=0.5),
            clarity_plot,
            mo.md(rf"""
            Purple dot: your exposure, with {shot_result["count"]:.0f} photons in a white pixel. Dashed line: the best time.
            Your clarity is {shot_result["yours"]:.1f}, the best one is {shot_result["top"]:.1f}.
            With the focus at 0.3 m, this opening is sharp from {_near:.2f} m to {_far:.2f} m.
            """),
        ],
        gap=0.6,
    )
    return (shot_result,)


@app.cell(hide_code=True)
def _(mo, shot_result):
    mo.md(rf"""
    **Analogy.** You guess a melody from a radio with static. A short piece holds too few notes. If you hear many bars at once, they mix to noise.

    **Do.** Predict first, then drag to check:

    1. Drag $t$ down to 0.5. What replaces the smear?
    2. Raise the light from 4 to 40. Does the dashed line move?
    3. Double the speed. Where does the best time go, and how much clarity do you lose?
    4. Open the lens to $N = 1.4$. What do you win, and which depths do you lose?

    **Observe.** The best time is always the one in which the label travels {best_share():.2f} of its stripe period. Here that is {shot_result["best"]:.1f} ms.
    More light lifts the whole curve and leaves its peak in place. A wide opening buys light and pays with the sharp depth range.
    The clarity counts one pixel. A reader that averages down each stripe meets less grain than a single pixel.
    Our formula leaves out a fixed noise of the sensor. Such a noise moves the best travel up, to at most half a period.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_shot = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_shot])
    return (check_shot,)


@app.cell(hide_code=True)
def _(check_shot, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_shot.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the contrast after a smear": mo.md(r"""
            Why does the contrast become zero, and then come back? A pixel takes the mean of the wave over the travel $a = v\,t$:

            $$\frac{1}{a}\int_{-a/2}^{a/2}\cos\frac{2\pi s}{D}\,ds = \frac{\sin(\pi a/D)}{\pi a/D}.$$

            At $a = D$ the pixel sees one full period, and each period has the same mean. No stripe is left.
            Between $D$ and $2D$ the value is negative: dark and bright change places. Those stripes are false.
            In pixels, both $a$ and $D$ get the factor $f_{px}/Z$. It cancels.
            The label in the plot has bars of several widths, and the finest pattern vanishes first.
            `test_contrast_equals_a_mean_of_moments` averages 20,000 still pictures instead.
            """),
            "Derivation: the blur circle": mo.md(r"""
            Why similar triangles? The light behind the lens forms a cone, and the sensor cuts it.
            The cone starts at the opening with the width $F/N$ and ends at the meeting point $q$. The sensor stands at $q_f$.
            So the width on the sensor is

            $$c = \frac{F}{N}\cdot\frac{\lvert q - q_f\rvert}{q}.$$

            The lens equation (T3) gives $q = FZ/(Z - F)$ and $q_f = FZ_f/(Z_f - F)$. Put both in:

            $$c = \frac{F}{N}\cdot\frac{F\,\lvert Z - Z_f\rvert}{Z\,(Z_f - F)}.$$

            `test_blur_circle_against_traced_rays` bends rays at the rim of the lens and measures their gap.
            Source: M. Pharr, W. Jakob and G. Humphreys,
            [Physically Based Rendering, section 5.2.3](https://pbr-book.org/4ed/Cameras_and_Film/Projective_Camera_Models).
            """),
            "Derivation: the best travel is 0.37 of a period": mo.md(r"""
            Why does the light drop out? With $n = L\,t$ and $x = v\,t/D$ the clarity is a fixed factor times

            $$\sqrt{x}\ \frac{\sin \pi x}{\pi x} = \frac{\sin \pi x}{\pi\sqrt{x}}.$$

            The factor $\sqrt{L D/v}$ holds the light and moves no peak. Set the slope to zero, with $y = \pi x$:

            $$\cos y \cdot \sqrt{y} = \frac{\sin y}{2\sqrt{y}} \quad\Longrightarrow\quad \tan y = 2y.$$

            The first solution is $y = 1.166$, so $x = 0.371$. The contrast there is 79 %.
            `test_best_share_matches_a_scan` finds the same peak in a table of 500,001 values.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _rows = "\n".join(f"    | {name} | {sharp:.1f} cm | {blurred:.1f} cm | {blurred / sharp:.1f} |" for name, sharp, blurred in measured_errors())
    mo.md(rf"""
    ## 4. On a robot

    The MuJoCo camera of the lesson below is a pinhole with an exposure time of zero. It shows neither of the two blurs.
    What does a robot lose on real images? The [cuVSLAM lesson](../../integrations/cuvslam/README.md) measured one case.
    A pair of cameras flies through a room and computes its own path. We flew the same paths at the same speed twice.
    In the second run, each image is the mean of 6 renders over an exposure of 25 ms.

    | Median position error, 20 flights | Sharp images | Blurred images | Factor |
    |:---|---:|---:|---:|
{_rows}

    Source: [`cuvslam_room.json`](../../integrations/cuvslam/results/cuvslam_room.json). Each flight takes 30 s and covers about 31 m.
    The motion sensor does not see blur, so it helps in both cases.

    Three rules follow for your own camera:

    | Step | Rule |
    |:---|:---|
    | Choose the exposure | Take the finest detail $D$ that the robot needs. Keep $v\,t$ near {best_share():.2f} $D$ or below. |
    | Too dark at this time? | Add a lamp first. A wider opening costs sharp depth, a longer time costs detail. |
    | Train on simulated images | Average renders over the exposure time. Take enough of them that neighbours lie less than a pixel apart. |

    The drone lesson blurs half of its varied training images by a random amount, equally in all directions.
    The motion blur of section 1 has one direction. We have not measured if this difference matters for the gate networks.
    The game Detroit: Become Human draws both blurs on purpose. The article
    [Behind the Pretty Frames: Detroit: Become Human](https://mamoniem.com/behind-the-pretty-frames-detroit-become-human/) shows the steps in one frame.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Teach back

            **Teach back.** Boxes pass a camera at 0.5 m/s. The label has a stripe period of 5 mm.
            Which exposure time is best? A colleague wants to hang the camera twice as high against the smear. What do you say?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The label may travel {best_share():.2f} of 5 mm, which is {best_share() * 5:.1f} mm. At 0.5 m/s this takes {best_share() * 5 / 0.5:.1f} ms.
            The height does not help. The smear halves, but the stripes in the image halve as well.
            """)}),
            mo.md(r"""
            **Gap check.** If the height fooled you, reread section 1. If the time did not come, reread section 3.
            For the mean over a wave, see [Sampling and interpolation](07_sampling_interpolation.py), second derivation.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 6. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
