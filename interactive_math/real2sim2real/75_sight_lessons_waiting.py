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
def measured_students():
    """Four groups of pi0.5 students: (camera, teacher runs, training steps, successes, tries, successes of each network, fallen bottles).

    Source: real2sim2real/results/student_sight.json; the training steps: real2sim2real/docs/comparisons.md, the table of the same test.
    Every group has four networks. They differ in the random start of the training. Each network made 100 tries in simulation.
    """
    return [
        ("normal, 60 degrees", 200, 5000, 18, 400, (3, 6, 2, 7), 99),
        ("like an eye", 200, 5000, 15, 400, (0, 3, 5, 7), 118),
        ("zoomed, 35 degrees", 200, 5000, 30, 400, (7, 6, 5, 12), 93),
        ("zoomed, 35 degrees", 1000, 10000, 63, 400, (9, 12, 20, 22), 98),
    ]


@app.function
def measured_answers():
    """One answer of pi0.5 on five GPUs: (GPU, median milliseconds, share of the answer in which the GPU has no work).

    Source: real2sim2real/results/policy_speed.json, keys p50_ms and nsight.waiting.
    """
    return [
        ("RTX PRO 6000", 62.4, 0.298),
        ("H100 NVL", 64.8, 0.461),
        ("A100", 93.6, 0.309),
        ("L40S", 100.1, 0.297),
        ("RTX A6000", 145.0, 0.223),
    ]


@app.function
def lens_density(angle_deg, fov_deg, n=224):
    """Pixels for each degree in a normal picture, at an angle from its middle. Zero outside the view.

    A flat picture puts the angle r at f tan(r) pixels from the middle, with f = (n / 2) / tan(fov / 2).
    """
    r = np.radians(np.asarray(angle_deg, dtype=float))
    f = (n / 2) / math.tan(math.radians(fov_deg) / 2)
    return np.where(r <= math.radians(fov_deg) / 2 + 1e-12, f / np.cos(r) ** 2 * math.pi / 180, 0.0)


@app.function
def eye_density(angle_deg, a, edge_deg=30.0, n=224):
    """Pixels for each degree in the picture of the eye camera: (n / 2) / (ln(1 + edge / a) (a + r)). Zero outside.

    The rule of real2sim2real/foveate.py (eccentricity), solved for the pixel and then differentiated.
    """
    r = np.asarray(angle_deg, dtype=float)
    return np.where(r <= edge_deg + 1e-12, (n / 2) / (math.log(1 + edge_deg / a) * (a + r)), 0.0)


@app.function
def bottle_angle(pixels=8.0, fov_deg=60.0, n=224):
    """The angle in degrees under which the camera sees the bottle: 8 pixels in the middle of the normal picture."""
    f = (n / 2) / math.tan(math.radians(fov_deg) / 2)
    return math.degrees(2 * math.atan(pixels / 2 / f))


@app.function
def width_in_pixels(kind, off_deg, setting, size_deg, n=224, edge_deg=30.0):
    """How many pixels wide a thing of size_deg looks, off_deg away from the middle. setting: field of view or a."""
    grid = np.linspace(off_deg - size_deg / 2, off_deg + size_deg / 2, 401)
    values = lens_density(np.abs(grid), setting, n) if kind == "lens" else eye_density(np.abs(grid), setting, edge_deg, n)
    return float(np.sum((values[1:] + values[:-1]) / 2 * np.diff(grid)))


@app.function
def eye_wins_until(a, fov_deg=60.0, edge_deg=30.0):
    """The angle from the middle at which the eye camera stops being sharper than the normal one."""
    grid = np.linspace(0, edge_deg, 30_001)
    better = eye_density(grid, a, edge_deg) > lens_density(grid, fov_deg)
    return float(grid[better].max()) if better.any() else 0.0


@app.function
def wilson(successes, tries, z=1.96):
    """The 95 % range for the true success rate (Wilson interval)."""
    p = successes / tries
    middle = (p + z * z / (2 * tries)) / (1 + z * z / tries)
    half = z * math.sqrt(p * (1 - p) / tries + z * z / (4 * tries * tries)) / (1 + z * z / tries)
    return middle - half, middle + half


@app.function
def tries_until_apart(low_rate, high_rate, step=100, most=20_000):
    """The smallest number of tries (a multiple of step) at which the two ranges no longer touch, with unchanged shares."""
    for n in range(step, most + 1, step):
        if wilson(low_rate * n, n)[1] < wilson(high_rate * n, n)[0]:
            return n
    return None


@app.function
def answer_time(total_ms, waiting, faster):
    """Time of one answer when the GPU works `faster` times as fast and the waiting part stays: Amdahl's law."""
    return total_ms * (waiting + (1 - waiting) / faster)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("A picture keeps its 224 pixels in a row. What does a zoom cost?",
         "The edge of the view. The same pixels cover a smaller angle, so the middle gets more of them and the outside gets none."),
        ("When is a camera that works like an eye worse than a normal one?",
         "When it looks at the wrong place. A few degrees from its gaze it has fewer pixels for each degree than a normal camera."),
        ("One group has more lessons and more training steps, and it does better. What helped?",
         "Unknown. Two things changed at once. A third group that changes only one of them would tell."),
        ("Four networks with 100 tries each: why is that less than 400 separate tries?",
         "The tries of one network share its luck in training. The networks can differ more than coin throws do."),
        ("The GPU has no work in 46 % of an answer. What does a GPU with twice the speed save?",
         "Half of the other 54 %, so 27 % of the time. Even an endlessly fast GPU leaves the 46 %."),
        ("Why can the answer time not explain failures in our simulation?",
         "The simulated world stands still while the policy computes. A real world moves on."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Half a row holds 112 pixels",
         "A picture of 224 x 224 pixels has 112 pixels from its middle to its edge, for every lens."),
        ("T2", "Fewer tries, wider range",
         "With the same share of successes, fewer separate tries give a wider 95 % range for the true rate."),
        ("T3", "An answer is work plus waiting",
         "During an answer the GPU either works or has no work. The two times add up to the answer time."),
        ("T4", "The test world stands still",
         "In our test the simulated world takes no step while the policy computes its answer."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Sharp middle, coarse edge", ["T1"]),
        ("C", "What 400 tries can tell", ["P", "T2"]),
        ("W", "Waiting sets a floor", ["T3"]),
        ("G", "Which limit to attack first", ["C", "W", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "A camera has 3.4 pixels for each degree. A bottle covers 2.4 degrees. How wide is it in the picture?",
         "About 8 pixels", ["About 1.4 pixels", "About 58 pixels"],
         "3.4 x 2.4 = 8.2. If this was new, read [The pinhole camera](../perception/01_pinhole_camera.py)."),
        ("footing", "A policy plays 5 actions, each for 0.1 s, and then looks again. How long does it move without a new look?",
         "0.5 s", ["0.1 s", "5 s"],
         "5 x 0.1 s = 0.5 s. If this was new, read [Demos to policy](12_demos_to_policy.py)."),
        (1, "The zoomed camera sees 35 instead of 60 degrees. What happens to a cup at the edge of the old view?",
         "It leaves the picture", ["It gets more pixels", "It keeps its pixels"],
         "The new picture ends at 17.5 degrees from the middle. A cup at 28 degrees is outside."),
        (1, "The eye camera looks 20 degrees past the bottle. Compare it with the normal camera.",
         "The normal one sees it sharper", ["The eye still sees it sharper", "Both see it equally sharp"],
         "At 20 degrees the eye has 2.1 pixels for each degree and the normal camera 3.8."),
        (2, "Group A: 18 of 400, group B: 30 of 400. Their 95 % ranges overlap. What follows?",
         "The test leaves it open", ["Both are equally good", "B is the better camera"],
         "An overlap is no proof of equality and no proof of a difference. More tries can decide it."),
        (2, "The last group had five times the lessons and twice the steps. How do you find out what helped?",
         "Change only one of them", ["Repeat the same group", "Double both once more"],
         "A group with 1,000 lessons and the old number of steps would separate the two."),
        (3, "The GPU works in half of the answer time. You buy one that is endlessly fast. How long is an answer?",
         "Half as long", ["Almost no time", "A quarter as long"],
         "The waiting half stays (T3). The total can never fall below it."),
        (3, "In our test the policy needs 60 or 600 ms. What changes in the simulated success rate?",
         "Nothing", ["It falls a little", "It falls by ten times"],
         "The simulated world stands still during the answer (T4). This is a limit of the test."),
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
def test_both_cameras_spend_the_same_pixels():
    # The area under each curve, from the middle to the edge of the view, is half a row of the picture (T1).
    def area(values, grid):
        return float(np.sum((values[1:] + values[:-1]) / 2 * np.diff(grid)))

    for fov in (30, 35, 60, 90):
        grid = np.linspace(0, fov / 2, 20_001)
        assert abs(area(lens_density(grid, fov), grid) - 112) < 1e-3
    for a in (2, 3.5, 10, 20):
        grid = np.linspace(0, 30, 20_001)
        assert abs(area(eye_density(grid, a), grid) - 112) < 1e-3


@app.function
def test_eye_density_against_the_rule_of_the_repository():
    # foveate.py goes from the pixel to the angle: r(rho) = a ((1 + edge / a)^rho - 1). Its slope, turned over, is the density.
    for a in (2.0, 3.5, 12.0):
        rho = np.linspace(0, 1, 100_001)
        r = a * ((1 + 30 / a) ** rho - 1)
        middle = (r[1:] + r[:-1]) / 2
        density = 112 * np.diff(rho) / np.diff(r)
        assert np.allclose(density, eye_density(middle, a), rtol=1e-6)


@app.function
def test_width_against_a_projection():
    size = bottle_angle()
    assert abs(width_in_pixels("lens", 0, 60, size) - 8) < 1e-3
    f = 112 / math.tan(math.radians(17.5))
    direct = f * (math.tan(math.radians(10 + size / 2)) - math.tan(math.radians(10 - size / 2)))
    assert abs(width_in_pixels("lens", 10, 35, size) - direct) < 1e-3
    scale = 112 / math.log(1 + 30 / 3.5)
    assert abs(width_in_pixels("eye", 0, 3.5, size) - 2 * scale * math.log(1 + size / 2 / 3.5)) < 1e-2


@app.function
def test_waiting_floor_against_a_time_line():
    # Second way: build an answer from pieces of work and pauses, make only the work faster, and add up the time.
    rng = np.random.default_rng(0)
    work, pause = rng.random(30), rng.random(30)
    total, waiting = work.sum() + pause.sum(), pause.sum() / (work.sum() + pause.sum())
    for faster in (1, 2, 5, 20):
        assert abs(answer_time(total, waiting, faster) - (work.sum() / faster + pause.sum())) < 1e-9
    assert answer_time(100, 0.5, 1e12) - 50 < 1e-6


@app.function
def test_wilson_against_a_search():
    # The range holds every rate whose distance to the measured share is at most 1.96 standard errors of that rate.
    p = np.linspace(1e-6, 1 - 1e-6, 1_000_001)
    for k, n in ((18, 400), (63, 400), (30, 400)):
        inside = p[np.abs(k / n - p) <= 1.96 * np.sqrt(p * (1 - p) / n)]
        low, high = wilson(k, n)
        assert abs(inside.min() - low) < 2e-6 and abs(inside.max() - high) < 2e-6


@app.function
def test_numbers_that_the_text_quotes():
    groups = measured_students()
    assert all(sum(g[5]) == g[3] and g[4] == 400 for g in groups)
    ranges = [tuple(round(100 * v, 1) for v in wilson(g[3], g[4])) for g in groups]
    assert ranges == [(2.9, 7.0), (2.3, 6.1), (5.3, 10.5), (12.5, 19.6)]
    assert tries_until_apart(18 / 400, 30 / 400) == 1000
    size = bottle_angle()
    assert round(size, 1) == 2.4 and round(width_in_pixels("lens", 0, 35, size)) == 15 and round(width_in_pixels("eye", 0, 3.5, size)) == 29
    assert round(eye_wins_until(3.5)) == 11
    assert round(math.sqrt(100 * 0.1575 * (1 - 0.1575)), 1) == 3.6 and round(float(np.std(groups[3][5], ddof=1)), 1) == 6.2
    h100 = measured_answers()[1]
    assert round(answer_time(h100[1], h100[2], 2)) == 47 and round(h100[1] * h100[2]) == 30


@app.function
def test_quiz_answers():
    assert round(3.4 * bottle_angle(), 0) == 8 and abs(5 * 0.1 - 0.5) < 1e-12
    assert float(lens_density(28, 35)) == 0 and float(lens_density(28, 60)) > 0
    assert round(float(eye_density(20, 3.5)), 1) == 2.1 and round(float(lens_density(20, 60)), 1) == 3.8
    assert answer_time(1.0, 0.5, 1e9) - 0.5 < 1e-6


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
    return DATA, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    _g = measured_students()
    mo.md(rf"""
    # Sight, lessons, waiting: what holds a large policy back

    A policy is a program that turns pictures into motions. We took the large policy pi0.5 and trained it further on a simulated table.
    The robot should carry a bottle to its goal. After 200 runs of a scripted teacher it did so in {_g[0][3]} of {_g[0][4]} tries.
    Three limits come to mind. The bottle is tiny in the picture. The lessons are few. The robot waits for each answer.
    This notebook computes what each limit does, and shows what our tests say about it.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The camera that sees like an eye | [`foveate.py`](../../real2sim2real/foveate.py) |
    | The tries of all students | [`student_sight.json`](../../real2sim2real/results/student_sight.json) |
    | The loop that runs a try | [`rollout.py`](../../real2sim2real/policy/rollout.py) |
    | The answer time on six GPUs | [`policy_speed.json`](../../real2sim2real/results/policy_speed.json) |

    [pi0.5 in a picture](61_pi05_picture.py) shows how this policy works, and [LoRA](63_lora_small_parts.py) how we train it.
    All tries ran in the simulator MuJoCo, and none on a real robot.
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
    mo.md(rf"""
    ## 1. Where do the pixels go?

    pi0.5 reads pictures of 224 x 224 pixels. In the normal picture the bottle is only about 8 pixels wide.
    A larger picture would not fit the network. So the question is where to spend the pixels we have (T1).

    Let $r$ be the angle from the middle of the picture, in degrees. The density $d$ says how many pixels one degree gets.
    A normal lens with the field of view $\varphi$ spreads them almost evenly. A smaller $\varphi$ is a zoom.
    The eye camera crowds them around its gaze, the direction in which it looks. The number $a$ sets how strongly.
    FOVI-Dex ([Blauch et al., 2026](https://arxiv.org/abs/2612.35975)) uses this rule to train robot hands. Our code is separate.

    The bottle covers {bottle_angle():.1f} degrees. Its width in pixels is about the density times this angle.
    Predict before you drag: which camera shows the bottle best, and when does that fail?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    sight = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"d_\text{lens}(r) &= \frac{112}{\tan(\varphi/2)}\cdot\frac{1}{\cos^2 r}\cdot\frac{\pi}{180},\qquad \varphi = \note{ff}{\tangle{f}}^\circ \\[8pt]"
                r"d_\text{eye}(r) &= \frac{112}{\ln(1 + 30/a)}\cdot\frac{1}{a + r},\qquad a = \note{aa}{\tangle{a}}^\circ \\[8pt]"
                r"r &= \note{rr}{\tangle{r}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "f": {"value": 60, "min_value": 30, "max_value": 90, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "a": {"value": 3.5, "min_value": 2.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": STATE},
                "r": {"value": 0, "min_value": 0, "max_value": 28, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"ff": "field of view of the lens", "aa": "how strongly the eye crowds", "rr": "bottle to middle"},
            theme="light",
        )
    )
    return (sight,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sight):
    _f, _a, _r = sight.values["f"], sight.values["a"], sight.values["r"]
    _size = bottle_angle()
    _grid = np.linspace(0, 30, 121)
    _names = ["normal lens", "like an eye"]
    _rows = [{"r": float(g), "d": float(d), "camera": name}
             for name, values in zip(_names, (lens_density(_grid, _f), eye_density(_grid, _a)))
             for g, d in zip(_grid, values) if d > 0]
    _lens, _eye = width_in_pixels("lens", _r, _f, _size), width_in_pixels("eye", _r, _a, _size)
    sight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "angle from the middle of the picture, degrees", domain: [0, 30] },
            y: { label: "pixels for each degree", domain: [0, 21], grid: true },
            color: { legend: true, domain: names, range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.rectY([{ a: Math.max(0, r - size / 2), b: Math.min(30, r + size / 2) }], { x1: "a", x2: "b", y: 21, fill: "#147a68", fillOpacity: 0.18 }),
                Plot.line(rows, { x: "r", y: "d", stroke: "camera", strokeWidth: 2.2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _rows, "names": _names, "r": _r, "size": _size},
        width=640,
        height=280,
    )
    _lens_text = f"**{_lens:.0f} pixels** wide" if _lens >= 0.5 else "**outside** the view"
    mo.vstack(
        [
            sight,
            sight_plot,
            mo.md(rf"""
            Green: the bottle, {_r:.0f} degrees from the middle. In the normal picture it is {_lens_text}, in the eye picture **{_eye:.0f} pixels**.
            From the middle to the edge of its view, each curve has the same area: 112 pixels.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _size = bottle_angle()
    mo.md(rf"""
    **Analogy.** You have one jar of butter for the bread. Spread it thin everywhere, or put most of it where you bite first.

    **Do.** Predict first, then drag to check:

    1. Keep the bottle in the middle, $r = 0$. Zoom the lens from 60 to 35 degrees. How wide is the bottle now?
    2. Go back to 60 degrees and drag $r$ to 20. Which camera is sharper there?
    3. Drag $a$ from 3.5 to 20. What happens to the blue curve?

    **Observe.** In the middle the bottle grows from 8 pixels to {width_in_pixels("lens", 0, 35, _size):.0f} with the zoom, and to {width_in_pixels("eye", 0, 3.5, _size):.0f} with the eye.
    The zoom pays with the edge of the view. The eye pays with a coarse edge.
    Beyond about {eye_wins_until(3.5):.0f} degrees from its gaze, the eye is worse than the normal camera at 60 degrees.
    So the eye only helps if something points it at the bottle. In our test it looks at the color of the bottle.
    With a large $a$ the blue curve gets flatter. The eye then gives up sharpness in the middle for a better edge.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_sight = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_sight])
    return (check_sight,)


@app.cell(hide_code=True)
def _(check_sight, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_sight.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Did sharper sight help?

    The arithmetic says that the bottle gets more pixels. It does not say that the robot gets better. For that we need tries.
    We trained four groups of networks. The first three saw the same number of lessons through three cameras.
    The last group kept the zoom. It got five times as many teacher runs and twice as many training steps.
    Each group has four networks with 100 tries each, so 400 tries.

    A share from 400 tries is not the true rate. The 95 % range says which rates fit the count (T2).
    [Success rates and their error bars](../learning/04_success_rate_intervals.py) derives it.
    The number $n$ below answers a planning question. Say the shares stay as we measured them. How narrow would the ranges be after $n$ tries?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    tries = mo.ui.anywidget(
        TangleLatex(
            latex=r"\text{half of the range} \approx 1.96\,\sqrt{\frac{p\,(1-p)}{n}},\qquad n = \note{nn}{\tangle{n}}",
            parameters={"n": {"value": 400, "min_value": 100, "max_value": 3000, "step": 100, "digits": 0, "color": DATA}},
            notes={"nn": "tries for each group"},
            theme="light",
        )
    )
    return (tries,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tries):
    _n = int(tries.values["n"])
    _rows = []
    for _camera, _lessons, _steps, _k, _of, _, _ in measured_students():
        _low, _high = wilson(_k / _of * _n, _n)
        _rows.append({"group": f"{_camera}, {_lessons:,} runs", "p": 100 * _k / _of, "low": 100 * _low, "high": 100 * _high})
    tries_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 210, marginBottom: 40, marginRight: 20,
            x: { label: "bottles at the goal, % of the tries", domain: [0, 26], grid: true },
            y: { label: null, domain: rows.map(d => d.group) },
            marks: [
                Plot.ruleY(rows, { y: "group", x1: "low", x2: "high", stroke: "#b45b1b", strokeWidth: 5, strokeOpacity: 0.55 }),
                Plot.dot(rows, { y: "group", x: "p", fill: "#147a68", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=640,
        height=220,
    )
    _gap = _rows[2]["low"] - _rows[0]["high"]
    _verdict = "do not touch any more" if _gap > 0 else "still overlap"
    _source = "This is our measurement." if _n == 400 else "This is a plan, not a measurement: we made 400 tries."
    mo.vstack(
        [
            tries,
            tries_plot,
            mo.md(rf"""
            Dot: the share that we measured. Bar: the 95 % range for {_n:,} tries. {_source}
            With {_n:,} tries the ranges of the normal and the zoomed camera (200 runs) **{_verdict}**.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _groups = measured_students()
    _table = "\n".join(
        f"    | {c} | {t:,} | {s:,} | {k} of {n} | {', '.join(map(str, each))} | {down} |" for c, t, s, k, n, each, down in _groups)
    _rate = _groups[3][3] / _groups[3][4]
    mo.md(rf"""
    **Analogy.** Two runners race once, and one wins by a step. You would ask for more races before you bet.

    **Do.** Predict first, then drag to check:

    1. Leave $n$ at 400. Which groups can you tell apart?
    2. How many tries separate the normal from the zoomed camera with 200 runs?
    3. Drag $n$ to 100. Which statement is left?

    **Observe.** With 400 tries the first three ranges overlap. So the test shows no winner among the three cameras.
    About {tries_until_apart(_groups[0][3] / 400, _groups[2][3] / 400):,} tries for each group would separate normal and zoomed, if the shares stay the same.
    Only the last group lies clearly above the others:

    | Camera | Teacher runs | Training steps | At the goal | Each network | Bottle fell |
    |:---|---:|---:|---:|:---:|---:|
{_table}

    One network of the first row trained for 4,000 steps only.
    Read the last row with care. It has more lessons and more steps, so we cannot say which of the two helped.
    Its four networks also differ more than throws of a coin do. For 100 tries at {100 * _rate:.0f} % chance gives a spread of
    {math.sqrt(100 * _rate * (1 - _rate)):.1f}, and we see {np.std(_groups[3][5], ddof=1):.1f}. So the honest range is wider than the bar.

    The scripted teacher knows the true place of the bottle. It succeeds in 790 of its 1,000 runs, and only these became lessons.
    The best students reach {_groups[3][3]} of {_groups[3][4]}. Much is left to learn between the two.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_tries = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_tries])
    return (check_tries,)


@app.cell(hide_code=True)
def _(check_tries, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_tries.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The robot waits for its answer

    One answer of pi0.5 holds 10 actions. We measured how long a GPU needs for it, and how much of that time it has work.
    The profiler Nsight Systems shows both. In the gaps no computation runs on the GPU.

    Let $T_1$ be the answer time today and $w$ the share of it without work. Now the GPU gets $s$ times as fast.
    Only the working part shrinks, and the gaps stay (T3). This is Amdahl's law.
    The start values belong to an H100. Predict before you drag: does a GPU with twice the speed halve the time?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    wait = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"T &= T_1\left(w + \frac{1-w}{s}\right),\qquad T_1 = \note{tt}{\tangle{t}}\ \text{ms} \\[6pt]"
                r"w &= \note{ww}{\tangle{w}},\qquad s = \note{ss}{\tangle{s}}"
                r"\end{aligned}"
            ),
            parameters={
                "t": {"value": 65, "min_value": 40, "max_value": 150, "step": 1, "digits": 0, "color": DATA},
                "w": {"value": 0.46, "min_value": 0.0, "max_value": 0.8, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "s": {"value": 1.0, "min_value": 1.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": STATE},
            },
            notes={"tt": "answer time today", "ww": "share without work", "ss": "times as fast"},
            theme="light",
        )
    )
    return (wait,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, wait):
    _t, _w, _s = wait.values["t"], wait.values["w"], wait.values["s"]
    _now, _floor = answer_time(_t, _w, _s), _t * _w
    _grid = np.linspace(1, 20, 96)
    wait_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "GPU works this many times as fast", domain: [1, 20] },
            y: { label: "one answer, ms", domain: [0, 155], grid: true },
            marks: [
                Plot.areaY(rows, { x: "s", y1: 0, y2: "floor", fill: "#b45b1b", fillOpacity: 0.25 }),
                Plot.areaY(rows, { x: "s", y1: "floor", y2: "t", fill: "#246bce", fillOpacity: 0.25 }),
                Plot.line(rows, { x: "s", y: "t", stroke: "#246bce", strokeWidth: 2.2 }),
                Plot.dot([{ s, t: now }], { x: "s", y: "t", fill: "#246bce", r: 6 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": [{"s": float(g), "t": float(answer_time(_t, _w, g)), "floor": float(_floor)} for g in _grid], "s": _s, "now": float(_now)},
        width=640,
        height=260,
    )
    mo.vstack(
        [
            wait,
            wait_plot,
            mo.md(rf"""
            Blue: the GPU works. Orange: it has no work. One answer takes **{_now:.0f} ms**, which is {_t / _now:.2f} times as fast as today.
            No GPU gets below **{_floor:.0f} ms** while the gaps stay.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _rows = measured_answers()
    _table = "\n".join(f"    | {g} | {t:.0f} ms | {100 * w:.0f} % | {t * w:.0f} ms |" for g, t, w in _rows)
    _t, _w = _rows[1][1:]
    mo.md(rf"""
    **Analogy.** A cook buys a stove with twice the heat. The dinner is not ready in half the time, because the shopping takes as long as before.

    **Do.** Predict first, then drag to check:

    1. Set $s = 2$. How far does the answer time fall?
    2. Go back to $s = 1$ and lower $w$ from 0.46 to 0.23. Does the time change in this formula?
    3. Set $s = 20$, then lower $w$ again. Which of the two numbers matters now?

    **Observe.** Twice the speed brings the H100 from {_t:.0f} to {answer_time(_t, _w, 2):.0f} ms, and not to {_t / 2:.0f} ms.
    At $s = 1$ the share $w$ only splits the same time in a different way. With a fast GPU almost only the gaps are left.
    So the next step for this server is to find out what fills the gaps, and not to buy a faster GPU.

    | GPU | One answer (median of 100) | GPU has no work | Floor |
    |:---|---:|---:|---:|
{_table}

    The share comes from a run under the profiler, which is a little slower. So the floor is an estimate.
    A sixth GPU, the older V100, needs 1.09 s for one answer. We did not profile it.

    What does the wait mean for our test? The robot plays 5 actions of 0.1 s for each answer. So it moves for 0.5 s before it needs the next one.
    In simulation the world stands still while the policy computes (T4). Not one of the failures in section 2 comes from the wait.
    A real bottle that rolls does not stand still. There the answer time adds to the age of the picture. We have not measured that.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_wait = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_wait])
    return (check_wait,)


@app.cell(hide_code=True)
def _(check_wait, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_wait.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the density of a normal lens": mo.md(r"""
            A flat picture puts a point at the angle $r$ at the distance $u = f \tan r$ from the middle. Here $f$ is the focal length in pixels.
            The edge of the view lies at $\varphi/2$ and at 112 pixels (T1). So $f = 112 / \tan(\varphi/2)$.
            The density is the slope of $u$: how many pixels one more step of angle adds.

            $$\frac{du}{dr} = \frac{f}{\cos^2 r}.$$

            The factor $\pi/180$ turns this from "for each radian" into "for each degree".
            At $\varphi = 60^\circ$ and $r = 0$: $f = 112/0.577 = 194$ pixels, and $194 \cdot \pi/180 = 3.4$ pixels for each degree.
            """),
            "Derivation: the density of the eye camera": mo.md(r"""
            The rule in `foveate.py` starts from the pixel. Let $\rho$ be the distance from the middle, from 0 to 1. The pixel looks at the angle

            $$r(\rho) = a\left(\left(1 + \tfrac{30}{a}\right)^{\rho} - 1\right).$$

            Solve for $\rho$: $\rho = \ln(1 + r/a) / \ln(1 + 30/a)$. The slope of $112\,\rho$ is the density:

            $$d_\text{eye}(r) = \frac{112}{\ln(1 + 30/a)}\cdot\frac{1}{a + r}.$$

            The slope is large at $r = 0$ and falls with $r$. `test_both_cameras_spend_the_same_pixels` checks that the area is 112 pixels for each camera.
            """),
            "Derivation: Amdahl's law": mo.md(r"""
            Split the answer time today into gaps and work: $T_1 = w T_1 + (1-w) T_1$ (T3).
            A GPU with $s$ times the speed needs $(1-w) T_1 / s$ for the same work. The gaps do not change. Add both parts:

            $$T = T_1\left(w + \frac{1-w}{s}\right).$$

            For a very large $s$ the second part vanishes, and $w T_1$ is left. This is the floor.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Which limit first?

    | Limit | What the computation says | What the tests say | Next step |
    |:---|:---|:---|:---|
    | Sight | A zoom or an eye gives the bottle 2 to 4 times the pixels | No clear winner among three cameras with 200 teacher runs | More tries, or a network that must name the place of the bottle |
    | Lessons | Nothing: a formula cannot tell how fast a network learns | More lessons and more steps together helped | Change only one of the two |
    | Waiting | A floor stays, even with an endlessly fast GPU | The world of our test does not move during the wait | Test with a moving bottle, or on a robot |

    The table does not name one guilty limit. It says which test can come next, and what the last test could not see.
    A small network that gets places as numbers, and no picture, is the topic of [Noise in the lessons](69_noise_in_the_lessons.py).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Teach back

            **Teach back.** A friend trains a robot policy and says: "It fails because the GPU is too slow. I will buy a better one."
            The tests ran in a simulator that waits for the policy. What do you answer, and which two numbers do you ask for?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The simulator stood still during each answer. So the slow GPU did not cause these failures, and a better one will not remove them.
            Ask for the number of tries behind the success rate. Ask for the share of the answer in which the GPU has no work.
            The first tells how sure the rate is. The second tells how much a faster GPU could save at all.
            """)}),
            mo.md(r"""
            **Gap check.** If the standing world did not come to mind, reread the end of section 3.
            If you would trust 18 against 30 of 400, reread section 2.
            For the queue of a server that answers many robots, see [Serving](../mlsys/05_serving_queues.py).
            For the time budget on the robot itself, see [On the robot](../mlsys/06_edge_budget.py).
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
