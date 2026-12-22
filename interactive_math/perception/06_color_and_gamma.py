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
def srgb_encode(light):
    """Linear light 0 to 1 -> sRGB value 0 to 1 (IEC 61966-2-1)."""
    x = np.asarray(light, dtype=float)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0.0031308), 1.0 / 2.4) - 0.055)


@app.function
def srgb_decode(value):
    """sRGB value 0 to 1 -> linear light 0 to 1 (IEC 61966-2-1)."""
    v = np.asarray(value, dtype=float)
    return np.where(v <= 0.04045, v / 12.92, np.power((np.maximum(v, 0.04045) + 0.055) / 1.055, 2.4))


@app.function
def to_code(light):
    """The 8-bit number in the image file: clip to 0..1, encode, scale to 0..255, round."""
    return np.rint(255.0 * srgb_encode(np.clip(light, 0.0, 1.0))).astype(int)


@app.function
def from_code(code):
    """Linear light of an 8-bit sRGB code."""
    return srgb_decode(np.asarray(code, dtype=float) / 255.0)


@app.function
def mix(light_a, light_b, share):
    """A pixel that covers two areas: `share` of A, the rest of B. The right code, and the code from averaged codes."""
    right = to_code(share * light_a + (1.0 - share) * light_b)
    naive = share * to_code(light_a) + (1.0 - share) * to_code(light_b)
    return int(right), int(np.rint(naive))


@app.function
def expose(scene, stops):
    """One exposure step (stop) doubles the light on the sensor. The sensor is full at 1. Returns (light, is_full)."""
    raw = np.asarray(scene, dtype=float) * 2.0**stops
    return np.minimum(raw, 1.0), raw >= 1.0


@app.function
def gray_steps():
    """A test scene (ours): seven gray cards, each with twice the light of the one before it."""
    return 0.02 * 2.0 ** np.arange(7)


@app.function
def table_scene():
    """Three objects on a table (ours): linear albedo in red, green, blue."""
    return {"gray cup": np.array([0.40, 0.40, 0.40]), "red apple": np.array([0.45, 0.06, 0.05]),
            "wood block": np.array([0.42, 0.26, 0.14])}


@app.function
def white_balance(light_rgb, gains_rgb):
    """Codes of the three objects under a colored lamp, after one gain for each channel (applied to linear light)."""
    lamp, gains = np.asarray(light_rgb, dtype=float), np.asarray(gains_rgb, dtype=float)
    return {name: to_code(a * lamp * gains) for name, a in table_scene().items()}


@app.function
def css_code(code):
    """CSS color of an RGB triple of codes, or of one gray code."""
    r, g, b = np.broadcast_to(np.asarray(code, dtype=int), (3,))
    return f"rgb({r},{g},{b})"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Code 128 is about half of 255. How much of the full light does it mean in sRGB?",
         "About 22 %. The codes follow a curve that spends more of them on dark tones."),
        ("Why must a program decode sRGB before it averages pixels?",
         "Light adds up, codes do not. The mean of codes gives a pixel that is too dark."),
        ("What does one stop of exposure do?",
         "It doubles the light that the sensor collects. Two stops give a factor of four."),
        ("Why can no later step repair a clipped highlight?",
         "Every light above the full level gets the same code 255. The difference is gone from the file."),
        ("What does white balance multiply, and what is the goal?",
         "One gain for each color channel, on linear light. A gray object then gets three equal codes."),
        ("Name three sources of a color gap between a simulator and a camera.",
         "The transfer curve, the exposure and the white balance."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Light adds up",
         "The light from two sources on one sensor pixel is the sum of the light of each source."),
        ("T2", "sRGB is a fixed curve",
         "The standard IEC 61966-2-1 defines one strictly rising curve from linear light to the sRGB value."),
        ("T3", "8 bits hold 256 codes",
         "An 8-bit channel stores a whole number from 0 to 255, and nothing above 255."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "Average light, not codes", ["T1", "T2"]),
        ("X", "Exposure scales, the top clips", ["T1", "T3"]),
        ("W", "One gain per color channel", ["X", "M"]),
        ("G", "Close the sim to real gap", ["W"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "One lamp gives a wall the light 0.3. A second lamp gives it 0.2. Both are on. What light does the wall get?",
         "0.5", ["0.25", "0.3", "0.06"],
         "Light adds up (T1). The mean 0.25 is a common slip. "
         "[Light and shading](05_light_and_shading.py) shows how much light each lamp sends."),
        ("footing", "A function rises, but not on a straight line. Is the function of a mean equal to the mean of the function values?",
         "No, except in special cases", ["Yes, for every rising function", "Yes, for every smooth function"],
         "Only a straight line keeps means. This one fact drives section 1. "
         "[EKF linearization](../robotics/07_ekf_linearization.py) meets the same fact with a robot motion."),
        (1, "A pixel covers half of a black tile and half of a white tile. Which sRGB code is right?",
         "188", ["128", "255", "64"],
         "The pixel collects half of the light, and the curve maps 0.5 to code 188. "
         "Code 128 is the mean of the codes 0 and 255. It stands for only 22 % of the light."),
        (1, "A program shrinks a photo of fine white lines on black by averaging codes. How does the result look?",
         "Too dark", ["Too bright", "Exactly right"],
         "The curve bends upwards from the chord between two codes. So the mean of codes lies below the code of the mean light."),
        (2, "A lamp on the photo has the code 255. Software halves the light of the image. What is the true light of the lamp?",
         "Unknown from this photo", ["Half of the full level", "The full level", "Twice the full level"],
         "Code 255 means the full level or anything above it (T3). A shorter exposure is the only way to measure the lamp."),
        (2, "A camera adds two stops. By which factor does the light on the sensor grow?",
         "4", ["2", "8", "20"],
         "Each stop doubles the light, so two stops give 2 x 2 = 4."),
        (3, "A gray cup shows more red than blue light under a warm lamp. What gain does the blue channel need?",
         "The red light divided by the blue light", ["The blue light divided by the red light", "The red light minus the blue light"],
         "The gain must lift blue to the level of red, so it is larger than 1. The inverse ratio pushes blue down even more. "
         "A difference cannot act as a factor."),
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
def test_srgb_known_codes():
    # Checks from the standard formula by hand: code 128 -> ((128/255 + 0.055)/1.055)^2.4 = 0.2159; 0.5 -> 188.
    assert abs(float(from_code(128)) - 0.2159) < 1e-4
    assert to_code(0.5) == 188 and to_code(0.0) == 0 and to_code(1.0) == 255 and to_code(7.0) == 255


@app.function
def test_encode_and_decode_are_inverse():
    codes = np.arange(256)
    assert np.array_equal(to_code(from_code(codes)), codes)
    x = np.linspace(0.0, 1.0, 10_001)
    assert np.abs(srgb_decode(srgb_encode(x)) - x).max() < 1e-6 and np.all(np.diff(srgb_encode(x)) > 0)


@app.function
def test_the_two_branches_meet():
    # 1.055 x^(1/2.4) - 0.055 and 12.92 x agree at the switch point to 1e-6 (the standard rounds its constants).
    x = 0.0031308
    assert abs(12.92 * x - (1.055 * x ** (1 / 2.4) - 0.055)) < 1e-6


@app.function
def test_mean_of_codes_is_never_brighter():
    # Jensen: the curve is concave, so the mean of values lies below the value of the mean. Random pairs, seeded.
    a, b, s = np.random.default_rng(1).uniform(0.0, 1.0, (3, 50_000))
    assert np.all(s * srgb_encode(a) + (1 - s) * srgb_encode(b) <= srgb_encode(s * a + (1 - s) * b) + 1e-9)


@app.function
def test_area_average_counts_photons():
    # 400,000 seeded photons fall on a pixel; the white part covers 30 % and returns all, the black part none.
    # The share has a standard error of 0.00072; a tolerance of 0.005 is 7 of them (false failure below 1e-11).
    share = np.mean(np.random.default_rng(3).uniform(size=400_000) < 0.3)
    assert abs(float(from_code(mix(1.0, 0.0, 0.3)[0])) - 0.3) < 0.003 and abs(share - 0.3) < 0.005


@app.function
def test_exposure_doubles_and_clips():
    light, full = expose(gray_steps(), 0.0)
    assert np.allclose(light[1:6] / light[:5], 2.0) and list(full) == [False] * 6 + [True]
    more, _ = expose(gray_steps(), 1.0)
    assert np.allclose(more[:5], 2.0 * light[:5])


@app.function
def test_right_gains_undo_the_lamp():
    lamp = np.array([1.0, 0.7, 0.4])
    fixed, neutral = white_balance(lamp, lamp[0] / lamp), white_balance([1, 1, 1], [1, 1, 1])
    for name in table_scene():
        assert np.array_equal(fixed[name], neutral[name])
    cup = white_balance(lamp, [1, 1, 1])["gray cup"]
    assert cup[0] > cup[1] > cup[2]


@app.function
def test_quiz_answers():
    assert mix(1.0, 0.0, 0.5) == (188, 128) and round(100 * float(from_code(128))) == 22
    assert abs(0.3 + 0.2 - 0.5) < 1e-12 and 2.0**2 == 4.0
    lines = np.tile([1.0, 0.0, 0.0, 0.0], 100)
    assert np.mean(to_code(lines)) < to_code(np.mean(lines))
    assert expose([1.0, 5.0], 0.0)[0].tolist() == [1.0, 1.0]
    lamp = np.array([1.0, 0.7, 0.4])
    assert len(set(white_balance(lamp, [1.0, lamp[0] / lamp[1], lamp[0] / lamp[2]])["gray cup"].tolist())) == 1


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

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Color and gamma: why file values are not light

    A policy learned in a simulator and now looks through a real camera. The scene is the same, but the numbers are not.
    Three steps sit between light and file: an exposure, a gain for each color, and a curve called gamma.
    This notebook opens each step, so that you can tell which one makes two images differ.

    | Where this idea lives in the repository | File |
    |---|---|
    | Exposure and gamma for HDR renders of indoor scenes | [`hypersim.py`](../../integrations/vlsplat/hypersim.py), functions `tonemap_scale` and `tonemap` |
    | Random gamma and tint for training images | [`keypoint_data.py`](../../integrations/drone_mujoco/perception/keypoint_data.py) |
    | Camera images of the tabletop policy | [`tidybot.py`](../../real2sim2real/robots/tidybot.py) |

    Notation: $\ell$ is linear light, from 0 to 1, where 1 fills the sensor. The code $c$ is the number 0 to 255 in the file.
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
    ## 1. The curve between light and code

    An eye notices small steps in dark tones better than in bright tones. With only 256 codes (T3), equal steps of light waste codes.
    So the sRGB standard bends the scale: dark tones get many codes, bright tones get few (T2).
    For $\ell > 0.0031308$ the curve is $v = 1.055\,\ell^{1/2.4} - 0.055$, and $c = 255\,v$. Below that point it is the line $v = 12.92\,\ell$.
    What goes wrong if a program forgets the curve? Take a pixel that covers two areas, A and B.
    Its light is the mean of both (T1). The mean of the two codes is another number.
    Many programs average codes when they shrink an image, blur it or blend two images.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    pair = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\ell &= \note{ss}{\tangle{s}} \cdot \note{la}{\tangle{a}} + (1 - \tangle{s}) \cdot \note{lb}{\tangle{b}} \\[4pt]"
                r"c &= 255\,\big(1.055\ \ell^{1/2.4} - 0.055\big)"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 0.5, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": MODEL},
                "a": {"value": 1.0, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": DATA},
                "b": {"value": 0.0, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
            },
            notes={"ss": "share of the pixel on A", "la": "light of A", "lb": "light of B"},
            theme="light",
        )
    )
    return (pair,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pair):
    _v = pair.values
    right_code, naive_code = mix(_v["a"], _v["b"], _v["s"])
    _light = _v["s"] * _v["a"] + (1 - _v["s"]) * _v["b"]
    _ca, _cb = int(to_code(_v["a"])), int(to_code(_v["b"]))
    pair_light = {"mean": _light, "naive": float(from_code(naive_code))}
    _xs = np.linspace(0.0, 1.0, 201)
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { label: "linear light", domain: [0, 1] }, y: { label: "sRGB code", domain: [0, 260], grid: true },
            marks: [
                Plot.line(curve, { x: "x", y: "y", stroke: "#444444", strokeWidth: 2 }),
                Plot.line(chord, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.dot(ends, { x: "x", y: "y", fill: "#147a68", r: 5 }),
                Plot.text(ends, { x: "x", y: "y", text: "t", dx: 12, dy: 10, fill: "#222222" }),
                Plot.dot(right, { x: "x", y: "y", fill: "#246bce", r: 6 }),
                Plot.dot(naive, { x: "x", y: "y", fill: "#b45b1b", r: 6 }),
            ],
        })
        """,
        variables={
            "curve": [{"x": float(x), "y": float(y)} for x, y in zip(_xs, 255 * srgb_encode(_xs))],
            "chord": [{"x": _v["a"], "y": _ca}, {"x": _v["b"], "y": _cb}],
            "ends": [{"x": _v["a"], "y": _ca, "t": "A"}, {"x": _v["b"], "y": _cb, "t": "B"}],
            "right": [{"x": _light, "y": right_code}], "naive": [{"x": _light, "y": naive_code}],
        },
        width=400, height=300,
    )

    def _tile(code, text):
        return (f'<div style="display:inline-block;margin-right:10px;text-align:center;font-size:0.85em">'
                f'<div style="width:96px;height:72px;background:{css_code(code)};border:1px solid #888888"></div>{text}</div>')

    mo.vstack(
        [
            pair,
            mo.hstack(
                [
                    curve_plot,
                    mo.vstack([
                        mo.Html(f'<div>{_tile(_ca, "A")}{_tile(_cb, "B")}</div>'),
                        mo.Html(f'<div>{_tile(right_code, "mean of light")}{_tile(naive_code, "mean of codes")}</div>'),
                        mo.md(rf"""
                    Mean of light, then the curve (blue): code {right_code}.

                    Mean of the two codes (orange): code {naive_code}.

                    Gray dashes: the straight line that a mean of codes follows.
                        """),
                    ]),
                ],
                justify="start", gap=1,
            ),
        ],
        gap=0.6,
    )
    return naive_code, pair_light, right_code


@app.cell(hide_code=True)
def _(mo, naive_code, pair_light, right_code):
    mo.md(rf"""
    **Analogy.** A ruler with marks that crowd together at one end. You can read lengths from it.
    But the middle between two marks is not the middle between two lengths.

    **Do.** Predict first, then drag to check:

    1. Set A to 1 and B to 0. Which code gives half of the light?
    2. Bring A and B close together. What happens to the gap between the two dots?
    3. Drag the share to 0.05. Fine bright wires on a dark wall look like this. How dark does the wrong mean get?

    **Observe.** The right pixel has the code {right_code}, the mean of codes gives {naive_code}.
    Read back as light, the wrong pixel holds {pair_light["naive"]:.3f} in place of {pair_light["mean"]:.3f}.
    The gap is large where A and B differ a lot: at edges, thin wires and text.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pair = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_pair])
    return (check_pair,)


@app.cell(hide_code=True)
def _(check_pair, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_pair.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Exposure: a factor, and a ceiling

    A robot drives from a dark corridor into the sun. How does the camera follow? It changes the exposure.
    One stop more doubles the light that the sensor collects. In linear light this is one factor for the whole image (T1): $2^s$.
    The ceiling breaks this rule. The file has no code above 255 (T3), so all light above the full level gives the same code.
    Clipped pixels do not carry the scene any more, and a later factor cannot bring it back.

    The scene has seven gray cards, and each one sends twice the light of the one before. A lamp shines next to them.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    shot = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\ell_\text{sensor} = \min\!\big(1,\ 2^{\note{ss}{\tangle{s}}} \cdot \ell_\text{scene}\big),"
                r"\qquad \ell_\text{lamp} = \note{ll}{\tangle{lamp}}"
            ),
            parameters={
                "s": {"value": 0.0, "min_value": -4, "max_value": 5, "step": 0.5, "digits": 1, "color": STATE},
                "lamp": {"value": 4.0, "min_value": 0.5, "max_value": 16, "step": 0.5, "digits": 1, "color": DATA},
            },
            notes={"ss": "exposure change in stops", "ll": "light of the lamp"},
            theme="light",
        )
    )
    return (shot,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, shot):
    _v, _v0 = shot.values, shot.committed_values
    _scene = np.append(gray_steps(), _v["lamp"])
    _names = [f"card {k + 1}" for k in range(7)] + ["lamp"]
    _light, _full = expose(_scene, _v["s"])
    _codes = to_code(_light)
    _old = to_code(expose(np.append(gray_steps(), _v0["lamp"]), _v0["s"])[0])
    shot_result = {"full": int(_full.sum()), "dark": int(np.sum(_codes < 16)), "codes": _codes, "limit": -math.log2(_v["lamp"])}
    shot_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { label: null, domain: rows.map(d => d.n) }, y: { label: "sRGB code", domain: [0, 275], grid: true, ticks: [0, 50, 100, 150, 200, 255] },
            marks: [
                Plot.barY(rows, { x: "n", y: "c", fill: "fill", stroke: "#666666", insetLeft: 4, insetRight: 4 }),
                Plot.tickY(rows, { x: "n", y: "old", stroke: "#888888", strokeDasharray: "4,3", strokeWidth: 2 }),
                Plot.ruleY([255], { stroke: "#b45b1b", strokeDasharray: "4,4" }),
                Plot.text(rows, { x: "n", y: "c", text: "t", dy: -8, fill: "#222222" }),
            ],
        })
        """,
        variables={"rows": [{"n": n, "c": int(c), "old": int(o), "fill": css_code(int(c)), "t": f"{c}" + (" full" if f else "")}
                            for n, c, o, f in zip(_names, _codes, _old, _full)]},
        width=620, height=290,
    )
    mo.vstack(
        [
            shot,
            shot_plot,
            mo.md(rf"""
            Each bar has the gray that the file shows. Orange dashes: the highest code. Gray dashes: before your last drag.
            Full pixels: {shot_result["full"]} of 8. Cards or lamp below code 16: {shot_result["dark"]}.
            """),
        ],
        gap=0.6,
    )
    return (shot_result,)


@app.cell(hide_code=True)
def _(mo, shot, shot_result):
    mo.md(rf"""
    **Analogy.** A bucket in the rain. While it fills, its level tells how much rain fell. After it runs over, a drizzle and a storm look the same.

    **Do.** Predict first, then drag to check:

    1. Go one stop up. By how much does each code grow: by a factor, or by about the same step?
    2. Find the exposure that just keeps the lamp below the ceiling. How dark is card 1 then?
    3. Go up until three cards are full. Can you still tell them apart?

    **Observe.** With a lamp of {shot.values["lamp"]:.1f}, the image stays free of clipping up to {shot_result["limit"]:.1f} stops.
    Now card 1 has the code {shot_result["codes"][0]} and card 2 has {shot_result["codes"][1]}.
    Except near black, twice the light gives less than twice the code. A network that sees codes meets a new exposure as a bent shift, not as a factor.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_shot = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_shot])
    return (check_shot,)


@app.cell(hide_code=True)
def _(check_shot, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_shot.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. White balance: one gain for each color

    A warm lamp sends more red than blue light. A gray cup then sends more red than blue too, and the photo turns orange.
    An eye adapts to the lamp, a policy does not. How does a camera take the lamp out of the image?
    In linear light the lamp acts as a factor on each color channel, like the exposure in section 2.
    A factor has an inverse. So the camera multiplies each channel by a gain and tunes the gains until gray is gray.
    This model with one gain for each channel goes back to J. von Kries (1902).
    The gains act before the curve of section 1, on light and not on codes.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    balance = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{lamp}\ (R, G, B) &= \big(1,\ \note{lg}{\tangle{lg}},\ \note{lb}{\tangle{lb}}\big) \\[4pt]"
                r"\text{gain}\ (R, G, B) &= \big(1,\ \note{gg}{\tangle{gg}},\ \note{gb}{\tangle{gb}}\big)"
                r"\end{aligned}"
            ),
            parameters={
                "lg": {"value": 0.7, "min_value": 0.3, "max_value": 1.0, "step": 0.05, "digits": 2, "color": DATA},
                "lb": {"value": 0.4, "min_value": 0.2, "max_value": 1.0, "step": 0.05, "digits": 2, "color": DATA},
                "gg": {"value": 1.0, "min_value": 0.5, "max_value": 3.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "gb": {"value": 1.0, "min_value": 0.5, "max_value": 5.0, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={"lg": "green of the lamp", "lb": "blue of the lamp", "gg": "gain for green", "gb": "gain for blue"},
            theme="light",
        )
    )
    return (balance,)


@app.cell(hide_code=True)
def _(balance, mo):
    _v = balance.values
    _lamp, _gain = [1.0, _v["lg"], _v["lb"]], [1.0, _v["gg"], _v["gb"]]
    _neutral = white_balance([1, 1, 1], [1, 1, 1])
    _raw = white_balance(_lamp, [1, 1, 1])
    _fixed = white_balance(_lamp, _gain)
    balance_result = {"cup": _fixed["gray cup"], "gap": max(int(np.abs(_fixed[n] - _neutral[n]).max()) for n in _neutral),
                      "need_g": 1.0 / _v["lg"], "need_b": 1.0 / _v["lb"]}

    def _swatch(code):
        return (f'<div style="width:110px;height:52px;background:{css_code(code)};border:1px solid #888888"></div>'
                f'<span style="font-size:0.85em">{code[0]}, {code[1]}, {code[2]}</span>')

    _rows = "".join(
        f"<tr><td style='padding:6px 12px'>{n}</td>" + "".join(f"<td style='padding:6px 12px'>{_swatch(d[n])}</td>" for d in (_neutral, _raw, _fixed)) + "</tr>"
        for n in _neutral)
    mo.vstack(
        [
            balance,
            mo.Html(f"<table><tr><th></th><th>White lamp, no gain</th><th>Your lamp, no gain</th><th>Your lamp, your gains</th></tr>{_rows}</table>"),
            mo.md(rf"""
            The numbers are the sRGB codes. The gray cup now has the codes {balance_result["cup"][0]}, {balance_result["cup"][1]}, {balance_result["cup"][2]}.
            The largest code error against the white lamp is {balance_result["gap"]}.
            """),
        ],
        gap=0.6,
    )
    return (balance_result,)


@app.cell(hide_code=True)
def _(balance_result, mo):
    mo.md(rf"""
    **Analogy.** Three workers carry bricks, and two of them are slow. Give each worker a fitting bonus factor, and all three piles grow alike.

    **Do.** Predict first, then drag to check:

    1. Raise the two gains until the gray cup has three equal codes. Do the apple and the wood come right as well?
    2. Set the lamp to (1, 1, 1) and keep your gains. Which color does the cup turn?
    3. Drag the blue of the lamp to 0.2. Which gain does it need now?

    **Observe.** This lamp needs the gains $1/\ell_G = {balance_result["need_g"]:.2f}$ and $1/\ell_B = {balance_result["need_b"]:.2f}$.
    One gray object sets the gains for the whole image. Large gains also multiply the noise of the weak channel.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_balance = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_balance])
    return (check_balance,)


@app.cell(hide_code=True)
def _(check_balance, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_balance.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the mean of codes is too dark": mo.md(r"""
            Why always too dark, and never too bright? Look at the shape of the curve $f$.
            Its slope falls: dark tones get many codes, bright tones get few. Such a curve is concave.
            A chord between two points of a concave curve lies below the curve. For a share $s$ this reads

            $$s\,f(\ell_A) + (1 - s)\,f(\ell_B) \;\le\; f\big(s\,\ell_A + (1 - s)\,\ell_B\big).$$

            The left side is the mean of codes. The right side is the code of the mean light, which T1 demands.
            Three cases give equality: $\ell_A = \ell_B$, a share of 0 or 1, or two values on the straight part near black.
            This is Jensen's inequality. `test_mean_of_codes_is_never_brighter` checks 50,000 random pairs.
            """),
            "Derivation: the right gains": mo.md(r"""
            Why does one gray object suffice? Under the lamp $(L_R, L_G, L_B)$ an object with the albedo $\rho_k$ sends the light $\rho_k L_k$.
            For a gray object all $\rho_k$ are equal. Ask for equal channels after the gain: $g_k L_k = g_R L_R$.
            With $g_R = 1$ this gives $g_k = L_R / L_k$. The albedo dropped out.
            So the same gains turn every other object into $\rho_k L_R$, its color under a white lamp of the strength $L_R$.
            `test_right_gains_undo_the_lamp` checks all three objects.
            Real sensors mix the colors a little, so a camera adds a 3 x 3 matrix after the gains.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _mid = float(from_code(128))
    _g = {g: int(np.rint(255 * (128 / 255) ** g)) for g in (0.8, 1.25)}
    _x = np.linspace(0.0, 1.0, 100_001)
    _d = 255 * (_x ** (1 / 2.2) - srgb_encode(_x))
    mo.md(rf"""
    ## 4. On a robot

    A simulator image and a camera image differ in color. Ask these three questions first.

    | Question | What a wrong answer does to a pixel with 20 % of the full light |
    |:---|:---|
    | Do both images use the sRGB curve? | A file with raw linear light holds the code {round(255 * 0.2)}, a camera file holds {int(to_code(0.2))}. |
    | Is the exposure alike? | One stop more moves the code from {int(to_code(0.2))} to {int(to_code(0.4))}. |
    | Is the white balance alike? | A blue channel at 40 % of the red gives {int(to_code(0.2 * 0.4))} in place of {int(to_code(0.2))}. |

    The repository handles the gap in two ways. The first way sets the steps on purpose.
    The function `tonemap_scale` of [`hypersim.py`](../../integrations/vlsplat/hypersim.py) follows the rule of the Hypersim dataset.
    One exposure moves the 90th percentile of the brightness to 0.8 after gamma.
    The lesson uses one exposure for a whole scene, because Gaussian splatting expects one color for each surface.
    It uses the short curve $\ell^{{1/2.2}}$. This differs from sRGB by up to {np.abs(_d).max():.0f} codes, near the light {_x[np.argmax(np.abs(_d))]:.3f}.

    The second way trains on many versions. The drone lesson raises each training image to a random power from 0.8 to 1.25.
    That moves the middle code 128 to any value from {_g[1.25]} to {_g[0.8]}.
    The light tint varies by 10 % ([`keypoint_data.py`](../../integrations/drone_mujoco/perception/keypoint_data.py)).
    [Light and shading](05_light_and_shading.py) shows the measured effect of a light outside this range.
    The training images are public:
    [drone-gate-keypoints-mujoco](https://huggingface.co/datasets/anatolicvs/drone-gate-keypoints-mujoco).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Teach back

            **Teach back.** A colleague blurs a photo of a lamp at night. The halo looks thin and dark.
            Which two steps are missing in the program? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Decode the codes to linear light before the blur, and encode after it. The blur averages, and only light adds up.
            If the lamp is clipped, the halo stays too dark even then. The file does not know how bright the lamp was.
            """)}),
            mo.md(r"""
            **Gap check.** If the first part did not come, reread section 1. For the lamp, reread section 2.
            [Sampling and interpolation](07_sampling_interpolation.py) comes next and uses averages of many pixels.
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
