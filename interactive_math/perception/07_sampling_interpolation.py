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
def bilinear(a, b, v00, v10, v01, v11):
    """Value between four pixel centers: a is the way to the right, b the way down, both 0 to 1."""
    return (1 - a) * (1 - b) * v00 + a * (1 - b) * v10 + (1 - a) * b * v01 + a * b * v11


@app.function
def folded_frequency(f):
    """The frequency that samples at whole numbers show for a wave of f cycles per sample: 0 to 0.5."""
    return abs(f - round(f))


@app.function
def resize_matrix(n_in, n_out, m, first=0, count=None):
    """Weights that turn n_in pixels into n_out pixels (rows: output pixels, each row sums to 1).

    Output pixel i has its center at (i + 0.5) s - 0.5 in input pixels, with s = n_in / n_out. Its weights form a
    triangle of half width h = max(1, m s). m = 0 is plain bilinear interpolation, m = 1 widens it with the scale.
    `first` and `count` choose a window of output pixels.
    """
    s = n_in / n_out
    h = max(1.0, m * s)
    out = np.arange(first, first + (count or n_out))
    center = (out + 0.5) * s - 0.5
    w = np.maximum(0.0, 1.0 - np.abs(np.arange(n_in)[None, :] - center[:, None]) / h)
    return w / w.sum(axis=1, keepdims=True)


@app.function
def stripe_contrast(period, n_in, n_out, m):
    """Contrast that is left of a stripe pattern with contrast 1, after the resize. Mean over 48 middle pixels."""
    w = resize_matrix(n_in, n_out, m, first=n_out // 2 - 24, count=48)
    return float(np.mean(np.abs(w @ np.exp(2j * math.pi * np.arange(n_in) / period))))


@app.function
def rings(n_in, n_out, period, m, size=64):
    """A target of rings (ours), shrunk by the resize. The rings get finer outwards, down to `period` input pixels.

    Returns the middle size x size output pixels. The finest period lies at the edge of this window.
    """
    s = n_in / n_out
    w = resize_matrix(n_in, n_out, m, first=n_out // 2 - size // 2, count=size)
    used = np.flatnonzero(w.any(axis=0))
    x = used - (n_in - 1) / 2.0
    radius = size * s / 2.0
    image = 0.5 + 0.5 * np.cos(math.pi * (x[:, None] ** 2 + x[None, :] ** 2) / (radius * period))
    return w[:, used] @ image @ w[:, used].T


@app.function
def letterbox(width, height, side=224):
    """Resize without distortion, then pad: (new width, new height, black rows above, black columns left)."""
    ratio = max(width / side, height / side)
    w, h = int(width / ratio), int(height / ratio)
    return w, h, (side - h) // 2, (side - w) // 2


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What are the four weights of bilinear interpolation at the fractions a and b?",
         "(1-a)(1-b), a(1-b), (1-a)b and ab. They are the areas of the opposite rectangles, and they sum to 1."),
        ("What is aliasing?",
         "Samples that lie too far apart show a fine pattern as a coarse pattern that is not in the scene."),
        ("An image gets s times smaller. Which stripe periods survive?",
         "Periods above 2 s input pixels: two samples for each period."),
        ("Why does plain bilinear interpolation alias when it shrinks an image a lot?",
         "It reads only the nearest pixels around each output center. All other pixels between two centers have no effect."),
        ("What does an antialias resize change?",
         "It widens the weight triangle with the scale, so every input pixel counts. Fine stripes turn gray."),
        ("Can a filter after the resize remove aliasing?",
         "No. The false pattern has the same samples as a real coarse pattern. Filter before the samples get lost."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A pixel is one number",
         "An image stores one number for each pixel and nothing about the scene between two pixel centers."),
        ("T2", "A cosine repeats after one turn",
         "For whole numbers $k$ and $n$, $\\cos(2\\pi (f + k)\\,n) = \\cos(2\\pi f n)$, and the cosine is even."),
        ("T3", "Averages shrink waves",
         "A weighted mean over a wave, with positive weights that sum to 1, never has a larger amplitude than the wave."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("B", "Bilinear: guess between pixels", ["T1"]),
        ("A", "Too few samples: false stripes", ["T1", "T2"]),
        ("P", "Average first, then sample", ["B", "A", "T3"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "An image has 1280 columns. A resize gives 224 columns. How far apart are two output pixels, in input pixels?",
         "About 5.7", ["About 0.18", "1", "224"],
         "1280 / 224 = 5.71. The inverse ratio 0.18 counts output pixels for each input pixel."),
        ("footing", "Which image values should a program average: sRGB codes or linear light?",
         "Linear light", ["sRGB codes", "Either one, with the same result"],
         "Light adds up, codes do not. If this was new, read [Color and gamma](06_color_and_gamma.py), section 1."),
        (1, "A point lies exactly in the middle of four pixels with the values 0, 0, 0 and 100. What is the bilinear value?",
         "25", ["0", "50", "100"],
         "At a = b = 0.5 all four weights are 0.25, so the result is the plain mean."),
        (1, "Can bilinear interpolation return a value above the brightest of the four pixels?",
         "No", ["Yes, near a sharp edge", "Yes, in the middle of the cell"],
         "The weights are positive and sum to 1, so the result lies between the smallest and the largest value. "
         "Overshoot near edges belongs to bicubic interpolation, which has negative weights."),
        (2, "Stripes repeat every 6 pixels. You keep every 6th pixel. What do you see?",
         "One flat gray value", ["The same stripes", "Stripes that are 6 times finer"],
         "Every sample hits the same phase of the pattern. One cycle for each sample looks like no cycle at all (T2)."),
        (2, "An image gets 4 times smaller. What is the shortest stripe period that keeps two samples for each period?",
         "8 input pixels", ["4 input pixels", "2 input pixels", "16 input pixels"],
         "Two samples lie 2 x 4 = 8 input pixels apart in total. With a period of 4 there is one sample for each stripe pair."),
        (3, "What should fine stripes look like in a small image that has no room for them?",
         "Even gray", ["Coarser stripes", "Black"],
         "Gray is the mean of the stripes, and the mean is all that the small image can show. Coarser stripes are aliasing."),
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
def test_bilinear_reproduces_corners_and_planes():
    v = (10.0, 80.0, 60.0, 30.0)
    for (a, b), want in zip([(0, 0), (1, 0), (0, 1), (1, 1)], v):
        assert bilinear(a, b, *v) == want
    # Any plane p + q x + r y comes back exactly.
    a, b = np.random.default_rng(0).uniform(size=(2, 1000))
    assert np.allclose(bilinear(a, b, 3.0, 5.0, 2.0, 4.0), 3.0 + 2.0 * a - 1.0 * b)


@app.function
def test_bilinear_equals_two_linear_steps():
    # Independent path: np.interp along x in both rows, then along y.
    v00, v10, v01, v11 = 10.0, 80.0, 60.0, 30.0
    for a, b in np.random.default_rng(1).uniform(size=(200, 2)):
        top, bottom = np.interp(a, [0, 1], [v00, v10]), np.interp(a, [0, 1], [v01, v11])
        assert abs(np.interp(b, [0, 1], [top, bottom]) - bilinear(a, b, v00, v10, v01, v11)) < 1e-9


@app.function
def test_folded_frequency_gives_the_same_samples():
    n = np.arange(400)
    for f in (0.1, 0.62, 0.952, 1.3, 2.71):
        assert np.allclose(np.cos(2 * math.pi * f * n), np.cos(2 * math.pi * folded_frequency(f) * n), atol=1e-9)
        # The largest peak of the discrete Fourier transform sits at the folded frequency.
        peak = np.argmax(np.abs(np.fft.rfft(np.cos(2 * math.pi * f * n)))) / 400
        assert abs(peak - folded_frequency(f)) <= 1 / 400


@app.function
def test_resize_matrix_against_a_plain_loop():
    # A direct loop over output and input pixels, for plain bilinear (4-pixel rule in 1D: 2 pixels) and for m = 1.
    rng = np.random.default_rng(2)
    x = rng.uniform(size=90)
    for m in (0.0, 1.0):
        got = resize_matrix(90, 21, m) @ x
        s, h = 90 / 21, max(1.0, m * 90 / 21)
        for i in range(21):
            c, total, weight = (i + 0.5) * s - 0.5, 0.0, 0.0
            for k in range(90):
                w = max(0.0, 1.0 - abs(k - c) / h)
                total, weight = total + w * x[k], weight + w
            assert abs(total / weight - got[i]) < 1e-12


@app.function
def test_triangle_contrast_follows_the_closed_form():
    # A triangle of half width h scales a wave of period p by sinc^2(h / p). For h = 5.7 pixels the pixel sum
    # and the integral agree to about 1 %.
    s = 1280 / 224
    for p in (8.0, 14.0, 30.0, 60.0):
        assert abs(stripe_contrast(p, 1280, 224, 1.0) - np.sinc(s / p) ** 2) < 0.012


@app.function
def test_filter_never_raises_contrast():
    for p in np.linspace(2.0, 60.0, 30):
        for m in (0.0, 0.5, 1.0, 2.0):
            assert stripe_contrast(p, 1280, 224, m) <= 1.0 + 1e-12


@app.function
def test_letterbox_keeps_the_shape():
    assert letterbox(1280, 720) == (224, 126, 49, 0) and letterbox(256, 256) == (224, 224, 0, 0)
    assert letterbox(480, 640) == (168, 224, 0, 28)


@app.function
def test_quiz_answers():
    assert round(1280 / 224, 1) == 5.7 and abs(224 / 1280 - 0.175) < 1e-9
    assert bilinear(0.5, 0.5, 0, 0, 0, 100) == 25
    assert np.ptp(np.cos(2 * math.pi * np.arange(0, 600, 6) / 6)) < 1e-9 and folded_frequency(6 / 6) == 0
    assert folded_frequency(4 / 8) == 0.5 and 2 * 4 == 8
    assert stripe_contrast(6.0, 1280, 224, 1.0) < 0.02 and stripe_contrast(6.0, 1280, 224, 0.0) > 0.8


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
    # Sampling and interpolation: shrink a camera frame without inventing stripes

    A camera delivers 1280 x 720 pixels. The vision-language-action models of openpi want 224 x 224. So every frame gets smaller before the robot thinks.
    A careless resize drops thin cables and draws stripes that no object has.
    This notebook shows why, and which one-line choice prevents it.

    | Where this idea lives in the repository | File |
    |---|---|
    | The openpi models and their 224 x 224 inputs | [`integrations/openpi/`](../../integrations/openpi/README.md) |
    | Camera images of 224 x 224 pixels for the tabletop policy | [`tidybot.py`](../../real2sim2real/robots/tidybot.py) |
    | Area resize in the camera node of the policy server | [`common.py`](../../integrations/policy_api/ros2/common.py), function `video_frames` |
    | Linear look-up between pixels in feature tracking | [`24_klt_tracking.py`](../robotics/24_klt_tracking.py) |

    Notation: $W$ is the input width in pixels, and $s = W / 224$ is the distance between two output pixels, in input pixels.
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
    ## 1. Between the pixels: bilinear interpolation

    A resize asks for values at places where no pixel sits. The image does not know them (T1), so we need a guess.
    A sensible guess equals the pixel value at a pixel. On the way to the next pixel it changes smoothly.
    The simplest guess goes in straight lines. Walk the part $a$ to the right along both rows, then the part $b$ down.
    Four neighbors contribute, with the weights $(1-a)(1-b)$, $a(1-b)$, $(1-a)\,b$ and $a\,b$.
    The formula below holds the four pixel values in the middle, in the same layout as in the image.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    cell4 = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"v = \begin{pmatrix} 1-b & b \end{pmatrix}"
                r"\begin{pmatrix} \note{n0}{\tangle{v00}} & \note{n1}{\tangle{v10}} \\[6pt] \note{n2}{\tangle{v01}} & \note{n3}{\tangle{v11}} \end{pmatrix}"
                r"\begin{pmatrix} 1-a \\ a \end{pmatrix},"
                r"\quad a = \note{aa}{\tangle{a}},\ \ b = \note{bb}{\tangle{b}}"
            ),
            parameters={
                "v00": {"value": 10, "min_value": 0, "max_value": 100, "step": 5, "digits": 0, "color": DATA},
                "v10": {"value": 80, "min_value": 0, "max_value": 100, "step": 5, "digits": 0, "color": DATA},
                "v01": {"value": 60, "min_value": 0, "max_value": 100, "step": 5, "digits": 0, "color": DATA},
                "v11": {"value": 30, "min_value": 0, "max_value": 100, "step": 5, "digits": 0, "color": DATA},
                "a": {"value": 0.3, "min_value": 0, "max_value": 1, "step": 0.05, "digits": 2, "color": STATE},
                "b": {"value": 0.6, "min_value": 0, "max_value": 1, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={"n0": "top left", "n1": "top right", "n2": "bottom left", "n3": "bottom right",
                   "aa": "way to the right", "bb": "way down"},
            theme="light",
        )
    )
    return (cell4,)


@app.cell(hide_code=True)
def _(ObservablePlot, cell4, mo):
    _v = cell4.values
    _four = (_v["v00"], _v["v10"], _v["v01"], _v["v11"])
    value = float(bilinear(_v["a"], _v["b"], *_four))
    _a, _b = _v["a"], _v["b"]
    weights4 = [(1 - _a) * (1 - _b), _a * (1 - _b), (1 - _a) * _b, _a * _b]
    _g = (np.arange(40) + 0.5) / 40
    _gx, _gy = np.meshgrid(_g, _g)
    _smooth = bilinear(_gx, _gy, *_four)
    _near = np.where(_gy < 0.5, np.where(_gx < 0.5, _four[0], _four[1]), np.where(_gx < 0.5, _four[2], _four[3]))

    def _patch(z, title):
        return ObservablePlot(
            """
            Plot.plot({
                title, width, height, marginLeft: 40,
                x: { domain: [0, 1], label: "a" }, y: { domain: [1, 0], label: "b" },
                color: { type: "linear", scheme: "greys", reverse: true, domain: [0, 100] },
                marks: [
                    Plot.raster(z, { width: 40, height: 40, x1: 0, x2: 1, y1: 0, y2: 1, imageRendering: "pixelated" }),
                    Plot.dot([p], { x: "a", y: "b", r: 7, fill: "#246bce", stroke: "#ffffff", strokeWidth: 2 }),
                ],
            })
            """,
            variables={"z": [round(float(q), 1) for q in z.ravel()], "title": title, "p": {"a": _a, "b": _b}},
            width=290, height=290,
        )

    mo.vstack(
        [
            cell4,
            mo.hstack([_patch(_near, "Nearest pixel"), _patch(_smooth, "Bilinear")], justify="start", gap=1),
            mo.md(rf"""
            The corners of each square are four pixel centers. Black is 0, white is 100.
            At the blue point the bilinear value is {value:.1f}.
            The four weights are {weights4[0]:.2f}, {weights4[1]:.2f}, {weights4[2]:.2f} and {weights4[3]:.2f}.
            """),
        ],
        gap=0.6,
    )
    return value, weights4


@app.cell(hide_code=True)
def _(cell4, mo, value, weights4):
    _v = [cell4.values[k] for k in ("v00", "v10", "v01", "v11")]
    mo.md(rf"""
    **Analogy.** Four friends hold the corners of a rubber sheet at different heights. The sheet between them has no peak of its own.

    **Do.** Predict first, then drag to check:

    1. Set $a$ and $b$ to 0.5. Which simple number do you get?
    2. Set $a = 1$. Which two pixels still matter?
    3. Try to push $v$ above the largest pixel value.

    **Observe.** The weights sum to {sum(weights4):.2f}, so $v = {value:.1f}$ stays between {min(_v):.0f} and {max(_v):.0f}.
    Only four pixels take part, however large the image is. Section 3 comes back to this.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cell = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_cell])
    return (check_cell,)


@app.cell(hide_code=True)
def _(check_cell, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_cell.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Aliasing: when samples lie too far apart

    Now shrink a frame. Between two output pixels lie $s = W/224$ input pixels. What happens to the ones that nobody reads?
    Look at stripes with a period of $p$ input pixels, such as a grille or a woven shirt.
    From one output pixel to the next, the pattern moves on by $f = s / p$ cycles.
    The samples only show the part after the last full cycle (T2). A wave with $f = 0.95$ therefore looks like one with 0.05.
    The frame shows wide, slow stripes that do not exist. To be safe, each period needs two samples: $f \le 0.5$, so $p \ge 2s$.
    This is the sampling limit of C. E. Shannon (*Proc. IRE* 37, 1949).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    stripes = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"f = \frac{s}{p} = \frac{\note{ww}{\tangle{w}}\,/\,224}{\note{pp}{\tangle{p}}}"
                r"\ \text{cycles per output pixel}"
            ),
            parameters={
                "w": {"value": 1280, "min_value": 224, "max_value": 1920, "step": 32, "digits": 0, "color": MODEL},
                "p": {"value": 6.0, "min_value": 2.5, "max_value": 40, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={"ww": "width of the camera image", "pp": "stripe period, input pixels"},
            theme="light",
        )
    )
    return (stripes,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, stripes):
    _w, _p = stripes.values["w"], stripes.values["p"]
    _s = _w / 224
    _f = _s / _p
    stripe_result = {"s": _s, "f": _f, "seen": folded_frequency(_f), "limit": 2 * _s}
    _n = np.arange(25)
    _x = np.linspace(0, 24, 1201)
    wave_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, x: { label: "output pixel" }, y: { label: "brightness", domain: [-0.05, 1.05], ticks: 3 },
            marks: [
                Plot.line(wave, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 1, strokeOpacity: 0.55 }),
                Plot.line(seen, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(dots, { x: "x", y: "y", fill: "#246bce", r: 4 }),
            ],
        })
        """,
        variables={
            "wave": [{"x": float(x), "y": float(0.5 + 0.5 * math.cos(2 * math.pi * _f * x))} for x in _x],
            "seen": [{"x": float(x), "y": float(0.5 + 0.5 * math.cos(2 * math.pi * stripe_result["seen"] * x))} for x in _x[::4]],
            "dots": [{"x": int(n), "y": float(0.5 + 0.5 * math.cos(2 * math.pi * _f * n))} for n in _n],
        },
        width=640, height=230,
    )
    _period = f"stripes with a period of {1 / stripe_result['seen']:.1f} output pixels" if stripe_result["seen"] > 0.002 else "no stripes at all, one flat tone"
    mo.vstack(
        [
            stripes,
            wave_plot,
            mo.md(rf"""
            Green: the stripes in the scene. Blue: the samples that the small image keeps. Orange: the slowest wave through the samples.
            Here $s = {_s:.2f}$ and $f = {_f:.3f}$. The small image shows: {_period}.
            """),
        ],
        gap=0.6,
    )
    return (stripe_result,)


@app.cell(hide_code=True)
def _(mo, stripe_result):
    _state = "This pattern is too fine, so the image lies." if stripe_result["f"] > 0.5 else "This pattern is coarse enough, so the image is honest."
    mo.md(rf"""
    **Analogy.** In an old film, the wheels of a coach seem to turn backwards. The camera looks too rarely and catches each spoke just before the place of the last one.

    **Do.** Predict first, then drag to check:

    1. Drag $p$ slowly from 6 down to 5.7. What do the orange stripes do?
    2. Raise $p$ until the orange line and the green line agree. Compare $p$ with $2s$.
    3. Set the camera width to 256. Which stripes can still go wrong?

    **Observe.** At this width the limit is $2s = {stripe_result["limit"]:.1f}$ input pixels. {_state}
    No filter can repair the small image later: its samples fit the false wave exactly.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_stripes = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_stripes])
    return (check_stripes,)


@app.cell(hide_code=True)
def _(check_stripes, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_stripes.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Average first, then sample

    The small image has no room for fine stripes. What should it show in their place? Their mean, an even gray.
    So average the input around each output center, and keep the result as the sample. An average damps fine waves the most (T3).
    The weights of section 1 already form a triangle along each axis. It reaches only one pixel to each side.
    Widen the triangle with the scale: a half width of $h = m\,s$ with $m = 1$ makes every input pixel count.
    PyTorch and JAX call this option `antialias`. The value $m = 0$ gives plain bilinear interpolation.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    soft = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"w_k &\propto \max\!\big(0,\ 1 - \lvert x_k - x\rvert / h\big),\qquad h = \max(1,\ \note{mm}{\tangle{m}} \cdot s) \\[4pt]"
                r"s &= \note{ww}{\tangle{w}}\,/\,224,\qquad p = \note{pp}{\tangle{p}}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 1.0, "min_value": 0.0, "max_value": 2.5, "step": 0.1, "digits": 1, "color": WEIGHT},
                "w": {"value": 1280, "min_value": 256, "max_value": 1920, "step": 32, "digits": 0, "color": MODEL},
                "p": {"value": 6.0, "min_value": 3.0, "max_value": 40, "step": 0.5, "digits": 1, "color": DATA},
            },
            notes={"mm": "width of the filter", "ww": "width of the camera image", "pp": "finest stripe period"},
            theme="light",
        )
    )
    return (soft,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, soft):
    _w, _p, _m = int(soft.values["w"]), soft.values["p"], soft.values["m"]
    soft_result = {"plain": stripe_contrast(_p, _w, 224, 0.0), "yours": stripe_contrast(_p, _w, 224, _m),
                   "coarse": stripe_contrast(4 * _w / 224, _w, 224, _m), "s": _w / 224}

    def _target(m, title):
        return ObservablePlot(
            """
            Plot.plot({
                title, width, height, margin: 4, x: { axis: null }, y: { axis: null },
                color: { type: "linear", scheme: "greys", reverse: true, domain: [0, 1] },
                marks: [ Plot.raster(z, { width: 64, height: 64, imageRendering: "pixelated" }) ],
            })
            """,
            variables={"z": [round(float(q), 2) for q in rings(_w, 224, _p, m).ravel()], "title": title},
            width=230, height=230,
        )

    _periods = np.concatenate([np.arange(3.0, 12.0, 0.5), np.arange(12.0, 41.0, 1.0)])
    _rows = [{"p": float(q), "c": stripe_contrast(float(q), _w, 224, mm), "k": k}
             for k, mm in (("plain bilinear", 0.0), ("your filter", _m)) for q in _periods]
    contrast_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 24,
            x: { label: "stripe period, input pixels" }, y: { label: "contrast left", domain: [0, 1], grid: true },
            color: { legend: true, domain: ["plain bilinear", "your filter"], range: ["#b45b1b", "#a23b78"] },
            marks: [
                Plot.rect([0], { x1: 3, x2: Math.min(40, 2 * s), y1: 0, y2: 1, fill: "#444444", fillOpacity: 0.08 }),
                Plot.ruleX([p], { stroke: "#147a68", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "p", y: "c", stroke: "k", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "s": _w / 224, "p": _p},
        width=340, height=240,
    )
    mo.vstack(
        [
            soft,
            mo.hstack([_target(0.0, "Plain bilinear"), _target(_m, "Your filter"), contrast_plot], justify="start", gap=0.5),
            mo.md(rf"""
            The target has rings around one center only. They get finer outwards, down to the period $p$ at the edge.
            Gray band: periods below $2s$, which the small image cannot show. Dashed line: your $p$.
            At $p = {_p:.1f}$ plain bilinear keeps {soft_result["plain"] * 100:.0f} % of the contrast, your filter {soft_result["yours"] * 100:.0f} %.
            """),
        ],
        gap=0.6,
    )
    return (soft_result,)


@app.cell(hide_code=True)
def _(mo, soft_result):
    mo.md(rf"""
    **Analogy.** A newspaper needs the opinion of a town. It can ask every sixth house, or it can ask all and print the mean. If opinions follow a pattern along the street, the first way gets the town wrong.

    **Do.** Predict first, then drag to check:

    1. Drag $m$ to 0. How many ring centers do you count on the right?
    2. Drag $m$ to 2.5. What do you lose at coarse periods?
    3. Set the camera width to 256. How much does the filter still matter?

    **Observe.** Contrast inside the gray band turns into false rings. So low is good there, and high is good outside.
    At the period $4s = {4 * soft_result["s"]:.1f}$ your filter keeps {soft_result["coarse"] * 100:.0f} % of the contrast.
    A wider filter removes more false rings and also blurs real detail. Pillow, JAX and the antialias option of PyTorch use $m = 1$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_soft = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_soft])
    return (check_soft,)


@app.cell(hide_code=True)
def _(check_soft, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_soft.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the false frequency": mo.md(r"""
            Why can samples not tell two waves apart? Write the pattern at output pixel $n$ as $\cos(2\pi f n)$.
            Let $k$ be the whole number closest to $f$. By T2 the samples do not change if we subtract $k$:

            $$\cos(2\pi f n) = \cos\big(2\pi (f - k)\,n\big) = \cos\big(2\pi\,\lvert f - k\rvert\,n\big).$$

            So the image shows the frequency $\lvert f - k\rvert$, which is at most one half.
            For $f \le 1/2$ the closest whole number is 0, and nothing changes. That is the condition $s/p \le 1/2$.
            `test_folded_frequency_gives_the_same_samples` compares the samples and finds the peak of their spectrum.
            """),
            "Derivation: how much contrast a triangle leaves": mo.md(r"""
            Why a triangle, and what does it do to a wave? First take a box of the width $h$, a plain mean.
            The mean of $\cos(2\pi x/p)$ over the box around 0 is

            $$\frac{1}{h}\int_{-h/2}^{h/2}\cos\frac{2\pi x}{p}\,dx = \frac{\sin(\pi h/p)}{\pi h/p} = \operatorname{sinc}(h/p).$$

            A box applied twice has triangle weights with the half width $h$. So its factor is the square:

            $$\text{contrast} = \operatorname{sinc}^2(h/p).$$

            For $m = 1$ we have $h = s$. A wave with $p = s$ would turn into one flat false tone, and the factor there is exactly 0.
            At the limit $p = 2s$ the factor is $(2/\pi)^2 \approx 0.41$, so the filter is a compromise.
            `test_triangle_contrast_follows_the_closed_form` compares the formula with real pixel sums.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _w, _h, _top, _ = letterbox(1280, 720)
    _c = {k: (stripe_contrast(6.0, 1280, 224, m), 100 * stripe_contrast(6.0, 1280, 224, m)) for k, m in (("plain", 0.0), ("wide", 1.0))}
    mo.md(rf"""
    ## 4. On a robot

    The openpi models read images of 224 x 224 pixels. The code of the pinned version has three functions for the resize.
    All three keep the shape of the image and fill the rest with black.
    A frame of 1280 x 720 becomes {_w} x {_h} pixels with {_top} black rows above and below.
    All three use bilinear weights, but not the same width:

    | Function in openpi | Library call | Filter widens with the scale | Contrast left, stripes of 6 pixels, 1280 to 224 |
    |:---|:---|:---|---:|
    | `resize_with_pad` of the client | Pillow `Image.resize` | yes | {_c["wide"][1]:.0f} % |
    | `resize_with_pad` of the JAX model | `jax.image.resize` | yes, by default | {_c["wide"][1]:.0f} % |
    | `resize_with_pad_torch` | `torch.nn.functional.interpolate` | no, by default | {_c["plain"][1]:.0f} % |

    The last column comes from the weight matrix of this notebook. All contrast in it belongs to false stripes.
    We ran the three library calls on a random row of 1,280 values. Each result matches its matrix to 0.0001.
    In the normal path the first function runs before the model. The other two then get a finished 224 x 224 image and change nothing.
    The difference matters when a program sends full camera frames straight to the PyTorch model.
    For the same frame, the PyTorch model then gets other pixels than the JAX model.

    The LIBERO images of the [openpi lesson](../../integrations/openpi/README.md) have 256 x 256 pixels.
    There $s$ is only {256 / 224:.2f}, so aliasing starts below a period of {2 * 256 / 224:.1f} pixels.
    The tabletop policy avoids the resize: [`tidybot.py`](../../real2sim2real/robots/tidybot.py) renders at 224 x 224.
    Its demonstrations and weights are public:
    [r2s-tidybot-tabletop-demos](https://huggingface.co/datasets/anatolicvs/r2s-tidybot-tabletop-demos) and
    [pi05-r2s-tidybot-tabletop-lora](https://huggingface.co/anatolicvs/pi05-r2s-tidybot-tabletop-lora).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Teach back

            **Teach back.** A robot looks at a ventilation grille with 10 pixels for each slat pair. The frame gets 8 times smaller.
            What does plain bilinear interpolation show, and what should the frame show? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            Here $f = 8/10 = 0.8$, above one half. The samples show the frequency {folded_frequency(0.8):.1f}: a false grille with a period of 5 output pixels.
            The right frame shows almost even gray. A triangle with $h = 8$ leaves {float(np.sinc(0.8)) ** 2 * 100:.0f} % of the contrast.
            """)}),
            mo.md(r"""
            **Gap check.** If the false period did not come, reread section 2. For the gray, reread section 3.
            [Volume rendering](08_volume_rendering.py) samples along a ray, and meets the same danger with thin objects.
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
