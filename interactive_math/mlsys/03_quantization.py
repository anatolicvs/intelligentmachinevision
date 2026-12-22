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
def symmetric_step(max_abs, bits):
    """Step (scale) of symmetric quantization: max|w| / (2^(b-1) - 1) (vol1 ch 10, "Quantization methods")."""
    return max_abs / (2 ** (bits - 1) - 1)


@app.function
def quantize_symmetric(w, step, bits):
    """Round w to the symmetric grid of `step` with codes -q ... q, q = 2^(b-1) - 1, and decode it again."""
    q = 2 ** (bits - 1) - 1
    return np.clip(np.round(np.asarray(w, dtype=float) / step), -q, q) * step


@app.function
def asymmetric_int8(lo, hi):
    """Scale and zero point of asymmetric INT8 for values in [lo, hi] (the range is widened to contain 0).

    scale = (hi - lo) / 255 and zero point z = round(-128 - lo / scale): the convention of TinyTorch module 15.
    """
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    scale = (hi - lo) / 255.0
    return scale, int(round(-128 - lo / scale))


@app.function
def decode_int8(codes, scale, zp):
    """Value of INT8 codes: (code - z) * scale."""
    return (np.asarray(codes, dtype=float) - zp) * scale


@app.function
def encode_int8(x, scale, zp):
    """INT8 codes of x: clip(round(x / scale + z), -128, 127)."""
    return np.clip(np.round(np.asarray(x, dtype=float) / scale + zp), -128, 127)


@app.function
def channel_mse_ratio(spread, rows=64):
    """MSE of one scale for the tensor over the MSE of one scale for each row (uniform-noise model).

    The row ranges are log-spaced from 1/spread to 1. One scale: every row uses the step of the widest row.
    One scale for each row: each row uses its own step. Ratio = max(c)^2 / mean(c^2).
    """
    c = np.geomspace(1.0 / spread, 1.0, rows)
    return float(np.max(c) ** 2 / np.mean(c ** 2))


@app.function
def error_sample(max_abs, bits, n=20000, seed=0):
    """Quantization errors of n uniform values on [-max_abs, max_abs] (seeded)."""
    w = np.random.default_rng(seed).uniform(-max_abs, max_abs, n)
    step = symmetric_step(max_abs, bits)
    return quantize_symmetric(w, step, bits) - w, step


@app.function
def measured_quant():
    """Post-training quantization of a character transformer trained on tiny Shakespeare (one GPU).

    Source: integrations/mlsysbook/results/quantization.json, job 26317654 (measure_gpu.py quant).
    rows: (bits, scale granularity, validation loss in nats per character, weight MSE, uniform model step^2 / 12).
    Only the weights of the linear layers are quantized; the validation batches are the same for every row.
    The run keeps the weights of the step with the lowest loss on separate validation batches (best_step).
    """
    return {'gpu': 'NVIDIA A100-SXM4-80GB',
            'job': '26322046',
            'params': 10795841,
            'steps': 2000,
            'best_step': 800,
            'fp32_val_loss': 1.5505,
            'rows': [(8, 'tensor', 1.5505, 1.604e-07, 1.604e-07),
                     (8, 'channel', 1.5506, 5.058e-08, 5.068e-08),
                     (4, 'tensor', 1.5845, 5.279e-05, 5.281e-05),
                     (4, 'channel', 1.5618, 1.664e-05, 1.668e-05),
                     (4, 'group 64', 1.558, 1.047e-05, 1.064e-05),
                     (3, 'channel', 1.6022, 9.1e-05, 9.082e-05),
                     (2, 'channel', 3.3023, 0.0007075, 0.0008174)]}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the step of symmetric b-bit quantization.",
         "step = max|w| / ($2^{b-1}$ - 1): 127 levels on each side for INT8, 7 for INT4."),
        ("How far can rounding move a value, and what is the mean squared error?",
         "At most step/2. If the values span many steps, the error is uniform: MSE = $\\mathrm{step}^{2}$ / 12."),
        ("By how much does the MSE grow from INT8 to INT4 at the same range?",
         "(127/7)${}^{2}$, about 329 times: the step grows 18 times and the MSE with its square."),
        ("What does a zero point buy?",
         "An asymmetric grid covers [min, max] with all 256 codes and still hits 0 exactly. One-sided data gain a factor 2 in step."),
        ("Why do per-channel scales help?",
         "Rows with a small range get a small step. With one scale, rows below half a step round to zero."),
        ("When does the $\\mathrm{step}^{2}$ / 12 model fail?",
         "When the values span only a few steps, or when clipping cuts off values: then the error is not uniform."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Rounding moves half a step",
         "Rounding a value to the nearest point of a grid with step s moves it by at most s/2."),
        ("T2", "n bits give 2^n codes",
         "An integer of n bits has exactly $2^{n}$ distinct codes."),
        ("T3", "Uniform width s has variance s²/12",
         "A uniform distribution on an interval of width s has the variance s²/12."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Step from range and bits", ["T2"]),
        ("E", "Error at most half a step", ["S", "T1"]),
        ("M", "Error power: step squared over 12", ["E", "T3"]),
        ("Z", "Zero point shifts the grid", ["S"]),
        ("G", "Pick bits and scale granularity", ["M", "Z"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "How many distinct codes does a 4-bit integer have?", "16", ["8", "4", "15"],
         "$2^{4}$ = 16 (T2). The answer 15 is the largest unsigned value, not the number of codes. "
         "If this was new, read about number formats in [Iron Law and roofline](01_iron_law_roofline.py), section 3."),
        ("footing", "0.37 is rounded to the nearest multiple of 0.1. How far does it move?",
         "0.03", ["0.07", "0.05", "0.37"],
         "The nearest multiple is 0.4, so it moves 0.03, less than half the step 0.05 (T1). "
         "The answer 0.07 rounds down instead of to the nearest point. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        (1, "Symmetric INT8 with max|w| = 1.27. What is the step?", "0.01", ["0.0099", "0.005", "0.02"],
         "1.27 / 127 = 0.01. The answer 0.0099 divides by 128 and uses a code that the symmetric grid leaves out; "
         "0.005 divides by all 254 levels."),
        (1, "From INT8 to INT4 at the same range: how does the mean squared error change?",
         "329 times larger", ["2 times larger", "16 times larger", "4 times larger"],
         "The step grows from max/127 to max/7, 18.1 times, and the MSE grows with the square: 329 times (T3). "
         "The answer 16 counts the lost bits as a factor $2^{4}$ of error instead of step."),
        (2, "ReLU outputs lie in [0, 6]. Asymmetric INT8: what is the step?", "0.0235", ["0.0472", "0.0118", "6"],
         "6 / 255 = 0.0235: all 256 codes cover the one-sided range. The answer 0.0472 is the symmetric step 6 / 127, "
         "which leaves half the codes for negative values that never occur."),
        (2, "Which value does the asymmetric grid of TinyTorch always hit exactly?",
         "Zero", ["The maximum", "The mean", "Every integer"],
         "The range is widened to contain 0, and z = round(-128 - min/scale) is a code: decoding z gives 0. "
         "Zero matters: padding and ReLU outputs are exact zeros."),
        (3, "Row ranges differ by 100 times. With one scale for the tensor, what happens to the smallest rows at INT4?",
         "They round to zero", ["They keep full precision", "They clip at the maximum", "They lose one bit"],
         "The step is set by the widest row: max/7. A row 100 times smaller lies below half a step, "
         "so every value rounds to 0 (T1)."),
        (3, "On the trained character transformer, which variant raised the validation loss most?",
         "INT2, one scale per row", ["INT8, one scale for the tensor", "INT4, groups of 64",
                                     "INT4, one scale per row"],
         "Two bits leave only codes -1, 0 and 1. The measured table below shows the loss of every variant; "
         "INT8 is within a rounding error of FP32."),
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
def test_error_never_exceeds_half_a_step():
    rng = np.random.default_rng(1)
    for bits in (2, 3, 4, 8):
        w = rng.normal(0, 1, 10000)
        step = symmetric_step(np.max(np.abs(w)), bits)
        assert np.max(np.abs(quantize_symmetric(w, step, bits) - w)) <= step / 2 + 1e-12


@app.function
def test_mse_matches_step_squared_over_12():
    # 10^6 uniform values span 254 or 14 steps; the relative standard error of the MSE estimate is about 0.2 %.
    # A 2 % tolerance fails a correct formula with a probability far below 1e-12.
    for bits in (8, 4):
        err, step = error_sample(1.0, bits, n=1_000_000, seed=2)
        assert abs(np.mean(err ** 2) / (step ** 2 / 12) - 1) < 0.02


@app.function
def test_zero_point_decodes_zero_exactly():
    for lo, hi in [(0.0, 6.0), (-1.0, 2.0), (-3.5, 0.2), (0.4, 9.0)]:
        scale, zp = asymmetric_int8(lo, hi)
        assert -128 <= zp <= 127 and decode_int8(zp, scale, zp) == 0.0
        x = np.linspace(min(lo, 0), max(hi, 0), 1001)
        assert np.max(np.abs(decode_int8(encode_int8(x, scale, zp), scale, zp) - x)) <= scale / 2 + 1e-12


@app.function
def test_tinytorch_docstring_example():
    # tinytorch/src/15_quantization/15_quantization.py: values in [-1, 2] give scale 0.0118 and zero point -43.
    scale, zp = asymmetric_int8(-1.0, 2.0)
    assert round(scale, 4) == 0.0118 and zp == -43


@app.function
def test_channel_ratio_against_a_simulation():
    # Rows of uniform values with log-spaced ranges, 4096 values each: MSE estimates within about 2 %;
    # a 10 % tolerance fails a correct model with a probability below 1e-9.
    rng = np.random.default_rng(3)
    c = np.geomspace(1.0 / 8.0, 1.0, 64)
    w = rng.uniform(-1, 1, (64, 4096)) * c[:, None]
    bits = 8
    one = quantize_symmetric(w, symmetric_step(np.max(np.abs(w)), bits), bits)
    rows = np.vstack([quantize_symmetric(r, symmetric_step(np.max(np.abs(r)), bits), bits) for r in w])
    ratio = np.mean((one - w) ** 2) / np.mean((rows - w) ** 2)
    assert abs(ratio / channel_mse_ratio(8.0) - 1) < 0.10


@app.function
def test_measured_losses_follow_the_bits():
    # Measured data: fewer bits never lowered the loss, and INT8 per row stays within 0.01 nats of FP32.
    m = measured_quant()
    rows = {(b, g): loss for b, g, loss, _, _ in m["rows"]}
    assert abs(rows[(8, "channel")] - m["fp32_val_loss"]) < 0.01
    assert rows[(8, "channel")] <= rows[(4, "channel")] <= rows[(3, "channel")] <= rows[(2, "channel")]
    assert max(rows, key=rows.get) == (2, "channel")


@app.function
def test_quiz_answers():
    assert 2 ** 4 == 16 and abs(round(0.37, 1) - 0.37 - 0.03) < 1e-12
    assert abs(symmetric_step(1.27, 8) - 0.01) < 1e-15
    assert 328 < (symmetric_step(1, 4) / symmetric_step(1, 8)) ** 2 < 330
    assert abs(asymmetric_int8(0.0, 6.0)[0] - 0.0235) < 5e-5 and abs(symmetric_step(6.0, 8) - 0.0472) < 5e-5
    step4 = symmetric_step(1.0, 4)
    assert 0.01 < step4 / 2 and np.all(quantize_symmetric(np.linspace(-0.01, 0.01, 11), step4, 4) == 0)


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo



@app.cell(hide_code=True)
def _(mo):
    _m = measured_quant()
    mo.md(rf"""
    # Quantization: step, zero point and rounding error

    A robot computer often stores its policy with 8 or 4 bits per weight instead of 32.
    Each weight then sits on a grid, and the rounding moves it. How far, and what does the network lose?
    This notebook builds the grid from its two numbers, the step and the zero point.
    It ends with a transformer of {_m["params"] / 1e6:.1f} million parameters quantized on an {_m["gpu"]}.

    | Where this idea lives in the repository | File |
    |---|---|
    | Measurements behind this notebook (quantization run) | [`integrations/mlsysbook/`](../../integrations/mlsysbook/README.md) |
    | INT8 engines of two trained policies | [`integrations/modelopt_inference/`](../../integrations/modelopt_inference/README.md) |
    | Why fewer bytes run faster | [Iron Law and roofline](01_iron_law_roofline.py) |

    Source of the formulas: *Machine Learning Systems* (V. Janapa Reddi), volume 1, chapter 10, section
    "Quantization methods", and the INT8 quantizer of TinyTorch module 15 (MIT). This notebook copies no book text.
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
            A wrong answer names what to read first.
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
    ## 1. The step sets the error

    An FP32 weight can take almost any value. $b$ bits give only $2^b$ codes (T2). How should they be spread?
    Symmetric quantization puts them evenly on $[-\max|w|,\ \max|w|]$: the step is $s = \max|w| / (2^{b-1} - 1)$.
    Rounding then moves each weight by at most $s/2$ (T1). If the weights span many steps, the error is uniform
    on a width of $s$. So its mean square is $s^2/12$ (T3).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    grid = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"s = \frac{\note{mm}{\tangle{m}}}{2^{\note{bb}{\tangle{b}} - 1} - 1}"
            ),
            parameters={
                "m": {"value": 1.0, "min_value": 0.05, "max_value": 10, "step": 0.05, "digits": 2, "color": DATA},
                "b": {"value": 4.0, "min_value": 2, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"mm": "largest weight magnitude", "bb": "bits"},
            theme="light",
        )
    )
    return (grid,)


@app.cell(hide_code=True)
def _(ObservablePlot, grid, mo):
    _v, _v0 = grid.values, grid.committed_values
    err, step = error_sample(_v["m"], int(_v["b"]))
    _hist, _edges = np.histogram(err / step, bins=24, range=(-0.6, 0.6), density=True)
    _rows = [{"e": float((a + b) / 2), "d": float(h)} for a, b, h in zip(_edges[:-1], _edges[1:], _hist)]
    mse = float(np.mean(err ** 2))
    _w = np.linspace(-_v["m"], _v["m"], 400)
    _saw = [{"w": float(x), "e": float(y)} for x, y in
            zip(_w, quantize_symmetric(_w, step, int(_v["b"])) - _w)]
    _step0 = symmetric_step(_v0["m"], int(_v0["b"]))
    hist_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "error / step", domain: [-0.6, 0.6] },
            y: { label: "density", grid: true, domain: [0, 1.6] },
            marks: [
                Plot.rectY(rows, { x1: (d) => d.e - 0.025, x2: (d) => d.e + 0.025, y: "d", fill: "#b45b1b" }),
                Plot.ruleY([1], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.ruleX([-0.5, 0.5], { stroke: "#444444" }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=300,
        height=240,
    )
    saw_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "weight w", grid: true },
            y: { label: "error", grid: true },
            marks: [
                Plot.ruleY([half, -half], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(saw, { x: "w", y: "e", stroke: "#b45b1b", strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={"saw": _saw, "half": step / 2},
        width=320,
        height=240,
    )
    mo.vstack(
        [
            grid,
            mo.hstack([hist_plot, saw_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Step $s = {step:.4f}$ (before your last drag: ${_step0:.4f}$). Left: errors of 20,000 uniform weights,
                in units of the step: flat between $-\tfrac12$ and $\tfrac12$. Right: the error of each weight,
                a sawtooth inside $\pm s/2$ (dashed). Measured MSE ${mse:.3e}$, model $s^2/12 = {step ** 2 / 12:.3e}$.
                """
            ),
        ],
        gap=0.6,
    )
    return mse, step


@app.cell(hide_code=True)
def _(grid, mo, mse, step):
    _v = grid.values
    _r = (symmetric_step(1, 4) / symmetric_step(1, 8)) ** 2
    mo.md(rf"""
    **Analogy.** A ruler with marks every millimeter reads any length to within half a millimeter.
    A ruler with marks every centimeter is ten times coarser, and its squared error is a hundred times larger.

    **Do.** Predict first, then drag to check:

    1. Drop $b$ from 8 to 4. By how much does $s$ grow?
    2. Double $m$. What happens to the MSE?
    3. Set $b = 2$. How many distinct values are left?

    **Observe.** With ${_v["b"]:.0f}$ bits there are ${2 ** int(_v["b"]) - 1}$ levels; the MSE is
    ${mse / (step ** 2 / 12):.3f}$ times the model. From INT8 to INT4 the MSE grows ${_r:.0f}$ times.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_grid = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_grid])
    return (check_grid,)


@app.cell(hide_code=True)
def _(check_grid, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_grid.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The zero point: a grid that need not be centered

    A ReLU output is never negative. A symmetric grid wastes half its codes on values that never occur.
    Why not move the grid? Asymmetric quantization spreads all 256 codes over $[\min, \max]$:
    $s = (\max - \min)/255$. The zero point $z = \mathrm{round}(-128 - \min / s)$ is the code whose value is 0.
    Section 1 still holds: the error is at most $s/2$, now with a smaller $s$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    zero = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"s &= \frac{\note{hh}{\tangle{hi}} - \note{ll}{\tangle{lo}}}{255} \\"
                r"z &= \mathrm{round}\Big(-128 - \frac{\tangle{lo}}{s}\Big)"
                r"\end{aligned}"
            ),
            parameters={
                "hi": {"value": 6.0, "min_value": 0.1, "max_value": 10, "step": 0.1, "digits": 1, "color": DATA},
                "lo": {"value": 0.0, "min_value": -10, "max_value": 0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={"hh": "largest value", "ll": "smallest value"},
            theme="light",
        )
    )
    return (zero,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, zero):
    _v = zero.values
    scale, zp = asymmetric_int8(_v["lo"], _v["hi"])
    sym = symmetric_step(max(abs(_v["lo"]), abs(_v["hi"])), 8)
    _codes = np.arange(-128, 128, 8)
    _rows = [{"code": int(c), "value": float(decode_int8(c, scale, zp)), "grid": "asymmetric"} for c in _codes]
    _rows += [{"code": int(c), "value": float(c * sym), "grid": "symmetric"} for c in _codes]
    zero_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "code", grid: true },
            y: { label: "value", grid: true },
            color: { legend: true, domain: ["asymmetric", "symmetric"], range: ["#246bce", "#888888"] },
            marks: [
                Plot.areaY([{ code: -128, lo: lo, hi: hi }, { code: 127, lo: lo, hi: hi }],
                           { x: "code", y1: "lo", y2: "hi", fill: "#147a68", fillOpacity: 0.12 }),
                Plot.line(rows, { x: "code", y: "value", stroke: "grid", strokeWidth: 2 }),
                Plot.dot([{ code: zp, value: 0 }], { x: "code", y: "value", fill: "#a23b78", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "zp": zp, "lo": _v["lo"], "hi": _v["hi"]},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            zero,
            zero_plot,
            mo.md(
                rf"""
                Asymmetric: $s = {scale:.4f}$, zero point $z = {zp}$ (magenta dot: code $z$ decodes to 0).
                Symmetric with the same largest magnitude: $s = {sym:.4f}$.
                The teal band is the data range; codes outside it are wasted.
                """
            ),
        ],
        gap=0.6,
    )
    return scale, sym, zp


@app.cell(hide_code=True)
def _(mo, scale, sym, zero, zp):
    _v = zero.values
    _used = 255 * (_v["hi"] - _v["lo"]) / (2 * 127 * max(abs(_v["lo"]), abs(_v["hi"])))
    mo.md(rf"""
    **Analogy.** A thermometer for a fridge does not need marks below absolute zero.
    Put all marks where the readings fall, and each mark is finer.

    **Do.** Predict first, then drag to check:

    1. Keep $lo = 0$. How does the asymmetric step compare with the symmetric one?
    2. Set $lo = -hi$. What is $z$ now?
    3. Raise $lo$ above 0 (not allowed here): why does TinyTorch widen the range to 0?

    **Observe.** The symmetric grid uses ${100 * min(_used, 1.0):.0f}$ % of its codes for this range.
    Its step is ${sym / scale:.2f}$ times the asymmetric step, so its MSE is ${(sym / scale) ** 2:.2f}$ times larger.
    The zero point ${zp}$ keeps 0 exact, which matters for padding and for ReLU outputs.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_zero = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_zero])
    return (check_zero,)


@app.cell(hide_code=True)
def _(check_zero, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_zero.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Granularity and bits on a trained network

    One weight matrix holds rows with different ranges. Which range sets the step?
    With one scale for the tensor, the widest row does, and narrow rows get a coarse grid (section 1).
    One scale for each row, or for each group of 64 weights, follows each range. The cost is one extra scale per row or group.
    For rows whose ranges are log-spaced over a spread $\rho$, the model predicts the MSE ratio below.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    gran = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\frac{\mathrm{MSE}_{tensor}}{\mathrm{MSE}_{row}} = \frac{\max_i c_i^2}{\mathrm{mean}_i\, c_i^2},"
                r"\quad \frac{c_{max}}{c_{min}} = \note{rr}{\tangle{rho}}"
            ),
            parameters={
                "rho": {"value": 10.0, "min_value": 1, "max_value": 1000, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"rr": "spread of row ranges"},
            theme="light",
        )
    )
    return (gran,)


@app.cell(hide_code=True)
def _(ObservablePlot, gran, mo):
    _v, _v0 = gran.values, gran.committed_values
    ratio = channel_mse_ratio(_v["rho"])
    _xs = np.geomspace(1, 1000, 80)
    _curve = [{"rho": float(x), "r": channel_mse_ratio(x)} for x in _xs]
    ratio_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", tickFormat: "~g", label: "spread of row ranges", grid: true },
            y: { type: "log", tickFormat: "~g", label: "MSE ratio: tensor / row", grid: true },
            marks: [
                Plot.line(curve, { x: "rho", y: "r", stroke: "#b45b1b", strokeWidth: 2.5 }),
                Plot.dot([{ rho: now, r: rnow }], { x: "rho", y: "r", stroke: "#147a68", strokeWidth: 3, r: 7 }),
                Plot.dot([{ rho: old, r: rold }], { x: "rho", y: "r", stroke: "#888888", r: 5 }),
            ],
        })
        """,
        variables={"curve": _curve, "now": _v["rho"], "rnow": ratio, "old": _v0["rho"],
                   "rold": channel_mse_ratio(_v0["rho"])},
        width=300,
        height=260,
    )
    _m = measured_quant()
    _bars = [{"v": f"INT{b} {g}", "loss": loss} for b, g, loss, _, _ in _m["rows"]]
    loss_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 120,
            x: { label: "validation loss (nats per character)", grid: true },
            y: { label: null, domain: names },
            marks: [
                Plot.barX(bars, { y: "v", x: "loss", fill: "#147a68" }),
                Plot.ruleX([base], { stroke: "#246bce", strokeWidth: 2, strokeDasharray: "4,3" }),
            ],
        })
        """,
        variables={"bars": _bars, "names": [b["v"] for b in _bars], "base": _m["fp32_val_loss"]},
        width=340,
        height=260,
    )
    mo.vstack(
        [
            gran,
            mo.hstack([ratio_plot, loss_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: at a spread of ${_v["rho"]:.0f}$, one scale for the tensor gives ${ratio:.1f}$ times the MSE.
                The reference is one scale for each row. Right: validation loss of the trained transformer after quantization
                (weights of step {_m["best_step"]} of {_m["steps"]}; dashed: FP32 at ${_m["fp32_val_loss"]:.3f}$).
                """
            ),
        ],
        gap=0.6,
    )
    return (ratio,)


@app.cell(hide_code=True)
def _(gran, mo, ratio):
    _m = measured_quant()
    _rows = {(b, g): (loss, mse, model) for b, g, loss, mse, model in _m["rows"]}
    _t4, _c4 = _rows[(4, "tensor")], _rows[(4, "channel")]
    if _t4[1] < 0.95 * _t4[2]:
        _note = "Narrow rows round to zero, and their error is the weight itself."
    else:
        _note = "Its rows span many steps, so the uniform model holds here."
    mo.md(rf"""
    **Analogy.** One shoe size for a whole family fits the father and fails the child.
    A size for each person costs a little more paper on the shoe box.

    **Do.** Predict first, then drag to check:

    1. Set the spread to 1. Do the two schemes differ?
    2. Set the spread to 100. How large is the ratio?
    3. Compare INT4 per tensor and per row in the bars. Which spends more loss?

    **Observe.** At this spread the model gives a ratio of ${ratio:.1f}$.
    Measured at INT4: per tensor the weight MSE is ${_t4[1]:.2e}$, per row ${_c4[1]:.2e}$.
    The per-tensor value is ${_t4[1] / _t4[2]:.3f}$ times its model ${_t4[2]:.2e}$. {_note}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gran = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_gran])
    return (check_gran,)


@app.cell(hide_code=True)
def _(check_gran, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_gran.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            r"Derivation: the $\mathrm{step}^2 / 12$ rule": mo.md(r"""
            Why uniform? A weight lands somewhere between two grid points. If the weights spread over many steps,
            no position inside one step is special. So the error $e$ is uniform on $[-s/2, s/2]$.
            Its variance is $\int_{-s/2}^{s/2} e^2\,\frac{de}{s} = \frac{1}{s}\cdot\frac{2}{3}\left(\frac{s}{2}\right)^3 = \frac{s^2}{12}$ (T3).
            From INT8 to INT4 the step grows by $127/7$, so the MSE grows by $(127/7)^2 \approx 329$.
            The test `test_mse_matches_step_squared_over_12` checks the rule on a million values.
            """),
            "Derivation: the zero point": mo.md(r"""
            Why $-128 - \min/s$? Code $q$ decodes to $(q - z)\,s$. The smallest value should get code $-128$:
            $(-128 - z)\,s = \min$, so $z = -128 - \min/s$. Rounding $z$ to an integer keeps 0 exact:
            the code $z$ decodes to $(z - z)\,s = 0$. TinyTorch widens the range to include 0 first, so $z$ stays a valid code.
            The test `test_zero_point_decodes_zero_exactly` checks four ranges; `test_tinytorch_docstring_example`
            checks the example of TinyTorch module 15.
            """),
            "Derivation: the granularity ratio": mo.md(r"""
            Why the square of the largest range? With one scale, every row uses the step $c_{max}/q$, so every row
            has the MSE $c_{max}^2 / (12 q^2)$. With one scale per row, row $i$ has $c_i^2 / (12 q^2)$.
            The ratio of the averages is $c_{max}^2 / \mathrm{mean}(c_i^2)$. The rule fails when $c_i < s/2$.
            Then the row rounds to zero, and its error is the row itself: smaller than the model.
            The test `test_channel_ratio_against_a_simulation` checks the ratio on 64 simulated rows.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _r = (symmetric_step(1, 4) / symmetric_step(1, 8)) ** 2
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A colleague quantizes a policy to INT4 with one scale per tensor, and the robot drops
            objects. INT8 with the same scheme works. Explain both facts with the step, and name the first fix.
            Answer aloud first.
            """),
            mo.accordion({"Answer": mo.md(
                rf"INT4 has a step 18 times larger, so the MSE grows ${_r:.0f}$ times. One scale per tensor "
                r"lets the widest row set the step, so narrow rows round to zero. First fix: one scale per row or per "
                r"group of 64 weights, then check the loss again."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 3 and the first derivation.
            Then read chapter 10 of volume 1, section "Quantization methods", in the book's source.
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
