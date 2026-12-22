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
def static_bytes(params, bytes_per_value, states):
    """Weights + gradients + optimizer states in bytes: P e (2 + k) (vol1 ch 8, "Optimizers and their memory").

    k = 0 for plain SGD, 1 for SGD with momentum, 2 for Adam (first and second moment).
    """
    return params * bytes_per_value * (2 + states)


@app.function
def saved_activation_bytes(batch, layers, width, bytes_per_value):
    """Values that L blocks Linear -> ReLU keep for backward: one b x d tensor for each block (vol1 ch 8,
    "Backpropagation and activation memory")."""
    return batch * layers * width * bytes_per_value


@app.function
def largest_batch(capacity_gb, params_m, states, layers, width, bytes_per_value):
    """The largest batch whose static state plus saved activations fit into capacity_gb (1 GB = 1e9 bytes)."""
    free = capacity_gb * 1e9 - static_bytes(params_m * 1e6, bytes_per_value, states)
    if free <= 0:
        return 0
    return int(free // (layers * width * bytes_per_value))


@app.function
def checkpoint_units(layers, segments):
    """Stored activations in units of one block with `segments` checkpoints: s + L/s (Chen et al. 2016).

    The s segment inputs stay; during backward one segment of L/s blocks is computed again.
    """
    return segments + layers / segments


@app.function
def toy_tape(layers):
    """A hand-made autograd tape of L blocks Linear -> ReLU: the ids of the tensors each op saves.

    Linear saves its input; ReLU saves its output. Tensor ids: 'x0' is the input, 'z{i}' a Linear output,
    'a{i}' a ReLU output (the input of the next block).
    """
    saved = []
    h = "x0"
    for i in range(layers):
        saved.append(h)  # Linear i keeps its input
        z = f"z{i}"
        a = f"a{i}"
        saved.append(a)  # ReLU i keeps its output
        h = a
    return saved


@app.function
def measured_memory():
    """Training-step memory of an MLP of Linear -> ReLU blocks on one GPU (FP32 values).

    Source: integrations/mlsysbook/results/train_memory.json, job 26317654 (measure_gpu.py memory).
    bytes_per_param: steady memory between steps divided by the parameter count, for each optimizer.
    adam_rows: (batch, GiB saved after the forward pass, GiB peak of forward and backward, step ms).
    ckpt_rows: (segments, saved after forward, peak of forward and backward; both in units of one b x d tensor,
    step ms); segments 0 means no checkpointing.
    """
    return {'gpu': 'NVIDIA H100 NVL',
            'job': '26317654',
            'width': 8192,
            'layers': 16,
            'params': 1073872896,
            'bytes_per_param': {'sgd': 8.063, 'momentum': 12.063, 'adam': 16.063},
            'adam_rows': [(256, 0.125, 0.3907, 40.1),
                          (512, 0.25, 0.5313, 46.0),
                          (1024, 0.5, 0.875, 58.3),
                          (2048, 1.0, 1.5, 85.2),
                          (4096, 2.0, 2.6289, 140.2),
                          (8192, 4.0, 5.0, 257.3)],
            'ckpt_layers': 32,
            'ckpt_batch': 4096,
            'ckpt_rows': [(0, 32.0, 37.03, 277.3),
                          (1, 1.0, 37.03, 349.8),
                          (2, 2.0, 22.03, 348.8),
                          (4, 4.0, 16.03, 350.3),
                          (8, 8.0, 16.03, 348.3),
                          (16, 16.0, 22.03, 348.9),
                          (32, 32.0, 37.03, 349.2)]}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How many bytes per parameter does FP32 Adam training hold before any activation?",
         "16: 4 for the weight, 4 for its gradient, 8 for the two moments."),
        ("Why does mixed-precision Adam still hold 16 bytes per parameter?",
         "2 (FP16 weight) + 2 (FP16 gradient) + 4 (FP32 master weight) + 8 (two FP32 moments) = 16."),
        ("Which memory term grows with the batch size?",
         "The activations that backward needs: in L blocks of width d, about b L d e bytes."),
        ("What does activation checkpointing keep, and what does it cost?",
         "Only the inputs of s segments; backward computes each segment again: about one extra forward pass."),
        ("Which number of segments minimizes s + L/s?",
         "s = sqrt(L), with a cost of 2 sqrt(L) blocks instead of L."),
        ("How do you find the largest batch that fits?",
         "Subtract the static state from the GPU memory and divide by the activation bytes of one sample."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Each value costs its bytes",
         "A stored value takes the bytes of its number format: 4 for FP32, 2 for FP16 and BF16."),
        ("T2", "Backward needs forward values",
         "The gradient rule of a linear layer y = W x uses its input x from the forward pass."),
        ("T3", "Optimizers keep state per parameter",
         "Adam keeps two moment values for every parameter, momentum SGD keeps one and plain SGD keeps none."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Static state per parameter", ["T1", "T3"]),
        ("A", "Activations grow with batch", ["T1", "T2"]),
        ("C", "Checkpoints trade compute for memory", ["A"]),
        ("G", "Largest batch that fits", ["S", "A", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "How many bytes does one FP32 number take?", "4", ["2", "8", "32"],
         "FP32 has 32 bits, and 8 bits make a byte (T1). The answer 32 counts bits, not bytes. "
         "If this was new, read [Iron Law and roofline](01_iron_law_roofline.py), section 3, on bytes per value."),
        ("footing", "A layer computes y = W x. Which forward value does the gradient with respect to W need?",
         "The input x", ["The output y only", "No forward value", "The old gradient of W"],
         "dL/dW = (dL/dy) x^T, so the input x must stay in memory until backward (T2). "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 2."),
        (1, "A model of 1 billion parameters trains with FP32 Adam. How much do weights, gradients and states take?",
         "16 GB", ["4 GB", "8 GB", "12 GB"],
         "4 + 4 + 8 = 16 bytes for each parameter (T1, T3). The answer 4 GB counts only the weights; "
         "12 GB forgets the gradients."),
        (1, "You switch from FP32 Adam to plain SGD. How many bytes per parameter remain?", "8", ["16", "4", "12"],
         "Plain SGD keeps no state (T3): weights and gradients remain, 4 + 4 = 8 bytes. "
         "The answer 12 keeps one moment, as SGD with momentum does."),
        (2, "You double the batch size. What happens to the saved activations?",
         "They double", ["They stay the same", "They grow 4 times", "They halve"],
         "Each sample keeps its own forward values (T2), so the bytes are b L d e: linear in b. "
         "The static state stays the same; that is the misconception of the first wrong answer."),
        (2, "16 blocks, width 4096, FP32, batch 1024. How large are the saved activations?",
         "0.25 GiB", ["0.0156 GiB", "4 GiB", "1 GiB"],
         "1024 x 16 x 4096 x 4 bytes = 268,435,456 bytes = 0.25 GiB. The answer 4 GiB multiplies by 16 twice."),
        (3, "A network has 64 blocks. Which number of segments stores the fewest activations?",
         "8", ["64", "32", "1"],
         "s + 64/s is smallest at s = sqrt(64) = 8, with 16 block units. One segment keeps all 64 blocks for "
         "recomputation; 64 segments keep 64 boundaries."),
        (3, "Checkpointing with 8 segments on 64 blocks: how many block units does backward hold at most?",
         "16", ["64", "8", "72"],
         "8 boundaries plus one segment of 64/8 = 8 blocks being recomputed: 16. The answer 72 adds the "
         "boundaries to all 64 blocks, as if nothing were freed."),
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
def test_static_state_matches_the_book():
    # vol1 ch 8: FP32 Adam 4 + 4 + 8 = 16 bytes; mixed precision 2 + 2 + 4 + 8 = 16 bytes.
    assert static_bytes(1, 4, 2) == 16
    assert static_bytes(1, 4, 0) == 8 and static_bytes(1, 4, 1) == 12
    assert 2 + 2 + 4 + 2 * 4 == static_bytes(1, 4, 2)


@app.function
def test_saved_activations_equal_a_counted_tape():
    # Independent count: the unique tensors a hand-made tape keeps, minus the input that exists before the step.
    for layers in (1, 3, 16):
        unique = set(toy_tape(layers)) - {"x0"}
        assert len(unique) == layers
        assert saved_activation_bytes(7, layers, 5, 4) == 7 * 5 * 4 * len(unique)


@app.function
def test_best_segments_is_the_square_root():
    for layers in (16, 36, 64, 144):
        divisors = [s for s in range(1, layers + 1) if layers % s == 0]
        best = min(divisors, key=lambda s: checkpoint_units(layers, s))
        assert best == math.isqrt(layers)
        assert abs(checkpoint_units(layers, best) - 2 * math.sqrt(layers)) < 1e-12


@app.function
def test_largest_batch_matches_a_search():
    for cap, p, k, layers, width in [(80, 1074, 2, 16, 8192), (40, 268, 2, 16, 4096), (24, 100, 1, 8, 2048)]:
        b = largest_batch(cap, p, k, layers, width, 4)
        need = lambda n: static_bytes(p * 1e6, 4, k) + saved_activation_bytes(n, layers, width, 4)  # noqa: E731
        assert need(b) <= cap * 1e9 < need(b + 1)
    assert largest_batch(1, 1000, 2, 16, 4096, 4) == 0


@app.function
def test_measured_state_and_activations_follow_the_model():
    # Measured data. Each optimizer state adds exactly 4 bytes per parameter; the fixed workspace of the GPU
    # library cancels in the differences. The forward pass saves L d e bytes per sample.
    m = measured_memory()
    per = m["bytes_per_param"]
    assert abs(per["momentum"] - per["sgd"] - 4.0) < 0.01 and abs(per["adam"] - per["sgd"] - 8.0) < 0.01
    assert 8.0 <= per["sgd"] < 8.5
    for b, saved_gib, _, _ in m["adam_rows"]:
        model = saved_activation_bytes(b, m["layers"], m["width"], 4) / 2**30
        assert abs(saved_gib / model - 1.0) < 0.01
    for s, saved_units, _, _ in m["ckpt_rows"]:
        assert abs(saved_units - (s if s else m["ckpt_layers"])) < 0.05


@app.function
def test_quiz_answers():
    assert static_bytes(1e9, 4, 2) / 1e9 == 16 and static_bytes(1, 4, 0) == 8
    assert saved_activation_bytes(2048, 16, 4096, 4) == 2 * saved_activation_bytes(1024, 16, 4096, 4)
    assert saved_activation_bytes(1024, 16, 4096, 4) / 2**30 == 0.25
    assert min(range(1, 65), key=lambda s: checkpoint_units(64, s)) == 8
    assert checkpoint_units(64, 8) == 16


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo



@app.cell(hide_code=True)
def _(mo):
    _m = measured_memory()
    mo.md(rf"""
    # Training memory: what fills the GPU

    Fine-tuning a robot policy stops with "CUDA out of memory" long before the GPU is busy.
    Three things fill the memory: the state of every parameter, the values that backward needs, and temporaries.
    This notebook counts each one and compares the count with a training step measured on an {_m["gpu"]}.

    | Where this idea lives in the repository | File |
    |---|---|
    | Measurements behind this notebook (memory sweep) | [`integrations/mlsysbook/`](../../integrations/mlsysbook/README.md) |
    | Fine-tuning a 3B VLA with a memory probe | [`vla/lingbot_vla/`](../../vla/lingbot_vla/README.md) |
    | Roofline and the cost of one step | [Iron Law and roofline](01_iron_law_roofline.py) |

    Source of the formulas: *Machine Learning Systems* (V. Janapa Reddi), volume 1, chapter 8, sections
    "Optimizers and their memory" and "Backpropagation and activation memory". This notebook copies no book text.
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
    ## 1. Static state: bytes for every parameter

    Why does a model that needs 2 GB to run need far more to train? Training keeps more than the weights.
    Each parameter has a gradient of the same format (T1). Adam keeps two moments for each parameter (T3).
    So the static state is $M = P\,e\,(2 + k)$ for $P$ parameters, $e$ bytes per value and $k$ optimizer states.
    It does not depend on the batch: it is the floor under every training step.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    state = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"M = \note{pp}{\tangle{P}} \cdot \note{ee}{\tangle{e}} \cdot (2 + \note{kk}{\tangle{k}})"
            ),
            parameters={
                "P": {"value": 1000.0, "min_value": 1, "max_value": 70000, "step": 1, "digits": 0, "color": DATA},
                "e": {"value": 4.0, "min_value": 1, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
                "k": {"value": 2.0, "min_value": 0, "max_value": 3, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"pp": "million parameters", "ee": "bytes per value", "kk": "optimizer states"},
            theme="light",
        )
    )
    return (state,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, state):
    _v, _v0 = state.values, state.committed_values
    m_gb = static_bytes(_v["P"] * 1e6, _v["e"], _v["k"]) / 1e9
    _m0 = static_bytes(_v0["P"] * 1e6, _v0["e"], _v0["k"]) / 1e9
    _meas = measured_memory()
    _bars = [{"part": "weights", "gb": _v["P"] * 1e6 * _v["e"] / 1e9},
             {"part": "gradients", "gb": _v["P"] * 1e6 * _v["e"] / 1e9},
             {"part": "optimizer states", "gb": _v["P"] * 1e6 * _v["e"] * _v["k"] / 1e9}]
    _pts = [{"opt": o, "set": "measured", "b": _meas["bytes_per_param"][o]} for o in ("sgd", "momentum", "adam")]
    _pts += [{"opt": o, "set": "model 4 (2 + k)", "b": static_bytes(1, 4, k)} for o, k in
             (("sgd", 0), ("momentum", 1), ("adam", 2))]
    bars_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 110,
            x: { label: "GB", grid: true },
            y: { label: null, domain: ["weights", "gradients", "optimizer states"] },
            marks: [
                Plot.barX(bars, { y: "part", x: "gb", fill: "#246bce" }),
                Plot.ruleX([0]),
            ],
        })
        """,
        variables={"bars": _bars},
        width=330,
        height=200,
    )
    pts_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "optimizer", domain: ["sgd", "momentum", "adam"] },
            y: { label: "bytes per parameter", grid: true, domain: [0, 18] },
            color: { legend: true, domain: ["measured", "model 4 (2 + k)"], range: ["#147a68", "#6f5cbd"] },
            marks: [
                Plot.dot(pts, { x: "opt", y: "b", stroke: "set", r: 7, strokeWidth: 3 }),
            ],
        })
        """,
        variables={"pts": _pts},
        width=290,
        height=200,
    )
    mo.vstack(
        [
            state,
            mo.hstack([bars_plot, pts_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Static state $M = {m_gb:.2f}$ GB (before your last drag: ${_m0:.2f}$ GB).
                Right: bytes per parameter measured between two steps for
                ${_meas["params"] / 1e9:.2f}$ billion parameters, next to the model.
                """
            ),
        ],
        gap=0.6,
    )
    return (m_gb,)


@app.cell(hide_code=True)
def _(m_gb, mo, state):
    _v = state.values
    _a = measured_memory()["bytes_per_param"]["adam"]
    mo.md(rf"""
    **Analogy.** A shop keeps each product on the shelf, a price tag for it, and two notes on how it sold.
    The notes take more room than the products.

    **Do.** Predict first, then drag to check:

    1. Set $k$ to 0, then to 2. How much memory does Adam add for this model?
    2. Set $e$ to 2. Does this describe mixed-precision Adam? Open the derivation below.
    3. Find the largest $P$ whose Adam state fits in 80 GB.

    **Observe.** ${_v["P"]:.0f}$ million parameters need ${m_gb:.1f}$ GB before any activation.
    The measured Adam state is ${_a:.3f}$ bytes per parameter. The small excess over 16 is a fixed library workspace.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_state = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_state])
    return (check_state,)


@app.cell(hide_code=True)
def _(check_state, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_state.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Activations grow with the batch

    Static state explains the floor. Why does a larger batch fail when the state fits?
    Backward needs forward values (T2): each linear layer keeps its input, each ReLU keeps its output.
    In a stack of Linear and ReLU blocks these are the same tensor, so each block keeps one $b \times d$ tensor.
    For $L$ blocks of width $d$: $M_{act} = b\,L\,d\,e$ bytes (T1). Backward adds a few temporaries of the same size.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    act = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"M_{act} = \note{bb}{\tangle{b}} \cdot \note{ll}{\tangle{L}} \cdot \note{dd}{\tangle{d}} \cdot 4"
            ),
            parameters={
                "b": {"value": 1024.0, "min_value": 1, "max_value": 16384, "step": 1, "digits": 0, "color": DATA},
                "L": {"value": 16.0, "min_value": 1, "max_value": 128, "step": 1, "digits": 0, "color": MODEL},
                "d": {"value": 4096.0, "min_value": 128, "max_value": 16384, "step": 128, "digits": 0, "color": MODEL},
            },
            notes={"bb": "batch size", "ll": "blocks", "dd": "width"},
            theme="light",
        )
    )
    return (act,)


@app.cell(hide_code=True)
def _(ObservablePlot, act, mo):
    _v, _v0 = act.values, act.committed_values
    _meas = measured_memory()
    act_gib = saved_activation_bytes(_v["b"], _v["L"], _v["d"], 4) / 2**30
    _bs = np.linspace(0, max(r[0] for r in _meas["adam_rows"]), 50)
    _model = [{"b": float(x), "gib": saved_activation_bytes(x, _meas["layers"], _meas["width"], 4) / 2**30} for x in _bs]
    _pts = [{"b": r[0], "gib": r[1], "set": "saved after forward"} for r in _meas["adam_rows"]]
    _pts += [{"b": r[0], "gib": r[2], "set": "peak in backward"} for r in _meas["adam_rows"]]
    _now = saved_activation_bytes(_v["b"], _meas["layers"], _meas["width"], 4) / 2**30
    act_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "batch size", grid: true },
            y: { label: "GiB", grid: true },
            color: { legend: true, domain: ["saved after forward", "peak in backward"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.line(model, { x: "b", y: "gib", stroke: "#6f5cbd", strokeWidth: 2.5 }),
                Plot.dot(pts, { x: "b", y: "gib", fill: "set", r: 5 }),
                Plot.ruleX([bnow], { stroke: "#246bce", strokeDasharray: "4,3" }),
                Plot.dot([{ b: bnow, gib: now }], { x: "b", y: "gib", stroke: "#246bce", strokeWidth: 3, r: 7 }),
            ],
        })
        """,
        variables={"model": _model, "pts": _pts, "bnow": _v["b"], "now": _now},
        width=620,
        height=300,
    )
    _old = saved_activation_bytes(_v0["b"], _v0["L"], _v0["d"], 4) / 2**30
    mo.vstack(
        [
            act,
            act_plot,
            mo.md(
                rf"""
                Your setting keeps $M_{{act}} = {act_gib:.3f}$ GiB (before your last drag: ${_old:.3f}$ GiB).
                Purple: the model for the measured network ({_meas["layers"]} blocks of width {_meas["width"]}).
                Teal: bytes saved after the forward pass. Orange: the peak during backward, with its temporaries.
                The blue ring marks your batch on the measured network.
                """
            ),
        ],
        gap=0.6,
    )
    return (act_gib,)


@app.cell(hide_code=True)
def _(act, act_gib, mo):
    _v = act.values
    _meas = measured_memory()
    _b80 = largest_batch(80, 1000, 2, _v["L"], _v["d"], 4)
    _rows = _meas["adam_rows"]
    _slope = (_rows[-1][2] - _rows[0][2]) / (_rows[-1][0] - _rows[0][0]) * 2**30
    _unit = _meas["layers"] * _meas["width"] * 4
    _tmp = ("The temporaries of backward scale with the batch too." if _slope / _unit > 1.05
            else "The temporaries of backward add almost nothing per sample.")
    mo.md(rf"""
    **Analogy.** A cook who must undo every step keeps a photo of each step.
    More dishes at once means more photos, not a bigger kitchen.

    **Do.** Predict first, then drag to check:

    1. Double $b$. Does $M_{{act}}$ double?
    2. Keep $b \cdot L$ fixed and swap the two. Does the memory change?
    3. Raise $b$ until $M_{{act}}$ passes 40 GiB. Which batch is that?

    **Observe.** You keep ${act_gib:.2f}$ GiB. With 1 billion Adam parameters (16 GB) in 80 GB,
    these blocks allow a batch of at most ${_b80}$. On the measured network each extra sample raises the backward peak
    by ${_slope / _unit:.2f}$ times the model bytes. {_tmp}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_act = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_act])
    return (check_act,)


@app.cell(hide_code=True)
def _(check_act, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_act.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Checkpointing: trade compute for memory

    Section 2 keeps all $L$ block outputs until backward. Do they all have to wait in memory?
    Each one can be computed again from an earlier one. Split the blocks into $s$ segments and keep only the segment inputs.
    Backward recomputes one segment of $L/s$ blocks at a time, so the memory holds $s + L/s$ block units.
    The price is about one extra forward pass. The schedule comes from Chen et al. (2016).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    ckpt = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"U = \note{ss}{\tangle{s}} + \frac{\note{ll}{\tangle{L}}}{\tangle{s}}"
            ),
            parameters={
                "s": {"value": 4.0, "min_value": 1, "max_value": 64, "step": 1, "digits": 0, "color": WEIGHT},
                "L": {"value": 32.0, "min_value": 1, "max_value": 256, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"ss": "segments kept", "ll": "blocks"},
            theme="light",
        )
    )
    return (ckpt,)


@app.cell(hide_code=True)
def _(ObservablePlot, ckpt, mo):
    _v, _v0 = ckpt.values, ckpt.committed_values
    _meas = measured_memory()
    units = checkpoint_units(_v["L"], _v["s"])
    _ss = np.arange(1, max(int(_v["L"]), 2) + 1)
    _curve = [{"s": int(s), "u": checkpoint_units(_v["L"], s)} for s in _ss]
    _old = [{"s": int(s), "u": checkpoint_units(_v0["L"], s)} for s in np.arange(1, max(int(_v0["L"]), 2) + 1)]
    _lm = _meas["ckpt_layers"]
    _pts = [{"s": r[0], "u": r[2], "set": "measured peak"} for r in _meas["ckpt_rows"] if r[0] > 0]
    _pts += [{"s": r[0], "u": checkpoint_units(_lm, r[0]), "set": f"model, L = {_lm}"} for r in _meas["ckpt_rows"] if r[0] > 0]
    ckpt_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", tickFormat: "~g", label: "segments s", grid: true },
            y: { label: "block units held", grid: true },
            color: { legend: true },
            marks: [
                Plot.line(old, { x: "s", y: "u", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "s", y: "u", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(pts, { x: "s", y: "u", fill: "set", r: 5 }),
                Plot.dot([{ s: snow, u: unow }], { x: "s", y: "u", stroke: "#a23b78", strokeWidth: 3, r: 7 }),
            ],
        })
        """,
        variables={"curve": _curve, "old": _old, "pts": _pts, "snow": _v["s"], "unow": units},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            ckpt,
            ckpt_plot,
            mo.md(
                rf"""
                $U = {units:.2f}$ block units instead of ${_v["L"]:.0f}$. The best choice is $s = \sqrt{{L}}
                = {math.sqrt(_v["L"]):.1f}$ with $U = {2 * math.sqrt(_v["L"]):.1f}$.
                The dots: the measured peak of backward on {_lm} blocks (batch {_meas["ckpt_batch"]}) next to the model.
                """
            ),
        ],
        gap=0.6,
    )
    return (units,)


@app.cell(hide_code=True)
def _(ckpt, mo, units):
    _v = ckpt.values
    _rows = {r[0]: r for r in measured_memory()["ckpt_rows"]}
    _base = _rows[0][3]
    _best = min((r for r in _rows.values() if r[0] > 0), key=lambda r: r[2])
    _gap = _best[2] - checkpoint_units(measured_memory()["ckpt_layers"], _best[0])
    mo.md(rf"""
    **Analogy.** A hiker takes a photo at every fifth turn, not at every turn.
    To retrace a stretch, the hiker walks it again from the last photo.

    **Do.** Predict first, then drag to check:

    1. Set $s = 1$, then $s = L$. Why do both keep many units?
    2. Set $L = 64$. Which $s$ gives the fewest units?
    3. Compare the measured dots with the model. Is the gap constant?

    **Observe.** Your choice holds ${units:.1f}$ units, ${100 * units / _v["L"]:.0f}$ % of no checkpointing.
    On the GPU the best measured setting ($s = {_best[0]}$) holds ${_best[2]:.1f}$ units, ${_gap:.1f}$ above the model:
    the temporaries of backward. Its step takes ${_best[3]:.0f}$ ms against ${_base:.0f}$ ms without checkpoints.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ckpt = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_ckpt])
    return (check_ckpt,)


@app.cell(hide_code=True)
def _(check_ckpt, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_ckpt.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: 16 bytes for each parameter": mo.md(r"""
            Why count per parameter? Every tensor of the static state has one entry for each parameter.
            FP32 Adam keeps the weight, its gradient and two moments: $4 + 4 + 4 + 4 = 16$ bytes (T1, T3).
            Mixed precision stores the weight and the gradient in FP16 ($2 + 2$). It still updates an FP32 master
            weight (4) with FP32 moments (8): again 16 bytes. So mixed precision saves activation memory, not state.
            The test `test_static_state_matches_the_book` checks both sums.
            """),
            "Derivation: one tensor for each block": mo.md(r"""
            Why not two tensors per block? Linear keeps its input $x$ for $\partial L/\partial W = g\,x^T$ (T2).
            ReLU keeps its output $a$ to know where the gradient passes. The output of ReLU $i$ is the input
            of Linear $i+1$, so the two keep the same tensor. The input of block 1 exists before the step.
            So a step adds $L$ tensors of $b \times d$ values: $b\,L\,d\,e$ bytes.
            The test `test_saved_activations_equal_a_counted_tape` counts the tensors of a hand-made tape.
            """),
            "Derivation: the square-root schedule": mo.md(r"""
            Why $s + L/s$? The $s$ segment inputs stay for the whole backward pass. Backward then needs the outputs
            of one segment at a time: $L/s$ blocks. Minimize over $s$: $1 - L/s^2 = 0$ gives $s = \sqrt{L}$
            and $U = 2\sqrt{L}$. Each block is computed twice, so the step does one forward pass more.
            The test `test_best_segments_is_the_square_root` searches all divisors.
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

            **Teach back.** A 500-million-parameter policy trains with FP32 Adam on a 40 GB GPU. Its 24 blocks of
            width 2048 keep activations. What batch fits? What would you change first if it does not? Answer aloud first.
            """),
            mo.accordion({"Answer": mo.md(
                rf"Static state: $16 \times 0.5 = {static_bytes(500e6, 4, 2) / 1e9:.0f}$ GB. "
                rf"Activations per sample: $24 \times 2048 \times 4 = {saved_activation_bytes(1, 24, 2048, 4):,}$ bytes. "
                rf"So $b \le {largest_batch(40, 500, 2, 24, 2048, 4)}$, before temporaries. "
                r"If it does not fit: checkpoint the blocks, or lower $e$ with mixed precision for the activations."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2.
            Then read chapter 8 of volume 1, section "Computation and Memory Costs of Training", in the book's source.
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
