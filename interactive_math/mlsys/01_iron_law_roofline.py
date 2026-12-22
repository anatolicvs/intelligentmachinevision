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
def iron_law(d_mb, b_gbs, o_gflop, r_tflops, eta, l_ms):
    """The three terms of the Iron Law in ms, and the totals without and with overlap.

    D/B + O/(R eta) + L (Machine Learning Systems, vol1 ch 1, "Iron Law of ML Systems"). Units: MB over GB/s gives ms,
    GFLOP over TFLOP/s gives ms.
    """
    mem = d_mb / b_gbs
    cmp = o_gflop / (r_tflops * eta)
    return {"memory_ms": mem, "compute_ms": cmp, "latency_ms": l_ms,
            "sequential_ms": mem + cmp + l_ms, "overlap_ms": max(mem, cmp) + l_ms}


@app.function
def attainable_tflops(r_tflops, b_gbs, intensity):
    """Roofline: min(R, B I) in TFLOP/s for B in GB/s and I in FLOP/byte (vol1 ch 11, "The roofline model")."""
    return np.minimum(r_tflops, b_gbs * np.asarray(intensity, dtype=float) / 1000.0)


@app.function
def ridge_point(r_tflops, b_gbs):
    """Intensity where the two ceilings meet: R / B in FLOP/byte (vol1 ch 11, "Hardware ridge points")."""
    return r_tflops * 1000.0 / b_gbs


@app.function
def gemm_intensity(m, k, e):
    """FLOP per byte of C = A B with A of m x k, B of k x k, each operand read once and C written once."""
    m = np.asarray(m, dtype=float)
    return 2.0 * m * k * k / (e * (m * k + k * k + m * k))


@app.function
def ridge_batch(ridge, k, e):
    """The batch m at which gemm_intensity(m, k, e) equals the ridge. Infinite when k <= ridge e."""
    if k <= ridge * e:
        return math.inf
    return ridge * e * k / (2.0 * k - 2.0 * ridge * e)


@app.function
def measured_roofline():
    """Roofline measurements of one GPU (GEMM with K = N = 8192, no TF32; copy of 1 GiB).

    Source: integrations/mlsysbook/results/roofline.json, job 26317654 (measure_gpu.py roofline).
    gemm rows: (batch m, intensity in FLOP/byte, TFLOP/s).
    """
    return {'gpu': 'NVIDIA H100 NVL',
            'job': '26317654',
            'copy_gb_s': 3551.9,
            'peak_fp16_tflops': 496.52,
            'peak_fp32_tflops': 45.14,
            'gemm_fp16': [(1, 1.0, 3.03),
                          (2, 2.0, 6.04),
                          (4, 4.0, 12.04),
                          (8, 7.98, 23.9),
                          (16, 15.94, 47.29),
                          (32, 31.75, 92.1),
                          (64, 63.02, 174.31),
                          (128, 124.12, 302.3),
                          (256, 240.94, 399.2),
                          (512, 455.11, 399.06),
                          (1024, 819.2, 481.17),
                          (2048, 1365.33, 496.52),
                          (4096, 2048.0, 494.19),
                          (8192, 2730.67, 477.26)],
            'gemm_fp32': [(1, 0.5, 1.7),
                          (2, 1.0, 1.78),
                          (4, 2.0, 3.56),
                          (8, 3.99, 7.01),
                          (16, 7.97, 12.44),
                          (32, 15.88, 18.89),
                          (64, 31.51, 36.12),
                          (128, 62.06, 38.08),
                          (256, 120.47, 37.92),
                          (512, 227.56, 44.42),
                          (1024, 409.6, 45.14),
                          (2048, 682.67, 45.13),
                          (4096, 1024.0, 44.96),
                          (8192, 1365.33, 40.29)]}


@app.function
def datasheet_a100():
    """Datasheet values of the A100 80 GB in MLSys·im 0.3.3 (Apache-2.0): dense FP16, FP32, HBM bandwidth, launch cost.

    Source: integrations/mlsysbook/results/datasheets_mlsysim.json (NVIDIA A100 datasheet, via MLSys·im).
    """
    return {"fp16_tflops": 312.0, "fp32_tflops": 19.5, "bandwidth_gb_s": 2039.0, "dispatch_ms": 0.015}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the Iron Law of ML systems and name its three terms.",
         "T = D/B + O/(R eta) + L: data movement, arithmetic at an efficiency eta, and a fixed overhead such as a launch."),
        ("What changes when data movement and arithmetic overlap?",
         "T is at least max(D/B, O/(R eta)) + L. Only the larger term counts, so speeding up the smaller one buys nothing."),
        ("State the roofline bound.",
         "Attainable FLOP/s = min(R, B I), with I = O/D the arithmetic intensity in FLOP per byte."),
        ("What is the ridge point, and what does it tell you?",
         "R / B. A kernel with I below it is limited by memory bandwidth; above it, by peak arithmetic."),
        ("Why is a GEMV (batch 1) of a policy network memory bound on any GPU?",
         "Each weight is read once and used once: about 1 FLOP per byte in FP16, far below every GPU ridge point."),
        ("For FP16 and a wide layer, what is the arithmetic intensity of a GEMM with batch m?",
         "About m FLOP per byte: I = 2 m k^2 / (2 (2 m k + k^2)) tends to m when k is much larger than m."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Bytes over bandwidth take time",
         "Moving D bytes over a link that carries at most B bytes each second takes at least D/B seconds."),
        ("T2", "Operations over peak take time",
         "A processor that completes at most R operations each second needs at least O/R seconds for O operations."),
        ("T3", "Intensity is FLOPs per byte",
         "Arithmetic intensity is defined as the operations of a kernel divided by the bytes it moves: I = O/D."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Iron Law: three terms add", ["T1", "T2"]),
        ("O", "Overlap keeps the larger term", ["S"]),
        ("R", "Roofline: the lower ceiling wins", ["O", "T3"]),
        ("G", "Batch moves a GEMM rightward", ["R", "T3"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A link carries 2 GB/s. How long does it take to move 10 MB?",
         "5 ms", ["0.2 ms", "20 ms", "50 ms"],
         "10 MB / 2 GB/s = 0.005 s (T1). The answer 0.2 ms divides the wrong way round, 50 ms mixes up MB and GB. "
         "If this was new, read [Linear maps](../foundations/01_linear_maps.py) for units in products, then return."),
        ("footing", "A kernel does 6 GFLOP and moves 2 GB. What is its arithmetic intensity?",
         "3 FLOP per byte", ["0.33 FLOP per byte", "12 FLOP per byte", "6 FLOP per byte"],
         "I = O/D = 6 / 2 = 3 (T3). The answer 0.33 divides bytes by operations. "
         "If this was new, reread the definition T3 below before section 2."),
        (1, "D/B is 1 ms, O/(R eta) is 3 ms and L is 0.1 ms. The two transfers overlap fully. What is T?",
         "3.1 ms", ["4.1 ms", "3 ms", "1.1 ms"],
         "With overlap only the larger of the two terms counts: max(1, 3) + 0.1 = 3.1 ms. "
         "The answer 4.1 ms adds the terms as if nothing overlapped; 3 ms forgets the fixed overhead L."),
        (1, "Memory time dominates a kernel. You double the peak R. What happens to T under full overlap?",
         "It stays almost the same", ["It falls to about half", "It doubles", "It falls to about a quarter"],
         "T = max(D/B, O/(R eta)) + L. A larger R shrinks only the smaller term, so T does not move. "
         "Halving T needs twice the bandwidth or half the bytes."),
        (2, "A GPU has R = 312 TFLOP/s and B = 2,000 GB/s. A kernel has I = 10 FLOP/byte. What can it attain?",
         "20 TFLOP/s", ["312 TFLOP/s", "156 TFLOP/s", "31.2 TFLOP/s"],
         "I = 10 lies below the ridge 312,000 / 2,000 = 156, so the memory ceiling holds: B I = 2,000 x 10 GFLOP/s. "
         "The answer 312 TFLOP/s reads the compute ceiling where it does not apply."),
        (2, "A newer GPU raises R by 3 times and B by 1.6 times. What happens to the ridge point?",
         "It moves right, to 1.875 times", ["It moves left, to 0.53 times", "It stays where it was",
                                            "It moves right, to 4.8 times"],
         "The ridge is R/B, so it scales by 3 / 1.6 = 1.875. A kernel that was compute bound can become memory bound "
         "on the newer GPU. The answer 4.8 multiplies the two factors."),
        (3, "An FP16 GEMM has k = 8192. The batch m grows from 1 to 2. What happens to its intensity?",
         "It almost doubles", ["It stays the same", "It halves", "It grows 8192 times"],
         "I = 2 m k / (2 (2 m + k)) is close to m while m is much smaller than k. Each weight byte now feeds two rows."),
        (3, "Ridge 156 FLOP/byte, FP16, a very wide layer. Which batch is the smallest that is compute bound?",
         "About 156", ["About 1", "About 78", "About 8192"],
         "For a very wide layer I tends to m in FP16, so the ridge is reached at m = 156. "
         "The answer 78 uses 4 bytes per value, the FP32 case."),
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
def test_roofline_is_continuous_at_the_ridge():
    for r, b in [(312.0, 2039.0), (19.5, 1555.0), (43.0, 204.0)]:
        i = ridge_point(r, b)
        assert abs(float(attainable_tflops(r, b, i)) - r) < 1e-9
        assert abs(float(attainable_tflops(r, b, i / 2)) - r / 2) < 1e-9
        assert float(attainable_tflops(r, b, 2 * i)) == r


@app.function
def test_gemm_intensity_counts_each_operand_once():
    # Independent count: one multiply and one add for each (row, column, inner) triple; bytes of the three arrays.
    m, k, e = 3, 5, 2
    flops = 2 * m * k * k
    nbytes = e * (np.zeros((m, k)).size + np.zeros((k, k)).size + np.zeros((m, k)).size)
    assert abs(float(gemm_intensity(m, k, e)) - flops / nbytes) < 1e-12
    # A large layer in FP16: the intensity approaches m.
    assert abs(float(gemm_intensity(4, 10**7, 2)) - 4.0) < 1e-4


@app.function
def test_overlap_lies_between_the_larger_term_and_the_sum():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        d, b, o, r, eta, l = rng.uniform(0.1, 100, 6)
        eta = min(eta / 100.0, 1.0)
        t = iron_law(d, b, o, r, eta, l)
        big = max(t["memory_ms"], t["compute_ms"])
        assert big + l <= t["overlap_ms"] + 1e-12 <= t["sequential_ms"] + 2e-12 <= 2 * big + l + 3e-12


@app.function
def test_ridge_batch_matches_a_search():
    for ridge, k, e in [(156.0, 8192, 2), (116.0, 4096, 2), (8.0, 8192, 4)]:
        ms = np.linspace(0.01, 5000, 2_000_001)
        found = ms[np.argmax(gemm_intensity(ms, k, e) >= ridge)]
        assert abs(found - ridge_batch(ridge, k, e)) < 0.01
    assert ridge_batch(5000.0, 1024, 2) == math.inf


@app.function
def test_measured_points_stay_under_the_measured_roofline():
    # Measured data: no GEMM may exceed the roofline built from the measured copy bandwidth and the measured peak.
    m = measured_roofline()
    for key, peak in (("gemm_fp16", m["peak_fp16_tflops"]), ("gemm_fp32", m["peak_fp32_tflops"])):
        for _, i, tflops in m[key]:
            assert tflops <= float(attainable_tflops(peak, m["copy_gb_s"], i)) * 1.01


@app.function
def test_quiz_answers():
    assert abs(10.0 / 2000.0 - 0.005) < 1e-15  # 10 MB over 2 GB/s in seconds
    assert abs(6.0 / 2.0 - 3.0) < 1e-15
    t = iron_law(1.0, 1.0, 3.0, 1.0, 1.0, 0.1)
    assert abs(t["overlap_ms"] - 3.1) < 1e-12 and abs(t["sequential_ms"] - 4.1) < 1e-12
    t2 = iron_law(10.0, 1.0, 1.0, 2.0, 1.0, 0.1)
    assert t2["overlap_ms"] == iron_law(10.0, 1.0, 1.0, 1.0, 1.0, 0.1)["overlap_ms"]
    assert abs(float(attainable_tflops(312.0, 2000.0, 10.0)) - 20.0) < 1e-12
    assert abs(ridge_point(312.0, 2000.0) - 156.0) < 1e-12
    assert abs(ridge_point(3.0, 1.6) / ridge_point(1.0, 1.0) - 1.875) < 1e-12
    assert 1.99 < float(gemm_intensity(2, 8192, 2) / gemm_intensity(1, 8192, 2)) < 2.0
    assert abs(ridge_batch(156.0, 10**9, 2) - 156.0) < 1e-3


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
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Iron Law and roofline: which wall stops a kernel

    A robot runs its policy network once in every control cycle. On the same GPU, one kernel reaches most of the peak.
    Another reaches 1 % of it. Two limits decide this: how fast the chip moves bytes, and how fast it computes.
    This notebook lets you move every number of both limits, next to measurements of a real GPU.

    | Where this idea lives in the repository | File |
    |---|---|
    | Measurements behind this notebook (roofline sweep) | [`integrations/mlsysbook/`](../../integrations/mlsysbook/README.md) |
    | Roofline of a vision encoder on H200 and Jetson | [`integrations/policy_api/edge/roofline.py`](../../integrations/policy_api/edge/roofline.py) |
    | Latency of INT8 policy engines | [`integrations/modelopt_inference/`](../../integrations/modelopt_inference/README.md) |

    Source of the formulas: *Machine Learning Systems* (V. Janapa Reddi), volume 1, chapter 1 "Iron Law of ML Systems"
    and chapter 11 "Performance Bounds". The book text is CC BY-NC-ND 4.0: this notebook copies none of it.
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
    ## 1. The Iron Law: three terms of time

    Why is a kernel slow? A kernel moves bytes and does arithmetic, and each takes time.
    Moving $D$ bytes at bandwidth $B$ needs at least $D/B$ (T1). Doing $O$ operations at peak $R$ needs at least $O/R$ (T2).
    Real code reaches only a share $\eta$ of the peak, and every launch adds a fixed overhead $L$.
    The book calls the sum $T = D/B + O/(R\eta) + L$ the Iron Law. Its units here: MB, GB/s, GFLOP, TFLOP/s and ms.
    The default values describe one forward pass of a 100-million-parameter FP16 policy at batch 1.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    law = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"T &= \frac{\note{dd}{\tangle{D}}}{\note{bb}{\tangle{B}}}"
                r" + \frac{\note{oo}{\tangle{O}}}{\note{rr}{\tangle{R}} \cdot \note{ee}{\tangle{eta}}} \\"
                r"&\quad + \note{ll}{\tangle{L}}"
                r"\end{aligned}"
            ),
            parameters={
                "D": {"value": 200.0, "min_value": 1, "max_value": 5000, "step": 1, "digits": 0, "color": DATA},
                "B": {"value": 2039.0, "min_value": 50, "max_value": 5000, "step": 1, "digits": 0, "color": MODEL},
                "O": {"value": 0.2, "min_value": 0.01, "max_value": 2000, "step": 0.01, "digits": 2, "color": DATA},
                "R": {"value": 312.0, "min_value": 1, "max_value": 1000, "step": 1, "digits": 0, "color": MODEL},
                "eta": {"value": 0.5, "min_value": 0.05, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "L": {"value": 0.015, "min_value": 0.0, "max_value": 1.0, "step": 0.005, "digits": 3, "color": MODEL},
            },
            notes={
                "dd": "MB moved",
                "bb": "GB/s of memory",
                "oo": "GFLOP of work",
                "rr": "peak TFLOP/s",
                "ee": "share of peak reached",
                "ll": "ms of fixed overhead",
            },
            theme="light",
        )
    )
    return (law,)


@app.cell(hide_code=True)
def _(ObservablePlot, law, mo):
    _v, _v0 = law.values, law.committed_values
    terms = iron_law(_v["D"], _v["B"], _v["O"], _v["R"], _v["eta"], _v["L"])
    _t0 = iron_law(_v0["D"], _v0["B"], _v0["O"], _v0["R"], _v0["eta"], _v0["L"])
    _rows = []
    for _bar, _parts in [("no overlap", [("memory D/B", terms["memory_ms"]), ("compute O/(R eta)", terms["compute_ms"]),
                                         ("overhead L", terms["latency_ms"])]),
                         ("full overlap", [("larger of the two", max(terms["memory_ms"], terms["compute_ms"])),
                                           ("overhead L", terms["latency_ms"])])]:
        _x = 0.0
        for _name, _w in _parts:
            _rows.append({"bar": _bar, "part": _name, "x1": _x, "x2": _x + _w})
            _x += _w
    _before = [{"bar": "full overlap", "x": _t0["overlap_ms"]}, {"bar": "no overlap", "x": _t0["sequential_ms"]}]
    law_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 90,
            x: { label: "time (ms)", grid: true },
            y: { label: null, domain: ["no overlap", "full overlap"] },
            color: { legend: true, domain: ["memory D/B", "compute O/(R eta)", "larger of the two", "overhead L"],
                     range: ["#147a68", "#6f5cbd", "#246bce", "#b45b1b"] },
            marks: [
                Plot.barX(rows, { y: "bar", x1: "x1", x2: "x2", fill: "part" }),
                Plot.tickX(before, { y: "bar", x: "x", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before},
        width=620,
        height=200,
    )
    _which = "memory" if terms["memory_ms"] >= terms["compute_ms"] else "compute"
    mo.vstack(
        [
            law,
            law_plot,
            mo.md(
                rf"""
                Memory term ${terms["memory_ms"]:.4f}$ ms, compute term ${terms["compute_ms"]:.4f}$ ms,
                overhead ${terms["latency_ms"]:.3f}$ ms. Without overlap $T = {terms["sequential_ms"]:.4f}$ ms.
                With full overlap $T = {terms["overlap_ms"]:.4f}$ ms: the {_which} term sets the time.
                The dashed ticks show both totals before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (terms,)


@app.cell(hide_code=True)
def _(law, mo, terms):
    _v = law.values
    _ratio = terms["memory_ms"] / terms["compute_ms"]
    mo.md(rf"""
    **Analogy.** A kitchen cooks only as fast as ingredients arrive from the store room.
    A faster stove does not help while the cook waits at the door.

    **Do.** Predict first, then drag to check:

    1. Double $R$. Does the overlapped time change?
    2. Raise $O$ until the compute term equals the memory term. How many GFLOP is that?
    3. Set $L$ to 0.5 ms. Which term now dominates a small kernel?

    **Observe.** The memory term is ${_ratio:.1f}$ times the compute term.
    The kernel does ${_v["O"] * 1000 / _v["D"]:.2f}$ FLOP for each byte it moves.
    At the default values the memory term wins: a batch-1 policy uses each weight it moves only once.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_law = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_law])
    return (check_law,)


@app.cell(hide_code=True)
def _(check_law, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_law.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The roofline: the lower ceiling wins

    Section 1 compares two times for one kernel. Can one picture show every kernel at once?
    Divide both terms by the work $O$. Then only the intensity $I = O/D$ (T3) separates one kernel from another.
    With full overlap, $T \ge \max(O/R,\, D/B)$, so the attainable rate is $O/T \le \min(R,\, B\,I)$.
    On a log-log plot this bound is a slope that meets a flat roof at the ridge point $R/B$.
    The points are GEMMs measured on one GPU. The left ones sit on the slope, the right ones under the roof.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    roof = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"P = \min\big(\note{rr}{\tangle{R}},\ \note{bb}{\tangle{B}} \cdot \note{ii}{\tangle{I}}\big)"
            ),
            parameters={
                "R": {"value": 312.0, "min_value": 5, "max_value": 1000, "step": 1, "digits": 0, "color": MODEL},
                "B": {"value": 2039.0, "min_value": 50, "max_value": 5000, "step": 1, "digits": 0, "color": MODEL},
                "I": {"value": 10.0, "min_value": 0.1, "max_value": 2000, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={"rr": "peak TFLOP/s", "bb": "GB/s of memory", "ii": "FLOP for each byte"},
            theme="light",
        )
    )
    return (roof,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, roof):
    _v, _v0 = roof.values, roof.committed_values
    meas = measured_roofline()
    _xs = np.geomspace(0.05, 3000, 160)
    _line = [{"i": float(x), "p": float(attainable_tflops(_v["R"], _v["B"], x))} for x in _xs]
    _old = [{"i": float(x), "p": float(attainable_tflops(_v0["R"], _v0["B"], x))} for x in _xs]
    _pts = [{"i": i, "p": p, "set": "measured FP16 GEMM"} for _, i, p in meas["gemm_fp16"]]
    _pts += [{"i": i, "p": p, "set": "measured FP32 GEMM"} for _, i, p in meas["gemm_fp32"]]
    p_now = float(attainable_tflops(_v["R"], _v["B"], _v["I"]))
    ridge = ridge_point(_v["R"], _v["B"])
    roof_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", tickFormat: "~g", label: "arithmetic intensity (FLOP/byte)", grid: true },
            y: { type: "log", tickFormat: "~g", label: "TFLOP/s", grid: true, domain: [0.05, 1200] },
            color: { legend: true, domain: ["measured FP16 GEMM", "measured FP32 GEMM"],
                     range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.line(old, { x: "i", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(line, { x: "i", y: "p", stroke: "#6f5cbd", strokeWidth: 2.5 }),
                Plot.dot(pts, { x: "i", y: "p", fill: "set", r: 4 }),
                Plot.dot(now, { x: "i", y: "p", stroke: "#246bce", strokeWidth: 3, r: 7 }),
                Plot.ruleX([ridge], { stroke: "#6f5cbd", strokeDasharray: "2,3" }),
            ],
        })
        """,
        variables={"line": _line, "old": _old, "pts": _pts, "now": [{"i": _v["I"], "p": p_now}], "ridge": ridge},
        width=620,
        height=340,
    )
    mo.vstack(
        [
            roof,
            roof_plot,
            mo.md(
                rf"""
                At $I = {_v["I"]:.1f}$ the bound is $P = {p_now:.2f}$ TFLOP/s (blue ring). The ridge lies at
                $R/B = {ridge:.1f}$ FLOP/byte (dotted). The measured {meas["gpu"]} copies at
                ${meas["copy_gb_s"]:.0f}$ GB/s and peaks at ${meas["peak_fp16_tflops"]:.1f}$ TFLOP/s in FP16.
                Gray dashes: the roofline before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return p_now, ridge


@app.cell(hide_code=True)
def _(mo, p_now, ridge, roof):
    _v = roof.values
    _meas = measured_roofline()
    _sheet = datasheet_a100()
    _mr = ridge_point(_meas["peak_fp16_tflops"], _meas["copy_gb_s"])
    _sr = ridge_point(_sheet["fp16_tflops"], _sheet["bandwidth_gb_s"])
    _reg = "memory" if _v["I"] < ridge else "compute"
    mo.md(rf"""
    **Analogy.** A water pipe and a pump in series: flow is set by the narrower one.
    Intensity decides which one is narrower for your kernel.

    **Do.** Predict first, then drag to check:

    1. Set $R$ and $B$ to the measured values in the caption. Do the green points touch the line?
    2. Triple $R$ and raise $B$ by 1.6 times. Where does the ridge move?
    3. Put $I$ at 1, the intensity of a batch-1 FP16 GEMV. What share of $R$ is left?

    **Observe.** This point is {_reg} bound and reaches ${100 * p_now / _v["R"]:.1f}$ % of $R$.
    The measured ridge is ${_mr:.0f}$ FLOP/byte. For comparison, the A100 80 GB datasheet in MLSys·im gives ${_sr:.0f}$.
    Every GPU has its own ridge: a newer chip raises the peak faster than the bandwidth.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_roof = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_roof])
    return (check_roof,)


@app.cell(hide_code=True)
def _(check_roof, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_roof.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Batch moves a GEMM to the right

    The roofline says where a kernel sits. Can you move it? A linear layer is a GEMM: $C = A\,W$, with $A$ of
    $m \times k$ (a batch of $m$ inputs) and $W$ of $k \times k$. It does $2mk^2$ FLOP (T2) and moves
    $e\,(2mk + k^2)$ bytes for $e$ bytes per value (T1). The ratio is its intensity (T3).
    The weights dominate the bytes while $m \ll k$, so each extra row of the batch adds work almost for free.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    gemm = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"I = \frac{2\,\note{mm}{\tangle{m}}\,\note{kk}{\tangle{k}}^2}"
                r"{\note{ee}{\tangle{e}} \cdot (2\,\tangle{m}\,\tangle{k} + \tangle{k}^2)}"
            ),
            parameters={
                "m": {"value": 16.0, "min_value": 1, "max_value": 8192, "step": 1, "digits": 0, "color": DATA},
                "k": {"value": 8192.0, "min_value": 64, "max_value": 16384, "step": 64, "digits": 0, "color": MODEL},
                "e": {"value": 2.0, "min_value": 1, "max_value": 4, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"mm": "batch: rows of inputs", "kk": "layer width", "ee": "bytes per value"},
            theme="light",
        )
    )
    return (gemm,)


@app.cell(hide_code=True)
def _(ObservablePlot, gemm, mo):
    _v, _v0 = gemm.values, gemm.committed_values
    _meas = measured_roofline()
    peak16, bw = _meas["peak_fp16_tflops"], _meas["copy_gb_s"]
    i_now = float(gemm_intensity(_v["m"], _v["k"], _v["e"]))
    p_gemm = float(attainable_tflops(peak16, bw, i_now))
    _ms = np.geomspace(1, 8192, 120)
    _model = [{"m": float(x), "p": float(attainable_tflops(peak16, bw, gemm_intensity(x, _v["k"], _v["e"])))} for x in _ms]
    _old = [{"m": float(x), "p": float(attainable_tflops(peak16, bw, gemm_intensity(x, _v0["k"], _v0["e"])))} for x in _ms]
    _pts = [{"m": m, "p": p} for m, _, p in _meas["gemm_fp16"]]
    m_star = ridge_batch(ridge_point(peak16, bw), _v["k"], _v["e"])
    gemm_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", tickFormat: "~g", label: "batch m", grid: true },
            y: { type: "log", tickFormat: "~g", label: "TFLOP/s", grid: true, domain: [0.2, 400] },
            marks: [
                Plot.line(old, { x: "m", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(model, { x: "m", y: "p", stroke: "#6f5cbd", strokeWidth: 2.5 }),
                Plot.dot(pts, { x: "m", y: "p", fill: "#147a68", r: 4 }),
                Plot.dot(now, { x: "m", y: "p", stroke: "#246bce", strokeWidth: 3, r: 7 }),
            ],
        })
        """,
        variables={"model": _model, "old": _old, "pts": _pts, "now": [{"m": _v["m"], "p": p_gemm}]},
        width=620,
        height=320,
    )
    _ms_txt = "never, for this width" if math.isinf(m_star) else f"at $m = {m_star:.0f}$"
    mo.vstack(
        [
            gemm,
            gemm_plot,
            mo.md(
                rf"""
                $I = {i_now:.2f}$ FLOP/byte, so the measured roofline allows $P = {p_gemm:.1f}$ TFLOP/s (blue ring).
                Purple: that roofline for every batch at this width and value size. Teal: measured FP16 GEMMs with
                $k = 8192$. The kernel crosses the measured ridge {_ms_txt}.
                """
            ),
        ],
        gap=0.6,
    )
    return i_now, m_star


@app.cell(hide_code=True)
def _(gemm, i_now, m_star, mo):
    _v = gemm.values
    _m1 = float(gemm_intensity(1, _v["k"], _v["e"]))
    _star = "no batch" if math.isinf(m_star) else f"a batch of {m_star:.0f}"
    mo.md(rf"""
    **Analogy.** One trip to the store room can bring flour for one cake or for a hundred.
    The trip costs the same, so the bigger order uses the trip better.

    **Do.** Predict first, then drag to check:

    1. Drag $m$ from 1 to 2. By how much does $I$ grow?
    2. Set $e$ to 4 (FP32). Which batch reaches the ridge now?
    3. Drag $k$ down to 256. Can any batch still reach the ridge?

    **Observe.** At batch 1 this layer has $I = {_m1:.2f}$; now it has $I = {i_now:.1f}$.
    It needs {_star} to leave the memory slope.
    A robot that serves one observation per cycle stays at batch 1, so its policy is memory bound.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gemm = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_gemm])
    return (check_gemm,)


@app.cell(hide_code=True)
def _(check_gemm, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_gemm.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: from the Iron Law to the roofline": mo.md(r"""
            Why divide by $O$? A rate compares kernels of any size. Start from the overlapped Iron Law without $L$:
            $T \ge \max(D/B,\ O/R)$ (T1, T2). Divide $O$ by both sides:

            $$\frac{O}{T} \le \frac{O}{\max(D/B,\ O/R)} = \min\!\left(\frac{O B}{D},\ R\right) = \min(B\,I,\ R).$$

            Why does the ridge sit at $R/B$? The two ceilings are equal where $B\,I = R$.
            The test `test_roofline_is_continuous_at_the_ridge` checks the meeting point for three devices.
            """),
            "Derivation: the intensity of a GEMM": mo.md(r"""
            Why count each operand once? The bound uses the least traffic a kernel can have.
            The product $C = A W$ has $m k$ entries. Each entry needs $k$ multiply-adds, so the GEMM does $2 m k^2$ FLOP. The kernel reads $A$ ($m k$ values) and $W$ ($k^2$ values) and writes $C$ ($m k$).
            So $I = 2 m k^2 / \big(e\,(2 m k + k^2)\big)$.
            For $k \gg m$ the denominator is close to $e k^2$, so $I \approx 2m/e$: $m$ in FP16, $m/2$ in FP32.
            Setting $I = R/B$ and solving for $m$ gives the ridge batch $m^* = r e k / (2k - 2 r e)$ for ridge $r$.
            The tests `test_gemm_intensity_counts_each_operand_once` and `test_ridge_batch_matches_a_search` check both.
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

            **Teach back.** A policy runs at batch 1 on a GPU with ridge 150 FLOP/byte. A colleague proposes a GPU
            with twice the TFLOP/s and the same bandwidth. Will the policy run faster? Answer aloud first.
            """),
            mo.accordion({"Answer": mo.md(
                r"Almost not. At batch 1 the GEMV has $I \approx 1$ FLOP/byte, far below the ridge. "
                r"Time is $D/B$: only more bandwidth, fewer bytes (quantization) or a larger batch help."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the first derivation.
            Then read chapter 11 of volume 1, section "Performance Bounds", in the book's source on GitHub.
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
