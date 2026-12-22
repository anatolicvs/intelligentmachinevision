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
def quantize(x, size, bins=1000):
    """Pixel coordinate to location token index: floor(x / (size / bins)), clamped to 0 ... bins - 1.

    Mirrors transformers 5.25.1, models/florence2/processing_florence2.py, Florence2PostProcessor.quantize
    (lines 283 to 316) with quantize_bins = (1000, 1000) (line 281).
    """
    per_bin = size / bins
    return np.clip(np.floor(np.asarray(x, dtype=float) / per_bin), 0, bins - 1).astype(int)


@app.function
def dequantize(q, size, bins=1000):
    """Token index back to a whole pixel: the bin centre (q + 0.5) size / bins, cut to an integer.

    Mirrors processing_florence2.py, Florence2PostProcessor.dequantize (lines 318 to 352): `.int()` on a positive
    number cuts the fraction, like floor.
    """
    per_bin = size / bins
    return np.floor((np.asarray(q, dtype=float) + 0.5) * per_bin).astype(int)


@app.function
def round_trip(x, size, bins=1000):
    """The pixel coordinate that comes back after the box went through the tokens."""
    return dequantize(quantize(x, size, bins), size, bins)


@app.function
def error_bounds(size, bins=1000):
    """Bounds of round_trip(x) - x for 0 <= x < size: (-(b/2) - 1, b/2] with the bin width b = size / bins."""
    b = size / bins
    return -(b / 2.0) - 1.0, b / 2.0


@app.function
def box_iou(a, b):
    """IoU of two boxes (x0, y0, x1, y1). Mirrors real2sim2real/plugins/segment_florence_sam2.py, lines 28 to 32."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


@app.function
def box_iou_many(a, b):
    """box_iou for arrays of boxes, shape (n, 4) each."""
    x0, y0 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    x1, y1 = np.minimum(a[:, 2], b[:, 2]), np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return np.where(area > 0, inter / np.where(area > 0, area, 1.0), 0.0)


@app.function
def iou_after_tokens(side, W, H, n=400, seed=0):
    """IoU of n square boxes of the given side (px) with their copies after the token round trip.

    The boxes sit at seeded uniform positions inside a W x H photo. A model that always picks the right bin
    keeps only this loss: the price of the format alone. Returns the IoU values.
    """
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, W - side - 1e-9, n)
    y0 = rng.uniform(0.0, H - side - 1e-9, n)
    true = np.stack([x0, y0, x0 + side, y0 + side], axis=1)
    back = np.stack([round_trip(true[:, 0], W), round_trip(true[:, 1], H),
                     round_trip(true[:, 2], W), round_trip(true[:, 3], H)], axis=1).astype(float)
    return box_iou_many(true, back)


@app.function
def worst_iou(side, W, H):
    """Lowest IoU of a side x side box against its copy with each edge moved to an end of its error interval.

    The 16 corner cases of (dx0, dy0, dx1, dy1); the lower end (-(b/2) - 1) is the limit of the interval.
    """
    lo_x, hi_x = error_bounds(W)
    lo_y, hi_y = error_bounds(H)
    true = (0.0, 0.0, side, side)
    worst = 1.0
    for dx0 in (lo_x, hi_x):
        for dy0 in (lo_y, hi_y):
            for dx1 in (lo_x, hi_x):
                for dy1 in (lo_y, hi_y):
                    worst = min(worst, box_iou(true, (dx0, dy0, side + dx1, side + dy1)))
    return worst


@app.function
def grounding_text(label, box, W, H):
    """The text that Florence-2 writes for one phrase and one box: the phrase, then four location tokens."""
    qs = [int(quantize(box[0], W)), int(quantize(box[1], H)), int(quantize(box[2], W)), int(quantize(box[3], H))]
    return label + "".join(f"<loc_{q}>" for q in qs), qs


@app.function
def measured():
    """Measured numbers of the benchmark used in this notebook. Each value names its results file and key."""
    return {
        "photos": 25,  # results/public_scan_kitchen.json stages["capture.images"].result.frames
        "width": 779,  # stages["capture.images"].result.width
        "height": 520,  # stages["capture.images"].result.height
        "registered": 24,  # stages["poses.colmap"].result.registered
        "segment_frames": 24,  # stages["segment.florence_sam2"].result.frames
        "found_table": 24,  # stages["segment.florence_sam2"].result.found_per_label["wooden table"]
        "found_bulldozer": 24,  # stages["segment.florence_sam2"].result.found_per_label["yellow lego bulldozer"]
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    m = measured()
    lo, hi = error_bounds(m["width"])
    return [
        ("How does Florence-2 write a box?",
         "As four location tokens after the phrase: <loc_x0><loc_y0><loc_x1><loc_y1>, top-left and bottom-right corner."),
        ("How does a pixel coordinate become a location token?",
         "q = floor(x / (W / 1000)), clamped to 0 ... 999. Each image side has 1000 bins."),
        ("Which pixel comes back from token q?",
         "The bin centre (q + 0.5) W / 1000, cut to a whole pixel by .int()."),
        ("How large is the error of one box edge in the kitchen photo?",
         f"Between {lo:.2f} and +{hi:.2f} px for a width of {m['width']} px: half a bin plus the cut to a whole pixel."),
        ("Why does the format hurt small boxes more?",
         "The edge error is fixed in pixels. Divided by a small side it is a large share, so IoU falls."),
        ("How does segment.florence_sam2 call Florence-2?",
         "One label per call with the task <CAPTION_TO_PHRASE_GROUNDING>, 3 beams, at most 128 new tokens; it keeps the first box."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Positions are 1000 tokens",
         "Florence-2 writes every answer as tokens of one vocabulary. The tokens `<loc_0>` to `<loc_999>` stand for positions."),
        ("T2", "Floor rounds down",
         "floor(x) is the largest whole number that is not above x."),
        ("T3", "IoU: overlap over union",
         "The IoU of two boxes is the area of their intersection divided by the area of their union."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("Q", "Pixel to bin by floor", ["T1", "T2"]),
        ("D", "Bin centre, cut to pixel", ["Q"]),
        ("E", "Edge error: half bin plus one", ["D"]),
        ("I", "Small boxes lose more IoU", ["E", "T3"]),
        ("G", "One box per label for SAM", ["I"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two 10 x 10 boxes overlap in a 5 x 10 strip. What is their IoU?",
         "0.33", ["0.50", "0.25", "0.67"],
         "Intersection 50, union 100 + 100 - 50 = 150, so IoU = 50 / 150 = 0.33. The answer 0.50 divides by one box. "
         "If this was new, read [Segmentation masks](06_segmentation_masks.py), section 1."),
        ("footing", "A range of 1000 px is cut into 1000 equal bins, numbered from 0. Which bin holds x = 437.6?",
         "Bin 437", ["Bin 438", "Bin 436"],
         "The bin index is floor(437.6 / 1) = 437: bins count from 0 and floor never rounds up. "
         "If this was new, read [Action tokenization](../learning/02_action_tokenization.py), section 1."),
        (1, "The kitchen photo is 779 px wide. How wide is one location bin?",
         "0.779 px", ["1 px", "1.284 px"],
         "W / 1000 = 0.779 px. The bins split the photo width, not a fixed pixel grid. "
         "The answer 1.284 px is 1000 / 779, the inverse."),
        (1, "A photo is 4032 px wide. How far can a box edge move from the tokens and the cut?",
         "3.02 px", ["2.02 px", "4.03 px", "0.50 px"],
         "Half a bin is 2.016 px; the cut to a whole pixel adds just under 1 px more. "
         "The answer 2.02 px forgets the cut; 4.03 px is a whole bin."),
        (2, "One box is 300 px wide, another 10 px wide. Which loses more IoU to the tokens?",
         "The 10 px box", ["The 300 px box", "Both lose the same"],
         "The edge error is the same in pixels for both boxes. Measured against 10 px it is a large share."),
        (2, "Florence-2 writes three boxes for one label in a frame. Which box does the plugin keep?",
         "The first box of the list", ["The largest box", "The box with the best score", "All three boxes"],
         "segment_florence_sam2.py, line 69, takes boxes[0]: the plugin keeps one instance per label (lines 9 and 10)."),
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
def test_round_trip_error_stays_in_the_bounds():
    # A grid of 2,000,000 coordinates over the whole width for three photo widths: the error never leaves
    # (-(b/2) - 1, b/2], and both ends are nearly reached. The lower end needs a bin centre whose fraction is
    # close to 1; for these widths the largest fraction lies within 0.05 px of 1.
    for W in (779, 1920, 4032):
        x = np.linspace(0.0, W, 2_000_000, endpoint=False)
        e = round_trip(x, W) - x
        lo, hi = error_bounds(W)
        assert e.min() > lo - 1e-9 and e.max() <= hi + 1e-9
        assert e.min() < lo + 0.05 and e.max() > hi - 0.01


@app.function
def test_tokens_match_a_brute_force_search():
    # Independent route: the bin of x is the one whose interval [q b, (q + 1) b) holds x. Search all 1000 bins.
    rng = np.random.default_rng(1)
    for W in (779, 520, 4032):
        b = W / 1000
        edges = np.arange(1001) * b
        for x in rng.uniform(0.0, W, 300):
            q = int(np.searchsorted(edges, x, side="right") - 1)
            assert q == int(quantize(x, W))
            assert int(dequantize(q, W)) == int(math.floor((q + 0.5) * b))


@app.function
def test_iou_is_right_for_hand_boxes():
    # Hand values: identical boxes 1; disjoint boxes 0; a 10 x 10 box against its half 0.5; the footing strip 1/3.
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(box_iou((0, 0, 10, 10), (0, 0, 5, 10)) - 0.5) < 1e-12
    assert abs(box_iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1.0 / 3.0) < 1e-12
    a = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float)
    b = np.array([[0, 0, 5, 10], [5, 0, 15, 10]], float)
    assert np.allclose(box_iou_many(a, b), [0.5, 1.0 / 3.0])


@app.function
def test_worst_case_bounds_a_random_search():
    # 200,000 seeded error vectors drawn inside the error intervals never give an IoU below the corner minimum.
    # Seeded data: the test is deterministic.
    rng = np.random.default_rng(2)
    for side, W, H in ((12.0, 779, 520), (40.0, 4032, 3024)):
        lo_x, hi_x = error_bounds(W)
        lo_y, hi_y = error_bounds(H)
        n = 100_000
        d = np.stack([rng.uniform(lo_x, hi_x, n), rng.uniform(lo_y, hi_y, n),
                      rng.uniform(lo_x, hi_x, n), rng.uniform(lo_y, hi_y, n)], axis=1)
        true = np.tile([0.0, 0.0, side, side], (n, 1))
        iou = box_iou_many(true, true + d)
        assert iou.min() >= worst_iou(side, W, H) - 1e-12


@app.function
def test_mean_iou_rises_with_the_box_side():
    # A larger box loses a smaller share: the mean IoU over seeded positions grows with the side.
    sides = [8.0, 20.0, 60.0, 200.0]
    means = [float(np.mean(iou_after_tokens(s, 779, 520, n=2000, seed=3))) for s in sides]
    assert all(a < b for a, b in zip(means, means[1:]))
    assert means[-1] > 0.98


@app.function
def test_measured_numbers_agree():
    m = measured()
    # The segment stage runs on the registered photos only; each label was found in every one of them.
    assert m["segment_frames"] == m["registered"] <= m["photos"]
    assert m["found_table"] == m["found_bulldozer"] == m["segment_frames"]


@app.function
def test_quiz_answers():
    assert abs(box_iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1.0 / 3.0) < 1e-12
    assert int(quantize(437.6, 1000)) == 437
    assert abs(measured()["width"] / 1000 - 0.779) < 1e-12 and round(1000 / 779, 3) == 1.284
    lo, hi = error_bounds(4032)
    assert round(-lo, 2) == 3.02 and round(hi, 2) == 2.02
    assert float(np.mean(iou_after_tokens(10.0, 779, 520))) < float(np.mean(iou_after_tokens(300.0, 779, 520)))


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    mo.md(rf"""
    # Florence-2 phrase grounding: a box written as words

    The segment stage starts from words such as "wooden table" and "yellow lego bulldozer".
    It needs a box around each object in each photo, so that SAM 2.1 can cut out the mask.
    Florence-2 reads a photo and a phrase and writes its answer as text. The box is part of that text.
    On the kitchen photos it found both labels in {_m["found_table"]} of {_m["segment_frames"]} frames.

    | Where this idea lives in the repository | File |
    |---|---|
    | `segment.florence_sam2`: one label at a time, the first box | [`real2sim2real/plugins/segment_florence_sam2.py`](../../real2sim2real/plugins/segment_florence_sam2.py) |
    | Plugin entry, environment and licenses | [`real2sim2real/plugins.yaml`](../../real2sim2real/plugins.yaml) |
    | Kitchen result | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json) |

    Sources outside the repository: the Florence-2 paper (Xiao et al., arXiv 2311.06242, Section 3 "Model", task formulation).
    The processor code of transformers 5.25.1 (`models/florence2/processing_florence2.py`).
    The model `florence-community/Florence-2-large` at revision 4271c66 (MIT), pinned in the plugin, line 23.
    The next notebook, [SAM 2.1 masks](24_sam2_masks.py), turns the box into a mask.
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
    ## 1. A coordinate becomes a word: 1000 bins for each side

    A language model writes one token after another from a fixed vocabulary. It cannot write the real number 437.6.
    Florence-2 solves this with extra tokens (T1). The paper adds location tokens that stand for quantized coordinates,
    with 1000 bins (Section 3). A box is four of them: the top-left and the bottom-right corner, $(x_0, y_0, x_1, y_1)$.

    How does a pixel become a token? Cut the photo width $W$ into 1000 equal bins of width $b = W / 1000$.
    The token index is the bin that holds $x$ (T2): $q = \lfloor x / b \rfloor$.
    The way back takes the bin centre and cuts it to a whole pixel: $\hat x = \lfloor (q + 0.5)\,b \rfloor$.
    The library transformers 5.25.1 does exactly this (`processing_florence2.py`, lines 281 to 352).
    The bins split the photo itself, so the box comes back in photo pixels.
    The model sees a 768 x 768 copy (`preprocessor_config.json` of the model). The tokens do not depend on that size.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    bins = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x &= \note{xx}{\tangle{x}}\ \text{px},\quad W = \note{WW}{\tangle{W}}\ \text{px} \\[8pt]"
                r"q &= \Big\lfloor \frac{x}{W / 1000} \Big\rfloor \\[8pt]"
                r"\hat x &= \Big\lfloor (q + 0.5) \cdot \frac{W}{1000} \Big\rfloor"
                r"\end{aligned}"
            ),
            parameters={
                "x": {"value": 437.6, "min_value": 0.0, "max_value": 778.9, "step": 0.1, "digits": 1, "color": STATE},
                "W": {"value": 779, "min_value": 779, "max_value": 4032, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"xx": "box edge in the photo", "WW": "photo width"},
            theme="light",
        )
    )
    return (bins,)


@app.cell(hide_code=True)
def _(ObservablePlot, bins, mo):
    _x, _W = bins.values["x"], int(bins.values["W"])
    q_now = int(quantize(_x, _W))
    back_now = int(dequantize(q_now, _W))
    _b = _W / 1000
    _lo, _hi = error_bounds(_W)
    _xs = np.linspace(max(0.0, _x - 4 * _b - 2), min(_W - 1e-6, _x + 4 * _b + 2), 801)
    _rows = [{"x": float(a), "e": float(e)} for a, e in zip(_xs, round_trip(_xs, _W) - _xs)]
    bin_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "true box edge x (px)" },
            y: { grid: true, label: "error after the tokens (px)" },
            marks: [
                Plot.ruleY([lo, hi], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
                Plot.ruleY([0]),
                Plot.dot(rows, { x: "x", y: "e", fill: "#246bce", r: 1.2 }),
                Plot.dot([now], { x: "x", y: "e", fill: "#222222", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "lo": _lo, "hi": _hi, "now": {"x": _x, "e": back_now - _x}},
        width=620,
        height=260,
    )
    mo.vstack(
        [
            bins,
            bin_plot,
            mo.md(
                rf"""
                $x = {_x:.1f}$ px falls into bin {q_now}: the model writes `<loc_{q_now}>`.
                The way back gives $\hat x = {back_now}$ px, an error of {back_now - _x:+.2f} px.
                The bin is {_b:.3f} px wide. The dashed lines are the bounds {_lo:.2f} and {_hi:+.2f} px.
                """
            ),
        ],
        gap=0.6,
    )
    return (q_now,)


@app.cell(hide_code=True)
def _(bins, mo, q_now):
    _W = int(bins.values["W"])
    _lo, _hi = error_bounds(_W)
    mo.md(rf"""
    **Analogy.** A ruler with fine marks: you read the mark below the edge and report the middle of the gap.

    **Do.** Predict first, then drag to check:

    1. Drag $x$ by a few tenths of a pixel. When does the token change?
    2. Set $W$ to 4032. How wide is a bin now, and how large is the worst error?
    3. At $W = 779$, which part of the error is larger: the half bin or the cut?

    **Observe.** The token now is `<loc_{q_now}>`. With $W = {_W}$ px the error of one edge lies in
    ({_lo:.2f}, {_hi:+.2f}] px. For a small photo the cut to a whole pixel dominates.
    For a large photo the half bin dominates.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bins = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_bins])
    return (check_bins,)


@app.cell(hide_code=True)
def _(check_bins, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_bins.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _text, _qs = grounding_text("wooden table", (12.4, 251.0, 771.3, 515.2), measured()["width"], measured()["height"])
    mo.md(rf"""
    ## 2. One phrase in, one box out, and what the bins cost

    The plugin needs one box for each label in each photo. It asks Florence-2 one label at a time
    ([`segment_florence_sam2.py`](../../real2sim2real/plugins/segment_florence_sam2.py), lines 60 to 69).
    The prompt is the task token `<CAPTION_TO_PHRASE_GROUNDING>` plus the label.
    The processor turns it into "Locate the phrases in the caption: wooden table" (`processing_florence2.py`, line 86).
    An answer has this form, here for an example box: `{_text}`.
    These are bins {_qs} of a {measured()["width"]} x {measured()["height"]} photo.
    The parser reads the phrase and each group of four tokens (lines 423 to 462).
    The plugin decodes with 3 beams and at most 128 new tokens (line 63). It keeps the first box (line 69).

    What do the bins cost? Take a model that always picks the right bin. Each edge still moves by the error of section 1.
    The IoU (T3) of the true box and the box after the tokens measures the loss.
    The widget places 400 square boxes at seeded positions in a photo with the kitchen aspect.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    cost = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{box side } L &= \note{LL}{\tangle{L}}\ \text{px},\quad W = \note{WW}{\tangle{W}}\ \text{px} \\[8pt]"
                r"\operatorname{IoU} &= \frac{\lvert B \cap \hat B \rvert}{\lvert B \cup \hat B \rvert}"
                r"\end{aligned}"
            ),
            parameters={
                "L": {"value": 20.0, "min_value": 4.0, "max_value": 300.0, "step": 1.0, "digits": 0, "color": DATA},
                "W": {"value": 779, "min_value": 779, "max_value": 4032, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"LL": "side of the object box", "WW": "photo width"},
            theme="light",
        )
    )
    return (cost,)


@app.cell(hide_code=True)
def _(ObservablePlot, cost, mo):
    _L, _W = cost.values["L"], int(cost.values["W"])
    _H = int(round(_W * 520 / 779))
    _sides = np.unique(np.round(np.geomspace(4.0, 300.0, 36)))
    _rows = []
    for _s in _sides:
        _rows.append({"L": float(_s), "iou": float(np.mean(iou_after_tokens(_s, _W, _H, n=200, seed=1))), "kind": "mean"})
        _rows.append({"L": float(_s), "iou": worst_iou(_s, _W, _H), "kind": "worst case"})
    _vals = iou_after_tokens(_L, _W, _H, n=400, seed=1)
    iou_now = {"mean": float(np.mean(_vals)), "low": float(np.min(_vals)), "worst": worst_iou(_L, _W, _H)}
    cost_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["mean", "worst case"], range: ["#246bce", "#b45b1b"] },
            x: { type: "log", label: "side of the object box L (px)" },
            y: { domain: [0, 1], grid: true, label: "IoU with the box after the tokens" },
            marks: [
                Plot.line(rows, { x: "L", y: "iou", stroke: "kind", strokeWidth: 2 }),
                Plot.dot([now], { x: "L", y: "iou", fill: "#222222", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": {"L": _L, "iou": iou_now["mean"]}},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            cost,
            cost_plot,
            mo.md(
                rf"""
                At $L = {_L:.0f}$ px and $W = {_W}$ px: mean IoU {iou_now["mean"]:.3f} over 400 positions, lowest {iou_now["low"]:.3f}.
                The worst case of the error bounds gives {iou_now["worst"]:.3f}.
                Blue: mean over seeded positions. Orange: worst case. Black: the current box side.
                """
            ),
        ],
        gap=0.6,
    )
    return (iou_now,)


@app.cell(hide_code=True)
def _(cost, iou_now, mo):
    mo.md(rf"""
    **Analogy.** A one-centimetre error hardly matters on a door, but it ruins a stamp.

    **Do.** Predict first, then drag to check:

    1. Drag $L$ from 300 down to 4 px. Where does the mean IoU fall below 0.9?
    2. Keep $L = 20$ and raise $W$ to 4032. Does a larger photo help or hurt?
    3. Compare the mean and the worst case. Which one should a test of a detector use?

    **Observe.** A {cost.values["L"]:.0f} px box keeps a mean IoU of {iou_now["mean"]:.3f} after the tokens alone.
    The format costs little for a table that fills the photo. It matters for a small object seen from far away.
    Notebook [24](24_sam2_masks.py) shows what SAM 2.1 does with the box.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cost = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_cost])
    return (check_cost,)


@app.cell(hide_code=True)
def _(check_cost, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_cost.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the bounds of the edge error": mo.md(r"""
            Why bounds? They say how far a box can move before the model makes any mistake.
            Bin $q$ holds every $x$ with $q\,b \le x < (q + 1)\,b$ (T2).
            The bin centre $(q + 0.5)\,b$ lies at most $b/2$ above $x$ and less than $b/2$ below it.
            So $(q + 0.5)\,b - x \in (-b/2,\ b/2]$.
            The cut to a whole pixel then subtracts a number in $[0, 1)$.
            So $\hat x - x \in (-b/2 - 1,\ b/2]$.
            The test `test_round_trip_error_stays_in_the_bounds` checks this on 2,000,000 coordinates for three widths.
            """),
            "Derivation: why small boxes lose more": mo.md(r"""
            Why does the side matter? The edge errors do not depend on the box, only on the photo width.
            Shift a box of side $L$ by $\delta$ along $x$: the overlap is $(L - \delta)\,L$ and the union is $(L + \delta)\,L$.
            So $\operatorname{IoU} = (L - \delta)/(L + \delta)$, close to $1 - 2\delta/L$ for small $\delta$.
            The loss grows as $\delta / L$: the same pixels weigh more on a small box.
            The test `test_worst_case_bounds_a_random_search` checks the worst case against 200,000 seeded error vectors.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 3. Teach back

            **Teach back.** A colleague says: "Florence-2 boxes are exact to the pixel on our 779 px photos."
            What do you answer, and which numbers back you up?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"A model that always picks the right bin still moves each edge by up to {-error_bounds(779)[0]:.2f} px. "
                rf"That is half a bin of {779 / 1000:.3f} px plus the cut to a whole pixel. "
                rf"A 20 px box then keeps a mean IoU of {float(np.mean(iou_after_tokens(20.0, 779, 520))):.3f}."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation of the bounds.
            Then read [Action tokenization](../learning/02_action_tokenization.py), section 1.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 4. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
