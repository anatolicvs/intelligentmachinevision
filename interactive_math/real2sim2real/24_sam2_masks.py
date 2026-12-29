# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "wigglystuff==0.6.2",
#     "numpy",
#     "scipy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math

    import numpy as np
    from scipy import ndimage


@app.function
def sigmoid(l):
    """Probability of a logit: 1 / (1 + e^-l)."""
    return 1.0 / (1.0 + np.exp(-np.asarray(l, dtype=float)))


@app.function
def upsample_bilinear(grid, factor):
    """Bilinear upsampling with align_corners=False, as torch F.interpolate in the SAM 2 post-processing.

    Output pixel i reads the input at x = (i + 0.5) / factor - 0.5, clamped to the border.
    transformers 5.25.1, models/sam2/image_processing_sam2.py, lines 645 to 649.
    """
    def axis_weights(n_in, n_out):
        x = np.clip((np.arange(n_out) + 0.5) / factor - 0.5, 0.0, n_in - 1)
        i0 = np.floor(x).astype(int)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, x - i0

    g = np.asarray(grid, dtype=float)
    r0, r1, wr = axis_weights(g.shape[0], g.shape[0] * factor)
    c0, c1, wc = axis_weights(g.shape[1], g.shape[1] * factor)
    rows = g[r0] * (1.0 - wr)[:, None] + g[r1] * wr[:, None]
    return rows[:, c0] * (1.0 - wc)[None, :] + rows[:, c1] * wc[None, :]


@app.function
def disc_logits(a, n=16, radius=5.0):
    """Low-resolution logits of a disc object: l = a (R - r) at the centres of n x n cells, disc in the middle."""
    c = (np.arange(n) + 0.5)
    yy, xx = np.meshgrid(c, c, indexing="ij")
    r = np.hypot(xx - n / 2.0, yy - n / 2.0)
    return a * (radius - r)


@app.function
def mask_from_logits(a, tau, n=16, radius=5.0, factor=4):
    """Upsample the disc logits by `factor`, then keep pixels with logit > tau (the plugin uses tau = 0).

    Returns the upsampled logits, the mask, its area in cells and the closed-form area pi (R - tau/a)^2.
    """
    up = upsample_bilinear(disc_logits(a, n, radius), factor)
    mask = up > tau
    edge = max(0.0, radius - tau / a)
    return {"logits": up, "mask": mask, "area": float(mask.sum()) / factor**2,
            "area_closed": math.pi * edge**2, "edge": edge, "true_area": math.pi * radius**2}


@app.function
def mask_box(m):
    """Bounding box (x0, y0, x1, y1) of a boolean mask. Mirrors `_mask_box` of segment_florence_sam2.py."""
    ys, xs = np.nonzero(m)
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] if len(xs) else [0, 0, 0, 0]


@app.function
def box_iou(a, b):
    """IoU of two boxes (x0, y0, x1, y1). Mirrors `_box_iou` of segment_florence_sam2.py."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


@app.function
def toy_parts():
    """A toy bulldozer in a 200 x 140 px frame: blade, body and cab as half-open rectangles (x0, y0, x1, y1)."""
    return {"blade": (20, 60, 45, 110), "body": (45, 55, 150, 110), "cab": (95, 20, 140, 55)}


@app.function
def toy_candidates():
    """The three nested candidate masks of one box prompt (SAM paper, Section 3: whole, part, subpart)."""
    parts = toy_parts()
    names = {"whole toy": ["blade", "body", "cab"], "body and cab": ["body", "cab"], "cab only": ["cab"]}
    out = {}
    for name, keep in names.items():
        m = np.zeros((140, 200), bool)
        for k in keep:
            x0, y0, x1, y1 = parts[k]
            m[y0:y1, x0:x1] = True
        out[name] = m
    return out


@app.function
def detector_box(margin, shift):
    """The detector box: the box of the whole toy, grown by `margin` px on each side and moved by `shift` px in x."""
    x0, y0, x1, y1 = mask_box(toy_candidates()["whole toy"])
    return [x0 - margin + shift, y0 - margin, x1 + margin + shift, y1 + margin]


@app.function
def plugin_choice(margin, shift):
    """Box IoU of each candidate with the detector box and the plugin's pick (segment_florence_sam2.py, `best` in `run`)."""
    det = detector_box(margin, shift)
    fits = {name: box_iou(mask_box(m), det) for name, m in toy_candidates().items()}
    return {"det": det, "fits": fits, "pick": max(fits, key=fits.get)}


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
def kitchen_cell():
    """Size of one 256 x 256 logit cell in kitchen photo pixels (mask_size 256 of the SAM 2.1 processor config)."""
    m = measured()
    return {"x": m["width"] / 256, "y": m["height"] / 256}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    kc = kitchen_cell()
    return [
        ("How does SAM 2.1 turn logits into a mask?",
         "It upsamples the 256 x 256 logits bilinearly to the photo size and keeps the pixels with logit > 0, that is p > 0.5."),
        ("How far does the mask edge move when you raise the threshold by tau?",
         "By tau / a, with a the slope of the logits across the edge. Soft logits move far, sharp logits hardly."),
        ("How large is one logit cell on a kitchen photo?",
         f"{kc['x']:.2f} x {kc['y']:.2f} photo pixels: 779 / 256 by 520 / 256."),
        ("Why does SAM return three masks for one box?",
         "A prompt can mean a whole object, a part or a subpart. Three masks cover most cases (SAM paper, Section 3)."),
        ("Which candidate does segment.florence_sam2 keep?",
         "The one whose own bounding box has the best IoU with the Florence-2 box, not the one with the best model score."),
        ("What does the plugin log for each detection?",
         "The model's predicted IoU (sam_iou) and the box IoU of the chosen mask (box_fit), with the pixel count."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Logit above 0, p above half",
         "The logistic function 1 / (1 + $e^{-l}$) is above 1/2 exactly when the logit l is above 0."),
        ("T2", "Three masks, three scores",
         "For one box prompt with multimask output, SAM 2.1 returns three candidate masks and one predicted IoU for each."),
        ("T3", "IoU: overlap over union",
         "The IoU of two boxes is the area of their intersection divided by the area of their union."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("L", "Mask is logits above zero", ["T1"]),
        ("U", "Logits upsampled from 256 cells", ["L"]),
        ("C", "Nested candidates: whole, part, subpart", ["T2"]),
        ("P", "Pick the best box IoU", ["C", "T3"]),
        ("G", "One mask per label, frame", ["U", "P"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    shifted = plugin_choice(0, 25)["fits"]
    return [
        ("footing", "Florence-2 returns a box for the label 'yellow lego bulldozer'. What does the box not tell?",
         "Which pixels are the toy", ["Where the toy is", "How large the toy looks"],
         "A box gives position and size, but it also holds table and background pixels. "
         "If this was new, read [Florence-2 phrase grounding](23_florence2_grounding.py), section 1."),
        ("footing", "Box A lies inside box B and has half of its area. What is their IoU?",
         "0.5", ["1.0", "0.33", "0.25"],
         "The intersection is A, the union is B, so IoU = area(A) / area(B) = 0.5. The answer 1.0 counts only the overlap. "
         "If this was new, read [Segmentation masks](06_segmentation_masks.py), section 1."),
        (1, "One pixel has the logit 0 exactly. Is it in the mask?",
         "No: the rule keeps only l > 0", ["Yes: p = 0.5 is enough to keep it", "No: the probability there is 0"],
         "The post-processing keeps logits strictly above the threshold 0 (image_processing_sam2.py, line 649). "
         "The probability there is 0.5, not 0."),
        (1, "Soft logits rise by a = 0.5 per cell. You raise the threshold from 0 to 2. How far does the edge move in?",
         "4 cells", ["1 cell", "2 cells", "0.25 cells"],
         "The edge sits where a (R - r) = tau, so it moves in by tau / a = 2 / 0.5 = 4 cells. "
         "The answer 1 cell multiplies tau by a instead of dividing."),
        (2, "The detector box fits the whole toy exactly. Which candidate does the plugin keep?",
         "The whole toy", ["The cab only", "The best model score"],
         "The box of the whole-toy mask equals the detector box: box IoU 1. The model score plays no part in the choice."),
        (2, f"The detector box slides 25 px right. Box IoU: whole {shifted['whole toy']:.2f}, "
            f"body and cab {shifted['body and cab']:.2f}. What enters the scene?",
         "Body and cab, no blade", ["The whole toy with the blade", "Both masks, one for each part"],
         "The plugin keeps the best box IoU (`best` in `run`), here body and cab. A shifted detector box costs the blade."),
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
def test_upsampling_matches_scipy_zoom():
    # Independent route: scipy.ndimage.zoom with order=1, grid_mode=True and mode="nearest" uses the same
    # pixel-centre convention as align_corners=False. Seeded random grids; the test is deterministic.
    rng = np.random.default_rng(0)
    for n, f in ((8, 4), (16, 4), (5, 3)):
        g = rng.normal(size=(n, n))
        ref = ndimage.zoom(g, f, order=1, grid_mode=True, mode="nearest")
        assert np.allclose(upsample_bilinear(g, f), ref, atol=1e-9)


@app.function
def test_threshold_moves_a_straight_edge_by_tau_over_a():
    # Bilinear interpolation keeps a linear function exact away from the border. A straight edge l = a (x0 - x)
    # then sits at x0 - tau / a after the threshold: count the mask pixels of each row.
    n, f, x0 = 32, 8, 15.0
    for a, tau in ((1.0, 0.0), (0.5, 2.0), (3.0, -1.5)):
        cells = (np.arange(n) + 0.5)
        g = np.tile(a * (x0 - cells), (n, 1))
        up = upsample_bilinear(g, f)
        width = (up > tau).sum(axis=1)[n * f // 2] / f  # mask width of a middle row, in cells
        assert abs(width - (x0 - tau / a)) <= 1.0 / f + 1e-12


@app.function
def test_disc_mask_area_matches_the_closed_form():
    # The disc logits are a cone; bilinear upsampling bends it a little near the tip only. A 16 x 16 grid,
    # upsampled 16 times: the mask area is within 3 % of pi (R - tau / a)^2 for edges away from the centre.
    for a, tau in ((1.0, 0.0), (2.0, 3.0), (0.8, -1.0)):
        r = mask_from_logits(a, tau, factor=16)
        assert abs(r["area"] / r["area_closed"] - 1.0) < 0.03


@app.function
def test_sigmoid_is_one_half_at_zero_and_monotone():
    # T1 on a grid: sigma(0) = 1/2, sigma(l) > 1/2 for l > 0, sigma(-l) = 1 - sigma(l).
    l = np.linspace(-20.0, 20.0, 40_001)
    p = sigmoid(l)
    assert abs(float(sigmoid(0.0)) - 0.5) < 1e-15
    assert np.all(np.diff(p) > 0) and np.all(p[l > 0] > 0.5) and np.all(p[l < 0] < 0.5)
    assert np.allclose(sigmoid(-l), 1.0 - p, atol=1e-12)


@app.function
def test_nested_boxes_give_the_area_ratio():
    # For a box inside another, the IoU is the area ratio (T3). Check box_iou against a pixel count.
    big = [10, 10, 110, 90]
    for small in ([20, 20, 60, 50], [10, 10, 110, 50], [30, 40, 100, 90]):
        a = np.zeros((100, 120), bool)
        b = np.zeros((100, 120), bool)
        a[small[1]:small[3], small[0]:small[2]] = True
        b[big[1]:big[3], big[0]:big[2]] = True
        assert abs(box_iou(small, big) - (a & b).sum() / (a | b).sum()) < 1e-12
        assert abs(box_iou(mask_box(a), mask_box(b)) - a.sum() / b.sum()) < 1e-12


@app.function
def test_measured_numbers_agree():
    m = measured()
    # The segment stage ran on every registered photo and found each label in each of them.
    assert m["segment_frames"] == m["registered"] <= m["photos"]
    assert m["found_table"] == m["found_bulldozer"] == m["segment_frames"]
    kc = kitchen_cell()
    assert abs(kc["x"] * 256 - m["width"]) < 1e-9 and abs(kc["y"] * 256 - m["height"]) < 1e-9


@app.function
def test_quiz_answers():
    assert abs(box_iou([0, 0, 10, 5], [0, 0, 10, 10]) - 0.5) < 1e-12
    r = mask_from_logits(1.0, 0.0)
    assert not (r["logits"] == 0.0)[r["mask"]].any() and abs(float(sigmoid(0.0)) - 0.5) < 1e-15
    assert abs(mask_from_logits(0.5, 2.0)["edge"] - (5.0 - 4.0)) < 1e-12
    assert plugin_choice(0, 0)["pick"] == "whole toy" and abs(plugin_choice(0, 0)["fits"]["whole toy"] - 1.0) < 1e-12
    shifted = plugin_choice(0, 25)
    assert shifted["pick"] == "body and cab"
    assert round(shifted["fits"]["whole toy"], 2) == 0.68 and round(shifted["fits"]["body and cab"], 2) == 0.81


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
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    mo.md(rf"""
    # SAM 2.1 masks from a box: logits, three candidates and the choice

    A Florence-2 box says where an object is, not which of its pixels belong to it.
    The chain needs those pixels: they select the points of the object from the depth maps.
    SAM 2.1 turns the box into a mask. For one box it returns three candidates, and the plugin keeps one of them.
    On the kitchen photos the stage found both labels in {_m["found_bulldozer"]} of {_m["segment_frames"]} frames.

    | Where this idea lives in the repository | File |
    |---|---|
    | `segment.florence_sam2`: box prompt, three candidates, choice by box IoU | [`real2sim2real/plugins/segment_florence_sam2.py`](../../real2sim2real/plugins/segment_florence_sam2.py) |
    | Plugin entry, environment and licenses | [`real2sim2real/plugins.yaml`](../../real2sim2real/plugins.yaml) |
    | Kitchen result | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json) |

    Sources outside the repository: the Segment Anything paper (Kirillov et al., arXiv 2304.02643, Section 3 and Appendix A).
    The SAM 2 paper (Ravi et al., arXiv 2408.00714, Section 4 and Appendix D.1).
    The SAM 2 code of transformers 5.25.1 (`models/sam2/`). The model `facebook/sam2.1-hiera-large` at revision 665f8e2 (Apache-2.0).
    The box comes from [Florence-2 phrase grounding](23_florence2_grounding.py).
    The stage notebook [Segmentation masks](06_segmentation_masks.py) covers the paste order, the mask IoU and the check across views.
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
    _kc = kitchen_cell()
    mo.md(rf"""
    ## 1. From logits to a mask

    A mask is a yes or no for every pixel. A network gives numbers, not yes or no.
    The SAM mask decoder computes the foreground probability at each location (SAM paper, Section 3, mask decoder).
    It works with logits $l$; the probability is $p = 1/(1 + e^{{-l}})$.
    SAM 2.1 resizes the photo to 1024 x 1024. It decodes 256 x 256 logits (the processor config of the model).
    The post-processing upsamples them bilinearly to the photo size. It keeps every pixel with $l > 0$
    (transformers 5.25.1, `image_processing_sam2.py`, lines 601 to 652). By T1 that is $p > 0.5$.
    The plugin calls it with these defaults ([`segment_florence_sam2.py`](../../real2sim2real/plugins/segment_florence_sam2.py), function `run`).

    How far is the edge from the object? Near the edge the logit falls with some slope $a$ per cell.
    The mask edge sits where the logit crosses the threshold $\tau$, so a threshold shift moves the edge by $\tau / a$.
    On a kitchen photo one cell covers {_kc["x"]:.2f} x {_kc["y"]:.2f} photo pixels.
    The widget uses a toy disc of radius $R = 5$ cells on a 16 x 16 grid, upsampled 4 times.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    logits = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"a &= \note{aa}{\tangle{a}},\quad \tau = \note{tt}{\tangle{tau}} \\[8pt]"
                r"l &= a\,(R - r),\quad p = \frac{1}{1 + e^{-l}} \\[6pt]"
                r"\text{mask} &= \{\, l > \tau \,\},\quad r_{\text{edge}} = R - \tau / a"
                r"\end{aligned}"
            ),
            parameters={
                "a": {"value": 1.0, "min_value": 0.2, "max_value": 8.0, "step": 0.1, "digits": 1, "color": WEIGHT},
                "tau": {"value": 0.0, "min_value": -4.0, "max_value": 4.0, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={"aa": "slope of the logits per cell", "tt": "threshold; the plugin uses 0"},
            theme="light",
        )
    )
    return (logits,)


@app.cell(hide_code=True)
def _(ObservablePlot, logits, mo):
    _a, _tau = logits.values["a"], logits.values["tau"]
    mask_now = mask_from_logits(_a, _tau)
    _n = mask_now["logits"].shape[0]
    _p = sigmoid(mask_now["logits"])
    _ring = lambda rad: [{"x": 8.0 + rad * math.cos(t), "y": 8.0 + rad * math.sin(t)} for t in np.linspace(0, 2 * math.pi, 121)]
    raster_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            aspectRatio: 1,
            x: { domain: [0, 16], label: "cells" },
            y: { domain: [16, 0], label: "cells" },
            color: { type: "linear", domain: [0, 1], range: ["#ffffff", "#5f5f5f"], legend: true, label: "p = sigmoid(l)",
                     width: 260, marginLeft: 14 },
            marks: [
                Plot.raster(p, { width: n, height: n, x1: 0, y1: 0, x2: 16, y2: 16, imageRendering: "pixelated" }),
                Plot.contour(l, { width: n, height: n, x1: 0, y1: 0, x2: 16, y2: 16, thresholds: [tau],
                                  stroke: "#a23b78", strokeWidth: 2.5, fill: "none" }),
                Plot.line(truth, { x: "x", y: "y", stroke: "#222222", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"p": [float(v) for v in _p.ravel()], "l": [float(v) for v in mask_now["logits"].ravel()],
                   "n": _n, "tau": _tau, "truth": _ring(5.0)},
        width=330,
        height=360,
    )
    _taus = np.linspace(-4.0, 4.0, 81)
    _rows = [{"tau": float(t), "ratio": max(0.0, 5.0 - t / _a) ** 2 / 25.0} for t in _taus]
    area_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "threshold tau" },
            y: { grid: true, label: "mask area / object area" },
            marks: [
                Plot.ruleY([1], { stroke: "#222222", strokeDasharray: "4,4" }),
                Plot.ruleX([0], { stroke: "#888888" }),
                Plot.line(rows, { x: "tau", y: "ratio", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot([now], { x: "tau", y: "ratio", fill: "#a23b78", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": {"tau": _tau, "ratio": mask_now["area"] / mask_now["true_area"]}},
        width=320,
        height=300,
    )
    mo.vstack(
        [
            logits,
            mo.hstack([raster_plot, area_plot], justify="start", gap=1),
            mo.md(
                rf"""
                The mask edge (magenta) sits at $r = {mask_now["edge"]:.2f}$ cells; the object ends at $R = 5$ (dashed).
                The mask holds {mask_now["area"]:.1f} cells², the closed form $\pi\,r_{{\text{{edge}}}}^2$ gives {mask_now["area_closed"]:.1f}.
                Right: mask area over object area for every threshold at this slope; the dot is the current mask.
                """
            ),
        ],
        gap=0.6,
    )
    return (mask_now,)


@app.cell(hide_code=True)
def _(logits, mask_now, mo):
    _kc = kitchen_cell()
    _shift = 5.0 - mask_now["edge"]
    mo.md(rf"""
    **Analogy.** A hill seen in fog: you call "land" every point above a chosen height. A flat hill moves its shore far.

    **Do.** Predict first, then drag to check:

    1. Keep $\tau = 0$ and change $a$. Does the edge move?
    2. Set $a = 0.5$ and $\tau = 2$. How many cells does the edge move in?
    3. Set $a = 8$. How much does the threshold matter now?

    **Observe.** The edge sits {_shift:+.2f} cells inside the object, that is $\tau / a$ with $a = {logits.values["a"]:.1f}$.
    On a kitchen photo that is {_shift * _kc["x"]:+.1f} px across and {_shift * _kc["y"]:+.1f} px down.
    With the plugin's $\tau = 0$ the edge sits where $p = 0.5$, for every slope.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_logits = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_logits])
    return (check_logits,)


@app.cell(hide_code=True)
def _(check_logits, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_logits.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Three candidates, one choice

    A box around a toy bulldozer can mean the whole toy, its body, or only its cab. Which one did the user mean?
    SAM does not guess. It predicts several masks for one prompt.
    The SAM paper finds three outputs enough for most cases: whole, part and subpart.
    It also predicts a confidence for each mask: its estimate of the mask's IoU (SAM paper, Section 3, "Resolving ambiguity").
    SAM 2 uses the same prompt encoder and this ambiguity design (SAM 2 paper, Section 4).
    In transformers, `multimask_output=True` returns the three masks and three scores (`modeling_sam2.py`, lines 1241 to 1244).

    The plugin needs one mask. SAM 2 in video keeps the candidate with the highest predicted IoU (SAM 2 paper, Appendix D.1).
    The plugin uses outside evidence instead: the Florence-2 box of the label.
    It keeps the candidate whose bounding box best matches that box by IoU (T3): `_mask_box`, `_box_iou` and `best` in `run`.
    It logs both numbers, `sam_iou` and `box_fit`, for every detection.
    OpenReal2Sim scores how well the mask fills the box instead (plugin header).
    The widget moves the detector box of a toy bulldozer and recomputes the choice.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    choice = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"m &= \note{mm}{\tangle{m}}\ \text{px},\quad \Delta x = \note{dd}{\tangle{dx}}\ \text{px} \\[8pt]"
                r"B_{\mathrm{det}} &= B_{\mathrm{toy}} \text{ grown by } m,\ \text{moved by } \Delta x \\[6pt]"
                r"j^{\ast} &= \arg\max_j\ \operatorname{IoU}\big(\operatorname{box}(M_j),\ B_{\mathrm{det}}\big)"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 4, "min_value": 0, "max_value": 40, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "dx": {"value": 0, "min_value": -60, "max_value": 60, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={"mm": "how loose the detector box is", "dd": "how far it slid sideways"},
            theme="light",
        )
    )
    return (choice,)


@app.cell(hide_code=True)
def _(ObservablePlot, choice, mo):
    pick_now = plugin_choice(int(choice.values["m"]), int(choice.values["dx"]))
    _colors = {"whole toy": "#246bce", "body and cab": "#147a68", "cab only": "#b45b1b"}
    _keep = {"whole toy": ["blade", "body", "cab"], "body and cab": ["body", "cab"], "cab only": ["cab"]}
    _parts = toy_parts()
    _f = pick_now["fits"]
    _d = pick_now["det"]
    _label = {n: f"{n}: IoU {_f[n]:.2f}" + (" (kept)" if n == pick_now["pick"] else "") for n in _colors}
    _rects, _boxes, _dets = [], [], []
    for _name, _m in toy_candidates().items():
        for _k, _p in _parts.items():
            _rects.append({"x1": _p[0], "y1": _p[1], "x2": _p[2], "y2": _p[3], "f": _label[_name],
                           "fill": _colors[_name] if _k in _keep[_name] else "#e4e4e4"})
        _b = mask_box(_m)
        _boxes.append({"x1": float(_b[0]), "y1": float(_b[1]), "x2": float(_b[2]), "y2": float(_b[3]),
                       "f": _label[_name], "stroke": _colors[_name], "w": 3.5 if _name == pick_now["pick"] else 1.5})
        _dets.append({"x1": float(_d[0]), "y1": float(_d[1]), "x2": float(_d[2]), "y2": float(_d[3]), "f": _label[_name]})
    toy_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginTop: 30,
            fx: { domain: order, label: null },
            x: { domain: [-90, 260], label: "x (px)", ticks: [0, 100, 200] },
            y: { domain: [170, -30], label: "y (px)" },
            marks: [
                Plot.rect(rects, { fx: "f", x1: "x1", y1: "y1", x2: "x2", y2: "y2", fill: "fill", fillOpacity: 0.45,
                                   stroke: "#999999" }),
                Plot.rect(boxes, { fx: "f", x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "stroke", strokeWidth: "w",
                                   fill: "none" }),
                Plot.rect(dets, { fx: "f", x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#222222",
                                  strokeDasharray: "6,4", strokeWidth: 1.5, fill: "none" }),
            ],
        })
        """,
        variables={"rects": _rects, "boxes": _boxes, "dets": _dets, "order": [_label[n] for n in _colors]},
        width=700,
        height=300,
    )
    mo.vstack(
        [
            choice,
            toy_plot,
            mo.md(
                rf"""
                Box IoU with the detector box: whole toy {_f["whole toy"]:.3f}, body and cab {_f["body and cab"]:.3f},
                cab only {_f["cab only"]:.3f}. The plugin keeps the candidate "{pick_now["pick"]}", drawn with a thick outline.
                Each panel shows one candidate mask in color on the gray toy (blade, body, cab).
                The solid outline is the box of that mask; the dashed black outline is the detector box.
                """
            ),
        ],
        gap=0.6,
    )
    return (pick_now,)


@app.cell(hide_code=True)
def _(mo, pick_now):
    mo.md(rf"""
    **Analogy.** Three photos of a dog, the head, the whole dog and the dog with its kennel. You keep the one that fits the frame you drew.

    **Do.** Predict first, then drag to check:

    1. Grow the detector box to 40 px of margin. Does the choice change?
    2. Slide the box 25 px to the right. Which candidate wins, and what is lost?
    3. Slide it 25 px to the left. Why does the whole toy still win?

    **Observe.** The plugin keeps {pick_now["pick"]} now. A loose box lowers every box IoU, but the order stays.
    A box that slid sideways can favour a part, because its box overlaps the detector box better.
    The model's own score cannot catch this: SAM never sees the label, only the box.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_choice = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_choice])
    return (check_choice,)


@app.cell(hide_code=True)
def _(check_choice, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_choice.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: how far the threshold moves the edge": mo.md(r"""
            Why a slope? Near the edge, the logit changes about linearly across the boundary: $l \approx a\,(R - r)$.
            The mask keeps the pixels with $l > \tau$, so the edge sits at $a\,(R - r) = \tau$, that is $r = R - \tau / a$.
            Why does bilinear upsampling keep this? It reproduces a linear function exactly between cell centres.
            The test `test_threshold_moves_a_straight_edge_by_tau_over_a` checks this on a straight edge.
            `test_upsampling_matches_scipy_zoom` checks the upsampling against an independent implementation.
            """),
            "Derivation: box IoU of nested boxes": mo.md(r"""
            Why does a loose box keep the order? Let the candidate box lie inside the detector box.
            The intersection is then the candidate box and the union is the detector box (T3).
            So the box IoU is area(candidate box) / area(detector box). The largest candidate box wins.
            A sideways shift breaks the nesting, and then a part can overlap better.
            The test `test_nested_boxes_give_the_area_ratio` checks the ratio against a pixel count.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _kc = kitchen_cell()
    mo.vstack(
        [
            mo.md(r"""
            ## 3. Teach back

            **Teach back.** In a kitchen photo, the bulldozer mask spills about one cell beyond the toy on every side.
            Near the edge the logits fall by about 1 per cell. Which threshold would pull the edge back, and by how many pixels?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"The edge sits at $r = R - \tau / a$. With $a = 1$ per cell, $\tau = 1$ moves it in by one cell. "
                rf"One cell is {_kc['x']:.2f} px across and {_kc['y']:.2f} px down on a {measured()['width']} x "
                rf"{measured()['height']} photo. The plugin keeps $\tau = 0$, the point where $p = 0.5$."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read [Segmentation masks](06_segmentation_masks.py), section 1.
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
