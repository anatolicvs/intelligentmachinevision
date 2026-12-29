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
def measured():
    """Measured numbers of the kitchen run. The comment beside each value names its results file and key."""
    return {
        "registered": 24,  # results/public_scan_kitchen.json stages["poses.colmap"].result.registered
        "seg_frames": 24,  # results/public_scan_kitchen.json stages["segment.florence_sam2"].result.frames
        "found_table": 24,  # stages["segment.florence_sam2"].result.found_per_label["wooden table"]
        "found_bulldozer": 24,  # stages["segment.florence_sam2"].result.found_per_label["yellow lego bulldozer"]
        "table_raw": 1_809_335,  # assets[0].points_raw (wooden_table)
        "table_kept": 55_479,  # assets[0].points
        "bulldozer_raw": 1_102_958,  # assets[1].points_raw (lego_bulldozer)
        "bulldozer_kept": 155_822,  # assets[1].points
    }


@app.function
def settings():
    """Settings in the code (not measurements), each with its file and function."""
    return {
        "min_inside": 0.8,  # plugins/segment_assets.py, silhouette_filter
        "min_views": 3,  # plugins/segment_assets.py, silhouette_filter
        "max_points": 200_000,  # plugins/segment_assets.py, silhouette_filter
        "erode_px": 2,  # plugins/segment_assets.py, object_points; plugins.yaml assets.hull defaults
        "z_max": 4.0,  # plugins/segment_assets.py, robust_filter
    }


@app.function
def box_iou(a, b):
    """IoU of two boxes (x0, y0, x1, y1), as _box_iou in segment_florence_sam2.py."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


@app.function
def shift_iou(s, d):
    """IoU of a square of side s and the same square shifted by d along one axis (0 <= d <= s)."""
    return (s - d) / (s + d)


@app.function
def bleed_iou(s, b):
    """IoU of a square of side s and the square grown by b on every side."""
    return s * s / (s + 2.0 * b) ** 2


@app.function
def predicted_box(s, d, b):
    """True box (0, 0, s, s) and the predicted box: shifted by d along x, grown by b on every side."""
    return (0.0, 0.0, s, s), (d - b, -b, d + s + b, s + b)


@app.function
def mask_iou(a, b):
    """IoU of two boolean masks: |a and b| / |a or b| (T1)."""
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


@app.function
def paste_scene(r, b, w=64, h=40):
    """Label images of a table with a round object on it. 0 background, 1 table, 2 object.

    truth: the object disk of radius r on the table rectangle. Masks: the table mask covers its whole
    rectangle (the table box holds the object); the object mask bleeds b pixels past the true edge.
    Returns the truth and the label images of the two paste orders.
    """
    yy, xx = np.mgrid[0:h, 0:w]
    rect = (xx >= 6) & (xx < w - 6) & (yy >= 6) & (yy < h - 4)
    dist = np.hypot(xx + 0.5 - w / 2, yy + 0.5 - h / 2)
    obj_true, obj_mask = dist <= r, dist <= r + b
    truth = np.zeros((h, w), int)
    truth[rect] = 1
    truth[obj_true] = 2
    large_first = np.zeros((h, w), int)
    large_first[rect] = 1
    large_first[obj_mask] = 2  # the last paste wins (T3)
    small_first = np.zeros((h, w), int)
    small_first[obj_mask] = 2
    small_first[rect] = 1
    return truth, large_first, small_first


@app.function
def label_ious(truth, labels):
    """(object IoU, table IoU) of a label image against the truth."""
    return mask_iou(labels == 2, truth == 2), mask_iou(labels == 1, truth == 1)


@app.function
def runs(labels, truth):
    """Horizontal runs of equal (label, wrong) per row: few rectangles for the plot."""
    out = []
    h, w = labels.shape
    for y in range(h):
        x0 = 0
        for x in range(1, w + 1):
            if x == w or labels[y, x] != labels[y, x0] or (labels[y, x] != truth[y, x]) != (labels[y, x0] != truth[y, x0]):
                lab = int(labels[y, x0])
                wrong = bool(labels[y, x0] != truth[y, x0])
                if lab or wrong:
                    out.append({"x1": x0, "x2": x, "y1": h - y - 1, "y2": h - y,
                                "c": "wrong label" if wrong else ("object" if lab == 2 else "table")})
                x0 = x
    return out


@app.function
def cameras_on_arc(n, arc_deg, dist):
    """n camera centres on an arc of arc_deg degrees around the origin, centred on the +y axis."""
    half = math.radians(arc_deg) / 2.0
    ang = np.pi / 2 + (np.linspace(-half, half, n) if arc_deg < 360 else np.linspace(0, 2 * np.pi, n, endpoint=False))
    return np.stack([dist * np.cos(ang), dist * np.sin(ang)], axis=1)


@app.function
def inside_silhouette(cams, point, radius):
    """For each camera: does the point project inside the silhouette of the disk of this radius at the origin?

    The silhouette of the disk seen from c is the cone of half angle asin(radius / |c|) around the direction to
    the centre. The point is inside when its direction from c lies in that cone (pinhole, T2).
    """
    to_p = point[None, :] - cams
    to_o = -cams
    cos_a = np.sum(to_p * to_o, axis=1) / (np.linalg.norm(to_p, axis=1) * np.linalg.norm(to_o, axis=1))
    half = np.arcsin(np.clip(radius / np.linalg.norm(cams, axis=1), 0.0, 1.0))
    return np.arccos(np.clip(cos_a, -1.0, 1.0)) <= half + 1e-12


@app.function
def carve_setup():
    """The top-view toy of section 3: one camera per registered kitchen photo, a round object, cameras 1 m away."""
    return {"n": measured()["registered"], "radius": 0.15, "dist": 1.0}


@app.function
def silhouette_vote(e, arc_deg, phi_deg, n=None, radius=None, dist=None):
    """Share of the n views that see the point (radius + e) at angle phi inside the object silhouette."""
    setup = carve_setup()
    n = setup["n"] if n is None else n
    radius = setup["radius"] if radius is None else radius
    dist = setup["dist"] if dist is None else dist
    cams = cameras_on_arc(n, arc_deg, dist)
    phi = math.radians(90.0 + phi_deg)
    point = (radius + e) * np.array([math.cos(phi), math.sin(phi)])
    ins = inside_silhouette(cams, point, radius)
    return {"cams": cams, "point": point, "inside": ins, "share": float(ins.mean())}


@app.function
def keep_point(n_inside, n_seen):
    """The rule of silhouette_filter (segment_assets.py): seen >= 3 and inside >= 0.8 seen."""
    s = settings()
    return n_seen >= s["min_views"] and n_inside >= s["min_inside"] * n_seen


@app.function
def far_share(e, radius):
    """Share of views inside the silhouette for distant cameras all around: (2 / pi) asin(R / (R + e))."""
    return 2.0 / math.pi * math.asin(radius / (radius + e))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    m, s = measured(), settings()
    return [
        ("What does mask IoU measure?",
         "The overlap of the predicted and the true mask: area of the intersection divided by area of the union."),
        ("Why does a 2 px shift hurt a small mask more than a large one?",
         "For a square of side s shifted by d, IoU = (s - d) / (s + d). The same d is a larger share of a small s."),
        ("Why is segment.truth the upper bound of the segment stage?",
         "It copies the rendered masks of the synthetic scene. Its IoU against the truth is 1, the largest IoU possible."),
        ("In which order does the Florence-2 + SAM 2.1 plugin paste its masks, and why?",
         "Large to small. The last paste wins each pixel, so the object on the table keeps its pixels."),
        ("Which points does the silhouette filter keep?",
         "Points that at least 3 views see and that lie inside the object mask in at least 80 % of those views."),
        ("Why does one depth map not catch a smeared edge point?",
         "The point projects back into the mask of its own view. Only other views see it outside the silhouette."),
        ("How many bulldozer points survived the filters in the kitchen run?",
         f"{m['bulldozer_kept']:,} of the {s['max_points']:,} points that the filter draws from {m['bulldozer_raw']:,} raw points."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "IoU: intersection over union",
         "The IoU of two masks is the area of their intersection divided by the area of their union."),
        ("T2", "Pinhole: point to pixel",
         "A camera sees a 3D point in front of it at the pixel u = $f_{x}$ X / Z + $c_{x}$, v = $f_{y}$ Y / Z + $c_{y}$."),
        ("T3", "Pasting: the last mask wins",
         "When masks are pasted into one label image in turn, each pixel keeps the label of the last mask that covers it."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("I", "IoU against the truth masks", ["T1"]),
        ("O", "Paste large to small", ["T3", "I"]),
        ("V", "Keep points inside most silhouettes", ["T2"]),
        ("G", "Clean object points for assets", ["O", "V"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A camera with $f_{x}$ = 500 px and $c_{x}$ = 320 px sees a point at X = 0.1 m, Z = 1 m. Which column?",
         "370", ["320", "820", "50"],
         "u = $f_{x}$ X / Z + $c_{x}$ = 500 x 0.1 / 1 + 320 = 370. The answer 50 forgets the principal point $c_{x}$. "
         "If this was new, read [Cameras and frames](02_cameras_frames.py), section 1."),
        ("footing", "Two masks have 30 px in common. One has 50 px, the other 40 px. How many pixels are in their union?",
         "60", ["90", "120", "30"],
         "Union = 50 + 40 - 30 = 60: the common pixels count once. The answer 90 counts them twice. "
         "If this was new, read [Florence-2 grounding](23_florence2_grounding.py), section 2, on box IoU."),
        (1, "A 20 px square mask is shifted by 2 px. What is its IoU with the truth?",
         "About 0.82", ["About 0.90", "About 0.98"],
         "IoU = (20 - 2) / (20 + 2) = 0.818. The answer 0.90 is 1 - d/s: it forgets that the union grows too."),
        (1, "A new segmenter reports mask IoU 1.03 against segment.truth. What do you conclude?",
         "The evaluation has a bug", ["The new model beats the truth", "The truth masks are 3 % too small"],
         "The intersection is never larger than the union (T1), so IoU is at most 1. segment.truth reaches 1: the ceiling."),
        (2, "Paste the small object first, then the table, whose mask covers the object. What IoU does the object get?",
         "0", ["1", "About 0.5"],
         "The table paste comes last and takes every object pixel (T3). The object keeps no pixel, so its IoU is 0."),
        (2, "The object mask bleeds 2 px past its true edge. The plugin pastes large to small. Who owns the ring?",
         "The object", ["The table", "The background"],
         "The object comes last, so it wins the ring (T3). The table loses those pixels and its IoU drops a little."),
        (3, "A point lies inside the mask in 3 of the 4 views that see it. What does the silhouette filter do?",
         "It drops the point", ["It keeps the point", "It keeps it at half weight"],
         "3 / 4 = 0.75 is below the 0.8 of the rule (`silhouette_filter` in segment_assets.py). The rule keeps or drops, nothing between."),
        (3, "The cameras cover a 60 degree arc instead of a full circle. What happens to off-surface points facing them?",
         "More of them survive", ["Fewer of them survive", "The same number survive"],
         "From a narrow arc all views look along nearly one direction. A point in front of the object stays inside "
         "every silhouette. Side views are the ones that catch it."),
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
def test_box_iou_matches_a_pixel_count():
    # Rasterize both boxes on a 0.5 px grid and count: no formula of the helper used.
    for s, d, b in [(20, 2, 0), (40, 0, 3), (12, 5, 1), (30, 31, 0)]:
        a, p = predicted_box(s, d, b)
        x = np.arange(-20.0, 80.0, 0.5) + 0.25
        xx, yy = np.meshgrid(x, x)
        ma = (xx > a[0]) & (xx < a[2]) & (yy > a[1]) & (yy < a[3])
        mp = (xx > p[0]) & (xx < p[2]) & (yy > p[1]) & (yy < p[3])
        assert abs(mask_iou(ma, mp) - box_iou(a, p)) < 1e-12


@app.function
def test_closed_forms_match_box_iou():
    for s in (10.0, 20.0, 80.0):
        for d in (0.0, 1.0, 3.5):
            assert abs(box_iou(*predicted_box(s, d, 0.0)) - shift_iou(s, d)) < 1e-12
        for b in (0.5, 2.0):
            assert abs(box_iou(*predicted_box(s, 0.0, b)) - bleed_iou(s, b)) < 1e-12


@app.function
def test_paste_order_follows_last_write_wins():
    truth, large_first, small_first = paste_scene(8, 2)
    obj_l, tab_l = label_ious(truth, large_first)
    obj_s, tab_s = label_ious(truth, small_first)
    assert obj_s == 0.0 and obj_l > 0.6
    # Small first: the table owns the whole rectangle; its IoU is the truth table share of the rectangle.
    rect = (truth > 0).sum()
    assert abs(tab_s - (truth == 1).sum() / rect) < 1e-12
    # Large first, no bleed: both labels exact.
    t0, l0, _ = paste_scene(8, 0)
    assert label_ious(t0, l0) == (1.0, 1.0)
    # The disk IoU r^2 / (r + b)^2 of the pixel disks, within the pixel error of a disk of radius 10.
    t1, l1, _ = paste_scene(10, 2)
    assert abs(label_ious(t1, l1)[0] - 100.0 / 144.0) < 0.04


@app.function
def test_far_cameras_match_the_closed_form():
    # 3,600 cameras all around at 10,000 radii: the perspective test tends to the parallel one.
    # Deterministic grid of camera angles: the share differs from the closed form by at most 1 / 3,600 per edge.
    for e in (0.0, 0.01, 0.05, 0.15):
        share = silhouette_vote(e, 360, 17.0, n=3600, radius=0.15, dist=1500.0)["share"]
        assert abs(share - far_share(e, 0.15)) < 2e-3


@app.function
def test_keep_rule_boundaries():
    assert keep_point(4, 5) and not keep_point(3, 4) and not keep_point(2, 2) and keep_point(3, 3)
    # 80 % cut-off for distant cameras all around: e* = R (1 / sin(0.4 pi) - 1), about 5 % of R.
    r = 0.15
    e_star = r * (1.0 / math.sin(0.4 * math.pi) - 1.0)
    assert abs(far_share(e_star, r) - 0.8) < 1e-12 and abs(e_star / r - 0.0515) < 1e-3


@app.function
def test_measured_numbers_are_consistent():
    m, s = measured(), settings()
    # Florence-2 found both labels in every segmented frame, and the segment stage ran on all registered photos.
    assert m["found_table"] == m["found_bulldozer"] == m["seg_frames"] == m["registered"]
    # The filters draw at most max_points of the raw points, then only remove points.
    for raw, kept in ((m["table_raw"], m["table_kept"]), (m["bulldozer_raw"], m["bulldozer_kept"])):
        assert kept <= min(raw, s["max_points"]) < raw
    assert abs(m["bulldozer_kept"] / s["max_points"] - 0.779) < 1e-3 and abs(m["table_kept"] / s["max_points"] - 0.277) < 1e-3


@app.function
def test_quiz_answers():
    assert 500 * 0.1 / 1 + 320 == 370 and 50 + 40 - 30 == 60
    assert abs(shift_iou(20, 2) - 0.818) < 1e-3
    truth, large_first, small_first = paste_scene(8, 2)
    assert label_ious(truth, small_first)[0] == 0.0
    ring = (large_first == 2) & (truth == 1)
    assert ring.sum() > 0
    assert not keep_point(3, 4)
    narrow = silhouette_vote(0.04, 60, 0.0)["share"]
    full = silhouette_vote(0.04, 360, 0.0)["share"]
    assert narrow > full and keep_point(round(narrow * 24), 24) and not keep_point(round(full * 24), 24)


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Segmentation: text to box to mask, and IoU

    The assets stage needs to know which depth pixels belong to which object.
    The segment stage answers with one label image per frame: 0 for the room, 1, 2, ... for the named objects.
    This notebook shows how IoU grades a mask, why the paste order matters, and how many views clean the points.

    | Where this idea lives in the repository | File |
    |---|---|
    | Florence-2 boxes, SAM 2.1 masks, paste order | [`real2sim2real/plugins/segment_florence_sam2.py`](../../real2sim2real/plugins/segment_florence_sam2.py) |
    | Truth masks, object points, silhouette filter | [`real2sim2real/plugins/segment_assets.py`](../../real2sim2real/plugins/segment_assets.py) |
    | Plugin list with the truth plugins | [`real2sim2real/plugins.yaml`](../../real2sim2real/plugins.yaml) |
    | Kitchen results | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json) |

    The plugin turns a text label into a box with Florence-2 ([notebook 23](23_florence2_grounding.py)).
    SAM 2.1 turns the box into three candidate masks and the plugin picks one ([notebook 24](24_sam2_masks.py)).
    This notebook starts where those two end: masks in a label image.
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
    ## 1. Mask IoU: one number for the overlap

    A mask can miss object pixels or claim room pixels. We need one number that punishes both errors.
    IoU divides the shared area by the area that either mask covers (T1).
    On the synthetic scene the plugin `segment.truth` copies the rendered masks (`segment_truth` in `segment_assets.py`).
    Its IoU against the truth is 1, and no segmenter can score higher. So it is the upper bound of the stage.
    How much does a small error cost? Shift a square mask of side $s$ by $d$ pixels, or let it bleed $b$ pixels.
    The plugin uses the same box formula to pick the SAM candidate (`_box_iou` in `segment_florence_sam2.py`).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    overlap = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{IoU}_{\text{shift}} &= \frac{s - d}{s + d},\quad s = \note{ss}{\tangle{s}},\ d = \note{dd}{\tangle{d}} \\[6pt]"
                r"\text{IoU}_{\text{bleed}} &= \frac{s^2}{(s + 2b)^2},\quad b = \note{bb}{\tangle{b}}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 40, "min_value": 4, "max_value": 200, "step": 1, "digits": 0, "color": MODEL},
                "d": {"value": 2, "min_value": 0, "max_value": 20, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "b": {"value": 0, "min_value": 0, "max_value": 10, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={"ss": "object size in pixels", "dd": "shift in pixels", "bb": "bleed past the edge"},
            theme="light",
        )
    )
    return (overlap,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, overlap):
    _v = overlap.values
    _s, _d, _b = float(_v["s"]), float(min(_v["d"], _v["s"])), float(_v["b"])
    _true, _pred = predicted_box(_s, _d, _b)
    iou_now = box_iou(_true, _pred)
    _boxes = [{"x1": _true[0], "y1": _true[1], "x2": _true[2], "y2": _true[3], "c": "true mask"},
              {"x1": _pred[0], "y1": _pred[1], "x2": _pred[2], "y2": _pred[3], "c": "predicted mask"}]
    _pad = 0.15 * _s + _b + 2
    _lo, _hi = -_pad, _s + _d + _pad
    _box_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["true mask", "predicted mask"], range: ["#888888", "#246bce"] },
            x: { domain: [lo, hi], label: "x in pixels" },
            y: { domain: [lo, hi], label: "y in pixels" },
            marks: [
                Plot.rect(boxes, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", fill: "c", fillOpacity: 0.3, stroke: "c", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"boxes": _boxes, "lo": _lo, "hi": _hi},
        width=280,
        height=280,
    )
    _rows = []
    for _size in (10, 20, 40, 80, 160):
        _rows += [{"d": float(x), "iou": shift_iou(_size, min(float(x), _size)), "size": f"s = {_size} px"}
                  for x in np.linspace(0, 20, 41)]
    _curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["s = 10 px", "s = 20 px", "s = 40 px", "s = 80 px", "s = 160 px"],
                     range: ["#c9c0ec", "#a99be0", "#8a78d2", "#6f5cbd", "#3f2f86"] },
            x: { domain: [0, 20], label: "shift d in pixels" },
            y: { domain: [0, 1], grid: true, label: "IoU" },
            marks: [
                Plot.line(rows, { x: "d", y: "iou", stroke: "size", strokeWidth: 1.5 }),
                Plot.dot([now], { x: "d", y: "iou", fill: "#b45b1b", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": {"d": _d, "iou": iou_now}},
        width=380,
        height=280,
    )
    mo.vstack(
        [
            overlap,
            mo.hstack([_box_plot, _curve_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Shift alone: ${shift_iou(_s, _d):.3f}$. Bleed alone: ${bleed_iou(_s, _b):.3f}$.
                Both together, counted on the boxes: $\text{{IoU}} = {iou_now:.3f}$ (orange dot, right).
                Right: the shift curve for five object sizes; the shift alone moves the dot along them.
                """
            ),
        ],
        gap=0.6,
    )
    return (iou_now,)


@app.cell(hide_code=True)
def _(iou_now, mo, overlap):
    _s = float(overlap.values["s"])
    _small, _large, _err = 10, 200, 2
    mo.md(rf"""
    **Analogy.** Two stickers laid on top of each other. IoU asks which share of all paper is double paper.

    **Do.** Predict first, then drag to check:

    1. Keep $d = 2$ and drag $s$ from 40 down to 10. How fast does IoU fall?
    2. Set $d = 0$ and drag $b$ to 2. Is a 2 px bleed better or worse than a 2 px shift?
    3. Find the size $s$ at which a 2 px shift still keeps IoU above 0.9.

    **Observe.** Now IoU is {iou_now:.3f} for an object of {_s:.0f} px.
    A {_err} px shift leaves IoU {shift_iou(_small, _err):.2f} at {_small} px and {shift_iou(_large, _err):.2f} at {_large} px.
    So the same model looks worse on a small block than on the table.
    Compare mask IoU across objects of similar pixel size only.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_iou = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_iou])
    return (check_iou,)


@app.cell(hide_code=True)
def _(check_iou, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_iou.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Paste order: large to small

    The plugin asks for one label at a time, so masks of two labels can overlap.
    The box of "wooden table" holds the bulldozer, and the table mask can cover the bulldozer pixels too.
    One label image keeps one label per pixel. Who owns an overlap pixel? The last paste (T3).
    So the plugin sorts the masks of a frame by area, largest first (`run` in `segment_florence_sam2.py`).
    The small object on top comes last and keeps its pixels. Its IoU against the truth (section 1) shows the effect.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    paste = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\text{IoU}_{\text{object}} = \frac{r^2}{(r + b)^2},\quad "
                r"r = \note{rr}{\tangle{r}},\ b = \note{bb}{\tangle{b}}"
            ),
            parameters={
                "r": {"value": 9, "min_value": 3, "max_value": 14, "step": 1, "digits": 0, "color": MODEL},
                "b": {"value": 2, "min_value": 0, "max_value": 5, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={"rr": "object radius, pixels", "bb": "bleed of its mask"},
            theme="light",
        )
    )
    return (paste,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, paste):
    _r, _b = int(paste.values["r"]), int(paste.values["b"])
    _truth, _large, _small = paste_scene(_r, _b)
    iou_large = label_ious(_truth, _large)
    iou_small = label_ious(_truth, _small)
    _code = """
        Plot.plot({
            width, height, marginLeft: 10, marginRight: 10, marginBottom: 10,
            title: name,
            color: { legend: true, domain: ["table", "object", "wrong label"], range: ["#bbbbbb", "#246bce", "#b45b1b"] },
            x: { domain: [0, 64], axis: null },
            y: { domain: [0, 40], axis: null },
            marks: [
                Plot.frame({ stroke: "#888888" }),
                Plot.rect(cells, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "c" }),
            ],
        })
        """
    _left = ObservablePlot(_code, variables={"cells": runs(_large, _truth), "name": "large to small (the plugin)"},
                           width=330, height=250)
    _right = ObservablePlot(_code, variables={"cells": runs(_small, _truth), "name": "small to large"},
                            width=330, height=250)
    mo.vstack(
        [
            paste,
            mo.hstack([_left, _right], justify="start", gap=1),
            mo.md(
                rf"""
                Large to small: object IoU {iou_large[0]:.3f}, table IoU {iou_large[1]:.3f}.
                Small to large: object IoU {iou_small[0]:.3f}, table IoU {iou_small[1]:.3f}.
                Orange pixels carry a wrong label. The formula counts disks; the pixel count differs a little at small $r$.
                """
            ),
        ],
        gap=0.6,
    )
    return iou_large, iou_small


@app.cell(hide_code=True)
def _(iou_large, iou_small, mo, paste):
    _r, _b = int(paste.values["r"]), int(paste.values["b"])
    mo.md(rf"""
    **Analogy.** Posters on a wall. Hang the big one first, then the small ones on top, or the big one hides them all.

    **Do.** Predict first, then drag to check:

    1. Set $b = 0$. Which order gives both labels an IoU of 1?
    2. Raise $b$ to 4. Which label pays for the bleed in the plugin order?
    3. Shrink $r$ to 4. How does the object IoU of the plugin order change?

    **Observe.** With $r = {_r}$ and $b = {_b}$ the plugin order keeps the object at IoU {iou_large[0]:.3f}.
    The other order wipes it out: IoU {iou_small[0]:.3f}. The bleed then costs the table, not the object.
    A table that loses a ring of pixels around the object loses little: IoU {iou_large[1]:.3f}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_paste = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_paste])
    return (check_paste,)


@app.cell(hide_code=True)
def _(check_paste, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_paste.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = settings()
    mo.md(rf"""
    ## 3. Many views clean the points

    The assets stage lifts each mask pixel to a 3D point (`object_points` in `segment_assets.py`). It uses the depth of the frame.
    It first shrinks each mask by {_s["erode_px"]} pixels, but an edge pixel can still mix object and room depth.
    Such a point lies off the object, along the ray of its own camera.
    In its own view it projects back into the mask, so one view cannot catch it.
    Other cameras see the point at another pixel (T2), and there it falls outside the silhouette.
    So the filter needs at least {_s["min_views"]} views that see a point (`silhouette_filter`).
    It keeps the point when the point lies inside the mask in at least {100 * _s["min_inside"]:.0f} % of them.
    This is visual-hull carving (Laurentini 1994, cited in the code). The top view below has {measured()["registered"]} cameras, as many as the kitchen photos.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    carve = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"P &= (R + \note{ee}{\tangle{e}})\,(\cos\varphi, \sin\varphi),\ \varphi = \note{pp}{\tangle{phi}}^\circ \\[4pt]"
                r"\text{keep} &\iff \frac{n_{\text{in}}}{n_{\text{seen}}} \ge 0.8,\ \text{arc} = \note{aa}{\tangle{arc}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "e": {"value": 0.02, "min_value": 0.0, "max_value": 0.15, "step": 0.002, "digits": 3, "color": UNCERTAINTY},
                "phi": {"value": 0, "min_value": -180, "max_value": 180, "step": 5, "digits": 0, "color": STATE},
                "arc": {"value": 120, "min_value": 20, "max_value": 360, "step": 5, "digits": 0, "color": MODEL},
            },
            notes={"ee": "distance off the surface, m", "pp": "side of the point", "aa": "span of the cameras"},
            theme="light",
        )
    )
    return (carve,)


@app.cell(hide_code=True)
def _(ObservablePlot, carve, mo):
    _v = carve.values
    vote = silhouette_vote(_v["e"], _v["arc"], _v["phi"])
    n_in, n_seen = int(vote["inside"].sum()), len(vote["inside"])
    kept = keep_point(n_in, n_seen)
    _toy = carve_setup()
    _circle = [{"x": _toy["radius"] * math.cos(t), "y": _toy["radius"] * math.sin(t)} for t in np.linspace(0, 2 * np.pi, 121)]
    _cams = [{"x": float(c[0]), "y": float(c[1]), "c": "inside the mask" if i else "outside the mask"}
             for c, i in zip(vote["cams"], vote["inside"])]
    _rays = [{"x1": float(c[0]), "y1": float(c[1]), "x2": float(vote["point"][0]), "y2": float(vote["point"][1]),
              "c": "inside the mask" if i else "outside the mask"} for c, i in zip(vote["cams"], vote["inside"])]
    _top = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["inside the mask", "outside the mask"], range: ["#147a68", "#b45b1b"] },
            x: { domain: [-1.15, 1.15], axis: null },
            y: { domain: [-1.15, 1.15], axis: null },
            marks: [
                Plot.link(rays, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "c", strokeOpacity: 0.35 }),
                Plot.line(circle, { x: "x", y: "y", stroke: "#444444", fill: "#dddddd", strokeWidth: 1.5 }),
                Plot.dot(cams, { x: "x", y: "y", fill: "c", r: 4 }),
                Plot.dot([p], { x: "x", y: "y", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"rays": _rays, "circle": _circle, "cams": _cams,
                   "p": {"x": float(vote["point"][0]), "y": float(vote["point"][1])}},
        width=320,
        height=320,
    )
    _es = np.linspace(0.0, 0.15, 61)
    _shares = [{"e": float(x), "s": silhouette_vote(float(x), _v["arc"], _v["phi"])["share"]} for x in _es]
    _curve = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 0.15], label: "distance off the surface e, m" },
            y: { domain: [0, 1.02], grid: true, label: "share of views inside the mask" },
            marks: [
                Plot.ruleY([0.8], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
                Plot.line(shares, { x: "e", y: "s", stroke: "#444444", strokeWidth: 2, curve: "step-after" }),
                Plot.dot([now], { x: "e", y: "s", fill: "#b45b1b", r: 6 }),
            ],
        })
        """,
        variables={"shares": _shares, "now": {"e": _v["e"], "s": vote["share"]}},
        width=360,
        height=320,
    )
    mo.vstack(
        [
            carve,
            mo.hstack([_top, _curve], justify="start", gap=1),
            mo.md(
                rf"""
                Top view: a round object of radius {_toy["radius"]} m, {n_seen} cameras {_toy["dist"]:.0f} m away on an arc of {_v["arc"]:.0f} degrees.
                The blue point lies {_v["e"]:.3f} m off the surface. It is inside the mask in {n_in} of {n_seen} views:
                share {vote["share"]:.2f}, so the filter {"keeps" if kept else "drops"} it. Right: the share against $e$; dashed: the 0.8 rule.
                """
            ),
        ],
        gap=0.6,
    )
    return kept, vote


@app.cell(hide_code=True)
def _(kept, mo, vote):
    _m, _s = measured(), settings()
    _r = carve_setup()["radius"]
    _e_star = _r * (1.0 / math.sin(0.4 * math.pi) - 1.0)
    mo.md(rf"""
    **Analogy.** A rumor told by one witness is weak. If 4 of 5 witnesses saw the same thing, you believe it.

    **Do.** Predict first, then drag to check:

    1. Set the arc to 360. How far off the surface can a point be and still pass?
    2. Narrow the arc to 30. Does the filter still drop the point at $e = 0.05$?
    3. Turn $\varphi$ to 90. Which cameras now see the point outside the mask?

    **Observe.** Now the share is {vote["share"]:.2f} and the point is {"kept" if kept else "dropped"}.
    With far cameras all around, the share is $\tfrac{{2}}{{\pi}}\arcsin\frac{{R}}{{R + e}}$.
    It reaches 0.8 at $e = {_e_star:.4f}$ m, about {100 * _e_star / _r:.1f} % of the radius.
    The filter has no depth test: a point hidden behind another object counts as outside in that view.

    In the kitchen run Florence-2 found both labels in {_m["found_table"]} of {_m["seg_frames"]} frames.
    The filter draws at most {_s["max_points"]:,} of the raw points (`silhouette_filter`), then the filters remove points.
    The bulldozer keeps {_m["bulldozer_kept"]:,} of {_m["bulldozer_raw"]:,} raw points: {100 * _m["bulldozer_kept"] / _s["max_points"]:.1f} % of the drawn ones.
    The table keeps {_m["table_kept"]:,} of {_m["table_raw"]:,}: {100 * _m["table_kept"] / _s["max_points"]:.1f} % of the drawn ones.
    Both counts include the robust filter after the carving (`robust_filter`).
    The bulldozer count also leaves out points within 5 mm of the table (`assets_hull`).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_carve = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_carve])
    return (check_carve,)


@app.cell(hide_code=True)
def _(check_carve, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_carve.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: IoU of a shifted and of a grown square": mo.md(r"""
            Why squares? A square has a closed form, and the box IoU of the plugin uses rectangles.
            Shift a square of side $s$ by $d \le s$: the overlap is $(s - d)\,s$, the union $2s^2 - (s - d)\,s = (s + d)\,s$ (T1).
            So $\text{IoU} = (s - d)/(s + d)$. Why does the union matter? Without it, a huge mask would score 1.
            Grow the square by $b$ on each side: the overlap is $s^2$, the union $(s + 2b)^2$.
            The tests `test_closed_forms_match_box_iou` and `test_box_iou_matches_a_pixel_count` check both.
            """),
            "Derivation: the share of views for far cameras": mo.md(r"""
            Why far cameras? Then every ray from one camera is parallel, and the silhouette is a strip of width $2R$.
            A point at distance $R + e$ from the centre lies in the strip when $\lvert\sin\alpha\rvert\,(R + e) \le R$.
            Here $\alpha$ is the angle between the point direction and the viewing direction.
            For cameras spread evenly around, $\alpha$ is uniform, and $\lvert\sin\alpha\rvert \le c$ holds for a share $\tfrac{2}{\pi}\arcsin c$.
            Why does that matter for the rule? Set the share to 0.8: $e^* = R\,(1/\sin(0.4\pi) - 1) \approx 0.05\,R$.
            The test `test_far_cameras_match_the_closed_form` checks this with 3,600 cameras far away.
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

            **Teach back.** A friend asks why the table mask may cover the bulldozer without harm.
            The friend also asks how the chain removes one bad edge pixel of one frame. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The plugin pastes masks from large to small, and the last paste wins each pixel.
            So the bulldozer, pasted after the table, takes its pixels back. The table loses only the overlap.
            A bad edge pixel becomes a 3D point off the object. Other views see that point outside the mask.
            The silhouette filter keeps a point only if 80 % of the views that see it agree. So it drops this one.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 2 and 3.
            For the box and the mask choice inside the models, read notebooks 23 and 24.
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
