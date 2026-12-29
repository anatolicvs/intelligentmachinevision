# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math

    import numpy as np

    # The boxes of the detector model of physical_ai/lesson08_synthetic_data/run.py (seed 8), after its match().
    # Digit i counts the boxes with a score from i/100 to (i+1)/100. RIGHT: true positives. WRONG: false positives.
    RIGHT = "0000000000000000000000000000000000000000010003543122415835832672563243333437627463443462246266414423"
    WRONG = "1002300000000010001010201000110000010100112010000100002301032000200001000000000000000000000000010000"
    SCORES = np.concatenate([np.repeat(np.arange(100) / 100, np.array(list(digits), int)) for digits in (RIGHT, WRONG)])
    IS_TP = np.arange(len(SCORES)) < sum(map(int, RIGHT))  # in SCORES the right boxes come first
    N_GT, IOU_MIN = 243, 0.5  # ground-truth boxes of the 50 scenes; the IoU threshold of match() in run.py
    CRATE = np.array([[215.0, 76.0, 250.0, 120.0]])  # a ground-truth box (left, top, right, bottom): labels.example_kitti
    DRAWS = np.random.default_rng(8).normal(100000.0, 600000.0, 200_000)  # the light intensities of run.py: its first draws


@app.function
def iou(a, b):
    # from physical_ai/lesson08_synthetic_data/solution.py: each box of a (N, 4) with each box of b (M, 4)
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area_a, area_b = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return w * h / (area_a[:, None] + area_b[None, :] - w * h)


@app.function
def pr_curve(scores, is_tp, n_gt):
    # same file: recall and precision at each distinct score, from the highest down. Equal scores pass together.
    order = np.argsort(-scores, kind="stable")
    s, t = scores[order], is_tp[order]
    tp, fp = np.cumsum(t), np.cumsum(~t)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    return tp[last] / n_gt, tp[last] / (tp[last] + fp[last])


@app.function
def average_precision(scores, is_tp, n_gt):
    # same file: AP as a step sum, the recall gain times the precision at each threshold
    recall, precision = pr_curve(scores, is_tp, n_gt)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


@app.function
def audit(dist):
    # same file, the kinds "normal" and "uniform": closed-form facts of one distribution of a randomizer
    if dist["kind"] == "normal":
        mean, std = dist["mean"], dist["std"]
        negative = 0.5 * math.erfc(mean / (std * math.sqrt(2.0)))
    else:
        low, high = dist["low"], dist["high"]
        mean, std = 0.5 * (low + high), (high - low) / math.sqrt(12.0)
        negative = min(1.0, max(0.0, -low / (high - low))) if high > low else float(low < 0)
    return {"mean": mean, "std": std, "negative_share": negative, "constant": std == 0.0}


@app.function
def course_numbers():
    # Numbers that the lesson measured: name -> (results file, key, value as the text shows it)
    f, audited, resets = "physical_ai/lesson08_synthetic_data/figures/results.json", "randomizer.audit.", "randomizer.resets."
    return {
        "scenes": (f, "labels.scenes", 50), "objects": (f, "ap.n_gt", 243), "boxes": (f, "ap.model.detections", 253),
        "right": (f, "ap.model.true_positives", 216), "ap": (f, "ap.model.ap", 0.862), "ap_over_iou": (f, "ap.map.mean", 0.493),
        "precision": (f, "ap.model.at_threshold_0_5.precision", 0.930), "recall": (f, "ap.model.at_threshold_0_5.recall", 0.819),
        "cautious": (f, "ap.cautious.detections", 76), "cautious_ap": (f, "ap.cautious.ap", 0.313),
        "light_mean": (f, audited + "light_intensity.mean", 100000), "light_std": (f, audited + "light_intensity.std", 600000),
        "negative": (f, audited + "light_intensity.negative_share", 0.4338), "scale": (f, audited + "object_scale.mean", 0.01),
        "drawn": (f, "randomizer.monte_carlo.negative_intensity_share", 0.4328), "resets": (f, resets + "per_env.resets", 4000),
        "r_env": (f, resets + "per_env.pearson_r", 0.023), "r_call": (f, resets + "per_call.pearson_r", 1.0),
    }


@app.function
def test_iou_equals_the_closed_forms():
    w = CRATE[0, 2] - CRATE[0, 0]
    for d in (0, 5, w / 3, 20, w):  # second way: a box of width w, shifted by d, has the IoU (w - d) / (w + d)
        assert np.isclose(iou(CRATE + [d, 0, d, 0], CRATE)[0, 0], (w - d) / (w + d))
    b = np.array([[0, 0, 2, 2], [1, 0, 3, 2], [2, 0, 4, 2], [5, 5, 6, 6]], float)  # test_ex3_iou_closed_forms of the lesson
    assert np.allclose(iou(b[:1], b), [[1, 1 / 3, 0, 0]], atol=1e-15)


@app.function
def test_the_boxes_give_the_numbers_of_the_lesson():
    cn, at = {k: v[2] for k, v in course_numbers().items()}, SCORES >= 0.5
    assert (len(SCORES), IS_TP.sum(), N_GT) == (cn["boxes"], cn["right"], cn["objects"])
    assert abs(average_precision(SCORES, IS_TP, N_GT) - cn["ap"]) < 5e-4
    assert abs(IS_TP[at].mean() - cn["precision"]) < 5e-4 and abs(IS_TP[at].sum() / N_GT - cn["recall"]) < 5e-4
    sure = IS_TP & (SCORES >= 0.8)  # the cautious detector of run.py: only the right boxes with a score of 0.8 or more
    assert sure.sum() == cn["cautious"] and abs(average_precision(SCORES[sure], IS_TP[sure], N_GT) - cn["cautious_ap"]) < 5e-4
    assert np.isclose(average_precision(np.linspace(0.9, 0.5, 5), np.ones(5, bool), 10), 0.5)  # the lesson: 5 right boxes, 10 objects


@app.function
def test_the_audit_equals_the_lesson_and_its_draws():
    cn = {k: v[2] for k, v in course_numbers().items()}
    light = audit({"kind": "normal", "mean": cn["light_mean"], "std": cn["light_std"]})
    assert abs(light["negative_share"] - cn["negative"]) < 5e-5 and not light["constant"]
    assert abs(np.mean(DRAWS < 0) - cn["drawn"]) < 5e-5  # second way: the 200,000 draws of the lesson
    assert audit({"kind": "uniform", "low": cn["scale"], "high": cn["scale"]})["constant"]
    assert np.isclose(audit({"kind": "uniform", "low": -1.0, "high": 3.0})["negative_share"], 0.25)  # from the lesson's tests


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    cn = {k: v[2] for k, v in course_numbers().items()}
    shift = mo.ui.anywidget(TangleLatex(
        latex=r"\mathrm{IoU} = \frac{\text{area of the overlap}}{\text{area of the union}}, \qquad \text{shift} = \note{d}{\tangle{d}}",
        parameters={"d": {"value": 4, "min_value": 0, "max_value": 35, "step": 1, "digits": 0, "color": "#b45b1b"}},
        notes={"d": "pixels to the right"}, theme="light"))
    mo.vstack([mo.md(rf"""
    # Average precision and the audit of a randomizer

    A robot finds objects in its camera picture with an object detector: a box and a score for each object.
    Its training pictures can come from a program: a randomizer draws each scene, and a renderer makes the picture.
    This chapter measures the detector with the average precision (AP). Then it checks the randomizer: the audit.
    Functions and numbers come from [`physical_ai/lesson08_synthetic_data/`](../../physical_ai/lesson08_synthetic_data/README.md).

    ## 1. Is a box right? Intersection over union

    The lesson renders {cn["scenes"]} scenes of crates and balls. Each object has a ground-truth box: the true box around its pixels.
    The intersection over union (IoU) compares a detected box with it (lesson, Ex 3).
    A detected box is right, a true positive, when the IoU reaches {IOU_MIN}.
    """), shift, mo.md(f"""
    The blue box is a crate of the lesson, {CRATE[0, 2] - CRATE[0, 0]:.0f} pixels wide. The green box is a detection of the same size.
    How far can the detection shift before it counts as wrong: half of the width? Decide, then drag the shift.
    """)])
    return ObservablePlot, TangleLatex, cn, mo, shift


@app.cell(hide_code=True)
def _(ObservablePlot, mo, shift):
    _found = CRATE + [shift.values["d"], 0, shift.values["d"], 0]
    _iou = iou(_found, CRATE)[0, 0]
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, marginLeft: 55, marginBottom: 45, style: { fontSize: "15px" },
            x: { domain: [209, 291], label: "pixel column" },
            y: { domain: [124, 72], label: "pixel row" },
            marks: [
                Plot.rect(overlap, { ...box, fill: "#147a68", fillOpacity: 0.3 }),
                Plot.rect(crate, { ...box, stroke: "#246bce", strokeWidth: 3.5 }),
                Plot.rect(found, { ...box, stroke: "#147a68", strokeWidth: 3.5, strokeDasharray: "9,6" }),
            ],
        })
        """, variables={"crate": CRATE.tolist(), "found": _found.tolist(), "overlap": [[_found[0, 0], *CRATE[0, 1:]]],
                        "box": {"x1": "0", "y1": "1", "x2": "2", "y2": "3"}}, width=620, height=410)
    mo.vstack([_plot, mo.md(f"IoU = **{_iou:.2f}**. The detection counts as **{'right' if _iou >= IOU_MIN else 'wrong'}**.")])
    return


@app.cell(hide_code=True)
def _(TangleLatex, mo):
    _w = CRATE[0, 2] - CRATE[0, 0]
    _half = iou(CRATE + [_w / 2, 0, _w / 2, 0], CRATE)[0, 0]
    threshold = mo.ui.anywidget(TangleLatex(
        latex=r"P = \frac{\text{right}}{\text{reported}}, \qquad R = \frac{\text{right}}{\text{objects}}, \qquad "
              r"\text{score} \ge \note{t}{\tangle{t}}",
        parameters={"t": {"value": 0.5, "min_value": 0.0, "max_value": 0.95, "step": 0.01, "digits": 2, "color": "#a23b78"}},
        notes={"t": "score threshold"}, theme="light"))
    mo.vstack([mo.accordion({"Answer": mo.md(rf"""
    No: one third of the width. For a box of width $w$ and a shift $d$, the IoU is $(w - d)/(w + d)$.
    It is {IOU_MIN} at $d = w/3$, here {_w / 3:.1f} pixels. At half of the width it is {_half:.2f}.
    The `match` function of the lesson gives each ground-truth box to one detection only, the best score first.
    A second box on the same object counts as wrong.
    """)}), mo.md(rf"""
    ## 2. From the scores to a curve, from the curve to one number

    The lesson runs a detector model on its scenes. It is a model with known behavior, not a network.
    It gives {len(SCORES)} boxes for {N_GT} objects, and {IS_TP.sum()} boxes are right.
    A score threshold decides which boxes the detector reports. The precision $P$ and the recall $R$ follow.
    """), threshold, mo.md(rf"""
    Recall divides by all objects, also by the ones that no box found.
    Each threshold gives one point $(R_k, P_k)$ of the precision-recall curve.
    The average precision is the area below this curve, as a step sum (lesson, Ex 3):

    $$\mathrm{{AP}} = \sum_k \big(R_k - R_{{k-1}}\big)\,P_k, \qquad R_0 = 0.$$

    The full list has the AP {average_precision(SCORES, IS_TP, N_GT):.3f}.
    A cautious detector reports only boxes with a score of 0.8 or more. Nearly all of them are right.
    Is its AP higher? Decide, then drag the threshold to 0.8.
    """)])
    return (threshold,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, threshold):
    _keep = SCORES >= threshold.values["t"]
    _all, _kept = (np.c_[np.r_[0.0, r], np.r_[p[0], p]].tolist()
                   for r, p in (pr_curve(SCORES, IS_TP, N_GT), pr_curve(SCORES[_keep], IS_TP[_keep], N_GT)))
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, marginLeft: 55, marginBottom: 45, style: { fontSize: "15px" },
            x: { domain: [0, 1], label: "recall" },
            y: { domain: [0, 1.03], grid: true, label: "precision" },
            marks: [
                Plot.areaY(kept, { x: "0", y: "1", curve: "step-before", fill: "#246bce", fillOpacity: 0.25 }),
                Plot.line(all, { curve: "step-before", stroke: "#666666", strokeWidth: 2.5, strokeDasharray: "6,5" }),
                Plot.line(kept, { curve: "step-before", stroke: "#246bce", strokeWidth: 3.5 }),
                Plot.dot([kept[kept.length - 1]], { fill: "#246bce", r: 8 }),
            ],
        })
        """, variables={"all": _all, "kept": _kept}, width=620, height=340)
    mo.vstack([_plot, mo.md(
        f"The detector reports {_keep.sum()} boxes, and {IS_TP[_keep].sum()} are right: precision "
        f"**{IS_TP[_keep].mean():.3f}**, recall **{IS_TP[_keep].sum() / N_GT:.3f}**. The blue area is its AP: "
        f"**{average_precision(SCORES[_keep], IS_TP[_keep], N_GT):.3f}**. The dashed curve is the full list.")])
    return


@app.cell(hide_code=True)
def _(TangleLatex, cn, mo):
    _keep = SCORES >= 0.8
    spread = mo.ui.anywidget(TangleLatex(
        latex=r"P(I < 0) = \Phi(-\mu / \sigma), \qquad \mu = 1 \cdot 10^5, \qquad \sigma = \note{s}{\tangle{s}} \cdot 10^5",
        parameters={"s": {"value": 6.0, "min_value": 0.2, "max_value": 8.0, "step": 0.1, "digits": 1, "color": "#b45b1b"}},
        notes={"s": "spread of the draws"}, theme="light"))
    mo.vstack([mo.accordion({"Answer": mo.md(rf"""
    No. At 0.8 the precision is {IS_TP[_keep].mean():.3f}, but the recall is only {IS_TP[_keep].sum() / N_GT:.3f}.
    Its curve ends at this recall, and so does its area: the AP is {average_precision(SCORES[_keep], IS_TP[_keep], N_GT):.3f}.
    So AP is an area, not the share of right boxes. Ask for precision and recall at the threshold of use.
    The cautious detector of the lesson keeps only its right boxes from 0.8 up: {cn["cautious"]} boxes with the AP {cn["cautious_ap"]}.
    A stricter IoU threshold lowers the AP too, because more boxes count as wrong.
    Over the IoU thresholds 0.50, 0.55, ..., 0.95 of `map_over_iou`, the mean AP of this detector is {cn["ap_over_iou"]}.
    """)}), mo.md(rf"""
    ## 3. Audit the randomizer: can a draw be impossible?

    A randomizer is a set of probability distributions. They set the positions, lights and colors of each scene.
    You can check each distribution in closed form before you render one picture (lesson, Ex 1).
    Three questions find most faults. Can a draw take an impossible value? Does the draw vary at all? Who shares a draw?
    An NVIDIA course page draws the light intensity $I$ from a normal distribution.
    Its mean is $\mu$ = {cn["light_mean"]} and its standard deviation is $\sigma$ = {cn["light_std"]}.
    """), spread, mo.md(r"""
    $\Phi(z)$ is the share of the standard normal distribution below $z$: its cumulative distribution function.
    The mean is positive. Which $\sigma$ leaves fewer than 1 negative draw in 100? Decide, then drag $\sigma$ down.
    """)])
    return (spread,)


@app.cell(hide_code=True)
def _(ObservablePlot, cn, mo, spread):
    _s = spread.values["s"]
    _draws = 1.0 + _s * (DRAWS - cn["light_mean"]) / cn["light_std"]  # the same random numbers with this σ, in units of 10^5
    _count, _edge = np.histogram(_draws, bins=80, range=(-20, 20))
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, marginLeft: 70, marginBottom: 45, style: { fontSize: "15px" },
            x: { domain: [-20, 20], label: "light intensity I, in units of 100000" },
            y: { label: "draws", tickFormat: "s" },
            marks: [
                Plot.rectY(bins, { x1: "0", x2: "1", y: "2", fill: (d) => (d[1] <= 0 ? "#b45b1b" : "#147a68"), insetLeft: 0.5 }),
                Plot.ruleX([0], { stroke: "#444444", strokeWidth: 2 }),
            ],
        })
        """, variables={"bins": np.c_[_edge[:-1], _edge[1:], _count].tolist()}, width=620, height=300)
    _share = audit({"kind": "normal", "mean": 1.0, "std": _s})["negative_share"]
    mo.vstack([_plot, mo.md(
        f"Closed form: **{100 * _share:.2f} %** of the draws are negative, the orange part. "
        f"Of {len(_draws):,} draws with this $\\sigma$, seed of the lesson: **{100 * np.mean(_draws < 0):.2f} %**.")])
    return


@app.cell(hide_code=True)
def _(cn, mo):
    _share = {k: 100 * audit({"kind": "normal", "mean": 1.0, "std": k / 10})["negative_share"] for k in range(2, 81)}  # σ in tenths
    _ok = max(k for k, share in _share.items() if share < 1)  # the largest σ of the control with less than 1 in 100
    _scale = audit({"kind": "uniform", "low": cn["scale"], "high": cn["scale"]})
    mo.vstack([mo.accordion({"Answer": mo.md(rf"""
    $\sigma = {_ok / 10} \cdot 10^5$ or less. There the share is {_share[_ok]:.1f} %, and one step higher it is {_share[_ok + 1]:.1f} %.
    The share depends only on $\mu / \sigma$. The values of the page give {100 * cn["negative"]:.2f} %.
    The page does not say what the renderer does with a negative light.
    """)}), mo.md(rf"""
    The other two questions need no drag (lesson, Ex 1).

    Does the draw vary at all? The pages draw the object scale uniformly from {cn["scale"]} to {cn["scale"]}.
    `audit` returns the standard deviation {_scale["std"]:.0f}: this scale is a constant.

    Who shares a draw? A training runs many copies of the scene at the same time: the parallel environments.
    At a reset, the start of a new episode, each environment can get its own draw. Or all share one draw for each call.
    Over {cn["resets"]} resets, two environments then correlate with r = {cn["r_env"]} or with r = {cn["r_call"]}.
    A histogram checks each parameter alone, so it passes in both cases. Check the joint draws too.
    The [`exercise.py`](../../physical_ai/lesson08_synthetic_data/exercise.py) of the lesson asks you to write these functions.
    """)])
    return


if __name__ == "__main__":
    app.run()
