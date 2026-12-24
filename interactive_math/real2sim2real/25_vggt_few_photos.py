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
def wall():
    """The wall of section 1: 30 places in a row, each with one of 5 tile kinds. So every kind shows up several times."""
    return np.random.default_rng(4).integers(0, 5, 30)


@app.function
def mixers():
    """Fixed random parts of the toy network: a look for each tile kind, and two turns that mark 'left of me' and 'right of me'."""
    rng = np.random.default_rng(0)
    kinds = rng.standard_normal((5, 48))
    left, right = (np.linalg.qr(rng.standard_normal((48, 48)))[0] for _ in range(2))
    return kinds / np.linalg.norm(kinds, axis=1, keepdims=True), left, right


@app.function
def tokens(first, noise, rounds, seed):
    """The tokens of a photo that shows the wall places first ... first + 23: one unit vector of 48 numbers for each patch.

    `noise` is the length of the random change of each look, compared with the look itself.
    In each of the `rounds`, a patch adds what its left and its right neighbour hold (the edge of the photo has none).
    """
    kinds, left, right = mixers()
    rng = np.random.default_rng(seed)
    x = kinds[wall()[first:first + 24]] + noise * rng.standard_normal((24, 48)) / math.sqrt(48)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    for _ in range(rounds):
        from_left, from_right = np.zeros_like(x), np.zeros_like(x)
        from_left[1:], from_right[:-1] = x[:-1] @ left, x[1:] @ right
        x = x + 0.7 * (from_left + from_right)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return x


@app.function
def look_across(a, b, sharpness):
    """Attention weights of the patches of photo A (rows) on the patches of photo B (columns): softmax(sharpness * a . b)."""
    s = sharpness * a @ b.T
    w = np.exp(s - s.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


@app.function
def match_scores(weights, shift=6):
    """Photo B starts `shift` places later than photo A, so patch i of A shows the same place as patch i - shift of B.

    Returns the share of patches whose largest weight is on the right patch, and the mean weight on the right patch.
    """
    i = np.arange(shift, len(weights))
    return float(np.mean(np.argmax(weights[i], axis=1) == i - shift)), float(np.mean(weights[i, i - shift]))


@app.function
def measured_matches():
    """VGGT-1B on 39 photo sets of ETH3D: share of right matches in the best head of each of the 24 global blocks.

    Source: integrations/vggt/results/summary.json, part "inside". Second value: the same share for the DINOv2 tokens
    at the input. Third value: the share of a blind guess.
    """
    best = [0.034, 0.050, 0.032, 0.020, 0.016, 0.063, 0.028, 0.017, 0.024, 0.070, 0.234, 0.301,
            0.329, 0.375, 0.403, 0.403, 0.312, 0.075, 0.012, 0.029, 0.014, 0.101, 0.027, 0.034]
    return best, 0.246, 0.010


@app.function
def camera_point(centre, heading, u, depth):
    """The place of a pixel in a room seen from above: P = C + d R K^-1 (u, 1).

    `u` is the pixel after K^-1: metres to the right for each metre of depth. The depth runs along the viewing direction.
    """
    forward = np.array([math.sin(heading), math.cos(heading)])
    right = np.array([math.cos(heading), -math.sin(heading)])
    return np.asarray(centre, dtype=float) + depth * (u * right + forward)


@app.function
def two_photos(turn_deg, depth_percent):
    """Two cameras see one point of an object. The network gets camera 2 wrong by a turn, and its depth by some percent.

    All lengths are in units of the network. Returns the centres of the cameras and the point that each photo gives.
    """
    c1, c2, point = np.array([0.0, 0.0]), np.array([0.7, 0.05]), np.array([0.3, 0.95])
    heading1, heading2 = 0.1, -0.5
    seen = []
    for c, h in ((c1, heading1), (c2, heading2)):
        d = point - c
        depth = d @ [math.sin(h), math.cos(h)]
        seen.append((d @ [math.cos(h), -math.sin(h)] / depth, depth))
    p1 = camera_point(c1, heading1, *seen[0])
    p2 = camera_point(c2, heading2 + math.radians(turn_deg), seen[1][0], seen[1][1] * (1 + depth_percent / 100))
    return c1, c2, p1, p2


@app.function
def rendered_sets():
    """The 18 VGGT runs on photos of a rendered table: (capture, photos, draw, agreement in percent, result).

    Source: real2sim2real/results/photos_to_pick.json. "right": the path is within 5 cm of the truth. "wrong": it is not.
    "walk": the plugin stopped the run, so no path was saved. A draw is a part of the camera path with its own textures.
    """
    side = [(5, 0, 60, "wrong"), (5, 1, 100, "right"), (5, 2, 100, "right"), (9, 0, 58, "wrong"), (9, 1, 100, "right"),
            (9, 2, 100, "right"), (17, 0, 63, "wrong"), (17, 1, 100, "right"), (17, 2, 100, "right")]
    walk = [(5, 0, 0), (5, 1, 20), (5, 2, 0), (9, 0, 11), (9, 1, 0), (9, 2, 8), (17, 0, 2), (17, 1, 4), (17, 2, 23)]
    return [("one side", *s) for s in side] + [("walk", *w, "walk") for w in walk]


@app.function
def second_look_counts():
    """194 photo sets of ETH3D and Mip-NeRF 360: (wrong sets, stopped wrong sets, right sets, stopped right sets).

    Source: integrations/vggt/results/summary.json, part "second_look". Wrong means a camera score AUC@30 below 0.5.
    """
    return 26, 15, 168, 5


@app.function
def wrong_among_passed(share_wrong, caught, false_stop):
    """The share of wrong sets among those that pass the check."""
    wrong, right = share_wrong * (1 - caught), (1 - share_wrong) * (1 - false_stop)
    return wrong / (wrong + right) if wrong + right > 0 else 0.0


@app.function
def few_photo_scores():
    """Camera score AUC@30, mean over the scenes: (dataset, photos, COLMAP, VGGT with refinement).

    Source: integrations/vggt/results/summary.json, part "few": 13 scenes of ETH3D and 7 of Mip-NeRF 360.
    """
    return [("ETH3D", 3, 0.12, 0.64), ("ETH3D", 5, 0.18, 0.68), ("ETH3D", 10, 0.29, 0.76), ("ETH3D", 20, 0.58, 0.84),
            ("Mip-NeRF 360", 3, 0.05, 0.86), ("Mip-NeRF 360", 5, 0.17, 0.91), ("Mip-NeRF 360", 10, 0.19, 0.95),
            ("Mip-NeRF 360", 20, 0.45, 0.95)]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What are the two kinds of attention in VGGT, and what does each one do?",
         "The frame block mixes the patches of one photo. The global block mixes the patches of all photos. The two take turns, 24 times."),
        ("Why does a patch look around in its own photo before it looks across to another photo?",
         "Many patches look alike. The neighbours make a patch unique, and only a unique patch has one right partner."),
        ("Where in VGGT do the matches between photos appear?",
         "In the middle: the global blocks 11 to 17 of 24. The best head finds the right patch in 40 % of the cases."),
        ("How do a camera and a depth map give a 3D point?",
         "P = C + d R K^-1 (u, v, 1). Start at the camera centre and walk along the ray of the pixel, as far as the depth says."),
        ("Why can VGGT not tell you metres?",
         "A scene and a copy of double size give the same photos. The network answers in its own unit. One measured length fixes it."),
        ("What does the second look compare?",
         "Two passes with a different reference photo. For each pair of photos, it compares how the two cameras stand to each other."),
        ("A check catches 58 % of the wrong results and stops 3 % of the right ones. 13 % are wrong. What share of the passed ones is wrong?",
         "About 6 %: 11 of 174 photo sets. A passed check halves the doubt here. It does not remove it."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Softmax weights sum to 1",
         "The softmax turns a row of scores into weights between 0 and 1 with the sum 1. The largest score gets the largest weight."),
        ("T2", "A pixel is a ray",
         "A camera with a known position, orientation and focal length turns each pixel into one ray. The depth picks one point on it."),
        ("T3", "Size does not show in photos",
         "If a scene and all camera positions grow by the same factor, every photo stays the same."),
        ("T4", "Moving the origin changes no distance",
         "The position of camera 2 as seen from camera 1 does not depend on the choice of the world axes."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "Matches by attention across photos", ["T1"]),
        ("P", "Points from camera and depth", ["M", "T2"]),
        ("S", "One length gives the metres", ["P", "T3"]),
        ("L", "Second look with another reference", ["M", "T4"]),
        ("G", "Use the cameras or stop", ["S", "L"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "A softmax gives the weights 0.7 and 0.2 to two of three entries. What does the third one get?",
         "0.1", ["0.3", "0.9"],
         "The weights sum to 1 (T1). If this was new, read [Attention](../learning/05_attention.py)."),
        ("footing", "COLMAP looks for the same corner in two photos. What does it compare?",
         "The SIFT descriptors", ["The pixel positions", "The depth maps"],
         "Each corner gets 128 numbers that describe its surroundings. "
         "If this was new, read [COLMAP](21_colmap_sfm.py)."),
        (1, "Ten patches of photo B look exactly like your patch in photo A. How does attention split its weight, without neighbours?",
         "0.1 on each of them", ["1 on the right one", "0 on all of them"],
         "Equal scores get equal weights, and they sum to 1 (T1). Nothing marks the right one until the neighbours count."),
        (1, "You forbid the exchange between the photos and keep all weights of VGGT. What happens to the camera score of 0.76?",
         "It falls to 0.01", ["It falls to 0.50", "It stays at 0.76"],
         "One photo alone says nothing about where the other camera stood. We measured this on 39 photo sets of ETH3D."),
        (2, "The camera is turned by 1 degree too much. The object is 2 m away. How far off is its point?",
         "About 3.5 cm", ["About 0.35 cm", "About 35 cm"],
         "One degree is 0.0175 rad, and 2 m times 0.0175 is 3.5 cm. The error grows with the distance."),
        (2, "VGGT says that a table is 0.5 units wide. You measure 1.20 m. How long is one unit?",
         "2.4 m", ["0.6 m", "1.7 m"],
         "1.20 m / 0.5 = 2.4 m. The same factor holds for every length of this scene (T3)."),
        (3, "You run the network again with photo 9 as the reference. Which quantity must stay the same for a right result?",
         "How two cameras stand to each other", ["The position of each camera in the world", "The first row of each camera matrix"],
         "The reference photo sets the world axes. The way from one camera to the other does not depend on them (T4)."),
        (4, "The check stops 15 of 26 wrong sets. How many wrong sets reach the next stage?",
         "11 of 26", ["15 of 26", "0 of 26"],
         "26 - 15 = 11. They look as complete as the right ones, so look at the splat as well."),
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
def test_weights_are_a_softmax():
    a, b = tokens(0, 0.5, 1, 1), tokens(6, 0.5, 1, 2)
    w = look_across(a, b, 9.0)
    assert np.allclose(w.sum(axis=1), 1.0) and np.all(w > 0)
    # Second way: write out one entry of the softmax with plain Python sums.
    s = [9.0 * sum(float(p) * float(q) for p, q in zip(a[7], b[j])) for j in range(24)]
    assert abs(w[7, 3] - math.exp(s[3]) / sum(math.exp(v) for v in s)) < 1e-12


@app.function
def test_neighbours_make_a_patch_unique():
    # Without noise and without neighbours, all patches of one kind share the weight: 1 / (number of this kind in photo B).
    kinds = wall()
    w = look_across(tokens(0, 0.0, 0, 1), tokens(6, 0.0, 0, 2), 400.0)
    for i in range(6, 24):
        assert abs(w[i, i - 6] - 1 / np.sum(kinds[6:30] == kinds[i])) < 1e-6
    # With noise, more looks around raise the share of right matches: mean over 40 seeded pairs of photos.
    share = [np.mean([match_scores(look_across(tokens(0, 0.5, r, 2 * s), tokens(6, 0.5, r, 2 * s + 1), 20.0))[0]
                      for s in range(40)]) for r in (0, 1, 2)]
    assert share[0] < 0.35 and share[1] > 0.75 and share[2] > share[1]


@app.function
def test_a_blind_guess_and_the_measured_curve():
    best, dino, chance = measured_matches()
    assert len(best) == 24 and max(best) == 0.403 and [k + 1 for k, v in enumerate(best) if v > dino] == [12, 13, 14, 15, 16, 17]
    assert best[10] < dino and chance < min(best)


@app.function
def test_exact_answers_meet_in_one_point():
    c1, c2, p1, p2 = two_photos(0.0, 0.0)
    assert np.allclose(p1, p2) and np.allclose(p1, [0.3, 0.95])
    # The law of cosines gives the gap a second way: two walks of length r and q r, with the angle e between them.
    r = float(np.linalg.norm(p1 - c2))
    for turn, depth in ((3, 2), (-8, 0), (0, 10), (10, -10)):
        q, e = 1 + depth / 100, math.radians(turn)
        gap = float(np.linalg.norm(np.subtract(*two_photos(turn, depth)[2:])))
        assert abs(gap - r * math.sqrt(1 + q * q - 2 * q * math.cos(e))) < 1e-12


@app.function
def test_rendered_sets_and_counts():
    rows = rendered_sets()
    assert len(rows) == 18 and sum(r[4] == "wrong" for r in rows) == 3 and {r[2] for r in rows if r[4] == "wrong"} == {0}
    assert sum(r[3] < 50 for r in rows) == 9 and all(r[3] == 100 for r in rows if r[4] == "right")
    wrong, caught, right, stopped = second_look_counts()
    assert wrong + right == 194
    direct = (wrong - caught) / (wrong - caught + right - stopped)
    assert abs(wrong_among_passed(wrong / 194, caught / wrong, stopped / right) - direct) < 1e-12 and abs(direct - 11 / 174) < 1e-12
    assert wrong_among_passed(0.0, 0.5, 0.1) == 0.0 and wrong_among_passed(0.0, 0.0, 1.0) == 0.0


@app.function
def test_quiz_answers():
    assert abs(1 - 0.7 - 0.2 - 0.1) < 1e-12
    assert abs(200 * math.radians(1.0) - 3.5) < 0.05 and abs(1.20 / 0.5 - 2.4) < 1e-12
    assert second_look_counts()[0] - second_look_counts()[1] == 11
    assert abs(wrong_among_passed(0.13, 0.58, 0.03) - 0.06) < 0.005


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
    # VGGT: cameras and depth from a few photos

    You take five photos of a kitchen counter and want a robot to work there in simulation. First you need to know where the camera stood.
    COLMAP looks for the same corners in several photos. With five photos from different sides, it finds too few of them and gives up.
    VGGT is a neural network for this job. It reads all photos at once and answers in one pass: the cameras and a depth for each pixel.
    This notebook shows how the photos exchange information, how to get points and metres, and when to distrust the answer.

    | Where this idea lives in the repository | File |
    |---|---|
    | The model as plain functions, and a lesson with real photos | [`integrations/vggt/`](../../integrations/vggt/README.md) |
    | The stage of the pipeline, with the second look | [`poses_vggt.py`](../../real2sim2real/plugins/poses_vggt.py) |
    | All measured numbers of this notebook | [`summary.json`](../../integrations/vggt/results/summary.json) |

    | Term | Meaning |
    |---|---|
    | patch | A square of 14 x 14 pixels. The network turns each patch into a list of 1024 numbers, a token |
    | reference photo | The first photo. Its camera is the origin of the result |
    | depth | How far a point lies in front of the camera, along the viewing direction |

    Source: Wang et al., VGGT: Visual Geometry Grounded Transformer, CVPR 2025, [arXiv 2503.11651](https://arxiv.org/abs/2503.11651).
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
    ## 1. Look around, then look across

    To place two cameras, you must know which patches of the two photos show the same place.
    VGGT finds them with attention. A patch of photo A compares its token $a_i$ with every token $b_j$ of photo B.
    The softmax turns the scores into weights (T1). A large weight says: this could be the same place.

    One thing goes wrong at once. A tiled wall has the same tile in many places, and all of them get a large weight.
    So VGGT takes turns. A frame block lets each patch look around in its own photo. Then a global block looks across all photos.
    After the first step a token means "a blue tile, with a red one to its left". That is much rarer than a blue tile.

    Our toy is a wall with 30 places and only 5 kinds of tiles. Photo A shows the places 0 to 23, photo B the places 6 to 29.
    The number $r$ counts the frame blocks before the look across.
    Predict before you drag: how many right matches do you get with $r = 0$?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    across = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"w_{ij} &= \frac{e^{\beta\,a_i\cdot b_j}}{\sum_k e^{\beta\,a_i\cdot b_k}},\qquad \beta = \note{bb}{\tangle{beta}} \\[6pt]"
                r"r &= \note{rr}{\tangle{r}},\qquad \text{noise} = \note{ss}{\tangle{s}}"
                r"\end{aligned}"
            ),
            parameters={
                "beta": {"value": 12, "min_value": 0, "max_value": 40, "step": 1, "digits": 0, "color": WEIGHT},
                "r": {"value": 0, "min_value": 0, "max_value": 3, "step": 1, "digits": 0, "color": MODEL},
                "s": {"value": 0.5, "min_value": 0.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={"bb": "sharpness", "rr": "looks around", "ss": "change between the photos"},
            theme="light",
        )
    )
    return (across,)


@app.cell(hide_code=True)
def _(ObservablePlot, across, mo):
    _r, _s, _beta = int(across.values["r"]), across.values["s"], across.values["beta"]
    _w = look_across(tokens(0, _s, _r, 1), tokens(6, _s, _r, 2), _beta)
    _share, _mean = match_scores(_w)
    _many = np.mean([match_scores(look_across(tokens(0, _s, _r, 2 * k), tokens(6, _s, _r, 2 * k + 1), 1.0))[0] for k in range(30)])
    across_map = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, aspectRatio: 1,
            x: { domain: [0, 24], label: "patch of photo B" }, y: { domain: [24, 0], label: "patch of photo A" },
            color: { type: "linear", scheme: "purples", domain: [0, 1], clamp: true, legend: true, label: "weight" },
            marks: [
                Plot.raster(z, { width: 24, height: 24, x1: 0, x2: 24, y1: 0, y2: 24, imageRendering: "pixelated" }),
                Plot.line([[0, 6], [18, 24]], { stroke: "#147a68", strokeWidth: 1, strokeDasharray: "2,4" }),
                Plot.frame({ stroke: "#888888" }),
            ],
        })
        """,
        variables={"z": [round(float(v), 3) for v in _w.ravel()]},
        width=430,
        height=430,
    )
    mo.vstack(
        [
            across,
            across_map,
            mo.md(rf"""
            Each row is one patch of photo A, and the row shows where it looks in photo B. Dark means a large weight.
            The dashed line marks the right partners. The rows 0 to 5 show places that photo B does not see.

            Largest weight on the right patch: **{_share * 100:.0f} %** of the 18 shared patches. Mean weight on the right patch: {_mean:.2f}.
            Over 30 other pairs of photos with your $r$ and your noise, the share is {_many * 100:.0f} %.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Analogy.** You look for one word in a book, and the word is "the". You will find it on every page. Look for the whole sentence instead.

    **Do.** Predict first, then drag to check:

    1. Keep $r = 0$ and raise $\beta$ to 40. Do the wrong spots go away?
    2. Set $r = 1$, then 2. What happens to the spots beside the dashed line?
    3. Set $r = 3$ and raise the noise to 2. Does looking around still help?

    **Observe.** A larger $\beta$ makes each choice sharper. It cannot tell two equal tiles apart, so it only makes wrong matches look sure.
    One look around makes most patches unique, and a single diagonal stays.
    The rows at the top have no partner. The softmax gives them weights all the same, since each row must sum to 1.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _best, _dino, _chance = measured_matches()
    measured_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "global block", domain: [1, 24], ticks: [1, 4, 8, 12, 16, 20, 24], tickFormat: d => String(d) },
            y: { label: "right matches, %", domain: [0, 45], grid: true },
            marks: [
                Plot.ruleY([dino], { stroke: "#147a68", strokeDasharray: "4,4" }),
                Plot.text([[2, dino]], { text: ["DINOv2 tokens at the input"], dy: -8, textAnchor: "start", fill: "#147a68" }),
                Plot.line(rows, { x: "k", y: "v", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(rows, { x: "k", y: "v", fill: "#a23b78", r: 3 }),
            ],
        })
        """,
        variables={"rows": [{"k": k, "v": 100 * v} for k, v in enumerate(_best, start=1)], "dino": 100 * _dino},
        width=640,
        height=250,
    )
    mo.vstack(
        [
            mo.md(r"""
            ### The same question to the real network

            Does VGGT work like the toy? We took 39 photo sets of ETH3D, where a laser scanner measured the true geometry.
            For each of the 24 global blocks we asked: how often does the largest weight sit on the right patch?
            """),
            measured_plot,
            mo.md(rf"""
            Pink: the best of the 16 attention heads in each block. A blind guess is right in {100 * _chance:.0f} % of the cases.
            The matches appear in the middle of the network, with a peak of {100 * max(_best):.0f} % in the blocks 15 and 16.
            In the first ten blocks the tokens are not ready yet. After block 17 the best head no longer looks for the same place.

            Then we let each global block see one photo only and kept all weights. The camera score fell from 0.76 to 0.01.
            So the exchange between the photos carries the answer. No photo alone knows where the other camera stood.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    check_across = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_across])
    return (check_across,)


@app.cell(hide_code=True)
def _(check_across, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_across.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. From a camera and a depth to a point in metres

    VGGT writes nine numbers for each camera. Three give the position, four the orientation and two the field of view.
    It also writes one depth for each pixel. Together they place every pixel in the room (T2).
    Start at the camera centre $C$. Then walk along the ray of the pixel, as far as the depth $d$ says.

    Here are two cameras from above. Both see the same corner of a box. The answer for camera 1 is right.
    You choose the errors of camera 2. The two points should fall together, and the gap between them shows how well they do.

    One thing is missing: metres. A doll house and a real house can give the same photos (T3). So VGGT answers in its own unit.
    That unit was between 1.9 m and 22.7 m long in the scenes of ETH3D.
    Predict before you drag: what changes in the picture if you double the unit?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    gap = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"P &= C + d\;R\,K^{-1}\,(u, v, 1)^\top,\qquad 1\ \text{unit} = \note{mm}{\tangle{m}}\ \text{m} \\[6pt]"
                r"\text{turn} &= \note{tt}{\tangle{turn}}^\circ,\qquad \text{depth} = \note{dd}{\tangle{depth}}\ \%"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 2.0, "min_value": 0.5, "max_value": 22.5, "step": 0.5, "digits": 1, "color": DATA},
                "turn": {"value": 3.0, "min_value": -10.0, "max_value": 10.0, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
                "depth": {"value": 2, "min_value": -20, "max_value": 20, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={"mm": "measured by you", "tt": "error of camera 2", "dd": "error of its depth"},
            theme="light",
        )
    )
    return (gap,)


@app.cell(hide_code=True)
def _(ObservablePlot, gap, mo):
    _m, _turn, _depth = gap.values["m"], gap.values["turn"], gap.values["depth"]
    _c1, _c2, _p1, _p2 = (_m * v for v in two_photos(_turn, _depth))
    _xy = lambda v: [float(v[0]), float(v[1])]
    gap_cm = 100 * float(np.linalg.norm(_p2 - _p1))
    gap_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, aspectRatio: 1,
            x: { domain: [-0.3 * m, 1.1 * m], label: "metres to the right", grid: true },
            y: { domain: [-0.1 * m, 1.3 * m], label: "metres ahead", grid: true },
            marks: [
                Plot.line([c1, p1], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.line([c2, p2], { stroke: "#246bce", strokeWidth: 2 }),
                Plot.line([p1, p2], { stroke: "#b45b1b", strokeWidth: 4 }),
                Plot.dot([c1], { r: 7, fill: "#147a68" }), Plot.dot([c2], { r: 7, fill: "#246bce" }),
                Plot.dot([p1], { r: 5, fill: "#147a68" }), Plot.dot([p2], { r: 5, fill: "#246bce" }),
                Plot.text([c1], { text: ["camera 1"], dy: 16, fill: "#147a68" }), Plot.text([c2], { text: ["camera 2"], dy: 16, fill: "#246bce" }),
            ],
        })
        """,
        variables={"m": _m, "c1": _xy(_c1), "c2": _xy(_c2), "p1": _xy(_p1), "p2": _xy(_p2)},
        width=430,
        height=430,
    )
    mo.vstack(
        [
            gap,
            gap_plot,
            mo.md(rf"""
            Large dots: the cameras. Small dots: the corner of the box, once from each photo. Orange: the gap between the two.
            The gap is **{gap_cm:.1f} cm**, or {gap_cm / 100 / _m:.3f} units.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _one = 100 * 2 * float(np.linalg.norm(np.subtract(*two_photos(1.0, 0)[2:])))
    _pct = 100 * 2 * float(np.linalg.norm(np.subtract(*two_photos(0.0, 1)[2:])))
    mo.md(rf"""
    **Analogy.** A map without a scale bar shows every street in the right place. You still cannot say how long the walk takes.

    **Do.** Predict first, then drag to check:

    1. Set both errors to 0. Do the two points meet, for every value of the unit?
    2. Drag the unit from 2 to 20. Which part of the picture moves, and which numbers change?
    3. Set the turn to 1 and the depth to 0. Then set the turn to 0 and the depth to 1. Which error costs more?

    **Observe.** With a unit of 2 m, one degree of turn gives {_one:.1f} cm. One percent of depth gives {_pct:.1f} cm.
    The unit changes the ticks of the axes and nothing else. No photo can tell you which ticks are right.
    One length that you measure with a ruler can: real length divided by length in units.

    In our pipeline a second network guesses the metres from the look of the photos. We know the truth for a rendered table.
    There, the size of the camera path was wrong by 8.6 % (median). With one measured length, the error was 2.2 %.
    For the scale and the floor, see [The metric world](04_metric_world.py).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gap = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_gap])
    return (check_gap,)


@app.cell(hide_code=True)
def _(check_gap, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_gap.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Ask twice, with another reference photo

    COLMAP refuses when it finds too few matches. VGGT always answers. For a wrong camera path the answer looks as complete as for a right one.
    So the pipeline asks a second time and puts another photo first. The first photo is the reference, and it sets the world axes.
    A right result does not care: how camera 5 stands to camera 8 stays the same (T4). A guess comes out differently.

    The agreement is the share of photo pairs for which both answers match within 15 degrees. Below a limit $t$ the stage stops.
    Here are 18 photo sets of a rendered table. In nine of them the camera stays on one side, in nine it walks around the table.
    We drew three sets for each size: draw 1, 2 and 3.
    Predict before you drag: is there a limit that separates the right paths from all others?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, WEIGHT, mo):
    limit = mo.ui.anywidget(
        TangleLatex(
            latex=r"\text{stop if}\quad \frac{\text{photo pairs that agree}}{\text{all photo pairs}} < \note{tt}{\tangle{t}}\ \%",
            parameters={"t": {"value": 50, "min_value": 0, "max_value": 100, "step": 5, "digits": 0, "color": WEIGHT}},
            notes={"tt": "limit"},
            theme="light",
        )
    )
    return (limit,)


@app.cell(hide_code=True)
def _(ObservablePlot, limit, mo):
    _t = limit.values["t"]
    _name = {"right": "right path", "wrong": "wrong path", "walk": "walk around the table"}
    _rows = [{"a": a, "kind": _name[k], "lane": f"{n} photos, draw {d + 1}"} for _, n, d, a, k in rendered_sets()]
    limit_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 105, marginBottom: 40, marginRight: 25,
            x: { domain: [0, 100], label: "agreement, %", grid: true }, y: { label: null, domain: lanes },
            color: { legend: true, domain: ["right path", "wrong path", "walk around the table"], range: ["#147a68", "#b45b1b", "#6f5cbd"] },
            marks: [
                Plot.rectX([0], { x1: 0, x2: t, fill: "#b45b1b", fillOpacity: 0.10 }),
                Plot.ruleX([t], { stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(rows, { x: "a", y: "lane", fill: "kind", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "t": _t, "lanes": list(dict.fromkeys(r["lane"] for r in _rows))},
        width=640,
        height=300,
    )
    _count = {k: [sum(r[4] == k and r[3] < _t for r in rendered_sets()), sum(r[4] == k for r in rendered_sets())] for k in _name}
    mo.vstack(
        [
            limit,
            limit_plot,
            mo.md(rf"""
            Each dot is one photo set. The stage stops all sets in the shaded area.

            | Photo sets | Stopped at your limit |
            |:---|---:|
            | One side, right path | {_count["right"][0]} of {_count["right"][1]} |
            | One side, wrong path (0.3 to 0.45 m off) | {_count["wrong"][0]} of {_count["wrong"][1]} |
            | Walk around the table | {_count["walk"][0]} of {_count["walk"][1]} |
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Analogy.** Ask a witness to tell the story again, from the end to the start. A true story survives this. An invented one falls apart.

    **Do.** Predict first, then drag to check:

    1. Keep the limit at 50. Which wrong paths get through?
    2. Find the smallest limit that stops all three of them.
    3. Does your new limit stop a right path here? Would you now change the default?

    **Observe.** At 50 % the stage stops all nine walks. A stopped stage saves no path, so we cannot score them.
    In another test we kept the paths of 25 such walks. The second look flagged all 25, and the paths were about 1 m wrong on average.
    The three wrong paths with one side agree on 58 to 63 % of the pairs, and they pass.

    A limit of 65 looks perfect here. But the three wrong paths show the same part of the walk, with 5, 9 and 17 photos.
    They are one case, and one case is not enough to move a limit. We keep 50 and look at the splat when the agreement is below 70.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_limit = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_limit])
    return (check_limit,)


@app.cell(hide_code=True)
def _(check_limit, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_limit.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. What a passed check is worth

    We tested the limit of 50 % on 194 photo sets of real scenes. 26 of them had wrong cameras.
    The second look stopped 15 of these 26, and it also stopped 5 of the 168 right ones.

    Your photo set passes. How likely is it wrong? That depends on how many sets are wrong before the check.
    We call this share $w$. The check catches the share $c$ of the wrong sets, and it stops the share $f = 5/168$ of the right ones.
    Predict before you drag: which one helps more, a better check or better photos?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    passed = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"P(\text{wrong} \mid \text{passed}) &= \frac{w\,(1-c)}{w\,(1-c) + (1-w)(1-f)} \\[6pt]"
                r"w &= \note{ww}{\tangle{w}}\ \%,\qquad c = \note{cc}{\tangle{c}}\ \%"
                r"\end{aligned}"
            ),
            parameters={
                "w": {"value": 13, "min_value": 0, "max_value": 90, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "c": {"value": 58, "min_value": 0, "max_value": 100, "step": 1, "digits": 0, "color": WEIGHT},
            },
            notes={"ww": "wrong before the check", "cc": "wrong ones caught"},
            theme="light",
        )
    )
    return (passed,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, passed):
    _wrong, _caught, _right, _stopped = second_look_counts()
    _w, _c, _f = passed.values["w"] / 100, passed.values["c"] / 100, _stopped / _right
    _now = wrong_among_passed(_w, _c, _f)
    passed_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40,
            x: { domain: [0, 90], label: "wrong before the check, %" }, y: { domain: [0, 100], label: "wrong after a passed check, %", grid: true },
            marks: [
                Plot.line([[0, 0], [90, 90]], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "w", y: "p", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot([now], { x: "w", y: "p", r: 7, fill: "#a23b78" }),
            ],
        })
        """,
        variables={"rows": [{"w": k, "p": 100 * wrong_among_passed(k / 100, _c, _f)} for k in range(0, 91, 2)],
                   "now": {"w": 100 * _w, "p": 100 * _now}},
        width=640,
        height=250,
    )
    mo.vstack(
        [
            passed,
            passed_plot,
            mo.md(rf"""
            Dashed: no check at all. Orange: after a passed check. Dot: your values.
            Of 1000 photo sets, {1000 * _w * (1 - _c):.0f} wrong ones and {1000 * (1 - _w) * (1 - _f):.0f} right ones pass. So **{100 * _now:.1f} %** of the passed sets are wrong.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _wrong, _caught, _right, _stopped = second_look_counts()
    _pass = _wrong - _caught + _right - _stopped
    _rates = (_caught / _wrong, _stopped / _right)
    mo.md(rf"""
    **Analogy.** An airport scanner misses some knives. The queue behind it is safe mainly because few people carry one.

    **Do.** Predict first, then drag to check:

    1. Keep $c = 58$ and raise $w$ from 13 to 50. What does a passed check tell you now?
    2. Set $w = 13$ and find the $c$ that brings the dot below 2 %.
    3. Set $c = 0$. Why does the orange line lie slightly above the dashed one?

    **Observe.** In our test {_wrong - _caught} of the {_pass} passed sets were wrong: {100 * (_wrong - _caught) / _pass:.1f} %. Before the check it was {100 * _wrong / (_wrong + _right):.1f} %.
    If half of your sets are wrong, a passed set is still wrong in {100 * wrong_among_passed(0.5, *_rates):.0f} % of the cases.
    So better photos help twice: fewer wrong results, and more trust in each passed one.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_passed = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_passed])
    return (check_passed,)


@app.cell(hide_code=True)
def _(check_passed, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_passed.value)})
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    few_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginTop: 30,
            fx: { label: null }, x: { type: "log", domain: [2.7, 22], ticks: [3, 5, 10, 20], tickFormat: d => String(d), label: "photos" },
            y: { domain: [0, 1], grid: true, label: "camera score AUC@30" },
            color: { legend: true, domain: ["VGGT", "COLMAP"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.line(rows, { fx: "set", x: "n", y: "v", stroke: "m", strokeWidth: 2 }),
                Plot.dot(rows, { fx: "set", x: "n", y: "v", fill: "m", r: 4 }),
            ],
        })
        """,
        variables={"rows": [{"set": s, "n": n, "m": m, "v": v} for s, n, c, g in few_photo_scores() for m, v in (("COLMAP", c), ("VGGT", g))]},
        width=640,
        height=270,
    )
    mo.vstack(
        [
            mo.md(r"""
            ## 5. When to use it

            Photos from different sides, and few of them: this is where VGGT helps. The plot compares it with COLMAP on two public datasets.
            The score counts the photo pairs whose cameras stand right to each other. It is 1 if all of them are exact.
            A photo without a camera counts as a miss.
            """),
            few_plot,
            mo.md(r"""
            | Your capture | Use | Reason |
            |:---|:---|:---|
            | Phone app with ARKit poses | the poses of the phone | They are in metres already |
            | Many photos with much overlap | COLMAP | 2 to 11 mm off on 12 to 48 photos of our rendered room |
            | 3 to 20 photos from different sides | VGGT with the second look | COLMAP places all cameras in at most 19 % of these photo sets |
            | A walk around a table, 12 photos or more | COLMAP | VGGT was wrong on each such walk in our rendered room |
            | A commercial product | not the default VGGT weights | `facebook/VGGT-1B` is CC BY-NC 4.0: research and teaching only |

            More photos also help the later stages. VGGT placed all cameras of a real kitchen counter with 5 photos.
            But with 5 photos no simulated scene stood still, and with 17 photos all three did. Each surface must be visible.
            The notebook [From a few photos to a robot pick](73_photos_to_pick.py) follows these photos to the end.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the gap between the two points": mo.md(r"""
            Camera 2 walks a distance $r$ to the right point. With a depth error the walk is $q\,r$ long, where $q = 1 + \text{depth error}$.
            With a turn error the walk leaves at an angle $\varepsilon$. The two ends and the camera make a triangle, so the law of cosines gives

            $$\text{gap} = r\sqrt{1 + q^2 - 2q\cos\varepsilon}.$$

            For a turn alone, $q = 1$ and the gap is $2r\sin(\varepsilon/2)$, close to $r\,\varepsilon$. For a depth error alone the gap is $r\,\lvert q - 1\rvert$.
            Both grow with the distance $r$. `test_exact_answers_meet_in_one_point` compares this formula with the plot.
            """),
            "Why the metres cannot come from the photos": mo.md(r"""
            Multiply all points $P$ and all camera centres $C$ by a factor $s$. In the camera, a point has the coordinates $R^\top(P - C)$.
            They grow by $s$ too, and so does the depth. The pixel is the first two coordinates divided by the depth, and $s$ cancels.
            So the photos hold the shape of the scene, and not its size.

            In the paper, the training scenes are divided by the mean distance of the points from the first camera.
            On ETH3D the predicted mean distance was 0.90 units. This is why the unit is long in a hall and short on a table.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 6. Teach back

            **Teach back.** A colleague has six photos of a shelf and a complete camera path from VGGT. They want to start the robot today.
            Which two things do you ask for first? And what do you say if the second look passes?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            First, the agreement of the second look. The path looks complete in any case, so its look proves nothing.
            Second, one length that they measured in the scene. Without it nobody knows how large the shelf is.
            If the second look passes, the doubt is smaller, but some wrong paths pass. Look at the splat before the robot moves.
            """)}),
            mo.md(r"""
            **Gap check.** If the agreement did not come to mind, reread section 3. If you forgot the length, reread section 2.
            For the scores inside attention, see [Attention](../learning/05_attention.py). For views that nobody photographed, see [Sparse views](33_sparse_views.py).
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 7. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
