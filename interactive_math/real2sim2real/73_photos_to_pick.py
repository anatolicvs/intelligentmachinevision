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
def photo_sets():
    """The 54 runs: (capture, photos, draw, camera method, cameras right, scene stands still, picks, out of reach, not lifted).

    Source: real2sim2real/results/photos_to_pick.json. The last three count the tries of the robot, 10 for each scene.
    side: a rendered table from one third of the walk. walk: the same table, 220 degrees around it. counter: real photos.
    Cameras right: every photo has a camera and, for the rendered table, the path is within 5 cm of the truth.
    A draw is one choice of photos. For the rendered table it also sets the textures and the part of the walk.
    """
    return [
        ("side", 5, 0, "COLMAP", 1, 1, 10, 0, 0), ("side", 5, 0, "VGGT", 0, 1, 0, 0, 10),
        ("side", 5, 1, "COLMAP", 1, 1, 2, 8, 0), ("side", 5, 1, "VGGT", 1, 1, 2, 8, 0),
        ("side", 5, 2, "COLMAP", 1, 1, 2, 8, 0), ("side", 5, 2, "VGGT", 1, 1, 3, 7, 0),
        ("side", 9, 0, "COLMAP", 1, 1, 10, 0, 0), ("side", 9, 0, "VGGT", 0, 1, 0, 0, 10),
        ("side", 9, 1, "COLMAP", 1, 1, 2, 8, 0), ("side", 9, 1, "VGGT", 1, 1, 3, 6, 1),
        ("side", 9, 2, "COLMAP", 1, 1, 6, 4, 0), ("side", 9, 2, "VGGT", 1, 1, 9, 1, 0),
        ("side", 17, 0, "COLMAP", 1, 1, 10, 0, 0), ("side", 17, 0, "VGGT", 0, 1, 9, 1, 0),
        ("side", 17, 1, "COLMAP", 1, 1, 5, 5, 0), ("side", 17, 1, "VGGT", 1, 1, 5, 5, 0),
        ("side", 17, 2, "COLMAP", 1, 1, 7, 3, 0), ("side", 17, 2, "VGGT", 1, 1, 6, 4, 0),
        ("walk", 5, 0, "COLMAP", 0, 0, 0, 0, 0), ("walk", 5, 0, "VGGT", 0, 0, 0, 0, 0),
        ("walk", 5, 1, "COLMAP", 0, 0, 0, 0, 0), ("walk", 5, 1, "VGGT", 0, 0, 0, 0, 0),
        ("walk", 5, 2, "COLMAP", 0, 0, 0, 0, 0), ("walk", 5, 2, "VGGT", 0, 0, 0, 0, 0),
        ("walk", 9, 0, "COLMAP", 0, 1, 10, 0, 0), ("walk", 9, 0, "VGGT", 0, 0, 0, 0, 0),
        ("walk", 9, 1, "COLMAP", 0, 1, 0, 0, 0), ("walk", 9, 1, "VGGT", 0, 0, 0, 0, 0),
        ("walk", 9, 2, "COLMAP", 0, 1, 4, 6, 0), ("walk", 9, 2, "VGGT", 0, 0, 0, 0, 0),
        ("walk", 17, 0, "COLMAP", 1, 1, 10, 0, 0), ("walk", 17, 0, "VGGT", 0, 0, 0, 0, 0),
        ("walk", 17, 1, "COLMAP", 1, 1, 8, 2, 0), ("walk", 17, 1, "VGGT", 0, 0, 0, 0, 0),
        ("walk", 17, 2, "COLMAP", 1, 1, 8, 2, 0), ("walk", 17, 2, "VGGT", 0, 0, 0, 0, 0),
        ("counter", 5, 0, "COLMAP", 0, 0, 0, 0, 0), ("counter", 5, 0, "VGGT", 1, 0, 0, 0, 0),
        ("counter", 5, 1, "COLMAP", 0, 0, 0, 0, 0), ("counter", 5, 1, "VGGT", 1, 0, 0, 0, 0),
        ("counter", 5, 2, "COLMAP", 0, 0, 0, 0, 0), ("counter", 5, 2, "VGGT", 1, 0, 0, 0, 0),
        ("counter", 9, 0, "COLMAP", 0, 0, 0, 0, 0), ("counter", 9, 0, "VGGT", 1, 1, 10, 0, 0),
        ("counter", 9, 1, "COLMAP", 0, 0, 0, 0, 0), ("counter", 9, 1, "VGGT", 1, 0, 0, 0, 0),
        ("counter", 9, 2, "COLMAP", 0, 0, 0, 0, 0), ("counter", 9, 2, "VGGT", 1, 0, 0, 0, 0),
        ("counter", 17, 0, "COLMAP", 0, 0, 0, 0, 0), ("counter", 17, 0, "VGGT", 1, 1, 6, 4, 0),
        ("counter", 17, 1, "COLMAP", 0, 0, 0, 5, 5), ("counter", 17, 1, "VGGT", 1, 1, 6, 4, 0),
        ("counter", 17, 2, "COLMAP", 0, 0, 0, 0, 0), ("counter", 17, 2, "VGGT", 1, 1, 10, 0, 0),
    ]


@app.function
def passed_counts(capture, photos, method):
    """How many of the 3 photo sets have right cameras, a scene that stands still, and at least one pick."""
    rows = [r for r in photo_sets() if (r[0], r[1], r[3]) == (capture, photos, method)]
    return [sum(r[4] for r in rows), sum(r[5] for r in rows), sum(r[6] > 0 for r in rows)]


@app.function
def picks(capture, photos, method):
    """The successful picks of 10 tries for each of the 3 photo sets."""
    return [r[6] for r in photo_sets() if (r[0], r[1], r[3]) == (capture, photos, method)]


@app.function
def compare_cameras(capture, sizes=(5, 9, 17), by_draw=False):
    """COLMAP and VGGT got the same photos. Count the sets where only one of them has right cameras: (only COLMAP, only VGGT).

    by_draw=True counts a draw once for all its sizes: it goes to the method that wins more of them.
    """
    got = {(r[1], r[2], r[3]): r[4] for r in photo_sets() if r[0] == capture and r[1] in sizes}
    score = {(n, d): got[n, d, "VGGT"] - got[n, d, "COLMAP"] for n in sizes for d in range(3)}
    if by_draw:
        score = {d: float(np.sign(sum(score[n, d] for n in sizes))) for d in range(3)}
    return sum(v < 0 for v in score.values()), sum(v > 0 for v in score.values())


@app.function
def luck(wins, decided):
    """Sign test: the chance that a fair coin gives at least `wins` heads in `decided` throws."""
    return sum(math.comb(decided, i) for i in range(wins, decided + 1)) / 2**decided


@app.function
def normal_cdf(z):
    """The share of a standard normal distribution below z."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


@app.function
def grasp_share(offset, room, spread):
    """The share of grasps that work in the toy of section 3.

    The hand aims at the place in the scene file and lands around it with a normal error (`spread`). The object stands `offset` away.
    The grasp works if the hand misses the object centre by less than `room`, the free space on each side of the object.
    """
    return normal_cdf((room - offset) / spread) - normal_cdf((-room - offset) / spread)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why test the whole chain from photos to a pick, and not only the camera poses?",
         "Right cameras are not enough. With 5 photos of the counter, all cameras were right, and no scene stood still."),
        ("Three photo sets favor method A, none favors B. How likely is that by luck?",
         "One in eight: a fair coin gives three heads in a row with the chance 1/2 x 1/2 x 1/2."),
        ("What does the sign test do with photo sets where both methods succeed or both fail?",
         "It leaves them out. They say nothing about which method is better."),
        ("Why can nine photo sets count as three?",
         "The sets with 5, 9 and 17 photos of one draw show the same part of the scene. They tend to succeed and fail together."),
        ("A robot picks 9 of 10 objects in the simulated scene. Is the scene right?",
         "Not proven. Plan and object read the same file, so a wrong place moves both. One such scene had a camera path 0.43 m off."),
        ("Which test can show that a scene is wrong?",
         "One that brings in something from outside: a measured length, a photo that was held out, or the real object."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A stage reads only earlier stages",
         "Each stage of the pipeline reads the files of the stages before it, and nothing else."),
        ("T2", "Coin throws multiply",
         "A fair coin gives a fixed row of n results with the chance 1/2 multiplied n times."),
        ("T3", "Normal share between two limits",
         "The share of a normal distribution between two limits is the difference of its distribution function at the limits."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("F", "Where the photo sets stop", ["T1"]),
        ("L", "Luck in a few photo sets", ["F", "T2"]),
        ("P", "Picks inside a wrong scene", ["F", "T1", "T3"]),
        ("G", "What the experiment proves", ["L", "P"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "A fair coin shows heads three times in a row. What is the chance of that?",
         "1/8", ["1/3", "1/6"],
         "1/2 x 1/2 x 1/2 = 1/8. If this was new, read [Success rates and their error bars](../learning/04_success_rate_intervals.py)."),
        ("footing", "VGGT gives a camera path from five photos. What is still missing for a robot scene?",
         "Shapes, masses and friction", ["Only the color of the objects", "Nothing at all"],
         "Cameras are the first step. If this was new, read [VGGT](25_vggt_few_photos.py) and [Mass and friction](08_physics_mass_settle.py)."),
        (1, "With 5 photos of the counter VGGT placed all cameras, and no scene stood still. What was missing?",
         "Views of all surfaces", ["Poses of all cameras", "A longer robot arm"],
         "Five photos leave much of the counter unseen, so its shape has holes. The stage found no support under the target."),
        (1, "91 of the 117 failed tries ended with the same message. Which one?",
         "The object is out of reach", ["The object slips out", "The hand hits the table"],
         "In a try we move the object by up to 3 cm. Then the arm often has no pose that reaches it. This says more about the robot than about the photos."),
        (2, "Both methods fail on a photo set. What does this set add to the comparison?",
         "Nothing", ["One point for each", "Half a point for each"],
         "The sign test counts only the decided sets. A tie does not favor either method."),
        (2, "Five decided photo sets, and all five favor COLMAP. How likely is this by luck?",
         "1/32", ["1/5", "1/10"],
         "1/2 multiplied five times is 1/32, about 3 % (T2)."),
        (3, "The scene file puts the tin 5 cm too far left. The simulated robot tries to pick it. What happens?",
         "It works as before", ["It misses by 5 cm", "It misses by 2.5 cm"],
         "The simulated tin and the plan read the same file (T1). Both are 5 cm too far left, so they still fit."),
        (3, "Which check can find this mistake?",
         "A length measured in the room", ["Ten more simulated picks", "A finer simulation step"],
         "Only something from outside the scene file can disagree with it."),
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
def test_the_data_has_every_run_once():
    rows = photo_sets()
    assert len(rows) == 54 and len({r[:4] for r in rows}) == 54
    tried = [r for r in rows if r[6] + r[7] + r[8] > 0]
    assert all(r[6] + r[7] + r[8] == 10 for r in tried) and len(tried) == 28
    assert [sum(r[k] for r in rows) for k in (6, 7, 8)] == [163, 91, 26]


@app.function
def test_numbers_that_the_text_quotes():
    assert [passed_counts("counter", n, "VGGT") for n in (5, 9, 17)] == [[3, 0, 0], [3, 1, 1], [3, 3, 3]]
    assert all(passed_counts("counter", n, "COLMAP") == [0, 0, 0] for n in (5, 9, 17))
    assert passed_counts("walk", 9, "COLMAP") == [0, 3, 2] and picks("walk", 9, "COLMAP") == [10, 0, 4]
    assert picks("counter", 17, "VGGT") == [6, 6, 10] and picks("side", 17, "VGGT") == [9, 5, 6]
    wrong = [r for r in photo_sets() if r[0] == "side" and not r[4]]
    assert [(r[1], r[2], r[3], r[6]) for r in wrong] == [(5, 0, "VGGT", 0), (9, 0, "VGGT", 0), (17, 0, "VGGT", 9)]


@app.function
def test_who_wins():
    assert compare_cameras("counter") == (0, 9) and compare_cameras("counter", by_draw=True) == (0, 3)
    assert compare_cameras("side") == (3, 0) and compare_cameras("side", by_draw=True) == (1, 0)
    assert compare_cameras("walk") == (3, 0) and compare_cameras("walk", by_draw=True) == (3, 0)


@app.function
def test_luck_against_all_rows_of_coins():
    # Second way: write down every row of n throws and count the ones with enough heads.
    for n in (1, 3, 6, 9):
        heads = np.array([bin(row).count("1") for row in range(2**n)])
        for w in range(n + 1):
            assert abs(luck(w, n) - np.mean(heads >= w)) < 1e-12
    assert luck(0, 20) == 1.0 and luck(9, 9) == 1 / 512


@app.function
def test_grasp_share_against_a_simulation():
    rng = np.random.default_rng(0)  # 400,000 draws: standard error below 0.001, tolerance five times that
    z = rng.standard_normal(400_000)
    for offset, room, spread in ((0.0, 1.5, 0.5), (1.1, 1.5, 0.5), (-2.0, 1.0, 1.5), (6.0, 0.5, 0.1)):
        assert abs(grasp_share(offset, room, spread) - np.mean(np.abs(z * spread - offset) < room)) < 0.004
    assert abs(grasp_share(2.0, 1.5, 0.5) - grasp_share(-2.0, 1.5, 0.5)) < 1e-12


@app.function
def test_quiz_answers():
    assert luck(3, 3) == 1 / 8 and luck(5, 5) == 1 / 32
    rows = photo_sets()
    failed = sum(r[7] + r[8] for r in rows)
    assert (sum(r[7] for r in rows), failed) == (91, 117)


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
    return DATA, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # From a few photos to a robot pick: what 54 runs prove

    How many photos of a table does a robot need before it can practice there in simulation?
    We sent 27 small photo sets through the whole pipeline. At the end, a robot arm tried to pick an object.
    Each set ran twice, once with cameras from COLMAP and once with cameras from VGGT. That makes 54 runs.
    This notebook reads the results. It also asks how much of them could be luck, and what a successful pick shows.

    | Where this idea lives in the repository | File |
    |---|---|
    | The experiment | [`photos_to_pick.py`](../../real2sim2real/experiments/photos_to_pick.py) |
    | The results of all 54 runs | [`photos_to_pick.json`](../../real2sim2real/results/photos_to_pick.json) |
    | The stages of the pipeline, one by one | [`real2sim2real/`](../../real2sim2real/README.md) |

    The 36 rendered scenes are public, with the photos and the output of every stage:
    [r2s-photos-to-pick-scenes](https://huggingface.co/datasets/anatolicvs/r2s-photos-to-pick-scenes) on Hugging Face.
    The real counter comes from the dataset Mip-NeRF 360 ([Barron et al.](https://arxiv.org/abs/2111.12077)).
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
    ## 1. Follow the photo sets

    A photo set must pass three checks. Every photo gets a right camera. The simulated scene stands still for 5 seconds.
    Then the robot tries ten picks, and we move the object by up to 3 cm before each try.
    Each stage reads what the earlier ones wrote (T1). So a missing piece of the counter lets the objects fall.

    There are three captures. "One side" and "walk" show a rendered table, where we know the truth.
    "Counter" shows a real kitchen counter. Nobody measured its camera path, so "right" only means that every photo got a camera.
    For each capture and each size we drew three photo sets: draw 1, 2 and 3.
    The sizes are 5, 9 and 17 photos: $n = 2^k + 1$.
    Predict before you drag: which check stops the counter scenes with 5 photos?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    size = mo.ui.anywidget(
        TangleLatex(
            latex=r"n = 2^{\,\note{kk}{\tangle{k}}} + 1\ \ \text{photos}",
            parameters={"k": {"value": 2, "min_value": 2, "max_value": 4, "step": 1, "digits": 0, "color": DATA}},
            notes={"kk": "drag: 2, 3 or 4"},
            theme="light",
        )
    )
    return (size,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, size):
    _n = 2 ** int(size.values["k"]) + 1
    _captures = [("side", "one side"), ("walk", "walk"), ("counter", "counter")]
    _checks = ["cameras right", "stands still", "picks an object"]
    _rows = [{"capture": name, "check": check, "m": m, "v": v}
             for key, name in _captures for m in ("COLMAP", "VGGT") for check, v in zip(_checks, passed_counts(key, _n, m))]
    funnel_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginRight: 70, marginTop: 40,
            fx: { domain: checks, label: null }, fy: { domain: captures, label: null },
            x: { domain: ["COLMAP", "VGGT"], label: null }, y: { domain: [0, 3], ticks: [0, 1, 2, 3], tickFormat: d => String(d), grid: true, label: "photo sets" },
            color: { domain: ["COLMAP", "VGGT"], range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.barY(rows, { fx: "check", fy: "capture", x: "m", y: "v", fill: "m" }),
                Plot.text(rows.filter(d => d.v == 0), { fx: "check", fy: "capture", x: "m", y: 0, text: d => "0", dy: -7, fill: "m" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _rows, "checks": _checks, "captures": [name for _, name in _captures]},
        width=640,
        height=380,
    )

    def _cell(key, m):
        return ", ".join(map(str, picks(key, _n, m)))

    _table = "\n".join(f"            | {name} | {_cell(key, 'COLMAP')} | {_cell(key, 'VGGT')} |" for key, name in _captures)
    mo.vstack(
        [
            size,
            funnel_plot,
            mo.md(rf"""
            Each bar counts the photo sets that pass, out of 3. Read each row from left to right. Successful picks of 10 with {_n} photos:

            | Capture | COLMAP: draw 1, 2, 3 | VGGT: draw 1, 2, 3 |
            |:---|:---:|:---:|
{_table}
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _won, _far, _slip = (sum(r[k] for r in photo_sets()) for k in (6, 7, 8))
    mo.md(rf"""
    **Analogy.** A parcel passes three desks. If it does not arrive, ask each desk in turn. Do not blame the last one first.

    **Do.** Predict first, then drag to check:

    1. Drag from 5 to 17 photos. Which capture gains the most?
    2. Look at the counter with 5 photos and VGGT. Where does the row break off?
    3. Take the walk with 9 photos and COLMAP. The cameras are not right. What does the robot do?

    **Observe.** On the counter VGGT places all photos at every size. With 5 photos no scene stands still, with 17 all three do.
    More photos do not help the cameras there. They show the surfaces that were missing.
    On the walk with 9 photos COLMAP placed only 4 of them. Two of these scenes still gave picks.

    The robot made {_won + _far + _slip} tries in all, and {_won} worked. In {_far} of the {_far + _slip} failed ones the object stood out of reach.
    So a low count of picks also comes from the place of the robot, and not from the photos alone.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_size = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_size])
    return (check_size,)


@app.cell(hide_code=True)
def _(check_size, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_size.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Could it be luck?

    Three photo sets are few. Say both methods are equally good. Then a set that only one of them solves goes to either side like a coin.
    So count only these decided sets. Let $m$ be their number, and $w$ the number that the better method wins.
    How often does a fair coin give $w$ heads or more in $m$ throws? If this is rare, luck is a poor explanation (T2).
    Statisticians call this the sign test.
    Predict before you drag: how many wins in a row do you need to get below 5 %?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    coin = mo.ui.anywidget(
        TangleLatex(
            latex=r"p = \frac{1}{2^m}\sum_{i=w}^{m}\binom{m}{i},\qquad m = \note{mm}{\tangle{m}},\qquad w = \note{ww}{\tangle{w}}",
            parameters={
                "m": {"value": 3, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": DATA},
                "w": {"value": 3, "min_value": 0, "max_value": 20, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"mm": "decided sets", "ww": "wins"},
            theme="light",
        )
    )
    return (coin,)


@app.cell(hide_code=True)
def _(ObservablePlot, coin, mo):
    _m = int(coin.values["m"])
    _w = min(int(coin.values["w"]), _m)
    _p = luck(_w, _m)
    coin_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40,
            x: { label: "heads", tickFormat: d => String(d) }, y: { label: "chance, %", grid: true, domain: [0, 52] },
            marks: [
                Plot.barY(rows, { x: "i", y: "p", fill: d => d.i >= w ? "#b45b1b" : "#b9c4cf" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": [{"i": i, "p": 100 * math.comb(_m, i) / 2**_m} for i in range(_m + 1)], "w": _w},
        width=640,
        height=230,
    )
    mo.vstack(
        [
            coin,
            coin_plot,
            mo.md(rf"""
            The bars show all results of {_m} throws of a fair coin. Orange: {_w} heads or more. Together they have the chance **{100 * _p:.3g} %**.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    def _chance(pair):
        return f"1 in {1 / luck(max(pair), sum(pair)):.0f}"

    _rows = []
    for _key, _name in (("counter", "Counter"), ("side", "One side"), ("walk", "Walk")):
        _sets, _draws = compare_cameras(_key), compare_cameras(_key, by_draw=True)
        _who = "VGGT" if _sets[1] > _sets[0] else "COLMAP"
        _rows.append(f"    | {_name} | {_who}, {max(_sets)} of {sum(_sets)} | {_chance(_sets)} | {max(_draws)} of {sum(_draws)} | {_chance(_draws)} |")
    _table = "\n".join(_rows)
    mo.md(rf"""
    **Analogy.** Two friends play cards. One wins three evenings in a row. That happens to equal players too, about every eighth time.

    **Do.** Predict first, then drag to check:

    1. Keep all sets won, so $w = m$. What is the smallest $m$ with a chance below 5 %?
    2. Set $m = 10$ and $w = 7$. Would you bet on the winner?
    3. Set $m = 9$ and $w = 9$. This is the counter. Compare it with $m = 3$ and $w = 3$.

    **Observe.** Here is who finds the right cameras in our photo sets:

    | Capture | Winner of the decided sets | By luck | The same, by draw | By luck |
    |:---|:---:|:---:|:---:|:---:|
{_table}

    The last two columns count more carefully. The sets with 5, 9 and 17 photos of one draw show the same part of the scene.
    They are no separate throws. All three wrong paths of "one side" come from draw 1, so they count once.
    The truth for the counter lies between 1 in 8 and 1 in 512, and it is one single counter.
    A larger test supports it: on 20 scenes of two public datasets VGGT also leads with few photos. See [VGGT](25_vggt_few_photos.py), section 5.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_coin = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_coin])
    return (check_coin,)


@app.cell(hide_code=True)
def _(check_coin, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_coin.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A pick in a wrong scene

    One result should worry you. With 17 photos from one side, one VGGT path was 0.43 m off. The robot still made 9 of 10 picks in that scene.

    The reason is T1. The simulator puts the tin where the scene file says. The robot plans its grasp from the same file.
    If the file is wrong, both are wrong together, and the hand still meets the tin.
    A real tin stands where it stands. There the error of the file is the error of the grasp.

    This toy shows the difference. The file is wrong by $e$. The hand lands around its goal with a spread $\sigma$.
    The grasp works if the hand misses the tin by less than the free space $a$ on each side.
    Predict before you drag: how does the simulated share change with $e$?
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    shift = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{share} &= \Phi\!\left(\frac{a-e}{\sigma}\right) - \Phi\!\left(\frac{-a-e}{\sigma}\right),\qquad e = \note{ee}{\tangle{e}}\ \text{cm} \\[6pt]"
                r"a &= \note{aa}{\tangle{a}}\ \text{cm},\qquad \sigma = \note{ss}{\tangle{s}}\ \text{cm}"
                r"\end{aligned}"
            ),
            parameters={
                "e": {"value": 1.1, "min_value": 0.0, "max_value": 6.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "a": {"value": 1.5, "min_value": 0.5, "max_value": 4.0, "step": 0.1, "digits": 1, "color": STATE},
                "s": {"value": 0.5, "min_value": 0.1, "max_value": 2.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={"ee": "error of the scene file", "aa": "free space beside the tin", "ss": "spread of the hand"},
            theme="light",
        )
    )
    return (shift,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, shift):
    _e, _a, _s = shift.values["e"], shift.values["a"], shift.values["s"]
    _sim, _real = grasp_share(0.0, _a, _s), grasp_share(_e, _a, _s)
    _grid = np.arange(0, 6.01, 0.1)
    shift_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "error of the scene file, cm", domain: [0, 6] }, y: { label: "grasps that work, %", domain: [0, 102], grid: true },
            color: { legend: true, domain: ["in the simulator", "on a real table"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.ruleX([e], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "e", y: "p", stroke: "where", strokeWidth: 2 }),
                Plot.dot(now, { x: "e", y: "p", fill: "where", r: 6 }),
            ],
        })
        """,
        variables={"rows": [{"e": float(g), "p": 100 * p, "where": w} for g in _grid
                            for w, p in (("in the simulator", _sim), ("on a real table", grasp_share(float(g), _a, _s)))],
                   "now": [{"e": _e, "p": 100 * _sim, "where": "in the simulator"}, {"e": _e, "p": 100 * _real, "where": "on a real table"}],
                   "e": _e},
        width=640,
        height=260,
    )
    mo.vstack(
        [
            shift,
            shift_plot,
            mo.md(rf"""
            Blue: the simulator, where hand and tin share the error. Orange: a real tin.
            With your numbers the simulator shows **{100 * _sim:.0f} %** and the real table **{100 * _real:.0f} %**. This is the toy, not a measurement.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _good, _more = grasp_share(1.1, 1.5, 0.5), grasp_share(2.5, 1.5, 0.5)
    mo.md(rf"""
    **Analogy.** You set your watch and your alarm clock by the same wrong clock. They agree perfectly, and you miss the train.

    **Do.** Predict first, then drag to check:

    1. Drag $e$ from 0 to 6. What does the blue line do?
    2. Keep $e = 1.1$. How much free space $a$ do you need for 95 % on the real table?
    3. Set $e = 2.5$. Does a more precise hand, a smaller $\sigma$, help or hurt?

    **Observe.** The start value of 1.1 cm is measured. It is the median error of the distance between two objects in our good scenes.
    With 1.5 cm of free space the toy keeps {100 * _good:.0f} % of its grasps. The largest error we saw there was 2.5 cm. It leaves {100 * _more:.0f} %.
    The simulator shows the same high number for both. It cannot see the difference.

    So a pick answers one question: can the robot act in this scene? It does not answer: is this scene your table?
    For that you need something from outside. Measure one length, hold out one photo and compare it with the render, or try the real object.
    We tested all of this in simulation only, and not on a real robot.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_shift = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_shift])
    return (check_shift,)


@app.cell(hide_code=True)
def _(check_shift, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_shift.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the sign test": mo.md(r"""
            Say both methods are equally good. Then a fixed row of $m$ results, such as win, win, loss, has the chance $1/2^m$ (T2).
            There are $\binom{m}{i}$ rows with exactly $i$ wins. Add up all rows with at least $w$ wins:

            $$p = \frac{1}{2^m}\sum_{i=w}^{m}\binom{m}{i}.$$

            For $w = m$ only one row is left, and $p = 1/2^m$. We name the winner after we see the result.
            Then the other method could have won just as well, and the fair number is $2p$.
            For three wins of three that is 1/4 instead of 1/8. `test_luck_against_all_rows_of_coins` counts the rows one by one.
            """),
            "Derivation: the share of working grasps": mo.md(r"""
            The hand lands at $e_h$, a normal error with the spread $\sigma$ around the place in the file. The real tin stands $e$ away from that place.
            The grasp works if $\lvert e_h - e\rvert < a$, so $e_h$ must lie between $e - a$ and $e + a$. By T3 the share is

            $$\Phi\!\left(\frac{e+a}{\sigma}\right) - \Phi\!\left(\frac{e-a}{\sigma}\right).$$

            The normal curve is symmetric, $\Phi(-z) = 1 - \Phi(z)$. This turns the line above into the formula of section 3.
            In the simulator the tin stands at the place in the file, so $e = 0$. `test_grasp_share_against_a_simulation` draws 400,000 grasps.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. For your own table

    | Question | What the 54 runs suggest |
    |:---|:---|
    | How many photos? | 17 from different sides were enough in all three draws of the real counter, 9 in one of three |
    | COLMAP or VGGT? | COLMAP if the photos overlap a lot. VGGT if they come from far apart |
    | When do I distrust a scene? | If a check stops, or if the two passes of VGGT agree on less than 70 % of the photo pairs |
    | What do I measure? | One length. The table height was off by 7.5 cm (median), the distances on the table by 1.1 cm |

    You can start from any finished stage. The dataset has one folder of about 150 MB for each scene, and the picks run without a GPU.
    The [README of the pipeline](../../real2sim2real/README.md) shows the commands in section 2.3, "Start from the finished scenes".
    We ran them again on seven scenes, and each one gave the same count of picks as before.
    The weights of VGGT allow no commercial use. So the dataset has the license CC BY-NC 4.0.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Teach back

            **Teach back.** A colleague says: "My scene is right. The robot picked the cup 10 times out of 10 in it."
            What does the test show, and what does it leave open? Which one thing do you ask them to measure?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            It shows that the arm reaches the cup and holds it in this scene. It leaves open if the scene matches the room.
            Plan and cup come from the same file, so a wrong place moves both.
            Ask for one length in the room, for example the width of the table, and compare it with the scene.
            """)}),
            mo.md(r"""
            **Gap check.** If the shared file did not come to mind, reread section 3. If you trust three wins of three, reread section 2.
            For intervals of a success rate, see [Success rates and their error bars](../learning/04_success_rate_intervals.py).
            For a simulator that ranks policies like the robot, see [Rank agreement](72_sim_real_rank_agreement.py).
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
