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
def measured_preview():
    """Every measured number of this notebook.

    Source: real2sim2real/results/openarm_preview_benchmark.json. Four worlds with the same 100 starts each.
    planners: (successes of 100, low and high end of the 95 % interval that resamples the starts).
    gain: (paired difference in points, low, high). The preview counts are means over three sets of noise draws.
    heights, one_to_eight, highest_grasp, best_of_eight and copy_s are computed from the episode rows of the same file.
    """
    return {
        "planners": {
            "from video": {"default": (72, 63, 80), "first that fits": (77, 69, 85), "preview": (99.0, 97.7, 100)},
            "video, perturbed": {"default": (76, 67, 84), "first that fits": (83, 75, 90), "preview": (98.3, 96.0, 100)},
            "exact": {"default": (80, 72, 88), "first that fits": (100, 100, 100), "preview": (100, 100, 100)},
            "exact, perturbed": {"default": (80, 72, 87), "first that fits": (100, 100, 100), "preview": (100, 100, 100)},
        },
        "gain_over_default": {"from video": (27.0, 18.3, 36.0), "video, perturbed": (22.3, 14.7, 30.7),
                              "exact": (20.0, 12.0, 28.0), "exact, perturbed": (20.0, 13.0, 28.0)},
        "gain_over_first": {"from video": (22.0, 14.0, 30.3), "video, perturbed": (15.3, 8.7, 22.7),
                            "exact": (0.0, 0.0, 0.0), "exact, perturbed": (0.0, 0.0, 0.0)},
        "default_finds_nothing": {"from video": 7, "video, perturbed": 8, "exact": 20, "exact, perturbed": 20},
        # Every approach was also executed: (yes and works, yes and fails, no and works, no and fails). Yes: at least half of 24 copies work.
        "prediction": {"from video": (451, 20, 76, 152), "video, perturbed": (435, 34, 89, 129),
                       "exact": (761, 0, 0, 0), "exact, perturbed": (763, 0, 0, 0)},
        "by_draws": {"from video": {1: 96.0, 2: 97.0, 4: 98.2, 8: 99.0, 24: 99.0},
                     "video, perturbed": {1: 95.0, 2: 95.8, 4: 97.0, 8: 98.3, 24: 99.0}},
        "one_to_eight": {"from video": (3.0, 0.6, 5.9), "video, perturbed": (3.4, 1.2, 5.9)},
        "heights": {0: (120, 221), 15: (148, 191), 30: (187, 194)},  # video: mm above the default height -> (works, tried)
        "highest_grasp": {"from video": 95, "video, perturbed": 93},  # a rule that we found after the results
        "best_of_eight": {"normal": 8, "slippery": 1},  # smallest and largest number of copies of 8 that the chosen approach passes
        "slippery": {"episodes": 40, "approaches": 301, "lifted": 1, "copies": 7224, "copies_lifted": 3, "friction": 0.02},
        "core_s": 103, "copy_s": 1.86, "approaches": 7, "draws": 8, "motion_s": 6.1,
        "noise": {"place_mm": 5, "turn_rad": 0.05, "friction": 30, "mass": 30},
    }


@app.function
def normal_cdf(z):
    """The share of a standard normal distribution below z."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


@app.function
def share_that_works(free, spread):
    """Toy of section 1: the share of copies whose sideways error is smaller than the free space on each side."""
    return normal_cdf(free / spread) - normal_cdf(-free / spread)


@app.function
def right_choice_shared(gap, copies):
    """The chance to choose the better of two plans when both meet the same errors.

    A copy that suits the worse plan also suits the better one. So one copy tells them apart with the chance `gap`.
    If no copy does, a coin decides.
    """
    return 1 - 0.5 * (1 - gap) ** copies


@app.function
def right_choice_separate(better, worse, copies):
    """The same chance when each plan gets its own errors: compare two binomial counts, a tie goes to a coin."""
    def counts(p):
        return np.array([math.comb(copies, i) * p**i * (1 - p) ** (copies - i) for i in range(copies + 1)])

    table = np.outer(counts(better), counts(worse))
    return float(np.tril(table, -1).sum() + 0.5 * np.trace(table))


@app.function
def largest_loss(copies):
    """The largest average loss of the shared comparison over all gaps, in points of success. It sits at gap = 1 / (copies + 1)."""
    gap = 1 / (copies + 1)
    return 100 * gap * (1 - right_choice_shared(gap, copies))


@app.function
def trust(works, hit, false_yes):
    """(a yes is right, a no is right) as shares, for the share of approaches that work and the two rates of the preview."""
    yes_good, yes_bad = works * hit, (1 - works) * false_yes
    no_good, no_bad = (1 - works) * (1 - false_yes), works * (1 - hit)
    return yes_good / (yes_good + yes_bad), no_good / (no_good + no_bad)


@app.function
def waiting_time(approaches, copies, at_once, copy_s):
    """Seconds until all copies are done when `at_once` copies run at the same time."""
    return copy_s * math.ceil(approaches * copies / at_once)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Two plans work at the estimated place. Why can one of them still be the better choice?",
         "It leaves more free space. The estimate is a few millimetres wrong, and the wide plan still works there."),
        ("Why does each approach meet the same errors in its copies?",
         "Then only the approach differs. A hard draw hits all approaches, so luck does not favor one of them."),
        ("What does one more copy do to the chance of a wrong choice between two plans with shared errors?",
         "It multiplies the chance by 1 minus the gap between the plans. The first copies help most."),
        ("The preview says yes. How often was that right in the scene from video?",
         "451 of 471 approaches worked, about 96 %. A no was right in only 152 of 228."),
        ("Why does the preview use another physics engine than the final pick?",
         "In the same engine the copies would repeat the quirks of the final pick. Two engines share no contact solver."),
        ("Which error can the preview never see?",
         "An error of the scan. The copies and the final pick read the same shapes and masses."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Normal share between two limits",
         "The share of a normal distribution between two limits is the difference of its distribution function at the limits."),
        ("T2", "Independent copies multiply",
         "The chance that several independent events all happen is the product of their chances."),
        ("T3", "Both engines read one scan",
         "The copies and the final pick start from the same scanned shapes and masses."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "Free space decides under errors", ["T1"]),
        ("K", "How many copies to try", ["M", "T2"]),
        ("R", "Preview against the default plan", ["K"]),
        ("Q", "Trust a yes, doubt a no", ["R"]),
        ("B", "The bill of the copies", ["K"]),
        ("G", "What the preview can promise", ["Q", "B", "T3"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "A normal error has the spread 5 mm. Which share of the errors is smaller than 5 mm?",
         "About 68 %", ["About 50 %", "About 95 %"],
         "One spread to each side holds 68 %. If this was new, read [Gaussians](../foundations/05_gaussians.py)."),
        ("footing", "The arm reaches the grasp pose without a collision. Does the hand now hold the tin?",
         "Only with enough friction", ["Yes, reach is all it takes", "No, it needs a second arm"],
         "Two fingers hold by friction and squeeze. If this was new, read [Holding by friction](54_friction_hold.py)."),
        (1, "Two plans work at the estimated place. The first one leaves 3 mm of free space. What is its weak point?",
         "Small errors of the place", ["The reach of the arm", "The weight of the hand"],
         "With a spread of 5 mm, more than half of the copies lie more than 3 mm away."),
        (1, "A plan leaves 10 mm on each side. The spread is 10 mm. Which share of the copies works?",
         "68 %", ["100 %", "50 %"],
         "The limits lie one spread away on each side (T1)."),
        (2, "One plan works in 95 % of the copies, the other in 45 %. You try one shared copy. How often do you choose right?",
         "75 %", ["50 %", "95 %"],
         "Half of the copies tell the plans apart. In the other half a coin decides: 0.5 + 0.5 x 0.5."),
        (2, "Why do all approaches meet the same errors in the copies?",
         "Luck then hits all of them", ["The copies then need less memory", "Every approach then succeeds"],
         "With separate errors, one approach can win by an easy draw."),
        (4, "The preview says no to an approach. What did our 699 executed approaches show about that?",
         "A third of them still work", ["None of them ever works", "Nearly all of them still work"],
         "76 of the 228 refused approaches picked the tin. A no is a weak statement."),
        (4, "The hand is so slippery that no copy lifts the tin. What does our program do?",
         "It still picks one approach", ["It refuses to move the arm", "It asks for more copies"],
         "It takes the best rate, even if that is zero. A rule that stops is not in the code."),
        (5, "Seven approaches, eight copies each, 1.86 s for a copy on one core. How long does one core need?",
         "About 104 s", ["About 15 s", "About 13 s"],
         "7 x 8 = 56 copies, and 56 x 1.86 s = 104 s."),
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
def test_share_against_a_simulation():
    rng = np.random.default_rng(0)  # 400,000 draws: standard error below 0.001, tolerance four times that
    errors = rng.standard_normal(400_000)
    for free, spread in ((3, 5), (10, 5), (8, 12), (20, 0.5)):
        assert abs(share_that_works(free, spread) - np.mean(np.abs(errors * spread) < free)) < 0.004


@app.function
def test_right_choice_by_brute_force():
    # Shared errors: write down every row of copies. Each copy tells the plans apart (chance gap) or not.
    for gap in (0.05, 0.3, 0.5):
        for copies in (1, 3, 6):
            total = 0.0
            for row in range(2**copies):
                apart = bin(row).count("1")
                total += gap**apart * (1 - gap) ** (copies - apart) * (1.0 if apart else 0.5)
            assert abs(total - right_choice_shared(gap, copies)) < 1e-12
    # Separate errors: 200,000 simulated comparisons, standard error below 0.0012.
    rng = np.random.default_rng(0)
    for better, worse, copies in ((0.95, 0.8, 8), (0.6, 0.5, 3), (0.9, 0.9, 5)):
        a, b = rng.binomial(copies, better, 200_000), rng.binomial(copies, worse, 200_000)
        assert abs(np.mean(a > b) + 0.5 * np.mean(a == b) - right_choice_separate(better, worse, copies)) < 0.006


@app.function
def test_largest_loss_by_search():
    gaps = np.linspace(0, 1, 100_001)
    for copies in (1, 2, 8, 24):
        assert abs(largest_loss(copies) - 100 * np.max(gaps * 0.5 * (1 - gaps) ** copies)) < 1e-6


@app.function
def test_trust_against_the_counts():
    # With the rates of the measured table, the formula must return the shares of the same table.
    for world in ("from video", "video, perturbed"):
        yes_good, yes_bad, no_good, no_bad = measured_preview()["prediction"][world]
        works, fails = yes_good + no_good, yes_bad + no_bad
        yes, no = trust(works / (works + fails), yes_good / works, yes_bad / fails)
        assert abs(yes - yes_good / (yes_good + yes_bad)) < 1e-12 and abs(no - no_bad / (no_good + no_bad)) < 1e-12


@app.function
def test_waiting_time_against_a_queue():
    for approaches, copies, at_once in ((7, 8, 1), (7, 8, 5), (3, 4, 64), (12, 32, 7)):
        clock, left = 0.0, approaches * copies
        while left > 0:
            left, clock = left - at_once, clock + 1.5
        assert abs(clock - waiting_time(approaches, copies, at_once, 1.5)) < 1e-9


@app.function
def test_numbers_that_the_text_quotes():
    m = measured_preview()
    assert [round(100 * share_that_works(a, 5)) for a in (3, 10)] == [45, 95]
    assert share_that_works(10, 7.8) > 0.8 - 1e-3 > share_that_works(10, 7.9) - 1e-3
    assert round(right_choice_shared(0.5, 1), 2) == 0.75 and round(right_choice_shared(0.5, 2), 3) == 0.875
    assert round(100 * right_choice_shared(0.15, 8)) == 86 and round(100 * right_choice_separate(0.95, 0.8, 8)) == 81
    assert [round(largest_loss(k), 1) for k in (1, 8, 24)] == [12.5, 2.2, 0.8]
    assert right_choice_shared(0.15, 9) < 0.9 < right_choice_shared(0.15, 10)
    for world, (yes_good, yes_bad, no_good, no_bad) in m["prediction"].items():
        gain, first = m["gain_over_default"][world][0], m["gain_over_first"][world][0]
        d, f, p = (m["planners"][world][k][0] for k in ("default", "first that fits", "preview"))
        assert abs(p - d - gain) < 0.06 and abs(p - f - first) < 0.06
        assert yes_good + yes_bad + no_good + no_bad == {"from video": 699, "video, perturbed": 687, "exact": 761, "exact, perturbed": 763}[world]
        assert d <= 100 - m["default_finds_nothing"][world]
    assert (451 + 20, 76 + 152, 435 + 34, 89 + 129) == (471, 228, 469, 218)
    assert [round(100 * a) for a in (451 / 471, 152 / 228, 435 / 469, 129 / 218)] == [96, 67, 93, 59]
    assert [round(100 * v) for v in trust(0.75, 0.86, 0.12)] == [96, 68] and round(100 * trust(0.2, 0.86, 0.12)[0]) == 64
    assert round(waiting_time(7, 8, 1, m["copy_s"])) == 104 and round(waiting_time(7, 8, 56, m["copy_s"]), 2) == 1.86
    assert sum(t for _, t in m["heights"].values()) + 100 - m["default_finds_nothing"]["from video"] == 699


@app.function
def test_quiz_answers():
    assert round(100 * share_that_works(5, 5)) == 68 == round(100 * share_that_works(10, 10))
    assert share_that_works(3, 5) < 0.5
    assert right_choice_shared(0.95 - 0.45, 1) == 0.75
    assert 0.3 < 76 / 228 < 0.36
    assert round(8 * 1.86) == 15 and round(7 * 1.86) == 13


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _m = measured_preview()
    _v = _m["planners"]["from video"]
    mo.md(rf"""
    # Try the grasp in copies first: a preview before the motion

    A camera says where the tin stands, and a program plans a grasp for that place. The place can be a few millimetres wrong.
    The friction and the mass are guesses. Some grasps survive such errors, and others do not. The plan itself does not show which.

    So our simulated robot asks before it moves. It copies the scene many times and gives each copy its own small error.
    It tries every grasp in all copies and takes the one that works most often. This is called a **preview**.
    In a scene rebuilt from video, the default plan picks the tin in {_v["default"][0]} of 100 tries. With the preview it is {_v["preview"][0]:.0f} of 100.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The copies in the second physics engine | [`mmp_preview.py`](../../real2sim2real/core/mmp_preview.py) |
    | The list of approaches and the choice | [`robot_openarm_preview.py`](../../real2sim2real/plugins/robot_openarm_preview.py) |
    | The benchmark of this notebook | [`preview_benchmark.py`](../../real2sim2real/openarm/preview_benchmark.py) |
    | How to run it | [`real2sim2real/docs/robots.md`](../../real2sim2real/docs/robots.md), "Preview before the motion" |

    The idea comes from section III-C of the [Metamorphysics paper](https://arxiv.org/abs/2612.29337) (Coumans, Heiden and Birchfield, 2026).
    The copies run in their engine Metamorphysics. The final pick runs in another one, MuJoCo.
    Every number here comes from simulation with the model of an OpenArm. No real arm moved.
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
    ## 1. A plan that works here can fail 5 mm away

    Here is a toy with two plans for the same tin. The narrow plan leaves 3 mm of free space between tin and finger on each side.
    The wide plan leaves 10 mm. If the tin stands exactly where the camera says, both plans work. Then the order of the list decides.

    Now the tin stands a little to the side. The error is normal with the spread $\sigma$. A plan works if the error is smaller than its free space $a$.
    So the share of copies that work is the normal share between $-a$ and $a$ (T1). Here $\Phi$ is the normal distribution function.
    For $a = 3$ mm and $\sigma = 5$ mm: $\Phi(0.6) = 0.726$, and the share is $2 \cdot 0.726 - 1 = 0.45$.

    Predict before you drag: which share of the copies does the wide plan survive at $\sigma = 5$ mm?
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    room = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{share} &= \Phi\!\left(\frac{a}{\sigma}\right) - \Phi\!\left(\frac{-a}{\sigma}\right),\qquad \sigma = \note{ss}{\tangle{s}}\ \text{mm} \\[6pt]"
                r"a_{narrow} &= \note{an}{\tangle{n}}\ \text{mm},\qquad a_{wide} = \note{aw}{\tangle{w}}\ \text{mm}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 5.0, "min_value": 0.5, "max_value": 12.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "n": {"value": 3.0, "min_value": 1.0, "max_value": 8.0, "step": 0.5, "digits": 1, "color": STATE},
                "w": {"value": 10.0, "min_value": 8.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": STATE},
            },
            notes={"ss": "spread of the place", "an": "free space, narrow plan", "aw": "free space, wide plan"},
            theme="light",
        )
    )
    return (room,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, room):
    _s, _free = float(room.values["s"]), {"narrow plan": float(room.values["n"]), "wide plan": float(room.values["w"])}
    _rng = np.random.default_rng(3)
    _errors, _lift = _s * _rng.standard_normal(48), _rng.uniform(0.1, 0.9, 48)
    _share = {k: share_that_works(a, _s) for k, a in _free.items()}
    _seen = {k: int(np.sum(np.abs(_errors) < a)) for k, a in _free.items()}
    _grid = np.arange(0.5, 12.01, 0.25)
    copies_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 90, marginRight: 20, marginBottom: 40,
            x: { domain: [-32, 32], label: "sideways error of the tin in each copy, mm" }, y: { domain: [0, 1], axis: null },
            fy: { domain: ["narrow plan", "wide plan"], label: null },
            color: { legend: true, domain: ["works", "fails"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.rectX(bands, { fy: "plan", x1: "x1", x2: "x2", y1: 0, y2: 1, fill: "#246bce", fillOpacity: 0.12 }),
                Plot.dot(rows, { fy: "plan", x: "x", y: "y", fill: "ok", r: 4 }),
            ],
        })
        """,
        variables={"rows": [{"plan": k, "x": float(e), "y": float(y), "ok": "works" if abs(e) < a else "fails"}
                            for k, a in _free.items() for e, y in zip(_errors, _lift)],
                   "bands": [{"plan": k, "x1": -a, "x2": a} for k, a in _free.items()]},
        width=640,
        height=230,
    )
    share_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "spread of the place, mm", domain: [0, 12] }, y: { label: "copies that work, %", domain: [0, 102], grid: true },
            color: { legend: true, domain: ["narrow plan", "wide plan"], range: ["#a23b78", "#147a68"] },
            marks: [
                Plot.ruleX([s], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "s", y: "p", stroke: "plan", strokeWidth: 2 }),
                Plot.dot(now, { x: "s", y: "p", fill: "plan", r: 6 }),
            ],
        })
        """,
        variables={"rows": [{"s": float(g), "p": 100 * share_that_works(a, float(g)), "plan": k} for k, a in _free.items() for g in _grid],
                   "now": [{"s": _s, "p": 100 * v, "plan": k} for k, v in _share.items()], "s": _s},
        width=640,
        height=230,
    )
    mo.vstack(
        [
            room,
            copies_plot,
            share_plot,
            mo.md(rf"""
            Above: 48 copies, each with its own error, the same for both plans. The blue band is the free space.
            {_seen["narrow plan"]} of 48 copies suit the narrow plan and {_seen["wide plan"]} the wide one.
            Below: the exact shares. With your numbers they are **{100 * _share["narrow plan"]:.0f} %** and **{100 * _share["wide plan"]:.0f} %**.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured_preview()
    _h, _n = _m["heights"], _m["noise"]
    _yes_good, _yes_bad, _no_good, _no_bad = _m["prediction"]["from video"]
    _all, _works = _yes_good + _yes_bad + _no_good + _no_bad, _yes_good + _no_good
    mo.md(rf"""
    **Analogy.** You park between two walls. A gap with a hand's width on each side needs a perfect driver. With a metre on each side anybody can do it.

    **Do.** Predict first, then drag to check:

    1. Drag $\sigma$ to 0.5 mm. Can you still tell the two plans apart?
    2. Set $\sigma = 5$ mm. Compare the two shares.
    3. Keep 10 mm of free space. At which $\sigma$ does the wide plan drop below 80 %?

    **Observe.** At 0.5 mm all copies work for both plans, so an exact place hides the difference.
    At 5 mm the narrow plan keeps {100 * share_that_works(3, 5):.0f} % of its copies and the wide plan {100 * share_that_works(10, 5):.0f} %.
    The wide plan drops below 80 % just above 7.8 mm.

    The copies of our program use a spread of {_n["place_mm"]} mm in each direction of the table. The tin also turns, with a spread of {_n["turn_rad"]} rad.
    Friction and mass change by up to {_n["friction"]} %.

    Do the grasps of our simulated arm differ that much? In the scene from video the arm reached {_all} approaches in 100 starts, about seven for each start.
    We executed all of them, and only {_works} picked the tin. In the other cases the tin slipped or stayed on the table.

    | Height of the grasp | Approaches that worked |
    |:---|:---:|
    | default height | {_h[0][0]} of {_h[0][1]} |
    | 15 mm higher | {_h[15][0]} of {_h[15][1]} |
    | 30 mm higher | {_h[30][0]} of {_h[30][1]} |

    The default plan itself is not in this table. We did not measure the free space of these grasps, so the toy does not explain them.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_room = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_room])
    return (check_room,)


@app.cell(hide_code=True)
def _(check_room, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_room.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. How many copies are enough?

    We never see the true shares. We see counts, such as 7 of 8 copies. A lucky draw can make the worse plan look better.
    How often do $K$ copies point to the better of two plans?

    Our program gives every approach the same errors. In the toy, a copy that suits the narrow plan then also suits the wide one.
    So a copy tells the plans apart only if it suits the wide plan alone. The chance for that is the gap $\Delta$ between the two shares.
    All $K$ copies fail to tell them apart with the chance $(1 - \Delta)^K$ (T2). Then a coin decides, and it is wrong half of the time.

    With a gap of 0.5, one copy chooses right in $1 - \frac{1}{2} \cdot 0.5 = 75$ % of the cases, and two copies in 87.5 %.
    If each plan drew its own errors, luck would enter twice. The dashed line shows that case. It also depends on the share $p$ of the better plan.
    Predict before you drag: which copies help more, the first eight or the next sixteen?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    draws = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"P(\text{right choice}) &= 1 - \tfrac{1}{2}\,(1 - \Delta)^{K},\qquad K = \note{kk}{\tangle{K}} \\[6pt]"
                r"\Delta &= \note{dd}{\tangle{d}},\qquad p = \note{pp}{\tangle{p}}"
                r"\end{aligned}"
            ),
            parameters={
                "K": {"value": 8, "min_value": 1, "max_value": 24, "step": 1, "digits": 0, "color": MODEL},
                "d": {"value": 0.15, "min_value": 0.01, "max_value": 0.5, "step": 0.01, "digits": 2, "color": WEIGHT},
                "p": {"value": 0.95, "min_value": 0.5, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={"kk": "copies of each plan", "dd": "gap between the plans", "pp": "share of the better plan"},
            theme="light",
        )
    )
    return (draws,)


@app.cell(hide_code=True)
def _(ObservablePlot, draws, mo):
    _k, _d, _p = int(draws.values["K"]), float(draws.values["d"]), float(draws.values["p"])
    _ways = ("same errors for both", "own errors for each")
    _line = {_ways[0]: [right_choice_shared(_d, k) for k in range(1, 25)],
             _ways[1]: [right_choice_separate(_p, max(_p - _d, 0.0), k) for k in range(1, 25)]}
    draws_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "copies of each plan", domain: [0.5, 24.5], ticks: [1, 4, 8, 12, 16, 20, 24], tickFormat: d => String(d) },
            y: { label: "right choices, %", domain: [48, 101], grid: true },
            color: { legend: true, domain: ways, range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.line(rows.filter(d => d.way == ways[0]), { x: "k", y: "q", stroke: "way", strokeWidth: 2 }),
                Plot.line(rows.filter(d => d.way == ways[1]), { x: "k", y: "q", stroke: "way", strokeWidth: 2, strokeDasharray: "6,4" }),
                Plot.dot(rows.filter(d => d.k == k), { x: "k", y: "q", fill: "way", r: 6 }),
            ],
        })
        """,
        variables={"rows": [{"k": i + 1, "q": 100 * q, "way": w} for w, v in _line.items() for i, q in enumerate(v)], "ways": list(_ways), "k": _k},
        width=640,
        height=250,
    )
    _right = right_choice_shared(_d, _k)
    mo.vstack(
        [
            draws,
            draws_plot,
            mo.md(rf"""
            With shared errors {_k} copies choose right in **{100 * _right:.0f} %** of the cases, with own errors in {100 * _line[_ways[1]][_k - 1]:.0f} %.
            A wrong choice costs {100 * _d:.0f} points of success. On average you lose {100 * _d:.0f} x {1 - _right:.3f} = **{100 * _d * (1 - _right):.1f} points**.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _m = measured_preview()
    _curve, _more = _m["by_draws"], _m["one_to_eight"]
    measured_draws_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { type: "log", base: 2, domain: [0.9, 27], ticks: [1, 2, 4, 8, 24], tickFormat: d => String(d), label: "copies of each approach" },
            y: { label: "picks of 100 starts", domain: [90, 100.4], grid: true },
            color: { legend: true, domain: worlds, range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.line(rows, { x: "k", y: "v", stroke: "world", strokeWidth: 2 }),
                Plot.dot(rows, { x: "k", y: "v", fill: "world", r: 5 }),
            ],
        })
        """,
        variables={"rows": [{"k": k, "v": v, "world": w} for w, d in _curve.items() for k, v in d.items()], "worlds": list(_curve)},
        width=640,
        height=230,
    )
    _a, _b = _more["from video"], _more["video, perturbed"]
    mo.vstack(
        [
            mo.md(rf"""
            **Do.** Predict first, then drag to check:

            1. Start at $K = 1$ and count up. When does the blue line pass 90 %?
            2. Set $\Delta = 0.02$. Many choices are now wrong. How much do they cost?
            3. Drag $p$ from 0.95 to 0.60. Which line moves?

            **Observe.** With a gap of 0.15, eight shared copies choose right in {100 * right_choice_shared(0.15, 8):.0f} % of the cases. Eight own copies reach {100 * right_choice_separate(0.95, 0.80, 8):.0f} %.
            The blue line passes 90 % at $K = 10$. Each further copy removes the same share of the remaining mistakes, so the first ones remove most.

            Plans that are nearly equal are hard to tell apart, but then a mistake is cheap.
            With one copy the average loss in this toy is never above {largest_loss(1):.1f} points, whatever the gap. With 8 copies it is never above {largest_loss(8):.1f}, with 24 never above {largest_loss(24):.1f}.

            Now the measurement. Here the program chooses among about seven approaches, and we count the picks after the choice:
            """),
            measured_draws_plot,
            mo.md(rf"""
            One copy already gives {_curve["from video"][1]:.0f} and {_curve["video, perturbed"][1]:.0f} picks of 100. Eight copies add {_a[0]:.1f} and {_b[0]:.1f} points.
            The 95 % intervals of this gain are {_a[1]} to {_a[2]} and {_b[1]} to {_b[2]} points. From 8 to 24 copies the first world gains nothing more.
            The program uses 8.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    check_draws = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_draws])
    return (check_draws,)


@app.cell(hide_code=True)
def _(check_draws, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_draws.value)})
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _m = measured_preview()
    _names = ("default", "first that fits", "preview")
    planner_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 20, marginTop: 40,
            fx: { domain: worlds, label: null }, x: { domain: names, axis: null },
            y: { domain: [55, 101], grid: true, label: "picks of 100 starts" },
            color: { legend: true, domain: names, range: ["#8a94a0", "#b45b1b", "#246bce"] },
            marks: [
                Plot.ruleX(rows, { fx: "world", x: "name", y1: "low", y2: "high", stroke: "name", strokeWidth: 2 }),
                Plot.dot(rows, { fx: "world", x: "name", y: "v", fill: "name", r: 5 }),
                Plot.text(rows, { fx: "world", x: "name", y: "low", text: d => String(d.v), dy: 12, fill: "#444444" }),
            ],
        })
        """,
        variables={"rows": [{"world": w, "name": n, "v": d[n][0], "low": d[n][1], "high": d[n][2]} for w, d in _m["planners"].items() for n in _names],
                   "worlds": list(_m["planners"]), "names": list(_names)},
        width=640,
        height=290,
    )

    def _points(v):
        return f"{v[0]:+.1f} ({v[1]:.1f} to {v[2]:.1f})" if v[0] else "0"

    _table = "\n".join(f"            | {w} | {_points(_m['gain_over_default'][w])} | {_points(_m['gain_over_first'][w])} |" for w in _m["planners"])
    _none, _high = _m["default_finds_nothing"], _m["highest_grasp"]
    mo.vstack(
        [
            mo.md(r"""
            ## 3. Does the preview choose better grasps?

            Three planners meet the same 100 starts in four worlds:

            - default: a short list with four tilts of the hand. It takes the first one that the arm reaches.
            - first that fits: a longer list with other directions, tilts and heights. It also takes the first one that the arm reaches.
            - preview: the same longer list, but the approach with the most working copies wins. A tie goes to the approach that moves the neighbours least.

            "Exact" uses the true shapes of our simulated test room. "From video" is rebuilt from a rendered video of an earlier version of that room.
            "Perturbed" tells the planner a wrong place, with the spreads of section 1. It also changes mass and friction for the final pick.
            Predict before you look: where does the longer list alone give the whole gain?
            """),
            planner_plot,
            mo.md(rf"""
            The lines are 95 % intervals from drawing the 100 starts again and again. For 100 of 100 this method gives no width. The Wilson interval is 96 to 100 % there.
            The table subtracts start by start, so a hard start counts against both planners. This is a paired comparison. In brackets: 95 % interval.

            | World | Preview minus default, points | Preview minus first that fits, points |
            |:---|:---:|:---:|
{_table}

            **Observe.** In the exact scene the longer list alone does it. The short list found no approach in {_none["exact"]} of 100 starts, and every approach of the long list works.
            So the preview has nothing left to choose. In the scene from video it adds 22 points to the longer list, and 15 in the perturbed world.

            The counts of the preview are means over three sets of random errors, so 98.3 is possible.
            The default plan has 72 picks and then 76 in the perturbed world. The intervals overlap widely, so do not read an advantage of errors into it.

            One more number keeps us modest. After we saw the results, we tried a simple rule: take the highest grasp.
            It gives {_high["from video"]} and {_high["video, perturbed"]} picks of 100 in the two worlds from video. We found the rule in these data, so this is no fair race.
            It shows that a good rule can get close for one tin on one table. The preview needed no such rule.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _p = measured_preview()["prediction"]
    _rows = "\n".join(f"    | {w} | {_p[w][0]} | {_p[w][1]} | {_p[w][2]} | {_p[w][3]} |" for w in ("from video", "video, perturbed"))
    mo.md(rf"""
    ## 4. How far can you trust a yes?

    The preview also makes a statement about each single approach. Say "yes" if at least half of its 24 copies work.
    The benchmark then executed every approach, so we can count who was right:

    | World | Yes, and it works | Yes, but it fails | No, but it works | No, and it fails |
    |:---|:---:|:---:|:---:|:---:|
{_rows}

    Two rates describe the preview from video. It says yes to $h$ = 451 of 527 working approaches, or 86 %. It also says yes to $f$ = 20 of 172 failing ones, or 12 %.
    How much a yes is worth also depends on $\pi$, the share of approaches that work at all. That share was 75 %.
    This is the rule of Bayes, see [Bayes rule](../foundations/04_bayes_rule.py).

    With $\pi = 0.75$: $0.75 \cdot 0.86 = 0.645$ and $0.25 \cdot 0.12 = 0.03$. A yes is right in $0.645 / 0.675 = 96$ % of the cases.
    Predict before you drag: is a yes still that good if only one approach in five works?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    base = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{a yes is right} &= \frac{\pi h}{\pi h + (1 - \pi) f},\qquad h = 0.86 \\[6pt]"
                r"\pi &= \note{pp}{\tangle{p}},\qquad f = \note{ff}{\tangle{f}}"
                r"\end{aligned}"
            ),
            parameters={
                "p": {"value": 0.75, "min_value": 0.05, "max_value": 0.95, "step": 0.01, "digits": 2, "color": WEIGHT},
                "f": {"value": 0.12, "min_value": 0.0, "max_value": 0.6, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={"pp": "approaches that work", "ff": "yes to a failing one"},
            theme="light",
        )
    )
    return (base,)


@app.cell(hide_code=True)
def _(ObservablePlot, base, mo):
    _p, _f = float(base.values["p"]), float(base.values["f"])
    _yes, _no = trust(_p, 0.86, _f)
    _names = ("yes, works", "yes, fails", "no, works", "no, fails")
    _exact = np.array([_p * 0.86, (1 - _p) * _f, _p * 0.14, (1 - _p) * (1 - _f)]) * 100
    _count = np.floor(_exact).astype(int)
    for _i in np.argsort(_count - _exact, kind="stable")[: 100 - _count.sum()]:
        _count[_i] += 1
    _kinds = [n for n, c in zip(_names, _count) for _ in range(c)]
    trust_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 10, marginRight: 10, marginTop: 5, marginBottom: 5,
            x: { domain: [-0.7, 24.7], axis: null }, y: { domain: [3.6, -0.6], axis: null },
            color: { legend: true, domain: names, range: ["#246bce", "#b45b1b", "#9cc0ee", "#c9cdd2"] },
            marks: [Plot.dot(rows, { x: "x", y: "y", fill: "kind", r: 9 })],
        })
        """,
        variables={"rows": [{"x": i // 4, "y": i % 4, "kind": k} for i, k in enumerate(_kinds)], "names": list(_names)},
        width=640,
        height=120,
    )
    mo.vstack(
        [
            base,
            trust_plot,
            mo.md(rf"""
            Each dot stands for one of 100 approaches. A yes is right in **{100 * _yes:.0f} %** of the cases, a no in **{100 * _no:.0f} %**.
            This is a computation. It assumes that $h$ and $f$ stay the same when $\pi$ changes.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured_preview()
    _s, _b = _m["slippery"], _m["best_of_eight"]
    mo.md(rf"""
    **Analogy.** A weather app says "rain" on nearly every rainy day. In a desert its "rain" is still often wrong, because it hardly ever rains there.

    **Do.** Predict first, then drag to check:

    1. Drag $\pi$ down to 0.20. How good is a yes now?
    2. Go back to $\pi = 0.75$ and set $f = 0$. What happens to a yes, and what to a no?

    **Observe.** At $\pi = 0.20$ a yes is right in only {100 * trust(0.2, 0.86, 0.12)[0]:.0f} % of the cases. With $f = 0$ a yes is always right, but a no is still wrong now and then.

    The measured counts say the same. From video, a yes was right for 451 of 471 approaches (96 %) and a no for 152 of 228 (67 %).
    In the perturbed world it was 435 of 469 (93 %) and 129 of 218 (59 %).
    So trust a yes and doubt a no. For a choice that is enough. The robot needs one good approach, and it may miss others.

    Does the preview notice a hopeless case? As a control we gave the hand a friction of {_s["friction"]}, in the copies and in the final pick.
    MuJoCo lifted the tin in {_s["lifted"]} of {_s["approaches"]} approaches. In the preview {_s["copies_lifted"]} of {_s["copies"]:,} copies lifted it. So the preview sees the problem.
    But our program does not act on it. It takes the best rate, even if that is zero.

    A rule that stops would be easy here. In the {_s["episodes"]} slippery starts no approach passed more than {_b["slippery"]} of its 8 copies. In the 400 normal starts the chosen approach always passed all {_b["normal"]}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_trust = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_trust])
    return (check_trust,)


@app.cell(hide_code=True)
def _(check_trust, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_trust.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured_preview()
    mo.md(rf"""
    ## 5. The bill: 56 copies for one pick

    Each of about seven approaches runs in eight copies. One copy plays the whole motion of {_m["motion_s"]} s in small steps.
    One processor core needs {_m["copy_s"]} s for it. We write $A$ for the approaches, $K$ for the copies of each, and $c$ for the seconds of one copy.
    $W$ copies run at the same time. Then the robot waits

    $$t = c \cdot \left\lceil \frac{{A K}}{{W}} \right\rceil.$$

    The brackets round up: the last group of copies takes as long as a full one. With one core: $1.86 \cdot 56 = 104$ s.
    We measured {_m["core_s"]} core seconds (median of the 100 starts from video). Predict before you drag: what is the shortest wait that you can buy?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    bill = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"t = 1.86\ \text{s} \cdot \left\lceil \frac{\note{aa}{\tangle{A}} \cdot \tangle{K}}{\tangle{W}} \right\rceil"
                r"\qquad K = \note{kk}{\tangle{K}},\qquad W = \note{ww}{\tangle{W}}"
            ),
            parameters={
                "A": {"value": 7, "min_value": 1, "max_value": 12, "step": 1, "digits": 0, "color": MODEL},
                "K": {"value": 8, "min_value": 1, "max_value": 32, "step": 1, "digits": 0, "color": MODEL},
                "W": {"value": 1, "min_value": 1, "max_value": 64, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"aa": "approaches", "kk": "copies of each", "ww": "copies at the same time"},
            theme="light",
        )
    )
    return (bill,)


@app.cell(hide_code=True)
def _(ObservablePlot, bill, mo):
    _a, _k, _w = (int(bill.values[n]) for n in "AKW")
    _c = measured_preview()["copy_s"]
    _t = waiting_time(_a, _k, _w, _c)
    bill_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "copies at the same time", domain: [0, 65] },
            y: { type: "log", label: "wait, seconds", domain: [1, 900], ticks: [1, 2, 10, 20, 100, 200], tickFormat: d => String(d), grid: true },
            marks: [
                Plot.line(rows, { x: "w", y: "t", stroke: "#6f5cbd", strokeWidth: 2, curve: "step-after" }),
                Plot.dot([{ w, t }], { x: "w", y: "t", fill: "#6f5cbd", r: 6 }),
            ],
        })
        """,
        variables={"rows": [{"w": i, "t": waiting_time(_a, _k, i, _c)} for i in range(1, 65)], "w": _w, "t": _t},
        width=640,
        height=240,
    )
    mo.vstack(
        [
            bill,
            bill_plot,
            mo.md(rf"""
            {_a} x {_k} = {_a * _k} copies, {_w} at the same time: the robot waits **{_t:.1f} s**. The scale of the wait is logarithmic.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = measured_preview()["copy_s"]
    mo.md(rf"""
    **Analogy.** One cook fries 56 eggs one after the other. A pan with room for 56 eggs is done after one egg's time.

    **Do.** Predict first, then drag to check:

    1. Drag $W$ from 1 to 8. How much shorter is the wait?
    2. Drag $W$ to 56 and then to 64. What changes?
    3. Set $W = 56$ and $K = 32$. What do the extra copies cost now?

    **Observe.** Eight copies at a time cut the wait from {waiting_time(7, 8, 1, _c):.0f} s to {waiting_time(7, 8, 8, _c):.0f} s. At $W = 56$ it is {_c} s, the time of one copy.
    More than 56 change nothing, because no copy is left to start. With $K = 32$ there are 224 copies, and the wait grows to {waiting_time(7, 32, 56, _c):.1f} s.

    No copy waits for a result of another one. All of them run the same program with other numbers. A graphics card is built for that kind of work.
    The paper reports 4,096 copies from one snapshot of a robot cell at the same time. That is their number, not ours.
    The released package holds the graphics code for one family of cards, which we do not have ([`mmp.sh`](../../real2sim2real/envs/mmp.sh)). So all our times come from processor cores.
    Our program gives each approach to one core, so more than seven cores do not help it.
    A wait of this length fits before a motion. It does not fit into a control loop that decides ten times a second.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bill = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(5)])
    mo.vstack([mo.md("Check section 5 before you go on. Answer, then open the line below."), *check_bill])
    return (check_bill,)


@app.cell(hide_code=True)
def _(check_bill, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(5, check_bill.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: copies with shared errors": mo.md(r"""
            Both plans meet the same error $e$. The narrow plan works if $\lvert e\rvert < a_{narrow}$, the wide one if $\lvert e\rvert < a_{wide}$.
            So every copy has one of three results: both work, only the wide one works, or both fail. Only the second result tells the plans apart.
            Its chance is the difference of the two shares, $\Delta$. The copies are independent, so by T2 none of $K$ copies tells them apart with the chance $(1 - \Delta)^K$.
            Then the counts are equal, and a coin is wrong in half of these cases. In all other cases the wide plan has the higher count.

            A wrong choice costs $\Delta$. The average loss is $\tfrac{1}{2}\,\Delta\,(1 - \Delta)^K$. Its slope is zero at $\Delta = 1/(K + 1)$.
            For $K = 8$ this gives $\tfrac{1}{2} \cdot \tfrac{1}{9} \cdot (8/9)^8 = 0.022$, or 2.2 points.
            `test_right_choice_by_brute_force` writes down every row of copies, and `test_largest_loss_by_search` tries all gaps.
            """),
            "Derivation: what a yes is worth": mo.md(r"""
            Take 100 approaches. $100\,\pi$ of them work, and the preview says yes to the share $h$ of these: $100\,\pi h$ right answers.
            The other $100\,(1 - \pi)$ fail, and the preview says yes to the share $f$ of these: $100\,(1 - \pi) f$ wrong answers.
            A yes is right with the share of the first number in the sum of both. For a no, swap the roles:

            $$\text{a no is right} = \frac{(1 - \pi)(1 - f)}{(1 - \pi)(1 - f) + \pi\,(1 - h)}.$$

            `test_trust_against_the_counts` puts the measured rates in and gets the measured shares back.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. What the preview can and cannot promise

    | Question | Answer |
    |:---|:---|
    | Which errors does it cover? | Those that we draw: place, turn, friction and mass, with the spreads that we chose |
    | Which error does it miss? | A wrong scan. Both engines read the same shapes and masses (T3) |
    | What do the copies leave out? | The arm. The hand follows its path exactly, and only the fingers can give way |
    | Why two engines? | The copies then do not repeat the contact solver of the final pick |
    | What did we test? | One tin in two scenes, 100 starts each, in simulation |

    A real test would compare picks with and without the preview on a real arm. We have not done that.

    Other chapters use the same thought in another place. [MPPI](../robotics/19_mppi.py) also tries many random motions in a model, but it averages them.
    The lesson [Control with 1000 random tries](../../fundamentals/mppi/README.md) builds that controller in full. [Sim2sim](59_sim2sim.py) also tests in a second simulator.
    For the scan that both engines trust, see [From a few photos to a robot pick](73_photos_to_pick.py), section 3.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 7. Teach back

            **Teach back.** A colleague says: "The preview passed all 8 copies, so the real robot will pick the tin."
            Which part would you accept? Which two checks are still missing?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Accept: this grasp survives errors of the size that we drew, in a scene with these shapes.
            Missing is a check of the scan, because every copy inherits its mistakes. Measure one length of the real tin.
            Missing is also the arm. The copies move the hand exactly, and a real arm does not. Try the pick slowly on the real robot.
            """)}),
            mo.md(r"""
            **Gap check.** If you would take the first plan that fits, reread section 1. If you would try 1,000 copies, reread section 2.
            If you believed a no as much as a yes, reread section 4.
            For the way the hand reaches a planned pose, see [Moving the hand to a point](52_hand_to_point_ik.py).
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 8. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
