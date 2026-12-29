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
    from itertools import combinations

    import numpy as np


@app.function
def measured_looks():
    """Every measured number of this notebook.

    Source: real2sim2real/results/r2s2r_looks_probe.json (probe), r2s2r_policy_looks.json (policy, p), r2s2r_relook.json (cost),
    r2s2r_replay_check.json (replay), r2s2r_norm_check.json (policy_motions) and renderers.json (renderers: 1,024 worlds, 128 x 128 pixels).
    """
    return {
        # Three training runs each: (median error in mm, pictures of 500 with an error below 20 mm).
        # Outer key: the training pictures. Inner key: the test pictures.
        "probe": {
            "clean": {"clean": [(2.34, 499), (2.27, 497), (2.41, 499)], "training looks": [(28.45, 189), (14.27, 323), (20.77, 245)],
                      "held-out looks": [(40.16, 108), (28.04, 160), (36.46, 115)]},
            "changed pixels": {"clean": [(2.24, 499), (4.02, 482), (2.30, 498)], "training looks": [(8.69, 387), (16.84, 287), (9.17, 391)],
                               "held-out looks": [(16.91, 282), (34.89, 153), (17.52, 275)]},
            "random looks": {"clean": [(3.08, 495), (2.53, 499), (3.30, 490)], "training looks": [(4.37, 491), (3.42, 496), (4.72, 479)],
                             "held-out looks": [(12.03, 377), (12.15, 388), (15.92, 315)]},
        },
        "probe_layouts": (3000, 500),
        "probe_guess_mm": 166.0,
        # Successes of 100 starts for each of four training runs.
        "policy": {
            "clean": {"clean": [5, 15, 34, 10], "training looks": [3, 6, 10, 5], "held-out looks": [1, 12, 13, 7]},
            "random looks": {"clean": [0, 20, 8, 3], "training looks": [1, 24, 5, 6], "held-out looks": [0, 21, 2, 5]},
        },
        "policy_interval": {"clean": {"clean": (12.7, 19.9), "training looks": (4.1, 8.8), "held-out looks": (5.9, 11.4)},
                            "random looks": {"clean": (5.5, 10.8), "training looks": (6.6, 12.2), "held-out looks": (4.9, 9.9)}},
        "policy_motions": 390,
        "policy_p": {"clean": 0.371, "training looks": 0.857, "held-out looks": 0.886},
        "cost": {"motions": 24, "successes": 22, "episodes": 88, "clean_looks": 22, "physics_s": 4.2, "look_s": 7.1},
        "replay": {"frames": 169, "gray_levels_before": 148, "gray_levels_after": 1},
        "renderers": {"Newton Warp": 12207, "OVRTX": 114007},
    }


@app.function
def toy_weights(r, s):
    """The best weights of the toy of section 1: (weight of the tin, weight of the shade).

    Positions spread 10 cm. The tin reading errs by s cm. The shade reading errs by 1 cm, plus the random change r.
    """
    tin, shade = 1 / s**2, 1 / (1 + r**2)
    total = 1 / 10**2 + tin + shade
    return tin / total, shade / total


@app.function
def toy_errors(w_tin, w_shade, s):
    """Typical (root mean square) error in cm of the weighted sum: (on the table of the training, on a new table)."""
    reading = (w_tin * s) ** 2
    known = math.sqrt((1 - w_tin - w_shade) ** 2 * 100 + reading + w_shade**2)
    new = math.sqrt((1 - w_tin) ** 2 * 100 + reading + w_shade**2 * 101)
    return known, new


@app.function
def toy_pictures(n, seed, s, r=0.0, new_table=False):
    """n toy pictures: the two readings (tin, shade) and the true position, all in cm.

    On a new table the shade spreads as before, but it has nothing to do with the tin.
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((5, n))
    position = 10 * z[0]
    shade = math.sqrt(101) * z[4] if new_table else position + z[2] + r * z[3]
    return np.c_[position + s * z[1], shade], position


@app.function
def train_toy(r, s, seed=0, n=2000):
    """Least squares on n toy pictures whose shade got a random change of the strength r."""
    readings, position = toy_pictures(n, seed, s, r)
    weights = np.linalg.lstsq(readings, position, rcond=None)[0]
    return float(weights[0]), float(weights[1])


@app.function
def drawing_time(looks, physics_s, look_s):
    """Seconds for one motion in all its looks: (physics once, physics again for every look)."""
    return physics_s + looks * look_s, looks * (physics_s + look_s)


@app.function
def deal_gaps(a, b):
    """The gap between the group means for every way to deal the runs of both groups again: mean of the first part minus the rest."""
    runs, size = [*a, *b], len(a)
    total = sum(runs)
    return np.array([sum(c) / size - (total - sum(c)) / len(b) for c in combinations(runs, size)])


@app.function
def permutation_p(a, b):
    """Two-sided exact p value: the share of deals with a gap at least as large as the one that we saw."""
    seen = abs(sum(a) / len(a) - sum(b) / len(b))
    return float(np.mean(np.abs(deal_gaps(a, b)) >= seen - 1e-9))


@app.function
def smallest_p(n):
    """The smallest p value of the test with n runs in each group: only the seen deal and its mirror image count."""
    return 2 / math.comb(2 * n, n)


@app.function
def chance_to_notice(n, spread, gains, experiments=1000, seed=0):
    """How often the test with n runs in each group gives p <= 0.05, for each true gain. Runs scatter normally with `spread`.

    Toy: `experiments` simulated comparisons. The signs of one deal and of its mirror image differ only by a minus.
    """
    deals = np.array([[1.0 if i in c else -1.0 for i in range(2 * n)] for c in combinations(range(2 * n), n) if 0 in c])
    noise = spread * np.random.default_rng(seed).standard_normal((experiments, 2 * n)) @ deals.T
    shift = deals[:, :n].sum(1)
    own = int(np.flatnonzero(shift == n)[0])
    out = []
    for g in gains:
        gaps = np.abs(noise + g * shift)
        out.append(float(np.mean(np.mean(gaps >= gaps[:, [own]] - 1e-9, axis=1) <= 0.05)))
    return out


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why can a network that scores well on its own table fail on another one?",
         "It may use a cue that agrees with the answer only there, such as the shade of the table."),
        ("What does a random table color in the training pictures do to a least-squares fit?",
         "It makes the color a bad cue. The weight moves to the cues that still agree with the answer, such as the tin."),
        ("Why can one recorded motion serve many pictures?",
         "The physics never reads a color. States, actions and the success label stay the same for each look."),
        ("Which part of a scene must keep its color?",
         "What the order names. If the order says red tin, the tin stays red. Otherwise the order becomes false."),
        ("What is the smallest p value of a permutation test with four training runs against four?",
         "2 of 70, about 0.029. Only the seen deal and its mirror image are that extreme."),
        ("Four runs against four show no benefit. Does the idea have no effect?",
         "Not shown is all that you can say. With this scatter, a real gain of 10 points stays unnoticed in most such tests."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Training makes the error small",
         "A least-squares fit picks the weights with the smallest mean squared error on its training pictures."),
        ("T2", "Physics reads no color",
         "The next state of the simulated world follows from its state and the motor commands. No color and no light enters."),
        ("T3", "Equal groups can be dealt again",
         "If the training pictures make no difference, every way to deal the runs into two groups is equally likely."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "A false cue takes the weight", ["T1"]),
        ("R", "Random looks break that cue", ["C"]),
        ("P", "One motion, many labelled pictures", ["T2"]),
        ("N", "Looks help a network to see", ["R", "P"]),
        ("L", "Luck between training runs", ["T3"]),
        ("G", "Do looks help the robot?", ["N", "L"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "A robot succeeds in 33 of 400 tries. Roughly which range of true rates fits that count?",
         "6 to 11 %", ["8.2 to 8.3 %", "0 to 50 %"],
         "400 tries leave a few points of doubt. If this was new, read [Success rates and their error bars](../learning/04_success_rate_intervals.py)."),
        ("footing", "Where do the demonstrations of this simulated robot come from?",
         "A script with a fixed plan", ["A person with a joystick", "A network that explores"],
         "The script reads the positions from the simulator. If this was new, read [The scripted teacher](55_scripted_expert.py)."),
        (1, "The shade of the table predicts the position well in the training pictures. What does a least-squares fit do?",
         "It gives the shade weight", ["It ignores the background", "It asks for more pictures"],
         "The fit only sees which cue makes the error small (T1). It cannot know that the shade is an accident."),
        (1, "We give each training picture a random table shade. What happens to the error on the old table?",
         "It rises a little", ["It falls to zero", "It stays exactly equal"],
         "The network loses a cue that did work there. On a new table it gains much more."),
        (2, "One motion gets four looks. Which part of the data differs between the four episodes?",
         "Only the pictures", ["The pictures and actions", "The success labels"],
         "No color enters the physics (T2). States, actions and labels are the same."),
        (2, "A policy steers by the camera picture. You want its score under a new look. What must run again?",
         "Physics and drawing", ["Only the drawing", "Only the training"],
         "This policy picks its actions from the pictures. Another look can lead to another motion."),
        (4, "The test compares four training runs with four. Why not 400 episodes with 400?",
         "Runs differ a lot by luck", ["400 is too much to count", "Episodes have no result"],
         "The same data gave 5 successes with one seed and 34 with another. The 100 episodes of one run share that luck."),
        (5, "Three runs against three. All three new runs are better. What is the p value of the permutation test?",
         "1/10", ["1/20", "1/64"],
         "There are 20 deals. The seen one and its mirror image are the most extreme: 2 of 20. Below 5 % is out of reach."),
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
def test_toy_weights_solve_the_normal_equations():
    # Second way: the covariance of the two readings, and their covariance with the position.
    for r in (0.0, 1.0, 4.5, 20.0):
        for s in (1.0, 3.0, 6.0):
            cov = np.array([[100 + s**2, 100.0], [100.0, 101 + r**2]])
            assert np.allclose(toy_weights(r, s), np.linalg.solve(cov, [100.0, 100.0]), rtol=1e-12)


@app.function
def test_the_trained_toy_matches_the_formulas():
    # 200,000 pictures: standard error of a weight below 0.003 and of an error below 0.03 cm in every case here.
    for r, s in ((0.0, 3.0), (6.0, 3.0), (20.0, 1.0)):
        weights = train_toy(r, s, seed=1, n=200_000)
        assert np.allclose(weights, toy_weights(r, s), atol=0.015)
        for new_table, expected in zip((False, True), toy_errors(*weights, s)):
            readings, position = toy_pictures(200_000, 2, s, new_table=new_table)
            assert abs(np.sqrt(np.mean((readings @ np.array(weights) - position) ** 2)) - expected) < 0.12


@app.function
def test_drawing_time_against_a_clock():
    for looks in (1, 4, 30):
        once = 4.2 + sum(7.1 for _ in range(looks))
        again = sum(4.2 + 7.1 for _ in range(looks))
        assert np.allclose(drawing_time(looks, 4.2, 7.1), (once, again))
    assert drawing_time(1, 4.2, 7.1)[0] == drawing_time(1, 4.2, 7.1)[1]


@app.function
def test_permutation_against_shuffled_cards():
    # The p values of the result file, and a second way: shuffle the eight cards 100,000 times (standard error 0.0016).
    m, rng = measured_looks(), np.random.default_rng(0)
    for look, expected in m["policy_p"].items():
        a, b = m["policy"]["random looks"][look], m["policy"]["clean"][look]
        assert abs(permutation_p(a, b) - expected) < 5e-4
        cards = rng.permuted(np.tile([*a, *b], (100_000, 1)), axis=1)
        gaps = np.abs(cards[:, :4].mean(1) - cards[:, 4:].mean(1))
        assert abs(np.mean(gaps >= abs(np.mean(a) - np.mean(b)) - 1e-9) - expected) < 0.008


@app.function
def test_smallest_p_with_separated_groups():
    for n in range(2, 7):
        assert abs(permutation_p(list(range(100, 100 + n)), list(range(n))) - smallest_p(n)) < 1e-12
    assert smallest_p(3) == 0.1 and smallest_p(4) == 2 / 70


@app.function
def test_chance_to_notice():
    # Second way: the slow test, one experiment after the other, on the same random numbers.
    slow = []
    noise = 8 * np.random.default_rng(0).standard_normal((200, 8))
    for row in noise:
        slow.append(permutation_p(list(row[:4] + 10), list(row[4:])) <= 0.05)
    assert chance_to_notice(4, 8, [10], experiments=200) == [np.mean(slow)]
    # Without a real gain the test raises a false alarm in at most 5 % of the experiments (here 2 of 70).
    assert chance_to_notice(4, 8, [0])[0] < 0.05 and chance_to_notice(3, 8, [0, 40]) == [0.0, 0.0]


@app.function
def test_numbers_that_the_text_quotes():
    m = measured_looks()
    known, new = toy_errors(*toy_weights(0, 3), 3)
    assert [round(w, 2) for w in toy_weights(0, 3)] == [0.10, 0.89] and [round(known, 1), round(new, 1)] == [0.9, 12.7]
    assert toy_weights(8.5, 3)[1] > 0.1 > toy_weights(9, 3)[1]
    assert [round(e, 1) for e in toy_errors(*toy_weights(20, 3), 3)] == [2.8, 2.9]
    assert [round(w, 2) for w in toy_weights(0, 1)] == [0.5, 0.5] and round(toy_errors(*toy_weights(0, 1), 1)[1], 1) == 7.1
    c = m["cost"]
    assert np.allclose(drawing_time(4, c["physics_s"], c["look_s"]), (32.6, 45.2))
    assert c["episodes"] == 4 * c["successes"]
    mean_mm = {t: {k: round(float(np.mean([v[0] for v in x])), 1) for k, x in d.items()} for t, d in m["probe"].items()}
    assert [mean_mm[t]["clean"] for t in m["probe"]] == [2.3, 2.9, 3.0]
    assert [mean_mm[t]["held-out looks"] for t in m["probe"]] == [34.9, 23.1, 13.4]
    share = {t: round(sum(v[1] for v in d["held-out looks"]) / 15) for t, d in m["probe"].items()}
    assert share == {"clean": 26, "changed pixels": 47, "random looks": 72}
    held = {t: d["held-out looks"] for t, d in m["policy"].items()}
    assert sum(held["clean"]) == 33 and sum(held["random looks"]) == 28
    shifted = [permutation_p([v + g for v in held["random looks"]], held["clean"]) for g in range(31)]
    assert [g for g, p in enumerate(shifted) if p <= 0.05][0] == 14 and min(shifted) == 2 / 70
    spread = math.sqrt((np.var(held["clean"], ddof=1) + np.var(held["random looks"], ddof=1)) / 2)
    assert round(spread, 1) == 7.8
    found = chance_to_notice(4, 8, [10, 25])
    assert 0.17 < found[0] < 0.25 and 0.83 < found[1] < 0.91


@app.function
def test_quiz_answers():
    assert permutation_p([7, 8, 9], [1, 2, 3]) == 0.1
    low, high = measured_looks()["policy_interval"]["clean"]["held-out looks"]
    assert (round(low), round(high)) == (6, 11)
    w0, w1 = toy_weights(0, 3), toy_weights(10, 3)
    assert toy_errors(*w1, 3)[0] > toy_errors(*w0, 3)[0] and toy_errors(*w1, 3)[1] < toy_errors(*w0, 3)[1] / 3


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    _p = measured_looks()["policy"]["clean"]
    mo.md(rf"""
    # One motion, many looks: record once, draw in many colors

    A simulated robot learns from pictures to move a red tin on a brown table. Then the table turns purple and the light changes.
    The task stays the same, but the picture does not. Four such policies solve {sum(_p["clean"])} of 400 tries at the brown table.
    With tables and light that they never saw, they solve {sum(_p["held-out looks"])} of 400.

    So the project records each motion once and draws it several times. Each drawing has other colors and other light.
    A changed appearance of the same scene is called a **look**. Random looks in the training are one form of
    **domain randomization**: change what must not matter ([Tobin et al., 2017](https://arxiv.org/abs/1703.06907)).
    This notebook asks three questions. Why could this work? What does it cost? Did it help our robot?

    | Where this idea lives in the repository | File |
    |:---|:---|
    | Record a motion without a camera, draw it later | [`relook.py`](../../real2sim2real/r2s2r/relook.py) |
    | A small network that finds the tin under new looks | [`looks_probe.py`](../../real2sim2real/r2s2r/looks_probe.py) |
    | The comparison of eight robot policies | [`look_compare.py`](../../real2sim2real/r2s2r/look_compare.py) |
    | The lesson with all results | [`r2s2r/`](../../real2sim2real/r2s2r/README.md) |

    The split into physics first and pictures later follows [InSpatio-R2S2R](https://arxiv.org/abs/2612.21930) (InSpatio Team, 2026).
    Our numbers on looks come from one simulated table scene in MuJoCo. No real robot moved.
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
    ## 1. A network takes the cue that is easiest to read

    A cue is anything in the picture that changes with the answer. A network cannot tell a true cue from an accident.
    It keeps whatever makes the error on its training pictures small (T1).

    Here is a toy. A network must say how far right the tin stands, in cm from the middle of the table.
    The positions spread by 10 cm around the middle. Each picture offers two readings of the position:

    - The tin itself, $x_{tin}$. This cue is true, but the tin is small and blurred. The reading errs by $s = 3$ cm.
    - The shade of the table, $x_{shade}$. We recorded in the evening and moved the tin a bit further right each time.
      So a darker table goes with a tin further right. This reading errs by only 1 cm.

    The shade is a false cue. On another table it says nothing about the tin.
    Now we change the shade of each training picture at random. The strength $r$ says how many cm of error this puts on the shade reading.
    Predict before you drag: which cue gets more weight at $r = 0$?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    cue = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{position} &= w_{tin}\,x_{tin} + w_{shade}\,x_{shade} \\[6pt]"
                r"w_{shade} &= \frac{1/(1^2 + r^2)}{1/10^2 + 1/s^2 + 1/(1^2 + r^2)} \\[6pt]"
                r"r &= \note{rr}{\tangle{r}}\ \text{cm},\qquad s = \note{ss}{\tangle{s}}\ \text{cm}"
                r"\end{aligned}"
            ),
            parameters={
                "r": {"value": 0.0, "min_value": 0.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
                "s": {"value": 3.0, "min_value": 1.0, "max_value": 6.0, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
            },
            notes={"rr": "random change of the shade", "ss": "error of the tin reading"},
            theme="light",
        )
    )
    return (cue,)


@app.cell(hide_code=True)
def _(ObservablePlot, cue, mo):
    _r, _s = float(cue.values["r"]), float(cue.values["s"])
    _w = train_toy(_r, _s)
    _grid = np.arange(0, 20.01, 0.5)
    _tables = ("table of the training", "new table")
    _known, _new = toy_errors(*_w, _s)
    weight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 120, marginRight: 40, marginBottom: 36,
            x: { domain: [0, 1.02], label: "weight after the training", grid: true }, y: { domain: ["the tin", "the shade"], label: null },
            marks: [
                Plot.barX(rows, { x: "w", y: "cue", fill: d => d.cue == "the tin" ? "#147a68" : "#b45b1b" }),
                Plot.text(rows, { x: "w", y: "cue", text: d => d.w.toFixed(2), textAnchor: "start", dx: 5 }),
                Plot.ruleX([0]),
            ],
        })
        """,
        variables={"rows": [{"cue": "the tin", "w": _w[0]}, {"cue": "the shade", "w": _w[1]}]},
        width=640,
        height=110,
    )
    error_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "random change of the shade r, cm", domain: [0, 20] }, y: { label: "typical error, cm", domain: [0, 14], grid: true },
            color: { legend: true, domain: tables, range: ["#246bce", "#a23b78"] },
            marks: [
                Plot.ruleY([10], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.text([{ x: 20, y: 10 }], { x: "x", y: "y", text: d => "always say: the middle", textAnchor: "end", dy: -8, fill: "#666666" }),
                Plot.ruleX([r], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(rows, { x: "r", y: "e", stroke: "table", strokeWidth: 2 }),
                Plot.dot(now, { x: "r", y: "e", fill: "table", r: 6 }),
            ],
        })
        """,
        variables={"rows": [{"r": float(g), "e": e, "table": t} for g in _grid
                            for t, e in zip(_tables, toy_errors(*toy_weights(g, _s), _s))],
                   "now": [{"r": _r, "e": _known, "table": _tables[0]}, {"r": _r, "e": _new, "table": _tables[1]}],
                   "r": _r, "tables": list(_tables)},
        width=640,
        height=260,
    )
    mo.vstack(
        [
            cue,
            weight_plot,
            error_plot,
            mo.md(rf"""
            The bars are the weights that a least-squares fit finds on 2,000 toy pictures. The lines show the errors that the best weights give.
            Typical error with your numbers: **{_known:.1f} cm** on the table of the training, **{_new:.1f} cm** on a new table.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _w0, _wn = toy_weights(0, 3), toy_weights(20, 3)
    _known0, _new0 = toy_errors(*_w0, 3)
    _known1, _new1 = toy_errors(*_wn, 3)
    _even, _new_even = toy_weights(0, 1), toy_errors(*toy_weights(0, 1), 1)[1]
    mo.md(rf"""
    **Analogy.** A pupil learns for a test with an old answer sheet. The answer to question 3 was always B.
    So the pupil learns the letter and not the sum. The next test has a new order.

    **Do.** Predict first, then drag to check:

    1. Keep $r = 0$. Compare the two errors with the dashed line.
    2. Drag $r$ up. When does the shade weigh less than 0.1?
    3. Go back to $r = 0$ and set $s = 1$. Now the tin is as easy to read as the shade. Is the network safe?

    **Observe.** At $r = 0$ the shade takes a weight of {_w0[1]:.2f} and the tin only {_w0[0]:.2f}.
    On its own table the network errs by {_known0:.1f} cm and looks excellent. On a new table it errs by {_new0:.1f} cm.
    That is worse than always saying "the middle", which errs by 10 cm.

    From $r = 9$ cm on, the shade weighs less than 0.1. At $r = 20$ cm the error on a new table is {_new1:.1f} cm.
    This has a price. On the old table the error rises from {_known0:.1f} to {_known1:.1f} cm, because a cue that worked there is gone.
    At $s = 1$ and $r = 0$ both cues get {_even[0]:.2f}. The new table still costs {_new_even:.1f} cm. A clear view of the tin alone does not help.

    This habit of networks has a name: shortcut learning ([Geirhos et al., 2020](https://arxiv.org/abs/2004.07780)).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cue = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_cue])
    return (check_cue,)


@app.cell(hide_code=True)
def _(check_cue, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_cue.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured_looks()
    _c, _r = _m["cost"], _m["replay"]
    mo.md(rf"""
    ## 2. Compute the motion once, draw it often

    Now the pictures need many colors. Must the robot repeat the motion for each color?
    No. The simulator computes the next state from the present state and the motor commands (T2). It never asks for a color.
    Our demonstrations come from a script. It reads the positions from the simulator, so the pictures do not steer it either.

    `relook.py` uses this. It runs the motion without a camera and writes down all joint positions at each step.
    It throws failed motions away. Then it puts the positions back, frame by frame, and draws them in each look.
    States, actions and the success label stay the same. So each motion gives several labelled episodes.

    | A look changes | A look keeps |
    |:---|:---|
    | Color of the table and of the room | Shape, mass, friction and motion |
    | Place, strength and surrounding part of the light | Place of the cameras |
    | Exposure, color balance and noise of the picture | Color of the things on the table: "red tin" must stay true |

    Is the later drawing the same picture? We compared one episode of {_r["frames"]} frames. States and actions were identical.
    The pictures first differed by up to {_r["gray_levels_before"]} of 255 gray levels, at the edges of moving parts.
    The normal recording showed the bodies one simulation step late. With updated bodies the largest difference is {_r["gray_levels_after"]} gray level.

    What does it cost? One motion needs $p$ seconds of physics. One look needs $d$ seconds to draw and save. $N$ is the number of looks.
    We measured $p = {_c["physics_s"]}$ s and $d = {_c["look_s"]}$ s, each on one of 12 processes. For $N = 4$:
    $4.2 + 4 \cdot 7.1 = 32.6$ s with the motion computed once, and $4 \cdot (4.2 + 7.1) = 45.2$ s with a new run for each look.
    Predict before you drag: does the saving grow without limit when $N$ grows?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    _c = measured_looks()["cost"]
    cost = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"t_{once} &= p + N d,\qquad t_{again} = N\,(p + d),\qquad N = \note{nn}{\tangle{N}} \\[6pt]"
                r"p &= \note{pp}{\tangle{p}}\ \text{s},\qquad d = \note{dd}{\tangle{d}}\ \text{s}"
                r"\end{aligned}"
            ),
            parameters={
                "N": {"value": 4, "min_value": 1, "max_value": 40, "step": 1, "digits": 0, "color": MODEL},
                "p": {"value": _c["physics_s"], "min_value": 0.2, "max_value": 30.0, "step": 0.2, "digits": 1, "color": DATA},
                "d": {"value": _c["look_s"], "min_value": 0.1, "max_value": 15.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={"nn": "looks", "pp": "physics of one motion", "dd": "drawing and saving one look"},
            theme="light",
        )
    )
    return (cost,)


@app.cell(hide_code=True)
def _(ObservablePlot, cost, mo):
    _n, _p, _d = int(cost.values["N"]), float(cost.values["p"]), float(cost.values["d"])
    _once, _again = drawing_time(_n, _p, _d)
    cost_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 150, marginRight: 60, marginBottom: 40,
            x: { label: "seconds for one motion in all looks", grid: true }, y: { domain: ["motion once", "motion for each look"], label: null },
            color: { legend: true, domain: ["physics", "drawing"], range: ["#6f5cbd", "#147a68"] },
            marks: [
                Plot.barX(rows, Plot.stackX({ x: "t", y: "way", fill: "part", order: ["physics", "drawing"] })),
                Plot.text(totals, { x: "t", y: "way", text: d => d.t.toFixed(1) + " s", textAnchor: "start", dx: 5 }),
                Plot.ruleX([0]),
            ],
        })
        """,
        variables={
            "rows": [{"way": "motion once", "part": "physics", "t": _p}, {"way": "motion once", "part": "drawing", "t": _n * _d},
                     {"way": "motion for each look", "part": "physics", "t": _n * _p}, {"way": "motion for each look", "part": "drawing", "t": _n * _d}],
            "totals": [{"way": "motion once", "t": _once}, {"way": "motion for each look", "t": _again}],
        },
        width=640,
        height=170,
    )
    mo.vstack(
        [
            cost,
            cost_plot,
            mo.md(rf"""
            The motion computed once saves **{100 * (1 - _once / _again):.0f} %** of the time here.
            With more and more looks the saving nears $p / (p + d)$, which is {100 * _p / (_p + _d):.0f} % for your numbers.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured_looks()
    _c, _r = _m["cost"], _m["renderers"]
    _p, _d = _c["physics_s"], _c["look_s"]
    _at4 = drawing_time(4, _p, _d)
    mo.md(rf"""
    **Analogy.** Actors play a scene once in front of a plain wall. Later the studio paints a new background into each copy of the film.

    **Do.** Predict first, then drag to check:

    1. Keep $p$ and $d$. Drag $N$ from 1 to 40. Where does the saving stop?
    2. Set $d = 0.1$. This is a very fast drawing program. How large is the saving at $N = 40$?

    **Observe.** Four looks save {100 * (1 - _at4[0] / _at4[1]):.0f} %. More looks never save more than {100 * _p / (_p + _d):.0f} %, because here drawing takes longer than physics.
    With $d = 0.1$ s, forty looks save {100 * (1 - drawing_time(40, _p, 0.1)[0] / drawing_time(40, _p, 0.1)[1]):.0f} %.
    So sharing a motion pays most where drawing is cheap or physics is slow.

    How cheap drawing is depends on the program and on the graphics card. In a benchmark of Isaac Lab, one card drew a robot arm for 1,024 worlds at once.
    One renderer made {_r["Newton Warp"]:,} pictures a second and another {_r["OVRTX"]:,}, each with 128 x 128 pixels.
    That is another scene and another machine, so do not compare it with our 7.1 s.

    Time is only a part of the gain. {_c["successes"]} of {_c["motions"]} motions succeeded, and nobody drew the {_c["motions"] - _c["successes"]} failures.
    The {_c["successes"]} good motions gave {_c["episodes"]} episodes. About 30 % keep the original look on purpose. Here it was {_c["clean_looks"]} of {_c["episodes"]}.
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
    _train, _test = measured_looks()["probe_layouts"]
    mo.md(rf"""
    ## 3. A small network that only has to see

    From here on the numbers are measured. A small network looks at one picture and says where the tin stands.
    It trains on {_train:,} table layouts. The test uses {_test} new ones. We trained it in three ways, three times each:

    - clean: the scene as it is.
    - changed pixels: the same pictures with random brightness, color balance and noise. This needs no new drawing.
    - random looks: about 30 % clean pictures, the rest with another table, room and light.

    The test has three groups of pictures: clean ones, the kind of looks from the training, and held-out looks.
    Held-out looks have blue to pink tables and a colored light. No training picture shows them.
    Without them the test would only ask what the training already answered.
    Predict before you look: on which group do the three ways differ least?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    probe_measure = mo.ui.radio(options=["median error", "share below 20 mm"], value="median error", label="Show:", inline=True)
    return (probe_measure,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, probe_measure):
    _probe = measured_looks()["probe"]
    _share = probe_measure.value == "share below 20 mm"
    _rows = [{"test": t, "way": w, "run": k + 1, "v": hits / 5 if _share else mm}
             for w, d in _probe.items() for t, runs in d.items() for k, (mm, hits) in enumerate(runs)]
    probe_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 30, marginTop: 40,
            fx: { domain: ["clean", "training looks", "held-out looks"], label: "test pictures" },
            x: { domain: ways, axis: null },
            y: share ? { domain: [0, 100], grid: true, label: "pictures with an error below 20 mm, %" }
                     : { type: "log", domain: [1.5, 60], ticks: [2, 5, 10, 20, 50], tickFormat: d => String(d), grid: true, label: "median error, mm" },
            color: { legend: true, domain: ways, range: ["#b45b1b", "#6f5cbd", "#147a68"] },
            marks: [
                Plot.dot(rows, { fx: "test", x: "way", y: "v", fill: "way", r: 5, fillOpacity: 0.75 }),
                Plot.tickY(rows, Plot.groupX({ y: "mean" }, { fx: "test", x: "way", y: "v", stroke: "way", strokeWidth: 2 })),
            ],
        })
        """,
        variables={"rows": _rows, "ways": list(_probe), "share": _share},
        width=640,
        height=300,
    )
    mo.vstack(
        [
            probe_measure,
            probe_plot,
            mo.md(r"""
            Colors name the training pictures. Each dot is one training run, and the short line is the mean of three runs.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured_looks()
    _tests = ("clean", "training looks", "held-out looks")

    def _cell(runs):
        return f"{np.mean([v[0] for v in runs]):.1f} mm ({sum(v[1] for v in runs) / 15:.0f} %)"

    _table = "\n".join(f"    | {w} | " + " | ".join(_cell(d[t]) for t in _tests) + " |" for w, d in _m["probe"].items())
    mo.md(rf"""
    Median error, mean of three runs. In brackets: the share of pictures with an error below 20 mm.

    | Training pictures | Test: clean | Test: training looks | Test: held-out looks |
    |:---|:---:|:---:|:---:|
{_table}

    **Do.** Compare the three groups of the plot. Then switch to the share below 20 mm.

    **Observe.** On clean pictures all three ways look equally good. A test in the training conditions cannot see the difference.
    On held-out looks the clean network errs by 34.9 mm and the one with random looks by 13.4 mm.
    The toy of section 1 showed the same pattern: a small price on the known table, a large gain elsewhere.

    Changed pixels are free and also help, with 23.1 mm. But one of the three runs stayed at 34.9 mm, as bad as the clean network.
    Even the best way is more than four times worse on held-out looks than on clean pictures.

    Always saying the same place errs by {_m["probe_guess_mm"]:.0f} mm. So every network learned to see the tin.
    This is one scene and one size of network. We measured that looks help. We did not test why they help more than changed pixels.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured_looks()
    _runs, _range = _m["policy"], _m["policy_interval"]

    def _cell(way, look):
        low, high = _range[way][look]
        return f"{', '.join(map(str, _runs[way][look]))}: {sum(_runs[way][look])} of 400 ({low:.0f} to {high:.0f} %)"

    _table = "\n".join(f"    | {k} | {_cell('clean', k)} | {_cell('random looks', k)} |" for k in _runs["clean"])
    _gap = np.mean(_runs["random looks"]["held-out looks"]) - np.mean(_runs["clean"]["held-out looks"])
    mo.md(rf"""
    ## 4. A robot policy that has to act

    A policy turns pictures into motion. We fine-tuned eight copies of the policy [pi0.5](61_pi05_picture.py), all on the same {_m["policy_motions"]} motions.
    Four saw clean pictures. Four saw each motion in four looks. Within a group only the random seed of the training differs.
    Each policy got the same 100 starts, and each start came once with each kind of look.

    | Looks in the test | Trained on clean pictures: four runs | Trained on random looks: four runs |
    |:---|:---|:---|
{_table}

    The ranges are 95 % intervals for 400 independent tries. They do not contain the luck of the training run.
    The question that we fixed before the training had finished: do random looks help on held-out looks? The counts are 33 and 28 of 400.

    Look at the clean row. The same data gave 5 successes with one seed and 34 with another.
    So the fair unit is the training run, not the episode. Is a gap between four runs and four runs more than luck?

    Write the eight counts on eight cards. If the training pictures make no difference, each deal of the cards into two hands of four is equally likely (T3).
    There are $\binom{{8}}{{4}} = 70$ deals. The $p$ value is the share of deals whose gap is at least as large as the one we saw.
    This is a **permutation test**. Our gap on held-out looks is {_gap:.2f} successes of 100 per run.

    Now pretend that random looks had helped more. Add $g$ successes to each of their four runs.
    Predict before you drag: how large must $g$ be before the test notices it with $p$ below 0.05?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    gift = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"p = \frac{\text{number of deals with } \lvert \text{gap} \rvert \ \ge\ \lvert -1.25 + g \rvert}{70},"
                r"\qquad g = \note{gg}{\tangle{g}}"
            ),
            parameters={"g": {"value": 0, "min_value": 0, "max_value": 30, "step": 1, "digits": 0, "color": UNCERTAINTY}},
            notes={"gg": "pretended gain, of 100"},
            theme="light",
        )
    )
    return (gift,)


@app.cell(hide_code=True)
def _(ObservablePlot, gift, mo):
    _g = int(gift.values["g"])
    _held = {k: v["held-out looks"] for k, v in measured_looks()["policy"].items()}
    _new = [v + _g for v in _held["random looks"]]
    _gaps = np.sort(deal_gaps(_new, _held["clean"]))
    _seen = float(np.mean(_new) - np.mean(_held["clean"]))
    _p = permutation_p(_new, _held["clean"])
    _rows, _height = [], {}
    for _v in _gaps:
        _bin = int(np.floor(_v + 0.5))
        _height[_bin] = _height.get(_bin, 0) + 1
        _rows.append({"x": _bin, "y": _height[_bin], "far": bool(abs(_v) >= abs(_seen) - 1e-9)})
    deal_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 30, marginBottom: 40, marginTop: 24,
            x: { domain: [-32, 32], label: "gap between the two hands, successes of 100" }, y: { domain: [0, 12], axis: null },
            marks: [
                Plot.ruleX([-Math.abs(seen), Math.abs(seen)], { stroke: "#246bce", strokeDasharray: "4,4" }),
                Plot.dot(rows, { x: "x", y: "y", r: 4, fill: d => d.far ? "#b45b1b" : "#b9c4cf" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _rows, "seen": _seen},
        width=640,
        height=220,
    )
    mo.vstack(
        [
            gift,
            deal_plot,
            mo.md(rf"""
            Each dot is one of the 70 deals. The dashed lines mark the gap that we see, {_seen:+.2f}, and its mirror image.
            Orange deals have a gap at least that large: {round(70 * _p)} of 70, so $p$ = **{_p:.3f}**.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _p = measured_looks()["policy_p"]
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Read $p$ at $g = 0$. This is our real result.
    2. Drag $g$ up until $p$ falls below 0.05.
    3. Drag on to 30. Does $p$ go to zero?

    **Observe.** At $g = 0$, 62 of the 70 deals have a gap at least as large, so $p$ = {_p["held-out looks"]:.2f}. Chance alone gives such a gap in most deals.
    For the other two rows of the table $p$ is {_p["clean"]:.2f} and {_p["training looks"]:.2f}.
    The test first notices the pretended help at $g = 14$. Then all runs of one group beat all runs of the other.
    More help does not lower $p$ any more. It stays at 2 of 70, about 0.029.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_deal = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_deal])
    return (check_deal,)


@app.cell(hide_code=True)
def _(check_deal, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_deal.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. What a test with few runs can miss

    The best possible result is a clean split: every new run beats every old run. Only this deal and its mirror image are that extreme.
    So with $n$ runs in each group the $p$ value never falls below 2 divided by the number of deals.
    For $n = 4$ that is $2/70 = 0.029$.

    A second toy asks how often the test would notice a real gain. Say random looks truly add some successes.
    The runs scatter around their mean with the spread $\sigma$, in successes of 100. We start with $\sigma = 8$, the rounded spread of our eight runs on held-out looks.
    The page simulates 1,000 such experiments for each gain and counts how often $p$ falls to 0.05 or below.
    Predict before you drag: how often do four runs against four find a real gain of 10 points?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    size = mo.ui.anywidget(
        TangleLatex(
            latex=r"p_{min} = \frac{2}{\binom{2n}{n}},\qquad n = \note{nn}{\tangle{n}},\qquad \sigma = \note{ss}{\tangle{s}}",
            parameters={
                "n": {"value": 4, "min_value": 2, "max_value": 6, "step": 1, "digits": 0, "color": MODEL},
                "s": {"value": 8, "min_value": 2, "max_value": 15, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={"nn": "training runs in each group", "ss": "spread between runs"},
            theme="light",
        )
    )
    return (size,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, size):
    _n, _s = int(size.values["n"]), int(size.values["s"])
    _gains = list(range(0, 41, 2))
    _found = chance_to_notice(_n, _s, _gains)
    _at = dict(zip(_gains, _found))
    power_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "real gain, successes of 100", domain: [0, 40] }, y: { label: "experiments that notice it, %", domain: [0, 102], grid: true },
            marks: [
                Plot.ruleX([10], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "g", y: "f", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(rows.filter(d => d.g == 10), { x: "g", y: "f", fill: "#246bce", r: 6 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": [{"g": g, "f": 100 * f} for g, f in zip(_gains, _found)]},
        width=640,
        height=240,
    )
    _note = "The test can never reach 0.05 with so few runs." if smallest_p(_n) > 0.05 else "A result below 0.05 is possible."
    mo.vstack(
        [
            size,
            power_plot,
            mo.md(rf"""
            Smallest $p$ value with {_n} runs against {_n}: **{smallest_p(_n):.3f}**. {_note}
            With a spread of {_s}, a real gain of 10 points shows up in **{100 * _at[10]:.0f} %** of the simulated experiments. This is the toy, not a measurement.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _ten, _large = chance_to_notice(4, 8, [10, 25])
    _six = chance_to_notice(6, 8, [10])[0]
    mo.md(rf"""
    **Analogy.** A kitchen scale shows whole kilograms. You put a letter on it and read 0. That does not make the letter weightless.

    **Do.** Predict first, then drag to check:

    1. Keep $\sigma = 8$. Compare $n = 3$ with $n = 4$.
    2. Set $n = 6$. How much better does the test see a gain of 10?
    3. Set $n = 4$ and $\sigma = 2$. What would runs with little scatter give you?

    **Observe.** Three runs against three can never fall below 0.1, so that test never says yes. Our small networks of section 3 had three runs each.
    There the size of the gap speaks, and not a $p$ value.
    Four runs against four find a real gain of 10 points in only {100 * _ten:.0f} % of the experiments. Six against six find it in {100 * _six:.0f} %.
    A gain of 25 points would show up in {100 * _large:.0f} %.

    So what do we know about our robot? We have not shown that random looks help it. We also have not shown that they do nothing.
    A very large gain is unlikely, because the test would probably have seen it. A gain of a few points stays open.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_size = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(5)])
    mo.vstack([mo.md("Check section 5 before you go on. Answer, then open the line below."), *check_size])
    return (check_size,)


@app.cell(hide_code=True)
def _(check_size, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(5, check_size.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the weights of the two cues": mo.md(r"""
            The position $y$ spreads by 10 cm. The readings are $x_{tin} = y + e_1$ and $x_{shade} = y + e_2$ with independent errors.
            Their mean squares are $s^2$ and $1^2 + r^2$. We want the smallest mean square of $y - w_{tin} x_{tin} - w_{shade} x_{shade}$ (T1):

            $$(1 - w_{tin} - w_{shade})^2\, 10^2 + w_{tin}^2\, s^2 + w_{shade}^2\, (1 + r^2).$$

            Set both slopes to zero. Each gives $w \cdot (\text{error})^2 = 10^2\,(1 - w_{tin} - w_{shade})$. So each weight is proportional to $1/\text{error}^2$:

            $$w_{tin} : w_{shade} = \frac{1}{s^2} : \frac{1}{1 + r^2}.$$

            Put this back in, and the common denominator is $1/10^2 + 1/s^2 + 1/(1 + r^2)$.
            `test_toy_weights_solve_the_normal_equations` solves the two equations with numbers. `test_the_trained_toy_matches_the_formulas` trains on 200,000 pictures.
            """),
            "Derivation: why 2 of 70 is the floor": mo.md(r"""
            The test counts the deals with a gap at least as large as the seen one. The seen deal is one of them. So the count is never zero.
            Swap the two hands, and the gap only changes its sign. This mirror image counts too, because we ask for a gap in either direction.
            With $2n$ cards there are $\binom{2n}{n}$ deals, so

            $$p \ge \frac{2}{\binom{2n}{n}}.$$

            Equality needs a clean split of the counts. `test_smallest_p_with_separated_groups` checks it for 2 to 6 runs.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. For your own project

    | Question | What these runs suggest |
    |:---|:---|
    | What do I change first? | Brightness, color balance and noise. That costs no drawing, and it helped two of our three small networks |
    | What do I never change? | What the order names, and the place of a camera that you have measured |
    | How do I test it? | With looks that the training never shows. On clean pictures the small networks looked equal |
    | How many trainings? | More than three in each group. Three against three can never give a $p$ value below 0.1 |

    Read the robot result with these limits. All eight policies are weak: the best single run solved 34 of 100 starts.
    A policy that seldom succeeds has little to lose under a new look.
    The training on clean pictures stopped once about half way and continued. Its pictures were also one simulation step older than the state.
    The success test of these runs could not tell an upright tin from a tin on its head.
    The [lesson](../../real2sim2real/r2s2r/README.md) names a flaw in the training data that both groups share (section 2.7).
    A comparison with stronger policies and more seeds is still to do.

    Before you draw a thousand pictures, test the dice themselves: [Synthetic data](../../physical_ai/lesson08_synthetic_data/README.md) finds a randomizer that draws negative light.
    For dice on friction and mass, see [Walking with surprises](57_walking_with_surprises.py).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 7. Teach back

            **Teach back.** A colleague says: "We trained with random table colors. Four runs against four, $p$ = 0.89. Random colors are useless."
            What is right in this sentence, and what goes too far? What would you ask for?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Right: this experiment does not show a benefit. Too far: it does not show that there is none.
            With this scatter between runs, four against four miss a gain of 10 points in most experiments.
            Ask for more training runs, or for policies that scatter less. Ask also for a test on looks that no training picture had.
            """)}),
            mo.md(r"""
            **Gap check.** If you wondered why colors could help at all, reread section 1. If you trust $p$ = 0.89 as a proof of no effect, reread section 5.
            For the interval of a single success rate, see [Success rates and their error bars](../learning/04_success_rate_intervals.py).
            For the choice between training seeds, see [Which policy to keep](../learning/06_choosing_a_policy.py).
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
