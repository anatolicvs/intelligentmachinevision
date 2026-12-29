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
def failed_picks():
    """The 133 failed first tries, one sign for each, in four blocks: the tin moved by 4, 6, 8 and 10 cm.

    kind: m missed, p pushed, t toppled, s slipped. The other rows: 1 if the tin was lifted, 0 if not.
    repeat, look and skill have two tries from a copy of the same failed state. skill_5 to skill_30: the look is wrong
    by a normal error of 5 to 30 mm on each axis. look_first: the same start, but a look before the first try.
    Source: real2sim2real/results/recovery_openarm_truth.json (rows).
    """
    return {
        "kind": ("ttt", "tttpptppttttttmtpttttttptpp", "mtmttmtmmsmttttttpmtpmmtpmmttmmtmtttttmmmtmtttmmtmt",
                 "mpmmmmtmttmttmtmpmmmptptttmmmmmmmmtttmttmtmttmmpmmtt"),
        "repeat": ("111", "000000000000000000000000000", "000010000000001000000000000010000001010000000101001",
                   "0000000000010010000000000000000000010000000011000010"),
        "look": ("111", "001000000010000000000000000", "000010000101001000001100000110000101111000100111101",
                 "0000000001011011100000001001100001010101001011000011"),
        "skill": ("111", "001110110010001010000001011", "101111011011001001111111111111101101111110111111111",
                  "0101011001111111101011101111001011010101100111111111"),
        "skill_5": ("111", "001110110010001010000001011", "101111011011001001111111111111101101111110111111111",
                    "0101111001111111101011111111101010110101100111111111"),
        "skill_10": ("111", "001110110010001010000001011", "101111011011001001111111111111101101111100110111111",
                     "0111111001111111101110101111101111111101100111110111"),
        "skill_20": ("111", "001110111010001010000001111", "101111001110001011111011111010101101111100111111111",
                     "0101111001111111100011111111110011110111100111110111"),
        "skill_30": ("111", "001110110010001110001001010", "100111011011001101111101001101101101111100101111111",
                     "0111101001011011001011011111100111010111001010111111"),
        "look_first": ("111", "111111111111111111111111111", "111111111111111111111111111111111111111111111111111",
                       "0101011011111111101011111111001011111111110111111111"),
    }


@app.function
def first_tries():
    """(distance in cm, episodes, first tries that lifted the tin). Source: real2sim2real/results/recovery_openarm_truth.json (by_shift)."""
    return [(0, 60, 60), (2, 60, 60), (4, 60, 57), (6, 60, 33), (8, 60, 9), (10, 60, 8)]


@app.function
def saved_by_the_first_new_try():
    """Failures saved by the first of the two new tries. Source: real2sim2real/results/recovery_openarm_truth.json (in_first_try)."""
    return {"repeat": 14, "look": 42, "skill": 91, "skill_5": 94, "skill_10": 94, "skill_20": 92, "skill_30": 75}


@app.function
def no_grasp_in_reach():
    """Failures that ended because the search found no grasp in reach. Source: real2sim2real/results/recovery_openarm_truth.json (end)."""
    return {"look": 91, "skill": 41}


@app.function
def outcomes(name):
    """One row of failed_picks() as an array of 0 and 1 over the 133 failures."""
    return np.array([int(c) for c in "".join(failed_picks()[name])])


@app.function
def saved(name):
    """How many of the 133 failures the strategy saves."""
    return int(outcomes(name).sum())


@app.function
def saved_by_distance(name):
    """The same count for each of the four blocks: 4, 6, 8 and 10 cm."""
    return [block.count("1") for block in failed_picks()[name]]


@app.function
def saved_by_kind(name):
    """{kind: (saved, cases)} for the four names of a failure."""
    kinds, ok = "".join(failed_picks()["kind"]), outcomes(name)
    return {k: (int(sum(o for o, c in zip(ok, kinds) if c == k)), kinds.count(k)) for k in "mpts"}


@app.function
def pair_counts(a, b):
    """The same failures, two strategies: (both lift, only a, only b, neither)."""
    x, y = outcomes(a) == 1, outcomes(b) == 1
    return int((x & y).sum()), int((x & ~y).sum()), int((~x & y).sum()), int((~x & ~y).sum())


@app.function
def wilson(k, n, z=1.96):
    """The 95 % Wilson interval of k successes in n trials, as in ../learning/04_success_rate_intervals.py."""
    p = k / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


@app.function
def mcnemar(only_a, only_b):
    """Exact two-sided McNemar test: how often a fair coin splits only_a + only_b throws at least as unevenly."""
    n = only_a + only_b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


@app.function
def chance_text(p):
    """A small chance in words that fit in a sentence."""
    return f"{100 * p:.2g} %" if p >= 0.001 else f"1 in {1 / p:,.0f}" if p >= 1e-6 else "less than 1 in a million"


@app.function
def second_try(h, p):
    """The chance that the second try works after the first one failed. h: share with a hidden cause, p: chance of a try without it."""
    failed = h + (1 - h) * (1 - p)
    return (1 - h) * (1 - p) * p / failed


@app.function
def lifted_after(tries, h, p):
    """The share of all episodes that is solved after so many tries of the same motion."""
    return (1 - h) * (1 - (1 - p) ** tries)


@app.function
def saves_of_independent_tries(tries=2):
    """What the failures of each distance would give if a new try worked as often as the first tries of that distance."""
    return [(n - k) * (1 - (1 - k / n) ** tries) for _, n, k in first_tries() if k < n]


@app.function
def failure_name(fingers_only, height_cm, lean_deg, moved_mm):
    """The questions of verify() in recovery/pick.py, in the same order. The thing is assumed to lie near the hand."""
    if fingers_only and height_cm >= 3:
        return "success"
    if height_cm < -15:
        return "off_table"
    if lean_deg > 45:
        return "toppled"
    if height_cm >= 3:
        return "slipped"
    return "pushed" if moved_mm > 5 else "missed"


@app.function
def next_step(name):
    """The instruction for each name, as INSTRUCTIONS in recovery/pick.py. off_table has none."""
    return {"success": "Nothing to repair.", "missed": "Pick up the tin where it stands now.",
            "pushed": "Pick up the tin where it was pushed to.", "toppled": "Pick up the fallen tin across its long side.",
            "slipped": "Grasp the tin again.", "off_table": "Ask a person. The arm has no motion for this."}[name]


@app.function
def hand_poses(strategy, fallen):
    """The hand poses that a search tries for one arm: (direction, tilt) pairs, from solve_pick() and plan_skill()."""
    if strategy == "look":  # straight at the thing; a hand that points down may also turn about its own axis
        return [(turn, 0) for turn in (0, 45, 90, -45)] + [(0, tilt) for tilt in (15, 30, 45)]
    ways = [0, 30, -30, 60, -60] + (["along", "against"] if fallen else [])
    return [(way, tilt) for way in ways for tilt in (0, 15, 30, 45, 60, 70)]


@app.function
def motion_seconds():
    """Seconds that recovery/pick.py gives its moves: (grasp from start to end of the hold, way back to the ready pose)."""
    return 1.5 + 1.0 + 0.3 + 0.8 + 1.5 + 1.0, 0.5 + 1.5 + 0.5


@app.function
def extra_seconds(q, look_s):
    """Mean extra time for an episode: (look first, look only after a failure). q: share of episodes with a tin moved by 8 cm."""
    _, n, k = first_tries()[4]
    return look_s, q * (n - k) / n * (sum(motion_seconds()) + look_s)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("A pick failed. Why does the same motion often fail again?",
         "The cause stays. The motion aims at the old place, and the thing is not there. Independent tries would keep their chance."),
        ("The first try works in 63 % of the episodes. Why can the second try work much less often after a failure?",
         "The failures are a selection. Episodes with a hidden cause are common among them, and there no repeat works."),
        ("What does a robot find out after a failed pick, before it moves again?",
         "Do the fingers hold the thing? Where is it now? Did it fall over? The answers name the failure and choose the motion."),
        ("Look saved 42 of 133 failures, skill 91. What did the look alone lack?",
         "A grasp in reach. All 91 failures of look ended because its search found none. The skill searches more directions and tilts."),
        ("Which failures decide between two strategies that met the same failures?",
         "Only the ones that exactly one strategy saves. If both save a case, or neither does, it favors no one."),
        ("Look first lifted 350 of 360 tins, a blind try plus the skill 318. Why is repair not as good as prevention here?",
         "The blind try changes the scene. It knocked over 67 tins, and the skill saved 36 of them."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Independent tries keep their chance",
         "If two tries are independent, the result of the first does not change the chance of the second."),
        ("T2", "After A, count only A",
         "The chance of B after A is the share of B among the cases in which A happened."),
        ("T3", "A stored motion keeps its aim",
         "A motion that is replayed without a new look goes to the same place as before."),
        ("T4", "Coin throws multiply",
         "A fair coin gives a fixed row of n results with the chance 1/2 multiplied n times."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("H", "A hidden cause survives a repeat", ["T1", "T2", "T3"]),
        ("N", "Name the failure, then choose", ["H"]),
        ("P", "Three strategies, the same failures", ["N", "T4"]),
        ("K", "Kinds of failure, errors of looks", ["P"]),
        ("G", "Prevent or repair", ["K"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "100 tins, 40 of them empty. 30 of the empty ones are red. You hold an empty tin. How likely is it red?",
         "30 of 40", ["30 of 100", "40 of 100"],
         "Only the empty tins count now, and 30 of these 40 are red (T2). If this was new, read [Bayes rule](../foundations/04_bayes_rule.py)."),
        ("footing", "A robot lifts 91 of 133 tins. Its 95 % interval is 60 to 76 %. What does the interval describe?",
         "True rates that fit the count", ["The spread between the tins", "The next 133 results"],
         "Rates inside the interval explain a count of 91 well. If this was new, read [Success rates and their error bars](../learning/04_success_rate_intervals.py)."),
        (1, "In 30 % of the episodes the plan is wrong. In the others each try works with 90 %. How many episodes can repeats solve?",
         "At most 70 %", ["At most 90 %", "All, after enough tries"],
         "A repeat keeps the wrong plan (T3). So the 30 % with this cause stay unsolved."),
        (1, "Now a better hand lifts 95 % instead of 90 % when the plan is right. What happens to the second try after a failure?",
         "It works less often", ["It works more often", "It works as often"],
         "The better hand has fewer failures by chance. So a failure points more strongly to a wrong plan: 10 % instead of 17 %."),
        (2, "The tin leans by 90 degrees and lies 20 cm below its start. Which name does the check give?",
         "off_table", ["toppled", "pushed"],
         "The check asks about the height first. A tin on the floor needs a person, however it lies."),
        (2, "Why does a fallen tin get two more directions in the search?",
         "Its long side needs a hand across it", ["It is heavier when it lies", "It lies farther from the arm"],
         "The fingers close at a right angle to the approach. So the code also comes along the long side of a fallen tin."),
        (3, "Skill and look both save a failure. What does this case add to the comparison?",
         "Nothing", ["One point for each", "Half a point for each"],
         "Only the cases that exactly one of them saves can favor one side."),
        (3, "Look saves 25 failures that repeat loses, and repeat saves none that look loses. How likely is this by luck?",
         "Below 1 in a million", ["About 1 in 25", "About 1 in 1,000"],
         "25 equal throws of a fair coin, on either side, have the chance 2 / 2²⁵, about 1 in 17 million."),
        (4, "With a look error of 3 cm the skill saves 84 failures, without an error 91. What does the paired test say?",
         "Luck can explain it", ["The error costs 7 of 133", "The error does not matter"],
         "17 cases favor the exact look and 10 the wrong one. A fair coin splits 27 throws that unevenly in 25 % of all rounds."),
        (5, "The first try is blind, and the skill repairs its failures. Why does this lift fewer tins than a look before the first try?",
         "The blind try knocks tins over", ["The second look is less exact", "The skill has only one arm"],
         "A fallen tin is harder to pick up. The skill saved 36 of 67 of them."),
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
def test_the_data_is_complete():
    rows = failed_picks()
    assert all([len(b) for b in blocks] == [3, 27, 51, 52] for blocks in rows.values())
    assert [n - k for _, n, k in first_tries() if k < n] == [3, 27, 51, 52]
    kinds = "".join(rows["kind"])
    assert {k: kinds.count(k) for k in "mpts"} == {"m": 49, "p": 16, "t": 67, "s": 1}


@app.function
def test_second_try_against_a_simulation():
    rng = np.random.default_rng(0)  # 400,000 episodes: standard error below 0.003 for the shares after a failure
    for h, p in ((0.3, 0.9), (0.0, 0.6), (0.7, 0.4), (0.1, 0.95)):
        hidden = rng.random(400_000) < h
        works = (rng.random((3, 400_000)) < p) & ~hidden
        assert abs(second_try(h, p) - works[1][~works[0]].mean()) < 0.015
        assert abs(lifted_after(3, h, p) - works.any(axis=0).mean()) < 0.004
    assert abs(second_try(0.0, 0.63) - 0.63) < 1e-12 and second_try(1.0, 0.9) == 0.0
    # Counting by hand: 100 episodes, 30 with a hidden cause, 63 lifted, 37 failed, 6.3 of them lifted by the second try.
    assert abs(second_try(0.3, 0.9) - 6.3 / 37) < 1e-12 and abs(lifted_after(1, 0.3, 0.9) - 0.63) < 1e-12


@app.function
def test_mcnemar_against_all_rows_of_coins():
    # Second way: write down every row of n throws and count the splits that are at least as uneven.
    for n in (1, 4, 9, 12):
        heads = np.array([bin(row).count("1") for row in range(2**n)])
        for a in range(n + 1):
            uneven = np.abs(2 * heads - n) >= abs(2 * a - n)
            assert abs(mcnemar(a, n - a) - uneven.mean()) < 1e-12
    assert mcnemar(0, 0) == 1.0 and mcnemar(25, 0) == 2 / 2**25


@app.function
def test_pairs_and_counts():
    assert pair_counts("skill", "look") == (39, 52, 3, 39)
    assert pair_counts("skill", "repeat") == (17, 74, 0, 42) and pair_counts("look", "repeat") == (17, 25, 0, 91)
    assert pair_counts("skill", "skill_30")[1:3] == (17, 10) and 0.24 < mcnemar(17, 10) < 0.255
    assert pair_counts("skill", "skill_10")[1:3] == (4, 7) and mcnemar(4, 7) > 0.5
    for a in ("repeat", "look", "skill"):
        both, only, _, _ = pair_counts(a, "skill_20")
        assert both + only == saved(a)


@app.function
def test_the_order_of_the_questions():
    assert failure_name(True, 8, 90, 100) == "success" and failure_name(False, 8, 0, 100) == "slipped"
    assert failure_name(False, -20, 90, 200) == "off_table" and failure_name(False, 7, 90, 97) == "toppled"
    assert failure_name(True, 0, 0, 6) == "pushed" and failure_name(False, 0, 45, 5) == "missed"
    names = {failure_name(f, z, a, s) for f in (0, 1) for z in range(-20, 11) for a in (0, 90) for s in (0, 20)}
    assert names == {"success", "off_table", "toppled", "slipped", "pushed", "missed"} and all(next_step(n) for n in names)
    assert [len(set(hand_poses(*a))) for a in (("look", False), ("skill", False), ("skill", True))] == [7, 30, 42]


@app.function
def test_break_even():
    for t in (0.5, 5.0, 20.0):
        q = t / (0.85 * (8.6 + t))
        first, after = extra_seconds(q, t)
        assert abs(first - after) < 1e-9 and extra_seconds(1.1 * q, t)[1] > t > extra_seconds(0.9 * q, t)[1]


@app.function
def test_numbers_that_the_text_quotes():
    lifted, tries = sum(k for _, _, k in first_tries()), sum(n for _, n, _ in first_tries())
    assert (lifted, tries, tries - lifted) == (227, 360, 133)
    assert [saved(s) for s in ("repeat", "look", "skill")] == [17, 42, 91]
    assert [saved(f"skill_{e}") for e in (5, 10, 20, 30)] == [94, 94, 92, 84]
    assert saved_by_distance("repeat") == [3, 0, 8, 6] and saved_by_distance("skill") == [3, 11, 41, 36]
    assert [round(x, 1) for x in saves_of_independent_tries()] == [3.0, 21.5, 14.2, 12.9]
    assert round(sum(saves_of_independent_tries())) == 52
    assert saved_by_kind("skill") == {"m": (39, 49), "p": (16, 16), "t": (36, 67), "s": (0, 1)}
    assert saved_by_kind("repeat")["t"] == (15, 67) and saved_by_kind("look")["s"] == (1, 1)
    assert lifted + saved("skill") == 318 and lifted + saved("look_first") == 350
    assert no_grasp_in_reach()["look"] + saved("look") == 133
    assert round(100 * second_try(0.3, 0.9)) == 17 and round(100 * second_try(0.3, 0.95)) == 10
    assert [round(100 * math.exp(-(4**2) / (2 * s * s))) for s in (2, 3)] == [14, 41]
    assert [round(x, 1) for x in motion_seconds()] == [6.1, 2.5]
    assert [round(100 * t / (0.85 * (8.6 + t))) for t in (1, 5)] == [12, 43]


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08cc6"}
    return DATA, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # After a failed pick: look again before you try again

    A robot arm picks up a tin at the place where a scan saw it. But somebody has moved the tin.
    The hand closes on air, or it knocks the tin over. What should the robot do now?

    The easy answer is: try again. This notebook shows why that answer is weak, and what a **recovery skill** adds.
    A recovery skill is a motion that starts from the failed state and tries to finish the task from there.
    We made 360 picks in a simulated scene. Before each one we moved the tin by 0 to 10 cm. The first try failed 133 times.
    Then three strategies had to go on from exactly these 133 failed states.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The check, the look and the recovery | [`pick.py`](../../real2sim2real/recovery/pick.py) |
    | The experiment | [`benchmark.py`](../../real2sim2real/recovery/benchmark.py) |
    | The result of every episode | [`recovery_openarm_truth.json`](../../real2sim2real/results/recovery_openarm_truth.json) |
    | The lesson with its limits | [`recovery/`](../../real2sim2real/recovery/README.md) |

    The idea to treat recovery as a skill of its own comes from Recova
    ([Liu et al., 2026](https://arxiv.org/abs/2610.01178), [code](https://github.com/NVlabs/Recova)). The code and the numbers here are our own.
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
    ## 1. Why the same motion fails again

    A pick can fail for two kinds of reasons. The hand can fail by chance, and then a new try may work.
    Or the plan is wrong: the tin is not where the robot thinks. A repeat keeps this cause (T3).

    Take a toy with only these two kinds. In a share $h$ of all episodes the plan is wrong, and no repeat works.
    In the others each try works with the chance $p$, independent of the tries before (T1).
    So the first try works in $(1-h)\,p$ of all episodes. Now keep only the episodes where it failed (T2).
    How often does the second try work there?

    Predict before you drag. The start values lift the tin in 63 % of the first tries. What is the share for the second try?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, WEIGHT, mo):
    cause = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"&P(\text{second works}\mid\text{first failed}) = \frac{(1-h)\,(1-p)\,p}{h + (1-h)\,(1-p)} \\[8pt]"
                r"&h = \note{hh}{\tangle{h}},\qquad p = \note{pp}{\tangle{p}}"
                r"\end{aligned}"
            ),
            parameters={
                "h": {"value": 0.30, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "p": {"value": 0.90, "min_value": 0.05, "max_value": 0.95, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={"hh": "share with a wrong plan", "pp": "chance of a try with a right plan"},
            theme="light",
        )
    )
    return (cause,)


@app.cell(hide_code=True)
def _(ObservablePlot, cause, mo):
    _h, _p = cause.values["h"], cause.values["p"]
    _one = lifted_after(1, _h, _p)
    _names = ["tries that share a cause", "independent tries, same first share"]
    _rows = [{"k": k, "y": 100 * y, "who": who} for k in range(1, 9)
             for who, y in zip(_names, (lifted_after(k, _h, _p), 1 - (1 - _one) ** k))]
    cause_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "tries so far", ticks: [1, 2, 3, 4, 5, 6, 7, 8], tickFormat: d => String(d), domain: [0.8, 8.2] },
            y: { label: "tins lifted, %", domain: [0, 104], grid: true },
            color: { legend: true, domain: names, range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.ruleY([top], { stroke: "#b45b1b", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "k", y: "y", stroke: "who", strokeWidth: 2 }),
                Plot.dot(rows, { x: "k", y: "y", fill: "who", r: 4 }),
            ],
        })
        """,
        variables={"rows": _rows, "names": _names, "top": 100 * (1 - _h)},
        width=640,
        height=260,
    )
    mo.vstack(
        [
            cause,
            cause_plot,
            mo.md(rf"""
            The first try works in **{100 * _one:.0f} %** of the episodes. After a failure the second one works in **{100 * second_try(_h, _p):.0f} %**.
            Independent tries would keep their {100 * _one:.0f} %. The dashed line is the limit for repeats: {100 * (1 - _h):.0f} %.
            This is the toy, not a measurement.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _expected = saves_of_independent_tries()
    _failed = [(cm, n, k) for cm, n, k in first_tries() if k < n]
    _table = "\n".join(
        f"    | {cm} cm | {k} of {n} | {n - k} | {s} | {e:.1f} |"
        for (cm, n, k), s, e in zip(_failed, saved_by_distance("repeat"), _expected))
    mo.md(rf"""
    **Analogy.** You dial a phone number and reach a stranger. Dial the same number again, and the same stranger answers.
    First check the number.

    **Do.** Predict first, then drag to check:

    1. Set $h = 0$. How often does the second try work now?
    2. Go back to $h = 0.30$. Give the robot a better hand, $p = 0.95$. Does the second try get better or worse?
    3. With $h = 0.30$, how many repeats lift more than 70 % of the tins?

    **Observe.** Count 100 episodes with the start values. In 30 of them the plan is wrong. Of the other 70, the first try lifts 63.
    So 37 episodes failed. The second try lifts 0.9 x 7 = 6.3 of them, and that is {100 * second_try(0.3, 0.9):.0f} %.
    Without a hidden cause, $h = 0$, the second try works as often as the first.
    A better hand makes the repeat worse, {100 * second_try(0.3, 0.95):.0f} %: now almost every failure comes from a wrong plan.
    No number of repeats passes the dashed line.

    Our experiment shows the same effect. In each row we moved the tin by a fixed distance, 60 times.
    `repeat` replays the first motion, at most twice, without a look:

    | Tin moved by | First try lifts | Failures | `repeat` saves | Independent tries would save |
    |:---|:---:|:---:|:---:|:---:|
{_table}
    | All, with 0 and 2 cm | {sum(k for _, _, k in first_tries())} of 360 | 133 | **{saved("repeat")}** | {sum(_expected):.1f} |

    The last column is computed, not measured. It gives each new try the success share of the first tries in its row.
    At 6 cm the first try lifts more than half of the tins, and yet the repeat saves none of the 27 failures.

    **Gap check.** The toy leaves the scene as it was. A real failed try changes it: {saved_by_kind("skill")["t"][1]} of the 133 tins had fallen over.
    Of the {saved("repeat")} picks that `repeat` saved, {saved_by_kind("repeat")["t"][0]} began with a fallen tin.
    If independence is new, see [one rumour, told 19 times](../../mobile_robotics/sheet03_bayes/README.md), the lecture extension of that sheet.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cause = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_cause])
    return (check_cause,)


@app.cell(hide_code=True)
def _(check_cause, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_cause.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Find out what happened, then choose

    A new look removes the wrong place. But a place is not yet a motion: a fallen tin needs another grasp than a standing one.
    So the robot first names its failure. The function `verify()` asks these questions, in this order:

    | Question | If yes, the name is | First tries with this name |
    |:---|:---|:---:|
    | Do only the fingers hold it, near the hand and 3 cm up? | `success` | 227 |
    | Is it more than 15 cm lower than at the start? | `off_table` | 0 |
    | Does it lean more than 45 degrees? | `toppled` | 67 |
    | Is it 3 cm up, but not held by the fingers alone? | `slipped` | 1 |
    | Did it move more than 5 mm on the table? | `pushed` | 16 |
    | None of these | `missed` | 49 |

    The name then chooses the search for a new grasp. For each hand pose the code solves inverse kinematics, the joint angles for that pose.
    Predict before you drag: the tin leans 90 degrees and is 5 cm up. Is that a success, a slip or a fall?
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    held = mo.ui.checkbox(label="Only the fingers touch the tin")
    seen = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\text{moved } s = \note{ss}{\tangle{s}}\ \text{mm},\quad "
                r"\text{lean } \theta = \note{tt}{\tangle{t}}^{\circ},\quad "
                r"\text{height } z = \note{zz}{\tangle{z}}\ \text{cm}"
            ),
            parameters={
                "s": {"value": 12, "min_value": 0, "max_value": 100, "step": 1, "digits": 0, "color": STATE},
                "t": {"value": 0, "min_value": 0, "max_value": 90, "step": 5, "digits": 0, "color": STATE},
                "z": {"value": 0, "min_value": -20, "max_value": 10, "step": 1, "digits": 0, "color": STATE},
            },
            notes={"ss": "along the table", "tt": "0 stands, 90 lies", "zz": "over the start"},
            theme="light",
        )
    )
    return held, seen


@app.cell(hide_code=True)
def _(ObservablePlot, held, mo, seen):
    _s, _t, _z = seen.values["s"], seen.values["t"], seen.values["z"]
    _name = failure_name(held.value, _z, _t, _s)
    _a = math.radians(_t)
    _corners = [(-3.5, -6), (3.5, -6), (3.5, 6), (-3.5, 6), (-3.5, -6)]  # the tin: 7 cm wide, 12 cm tall
    _turned = [(x * math.cos(_a) + y * math.sin(_a), -x * math.sin(_a) + y * math.cos(_a)) for x, y in _corners]
    _low = min(y for _, y in _turned)
    _x = _s / 10 + (22 if _z < 0 else 0)  # below the table top, the picture shows it beside the table
    _tin = [{"x": x + _x, "y": y - _low + _z} for x, y in _turned]
    tin_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, aspectRatio: 1,
            x: { label: "along the table, cm", domain: [-12, 42] }, y: { label: "height, cm", domain: [-21, 24], grid: true },
            marks: [
                Plot.rect([0], { x1: -12, x2: 20, y1: -2, y2: 0, fill: "#b9c4cf" }),
                Plot.line(start, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(tin, { x: "x", y: "y", stroke: "#246bce", fill: "#246bce", fillOpacity: 0.35, strokeWidth: 2 }),
                Plot.text([name], { x: 30, y: 17.5, text: d => d, fontSize: 16, fontWeight: "bold", fill: "#246bce" }),
            ],
        })
        """,
        variables={"tin": _tin, "start": [{"x": x, "y": y + 6} for x, y in _corners], "name": _name},
        width=520,
        height=440,
    )
    _fallen = _name == "toppled"
    _n = len(hand_poses("skill", _fallen))
    _search = ("" if _name in ("success", "off_table") else
               f" The strategy `look` tries {len(hand_poses('look', _fallen))} hand poses with one arm. The strategy `skill` tries {_n} with each of two arms.")
    mo.vstack(
        [
            mo.hstack([seen, held], justify="start", gap=2, wrap=True),
            tin_plot,
            mo.md(rf"""
            Dashed: the tin at the start. Blue: the tin now. The name is **{_name}**. {next_step(_name)}{_search}
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    **Analogy.** You drop your keys in the dark. You do not close your hand again at the same spot.
    You switch on the light and look. If they fell behind the shelf, you fetch a stick.

    **Do.** Predict first, then drag to check:

    1. Set the lean to 90 and the height to 5. Which name wins? Then tick the box.
    2. Set the lean to 45, then to 50. Where does the name change?
    3. Set the height to -16. Does the lean still matter?

    **Observe.** At 90 degrees and 5 cm the name is `toppled`. With the box ticked it is `success`, so a tin may hang on its side.
    At 45 degrees the tin still counts as standing.
    Below -15 cm the lean no longer matters, and the answer is to ask a person.
    `missed`, `pushed` and `slipped` lead to the same search. In this code only a fallen tin changes it.

    Three strategies use this picture in different ways:

    | Strategy | Looks? | Which grasps does it try? |
    |:---|:---:|:---|
    | `repeat` | no | the first motion again |
    | `look` | yes | the usual search: straight at the tin, hand tilted by 0 to 45 degrees |
    | `skill` | yes | five directions, tilts from 0 to 70 degrees, both arms, and along a fallen tin |

    `repeat` is the control. Without it, we could not tell a good recovery from a second chance.

    **Gap check.** The check reads contacts and heights from the simulator, without any error. A robot with cameras makes mistakes here too.
    A robot that finds its own position has the same problem: it must notice that its belief is wrong.
    See the kidnapped robot in [Monte Carlo localization](../../fundamentals/mcl/README.md), section 9.3.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_name = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_name])
    return (check_name,)


@app.cell(hide_code=True)
def _(check_name, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_name.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Three strategies meet the same 133 failures

    Some failures are easy to repair, and some are nearly hopeless. If each strategy got its own failures, one could be lucky with them.
    So the experiment copies each failed state, and every strategy starts from the same copy. We call this a **paired** comparison.
    Now each failure gives one of four answers: both strategies save it, only the first, only the second, or neither.

    Choose two strategies. Predict first: does the weaker one save any failure that the stronger one loses?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    duel = mo.ui.radio(
        options={"skill against look": ("skill", "look"), "skill against repeat": ("skill", "repeat"), "look against repeat": ("look", "repeat")},
        value="skill against look", label="Compare:", inline=True)
    return (duel,)


@app.cell(hide_code=True)
def _(ObservablePlot, duel, mo):
    _a, _b = duel.value
    _both, _only_a, _only_b, _none = pair_counts(_a, _b)
    _bars, _marks, _x = [], [], 0
    for _n, _ok_a, _ok_b in ((_both, 1, 1), (_only_a, 1, 0), (_only_b, 0, 1), (_none, 0, 0)):
        if _n:
            _bars += [{"who": who, "x1": _x, "x2": _x + _n, "color": color if ok else "#d9dfe5"}
                      for who, ok, color in ((_a, _ok_a, "#246bce"), (_b, _ok_b, "#b45b1b"))]
            _marks.append({"x": _x + _n / 2, "n": str(_n)})
            _x += _n
    duel_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 60, marginTop: 26, marginBottom: 40,
            x: { label: "the 133 failures, in the same order in both rows", domain: [0, 133] }, y: { label: null, domain: names, padding: 0.25 },
            marks: [
                Plot.barX(bars, { x1: "x1", x2: "x2", y: "who", fill: "color", stroke: "white", strokeWidth: 1.5 }),
                Plot.text(marks, { x: "x", text: "n", frameAnchor: "top", dy: -14, fontSize: 14, fontWeight: "bold" }),
            ],
        })
        """,
        variables={"bars": _bars, "marks": _marks, "names": [_a, _b]},
        width=640,
        height=170,
    )
    mo.vstack(
        [
            duel,
            duel_plot,
            mo.md(rf"""
            Colored: the strategy lifts the tin. Gray: it does not. The numbers on top count the failures in each group.
            Both save **{_both}**, only `{_a}` saves **{_only_a}**, only `{_b}` saves **{_only_b}**, neither saves **{_none}**.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Could luck give this split? Say two strategies are equally good. Then a failure that only one of them saves goes to either side like a coin.
    Let $b$ count the failures that only the first saves, and $c$ those that only the second saves.
    We ask how often $b + c$ throws of a fair coin split at least as unevenly, to either side (T4).
    This is the exact form of McNemar's test. [Chapter 73](73_photos_to_pick.py) uses the one-sided form, the sign test.
    [Success rates and their error bars](../learning/04_success_rate_intervals.py) shows how much certainty pairs add.

    Predict before you drag: is a split of 17 to 10 rare?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    split = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"P = \frac{2}{2^{\,b+c}}\sum_{i=0}^{\min(b,c)}\binom{b+c}{i},\qquad "
                r"b = \note{bb}{\tangle{b}},\qquad c = \note{cc}{\tangle{c}}"
            ),
            parameters={
                "b": {"value": 17, "min_value": 0, "max_value": 80, "step": 1, "digits": 0, "color": DATA},
                "c": {"value": 10, "min_value": 0, "max_value": 80, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"bb": "only the first saves", "cc": "only the second saves"},
            theme="light",
        )
    )
    return (split,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, split):
    _b, _c = int(split.values["b"]), int(split.values["c"])
    _n = _b + _c
    _p = mcnemar(_b, _c)
    split_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40,
            x: { label: "failures that go to the first strategy", tickFormat: d => String(d) }, y: { label: "chance, %", grid: true, domain: [0, 1.08 * Math.max(...rows.map(d => d.p))] },
            marks: [
                Plot.rectY(rows, { x1: d => d.i - 0.42, x2: d => d.i + 0.42, y: "p", fill: d => d.i <= low || d.i >= n - low ? "#b45b1b" : "#b9c4cf" }),
                Plot.ruleX([b], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": [{"i": i, "p": 100 * math.comb(_n, i) / 2**_n} for i in range(_n + 1)], "low": min(_b, _c), "n": _n, "b": _b},
        width=640,
        height=230,
    )
    mo.vstack(
        [
            split,
            split_plot,
            mo.md(rf"""
            The bars show all splits of {_n} throws of a fair coin. Green: your split. Orange: splits at least as uneven.
            Together the orange bars have the chance **{chance_text(_p)}**.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _low, _high = {}, {}
    for _s in ("repeat", "look", "skill"):
        _low[_s], _high[_s] = wilson(saved(_s), 133)
    mo.md(rf"""
    **Analogy.** Two pupils take the same test. The questions that both solve, or that both miss, do not show who is better.

    **Do.** Predict first, then drag to check:

    1. Put in the split of `skill` against `look` from the bars above. How many digits does the chance need?
    2. Set $b = 5$ and $c = 0$. Is this clear evidence?
    3. Keep the difference at 7, but take $b = 40$ and $c = 33$. Does the chance grow or shrink?

    **Observe.** The split 52 to 3 is less likely than 1 in a million, and so is 25 to 0. A split of 5 to 0 still has {100 * mcnemar(5, 0):.2g} %.
    A fair coin splits as unevenly as 17 to 10 in {100 * mcnemar(17, 10):.0f} % of all rounds. For 40 to 33 it is {100 * mcnemar(40, 33):.0f} %.

    | Strategy | Failures saved | 95 % interval |
    |:---|:---:|:---:|
    | `repeat` | {saved("repeat")} of 133 | {100 * _low["repeat"]:.0f} to {100 * _high["repeat"]:.0f} % |
    | `look` | {saved("look")} of 133 | {100 * _low["look"]:.0f} to {100 * _high["look"]:.0f} % |
    | `skill` | {saved("skill")} of 133 | {100 * _low["skill"]:.0f} to {100 * _high["skill"]:.0f} % |

    `repeat` saves no failure that `look` or `skill` loses. So here the second chance alone explains at most 17 of the 91 saved picks.
    What did `look` lack? The file names the end of each case. All {no_grasp_in_reach()["look"]} failures of `look` ended with no grasp in reach.
    It knew the place, but its search had too few ways to get there. For `skill` this happened {no_grasp_in_reach()["skill"]} times.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pairs = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_pairs])
    return (check_pairs,)


@app.cell(hide_code=True)
def _(check_pairs, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_pairs.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Which failures, and how good a look?

    A total hides the kinds. After a miss the tin still stands. A fallen tin may point in a bad direction.
    And until now the look was perfect. So we ran `skill` again and added an error to each look.
    The error is normal, with the spread $\sigma$ on each of the two axes of the table. Every new look draws a new one.

    Predict before you move the slider: which kind suffers first?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    look_error = mo.ui.slider(steps=[0, 5, 10, 20, 30], value=0, label="Error of the look, σ in mm:", show_value=True)
    return (look_error,)


@app.cell(hide_code=True)
def _(ObservablePlot, look_error, mo):
    _names = {"m": "missed", "p": "pushed", "t": "toppled", "s": "slipped"}
    _run = f"skill_{look_error.value}" if look_error.value else "skill"
    _who = ["repeat", "look", "skill"]
    _rows = [{"kind": f"{_names[k]}, {n} case{'s' * (n > 1)}", "who": who, "v": 100 * s / n, "n": s}
             for who, run in zip(_who, ("repeat", "look", _run)) for k, (s, n) in saved_by_kind(run).items()]
    kind_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 30, marginTop: 34,
            fx: { label: null, domain: kinds }, x: { domain: who, label: null, axis: null }, y: { label: "saved, %", domain: [0, 108], ticks: [0, 25, 50, 75, 100], grid: true },
            color: { legend: true, domain: who, range: ["#888888", "#b45b1b", "#246bce"] },
            marks: [
                Plot.barY(rows, { fx: "kind", x: "who", y: "v", fill: "who" }),
                Plot.text(rows, { fx: "kind", x: "who", y: "v", text: d => String(d.n), dy: -8 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _rows, "kinds": list(dict.fromkeys(r["kind"] for r in _rows)), "who": _who},
        width=640,
        height=260,
    )
    _runs = [(0, "skill"), (5, "skill_5"), (10, "skill_10"), (20, "skill_20"), (30, "skill_30")]
    _first = saved_by_the_first_new_try()
    _parts = [{"e": f"{e} mm", "part": part, "v": v} for e, run in _runs
              for part, v in (("first new look", _first[run]), ("second new look", saved(run) - _first[run]))]
    _bands = [{"e": f"{e} mm", "lo": 133 * wilson(saved(run), 133)[0], "hi": 133 * wilson(saved(run), 133)[1], "now": e == look_error.value} for e, run in _runs]
    error_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40,
            x: { label: "error of the look on each axis", domain: bands.map(d => d.e), padding: 0.35 }, y: { label: "failures saved, of 133", domain: [0, 133], grid: true },
            color: { legend: true, domain: ["first new look", "second new look"], range: ["#246bce", "#a23b78"] },
            marks: [
                Plot.barY(parts, { x: "e", y: "v", fill: "part" }),
                Plot.ruleX(bands, { x: "e", y1: "lo", y2: "hi", stroke: "#1b1b1b", strokeWidth: 1.5 }),
                Plot.text(bands.filter(d => d.now), { x: "e", y: "hi", text: d => "▼", dy: -10 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"parts": _parts, "bands": _bands},
        width=640,
        height=250,
    )
    mo.vstack(
        [
            look_error,
            kind_plot,
            mo.md(f"The numbers on the bars count saved failures. With σ = {look_error.value} mm the skill saves **{saved(_run)}** of 133:"),
            error_plot,
            mo.md("The black lines show the 95 % interval. The colors tell which of the two new tries lifted the tin."),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _kinds = saved_by_kind("skill")
    mo.md(rf"""
    **Analogy.** You reach for a glass with your eyes half shut. If your hand opens wider than your error, you still get it.

    **Do.** Predict first, then move the slider:

    1. At 0 mm, which kind of failure is hardest for `skill`?
    2. Go to 20 mm. Does the total fall?
    3. Go to 30 mm. Where does the second new look begin to help?

    **Observe.** With an exact look, `skill` saves all {_kinds["p"][1]} pushed tins and {_kinds["m"][0]} of {_kinds["m"][1]} missed ones. Of the fallen ones it saves {_kinds["t"][0]} of {_kinds["t"][1]}.
    One tin slipped, and one case shows nothing.
    Up to 20 mm the total stays between 91 and 94. At 30 mm it is {saved("skill_30")}.

    Is that a loss? The paired test of section 3 says: 17 failures favor the exact look, 10 the wrong one. Luck gives that in {100 * mcnemar(17, 10):.0f} % of all rounds.
    So 133 failures cannot settle it.
    Look at the hand instead. In the first tries it forgave a tin that was 4 cm away in 57 of 60 cases.
    With $\sigma$ = 20 mm on each axis, {100 * math.exp(-(4**2) / (2 * 2**2)):.0f} % of the looks miss the tin by more than 4 cm. With 30 mm it is {100 * math.exp(-(4**2) / (2 * 3**2)):.0f} %.

    At 30 mm the second new look saves {saved("skill_30") - saved_by_the_first_new_try()["skill_30"]} tins that the first one lost. Up to 20 mm it saves none.
    This fits section 1. A new look draws a new error, so the second try no longer shares the cause of the first.

    **Gap check.** We computed the share of looks beyond 4 cm. It is $e^{{-r^2 / 2\sigma^2}}$ for the distance $r$ and a normal error on two axes.
    We did not test whether it is the reason for the fall at 30 mm.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_kind = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_kind])
    return (check_kind,)


@app.cell(hide_code=True)
def _(check_kind, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_kind.value)})
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _cm = [cm for cm, _, _ in first_tries()]
    _first = [k for _, _, k in first_tries()]
    _series = {
        "look before the first try": [k + a for k, a in zip(_first, [0, 0, *saved_by_distance("look_first")])],
        "blind try, then skill": [k + a for k, a in zip(_first, [0, 0, *saved_by_distance("skill")])],
        "blind try, then repeat": [k + a for k, a in zip(_first, [0, 0, *saved_by_distance("repeat")])],
        "blind try alone": _first,
    }
    distance_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "how far the tin was moved, cm" }, y: { label: "tins lifted, of 60", domain: [0, 62], grid: true },
            color: { legend: true, domain: names, range: ["#147a68", "#246bce", "#b45b1b", "#888888"] },
            marks: [
                Plot.line(rows, { x: "x", y: "y", stroke: "who", strokeWidth: 2 }),
                Plot.dot(rows, { x: "x", y: "y", fill: "who", r: 4 }),
            ],
        })
        """,
        variables={"rows": [{"x": x, "y": y, "who": who} for who, ys in _series.items() for x, y in zip(_cm, ys)], "names": list(_series)},
        width=640,
        height=280,
    )
    mo.vstack(
        [
            mo.md(rf"""
            ## 5. Prevent or repair?

            Why not look before the first try? The experiment has this case too. It runs the same 360 starts, but the robot looks first.
            Then it lifts {sum(_series["look before the first try"])} of 360 tins. The blind first try plus the skill lifts {sum(_series["blind try, then skill"])}.
            Each point below counts 60 episodes:
            """),
            distance_plot,
            mo.md(rf"""
            At 6 cm the blue line dips. There the fingers hit the tin, and 18 of the 27 failures are fallen tins. The skill saves 2 of these 18.
            At 8 cm the hand misses 21 of 51 tins cleanly, and the skill saves all of these.
            A blind try is no neutral test: it can turn an easy task into a hard one.

            But a look costs time in every episode, also when nobody has moved the tin. A repair costs time only after a failure.
            Say a share $q$ of the episodes starts with a tin 8 cm from its old place. There the blind try fails at 51 of 60 places.
            A failure costs the way back (2.5 s), a look ($t$) and a new grasp (6.1 s). The two motion times come from the code of the skill.
            Predict before you drag: a look takes 1 s. How rare must a moved tin be before the blind try saves time?
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    price = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"&\text{look first: } t \\[4pt]"
                r"&\text{look after a failure: } q\cdot\tfrac{51}{60}\cdot(2.5 + t + 6.1) \\[8pt]"
                r"&q = \note{qq}{\tangle{q}},\qquad t = \note{tt}{\tangle{t}}\ \text{s}"
                r"\end{aligned}"
            ),
            parameters={
                "q": {"value": 0.50, "min_value": 0.0, "max_value": 1.0, "step": 0.02, "digits": 2, "color": WEIGHT},
                "t": {"value": 1.0, "min_value": 0.5, "max_value": 20.0, "step": 0.5, "digits": 1, "color": DATA},
            },
            notes={"qq": "share with a moved tin", "tt": "time of one look"},
            theme="light",
        )
    )
    return (price,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, price):
    _q, _t = price.values["q"], price.values["t"]
    _first, _after = extra_seconds(_q, _t)
    _even = _t / extra_seconds(1.0, _t)[1]
    _names = ["look first", "look after a failure"]
    price_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "share of episodes with a moved tin", domain: [0, 1] }, y: { label: "extra time per episode, s", grid: true, zero: true },
            color: { legend: true, domain: names, range: ["#147a68", "#246bce"] },
            marks: [
                Plot.ruleX([q], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "q", y: "s", stroke: "who", strokeWidth: 2 }),
                Plot.dot(now, { x: "q", y: "s", fill: "who", r: 6 }),
            ],
        })
        """,
        variables={"rows": [{"q": g, "s": s, "who": who} for g in (0.0, 1.0) for who, s in zip(_names, extra_seconds(g, _t))],
                   "now": [{"q": _q, "s": s, "who": who} for who, s in zip(_names, (_first, _after))], "names": _names, "q": _q},
        width=640,
        height=240,
    )
    mo.vstack(
        [
            price,
            price_plot,
            mo.md(rf"""
            Look first: **{_first:.1f} s** more per episode. Look after a failure: **{_after:.1f} s**. The lines meet at a share of {100 * _even:.0f} %.
            Tins lifted at the end: 100 % with the look first, {100 * (1 - _q * 10 / 60):.0f} % with the repair.
            This mixes two measured rows (0 cm and 8 cm) with your numbers.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    **Analogy.** You can check the oven before you leave, every day. Or you drive back on the day you smell smoke.
    The way back is short. The burnt kitchen is the price.

    **Do.** Predict first, then drag to check:

    1. Keep $t = 1$. Find the share $q$ where the lines meet.
    2. Set $t = 5$. Where do they meet now?
    3. Set $q = 1$. How many tins does the repair still lose?

    **Observe.** With a look of 1 s the lines meet at 12 %, with 5 s at 43 %. If the tin moves less often than that, the blind try is faster.
    But time is one price only. At $q = 1$ the repair ends with 83 % of the tins, the look first with 100 %.
    You can win back seconds. A fallen tin that no grasp reaches stays lost.

    **Gap check.** `look_first` uses the wide search of `skill`. So its lead over the blind try mixes two things: the look and the better search.
    The experiment did not measure the time of a look. A look here reads the simulator, and that takes no time at all.
    The sum also gives the check after the first try for free. With cameras that check is a look too.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_price = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(5)])
    mo.vstack([mo.md("Check section 5 before you go on. Answer, then open the line below."), *check_price])
    return (check_price,)


@app.cell(hide_code=True)
def _(check_price, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(5, check_price.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the second try after a failure": mo.md(r"""
            Write $F$ for "the first try fails" and $S$ for "the second try works". By T2 we need the share of $S$ among the cases of $F$.

            The first try fails in all episodes with a wrong plan, a share $h$. It also fails by chance, a share $(1-h)(1-p)$. So

            $$P(F) = h + (1-h)(1-p).$$

            With a wrong plan the second try never works (T3). With a right plan both tries are independent (T1):

            $$P(F \text{ and } S) = (1-h)\,(1-p)\,p.$$

            Divide the second line by the first. With $h = 0$ the result is $p$: a failure then tells us nothing.
            `test_second_try_against_a_simulation` draws 400,000 episodes for four pairs of $h$ and $p$ and counts.
            """),
            "Derivation: the exact McNemar test": mo.md(r"""
            Say both strategies are equally good. Then each failure that only one of them saves goes to either side with the chance 1/2.
            With $n = b + c$ such failures, a split of $i$ to $n - i$ has the chance $\binom{n}{i} / 2^n$ (T4).

            Splits at least as uneven as ours have $i \le \min(b, c)$ on one side, or the same on the other side.
            Both sides have the same sum, and this gives the factor 2:

            $$P = \frac{2}{2^n}\sum_{i=0}^{\min(b,c)}\binom{n}{i}.$$

            For an even split the two sides overlap in the middle, and we cut the result at 1.
            `test_mcnemar_against_all_rows_of_coins` writes down every row of up to 12 throws and counts.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. For your own robot

    | Question | What this experiment suggests |
    |:---|:---|
    | May the robot try again? | Only after a new look. Otherwise both tries share the same wrong plan |
    | What must the check report? | A name that chooses a motion, not only "failed" |
    | When should it stop? | When no grasp is in reach, or when the thing fell off the table. Then a person must help |
    | How do I test a recovery? | Copy each failed state, give every strategy the same copies, and add a blind repeat as a control |
    | Where do I invest first? | In a look before the first try, if the thing moves often or falls over easily |

    What the numbers cover: one simulated scene, one tin, one arm model, and one computer run of 360 episodes. No real robot took part.
    The look reads the true pose from the simulator and adds noise. No camera and no vision model took part.
    We chose the distances, so the mix of failures is ours. In your kitchen the mix is another one, and so is the share of 91 in 133.

    To run it, follow the Quickstart in the [README of the recovery](../../real2sim2real/recovery/README.md). It needs no GPU.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 7. Teach back

            **Teach back.** A colleague says: "Our robot lifts 70 % at the first try. With two more tries it will lift 97 %."
            What does this sum assume? Which two things do you ask them to build before they count on more tries?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The sum is 1 - 0.3 x 0.3 x 0.3 = 0.97. It assumes independent tries: each new try works with 70 %, whatever failed before.
            But failures often share a cause, for example a wrong place. Then repeats stop far below 97 %.
            Ask for a new look before each try, and for a check that names the failure and chooses another grasp.
            """)}),
            mo.md(r"""
            **Gap check.** If you multiplied the 30 % without a doubt, reread section 1. If you asked for a look only, reread the end of section 3.
            For friction in the fingers, see [Holding by friction](54_friction_hold.py). For the search of a hand pose, see [Moving the hand to a point](52_hand_to_point_ik.py).
            For a teacher that learns the way back from mistakes, see [Compounding error](../learning/01_compounding_error.py), section 2.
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
