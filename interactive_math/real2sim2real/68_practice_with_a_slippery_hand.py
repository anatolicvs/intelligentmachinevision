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
def lifts_by_friction():
    """Tins lifted at 200 new places: {friction: (script, planner, some approach of the planner's list works, four policies)}.

    Source: real2sim2real/results/openarm_rl_lift.json (script, seed0 to seed3) and
    real2sim2real/results/openarm_rl_planner.json (preview_mmp, any).
    """
    return {
        1.0: (157, 200, 200, (200, 200, 200, 200)),
        0.2: (88, 195, 200, (200, 200, 200, 200)),
        0.1: (32, 80, 194, (200, 200, 200, 200)),
        0.05: (0, 33, 180, (200, 200, 200, 92)),
        0.02: (0, 0, 0, (0, 0, 0, 0)),
    }


@app.function
def measured_press():
    """The scripted pick of the same tin: weight in N, and the summed press of both fingers in N, mean of the picks that worked.

    Source: real2sim2real/results/openarm_benchmark_video_synthetic.json (weight_N, finger_normal_N_mean_success).
    """
    return {"weight": 3.14721477, "both_fingers": {1.0: 101.28335893696395, 0.2: 79.02760401403131}}


@app.function
def second_recipe():
    """Four more policies with two settings changed: discount 0.99 instead of 0.98, bonus for random actions 0.004 instead of 0.002.

    levels: the level at the end of the training. lifts: of 200 places, for friction 1.0 and 0.02.
    Source: real2sim2real/results/openarm_rl_lift_gamma99.json.
    """
    return {"levels": (20, 20, 20, 0), "lifts": {1.0: (200, 200, 200, 0), 0.02: (146, 0, 0, 0)}}


@app.function
def learners():
    """One hour on one GPU for each run: (learner, worlds, mean steps in millions, best share, last share, tins lifted of 800, slippery of 800).

    The shares count won episodes during the training, one number for each of four seeds. The tests use the last copy.
    Source: real2sim2real/results/rl_bench.json.
    """
    return [
        ("PPO", 8192, 164, (1.0, 0.97, 1.0, 0.99), (0.73, 0.88, 0.79, 0.83), 800, 604),
        ("PPO that stops early", 8192, 150, (1.0, 0.99, 1.0, 1.0), (0.81, 0.67, 0.63, 0.79), 800, 331),
        ("TD3", 1024, 48, (0.94, 0.99, 0.98, 0.99), (0.0, 0.61, 0.65, 0.0), 400, 72),
        ("SAC", 1024, 41, (0.98, 1.0, 0.99, 1.0), (0.51, 0.0, 0.0, 0.0), 200, 0),
    ]


@app.function
def kitchen_script():
    """The scripted pick in the scene of learners(), a box table with a height from the Eyeful Tower kitchen: lifts of 200 at friction 1.0 and 0.05.

    Source: real2sim2real/results/rl_bench.json (scripted_pick).
    """
    return {1.0: 182, 0.05: 188}


@app.function
def needed_press(mass, friction):
    """The smallest press of each of two fingers, in N, that carries the weight: m g / (2 mu)."""
    return mass * 9.81 / (2 * friction)


@app.function
def normal_cdf(z):
    """The share of a standard normal distribution below z."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


@app.function
def lowest_friction(level, levels):
    """The lowest friction of a level: 0.8 at level 0, 0.04 at the last one, equal factors between (Curriculum in rl/task.py)."""
    return 0.8 * (0.04 / 0.8) ** (level / levels)


@app.function
def share_after_a_step(levels, spread):
    """A learner wins 70 % of its tries. Then the next level opens. The share that still works, in the toy of section 2."""
    return normal_cdf(0.5244005 - math.log(20) / levels / spread)


@app.function
def practice(levels, spread, first_seed=0, runs=5, rounds=100, tries=100):
    """The toy of section 2. Returns (share that would work in the hard world after each round, level at the end), one row for each run.

    A try presses with exp(aim + spread * noise) newton and works if this reaches needed_press(). After a round the aim
    moves half of the way to the mean of the tries that worked. levels = 0 starts and stays in the hard world.
    """
    lows = [lowest_friction(k, levels) for k in range(levels + 1)] if levels else [0.04]
    need = np.log([needed_press(0.32, mu) for mu in lows])
    noise = np.stack([np.random.default_rng(first_seed + r).standard_normal((rounds, tries)) for r in range(runs)])
    aim, level, shares = np.full(runs, math.log(2.0)), np.zeros(runs, int), np.zeros((runs, rounds))
    for k in range(rounds):
        x = aim[:, None] + spread * noise[:, k]
        works = x >= need[level][:, None]
        won = works.sum(axis=1)
        aim = np.where(won > 0, 0.5 * aim + 0.5 * (x * works).sum(axis=1) / np.maximum(won, 1), aim)
        level = np.where(won >= 0.7 * tries, np.minimum(level + 1, len(need) - 1), level)
        shares[:, k] = [normal_cdf((a - need[-1]) / spread) for a in aim]
    return shares, level


@app.function
def points(distance_cm, height_cm, fingers, gate=True):
    """The four main terms of reward() in rl/task.py for one moment, with an upright tin and no other contact.

    fingers: how many of the two fingers touch the tin. gate=False leaves out the condition of the lift term.
    """
    d = distance_cm / 100
    near = math.exp(-((d / 0.05) ** 2))
    both = 1.0 if fingers == 2 else 0.0
    lift = 4.0 * min(max(height_cm, 0.0), 8.0) / 8.0
    return {
        "reach": 0.5 * (1 - math.tanh(5 * d)) + 0.5 * near,
        "grasp": 0.5 * near * both,
        "lift": lift * near * both if gate else lift,
        "success": 3.0 if height_cm >= 3 and distance_cm <= 6 and fingers > 0 else 0.0,
    }


@app.function
def wilson(k, n, z=1.96):
    """The 95 % Wilson interval of k successes in n trials, as in ../learning/04_success_rate_intervals.py."""
    p = k / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Two fingers hold a tin by friction. How hard must each one press?",
         "At least m g / (2 μ). With 0.32 kg and friction 0.05 that is 31 N for each finger. Half the friction needs twice the press."),
        ("Why does a beginner learn nothing in a world where every try fails?",
         "All tries earn the same, so no try looks better than another. The rewards then give no direction for a change."),
        ("What does the curriculum of the lift task do, and when?",
         "It opens a harder level after 70 % of a round of episodes was won. In 20 levels the lowest friction falls from 0.8 to 0.04."),
        ("Why does the lift term count only while both fingers hold the tin near the hand?",
         "Without this gate a policy earns points when it knocks the tin into the air. With it a knock earns nothing for the height."),
        ("Four learners get one hour on one GPU each. What does the table compare, and what not?",
         "It compares what an hour of GPU time gives. PPO made 164 million steps in it and SAC 41 million, so it does not compare the value of a step."),
        ("A run won 99 % at some point and 0 % at the end. Which copy do you keep, and how do you choose it?",
         "Save copies on the way. Test all of them in the same world, because the shares come from different levels. Then test the winner on new places."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Friction: at most mu times press",
         "In the Coulomb model, friction at a finger holds at most mu times the force with which the finger presses."),
        ("T2", "At rest the forces cancel",
         "The forces on a thing that hangs still add up to zero."),
        ("T3", "Independent tries multiply",
         "If a try fails with the chance q, then n independent tries all fail with the chance q multiplied n times."),
        ("T4", "Equal rewards favor no try",
         "If all tries of a round earn the same reward, the rewards do not tell which try to repeat."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("F", "Slippery fingers must press harder", ["T1", "T2"]),
        ("L", "Levels bring the first success", ["F", "T3", "T4"]),
        ("R", "A gate in the reward", ["T4"]),
        ("M", "What practice gave", ["F", "L", "R"]),
        ("G", "Which learner, which copy", ["M"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "A tin of 0.25 kg hangs still between two fingers. How much force holds it up?",
         "About 2.5 N", ["About 0.25 N", "None, it is still"],
         "At rest the forces cancel, so friction carries the full weight of 0.25 x 9.81 N. If this was new, read [Holding by friction](54_friction_hold.py)."),
        ("footing", "One try works with the chance 1 in 1,000. You make 100 independent tries. How likely is at least one success?",
         "About 10 %", ["About 1 %", "About 63 %"],
         "All 100 fail with the chance 0.999 multiplied 100 times, 0.905. If this was new, read [Moving the hand to a point](52_hand_to_point_ik.py), section 3."),
        (1, "The friction falls from 0.2 to 0.05. What happens to the press that each finger needs?",
         "It grows 4 times", ["It grows 2 times", "It grows 16 times"],
         "The friction stands under the fraction line. A quarter of the friction needs four times the press."),
        (1, "At friction 0.05 each finger needs 31 N. The script pressed with 51 N at friction 1.0. At 0.05 it lifts nothing. What follows?",
         "Force alone is not enough", ["The formula must be wrong", "The tin is much too heavy"],
         "The formula gives the smallest press for a good grasp. It does not promise that the hand gets a good grasp."),
        (2, "All 100 tries of a round fail. What does the toy learner change?",
         "Nothing", ["It presses harder", "It tries more often"],
         "It moves towards the tries that worked. If none worked, there is nothing to move to (T4)."),
        (2, "One single step from friction 0.8 to 0.04, with the spread 0.5. What does the toy learner do after the step?",
         "It gets stuck", ["It learns faster", "It learns a bit later"],
         "The needed press grows 20 times at once. Then a try works only once in about 40 million."),
        (3, "The hand knocks the tin 8 cm into the air, and no finger holds it. What does the lift term with the gate pay?",
         "0 points", ["2 points", "4 points"],
         "The term counts only while both fingers touch the tin. Without the gate the same knock would pay 4 points."),
        (3, "Both fingers hold the tin at the right place, and it still stands on the table. What does this moment pay?",
         "1.5 points", ["0.5 points", "4.5 points"],
         "Reach pays 1 and grasp 0.5. So the next step up, the lift, starts from a safe place."),
        (4, "At friction 0.05 the four policies lift 692 of 800 tins. How do they share the 108 failures?",
         "One policy has all of them", ["Each has about a quarter", "Two policies have half each"],
         "Three policies lift 200 of 200, the fourth 92. The sum hides this, so report each seed."),
        (5, "In the same hour PPO made 164 million steps and SAC 41 million. What does the table compare?",
         "The gain of an hour", ["The gain of one step", "The best settings"],
         "Time was equal, practice was not. For the value of one step you would stop all learners at the same number of steps."),
        (5, "A copy won 99 % at level 2. A later copy won 80 % at level 20. Which copy is better?",
         "The shares cannot tell", ["The first, 99 is more", "The later, it trained more"],
         "The two shares come from worlds of different difficulty. Test both copies in the same world."),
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
def test_needed_press_against_a_search():
    # Second way: raise the press in small steps until the friction of two fingers carries the weight.
    for mass, mu in ((0.32, 0.05), (0.32, 1.0), (0.8, 0.3)):
        press = next(n for n in np.arange(0.0, 200.0, 0.001) if 2 * mu * n >= mass * 9.81)
        assert abs(press - needed_press(mass, mu)) < 0.0011
    assert abs(needed_press(0.32, 0.05) / needed_press(0.32, 0.2) - 4) < 1e-12


@app.function
def test_share_after_a_step_against_a_simulation():
    rng = np.random.default_rng(0)  # 400,000 tries: standard error below 0.001, tolerance four times that
    z = rng.standard_normal(400_000)
    for levels, spread in ((20, 0.5), (5, 0.5), (3, 0.9), (10, 0.2)):
        need = np.quantile(spread * z, 0.3)  # 70 % of the tries work at this need
        assert abs(share_after_a_step(levels, spread) - np.mean(spread * z >= need + math.log(20) / levels)) < 0.004
    assert abs(share_after_a_step(10**9, 0.5) - 0.7) < 1e-6
    assert abs(lowest_friction(0, 20) - 0.8) < 1e-12 and abs(lowest_friction(20, 20) - 0.04) < 1e-12


@app.function
def test_the_toy_learner_for_ten_seeds():
    done = lambda *a: (practice(*a, first_seed=0, runs=10)[0][:, -1] >= 0.7).sum()  # the page shows the first five of these
    assert done(20, 0.5) == done(5, 0.5) == done(2, 0.5) == 10  # small steps: every run learns the hard world
    assert done(1, 0.5) == done(0, 0.5) == 0                    # one big step or none: no run does
    assert done(3, 0.2) == 0 and done(4, 0.2) == 10             # a smaller spread needs more levels
    assert done(0, 1.0) == 10                                   # a wide spread finds the first success by luck
    shares, level = practice(0, 0.5)
    assert np.all(shares == shares[0, 0]) and np.all(level == 0)  # without a success nothing changes


@app.function
def test_the_gate():
    grid = [(d, h) for d in np.arange(0, 20.1, 0.5) for h in np.arange(0, 8.1, 0.5)]
    held = sum(points(0, 0, 2).values())
    # No finger on the tin: with the gate nothing beats a good grasp on the table, without it a knock does.
    assert held == 1.5 and max(sum(points(d, h, 0).values()) for d, h in grid) <= 1.0
    assert max(sum(points(d, h, 0, gate=False).values()) for d, h in grid) >= 4.0
    heights = [sum(points(0, h, 2).values()) for h in np.arange(0, 8.1, 0.5)]
    assert np.all(np.diff(heights) > 0) and heights[-1] == 8.5


@app.function
def test_numbers_that_the_text_quotes():
    assert [round(needed_press(0.32, mu), 1) for mu in (1.0, 0.2, 0.1, 0.05, 0.02)] == [1.6, 7.8, 15.7, 31.4, 78.5]
    assert round(measured_press()["weight"] / 9.81, 2) == 0.32
    assert [round(v / 2) for v in measured_press()["both_fingers"].values()] == [51, 40]
    assert round(needed_press(0.32, 0.8), 1) == 2.0 and round(needed_press(0.32, 0.04)) == 39
    assert 7.0e8 < 1 / normal_cdf(-(math.log(needed_press(0.32, 0.04) / 2)) / 0.5) < 8.0e8
    assert round(100 * share_after_a_step(20, 0.5)) == 59 and 3.5e7 < 1 / share_after_a_step(1, 0.5) < 4.5e7
    assert round(100 * (1 - normal_cdf(-math.log(needed_press(0.32, 0.04) / 2) / 0.5)) ** 1_000_000, 1) == 99.9
    assert 0.45 < 0.999**700 < 0.5 and round(100 * 0.999**3000) == 5 and round(100 * 0.999**1000) == 37
    assert round(measured_press()["both_fingers"][1.0] / 2 * 2 * 0.05 / 9.81, 2) == 0.52
    knock, stands = points(12, 8, 0, gate=False), points(12, 8, 0)
    assert round(sum(knock.values()), 1) == 4.2 and round(sum(stands.values()), 1) == 0.2
    assert round(math.exp(-1), 2) == 0.37 and 0.9 < 0.999**100 < 0.91
    policies = {mu: sum(r[3]) for mu, r in lifts_by_friction().items()}
    assert policies == {1.0: 800, 0.2: 800, 0.1: 800, 0.05: 692, 0.02: 0}
    lost = {name: sum(x == 0 for x in last) for name, _, _, _, last, _, _ in learners()}
    assert lost == {"PPO": 0, "PPO that stops early": 0, "TD3": 2, "SAC": 3}
    assert min(min(r[3]) for r in learners()) == 0.94
    assert round(learners()[0][2] / learners()[3][2]) == 4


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
    MODEL = {"light": "#6f5cbd", "dark": "#b3a4ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    _script, _, _, _policies = lifts_by_friction()[0.05]
    mo.md(rf"""
    # Practice with a slippery hand: why the easy case comes first

    In a simulated scene a scripted arm lifts a tin at {lifts_by_friction()[1.0][0]} of 200 places. Now make its fingers slippery, with friction 0.05.
    The same script lifts the tin at {_script} of 200 places.
    Four trained controllers learned the lift by practice in simulation. With the slippery hand they lift the tin {sum(_policies)} times in 800 tries.

    How can anybody learn that? If a beginner fails every time, no try shows the way to a better one.
    First we compute the force that a slippery hand needs. Then we look at a training that starts easy, and at a reward without a cheap trick.
    At the end we ask which learner to take, and which copy of the trained policy to keep.
    Such a controller is called a **policy**. It is a small neural network. It reads the state of arm and tin and says how each joint moves next.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | Reward and levels of the lift | [`task.py`](../../real2sim2real/rl/task.py) |
    | The lesson with its pictures and limits | [`rl/`](../../real2sim2real/rl/README.md) |
    | The test of script, planner and policies | [`openarm_rl_lift.json`](../../real2sim2real/results/openarm_rl_lift.json), [`openarm_rl_planner.json`](../../real2sim2real/results/openarm_rl_planner.json) |
    | Four learners with the same hour | [`learners.py`](../../real2sim2real/rl_bench/learners.py), [`rl_bench.json`](../../real2sim2real/results/rl_bench.json) |

    The learning library is [DexRL](https://github.com/NVlabs/DexRL) by NVIDIA. Reward, levels, worlds and tests are our own code.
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
    ## 1. How hard must slippery fingers press?

    Two fingers press on the tin from both sides, each with the force $N$ in newtons. Only friction holds the tin up.
    One finger holds at most $\mu N$, where the friction $\mu$ is a number without a unit (T1).
    The tin hangs still, so both fingers together must carry its weight $m g$ (T2):

    $$2\,\mu N \ge m g.$$

    Here $m$ is the mass in kilograms and $g = 9.81$ m/s² the pull of the earth.
    The tin of our tests has 0.32 kg. With a friction of 0.2 each finger needs 0.32 x 9.81 / (2 x 0.2) = 7.8 N.

    Predict before you drag: the friction falls from 0.2 to 0.05. How many times harder must a finger press?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    grip = mo.ui.anywidget(
        TangleLatex(
            latex=r"N = \frac{m\,g}{2\,\mu},\qquad m = \note{mm}{\tangle{m}}\ \text{kg},\qquad \mu = \note{uu}{\tangle{u}}",
            parameters={
                "m": {"value": 0.32, "min_value": 0.10, "max_value": 1.00, "step": 0.01, "digits": 2, "color": STATE},
                "u": {"value": 0.20, "min_value": 0.02, "max_value": 1.00, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={"mm": "mass of the tin", "uu": "friction of the fingers"},
            theme="light",
        )
    )
    return (grip,)


@app.cell(hide_code=True)
def _(ObservablePlot, grip, mo):
    _m, _u = grip.values["m"], grip.values["u"]
    _n = needed_press(_m, _u)
    _seen = measured_press()["both_fingers"][1.0] / 2
    grip_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 55, marginBottom: 40, marginRight: 20,
            x: { type: "log", label: "friction of the fingers", domain: [0.018, 1.1], ticks: tested, tickFormat: d => String(d) },
            y: { type: "log", label: "press of each finger, N", domain: [0.4, 300], ticks: [1, 3, 10, 30, 100, 300], tickFormat: d => String(d), grid: true },
            marks: [
                Plot.ruleY([seen], { stroke: "#147a68", strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.text([seen], { x: 0.36, y: d => d, text: d => "the script pressed with 51 N, at friction 1.0", dy: -9, fill: "#147a68" }),
                Plot.line(curve, { x: "u", y: "n", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot(curve.filter(d => tested.includes(d.u)), { x: "u", y: "n", fill: "#6f5cbd", r: 4 }),
                Plot.dot([now], { x: "u", y: "n", stroke: "#246bce", strokeWidth: 3, r: 8 }),
            ],
        })
        """,
        variables={"curve": [{"u": u, "n": needed_press(_m, u)} for u in (0.02, 0.05, 0.1, 0.2, 1.0)],
                   "tested": [0.02, 0.05, 0.1, 0.2, 1.0], "seen": _seen, "now": {"u": _u, "n": _n}},
        width=640,
        height=280,
    )
    _cells = " | ".join(f"{needed_press(_m, u):.1f} N" for u in lifts_by_friction())
    mo.vstack(
        [
            grip,
            grip_plot,
            mo.md(rf"""
            Each finger must press with **{_n:.1f} N**, as much as the weight of {_n / 9.81:.1f} kg. The dots mark the five frictions that we tested:

            | Friction | {" | ".join(map(str, lifts_by_friction()))} |
            |:---|:---:|:---:|:---:|:---:|:---:|
            | Press of each finger, {_m:.2f} kg | {_cells} |
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _press = measured_press()["both_fingers"]
    mo.md(rf"""
    **Analogy.** You carry a book between your flat hands. With dry hands a light press is enough.
    With soap on them you must press hard, and a small mistake lets the book shoot out.

    **Do.** Predict first, then drag to check:

    1. Keep 0.32 kg and go from friction 0.2 to 0.05.
    2. Go on to 0.02. Does the dot stay below the green line?
    3. Go back to 0.05. How heavy may the tin be before the dot crosses the green line?

    **Observe.** At 0.05 each finger needs {needed_press(0.32, 0.05):.0f} N, four times as much as at 0.2. At 0.02 it needs {needed_press(0.32, 0.02):.0f} N.
    The green line comes from the simulator. At friction 1.0 the script pressed with {_press[1.0] / 2:.0f} N for each finger, the mean of 46 picks that worked.
    At friction 0.2 it was {_press[0.2] / 2:.0f} N, the mean of 24. So friction 0.05 asks for less than this hand gave, and 0.02 for more.
    At 0.05 a tin of 0.52 kg would reach the line.

    But the script lifts nothing at 0.05. So enough force is needed, but it does not settle the lift. How the hand closes, and where, counts as well.

    **Gap check.** The formula needs two upright walls. A hand that tilts the tin carries a part of the weight from below. Section 4 has such a case.
    For the friction cone and moving hands, see [Holding by friction](54_friction_hold.py).
    [Lesson 9 of Physical AI](../../physical_ai/lesson09_grasps/README.md), exercise 3, loads a gripper until the box slips and compares with this formula.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_grip = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_grip])
    return (check_grip,)


@app.cell(hide_code=True)
def _(check_grip, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_grip.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Start easy, then make it harder

    Reinforcement learning means learning by trial and error: the learner repeats more of what earned more.
    If every try fails, every try earns the same. Then the rewards give no direction (T4).

    Take a toy learner that decides one thing only: how hard to press. Its tries spread around an aim.
    The logarithm of the press is normal, with the spread $\sigma$. A try works if the press reaches the $N$ of section 1.
    After 100 tries the aim moves half of the way to the mean of the tries that worked. If none worked, it stays.
    The beginner aims at 2 N. With friction 0.04 the tin needs 39 N.

    The real training uses levels, a **curriculum**. The friction of the easiest level is 0.8, that of the hardest 0.04.
    The next level opens when 70 % of a round worked. With $L$ steps between them, each step makes the needed press $20^{1/L}$ times larger.
    How many tries still work right after such a step?

    Predict before you drag: is one big step enough, $L = 1$?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    course = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"&\text{share after a step} = \Phi\!\left(0.52 - \frac{\ln 20}{L\,\sigma}\right) \\[8pt]"
                r"&L = \note{ll}{\tangle{L}},\qquad \sigma = \note{ss}{\tangle{s}}"
                r"\end{aligned}"
            ),
            parameters={
                "L": {"value": 20, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": MODEL},
                "s": {"value": 0.50, "min_value": 0.20, "max_value": 1.00, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={"ll": "steps from easy to hard", "ss": "spread of the tries"},
            theme="light",
        )
    )
    return (course,)


@app.cell(hide_code=True)
def _(ObservablePlot, course, mo):
    _levels, _spread = int(course.values["L"]), course.values["s"]
    _names = ["starts easy, with levels", "starts in the hard world"]
    _shares = [practice(_levels, _spread)[0], practice(0, _spread)[0]]
    course_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "rounds of 100 tries" }, y: { label: "would work with friction 0.04, %", domain: [-2, 102], grid: true },
            color: { legend: true, domain: names, range: ["#246bce", "#b45b1b"] },
            marks: [Plot.line(rows, { x: "k", y: "y", z: "run", stroke: "who", strokeWidth: 1.8, strokeOpacity: 0.8 })],
        })
        """,
        variables={"rows": [{"k": 0 if k < 0 else k + 1, "y": 100 * float(s[max(k, 0)]), "who": who, "run": f"{who} {r}"}
                            for who, table in zip(_names, _shares) for r, s in enumerate(table) for k in range(len(s))], "names": _names},
        width=640,
        height=270,
    )

    def _tell(table):
        rounds = [int(np.argmax(s >= 0.7)) + 1 for s in table if s[-1] >= 0.7]
        return f"{len(rounds)} of 5" + (f", in {min(rounds)} to {max(rounds)} rounds" if rounds else "")

    _after = share_after_a_step(_levels, _spread)
    _of = f"{100 * _after:.0f} %" if _after >= 0.01 else f"1 try in {1 / _after:,.0f}" if _after > 1e-9 else "less than 1 try in a billion"
    mo.vstack(
        [
            course,
            course_plot,
            mo.md(rf"""
            One step makes the needed press {20 ** (1 / _levels):.2f} times larger. Right after it, **{_of}** still works.
            Each line is one run of the toy, with five random starts for each way.
            Runs that learn the hard world: with levels **{_tell(_shares[0])}**, without **{_tell(_shares[1])}**.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _first = normal_cdf(-math.log(needed_press(0.32, 0.04) / 2) / 0.5)
    mo.md(rf"""
    **Analogy.** Nobody learns to swim in a storm. You start where you can stand. The next pool is a little deeper, not an ocean.

    **Do.** Predict first, then drag to check:

    1. Set $L = 1$. What do the blue lines do after the easy level?
    2. Find the smallest $L$ with which all five blue runs learn.
    3. Go back to $L = 20$ and set $\sigma = 1.00$. Why do the orange runs learn now?

    **Observe.** At the start values a try in the hard world works about once in {1 / _first / 1e6:,.0f} million. A million tries still all fail in 99.9 % of cases (T3).
    No orange run ever sees a success, so none moves.
    With one big step the blue runs learn the easy world and then get stuck as well. $L = 2$ is enough here, and $L = 20$ is slower.
    With the small spread $\sigma = 0.20$ three steps are too few, and four are enough.
    With the wide spread 1.00 a lucky try comes soon, and the orange runs learn too. But this needs luck, and a spread that fits the gap.

    The real training can also stay at the start. All four policies of our recipe reached the last level.
    With a second recipe, one of four was still at level {second_recipe()["levels"][3]} at the end. It lifts {second_recipe()["lifts"][1.0][3]} of 200 tins even with normal friction.
    The second recipe changed two settings at once, the discount and the bonus for random actions. So we cannot say which of the two did it.

    **Gap check.** The toy is much simpler than the real curriculum. The real one also moves the tin by up to 4 cm and changes its mass by up to 30 %.
    It draws the friction of each world between the value of the level and 1.0. So some easy worlds always stay.
    We did not train without levels. So this page shows the idea, and no measured gain.
    How a policy moves towards better tries is the topic of [Learning to walk by trial and error](56_ppo_trial_and_error.py).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_course = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_course])
    return (check_course,)


@app.cell(hide_code=True)
def _(check_course, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_course.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A reward that asks for a grip

    Even in the easy world a full lift is a long chain of right moves. So the reward also pays for the way there, 20 times per second:

    | Term | Points | Counts when |
    |:---|:---:|:---|
    | reach | up to 1 | the hand comes near the grasp point |
    | grasp | up to 0.5 | both fingers touch the tin, near the grasp point |
    | lift | up to 4 | the tin rises, up to 8 cm, **and** both fingers touch it near the grasp point |
    | success | 3 | the tin is 3 cm up, near the hand, and only the hand touches it |

    The "and" in the third row is a **gate**. The code names the trick that it stops: a hand can knock the tin into the air.
    Without the gate the height alone would pay. The gate has two parts. One is the number of fingers.
    The other falls with the distance $d$ between the hand and the grasp point. The height $h$ counts up to 8 cm.

    Below, the hand has knocked the tin away. Predict: does this moment pay more than a good grasp on the table, 1.5 points?
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    touch = mo.ui.radio(options={"no finger": 0, "one finger": 1, "both fingers": 2}, value="no finger", label="Touch the tin:", inline=True)
    moment = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"&\text{lift} = 4\cdot\frac{h}{8\ \text{cm}}\cdot e^{-(d/5\,\text{cm})^2}\cdot[\text{both fingers}] \\[8pt]"
                r"&d = \note{dd}{\tangle{d}}\ \text{cm},\qquad h = \note{hh}{\tangle{h}}\ \text{cm}"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 12.0, "min_value": 0.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": STATE},
                "h": {"value": 8.0, "min_value": 0.0, "max_value": 8.0, "step": 0.5, "digits": 1, "color": STATE},
            },
            notes={"dd": "hand to grasp point", "hh": "height of the tin"},
            theme="light",
        )
    )
    return moment, touch


@app.cell(hide_code=True)
def _(ObservablePlot, mo, moment, touch):
    _d, _h = moment.values["d"], moment.values["h"]
    _pay = {"with the gate": points(_d, _h, touch.value), "without the gate": points(_d, _h, touch.value, gate=False)}
    points_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 110, marginBottom: 40, marginTop: 24,
            x: { label: "points for this moment", domain: [0, 9], grid: true }, y: { label: null, domain: ways, padding: 0.3 },
            color: { legend: true, domain: ["reach", "grasp", "lift", "success"], range: ["#b9c4cf", "#6f5cbd", "#246bce", "#147a68"] },
            marks: [
                Plot.barX(rows, { x: "v", y: "way", fill: "term" }),
                Plot.ruleX([1.5], { stroke: "#1b1b1b", strokeDasharray: "4,4" }),
                Plot.text(["a good grasp on the table: 1.5"], { x: 1.5, frameAnchor: "top", dy: -14, dx: 4, textAnchor: "start", text: d => d }),
                Plot.ruleX([0]),
            ],
        })
        """,
        variables={"rows": [{"way": way, "term": t, "v": v} for way, terms in _pay.items() for t, v in terms.items()], "ways": list(_pay)},
        width=640,
        height=190,
    )
    _with, _without = (sum(t.values()) for t in _pay.values())
    mo.vstack(
        [
            moment,
            touch,
            points_plot,
            mo.md(f"This moment pays **{_with:.1f}** points with the gate and **{_without:.1f}** without it."),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    **Analogy.** A sports teacher pays for the height of the ball over the net. A pupil kicks it to the ceiling and wants full marks.
    So the rule says: the height counts only if you still hold the ball.

    **Do.** Predict first, then drag to check:

    1. Read the two bars of the knock. Which one passes the dashed line?
    2. Choose "both fingers" and set $d = 0$, $h = 0$. Then lift the tin slowly. Where does the sum jump?
    3. Stay at $h = 8$ and move the hand to $d = 5$. How much of the lift term remains?

    **Observe.** Without the gate the knock pays {sum(points(12, 8, 0, gate=False).values()):.1f} points, more than a good grasp on the table.
    A learner that repeats what pays more could then practice knocking. With the gate the knock pays {sum(points(12, 8, 0).values()):.1f} points.
    With both fingers each step up pays more than the one before: 1.5 on the table, 8.5 at 8 cm. The jump of 3 points comes at 3 cm.
    At $d = 5$ cm the gate leaves {100 * math.exp(-1):.0f} % of the lift term.

    **Gap check.** These are sums from the reward function, not from a training. We did not train without the gate.
    The page leaves out smaller parts. The lift term also asks for an upright tin. Moved neighbors and jerky motions cost points.
    The success term asks for one finger only, so look at `one finger` with $d = 4$ too.
    [Lesson 10 of Physical AI](../../physical_ai/lesson10_rl_environment/README.md), exercise 2, adds up such points over whole episodes.
    It shows before any training which behavior a reward pays most.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gate = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_gate])
    return (check_gate,)


@app.cell(hide_code=True)
def _(check_gate, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_gate.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. What practice gave

    Now the measurement. Four policies trained in 8,192 copies of one table scene, each from its own random start.
    Our pipeline rebuilt this scene from a rendered video of a simulated room.
    The test runs in another engine, MuJoCo C. It has 200 new places of the tin, up to 3 cm from the scan in each direction. Three ways compete:

    | Way | How it works | Knows the friction? |
    |:---|:---|:---:|
    | script | computes one grasp and follows it | no |
    | planner | tries a list of approaches in a second simulator, then executes the best one | yes |
    | policy | the trained network, 20 decisions per second | no |

    Predict first: at which friction do the three ways part? Then switch from the sum to the single policies.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    view = mo.ui.radio(options=["all four policies together", "each policy alone"], value="all four policies together", label="Show:", inline=True)
    return (view,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, view):
    _alone = view.value == "each policy alone"
    _rows = []
    for _mu, (_script, _planner, _, _seeds) in lifts_by_friction().items():
        _ways = [("script", _script, 200), ("planner", _planner, 200)]
        _ways += [(f"policy {s}", k, 200) for s, k in enumerate(_seeds, 1)] if _alone else [("policies", sum(_seeds), 800)]
        for _way, _k, _all in _ways:
            _lo, _hi = wilson(_k, _all)
            _rows.append({"mu": str(_mu), "way": _way, "v": 100 * _k / _all, "lo": 100 * _lo, "hi": 100 * _hi})
    _names = list(dict.fromkeys(r["way"] for r in _rows))
    friction_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginTop: 30,
            fx: { label: "friction of the fingers", domain: frictions, labelAnchor: "center" }, x: { domain: names, axis: null }, y: { label: "tins lifted, %", domain: [0, 102], grid: true },
            color: { legend: true, domain: names, range: ["#888888", "#b45b1b", "#246bce", "#5b93dd", "#1a4c92", "#6f5cbd"] },
            marks: [
                Plot.barY(rows, { fx: "mu", x: "way", y: "v", fill: "way" }),
                Plot.ruleX(rows, { fx: "mu", x: "way", y1: "lo", y2: "hi", stroke: "#1b1b1b" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _rows, "names": _names, "frictions": [str(mu) for mu in lifts_by_friction()]},
        width=640,
        height=280,
    )
    _table = "\n".join(
        f"            | {mu} | {needed_press(0.32, mu):.1f} N | {s} of 200 | {p} of 200 | {some} of 200 | {sum(four)} of 800 |"
        for mu, (s, p, some, four) in lifts_by_friction().items())
    mo.vstack(
        [
            view,
            friction_plot,
            mo.md(rf"""
            The black lines show the 95 % interval. "Some approach" counts the places where at least one approach of the planner's list lifts the tin.

            | Friction | Press needed | Script | Planner | Some approach | Policies |
            |:---|:---:|:---:|:---:|:---:|:---:|
{_table}
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _lift = lifts_by_friction()
    mo.md(rf"""
    **Analogy.** You can explain to a child how to ride a bike, and the child still falls. Ten afternoons of practice teach what the words leave out.

    **Do.** Look and compare:

    1. Which way is enough with normal friction, 1.0?
    2. Compare "Planner" and "Some approach" at 0.05. What was missing, a good grasp or a good choice?
    3. Switch to "each policy alone" at 0.05.

    **Observe.** With friction 1.0 the planner is as good as the policies, 200 of 200. The script misses 43 places, because its search finds no grasp in reach there.
    Practice beats the planner only when the hand gets slippery.
    At 0.05 a working approach was in the list at {_lift[0.05][2]} of 200 places. The planner chose one at {_lift[0.05][1]}.
    It chooses by a preview in a second simulator. A grasp that works there can still fail in the test.
    Three policies lift the tin at all 200 places. The fourth lifts it at {_lift[0.05][3][3]}. The sum of {sum(_lift[0.05][3])} hides that.

    At 0.02 all fail. Two things come together there. The fingers need {needed_press(0.32, 0.02):.0f} N, more than we ever measured.
    And the lowest friction of the training was 0.04, so nobody had practiced this. The files do not tell which one stopped them.
    It is not impossible: one policy of the second recipe lifts the tin at {second_recipe()["lifts"][0.02][0]} of 200 places with 0.02.
    We recorded this policy in the simulator at one place. There it tilts the tin so that the tin rests in the hand.
    Then the formula of section 1 no longer describes the hold.

    **Gap check.** All of this is one simulated scene with one tin. The policies read the exact place of the tin from the simulator, not from a camera.
    No real arm took part, and no test shows that these policies work in another scene.
    For the planner, see the [page about the robots](../../real2sim2real/docs/robots.md), "Preview before the motion".
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gain = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_gain])
    return (check_gain,)


@app.cell(hide_code=True)
def _(check_gain, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_gain.value)})
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _runs = [{"run": f"{name}, run {s + 1}", "who": name, "best": 100 * b, "last": 100 * l}
             for name, _, _, best, last, _, _ in learners() for s, (b, l) in enumerate(zip(best, last))]
    copies_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 165, marginBottom: 40, marginRight: 20,
            x: { label: "episodes won during the training, %", domain: [-3, 103], grid: true }, y: { label: null, domain: runs.map(d => d.run) },
            color: { legend: true, domain: names, range: ["#246bce", "#147a68", "#b45b1b", "#a23b78"] },
            marks: [
                Plot.ruleY(runs, { x1: "last", x2: "best", y: "run", stroke: "who", strokeWidth: 1.5 }),
                Plot.dot(runs, { x: "best", y: "run", stroke: "who", fill: "white", r: 5, strokeWidth: 2 }),
                Plot.dot(runs, { x: "last", y: "run", fill: "who", r: 5 }),
            ],
        })
        """,
        variables={"runs": _runs, "names": [row[0] for row in learners()]},
        width=640,
        height=400,
    )
    _table = "\n".join(
        f"            | {name} | {worlds:,} | {steps} million | {sum(x > 0 for x in last)} of 4 | {lifted} of 800 | {slippery} of 800 |"
        for name, worlds, steps, _, last, lifted, slippery in learners())
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Which learner, and which copy?

            Our four policies used PPO, a method that changes the policy in small steps ([PPO clip](../rl/08_ppo_clip.py)).
            We compared it with three others in a second scene: a box as a table, with one tin on it.
            The table height comes from a 3D model of the Eyeful Tower kitchen, a public data set of Meta.
            "PPO that stops early" ends a round of learning when the policy has changed enough.
            The other two are TD3 ([Fujimoto et al., 2018](https://arxiv.org/abs/1802.09477)) and SAC ([soft RL](../rl/09_soft_rl_entropy.py)).
            They keep old steps in a memory and learn from them again and again.

            Each learner had four runs, and each run had one hour on one GPU of the same type.
            Ring: the best share of won episodes at any time. Dot: the share at the end. Predict: do the dots sit in the rings?
            """),
            copies_plot,
            mo.md(rf"""
            Then the last copy of each run was tested at 200 new places. "Slippery" means friction 0.05 instead of 1.0:

            | Learner | Worlds | Steps in one hour | Runs above 0 % at the end | Tins lifted | Slippery |
            |:---|:---:|:---:|:---:|:---:|:---:|
{_table}
            | Script, no learning | | | | {kitchen_script()[1.0]} of 200 | {kitchen_script()[0.05]} of 200 |
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    **Analogy.** A pupil knows the poem on Tuesday and has forgotten it on Friday. If only Friday counts, record the Tuesday.

    **Do.** Look and compare:

    1. Which runs end at 0 %? Did they ever know the lift?
    2. Divide the steps of PPO by the steps of SAC.
    3. Compare the script with PPO in the last column.

    **Observe.** All 16 runs won at least 94 % at some point. At the end two TD3 runs and three SAC runs win nothing.
    The test agrees: TD3 lifts half of the tins, SAC a quarter. So these learners found the lift, and five of their eight runs lost it again.
    The files do not say why.

    **One hour on one GPU** fixes the time, not the practice. PPO made four times as many steps as SAC. It ran 8,192 worlds at once, SAC 1,024.
    So the table answers: what does one hour of GPU time give, with these settings? It does not answer: who learns more from each step?
    If steps are expensive, as on a real robot, the second question counts. Each learner ran with one set of settings only.

    Which copy do you keep? This test took the last one. A copy saved at the ring could lift the tin, at least in the world of that moment.
    But do not choose by the rings. A share counts wins at the level of that moment, and levels never go down.
    So a ring can come from an easy world and a dot from a hard one. PPO shows it: its dots lie at 73 to 88 %, and its last copies lift 800 of 800.
    Test all saved copies in the same world. Then test the winner again on new places, because
    [the best of several is partly lucky](../learning/07_questions_about_a_result.py).

    **Gap check.** With slippery fingers the script lifts {kitchen_script()[0.05]} of 200 tins in this second scene. PPO lifts 604 of 800 after one hour.
    At the table of section 4 the same script lifted none. So the gain of practice depends on the scene, and you must measure it in yours.
    Four runs are few, and the file gives only their sum for the last two columns. It does not show how far the runs lie apart.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_copy = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(5)])
    mo.vstack([mo.md("Check section 5 before you go on. Answer, then open the line below."), *check_copy])
    return (check_copy,)


@app.cell(hide_code=True)
def _(check_copy, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(5, check_copy.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the share right after a step": mo.md(r"""
            In the toy a try presses with $e^{x}$, where $x$ is normal with the mean $a$ and the spread $\sigma$. It works if $x \ge \ln N$.
            So the share of tries that work is $\Phi\big((a - \ln N)/\sigma\big)$, with the normal distribution function $\Phi$.

            A level opens when this share is 0.70. Then $(a - \ln N)/\sigma = 0.52$, because $\Phi(0.52) = 0.70$.
            Now the friction falls by the factor $20^{-1/L}$. By section 1 the needed press grows by $20^{1/L}$, and $\ln N$ grows by $\ln 20 / L$.
            The aim $a$ has not moved yet, so the new share is

            $$\Phi\!\left(0.52 - \frac{\ln 20}{L\,\sigma}\right).$$

            For $L = 20$ and $\sigma = 0.5$ that is $\Phi(0.22) = 0.59$. `test_share_after_a_step_against_a_simulation` draws 400,000 tries.
            """),
            "Derivation: how long is the wait for the first success?": mo.md(r"""
            A try works with the chance $p$. By T3, $n$ independent tries all fail with the chance $(1-p)^n$.
            For a small $p$ this is close to $e^{-pn}$. After $n = 1/p$ tries it has fallen to $1/e$, about 37 %.

            So the wait is about $1/p$ tries, and it differs a lot from run to run. Take $p$ = 1 in 1,000 and 100 tries per round.
            Then half of all runs see a success within 7 rounds, and 5 % still wait after 30 rounds. This is why one run proves little.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. For your own training

    | Question | What these runs suggest |
    |:---|:---|
    | My policy never succeeds. What now? | Make the first level so easy that random tries work now and then |
    | How large may a step between levels be? | So small that many tries still work after it. Raise the level only after success |
    | How do I find tricks in my reward? | Write down what a bad behavior earns, and compare it with the good one before you train |
    | How many runs do I need? | More than one. One of our four policies was much weaker, and one of the second recipe never started |
    | Which copy do I ship? | One that you tested in the hard world. The last one may have lost the lift |
    | Do I need practice at all? | Test a script and a planner first. At friction 1.0 the planner was as good |

    One training of section 4 took 2.1 to 2.6 hours on one GPU. The [README of the lesson](../../real2sim2real/rl/README.md) shows the commands, also for a smaller GPU.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 7. Teach back

            **Teach back.** A colleague trains a robot to open a stuck door. The reward is 1 when the door is open and 0 otherwise.
            After a day the reward is still 0. The colleague wants a bigger network. What do you say, and which two changes do you suggest?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            All tries earned 0, so nothing told the learner which try was better. A bigger network does not change that.
            First, start with a door that opens easily, and make it stiffer after most tries succeed.
            Second, pay for the steps on the way, for example the hand on the handle. Let each step count only when the one before it holds.
            Then ask what a cheap trick would earn, such as a kick against the door.
            """)}),
            mo.md(r"""
            **Gap check.** If the levels did not come to mind, reread section 2. If the kick did not, reread section 3.
            For training in worlds that differ on purpose, see [Walking with surprises](57_walking_with_surprises.py).
            For the number of worlds on one GPU, see [Practice in many worlds at once](58_many_worlds_onnx.py).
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
