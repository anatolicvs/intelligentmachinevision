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
def gate():
    """The settings and pass marks of the gate.

    Source: the constants of real2sim2real/r2s2r/gates.py (drop, grip) and real2sim2real/plugins/qualify.py (settle).
    """
    return {
        "drop_mm": 30, "drop_tilts_deg": (0, 7, 15), "drop_s": 4, "drift_mm": 1.0, "speed_m_s": 0.01, "height_mm": 1.0, "load": (0.9, 1.1),
        "jaw_forces_n": (8, 14), "heights": (0.25, 0.48, 0.75), "needed_height": 0.48, "jaw_friction": 0.65, "opening_mm": 85,
        "rise_mm": 60, "lift_mm": 50, "tilt_deg": 10,
        "settle_s": 4, "sideways_mm": 0.5, "settle_height_mm": 1.0, "gap_mm": 0.5, "turn_deg": 1.0, "overlap_mm": 2.0,
    }


@app.function
def measured():
    """Every measured number of this notebook.

    Source: real2sim2real/results/r2s2r_robustness.json (pick), r2s2r_scenes.json (scenes), r2s2r_library.json (library),
    and real2sim2real/r2s2r/README.md, section 2.2 (box).

    pick: the scripted OpenArm pick, 100 fixed starts for each row. thing, hand: factors on the friction. Then: lifted, starts without a
    grasp in reach, lifts that equal the base to the last digit. lift_change: the largest change of the lift against the base, in mm.
    scenes: (name, movable things, drops passed, grips passed, grips tried, most height change in the settle test in mm).
    """
    return {
        "pick": {
            "weight_n": 2.4525, "finger_force_n": 134.3, "finger_force_at_5_percent_n": 77.8, "lift_change_thing_up_mm": 0.26,
            "base_interval_percent": (80, 93),
            "friction": [
                ("nothing", 1.0, 1.0, 88, 12, 100),
                ("thing -25 %", 0.75, 1.0, 88, 12, 100),
                ("thing at 5 %", 0.05, 1.0, 88, 12, 100),
                ("thing +25 %", 1.25, 1.0, 88, 12, 12),
                ("both -25 %", 0.75, 0.75, 88, 12, 12),
                ("both +25 %", 1.25, 1.25, 88, 12, 12),
                ("both at 5 %", 0.05, 0.05, 88, 12, 12),
                ("both at 1 %", 0.01, 0.01, 0, 12, 12),
            ],
            "moved_2_mm": {"lifted": (82, 82, 89, 83), "no_grasp": (18, 18, 11, 17), "lost": 34, "gained": 18},
        },
        "scenes": [
            ("counter", 3, 3, 12, 12, 0.005), ("kitchen_r2s", 6, 6, 12, 12, 0.581), ("openarm_truth", 4, 4, 12, 12, 0.004),
            ("tabletop_r2s", 8, 8, 12, 12, 0.585), ("video_synthetic", 4, 4, 12, 12, 0.006),
        ],
        "library": {"products": 32, "passed": 32, "drops": (96, 96), "grips": (356, 384), "too_wide": 24, "low_lift": 4,
                    "bottle_kg": 0.61, "bottle_lift_mm": 41.4},
        "box": {"kg": 0.8, "lift_mm": 49.3},
    }


@app.function
def grip_limit(mu, force):
    """The largest load in N that two jaws hold by friction. force: the press of one jaw in N."""
    return 2 * mu * force


@app.function
def contact_friction(mu_a, mu_b, priority_a=0, priority_b=0):
    """The friction that MuJoCo gives to a contact of two shapes, with the default option fricmix="max"."""
    if priority_a != priority_b:
        return mu_a if priority_a > priority_b else mu_b
    return max(mu_a, mu_b)


@app.function
def pick_frictions(thing, hand):
    """(friction in the grasp, friction of the tin on the table) for factors on the friction of the things and of the hand.

    Scene openarm_truth: tin and table have 0.8 and priority 0, the fingers have 1.0 and priority 1.
    """
    return contact_friction(0.8 * thing, 1.0 * hand, 0, 1), contact_friction(0.8 * thing, 0.8)


@app.function
def needed_friction(weight, finger_force):
    """The smallest friction that holds the weight. finger_force: the press of both fingers together."""
    return weight / finger_force


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("When do two jaws hold a thing by friction alone?",
         "When 2 mu N is at least m g. N is the press of one jaw, mu the friction of the contact."),
        ("Why test each thing alone before a robot tries to pick it?",
         "A wrong mass or shape makes the robot fail, and the blame falls on the policy. The test finds the thing at fault."),
        ("How does MuJoCo choose the friction of a contact between two shapes?",
         "The shape with the higher priority decides alone. With equal priority the larger of the two values counts by default."),
        ("You randomize the friction of the thing, and the fingers have the higher priority. What does the grasp feel?",
         "Nothing. The friction of the fingers counts alone. Randomize the fingers as well."),
        ("How do you test a randomization itself?",
         "Run its extreme values on the same starts. If the results are equal to the last digit, the change never arrived."),
        ("The fingers press with 134 N in total and the tin weighs 2.45 N. Which friction is enough?",
         "About 0.02. So this pick cannot tell if a friction value of 0.8 or 0.4 is right."),
        ("Name two things that a passed gate does not prove.",
         "That the friction matches the real thing, and that the robot can reach and hold it with its own hand."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Friction has a limit",
         "A pad that presses with the force N holds at most mu times N along its surface."),
        ("T2", "Holding means carrying the weight",
         "A thing that hangs still between two pads needs friction as large as its weight."),
        ("T3", "One friction for each contact",
         "MuJoCo gives a contact the friction of the shape with the higher priority. With equal priority its default takes the larger value."),
        ("T4", "Same input, same digits",
         "A program with one thread and without random numbers gives the same result for the same input, digit for digit."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("H", "Two jaws hold or slip", ["T1", "T2"]),
        ("M", "Three tests with fixed marks", ["H"]),
        ("F", "Whose friction counts", ["T3"]),
        ("R", "Does the change arrive at all", ["H", "F", "T4"]),
        ("G", "What a pass proves", ["M", "R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "A pad with the friction 0.5 presses with 10 N. How much can it hold along its surface?",
         "5 N", ["10 N", "20 N"],
         "0.5 x 10 N = 5 N. If this was new, read [A grasp by friction alone](09_friction_grasp.py)."),
        ("footing", "What does domain randomization change at random?",
         "The physics of the training world", ["The motions of the robot", "The order of the test runs"],
         "Masses, frictions and pushes vary, so the policy cannot rely on one value. If this was new, read [Walking with surprises](57_walking_with_surprises.py)."),
        (1, "The file says that a hollow tin has the density of solid steel. Which test finds this?",
         "The grip test", ["The drop test", "The settle test"],
         "A heavy tin falls and stands like a light one. Only the jaws must carry it, and there the weight counts."),
        (1, "Why are the pass marks constants in the code and no parameters?",
         "Nobody relaxes them in passing", ["The test then runs faster", "MuJoCo accepts only constants"],
         "A parameter invites someone to change it until a bad scene passes."),
        (2, "Pads: friction 1.0, priority 1. Thing: friction 0.3, priority 0. Which friction has the contact?",
         "1.0", ["0.3", "0.65"],
         "The pads have the higher priority, so their value counts alone (T3)."),
        (2, "Both priorities are 0. The pads have 0.65, the thing has 0.3. Which friction has the contact?",
         "0.65", ["0.3", "0.475"],
         "With equal priority the larger value counts. A slippery thing alone changes nothing."),
        (3, "You lower the friction of the thing by 25 %. All 100 lifts stay equal to the last digit. What do you learn?",
         "The change never reached the grasp", ["The grasp is robust to friction", "The friction value is right"],
         "A change that arrives moves at least the last digits (T4). Here the fingers have the higher priority."),
        (3, "The fingers press with 134 N in all, and the tin weighs 2.45 N. Which friction is enough?",
         "0.02", ["0.20", "0.50"],
         "2.45 / 134 = 0.018. A strong hand hides a wrong friction value."),
        (4, "A scene has the status PASS. What does this prove?",
         "Its things pass fixed tests in simulation", ["Its friction values match the real things", "A robot will succeed in this scene"],
         "The gate uses the friction that you wrote down, and its jaws are not your robot."),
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
def test_grip_limit_against_a_small_simulation():
    # Second way: let the thing fall for 1 s while each pad gives as much friction as it needs, up to its limit (T1).
    rng = np.random.default_rng(0)
    for _ in range(200):
        mu, force, mass = rng.uniform(0.1, 1.2), rng.uniform(1, 20), rng.uniform(0.05, 3)
        v = z = 0.0
        for _ in range(100):
            hold = 2 * min(mu * force, mass * 9.81 / 2)
            v += 0.01 * (hold / mass - 9.81)
            z += 0.01 * v
        assert (abs(z) < 1e-9) == (grip_limit(mu, force) >= mass * 9.81)


@app.function
def test_contact_friction_against_the_written_rule():
    # Every pair of priorities, and random values: compare with a list that is sorted by priority, then by friction.
    rng = np.random.default_rng(1)
    for _ in range(500):
        a, b = (float(rng.uniform(0, 2)), int(rng.integers(0, 3))), (float(rng.uniform(0, 2)), int(rng.integers(0, 3)))
        want = sorted([a, b], key=lambda s: (s[1], s[0]))[-1][0]
        assert contact_friction(a[0], b[0], a[1], b[1]) == want == contact_friction(b[0], a[0], b[1], a[1])


@app.function
def test_the_rule_predicts_every_friction_row():
    p = measured()["pick"]
    base = pick_frictions(1.0, 1.0)
    for name, thing, hand, lifted, no_grasp, same in p["friction"]:
        # All 100 lifts equal the base exactly if neither contact friction changed. Else only the starts without a grasp do.
        assert (same == 100) == (pick_frictions(thing, hand) == base), name
        assert same in (100, no_grasp)
        assert (lifted > 0) == (pick_frictions(thing, hand)[0] >= needed_friction(p["weight_n"], p["finger_force_n"])), name


@app.function
def test_numbers_that_the_text_quotes():
    g, d = gate(), measured()
    assert [round(grip_limit(g["jaw_friction"], n), 1) for n in g["jaw_forces_n"]] == [10.4, 18.2]
    assert round(grip_limit(0.65, 14) / 9.81, 2) == 1.86
    assert round(grip_limit(0.65, 8) / 9.81, 2) == 1.06 and round(d["box"]["kg"] * 9.81 / 10.4, 2) == 0.75
    assert round(4000 * 2e-4, 3) == d["box"]["kg"] and round(7850 * 2e-4, 2) == 1.57
    assert 1.57 * 9.81 > grip_limit(0.65, 8) and 1.57 * 9.81 < grip_limit(0.65, 14)
    p = d["pick"]
    assert round(needed_friction(p["weight_n"], p["finger_force_n"]), 3) == 0.018
    assert round(needed_friction(p["weight_n"], p["finger_force_at_5_percent_n"]), 3) == 0.032
    assert sum(100 - x for x in p["moved_2_mm"]["lifted"]) == sum(p["moved_2_mm"]["no_grasp"])
    assert sum(p["moved_2_mm"]["lifted"]) - 4 * 88 == p["moved_2_mm"]["gained"] - p["moved_2_mm"]["lost"]
    assert sum(s[1] for s in d["scenes"]) == sum(s[2] for s in d["scenes"]) == 25
    lib = d["library"]
    assert lib["grips"][1] - lib["grips"][0] == lib["too_wide"] + lib["low_lift"]
    assert round(math.sqrt(2 * 9.81 * g["drop_mm"] / 1000), 2) == 0.77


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The gate before the robot: three tests, and a randomization that changes nothing

    A robot arm closes its fingers on a tin, lifts, and the tin stays on the table. Who is at fault?
    It could be the policy, the planner, the hand, or the tin. A scanned tin looks right in every picture, even if the file gives it 8 kg.
    So one stage of our pipeline tests each thing alone, before a robot sees it. Our recorder of demonstrations refuses a scene without a PASS.

    The second half is about random changes of the physics in training. We lowered the friction of a thing, and the hand never felt it.
    You will see the rule behind this, and a cheap way to find it out.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The drop test and the grip test | [`r2s2r/gates.py`](../../real2sim2real/r2s2r/gates.py) |
    | The settle test, PASS or REWORK | [`plugins/qualify.py`](../../real2sim2real/plugins/qualify.py) |
    | The same pick with small errors in the scene | [`r2s2r/robustness.py`](../../real2sim2real/r2s2r/robustness.py), [`r2s2r_robustness.json`](../../real2sim2real/results/r2s2r_robustness.json) |
    | The lesson with all measurements | [`r2s2r/README.md`](../../real2sim2real/r2s2r/README.md), sections 2.2 and 2.3 |

    The protocol and most pass marks follow [InSpatio-R2S2R](https://arxiv.org/abs/2612.21930), an open system from scan to robot. The code is our own.

    | Neighbors | Topic |
    |:---|:---|
    | [A grasp by friction alone](09_friction_grasp.py) and [Holding by friction](54_friction_hold.py) | the friction rule while the hand moves |
    | [The settle test](43_settle_test.py) | how a shift and a turn are measured |
    | [Touch points](45_touch_points.py) | why a thing can wander although nobody touches it |
    | [From a few photos to a robot pick](73_photos_to_pick.py) | what a successful pick in simulation shows |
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
    _g = gate()
    _tilts = "{}, {} and {}".format(*_g["drop_tilts_deg"])
    _speed = math.sqrt(2 * 9.81 * _g["drop_mm"] / 1000)
    _limit = grip_limit(_g["jaw_friction"], _g["jaw_forces_n"][0])
    mo.md(rf"""
    ## 1. Three tests with fixed marks

    | Test | What happens | It passes if |
    |:---|:---|:---|
    | Drop | The thing falls {_g["drop_mm"]} mm onto a bench, tilted by {_tilts} degrees. It has {_g["drop_s"]} s to come to rest | In the last second it drifts at most {_g["drift_mm"]:g} mm and moves at most {_g["speed_m_s"]:g} m/s. Its lowest point is within {_g["height_mm"]:g} mm of the bench. The bench carries {_g["load"][0]:g} to {_g["load"][1]:g} of its weight |
    | Grip | Two free jaws press with {_g["jaw_forces_n"][0]} N or {_g["jaw_forces_n"][1]} N each, then rise by {_g["rise_mm"]} mm. We try two sides and three heights | It rises more than {_g["lift_mm"]} mm and tilts less than {_g["tilt_deg"]} degrees. Both jaws press, and nothing rests on the bench |
    | Settle | The whole scene runs for {_g["settle_s"]} s without a robot | Each thing moves at most {_g["sideways_mm"]:g} mm sideways and {_g["settle_height_mm"]:g} mm in height, and turns at most {_g["turn_deg"]:g} degree. At the start it overlaps by at most {_g["overlap_mm"]:g} mm |

    In the drop the thing meets the bench with {_speed:.2f} m/s, and then it must come to rest.
    The grip test counts only for the thing that the robot must pick. It must hold at {100 * _g["needed_height"]:.0f} % of its height, on one side, with both forces.

    The jaws hold by friction alone. Let $N$ be the press of one jaw in newtons and $\mu$ the friction of the contact. The mass $m$ is in kg.
    With $g = 9.81$ m/s² the thing stays up if (T1, T2)

    $$2\,\mu\,N \ge m\,g.$$

    The jaws have $\mu = {_g["jaw_friction"]:g}$. With 8 N they hold up to $2 \cdot 0.65 \cdot 8 = {_limit:.1f}$ N. A tin of 0.3 kg needs only $0.3 \cdot 9.81 = {0.3 * 9.81:.2f}$ N.

    A scan gives the outside of a tin. It does not say what is inside, so the mass comes from a guessed density $\varrho$: $m = \varrho V$.
    Take a box of 5 x 4 x 10 cm, so $V$ is 200 cm³. Predict before you drag: does it still pass if the guess is solid steel, about 7,850 kg/m³?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    jaws = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"2\,\mu\,N \;\ge\; \varrho\,V g,\qquad \varrho = \note{rr}{\tangle{rho}}\ \text{kg/m}^3,"
                r"\qquad \mu = \note{mm}{\tangle{mu}}"
            ),
            parameters={
                "rho": {"value": 1500, "min_value": 200, "max_value": 8000, "step": 50, "digits": 0, "color": UNCERTAINTY},
                "mu": {"value": 0.65, "min_value": 0.2, "max_value": 1.2, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={"rr": "guessed density", "mm": "friction of the contact"},
            theme="light",
        )
    )
    return (jaws,)


@app.cell(hide_code=True)
def _(ObservablePlot, jaws, mo):
    _rho, _mu = jaws.values["rho"], jaws.values["mu"]
    _load = _rho * 2e-4 * 9.81
    _limits = [{"n": n, "y": grip_limit(_mu, n), "t": f"limit with {n} N on each jaw"} for n in gate()["jaw_forces_n"]]
    jaws_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "guessed density, kg/m³", domain: [0, 8000], tickFormat: d => d.toLocaleString("en-US") },
            y: { label: "force, N", domain: [0, 36], grid: true },
            marks: [
                Plot.ruleY(limits, { y: "y", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.text(limits, { x: 100, y: "y", text: "t", dy: -8, textAnchor: "start", fill: "#6f5cbd", fontSize: 12 }),
                Plot.line([{ x: 0, y: 0 }, { x: 8000, y: 8000 * 2e-4 * 9.81 }], { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot([{}], { x: rho, y: load, r: 7, fill: "#b45b1b" }),
            ],
        })
        """,
        variables={"limits": _limits, "rho": _rho, "load": _load},
        width=640,
        height=270,
    )
    _say = " ".join(f"With {r['n']} N the limit is {r['y']:.1f} N: it **{'holds' if r['y'] >= _load else 'slips'}**." for r in _limits)
    mo.vstack(
        [
            jaws,
            jaws_plot,
            mo.md(rf"""
            Orange: the weight of the box for each density. Purple: the most that the jaws can hold by the rule.
            Your box has {_rho * 2e-4:.2f} kg and weighs **{_load:.1f} N**. {_say}
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _b, _lib, _g = measured()["box"], measured()["library"], gate()
    _use = 100 * _b["kg"] * 9.81 / grip_limit(_g["jaw_friction"], 8)
    mo.md(rf"""
    **Analogy.** A lift has a plate: at most 8 persons. The inspector loads it before the first passenger enters.

    **Do.** Predict first, then drag to check:

    1. Drag $\varrho$ to 7,850, solid steel. Which of the two forces still holds?
    2. Find the density where 8 N is just enough. How heavy is the box then?
    3. Set $\varrho = 4000$. The box now has 0.8 kg. What does the rule say for 8 N?

    **Observe.** Solid steel gives 1.57 kg. By the rule 8 N slips and 14 N holds, and the gate asks for both. So the weaker press is the sharper test.
    The limit for 8 N is 1.06 kg.

    At 0.8 kg the rule says "holds", with {_use:.0f} % of the limit in use. The simulated jaws disagree a little.
    They lift this box by {_b["lift_mm"]:g} mm, and the mark is {_g["lift_mm"]} mm. So it fails.
    The [README](../../real2sim2real/r2s2r/README.md) names two reasons. Contacts in MuJoCo are soft, so a loaded contact creeps a little before it slides.
    And the jaws accelerate the box upward, which costs force on top of the weight.
    The rule is a limit for a thing at rest. The gate tests the whole lift. More on the creep is in [MuJoCo soft contact](40_mujoco_soft_contact.py).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_jaws = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_jaws])
    return (check_jaws,)


@app.cell(hide_code=True)
def _(check_jaws, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_jaws.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Whose friction counts?

    Friction belongs to a pair: rubber on glass, steel on ice. But a scene file gives each shape its own number.
    So the simulator must make one value out of two. MuJoCo has a fixed rule for this ([documentation](https://mujoco.readthedocs.io/en/latest/modeling.html#contact-parameters)):

    | Case | Friction of the contact |
    |:---|:---|
    | One shape has a higher `priority` | the value of this shape, and the other one is ignored |
    | Both have the same `priority` | the larger of the two values |

    An example with pads of 1.0 and a tin of 0.8. If the pads have priority 1 and the tin 0, the contact gets 1.0.
    With equal priority it gets $\max(1.0,\,0.8) = 1.0$ as well.
    Since version 4.1.0 the option `fricmix` offers two other ways to mix equal priorities. The default is still the larger value.

    Predict before you drag: the pads have priority 1. How far must you lower the friction of the thing until the grasp feels it?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    pair = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\mu_{\text{pads}} &= \note{mp}{\tangle{pads}},\qquad \text{priority} = \note{pp}{\tangle{ppads}} \\[14pt]"
                r"\mu_{\text{thing}} &= \note{mt}{\tangle{thing}},\qquad \text{priority} = \note{pt}{\tangle{pthing}}"
                r"\end{aligned}"
            ),
            parameters={
                "pads": {"value": 1.0, "min_value": 0.05, "max_value": 1.5, "step": 0.05, "digits": 2, "color": MODEL},
                "ppads": {"value": 1, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": MODEL},
                "thing": {"value": 0.8, "min_value": 0.05, "max_value": 1.5, "step": 0.05, "digits": 2, "color": DATA},
                "pthing": {"value": 0, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"mp": "friction of the pads", "pp": "0 or 1", "mt": "friction of the thing", "pt": "0 or 1"},
            theme="light",
        )
    )
    return (pair,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pair):
    _pads, _thing = pair.values["pads"], pair.values["thing"]
    _pp, _pt = int(pair.values["ppads"]), int(pair.values["pthing"])
    _now = contact_friction(_pads, _thing, _pp, _pt)
    _grid = np.arange(0.0, 1.5001, 0.025)
    pair_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "friction of the thing", domain: [0, 1.5] }, y: { label: "friction of the contact", domain: [0, 1.6], grid: true },
            marks: [
                Plot.line(rows, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 3 }),
                Plot.ruleX([thing], { stroke: "#147a68", strokeDasharray: "4,4" }),
                Plot.dot([{}], { x: thing, y: now, r: 7, fill: "#246bce" }),
            ],
        })
        """,
        variables={"rows": [{"x": float(x), "y": float(contact_friction(_pads, x, _pp, _pt))} for x in _grid], "thing": _thing, "now": _now},
        width=640,
        height=240,
    )
    _why = ("The pads have the higher priority." if _pp > _pt else "The thing has the higher priority." if _pt > _pp
            else "Both have the same priority, so the larger value counts.")
    _down, _up = (contact_friction(_pads, f * _thing, _pp, _pt) for f in (0.75, 1.25))
    mo.vstack(
        [
            pair,
            pair_plot,
            mo.md(rf"""
            Blue: the friction of the contact for every friction of the thing. {_why} The contact gets **{_now:.2f}**.
            Now randomize the thing by 25 % down and up, from {_thing:.2f} to {0.75 * _thing:.2f} and {1.25 * _thing:.2f}. The contact gets **{_down:.2f}** and **{_up:.2f}**.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Analogy.** Two people choose a film. If one of them is the boss, the wish of the other does not matter.

    **Do.** Predict first, then drag to check:

    1. Drag the friction of the thing over its whole range. What does the contact do?
    2. Set the priority of the pads to 0. From which value on does the grasp feel the thing?
    3. Now set the priority of the thing to 1 and lower its friction. Is this the randomization that you wanted?

    **Observe.** With priority 1 on the pads the blue line is flat. No friction of the thing changes the contact, not even 0.05.
    With equal priority the line bends at $\mu_{\text{thing}} = \mu_{\text{pads}}$. Below this point a slippery thing still changes nothing.

    The fingers of our OpenArm and TidyBot models have priority 1. So a random friction of the thing never reaches the grasp.
    The log of a training would say "friction randomized", and the policy would know one single friction.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pair = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_pair])
    return (check_pair,)


@app.cell(hide_code=True)
def _(check_pair, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_pair.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _p = measured()["pick"]
    _need = needed_friction(_p["weight_n"], _p["finger_force_n"])
    mo.md(rf"""
    ## 3. Test the randomization itself

    You need no theory to find this out. Change the value by a large factor, run the same starts again, and compare.
    We did this with a scripted pick of the OpenArm model in MuJoCo. Each variant ran the same 100 starts, so we can compare lift by lift.

    How much friction does this pick need? The two fingers together press with $F = {_p["finger_force_n"]:.0f}$ N, the mean over the 88 lifts of the base run.
    The tin weighs $m g = {_p["weight_n"]:.2f}$ N. The rule of section 1, with $F = 2N$, gives the smallest friction that holds:

    $$\mu_{{\text{{needed}}}} = \frac{{m\,g}}{{F}} = \frac{{{_p["weight_n"]:.2f}}}{{{_p["finger_force_n"]:.0f}}} = {_need:.3f}.$$

    In this scene the fingers have the friction 1.0 with priority 1. The tin and the table have 0.8 with priority 0.
    Choose what is left of each friction, in percent: $s_t$ for the things and $s_h$ for the hand.
    Predict before you drag: at which $s_t$ does the hand lose the tin if you leave $s_h$ at 100 %?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    left = mo.ui.anywidget(
        TangleLatex(
            latex=r"s_t = \note{tt}{\tangle{t}}\ \%,\qquad s_h = \note{hh}{\tangle{h}}\ \%",
            parameters={
                "t": {"value": 75, "min_value": 1, "max_value": 125, "step": 1, "digits": 0, "color": DATA},
                "h": {"value": 100, "min_value": 1, "max_value": 125, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"tt": "friction of the things", "hh": "friction of the hand"},
            theme="light",
        )
    )
    return (left,)


@app.cell(hide_code=True)
def _(ObservablePlot, left, mo):
    _p = measured()["pick"]
    _t, _h = left.values["t"] / 100, left.values["h"] / 100
    _need = needed_friction(_p["weight_n"], _p["finger_force_n"])
    _grasp, _table = pick_frictions(_t, _h)
    _runs = [{"t": 100 * a, "h": 100 * b, "n": f"{k}", "ok": "lifted 88 of 100" if k else "lifted 0 of 100"} for _, a, b, k, _, _ in _p["friction"]]
    left_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 60, marginBottom: 42, marginRight: 20,
            x: { type: "log", domain: [0.7, 180], label: "friction of the things, % of the start value" },
            y: { type: "log", domain: [0.7, 180], label: "friction of the hand, %" },
            color: { legend: true, domain: ["lifted 88 of 100", "lifted 0 of 100"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.axisX([1, 5, 25, 100], { text: d => `${d}` }),
                Plot.axisY([1, 5, 25, 100], { text: d => `${d}` }),
                Plot.rect([{}], { x1: 0.7, x2: 180, y1: need, y2: 180, fill: "#246bce", fillOpacity: 0.1 }),
                Plot.ruleY([need], { stroke: "#246bce", strokeWidth: 2 }),
                Plot.text([{}], { x: 0.8, y: need, text: d => "the rule: the hand holds above this line", dy: -9, textAnchor: "start", fill: "#246bce", fontSize: 12 }),
                Plot.dot(runs, { x: "t", y: "h", fill: "ok", r: 7 }),
                Plot.dot([{}], { x: t, y: h, r: 11, stroke: "#246bce", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={"runs": _runs, "need": 100 * _need, "t": 100 * _t, "h": 100 * _h},
        width=640,
        height=330,
    )
    _same = (_grasp, _table) == pick_frictions(1.0, 1.0)
    _verdict = "the hand holds the tin" if _grasp >= _need else "the tin slips"
    _felt = "Neither contact changed. The run must repeat the base run digit for digit." if _same else "At least one contact changed, so the lifts must differ."
    mo.vstack(
        [
            left,
            left_plot,
            mo.md(rf"""
            Filled dots: measured runs. Blue ring: your choice. Blue area: where the rule predicts a lift, with the finger force of the base run.
            In the grasp counts **{_grasp:.3f}**, needed is {_need:.3f}: {_verdict}. Between tin and table counts **{_table:.2f}**. {_felt}
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _p = measured()["pick"]
    _m = _p["moved_2_mm"]
    _rows = "\n".join("    | {} | {:.2f} | {:.2f} | {} of 100 | {} of 100 |".format(name, *pick_frictions(a, b), k, same) for name, a, b, k, _, same in _p["friction"])
    mo.md(rf"""
    **Analogy.** You turn a knob on an old radio, and the sound stays exactly the same. Then the knob is not connected.

    **Do.** Predict first, then drag to check:

    1. Keep $s_h = 100$ and drag $s_t$ from 125 down to 1. Does the friction in the grasp move?
    2. Now lower $s_h$. At which value does the tin slip?
    3. Set $s_t = 125$ and $s_h = 100$. Which contact changed?

    **Observe.** The border is flat: only the hand decides, and it slips at $s_h = 1$. The measured dots agree with the rule. Here are all friction runs:

    | Changed | Friction in the grasp | Friction on the table | Lifted | Lift equal to the base, to the last digit |
    |:---|:---:|:---:|:---:|:---:|
{_rows}

    The two friction columns come from the rule of section 2. The counts are measured, in simulation.
    In 12 of the 100 starts the planner finds no grasp in reach. Their lift is 0 in every run, so the last column cannot fall below 12.

    Look at "thing -25 %". All 100 lifts repeat the base to the last digit. The number of successes alone would have looked like good news.
    "Thing +25 %" differs a little, by at most {_p["lift_change_thing_up_mm"]:.2f} mm. There the tin has 1.0 and the table 0.8, so the larger value now counts on the table.
    The grasp still does not feel it.

    At 5 % of both frictions the fingers press with only {_p["finger_force_at_5_percent_n"]:.0f} N. The need rises to {needed_friction(_p["weight_n"], _p["finger_force_at_5_percent_n"]):.3f}, and 0.05 is still enough.
    So the true border lies somewhere between 1 and 5 %. We measured nothing in between.

    This strong hand cannot tell you if a friction value is right. It uses {100 * needed_friction(_p["weight_n"], _p["finger_force_n"]):.0f} % of what its friction allows.
    The grip test with 8 N is sharper: there the same tin uses {100 * _p["weight_n"] / grip_limit(gate()["jaw_friction"], 8):.0f} % of the limit.

    A change that does arrive looks different. We moved each thing by 2 mm and turned it by up to 2 degrees, with four random draws.
    The pick then worked in {", ".join(map(str, _m["lifted"][:-1]))} and {_m["lifted"][-1]} of 100 starts. The base has 88, with a 95 % interval from {_p["base_interval_percent"][0]} to {_p["base_interval_percent"][1]} %.
    Against the base, {_m["lost"]} of the 400 starts were lost and {_m["gained"]} gained. Every failure was a start without a grasp in reach.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_left = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_left])
    return (check_left,)


@app.cell(hide_code=True)
def _(check_left, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_left.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _d, _g = measured(), gate()
    _lib = _d["library"]
    _rows = "\n".join(f"    | `{n}` | {k} of {m} | {a} of {b} | {h:.3f} mm |" for n, m, k, a, b, h in _d["scenes"])
    mo.md(rf"""
    ## 4. What a pass proves, and what it does not

    Five scenes of our pipeline went through the gate, and all five passed:

    | Scene | Things that passed the drop | Grips of the target | Most height change in the settle test |
    |:---|:---:|:---:|:---:|
{_rows}

    `counter` and `kitchen_r2s` come from photos of the public data set Mip-NeRF 360. The other three scenes are synthetic: a program built them.

    We also tested {_lib["products"]} products from the library of InSpatio-R2S2R, after our own conversion of their shapes. All {_lib["passed"]} passed.
    They held in {_lib["grips"][0]} of {_lib["grips"][1]} single grips. In {_lib["too_wide"]} grips the side was wider than the {_g["opening_mm"]} mm between the jaws.
    In {_lib["low_lift"]} grips the lift was too low. One of them was a bottle of {_lib["bottle_kg"]:g} kg, held with 8 N at 75 % of its height. It rose by {_lib["bottle_lift_mm"]:g} mm.
    It passed anyway, because the gate asks for the grip at 48 %.

    One mark has a history. Upstream allows a height change of 0.5 mm. Our tool places products {_g["gap_mm"]:g} mm above the table, so that nothing overlaps.
    So two sound scenes failed at first, with changes a little above 0.5 mm. We then set the mark to {_g["settle_height_mm"]:g} mm: 0.5 mm plus the known gap.
    We changed a mark after a result, so the reason belongs beside it. A thing that floats 3 mm high still fails.

    A PASS holds for one exact file. The gate stores a checksum of the scene file, a number that changes when the file changes.
    The recorder [`relook.py`](../../real2sim2real/r2s2r/relook.py) refuses a scene without a PASS, and also one that changed after the test.

    These gaps remain:

    | The gate does not see | So this can happen |
    |:---|:---|
    | The picture of the thing | The contact shape is smaller than the picture, and the hand closes on air |
    | The real friction | A guess stays a guess. The jaws have {_g["jaw_friction"]:g} and the larger value counts, so a slippery thing passes too |
    | Which way is up | A thing falls over, lies still, and passes the drop test |
    | Your robot | Its hand has another shape and another force, and the thing can be out of reach |

    All numbers of this notebook come from simulation. No real robot moved for them.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pass = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_pass])
    return (check_pass,)


@app.cell(hide_code=True)
def _(check_pass, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_pass.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the grip rule for two jaws": mo.md(r"""
            Nothing pushes the thing sideways, so the two presses cancel: both jaws press with the same force $N$.
            Each jaw holds at most $\mu N$ along its surface (T1). Both together hold at most $2\mu N$.
            A thing that hangs still needs $m g$ (T2). So it stays up exactly when $2\mu N \ge m g$.
            Solve for the mass: the heaviest thing is $m = 2\mu N / g$. This gives 1.06 kg for 8 N and 1.86 kg for 14 N.
            `test_grip_limit_against_a_small_simulation` lets 200 random things hang for one second.
            If the hand also speeds up with $a$, the need grows to $m(g + a)$. See [A grasp by friction alone](09_friction_grasp.py), section 3.
            """),
            "Why equal digits are such a strong sign": mo.md(r"""
            The simulator uses no random numbers after the start. The same start and the same values give the same lift, digit for digit (T4).
            Now change a value that takes part in a contact. Then the forces change a little, and the last digits of the lift move.
            So 100 equal lifts mean that the value took part in nothing.
            `test_the_rule_predicts_every_friction_row` checks this for all eight rows.
            All lifts are equal exactly in the rows where the rule leaves both contacts unchanged.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. For your own scene

    | Step | Question that it answers |
    |:---|:---|
    | Test each thing alone, then the whole scene, then the robot | Which part is at fault when the pick fails? |
    | Fix the marks before the first result, and write down why each one has its value | Did I move the mark until it fit? |
    | Run each randomization at its extreme values, on the same starts | Does the change arrive at all? |
    | Compare the lifts, and not only the count of successes | Is an equal count luck, or is nothing connected? |

    | Lesson with code | Why read it |
    |:---|:---|
    | [Lesson 04, the drop test](../../physical_ai/lesson04_drop_test/README.md) | breaks a drop test in nine ways and finds each cause in the file |
    | [Lesson 09, grasps](../../physical_ai/lesson09_grasps/README.md) | an arm closes, lifts and holds a box, and you measure the heaviest box |
    | [Lesson 14, the actuation gap](../../physical_ai/lesson14_actuation_gap/README.md) | compares a simulated arm with recorded motions of a real one, which no gate in simulation can do |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 6. Teach back

            **Teach back.** A colleague says: "I randomized the friction of the cup from 0.4 to 1.2. The success rate did not move, so the policy is robust."
            Which two explanations are possible? Which one run tells them apart?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Either the grasp has a large reserve, or the friction of the cup never reached the contact.
            Run the same starts with 0.4 and with 1.2 and compare the lifts digit by digit. Equal digits mean that nothing arrived.
            Then look at the priority of the fingers. If it is higher, randomize the friction of the fingers as well.
            """)}),
            mo.md(r"""
            **Gap check.** If the rule of two frictions did not come to mind, reread section 2. If you trust an equal success rate, reread section 3.
            For the error bars of a success rate, see [Success rates and their error bars](../learning/04_success_rate_intervals.py).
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
