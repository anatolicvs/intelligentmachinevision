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
def gravity():
    """g in m/s^2, as in the MuJoCo scenes (plugins/export.py, function build_mjcf)."""
    return 9.81


@app.function
def friction_ceiling(mu, squeeze):
    """The most friction that all finger contacts together can give: mu times the sum of normal forces."""
    return mu * squeeze


@app.function
def lifts(mu, squeeze, mass, accel=0.0):
    """True if friction can carry the tin while the hand speeds up upward with accel: mu sum N >= m (g + a)."""
    return friction_ceiling(mu, squeeze) >= mass * (gravity() + accel)


@app.function
def threshold_mu(mass, squeeze):
    """The smallest friction number that lifts: mu* = m g / sum N."""
    return mass * gravity() / squeeze


@app.function
def needed_squeeze(mass, accel, mu):
    """The squeeze that holds the tin while the hand speeds up upward with accel: m (g + a) / mu."""
    return max(0.0, mass * (gravity() + accel) / mu)


@app.function
def max_accel(mu, squeeze, mass):
    """The largest upward hand acceleration before the tin slips: mu sum N / m - g."""
    return mu * squeeze / mass - gravity()


@app.function
def contact_friction(mu1, priority1, mu2, priority2):
    """Friction of a MuJoCo contact (MuJoCo doc/modeling.rst at commit 3ed81f8, lines 436 to 444): higher priority wins, else the larger value."""
    if priority1 != priority2:
        return mu1 if priority1 > priority2 else mu2
    return max(mu1, mu2)


@app.function
def stick_slip_first_slip(mu, squeeze, mass, jerk=50.0, dt=1e-4, steps=200_000):
    """Time-step a tin in a hand whose upward acceleration grows as jerk x t. Return the acceleration at the first slip."""
    for i in range(steps):
        a_hand = jerk * i * dt
        need = mass * (gravity() + a_hand)      # friction that keeps the tin with the hand (T2)
        if need > mu * squeeze:                # the ceiling (T1) is too low: the tin slips
            return a_hand
    return None


@app.function
def measured():
    """Measured numbers of the benchmark. Each comment names the results file and the key."""
    return {
        "mass_kg": 0.25,                 # results/tidybot_grip_bench.json rows[*].mass_kg
        "weight_N": 2.4525,              # results/tidybot_grip_bench.json rows[*].weight_N
        # results/g1_expert_tabletop_r2s.json friction_ablation[mu]: (successes, episodes, close_force_N_mean)
        "ablation": {0.01: (0, 20, 88.32), 0.02: (0, 20, 87.78), 0.05: (20, 20, 89.05),
                     0.3: (20, 20, 125.48), 1.0: (20, 20, 91.37)},
        "hand_mu": 1.0,                  # results/g1_expert_tabletop_r2s.json contacts.hand_friction
        "g1_squeeze_N": 91.59,           # results/g1_expert_tabletop_r2s.json heldout_seeds.close_force_N_mean
        "g1_carry_min_N": 37.99,         # results/g1_expert_tabletop_r2s.json heldout_seeds.carry_force_min_N
        "g1_slip_max_mm": 4.70,          # results/g1_expert_tabletop_r2s.json heldout_seeds.slip_mm_max
        "g1_heldout": (200, 200),        # results/g1_expert_tabletop_r2s.json heldout_seeds.successes, episodes
        "g1_held_N": 76.4525,            # results/g1_expert_tabletop_r2s.json grip_bench.held_total_N_min
        "g1_safety": 31.1733,            # results/g1_expert_tabletop_r2s.json grip_bench.safety_factor_min
        "g1_creep_mm_s": 0.224,          # results/g1_expert_tabletop_r2s.json grip_bench.creep_mm_per_s_max
        "tb_held_N": 65.4525,            # results/tidybot_grip_bench.json held_total_N_min
        "tb_safety": 26.6881,            # results/tidybot_grip_bench.json safety_factor_min
        "tb_creep_mm_s": 0.208,          # results/tidybot_grip_bench.json creep_mm_per_s_max
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("When can a hand lift a tin by friction alone?",
         "When mu times the sum of the normal forces is at least the weight: mu sum N >= m g."),
        ("Which friction number does a G1 hand contact use, and why?",
         "The hand friction: robot geoms have priority 1 (robots/g1.py), and the higher priority sets the friction."),
        ("What did the friction test of the G1 show?",
         "mu 0.01 and 0.02 never lifted the tin (0 of 20); 0.05, 0.3 and 1 lifted it 20 of 20. mu* is about 0.028."),
        ("What is the safety factor of a grasp?",
         "The load the hand holds before a 3 mm slip, divided by the weight: 31.17 for the G1, 26.69 for the TidyBot."),
        ("How much squeeze does a tin need while the hand speeds up upward with a?",
         "m (g + a) / mu. At a = g it is twice the squeeze at rest."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Friction has a ceiling",
         r"A contact pressed with the force $N$ gives at most $\mu N$ of friction."),
        ("T2", "Force is mass times acceleration",
         "The net force on a body equals its mass times its acceleration."),
        ("T3", "Higher priority sets friction",
         "When two MuJoCo geoms touch, the geom with higher priority sets the friction. At equal priority, the larger value wins."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("L", "Lift needs mu times squeeze", ["T1", "T2"]),
        ("A", "Friction test finds the threshold", ["L", "T3"]),
        ("S", "Safety factor of the hand", ["L"]),
        ("H", "Holding while the hand speeds", ["T2", "S"]),
        ("G", "A grasp that holds by friction", ["A", "S", "H"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A tin weighs 2.45 N. It rests in a still hand. How much upward force do all fingers give together?",
         "2.45 N", ["0 N", "4.9 N", "1.23 N"],
         "The tin does not accelerate, so the net force is zero (T2). The fingers carry the whole weight. "
         "1.23 N is the share of one of two fingers, not the total. "
         "If this was new, read [physics: mass, inertia, settle](08_physics_mass_settle.py), section 3."),
        ("footing", "The friction number is 0.5 and the press is 10 N. What is the most friction?",
         "5 N", ["10 N", "20 N", "0.5 N"],
         "mu N = 0.5 x 10 = 5 N (T1). 20 N divides instead of multiplying. "
         "The cone behind this rule is in [MuJoCo soft contact](40_mujoco_soft_contact.py), section 2."),
        (1, "The squeeze is 88 N and the tin weighs 2.45 N. Which friction number is the smallest that lifts?",
         "About 0.028", ["About 0.28", "About 2.8", "About 0.0028"],
         "mu* = m g / sum N = 2.45 / 88 = 0.028. The friction test agrees: 0.02 failed, 0.05 lifted."),
        (1, "Hand friction 0.3, tin friction 0.6. The hand geoms have the higher priority. Which friction acts?",
         "0.3", ["0.6", "0.45", "0.9"],
         "The higher priority sets the friction (T3). 0.6 would hold only at equal priority, where the larger value wins."),
        (2, "The G1 hand held 76.45 N before a slip. An object weighs 3 times as much as the tin. Its safety factor?",
         "About 10", ["About 31", "About 93", "About 3"],
         "76.45 / (3 x 2.45) = 10.4. The factor falls with the weight: 31 is the factor of the tin itself."),
        (3, "The hand speeds up upward at a = g. How much squeeze does the tin need now?",
         "Twice the squeeze at rest", ["The squeeze at rest", "Half the squeeze at rest", "Four times the squeeze at rest"],
         "Friction must give m (g + a) = 2 m g (T2), so the squeeze doubles at the same mu."),
        (3, "The hand falls freely: a = -g. How much friction must the pads give?",
         "None", ["The full weight", "Twice the weight", "Half the weight"],
         "m (g + a) = m (g - g) = 0. Tin and hand fall together, so friction has nothing to carry."),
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
def test_ablation_outcomes_follow_the_lift_rule():
    # Each measured friction test (20 episodes) lifted all tins or none; the rule with the measured squeeze agrees.
    v = measured()
    for mu, (wins, n, squeeze) in v["ablation"].items():
        assert lifts(mu, squeeze, v["mass_kg"]) == (wins == n)
    mu_star = threshold_mu(v["mass_kg"], v["ablation"][0.02][2])
    assert 0.02 < mu_star < 0.05


@app.function
def test_safety_factors_match_held_load_over_weight():
    v = measured()
    assert abs(v["g1_held_N"] / v["weight_N"] - v["g1_safety"]) < 1e-3
    assert abs(v["tb_held_N"] / v["weight_N"] - v["tb_safety"]) < 1e-3
    assert abs(v["mass_kg"] * gravity() - v["weight_N"]) < 1e-12
    # The bench load stays under the Coulomb ceiling of the G1 hand: mu 1 times the held-out squeeze.
    assert v["g1_held_N"] <= friction_ceiling(v["hand_mu"], v["g1_squeeze_N"])


@app.function
def test_first_slip_by_time_stepping():
    # A hand speeds up with a growing acceleration; the first slip comes at mu sum N / m - g (within one step).
    for mu, squeeze, mass in ((1.0, 37.99, 0.25), (0.05, 89.05, 0.25), (0.6, 20.0, 1.0)):
        a_slip = stick_slip_first_slip(mu, squeeze, mass)
        assert a_slip is not None and abs(a_slip - max_accel(mu, squeeze, mass)) <= 50.0 * 1e-4 + 1e-9


@app.function
def test_needed_squeeze_slope_by_finite_difference():
    # d(needed squeeze)/da = m / mu: each m/s^2 of upward acceleration costs m/mu newtons of squeeze.
    for mass, mu in ((0.25, 1.0), (1.0, 0.5)):
        h = 1e-3
        slope = (needed_squeeze(mass, 2.0 + h, mu) - needed_squeeze(mass, 2.0 - h, mu)) / (2 * h)
        assert abs(slope - mass / mu) < 1e-9


@app.function
def test_two_pads_add_their_ceilings():
    # Each pad i gives a tangential force inside a disk of radius mu N_i (T1). The most upward force of the sum is
    # mu (N_1 + N_2). 50,000 seeded directions per pad: the best sample lies within 0.1 % of the bound.
    rng = np.random.default_rng(9)
    mu, n1, n2 = 0.8, 30.0, 50.0
    a1 = rng.uniform(0.0, 2.0 * math.pi, 50_000)
    a2 = rng.uniform(0.0, 2.0 * math.pi, 50_000)
    up = mu * n1 * np.sin(a1) + mu * n2 * np.sin(a2)
    assert up.max() <= friction_ceiling(mu, n1 + n2) + 1e-9
    assert up.max() >= 0.999 * friction_ceiling(mu, n1 + n2)


@app.function
def test_quiz_answers():
    v = measured()
    assert abs(v["weight_N"] - 2.4525) < 1e-12 and abs(0.5 * 10.0 - 5.0) < 1e-12
    assert round(threshold_mu(v["mass_kg"], 88.0), 3) == 0.028
    assert contact_friction(0.3, 1, 0.6, 0) == 0.3 and contact_friction(0.3, 0, 0.6, 0) == 0.6
    assert round(v["g1_held_N"] / (3 * v["weight_N"])) == 10
    assert abs(needed_squeeze(0.25, gravity(), 1.0) / needed_squeeze(0.25, 0.0, 1.0) - 2.0) < 1e-12
    assert needed_squeeze(0.25, -gravity(), 1.0) == 0.0
    # Teach back: ceiling 0.5 x 20 = 10 N, need 1 x (9.81 + 2) = 11.81 N, squeeze 23.6 N.
    assert friction_ceiling(0.5, 20.0) == 10.0 and not lifts(0.5, 20.0, 1.0, 2.0)
    assert abs(needed_squeeze(1.0, 2.0, 0.5) - 23.62) < 1e-9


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # A grasp by friction alone: the lift rule, the friction test and the safety factor

    **Analogy.** Hold a book between your flat hands. Press, and the book stays up.
    Press less, and it slides down. With soapy hands it slips much sooner.

    Our robots lift a tea tin in the same way. They use no glue and no hooks.
    Only the squeeze of the fingers and the friction of the pads hold the tin.
    This notebook asks three questions. When does the tin lift? How much more could the hand hold? What changes when the hand moves fast?

    | Where this idea lives in the repository | File |
    |---|---|
    | Hand friction and condim, `HAND_FRICTION` and `HAND_CONDIM`; priority and friction of the robot geoms, function `compose` | [`real2sim2real/robots/g1.py`](../../real2sim2real/robots/g1.py) |
    | Sum of the normal forces of the hand, method `hand_force` | [`real2sim2real/robots/g1.py`](../../real2sim2real/robots/g1.py) |
    | G1 grip bench and friction test, functions `_bench`, `grip_bench` and `friction_ablation` | [`real2sim2real/experiments/g1_manip.py`](../../real2sim2real/experiments/g1_manip.py) |
    | TidyBot grip bench, function `bench` | [`real2sim2real/experiments/grip_bench.py`](../../real2sim2real/experiments/grip_bench.py) |
    | Measured numbers | [`real2sim2real/results/g1_expert_tabletop_r2s.json`](../../real2sim2real/results/g1_expert_tabletop_r2s.json), [`real2sim2real/results/tidybot_grip_bench.json`](../../real2sim2real/results/tidybot_grip_bench.json) |

    | Notebooks that go deeper | Topic |
    |---|---|
    | [Physics: mass from density, inertia, and the settle test](08_physics_mass_settle.py) | where the mass of the tin comes from |
    | [MuJoCo soft contact](40_mujoco_soft_contact.py) | the friction cone, soft contacts and creep |
    | [The no-shortcut audit](10_no_shortcut_audit.py) | why nothing but friction may hold the tin |
    | [Holding by friction](54_friction_hold.py) | two fingers, the friction cone, remove and hold |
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
    ## 1. The lift rule and the friction test

    Each finger presses on the tin. A press is a normal force $N$.
    Each press allows some friction, at most $\mu N$ (T1). The friction number $\mu$ belongs to the pads.
    Add all presses: that sum is the squeeze $\sum N$.
    Before the lift the tin is still. So friction must carry its whole weight $m g$ (T2).

    **Analogy.** A heavy book needs a harder press. Soapy hands need a much harder press.

    The picture shows five friction numbers that we tested on the G1 hand.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, lift_widget):
    _v = lift_widget.values
    _m = measured()
    _points = [{"mu": mu, "ceiling": friction_ceiling(mu, sq), "result": "lifted 20 of 20" if w == n else "lifted 0 of 20"}
               for mu, (w, n, sq) in _m["ablation"].items()]
    _mus = np.geomspace(0.005, 2.0, 120)
    _line = [{"mu": float(u), "ceiling": friction_ceiling(u, _v["n"])} for u in _mus]
    ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["lifted 20 of 20", "lifted 0 of 20"], range: ["#147a68", "#b45b1b"] },
            x: { type: "log", label: "friction number mu", tickFormat: "~g" },
            y: { type: "log", label: "friction ceiling mu x squeeze (N)", grid: true, tickFormat: "~g" },
            marks: [
                Plot.ruleY([weight], { stroke: "#222222", strokeWidth: 1.5 }),
                Plot.text([{ mu: 0.006, ceiling: weight }], { x: "mu", y: "ceiling", text: () => "weight m g", dy: -8, textAnchor: "start" }),
                Plot.line(line, { x: "mu", y: "ceiling", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(points, { x: "mu", y: "ceiling", fill: "result", r: 6 }),
                Plot.dot([now], { x: "mu", y: "ceiling", stroke: "#246bce", strokeWidth: 2, r: 8 }),
            ],
        })
        """,
        variables={"points": _points, "line": _line, "weight": _v["m"] * gravity(),
                   "now": {"mu": _v["mu"], "ceiling": friction_ceiling(_v["mu"], _v["n"])}},
        width=620,
        height=300,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Dots: the measured tests, each at its measured squeeze. Black line: the weight of the tin.
    Blue line and ring: your numbers below. A dot above the black line can lift.

    The rule as a recipe:

    1. Add the normal forces of all finger contacts. That is the squeeze.
    2. Multiply the squeeze by the friction number.
    3. Compare the result with the weight.
    4. At least the weight: the tin can rise. Less: it stays on the table.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    lift_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\mu \cdot \textstyle\sum N &= \note{mu}{\tangle{mu}} \cdot \note{n}{\tangle{n}}\ \text{N} \\[4pt]"
                r"m\,g &= \note{m}{\tangle{m}} \cdot 9.81\ \text{N}"
                r"\end{aligned}"
            ),
            parameters={
                "mu": {"value": 0.05, "min_value": 0.005, "max_value": 1.5, "step": 0.005, "digits": 3, "color": MODEL},
                "n": {"value": 88.0, "min_value": 1.0, "max_value": 150.0, "step": 1.0, "digits": 0, "color": STATE},
                "m": {"value": 0.25, "min_value": 0.05, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={"mu": "friction number of the pads", "n": "squeeze: sum of all presses", "m": "mass of the tin, kg"},
            theme="light",
        )
    )
    return (lift_widget,)


@app.cell(hide_code=True)
def _(lift_widget, mo):
    _v = lift_widget.values
    ceiling = friction_ceiling(_v["mu"], _v["n"])
    _w = _v["m"] * gravity()
    _ok = lifts(_v["mu"], _v["n"], _v["m"])
    mo.vstack(
        [
            lift_widget,
            mo.md(
                rf"""
                Ceiling: {_v["mu"]:.3f} x {_v["n"]:.0f} = **{ceiling:.2f} N**. Weight: **{_w:.2f} N**.
                The tin {"can rise" if _ok else "stays on the table"}.
                The smallest friction number that lifts is $\mu^* = m g / \sum N = {threshold_mu(_v["m"], _v["n"]):.4f}$.
                """
            ),
        ],
        gap=0.6,
    )
    return (ceiling,)


@app.cell(hide_code=True)
def _(ceiling, lift_widget, mo):
    _v, _m = lift_widget.values, measured()
    _a = _m["ablation"]
    mo.md(rf"""
    How our code does it. `hand_force` adds the normal forces of all hand contacts (g1.py).
    Every robot collision geom except the feet gets priority 1 (function `compose`). The hand geoms get the hand friction.
    So the hand friction sets every hand contact (T3).
    The friction test builds the robot five times (g1_manip.py, function `friction_ablation`). Each build has another hand friction.
    It runs 20 episodes for each value.

    Our measured numbers: friction 0.01 and 0.02 lifted the tin in {_a[0.01][0]} and {_a[0.02][0]} of 20 episodes.
    Friction 0.05, 0.3 and 1 lifted it in {_a[0.05][0]}, {_a[0.3][0]} and {_a[1.0][0]} of 20.
    The squeeze stayed near {_a[0.02][2]:.0f} N, so the threshold is {threshold_mu(_m["mass_kg"], _a[0.02][2]):.3f}.
    It lies between the last failure and the first success.

    **Do.** Predict first, then drag to check:

    1. Set $\mu$ = 0.02 with a squeeze of 88 N. Does the tin rise?
    2. Double the mass. Which friction number do you need now?
    3. Halve the squeeze. How does $\mu^*$ change?

    **Observe.** Your ceiling is {ceiling:.2f} N against a weight of {_v["m"] * gravity():.2f} N.
    The ring moves along the blue line when you drag $\mu$. The squeeze moves the whole line.

    **Gap check.** The rule uses one fixed $\mu$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_lift = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_lift])
    return (check_lift,)


@app.cell(hide_code=True)
def _(check_lift, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_lift.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. How much more could the hand hold?

    The tin lifts. Is that grasp barely enough, or strong?
    A bench test answers this. It pulls the held tin down, harder and harder, until it slips.
    The pull plus the weight is the held load. The held load over the weight is the safety factor.

    **Analogy.** A shopkeeper hangs bags on your hand, one by one. One more bag, and the handle slides.

    The picture shows the safety factor of both robots for objects of other masses.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, safety_widget):
    _v = safety_widget.values
    _m = measured()
    _masses = np.geomspace(0.05, 20.0, 120)
    _rows = []
    for _robot, _held in (("G1", _m["g1_held_N"]), ("TidyBot", _m["tb_held_N"])):
        _rows += [{"m": float(x), "s": _held / (x * gravity()), "robot": _robot} for x in _masses]
    _now = [{"m": _v["m"], "s": _m["g1_held_N"] / (_v["m"] * gravity()), "robot": "G1"},
            {"m": _v["m"], "s": _m["tb_held_N"] / (_v["m"] * gravity()), "robot": "TidyBot"}]
    ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["G1", "TidyBot"], range: ["#246bce", "#a23b78"] },
            x: { type: "log", label: "object mass (kg)", tickFormat: "~g" },
            y: { type: "log", label: "safety factor", grid: true, tickFormat: "~g" },
            marks: [
                Plot.ruleY([target], { stroke: "#222222", strokeDasharray: "4,4" }),
                Plot.ruleX([tin], { stroke: "#888888" }),
                Plot.line(rows, { x: "m", y: "s", stroke: "robot", strokeWidth: 2 }),
                Plot.dot(now, { x: "m", y: "s", fill: "robot", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": _now, "target": _v["s"], "tin": _m["mass_kg"]},
        width=620,
        height=300,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Lines: held load over weight, for each robot. Gray line: the tea tin. Dashed: your wanted factor.

    The bench as a recipe:

    1. Lift the tin and hold it still for 2 s.
    2. Pull it down with 1 N more at each step.
    3. Stop when the tin slips 3 mm in the hand.
    4. Held load = last pull before the slip + weight.
    5. Safety factor = held load / weight.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    safety_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{factor} &= \frac{F_\text{held}}{\note{m}{\tangle{m}} \cdot 9.81} \\[4pt]"
                r"\text{wanted factor} &= \note{s}{\tangle{s}}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 0.25, "min_value": 0.05, "max_value": 20.0, "step": 0.05, "digits": 2, "color": MODEL},
                "s": {"value": 2.0, "min_value": 1.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": MODEL},
            },
            notes={"m": "object mass in kg", "s": "safety factor you want"},
            theme="light",
        )
    )
    return (safety_widget,)


@app.cell(hide_code=True)
def _(mo, safety_widget):
    _v, _m = safety_widget.values, measured()
    g1_factor = _m["g1_held_N"] / (_v["m"] * gravity())
    _tb = _m["tb_held_N"] / (_v["m"] * gravity())
    mo.vstack(
        [
            safety_widget,
            mo.md(
                rf"""
                At {_v["m"]:.2f} kg: G1 factor **{g1_factor:.1f}**, TidyBot factor **{_tb:.1f}**.
                For a factor of {_v["s"]:.1f}, the G1 hand carries up to {_m["g1_held_N"] / (_v["s"] * gravity()):.2f} kg.
                The TidyBot gripper carries up to {_m["tb_held_N"] / (_v["s"] * gravity()):.2f} kg.
                """
            ),
        ],
        gap=0.6,
    )
    return (g1_factor,)


@app.cell(hide_code=True)
def _(g1_factor, mo):
    _m = measured()
    mo.md(rf"""
    How our code does it. The G1 bench is `_bench` in g1_manip.py. The TidyBot bench is `bench` in grip_bench.py.
    The pull is an outside force on the tin, so the bench runs outside any episode. It never enters a demonstration.

    Our measured numbers, from the weakest of 10 seeds. The G1 hand held {_m["g1_held_N"]:.2f} N: factor {_m["g1_safety"]:.2f}.
    The TidyBot gripper held {_m["tb_held_N"]:.2f} N: factor {_m["tb_safety"]:.2f}.
    The G1 hand has friction {_m["hand_mu"]:.0f} and a squeeze near {_m["g1_squeeze_N"]:.0f} N.
    So its friction ceiling is about {friction_ceiling(_m["hand_mu"], _m["g1_squeeze_N"]):.0f} N, above the held load.
    In the 2 s still hold, the tin crept at most {_m["g1_creep_mm_s"]} mm/s in the G1 hand.
    In the TidyBot gripper it crept at most {_m["tb_creep_mm_s"]} mm/s.

    **Do.** Predict first, then drag to check:

    1. Make the object 3 times heavier than the tin. What is the G1 factor?
    2. Which mass brings the TidyBot factor down to 2?

    **Observe.** At your mass the G1 factor is {g1_factor:.1f}. The factor falls as one over the mass.

    **Gap check.** The bench pulls straight down. A walk also shakes and turns the tin.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_safety = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_safety])
    return (check_safety,)


@app.cell(hide_code=True)
def _(check_safety, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_safety.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Holding while the hand speeds up

    The robot does not hold still. It lifts the tin, pulls it off the table and carries it.
    When the hand speeds up upward, the tin must speed up too. That needs a force $m a$ (T2).
    Gravity still pulls $m g$. So friction must now give $m\,(g + a)$.

    **Analogy.** A lift starts to go up. For a moment your shopping bag feels heavier.

    The picture shows the squeeze that the tin needs for each hand acceleration.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, move_widget):
    _v = move_widget.values
    _m = measured()
    _acc = np.linspace(-gravity(), 40.0, 121)
    _rows = [{"a": float(x), "n": needed_squeeze(_m["mass_kg"], x, _v["mu"])} for x in _acc]
    ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "upward hand acceleration a (m/s^2)" },
            y: { label: "needed squeeze (N)", grid: true, zero: true },
            marks: [
                Plot.ruleY([squeeze], { stroke: "#246bce", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "a", y: "n", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot([now], { x: "a", y: "n", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "squeeze": _v["n"],
                   "now": {"a": _v["a"], "n": needed_squeeze(_m["mass_kg"], _v["a"], _v["mu"])}},
        width=620,
        height=300,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Purple line: the squeeze the tea tin needs. Dashed blue: the squeeze of your hand. Dot: your acceleration.
    Where the purple line crosses the dashed line, the tin starts to slip.

    The rule as a recipe:

    1. Take the weight, $m g$.
    2. Add the force that speeds the tin up, $m a$.
    3. Divide the sum by the friction number.
    4. The squeeze must reach that value, or the tin slips down in the hand.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    move_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\mu \cdot \textstyle\sum N &\ge m\,(g + a) \\[4pt]"
                r"\mu = \note{mu}{\tangle{mu}},\ \textstyle\sum N &= \note{n}{\tangle{n}}\ \text{N},\ a = \note{a}{\tangle{a}}"
                r"\end{aligned}"
            ),
            parameters={
                "mu": {"value": 0.05, "min_value": 0.02, "max_value": 1.5, "step": 0.01, "digits": 2, "color": MODEL},
                "n": {"value": 88.0, "min_value": 5.0, "max_value": 150.0, "step": 1.0, "digits": 0, "color": STATE},
                "a": {"value": 2.0, "min_value": -9.8, "max_value": 40.0, "step": 0.2, "digits": 1, "color": STATE},
            },
            notes={"mu": "friction number of the pads", "n": "squeeze of the hand", "a": "upward hand acceleration, m/s2"},
            theme="light",
        )
    )
    return (move_widget,)


@app.cell(hide_code=True)
def _(mo, move_widget):
    _v, _m = move_widget.values, measured()
    need = needed_squeeze(_m["mass_kg"], _v["a"], _v["mu"])
    a_top = max_accel(_v["mu"], _v["n"], _m["mass_kg"])
    mo.vstack(
        [
            move_widget,
            mo.md(
                rf"""
                The tea tin needs **{need:.1f} N** of squeeze at $a$ = {_v["a"]:.1f} m/s2. Your hand gives {_v["n"]:.0f} N:
                the tin {"stays in the hand" if _v["n"] >= need else "slips"}.
                This hand can speed up by at most **{a_top:.1f} m/s2** before the tin slips.
                """
            ),
        ],
        gap=0.6,
    )
    return (a_top,)


@app.cell(hide_code=True)
def _(a_top, mo):
    _m = measured()
    _carry = max_accel(_m["hand_mu"], _m["g1_carry_min_N"], _m["mass_kg"])
    mo.md(rf"""
    How our code does it. The G1 expert carries the tin around the table.
    At each step it logs the squeeze and the slip (g1.py, method `Expert.run`).
    Our measured numbers, from {_m["g1_heldout"][1]} held-out episodes: the squeeze never fell below {_m["g1_carry_min_N"]:.2f} N.
    The tin slipped at most {_m["g1_slip_max_mm"]:.2f} mm in the hand, and {_m["g1_heldout"][0]} of {_m["g1_heldout"][1]} episodes succeeded.
    With friction {_m["hand_mu"]:.0f}, that weakest squeeze still allows {_carry:.0f} m/s2 upward.

    **Do.** Predict first, then drag to check:

    1. Drag $a$ to 9.8. How much more squeeze does the tin need than at rest?
    2. Drag $a$ to -9.8. What does friction have to carry?
    3. Set $\mu$ = 0.05 and find the largest $a$ before the slip.

    **Observe.** Your hand allows {a_top:.1f} m/s2. The needed squeeze grows in a straight line with $a$.

    **Gap check.** Sideways moves and turns also load the pads. The cone in [notebook 40](40_mujoco_soft_contact.py) limits their sum.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_move = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_move])
    return (check_move,)


@app.cell(hide_code=True)
def _(check_move, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_move.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the lift rule": mo.md(r"""
            Why add the presses? Each contact $i$ gives at most $\mu N_i$ of friction (T1).
            The friction forces of all contacts add like any forces. Their upward sum is at most $\mu \sum N_i$.
            Why compare with the weight? Just before the lift the tin does not accelerate.
            So the net force is zero (T2), and friction must carry $m g$.
            The tin can rise when $\mu \sum N \ge m g$. `test_two_pads_add_their_ceilings` checks the sum of two pads.
            """),
            "Derivation: holding while the hand speeds up": mo.md(r"""
            Why $g + a$? The tin moves with the hand, so it has the hand's acceleration $a$.
            Newton (T2): friction minus weight equals $m a$. So friction must be $m\,(g + a)$.
            The ceiling (T1) gives $\mu \sum N \ge m\,(g + a)$, or $a \le \mu \sum N / m - g$.
            `test_first_slip_by_time_stepping` speeds up a hand step by step and finds the same slip point.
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

            **Teach back.** A gripper has pads with $\mu$ = 0.5 and squeezes 20 N.
            It must lift a 1 kg box and speed it up at 2 m/s2. Does it hold? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The ceiling is 0.5 x 20 = 10 N. The box needs 1 x (9.81 + 2) = 11.81 N. The box slips.
            The gripper needs 11.81 / 0.5 = 23.6 N of squeeze, or a slower start.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 3 and the two derivations.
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
