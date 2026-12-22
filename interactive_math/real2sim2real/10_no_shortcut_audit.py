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
def friction_cap():
    """MAX_SLIDE_FRICTION of core/audit.py, line 24."""
    return 2.0


@app.function
def share_that_holds(mu, n_lo, n_hi, weight):
    """Share of toy grasp tries that hold: P(mu N >= weight) with the squeeze N spread evenly in log on [n_lo, n_hi]."""
    need = weight / mu
    frac = (math.log(n_hi) - math.log(need)) / (math.log(n_hi) - math.log(n_lo))
    return min(1.0, max(0.0, frac))


@app.function
def min_squeeze(mu, weight):
    """The smallest squeeze that holds the tin: weight / mu."""
    return weight / mu


@app.function
def miss_probability(k, writes):
    """Chance that a guard which checks only before every k-th step misses all of `writes` random writes."""
    return (1.0 - 1.0 / k) ** writes


@app.function
def toy_guard_run(k, write_step, n_steps, jump=0.001, dt=0.01):
    """A toy object x, v under semi-implicit Euler; a write adds `jump` to x before step `write_step`.

    The guard copies (x, v) after each step and compares before step i when i % k == 0, as GuardedSim does
    with k = 1 (core/audit.py, lines 109 to 123). Returns True if the guard catches the write.
    """
    x, v = 0.0, 0.5
    copy = (x, v)
    for i in range(n_steps):
        if i == write_step:
            x += jump                              # a state write outside the step
        if i % k == 0 and (x, v) != copy:
            return True
        v += dt * (-2.0 * v)                       # a force from the model: damping
        x += dt * v
        copy = (x, v)
    return False


@app.function
def toy_audit(mu, force):
    """Two rules of core/audit.py on a toy model: friction at most the cap (rule 5), no outside force (rule 4)."""
    found = []
    if mu > friction_cap():
        found.append(f"friction {mu:.2f} is above the cap {friction_cap():.0f}")
    if force != 0.0:
        found.append(f"outside force of {force:.1f} N on the object")
    return found


@app.function
def measured():
    """Measured numbers of the benchmark. Each comment names the results file and the key."""
    return {
        "weight_N": 2.4525,           # results/tidybot_grip_bench.json rows[*].weight_N
        "mass_kg": 0.25,              # results/tidybot_grip_bench.json rows[*].mass_kg
        "g1_hand_mu": 1.0,            # results/g1_expert_tabletop_r2s.json contacts.hand_friction
        "tb_pad_mu": (0.7, 0.6),      # results/tidybot_grip_bench.json pads.friction (outer, inner)
        "g1_recorded": (50, 50),      # results/g1_expert_tabletop_r2s.json recorded_seeds.successes, episodes
        "g1_heldout": (200, 200),     # results/g1_expert_tabletop_r2s.json heldout_seeds.successes, episodes
        "mu_002_lifted": (0, 20),     # results/g1_expert_tabletop_r2s.json friction_ablation["0.02"].successes, episodes
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is a shortcut in a grasp simulation?",
         "Any way to move the object that a real hand cannot use: a weld, a mocap body, a state write, an outside force, glue friction."),
        ("Why does glue friction inflate the success rate?",
         "With mu = 200 a touch of 0.02 N gives 4 N of friction, more than the tin's 2.45 N. Success then counts touches."),
        ("How does GuardedSim find a state write?",
         "It copies the object state after each step and compares before the next. A step changes the state only by forces."),
        ("Why must the guard check before every step?",
         "A step starts from the written state, and the copy after it holds the jump. A skipped check misses the write for good."),
        ("Which friction values does the audit refuse?",
         "Any geom or contact pair with sliding friction above 2 (core/audit.py, line 24). Real pads are about 1."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Motion changes only by force",
         "A body keeps its velocity unless a net force acts on it."),
        ("T2", "A step turns forces into motion",
         "One MuJoCo step turns the current state, the controls and the applied forces into the next state."),
        ("T3", "Hands only push and rub",
         "A hand moves an object only through contact: a push along the surface normal and friction along the surface."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Shortcut: a move no hand makes", ["T1", "T3"]),
        ("I", "Shortcuts inflate success", ["S"]),
        ("W", "Guard compares before each step", ["T2", "S"]),
        ("C", "Friction cap stops glue", ["T3", "I"]),
        ("G", "Success measures the grasp", ["I", "W", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A tin lies still on a table. Nothing touches it, and the table holds it. What does it do next?",
         "It stays where it is", ["It slides slowly", "It rises a little", "It turns in place"],
         "No net force acts, so its velocity stays zero (T1). "
         "If this was new, read [physics: mass, inertia, settle](08_physics_mass_settle.py), section 3."),
        ("footing", "Pad friction 1, squeeze 3 N, tin weight 2.45 N. What happens when the hand lifts?",
         "It holds", ["It slips", "It holds only with a weld", "It rises by itself"],
         "Friction can give 1 x 3 = 3 N, more than 2.45 N. "
         "If this was new, read [a grasp by friction alone](09_friction_grasp.py), section 1."),
        (1, "Pad friction 200, tin weight 2.45 N. Which squeeze is enough to hold the tin?",
         "About 0.012 N", ["About 2.45 N", "About 490 N", "About 1.2 N"],
         "2.45 / 200 = 0.012 N: a touch. 490 N multiplies instead of dividing."),
        (1, "Glue friction makes 98 % of the tries hold. What does this success rate measure?",
         "Touching the tin", ["Grasping the tin", "The friction of real pads", "The weight of the tin"],
         "Almost any touch holds with glue friction. The rate no longer tells a good grasp from a bad one."),
        (2, "A guard checks before every 4th step. One write comes at a random step. What is the chance of a miss?",
         "3 in 4", ["1 in 4", "0", "1 in 16"],
         "Only a write just before a checked step is caught: 1 in 4. The other 3 in 4 pass."),
        (2, "A write moves the tin 1 mm. Then a step runs without a check. What does the next check see?",
         "Nothing wrong", ["A 1 mm jump", "An outside force", "A weld"],
         "The step starts from the written state (T2), and the copy after it holds the jump. Later checks compare with that copy."),
        (3, "Which model does the audit refuse?",
         "Pad friction 5", ["Pad friction 1.5", "A squeeze of 100 N", "A tin of 1 kg"],
         "The cap is 2 on every geom and contact pair. Squeeze and mass are physics, not shortcuts."),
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
def test_share_matches_monte_carlo():
    # 200,000 seeded squeezes, even in log. The standard error of a share is at most 0.0012;
    # a tolerance of 0.01 is over 8 standard errors: a correct formula fails with p < 1e-15.
    rng = np.random.default_rng(3)
    squeeze = np.exp(rng.uniform(math.log(0.01), math.log(100.0), 200_000))
    for mu in (0.3, 1.0, 20.0, 200.0):
        sampled = float(np.mean(mu * squeeze >= 2.4525))
        assert abs(sampled - share_that_holds(mu, 0.01, 100.0, 2.4525)) < 0.01


@app.function
def test_share_gain_is_a_log_ratio():
    # The share gained from mu1 to mu2 is the mass of the log-even density between the two needed squeezes.
    lo, hi, w, mu1, mu2 = 0.01, 100.0, 2.4525, 1.0, 50.0
    x = np.linspace(w / mu2, w / mu1, 400_001)
    grid = np.trapezoid(1.0 / (x * math.log(hi / lo)), x)
    gain = share_that_holds(mu2, lo, hi, w) - share_that_holds(mu1, lo, hi, w)
    assert abs(grid - gain) < 1e-8 and abs(gain - math.log(mu2 / mu1) / math.log(hi / lo)) < 1e-12


@app.function
def test_toy_guard_misses_like_the_formula():
    # One write at a random step of 40 k steps. A guard that checks every k-th step misses it with chance 1 - 1/k.
    # 4,000 seeded runs: the standard error is at most 0.008; a tolerance of 0.05 fails a correct claim with p < 1e-9.
    rng = np.random.default_rng(12)
    for k in (1, 2, 4):
        steps = 40 * k
        caught = [toy_guard_run(k, int(rng.integers(steps)), steps) for _ in range(4000)]
        assert abs((1.0 - np.mean(caught)) - miss_probability(k, 1)) < 0.05
    assert all(toy_guard_run(1, j, 30) for j in range(30))          # checking every step catches every write


@app.function
def test_glue_touch_and_the_cap():
    w = measured()["weight_N"]
    assert 200.0 * 0.02 >= w and 1.0 * 0.02 < w                    # glue holds a 0.02 N touch, a real pad does not
    assert abs(min_squeeze(200.0, w) - 0.0122625) < 1e-12
    assert toy_audit(1.0, 0.0) == [] and len(toy_audit(200.0, 0.0)) == 1 and len(toy_audit(1.0, 5.0)) == 1


@app.function
def test_measured_numbers_agree():
    v = measured()
    assert abs(v["mass_kg"] * 9.81 - v["weight_N"]) < 1e-12
    assert v["g1_hand_mu"] <= friction_cap() and max(v["tb_pad_mu"]) <= friction_cap()
    assert v["g1_recorded"][0] == v["g1_recorded"][1] and v["g1_heldout"][0] == v["g1_heldout"][1]
    # The honest friction test: mu 0.02 with a squeeze near 88 N cannot carry the weight, and it lifted 0 of 20.
    assert 0.02 * 88.0 < v["weight_N"] and v["mu_002_lifted"][0] == 0


@app.function
def test_quiz_answers():
    w = measured()["weight_N"]
    assert abs(min_squeeze(200.0, w) - 0.012) < 0.0005
    assert share_that_holds(200.0, 0.01, 100.0, w) > 0.97
    assert abs(miss_probability(4, 1) - 0.75) < 1e-12
    assert toy_audit(5.0, 0.0) and not toy_audit(1.5, 0.0)
    assert 1.0 * 3.0 > w
    assert round(min_squeeze(150.0, w), 3) == 0.016                  # teach back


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

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The no-shortcut audit: what a shortcut is and how the guard finds it

    **Analogy.** A runner wins a race. Later you learn that the runner took a bus for one lap.
    The time looks great. It says nothing about running.

    A simulator can cheat in quiet ways too. One line of code can glue the tin to the hand.
    Another line can move the tin by itself. Then the robot "succeeds" without a real grasp.
    The audit of real2sim2real finds such shortcuts before a run and at every step of it.

    | Where this idea lives in the repository | File |
    |---|---|
    | The five rules, lines 1 to 15; the friction cap, line 24 | [`real2sim2real/core/audit.py`](../../real2sim2real/core/audit.py) |
    | The model check `audit_model`, lines 51 to 85 | [`real2sim2real/core/audit.py`](../../real2sim2real/core/audit.py) |
    | The step guard `GuardedSim`, lines 92 to 123 | [`real2sim2real/core/audit.py`](../../real2sim2real/core/audit.py) |
    | Tests that plant shortcuts, lines 53 to 85 | [`real2sim2real/tests/test_export_audit.py`](../../real2sim2real/tests/test_export_audit.py) |
    | Every G1 step goes through the guard, lines 21 to 22 | [`real2sim2real/robots/g1.py`](../../real2sim2real/robots/g1.py) |
    | Measured numbers | [`real2sim2real/results/g1_expert_tabletop_r2s.json`](../../real2sim2real/results/g1_expert_tabletop_r2s.json) |

    | Notebooks that go deeper | Topic |
    |---|---|
    | [A grasp by friction alone](09_friction_grasp.py) | the honest lift rule and the friction test |
    | [MuJoCo soft contact](40_mujoco_soft_contact.py) | what the solver does at a contact |
    | [From demonstrations to a policy](12_demos_to_policy.py) | why the demonstrations must be honest |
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
    _w = measured()["weight_N"]
    mo.md(rf"""
    ## 1. A shortcut inflates success

    A real hand moves the tin only by pushes and by friction (T3).
    Without a force, the tin keeps its motion (T1).
    A shortcut is any way to move the tin that a real hand cannot use. A weld is one. A jump written into the position is one.
    Friction so high that it acts as glue is one too.
    With friction 200, a touch of 0.02 N gives {200 * 0.02:.0f} N. The tin weighs only {_w:.2f} N.

    **Analogy.** Sticky tape on your fingers lets you lift anything you touch. It proves nothing about your grip.

    The picture counts how many grasp tries would hold, for each friction number.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, glue_widget):
    _v = glue_widget.values
    _w = measured()["weight_N"]
    _mus = np.geomspace(0.1, 1000.0, 161)
    _rows = [{"mu": float(u), "share": share_that_holds(u, _v["lo"], _v["hi"], _w)} for u in _mus]
    _marks = [{"mu": u, "share": share_that_holds(u, _v["lo"], _v["hi"], _w), "name": n}
              for u, n in ((1.0, "real pad"), (200.0, "glue"))]
    ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", label: "friction number mu", tickFormat: "~g" },
            y: { label: "share of tries that hold", domain: [0, 1], grid: true },
            marks: [
                Plot.line(rows, { x: "mu", y: "share", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot(marks, { x: "mu", y: "share", stroke: "#222222", r: 6 }),
                Plot.text(marks, { x: "mu", y: "share", text: "name", dy: -14 }),
                Plot.dot([now], { x: "mu", y: "share", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "marks": _marks,
                   "now": {"mu": _v["mu"], "share": share_that_holds(_v["mu"], _v["lo"], _v["hi"], _w)}},
        width=620,
        height=300,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Purple line: the share of tries that hold. Open dots: a real pad and glue. Blue dot: your friction number.

    The idea as a recipe:

    1. Picture many grasp tries. Each try squeezes with another force.
    2. A try holds when the friction number times its squeeze reaches the weight.
    3. Count the share of tries that hold.
    4. Raise the friction number. Weak touches start to count as grasps.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    glue_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{share} &= P\big(\note{mu}{\tangle{mu}} \cdot \textstyle\sum N \ge 2.45\ \text{N}\big) \\[4pt]"
                r"\textstyle\sum N &\in [\note{lo}{\tangle{lo}},\ \note{hi}{\tangle{hi}}]\ \text{N}"
                r"\end{aligned}"
            ),
            parameters={
                "mu": {"value": 1.0, "min_value": 0.1, "max_value": 500.0, "step": 0.1, "digits": 1, "color": MODEL},
                "lo": {"value": 0.01, "min_value": 0.001, "max_value": 1.0, "step": 0.001, "digits": 3, "color": DATA},
                "hi": {"value": 100.0, "min_value": 5.0, "max_value": 300.0, "step": 1.0, "digits": 0, "color": DATA},
            },
            notes={"mu": "friction number of the pads", "lo": "weakest squeeze of a try",
                   "hi": "strongest squeeze, spread even in log"},
            theme="light",
        )
    )
    return (glue_widget,)


@app.cell(hide_code=True)
def _(glue_widget, mo):
    _v = glue_widget.values
    _w = measured()["weight_N"]
    share = share_that_holds(_v["mu"], _v["lo"], _v["hi"], _w)
    mo.vstack(
        [
            glue_widget,
            mo.md(
                rf"""
                At friction {_v["mu"]:.1f}, **{100 * share:.0f} %** of the tries hold. A squeeze of {min_squeeze(_v["mu"], _w):.4f} N is enough.
                A real pad (friction 1) holds {100 * share_that_holds(1.0, _v["lo"], _v["hi"], _w):.0f} %.
                Glue (friction 200) holds {100 * share_that_holds(200.0, _v["lo"], _v["hi"], _w):.0f} %.
                """
            ),
        ],
        gap=0.6,
    )
    return (share,)


@app.cell(hide_code=True)
def _(mo, share):
    _m = measured()
    mo.md(rf"""
    How our code does it. The header of audit.py names the rules (lines 1 to 15).
    It also names a real case: OpenReal2Sim sets its finger pads to 200 (lines 11 to 12).

    Our measured number. With honest pads the G1 needs real friction.
    At friction 0.02 it lifted the tin in {_m["mu_002_lifted"][0]} of {_m["mu_002_lifted"][1]} episodes (notebook 09).

    **Do.** Predict first, then drag to check:

    1. Drag the friction number from 1 to 200. How much does the share grow?
    2. Raise the weakest squeeze to 1 N. Does glue still change much?

    **Observe.** Now {100 * share:.0f} % of the tries hold. The share grows with the log of the friction number.

    **Gap check.** The spread of squeezes here is a toy that you set. Real tries follow their own spread.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_glue = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_glue])
    return (check_glue,)


@app.cell(hide_code=True)
def _(check_glue, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_glue.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The guard compares before every step

    Some shortcuts happen while the robot runs. A line writes a new position into the tin.
    Another line pushes the tin with an outside force.
    One MuJoCo step changes the state only from the state, the controls and the forces (T2).
    So the guard keeps a copy of the tin's state after each step. Before the next step it compares.
    Any difference came from outside the step.

    **Analogy.** A museum guard takes a photo of a painting after each visitor. A changed photo means someone touched it.

    The picture shows what happens if a guard skips checks.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, guard_widget):
    _v = guard_widget.values
    _ks = np.arange(1, 21)
    _rows = [{"k": int(k), "p": miss_probability(int(k), _v["w"])} for k in _ks]
    ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "guard checks before every k-th step" },
            y: { label: "chance to miss every write", domain: [0, 1], grid: true },
            marks: [
                Plot.line(rows, { x: "k", y: "p", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(rows, { x: "k", y: "p", fill: "#a23b78", r: 3 }),
                Plot.dot([now], { x: "k", y: "p", fill: "#246bce", r: 7 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": {"k": _v["k"], "p": miss_probability(_v["k"], _v["w"])}},
        width=620,
        height=280,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Line: the chance that a guard misses all writes. Blue dot: your guard. At k = 1 the chance is zero.

    The guard as a recipe:

    1. After each step, copy the tin's position and speed.
    2. Before the next step, compare the tin with the copy.
    3. Check that no outside force sits on the tin.
    4. Check that no weld was switched on or off.
    5. Any difference: stop the run with an error.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    guard_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"P_\text{miss} = \Big(1 - \frac{1}{\note{k}{\tangle{k}}}\Big)^{\note{w}{\tangle{w}}}"
            ),
            parameters={
                "k": {"value": 4, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": MODEL},
                "w": {"value": 1, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"k": "check every k-th step", "w": "number of writes"},
            theme="light",
        )
    )
    return (guard_widget,)


@app.cell(hide_code=True)
def _(guard_widget, mo):
    _v = guard_widget.values
    p_miss = miss_probability(_v["k"], _v["w"])
    mo.vstack(
        [
            guard_widget,
            mo.md(
                rf"""
                A guard that checks every {_v["k"]:.0f}-th step misses all {_v["w"]:.0f} writes with chance **{p_miss:.3f}**.
                The chance to catch at least one is {1 - p_miss:.3f}.
                """
            ),
        ],
        gap=0.6,
    )
    return (p_miss,)


@app.cell(hide_code=True)
def _(mo, p_miss):
    _m = measured()
    mo.md(rf"""
    How our code does it. `GuardedSim` copies the object's position and speed after each step (audit.py, lines 109 to 111).
    Before each step it compares them, checks the outside forces, and checks the weld switches (lines 113 to 123).
    So it checks with k = 1. A test plants a 0.1 m jump and a 5 N push.
    The guard stops both (test_export_audit.py, lines 72 to 85).

    Our measured numbers. Every G1 step ran through the guard.
    The recorded episodes succeeded {_m["g1_recorded"][0]} of {_m["g1_recorded"][1]} times.
    The held-out episodes succeeded {_m["g1_heldout"][0]} of {_m["g1_heldout"][1]} times.

    **Do.** Predict first, then drag to check:

    1. Set k = 2 with one write. What is the chance of a miss?
    2. Keep k = 4 and raise the writes to 10. Does the guard still miss them all?

    **Observe.** Now the miss chance is {p_miss:.3f}. Many writes help a lazy guard. Only k = 1 catches every single write.

    **Gap check.** The guard watches the tin's state, outside forces and weld switches. The model check covers the rest.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_guard = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_guard])
    return (check_guard,)


@app.cell(hide_code=True)
def _(check_guard, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_guard.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    ## 3. The friction cap

    Glue friction writes no state, so the step check cannot see it.
    The model check reads it before the run. `GuardedSim` runs that check when it starts (audit.py, lines 98 to 100).
    Real pads have friction near 1: rubber on dry wood or metal (audit.py, line 24).
    The audit refuses any friction above {friction_cap():.0f}. That leaves a margin, and it stops glue.

    **Analogy.** A referee checks the gloves before a match. A good grip is fine. Glue is not.

    The picture shows the squeeze that holds the tin, for each friction number.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, cap_widget):
    _v = cap_widget.values
    _w = measured()["weight_N"]
    _mus = np.geomspace(0.1, 500.0, 161)
    _rows = [{"mu": float(u), "n": min_squeeze(u, _w)} for u in _mus]
    ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", label: "friction number mu", tickFormat: "~g" },
            y: { type: "log", label: "squeeze that holds the tin (N)", grid: true, tickFormat: "~g" },
            marks: [
                Plot.rect([{ x1: cap, x2: 500 }], { x1: "x1", x2: "x2", fill: "#b45b1b", fillOpacity: 0.12 }),
                Plot.text([{ mu: 30, n: 10 }], { x: "mu", y: "n", text: () => "refused by the audit" }),
                Plot.line(rows, { x: "mu", y: "n", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot([now], { x: "mu", y: "n", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "cap": friction_cap(), "now": {"mu": _v["mu"], "n": min_squeeze(_v["mu"], _w)}},
        width=620,
        height=280,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Purple line: the squeeze that holds the tin. Orange band: friction the audit refuses. Blue dot: your pads.

    The model check as a recipe:

    1. Read the friction of every geom and every contact pair.
    2. Above 2: write a violation.
    3. Look for welds, mocap bodies, gravity compensation, adhesion and actuators on the object.
    4. Any violation: the run does not start.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    cap_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\mu_\text{pad} &= \note{mu}{\tangle{mu}} \le 2 \\[4pt]"
                r"F_\text{outside} &= \note{f}{\tangle{f}}\ \text{N} = 0"
                r"\end{aligned}"
            ),
            parameters={
                "mu": {"value": 1.0, "min_value": 0.1, "max_value": 500.0, "step": 0.1, "digits": 1, "color": MODEL},
                "f": {"value": 0.0, "min_value": 0.0, "max_value": 10.0, "step": 0.5, "digits": 1, "color": DATA},
            },
            notes={"mu": "friction of the finger pads", "f": "outside force on the tin"},
            theme="light",
        )
    )
    return (cap_widget,)


@app.cell(hide_code=True)
def _(cap_widget, mo):
    _v = cap_widget.values
    found = toy_audit(_v["mu"], _v["f"])
    _list = "; ".join(found) if found else "none"
    mo.vstack(
        [
            cap_widget,
            mo.md(
                rf"""
                Pads at friction {_v["mu"]:.1f}, outside force {_v["f"]:.1f} N.
                Violations: **{_list}**. The run {"does not start" if found else "may start"}.
                """
            ),
        ],
        gap=0.6,
    )
    return (found,)


@app.cell(hide_code=True)
def _(found, mo):
    _m = measured()
    mo.md(rf"""
    How our code does it. `audit_model` reads every geom and every contact pair (audit.py, lines 79 to 84).
    A test plants a weld and a friction of 200. The audit names both (test_export_audit.py, lines 53 to 69).

    Our measured numbers. The G1 hand has friction {_m["g1_hand_mu"]:.1f}. The TidyBot pads have {_m["tb_pad_mu"][0]} and {_m["tb_pad_mu"][1]}.
    Both pass the cap.

    **Do.** Predict first, then drag to check:

    1. Drag the pad friction from 1 to 3. What does the audit say?
    2. Add an outside force of 1 N. Which rule fires?

    **Observe.** Now the audit lists {len(found)} violation(s).

    **Gap check.** The cap stops glue. It does not catch a wrong but physical friction. [Notebook 08](08_physics_mass_settle.py) shows where the friction comes from.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cap = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_cap])
    return (check_cap,)


@app.cell(hide_code=True)
def _(check_cap, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_cap.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the share of tries that hold": mo.md(r"""
            Why a log? The toy spreads the squeeze evenly in $\ln N$ between $N_\text{lo}$ and $N_\text{hi}$.
            A try holds when $\mu N \ge m g$, that is when $N \ge m g / \mu$.
            The share above that value is $\big(\ln N_\text{hi} - \ln(m g/\mu)\big) / \big(\ln N_\text{hi} - \ln N_\text{lo}\big)$.
            Raising $\mu$ from $\mu_1$ to $\mu_2$ adds $\ln(\mu_2/\mu_1) / \ln(N_\text{hi}/N_\text{lo})$.
            `test_share_matches_monte_carlo` and `test_share_gain_is_a_log_ratio` check both lines.
            """),
            "Derivation: the miss chance of a lazy guard": mo.md(r"""
            Why does a skipped check lose the write? The step starts from the written state (T2).
            After the step, the guard copies the new state, jump included. The next check compares with that copy.
            So a write is caught only when the very next step is checked: chance $1/k$.
            $w$ writes at independent random steps all escape with chance $(1 - 1/k)^w$.
            `test_toy_guard_misses_like_the_formula` runs a toy guard and counts its misses.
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

            **Teach back.** A friend's simulation lifts the tin in 100 of 100 tries. The pads have friction 150.
            What do you tell your friend? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The audit refuses friction 150: the cap is 2. With 150, a squeeze of 2.45 / 150 = 0.016 N holds the tin.
            So the 100 of 100 count touches, not grasps. Rerun with physical pads near 1.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 3.
            [Holding by friction](54_friction_hold.py) shows what friction alone can hold.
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
