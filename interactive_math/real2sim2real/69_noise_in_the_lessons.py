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
def toy():
    """The toy of sections 1 and 2: 40 motions, each 1 cm ahead. The path is scale * (e^(x / length) - 1) cm high.

    back: the share of an offset that the teacher corrects with each motion. room: a hand arrives if it ends within this many cm.
    """
    return {"motions": 40, "scale": 0.4, "length": 10.0, "back": 0.3, "room": 1.0, "start": 0.5}


@app.function
def path_height(x):
    """Height of the perfect path in cm, x cm ahead of the start."""
    return toy()["scale"] * (np.exp(np.asarray(x, dtype=float) / toy()["length"]) - 1)


@app.function
def teacher_motion(x, y):
    """The rise of the path during the next motion, plus a share of the way back to the path, in cm."""
    return path_height(np.asarray(x) + 1) - path_height(x) + toy()["back"] * (path_height(x) - y)


@app.function
def wrong_clue():
    """The rule "the higher the hand, the faster it rises" fits the perfect path with this factor: e^(1 / length) - 1."""
    return math.exp(1 / toy()["length"]) - 1


@app.function
def offset_after(e0, c, n):
    """The offset from the path after n motions, if each motion multiplies it by 1 + c."""
    return e0 * (1 + c) ** n


@app.function
def record_lessons(motion_noise, runs=25, seed=0):
    """Lessons of the teacher: rows of (x, height, answer of the teacher). motion_noise disturbs each motion, in cm."""
    rng, y, rows = np.random.default_rng(seed), np.zeros(runs), []
    for t in range(toy()["motions"]):
        x = np.full(runs, float(t))
        answer = teacher_motion(x, y)
        rows.append(np.c_[x, y, answer])
        y = y + answer + motion_noise * rng.standard_normal(runs)
    return np.concatenate(rows)


@app.function
def student_inputs(x, y):
    """The five numbers that the student multiplies with its weights: 1, s, s^2, s^3 for the way ahead, and the height y."""
    s = (np.asarray(x, dtype=float) - 20) / 20
    return np.c_[np.ones_like(s), s, s**2, s**3, y]


@app.function
def fit_student(rows, input_noise=0.0, copies=3, seed=1):
    """Least squares. Returns (five weights, training error in cm).

    input_noise: a random error in cm on the height that the student reads. The answer of the teacher stays as recorded.
    """
    x, y, answer = np.repeat(rows, copies, axis=0).T
    seen = y + input_noise * np.random.default_rng(seed).standard_normal(len(y))
    inputs = student_inputs(x, seen)
    weights = np.linalg.lstsq(inputs, answer, rcond=None)[0]
    return weights, float(np.sqrt(np.mean((inputs @ weights - answer) ** 2)))


@app.function
def drive(weights, starts):
    """The student moves the hand alone. Returns the heights after 0, 1, ... 40 motions, one column for each start."""
    y = np.asarray(starts, dtype=float)
    heights = [y]
    for t in range(toy()["motions"]):
        y = y + student_inputs(np.full(len(y), float(t)), y) @ weights
        heights.append(y)
    return np.array(heights)


@app.function
def arrivals(weights):
    """How many of 100 hands end within 1 cm of the path. They start evenly from 0.5 cm below to 0.5 cm above it."""
    p = toy()
    ends = drive(weights, np.linspace(-p["start"], p["start"], 100))[-1]
    return int(np.sum(np.abs(ends - path_height(p["motions"])) < p["room"]))


@app.function
def toy_result(motion_noise, input_noise, seed=0):
    """(training error in cm, weight of the height, hands of 100 that arrive) for one setting of the toy."""
    weights, error = fit_student(record_lessons(motion_noise, seed=seed), input_noise, seed=seed + 1)
    return error, float(weights[4]), arrivals(weights)


@app.function
def plan_numbers(n, drift, feel):
    """The toy of section 3, for a hand that uses n motions of each plan. Returns (offset in mm, shaking in mm per second).

    drift: mm that the hand slides with each motion. feel: the typical error in mm when the hand feels its place.
    """
    offset = math.sqrt(feel**2 + drift**2 * (n + 1) * (2 * n + 1) / 6)
    return offset, 10 / n * math.sqrt((n * drift) ** 2 + 2 * feel**2)


@app.function
def follow_line(n, drift, feel, motions=60, seed=3):
    """Simulate section 3. Returns (offset after each motion, size of the jump at each new plan after the first), in mm."""
    plans = math.ceil(motions / n)
    begin = -feel * np.random.default_rng(seed).standard_normal(plans)
    offsets = (begin[:, None] + drift * np.arange(1, n + 1)).ravel()[:motions]
    return offsets, begin[1:] - (begin[:-1] + n * drift)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why can a student with zero training error still fail?",
         "The error counts only states of the lessons. Beside the perfect path the lessons say nothing, and there its answers can be wrong."),
        ("An offset grows by the factor 1 + c with each motion. What decides if the hand stays near the path?",
         "The sign of c. Above 0 the offset grows, at 0 it stays, and below 0 it shrinks."),
        ("Name the two places for noise in the lessons.",
         "In the motions while the teacher shows the job, as in DART. Or in the inputs of the student during the training."),
        ("What does noise in the inputs teach the student in our toy?",
         "Not to trust a small change of the height. Its answer stays almost the same, so an offset no longer grows."),
        ("What does noise in the motions teach in addition?",
         "The way back. The hand really stands beside the path, and the teacher answers from there."),
        ("Why does the robot not make a new plan after every motion?",
         "Each new plan starts from a felt place with a small error. In the toy, many plans mean many small jumps."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Least squares fits the lessons",
         "Least squares picks the weights with the smallest mean squared error on the rows that it gets."),
        ("T2", "Equal factors give a power",
         "A number that is multiplied by the same factor n times is multiplied by the n-th power of this factor."),
        ("T3", "Variances of independent errors add",
         "The variance of a sum of independent errors is the sum of their variances."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Perfect lessons hide wrong rules", ["T1", "T2"]),
        ("N", "Noise exposes the wrong rule", ["P", "T1"]),
        ("R", "Five of ten planned motions", ["P", "T3"]),
        ("G", "Judge a student by its jobs", ["N", "R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "A student copies the recorded answers of a teacher. What does its training error measure?",
         "Its misses on the recorded states", ["Its misses on all possible states", "How often the robot fails its job"],
         "The training sees only the lessons. If this was new, read [Imitation learning](../learning/01_compounding_error.py), section 1."),
        ("footing", "An offset of 1 mm doubles with each motion. How large is it after 5 motions?",
         "32 mm", ["10 mm", "5 mm"],
         "Five times the factor 2 gives 2 x 2 x 2 x 2 x 2 = 32 (T2). The answer 10 adds 2 mm five times."),
        (1, "A rule has zero error on the perfect path. What do you know about its answers 1 cm beside the path?",
         "Nothing", ["They are right too", "They miss by 1 cm"],
         "No lesson has a row there. Rules with very different answers beside the path have the same error of zero."),
        (1, "The offset is 0.5 cm and c = 0. How large is it after 40 motions?",
         "0.5 cm", ["0 cm", "20 cm"],
         "The factor is 1 + 0 = 1. The mistake stays as it is. It neither grows nor heals."),
        (2, "Noise in the inputs: the student reads a wrong height. Which answer does it learn for this row?",
         "The recorded answer", ["The recorded answer plus a way back", "The answer for the wrong height"],
         "The program changes only the input. So the student learns that a small change of the height means nothing."),
        (2, "Which noise needs a teacher who answers from a place beside the path?",
         "Noise in the motions", ["Noise in the inputs", "Both kinds of noise"],
         "There the hand really leaves the path during the lesson. Noise in the inputs works with lessons that exist already."),
        (3, "The hand feels its place without any error, but it slides. How many motions of a plan are best for the offset?",
         "One", ["Five", "Ten"],
         "Without a feeling error a new plan brings no jump of its own. Then every look helps."),
        (3, "Five motions instead of one of each plan. How does the shaking from the feeling error change?",
         "It is a fifth", ["It stays the same", "It is five times as large"],
         "There are a fifth as many new plans in each second, and each one brings a jump of the same size."),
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
def test_the_wrong_clue_fits_the_perfect_path():
    # On the path, the teacher's answer equals wrong_clue() * (height + scale) at each of the 40 places.
    x = np.arange(toy()["motions"])
    assert np.allclose(teacher_motion(x, path_height(x)), wrong_clue() * (path_height(x) + toy()["scale"]))
    # Least squares finds exactly this factor from the lessons without noise.
    error, clue, arrived = toy_result(0, 0)
    assert error < 1e-9 and abs(clue - wrong_clue()) < 1e-9
    # Second way for the count: a hand arrives if its start offset times the growth is below the room.
    growth = (1 + wrong_clue()) ** toy()["motions"]
    starts = np.linspace(-toy()["start"], toy()["start"], 100)
    assert abs(growth - math.exp(4)) < 1e-9 and arrived == np.sum(np.abs(starts) * growth < toy()["room"])


@app.function
def test_offset_after_against_a_loop():
    for c in (-0.5, -0.3, 0.0, 0.1):
        y = path_height(0) + 0.5
        for t in range(toy()["motions"]):
            y = y + path_height(t + 1) - path_height(t) + c * (y - path_height(t))
        assert abs(y - path_height(toy()["motions"]) - offset_after(0.5, c, toy()["motions"])) < 1e-9


@app.function
def test_the_headline_holds_for_other_seeds():
    # Eight seeds: both kinds of noise raise the training error, and both let far more hands arrive.
    for seed in range(8):
        exact, inputs, motions = (toy_result(*noise, seed=seed) for noise in ((0, 0), (0, 0.6), (0.3, 0)))
        assert exact[0] < 1e-9 < inputs[0] and exact[0] < motions[0]
        assert exact[2] < 10 and inputs[2] == 100 and motions[2] == 100
        assert exact[1] > 0.1 and 0 < inputs[1] < 0.02 and -0.3 < motions[1] < -0.2


@app.function
def test_plan_numbers_against_a_simulation():
    for n, drift, feel in ((1, 0.5, 2.0), (5, 0.5, 2.0), (10, 1.5, 0.5), (4, 0.0, 3.0)):
        offsets, jumps = follow_line(n, drift, feel, motions=400_000, seed=0)
        offset, shaking = plan_numbers(n, drift, feel)
        assert abs(np.sqrt(np.mean(offsets**2)) / offset - 1) < 0.01
        assert abs(10 / n * np.sqrt(np.mean(jumps**2)) / shaking - 1) < 0.01


@app.function
def test_numbers_that_the_text_quotes():
    assert [round(offset_after(0.5, c, 40), 2) for c in (0.1, 0.0)] == [22.63, 0.5]
    assert 1.75 < offset_after(0.5, 0.05, 40) / 2 < 1.8 and abs(offset_after(0.5, -0.3, 40)) < 1e-6
    assert abs(wrong_clue() - 0.105) < 0.001 and round(float(path_height(40)), 1) == 21.4
    assert 2**5 == 32 and offset_after(0.5, 0, 40) == 0.5
    one, five, ten = (plan_numbers(n, 0.5, 2.0) for n in (1, 5, 10))
    assert one[0] < five[0] < ten[0] and one[1] > five[1] > ten[1]
    assert abs(plan_numbers(1, 0, 2.0)[1] / plan_numbers(5, 0, 2.0)[1] - 5) < 1e-9
    assert [plan_numbers(n, 1.0, 0)[0] for n in range(1, 11)] == sorted(plan_numbers(n, 1.0, 0)[0] for n in range(1, 11))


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
    WEIGHT = {"light": "#a23b78", "dark": "#ff93cc"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _good, _bad = toy_result(0, 0.6)[2], toy_result(0, 0)[2]
    mo.md(rf"""
    # Noise in the lessons: a larger error, a better student

    A teacher program shows a hand how to follow a path. Two students learn from its lessons.
    One of them gets small random errors in its inputs, which is called noise. At the end its training error is larger.
    Then each student moves the hand alone, from 100 starts. With noise {_good} hands arrive, and without it {_bad}.
    Why does the student with more mistakes in the training do better?

    The two students are a toy on this page. Sections 2 and 3 also name published tests with robots.
    A student that copies recorded answers is called behavior cloning.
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
    mo.md(rf"""
    ## 1. What a perfect lesson does not show

    Here is a small toy. A hand moves ahead in 40 motions of 1 cm. Its path rises faster and faster, up to {path_height(40):.1f} cm.
    The teacher never leaves this path. The student sees how far the hand is, and how high.
    From this it must answer how far the hand rises next.

    On this path a high hand always rises fast. So the lessons allow two rules:

    - The rise depends on how far ahead the hand is.
    - The higher the hand, the faster it rises.

    Both give the right answer at every point of the path. They differ only beside it, and no lesson goes there.
    Say the hand starts a little too high, with the offset $e_0$ in cm. A rule adds $c$ times the offset with each motion.
    So each motion multiplies the offset by $1 + c$, and $n$ motions multiply it by $(1 + c)^n$ (T2).
    Predict before you drag: how far off does the hand end with $e_0 = 0.5$ cm and $c = 0.1$?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    rule = mo.ui.anywidget(
        TangleLatex(
            latex=r"e_{40} = \left(1 + c\right)^{40} e_0,\qquad c = \note{cc}{\tangle{c}},\qquad e_0 = \note{ee}{\tangle{e}}\ \text{cm}",
            parameters={
                "c": {"value": 0.1, "min_value": -0.5, "max_value": 0.12, "step": 0.01, "digits": 2, "color": WEIGHT},
                "e": {"value": 0.5, "min_value": 0.1, "max_value": 1.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={"cc": "answer to an offset", "ee": "first mistake"},
            theme="light",
        )
    )
    return (rule,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, rule):
    _c, _e = rule.values["c"], rule.values["e"]
    _t = np.arange(toy()["motions"] + 1)
    _rows = [{"x": int(t), "y": float(path_height(t)), "who": "path of the teacher"} for t in _t]
    _rows += [{"x": int(t), "y": float(path_height(t) + offset_after(_e, _c, t)), "who": "hand of the student"} for t in _t]
    rule_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "way ahead, cm", domain: [0, 40] }, y: { label: "height, cm", domain: [0, 50], grid: true },
            color: { legend: true, domain: ["path of the teacher", "hand of the student"], range: ["#147a68", "#246bce"] },
            marks: [
                Plot.line(rows, { x: "x", y: "y", stroke: "who", strokeWidth: 2.5, clip: true }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=640,
        height=280,
    )
    _end = offset_after(_e, _c, toy()["motions"])
    mo.vstack(
        [
            rule,
            rule_plot,
            mo.md(rf"""
            The offset starts at {_e:.1f} cm and ends at **{_end:.2f} cm**. On the path of the teacher the offset is zero.
            There the term with $c$ is zero too. So the training error of this rule is **0.00 cm**, for every $c$.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    **Analogy.** You always walk to school behind a friend. You know every step, but not one street name.
    One morning you take a wrong turn, and you have no idea how to get back.

    **Do.** Predict first, then drag to check:

    1. Drag $c$ from 0.10 to 0. What happens to a mistake that the student does not see?
    2. Drag $c$ below 0. How fast is the hand back on the path?
    3. Set $c = 0.12$ and $e_0 = 0.1$. Is a small first mistake harmless?

    **Observe.** With $c = 0.1$ an offset of 0.5 cm ends at {offset_after(0.5, 0.1, 40):.1f} cm: $0.5 \cdot 1.1^{{40}}$.
    With $c = 0$ it stays 0.5 cm. With $c = -0.3$ only {offset_after(0.5, -0.3, 10):.2f} cm are left after ten motions.
    Even 0.1 cm becomes {offset_after(0.1, 0.12, 40):.1f} cm with $c = 0.12$. The training error was zero each time.
    A small training error cannot tell these rules apart.

    How likely is a first mistake in a long job? See [Imitation learning: compounding error](../learning/01_compounding_error.py).
    That chapter also shows DAgger. There the teacher labels the places that the student itself reaches.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_rule = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_rule])
    return (check_rule,)


@app.cell(hide_code=True)
def _(check_rule, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_rule.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Two places for the noise

    Which rule does a student really learn? Now one learns from 25 lessons of the toy. It has five numbers, called weights.
    Four describe how the rise depends on the way ahead. The fifth weight, $w$, belongs to the height.
    Least squares picks all five so that the error on the lessons is smallest (T1).
    A positive $w$ means "the higher, the faster". It plays the role of $c$ in section 1.

    Noise can enter at two places:

    | | Noise in the motions, $\sigma_m$ | Noise in the inputs, $\sigma_i$ |
    |:---|:---|:---|
    | When | while the teacher shows the job | while the student trains |
    | What changes | each motion of the hand ends a little beside its goal | the student reads a height that is a little wrong |
    | The answer in the lesson | the teacher answers from the new place, with 30 % of the way back | the recorded answer stays |
    | Where it is used | DART ([Laskey et al., 2017](https://arxiv.org/abs/1703.09327)) | a robot with chopsticks ([Ke et al., 2020](https://arxiv.org/abs/2011.06719)) |

    Predict before you drag: what happens to the training error, and what to the hands that arrive?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    noise = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\text{motions: } \sigma_m = \note{mm}{\tangle{m}}\ \text{cm},"
                r"\qquad \text{inputs: } \sigma_i = \note{ii}{\tangle{i}}\ \text{cm}"
            ),
            parameters={
                "m": {"value": 0.0, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "i": {"value": 0.0, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={"mm": "noise in the motions", "ii": "noise in the inputs"},
            theme="light",
        )
    )
    return (noise,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, noise):
    _m, _i = noise.values["m"], noise.values["i"]
    _lessons = record_lessons(_m)
    _weights, _error = fit_student(_lessons, _i)
    _read = _lessons[:, 1] + _i * np.random.default_rng(1).standard_normal(len(_lessons))
    _starts = np.linspace(-0.5, 0.5, 9)
    _heights, _goal = drive(_weights, _starts), float(path_height(40))
    noise_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "way ahead, cm", domain: [0, 41] }, y: { label: "height, cm", domain: [-6, 50], grid: true },
            color: { legend: true, domain: ["heights in the lessons", "arrives", "does not arrive"], range: ["#147a68", "#246bce", "#b45b1b"] },
            marks: [
                Plot.dot(dots, { x: "x", y: "y", fill: "what", r: 2, fillOpacity: 0.45 }),
                Plot.line(hands, { x: "x", y: "y", z: "hand", stroke: "what", strokeWidth: 1.6, clip: true }),
                Plot.ruleX([40.4], { y1: goal - 1, y2: goal + 1, stroke: "#191919", strokeWidth: 5 }),
            ],
        })
        """,
        variables={
            "dots": [{"x": float(x), "y": round(float(y), 3), "what": "heights in the lessons"} for x, y in zip(_lessons[::3, 0], _read[::3])],
            "hands": [{"x": t, "y": round(float(np.clip(_heights[t, k], -60, 90)), 3), "hand": k,
                       "what": "arrives" if abs(_heights[-1, k] - _goal) < toy()["room"] else "does not arrive"}
                      for k in range(len(_starts)) for t in range(41)],
            "goal": _goal,
        },
        width=640,
        height=330,
    )
    _exact = toy_result(0, 0)
    mo.vstack(
        [
            noise,
            noise_plot,
            mo.md(rf"""
            Nine hands start up to 0.5 cm beside the path. The black bar is the goal, 2 cm high.

            | | Exact lessons | Your noise |
            |:---|:---:|:---:|
            | Training error | {_exact[0]:.3f} cm | **{_error:.3f} cm** |
            | Weight $w$ of the height | {_exact[1]:+.3f} | **{_weights[4]:+.3f}** |
            | Hands that arrive, of 100 starts | {_exact[2]} | **{arrivals(_weights)}** |
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _exact, _motion, _input = toy_result(0, 0), toy_result(0.3, 0), toy_result(0, 0.6)
    mo.md(rf"""
    **Analogy.** A driving teacher turns the wheel a little on an empty road, and you steer back. That is noise in the motions.
    Noise in the inputs is a mirror that trembles. You learn not to react to every small jump in it.

    **Do.** Predict first, then drag to check:

    1. Keep $\sigma_i = 0$ and drag $\sigma_m$ to 0.30. Where do the green dots go, and where do the hands go?
    2. Set $\sigma_m = 0$ and drag $\sigma_i$ to 0.60. Do the hands come back to the path, or do they only stay near it?
    3. Which training error is the smallest of the three?

    **Observe.** Exact lessons give the training error {_exact[0]:.3f} cm, and only {_exact[2]} of 100 hands arrive.
    The student has learned the wrong rule, with $w = {_exact[1]:+.3f}$.

    With $\sigma_m = 0.30$ the lessons fill a band around the path. The error rises to {_motion[0]:.3f} cm, and {_motion[2]} of 100 hands arrive.
    Now $w = {_motion[1]:+.2f}$: the student has learned the way back.
    The lessons with the noise hold more to learn than five numbers can repeat. So the error is larger.

    With $\sigma_i = 0.60$ the error is {_input[0]:.3f} cm, and {_input[2]} of 100 hands arrive. Here $w = {_input[1]:+.3f}$, close to zero.
    A high reading no longer promises a fast rise, so the student uses the way ahead instead.
    Now it must do without the best clue of the exact lessons, so the error is larger.
    It has not learned to come back. Its mistakes just stop growing, and in this toy that is enough.

    We chose this path because the wrong rule fits it exactly. The result holds for all eight random seeds in the test.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the toy the teacher answers with a change of the height, and the noise does not touch it.
    So the student learns one thing: give almost the same answer when the inputs change a little.

    [The robot with chopsticks](https://arxiv.org/abs/2011.06719) also got noise in the recorded states, and kept the recorded action.
    There the action is a place for the hand, not a change. So the old action leads back to the path.
    It picked up small things in 72 % of its tries, and in 44 % without the noise.

    The authors of DART also choose the size of the noise. It should match the mistakes that the trained student makes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_noise = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_noise])
    return (check_noise,)


@app.cell(hide_code=True)
def _(check_noise, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_noise.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Plan ten motions, use five, look again

    Say a student answers with its next ten motions, which take one second. It uses five of them. Then it feels its joints and plans again.
    [The closed loop](64_closed_loop_rollout.py) shows why a robot must look again: between two looks, errors pile up.
    So why not make a new plan after every motion? Because the feeling has an error too.

    Here is a second toy. A hand should stay on a straight line. With each motion it slides by $d$ mm.
    At each new plan it feels its place with a typical error of $s$ mm. Then it moves to where the line seems to be.
    It uses $n$ motions of the plan. Two numbers describe the result:

    - the typical offset from the line, in mm,
    - the shaking: how many mm the hand jumps in one second at the starts of new plans.

    Predict before you drag: which $n$ gives the smallest offset, and which one the least shaking?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    horizon = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{offset} &= \sqrt{s^2 + d^2\,\tfrac{(n+1)(2n+1)}{6}} \\[6pt]"
                r"\text{shaking} &= \tfrac{10}{n}\sqrt{n^2 d^2 + 2 s^2} \\[10pt]"
                r"n &= \note{nn}{\tangle{n}},\qquad d = \note{dd}{\tangle{d}}\ \text{mm},\qquad s = \note{ss}{\tangle{s}}\ \text{mm}"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 5, "min_value": 1, "max_value": 10, "step": 1, "digits": 0, "color": MODEL},
                "d": {"value": 0.5, "min_value": 0.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "s": {"value": 2.0, "min_value": 0.0, "max_value": 5.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={"nn": "used of each plan", "dd": "slides per motion", "ss": "feeling error"},
            theme="light",
        )
    )
    return (horizon,)


@app.cell(hide_code=True)
def _(ObservablePlot, horizon, mo):
    _n, _d, _s = int(horizon.values["n"]), horizon.values["d"], horizon.values["s"]
    _offsets, _ = follow_line(_n, _d, _s)
    horizon_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { label: "time, s", domain: [0, 6] }, y: { label: "offset from the line, mm", domain: [-15, 25], grid: true },
            color: { legend: true, domain: ["first motion of a new plan", "later motions"], range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.ruleY([0], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.line(rows, { x: "t", y: "y", stroke: "#9db4d6", strokeWidth: 1.5, clip: true }),
                Plot.dot(rows, { x: "t", y: "y", fill: "what", r: 3, clip: true }),
            ],
        })
        """,
        variables={"rows": [{"t": (k + 1) / 10, "y": round(float(y), 3), "what": "first motion of a new plan" if k % _n == 0 else "later motions"}
                            for k, y in enumerate(_offsets)]},
        width=640,
        height=270,
    )

    def _row(label, n):
        offset, shaking = plan_numbers(n, _d, _s)
        return f"            | {label} | {offset:.1f} mm | {shaking:.1f} mm/s |"

    _table = "\n".join([_row("1", 1), _row("5", 5), _row("10", 10), _row(f"**yours: {_n}**", _n)])
    mo.vstack(
        [
            horizon,
            horizon_plot,
            mo.md(rf"""
            Six seconds of the toy. The green line is where the hand should be. The table uses the formulas:

            | Motions used of each plan | Offset | Shaking |
            |:---|:---:|:---:|
{_table}
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _one, _five, _ten = (plan_numbers(n, 0.5, 2.0) for n in (1, 5, 10))
    mo.md(rf"""
    **Analogy.** You read a recipe while you cook. Look after every pinch of salt, and you never get going.
    Look once at the start, and you miss a step.

    **Do.** Predict first, then drag to check:

    1. Keep $d = 0.5$ and $s = 2.0$. Compare $n = 1$, $n = 5$ and $n = 10$.
    2. Set $s = 0$. Is there still a reason against $n = 1$?
    3. Set $d = 2$ and $s = 0.5$. The hand slides fast now. Which $n$ would you take?

    **Observe.** With the start values, $n = 1$ has the smallest offset, {_one[0]:.1f} mm, but it shakes with {_one[1]:.0f} mm/s.
    With $n = 5$ the offset is {_five[0]:.1f} mm and the shaking {_five[1]:.0f} mm/s. With $n = 10$ they are {_ten[0]:.1f} mm and {_ten[1]:.0f} mm/s.
    Five motions remove most of the shaking and cost little offset. If the hand slides fast and feels well, fewer motions are better.

    This is a toy, not a measurement.
    The paper on the policy [ACT](https://arxiv.org/abs/2304.13705) (Zhao et al., 2023) tested the length of a plan with simulated robots.
    One motion for each plan solved 1 % of the tries, and plans of 100 motions solved 44 %.
    The authors give another reason than shaking: with fewer decisions, fewer errors add up.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_plan = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_plan])
    return (check_plan,)


@app.cell(hide_code=True)
def _(check_plan, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_plan.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why exact lessons teach the wrong rule": mo.md(r"""
            The path has the height $y^\ast(x) = A\,(e^{x/\ell} - 1)$ with $A = 0.4$ cm and $\ell = 10$ cm. One motion goes 1 cm ahead. The rise is

            $$y^\ast(x+1) - y^\ast(x) = A\,e^{x/\ell}\,(e^{1/\ell} - 1) = (e^{1/\ell} - 1)\,\big(y^\ast(x) + A\big).$$

            So the rise is the height times $e^{0.1} - 1 = 0.105$, plus a constant. The rule "the higher, the faster" fits with zero error.
            The four weights for the way ahead form a cubic curve. No cubic curve equals $e^{x/\ell}$ at all 40 places.
            So least squares takes the only fit without an error (T1): $w = 0.105$.
            An offset then grows by $1.105^{40} = e^4 = 54.6$. Only starts within $1/54.6 = 0.018$ cm of the path arrive.
            """),
            "Derivation: offset and shaking of a plan": mo.md(r"""
            After $j$ motions of a plan the hand is off by $-\varepsilon + j\,d$. Here $\varepsilon$ is the feeling error with the typical size $s$.
            The mean square is $s^2 + j^2 d^2$. Average it over $j = 1 \dots n$, with $1^2 + 2^2 + \dots + n^2 = n(n+1)(2n+1)/6$:

            $$\text{offset}^2 = s^2 + d^2\,\frac{(n+1)(2n+1)}{6}.$$

            At a new plan the hand jumps from $-\varepsilon + n\,d$ to $-\varepsilon'$. Two independent errors add their variances (T3).
            So the typical jump is $\sqrt{n^2 d^2 + 2 s^2}$. There are $10/n$ new plans in one second.
            With $n = 5$, $d = 0.5$ mm and $s = 2$ mm this gives $\sqrt{6.25 + 8} = 3.8$ mm, twice in a second: 7.5 mm/s.
            `test_plan_numbers_against_a_simulation` checks both formulas with 400,000 motions.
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

            **Teach back.** A colleague trains two students for a robot arm. She keeps the one with the smaller training error and deletes the other.
            What do you tell her? Which test do you ask for?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The training error counts only states from the lessons. It says nothing about the states that the student reaches by its own mistakes.
            Let both students do the same new jobs alone, and count the jobs that work.
            If mistakes grow, add noise to the inputs, or let the teacher show the way back.
            """)}),
            mo.md(r"""
            **Gap check.** If you would trust the smaller error, reread section 1. If the two places for the noise blur, reread section 2.
            Least squares has its own chapter: [Least squares](../foundations/07_least_squares.py).
            For a trained student that plans ahead, see the [diffusion policy on PushT](../../imitation_learning/diffusion_pusht_rerun/README.md).
            It plans 16 positions, uses 8 of them and plans again.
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
