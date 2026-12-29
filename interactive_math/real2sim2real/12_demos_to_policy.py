# SPDX-License-Identifier: Apache-2.0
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
def recording():
    """Fixed numbers of the demonstrations and of the closed-loop test.

    hz, image: real2sim2real/robots/tidybot.py (CONTROL_HZ, IMAGE_SIZE). state and action sizes: the header of
    real2sim2real/plugins/robot_tidybot.py. chunk: real2sim2real/policy/openpi_r2s.py (lora_config, action_horizon).
    replan, test seeds, max ticks: real2sim2real/policy/rollout.py (argument defaults).
    droid_hz, droid_window, droid_chunk: openpi examples/droid/main.py (DROID_CONTROL_FREQUENCY, open_loop_horizon,
    the chunk shape (10, 8)).
    """
    return {
        "hz": 10.0,
        "image": 224,
        "state_dims": 11,
        "action_dims": 11,
        "chunk": 10,
        "replan": 5,
        "test_first": 1000,
        "test_end": 1100,
        "max_ticks": 300,
        "droid_hz": 15.0,
        "droid_window": 8,
        "droid_chunk": 10,
        "instruction": "put the tea tin in the goal area",
    }


@app.function
def measured():
    """Measured numbers of the demos stage and of the pilot. Each value names its results file and key."""
    return {
        "rec_first_seed": 0,         # results/tidybot_expert_synthetic.json key name recorded_seeds_0_49
        "rec_episodes": 50,          # results/tidybot_expert_synthetic.json recorded_seeds_0_49.episodes
        "rec_successes": 50,         # results/tidybot_expert_synthetic.json recorded_seeds_0_49.successes
        "rec_ticks_mean": 140.5,     # results/tidybot_expert_synthetic.json recorded_seeds_0_49.ticks_mean
        "held_first_seed": 1000,     # results/tidybot_expert_synthetic.json key name heldout_seeds_1000_1199
        "held_episodes": 200,        # results/tidybot_expert_synthetic.json heldout_seeds_1000_1199.episodes
        "held_successes": 200,       # results/tidybot_expert_synthetic.json heldout_seeds_1000_1199.successes
        "step_episodes": 50,         # results/tidybot_expert_synthetic.json ablation_step_targets_seeds_0_49.episodes
        "step_successes": 49,        # results/tidybot_expert_synthetic.json ablation_step_targets_seeds_0_49.successes
        "step_outside_goal": 1,      # results/tidybot_expert_synthetic.json ablation_step_targets_seeds_0_49.failure_modes
        "pilot_episodes": 8,         # results/pilot/pi05_droid_tidybot_pilot.json and pi05_tidybot_pilot_seed0.json episodes
        "pilot_droid": 0,            # results/pilot/pi05_droid_tidybot_pilot.json successes
        "pilot_lora": 0,             # results/pilot/pi05_tidybot_pilot_seed0.json successes
        "pilot_high": 0.3244156195108769,  # results/pilot/*.json wilson95[1] (both files)
    }


@app.function
def kept_mask(n, p, seed=12):
    """Which of n episodes succeed when each succeeds with the chance p. Seeded: the same draw u_i for episode i,
    so a larger p keeps every episode that a smaller p keeps."""
    u = np.random.default_rng(seed).random(200)[:n]
    return u < p


@app.function
def expected_frames(n, p, ticks):
    """Mean number of frames: n episodes, success chance p, ticks per episode. E[kept] T = n p T."""
    return n * p * ticks


@app.function
def remap(q0, velocities, hz):
    """The joint path of the DROID remap (policy/rollout.py, droid_actions): q <- q + v / hz for each action."""
    q, path = float(q0), [float(q0)]
    for v in velocities:
        q = q + v / hz
        path.append(q)
    return np.array(path)


@app.function
def window_seconds(m, hz):
    """Time that m actions of a chunk last on a clock of hz ticks per second: m / hz."""
    return m / hz


@app.function
def wilson(k, n, z=1.96):
    """Wilson 95 % interval for k successes in n tries, as policy/rollout.py (wilson)."""
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Which episodes go into the training set of the policy, and why?",
         "Only the successful ones (policy/to_lerobot.py). Behavior cloning copies what it sees, failures included."),
        ("How many frames does a demonstration set hold?",
         "The ticks of all kept episodes: kept episodes x ticks per episode. One frame per 0.1 s tick."),
        ("Why does the test use seeds from 1000 on?",
         "A seed fixes the layout. The demonstrations use other seeds, so a win there cannot come from memory."),
        ("Name the three baselines.",
         "pi05_droid zero-shot; pi0.5 with LoRA trained in this scene; the same recipe trained in another scene."),
        ("How does the rollout feed DROID joint velocities to the TidyBot?",
         "q <- q + v / 10 for one 0.1 s tick per action, 5 actions per chunk. DROID's own loop runs at 15 Hz."),
        ("A pilot wins 0 of 8. Which true success rates still fit?",
         "Anything from 0 to 0.32 (Wilson 95 %). Eight tries cannot tell 0 % from 30 %."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Behavior cloning copies the teacher",
         "Behavior cloning trains a policy to give the teacher's action for the teacher's observation."),
        ("T2", "One frame per control tick",
         "The recorder stores one frame per control tick: two camera images, the state and the action."),
        ("T3", "One seed, one layout",
         "The same seed always gives the same object layout: reset draws it from a generator started with that seed."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("K", "Keep only the successful episodes", ["T1"]),
        ("F", "Frames: kept episodes times ticks", ["K", "T2"]),
        ("H", "Test on held-out seeds", ["T3"]),
        ("B", "Three baselines, one fair test", ["F", "H"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A student copies every move of a teacher, the wrong moves too. What does the student learn?",
         "The wrong moves as well", ["Only the right moves", "Nothing at all"],
         "Copying has no judge: it learns what it sees. So a set for copying should hold only good examples. "
         "If this was new, read [Compounding error](../learning/01_compounding_error.py), section 1."),
        ("footing", "LoRA fine-tunes a big model. Which weights change?",
         "Small added matrices only", ["All weights of the model", "Only the last layer"],
         "LoRA adds two thin matrices beside a frozen weight and trains only those. "
         "If this was new, read [LoRA](../post_training/02_lora.py), section 1."),
        ("footing", "A robot wins 0 of 8 tries. Is its true success rate surely 0?",
         "No, up to about 0.3 fits", ["Yes, it is exactly 0", "No, it is exactly 1/8"],
         "Eight misses in a row also happen at a rate of 0.25: the chance is $0.75^{8}$, about 0.10. "
         "If this was new, read [Evaluation](13_evaluation.py), section 1."),
        (1, "The teacher plays 50 episodes. 49 succeed, and those average 140 ticks. How many frames go into the set?",
         "6860", ["7000", "686"],
         "Only successful episodes go in: 49 x 140 = 6860. 7000 counts the failed episode too. "
         "686 divides by the 10 Hz rate, which gives seconds, not frames."),
        (1, "A policy wins 50 of 50 on the demonstration seeds 0 to 49. What does that say about seeds from 1000 on?",
         "Nothing yet", ["It will win there too", "It will win at least 90 % there"],
         "Seeds from 1000 on give layouts the policy never saw (T3). A policy can repeat what it saw and still fail there."),
        (2, "Our robot runs at 10 Hz and plays 5 actions of each chunk. How long does one window last?",
         "0.5 s", ["0.33 s", "1 s"],
         "5 actions x 0.1 s = 0.5 s. 0.33 s is 5 actions on the 15 Hz clock of DROID; 1 s is the whole chunk of 10."),
        (2, "Two policies both win 0 of 8. What can you conclude?",
         "Each rate lies in 0 to 0.32", ["Both rates are exactly 0", "The two rates are equal"],
         "The Wilson 95 % interval of 0 of 8 is 0 to 0.324 for each policy. Eight tries cannot rank two policies "
         "whose rates both lie in that range."),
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
def test_mean_frames_match_monte_carlo():
    # 20,000 seeded sets of n = 50 episodes with p = 0.9 and T = 140.5 ticks. The kept count is binomial, so the
    # frame count has the standard deviation T sqrt(n p (1 - p)) = 298; the mean of 20,000 sets has an error of
    # about 2.1 frames. A tolerance of 15 frames is 7 standard errors: a correct formula fails with p < 1e-11.
    n, p, ticks = 50, 0.9, 140.5
    rng = np.random.default_rng(7)
    frames = rng.binomial(n, p, 20_000) * ticks
    assert abs(float(frames.mean()) - expected_frames(n, p, ticks)) < 15.0


@app.function
def test_kept_mask_grows_with_p():
    # The seeded draws make the kept set monotone in p, and a share p keeps about n p of many episodes.
    small, large = kept_mask(100, 0.6), kept_mask(100, 0.9)
    assert np.all(large[small])
    assert kept_mask(100, 1.0).all() and not kept_mask(100, 0.0).any()


@app.function
def test_remap_window_matches_closed_form():
    # The tick-by-tick remap of rollout.py against the closed form q0 + m v / hz for a constant velocity,
    # and against a sum for a varying one.
    for v, hz, m in [(0.5, 10.0, 5), (-0.3, 15.0, 8), (1.0, 7.0, 3)]:
        path = remap(0.2, [v] * m, hz)
        assert abs(path[-1] - (0.2 + m * v / hz)) < 1e-12
    vs = np.linspace(-0.4, 0.6, 10)
    assert abs(remap(0.0, vs, 10.0)[-1] - float(vs.sum()) / 10.0) < 1e-12


@app.function
def test_window_lengths():
    # Ours: 5 actions at 10 Hz = 0.5 s; DROID: 8 actions at 15 Hz = 0.533 s (the example says "0.5 seconds").
    c = recording()
    assert abs(window_seconds(c["replan"], c["hz"]) - 0.5) < 1e-12
    assert abs(window_seconds(c["droid_window"], c["droid_hz"]) - 8.0 / 15.0) < 1e-12
    assert abs(window_seconds(c["chunk"], c["hz"]) - 1.0) < 1e-12


@app.function
def test_wilson_upper_end_for_zero_successes():
    # For k = 0 the interval is [0, z^2 / (n + z^2)]. Independent check: bisection for the p where the score
    # test is on the edge: p / sqrt(p (1 - p) / n) = z.
    z = 1.96
    for n in (8, 20, 100, 200):
        lo, hi = wilson(0, n, z)
        assert lo == 0.0 and abs(hi - z * z / (n + z * z)) < 1e-12
        a, b = 1e-12, 1.0 - 1e-12
        for _ in range(100):
            mid = 0.5 * (a + b)
            a, b = (mid, b) if mid / math.sqrt(mid * (1 - mid) / n) < z else (a, mid)
        assert abs(a - hi) < 1e-9


@app.function
def test_measured_numbers_agree():
    # The pilot files store the Wilson interval of 0 of 8. The 50 recorded episodes hold an integer number of ticks,
    # so 50 x mean must be an integer. The step-target run: successes + failures = episodes. Seeds do not overlap.
    m = measured()
    for k in (m["pilot_droid"], m["pilot_lora"]):
        lo, hi = wilson(k, m["pilot_episodes"])
        assert lo == 0.0 and abs(hi - m["pilot_high"]) < 1e-12
    total = m["rec_episodes"] * m["rec_ticks_mean"]
    assert abs(total - round(total)) < 1e-9 and round(total) == 7025
    assert m["step_successes"] + m["step_outside_goal"] == m["step_episodes"]
    demo = set(range(m["rec_first_seed"], m["rec_first_seed"] + m["rec_episodes"]))
    held = set(range(m["held_first_seed"], m["held_first_seed"] + m["held_episodes"]))
    assert not demo & held


@app.function
def test_quiz_answers():
    # Section 1: 49 x 140 = 6860 frames (7000 with the failure, 686 seconds at 10 Hz).
    assert 49 * 140 == 6860 and 50 * 140 == 7000 and 49 * 140 / 10.0 == 686.0
    # Section 2: 5 actions at 10 Hz last 0.5 s, at 15 Hz 0.33 s; 0 of 8 allows up to 0.32.
    assert abs(window_seconds(5, 10.0) - 0.5) < 1e-12 and round(window_seconds(5, 15.0), 2) == 0.33
    assert round(wilson(0, 8)[1], 2) == 0.32
    # Footing: eight misses at a rate of 0.25 happen with the chance 0.75^8 = 0.10.
    assert round(0.75 ** 8, 2) == 0.10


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # From demonstrations to a policy: the data, the baselines and the pilot

    **Analogy.** You learn a card trick by watching a friend. You copy only the rounds where the trick worked.
    Later you show it to people who never saw it.

    The TidyBot learns pick and place from a scripted teacher. The teacher's episodes become a training set for pi0.5.
    This notebook shows what goes into that set. It also shows what the trained policy must beat, and how we test it.

    | Where this idea lives in the repository | File |
    |---|---|
    | Scripted teacher, recorder, success rule | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py) |
    | Demos stage and the episode file | [`real2sim2real/plugins/robot_tidybot.py`](../../real2sim2real/plugins/robot_tidybot.py) |
    | Episodes to a LeRobot dataset | [`real2sim2real/policy/to_lerobot.py`](../../real2sim2real/policy/to_lerobot.py) |
    | pi0.5 LoRA configs | [`real2sim2real/policy/openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py) |
    | Closed-loop test and DROID remap | [`real2sim2real/policy/rollout.py`](../../real2sim2real/policy/rollout.py) |
    | Measured results | [`real2sim2real/results/tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json), `real2sim2real/results/pilot/` |
    | Stage summary | [`real2sim2real/docs/robots.md`](../../real2sim2real/docs/robots.md), "Policy" |

    Notation: $n$ is the number of episodes, $p$ the share that succeed, $T$ the ticks per episode.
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
    _c, _m = recording(), measured()
    mo.md(rf"""
    ## 1. The training set: only the rounds that worked

    **Analogy.** Think of the card trick again. If you copy a failed round, you learn the failure.

    How does a robot learn from a teacher? Behavior cloning copies the teacher's action for each observation (T1).
    Here the teacher is a scripted expert: a program that plans every grasp
    (`Expert` in [`tidybot.py`](../../real2sim2real/robots/tidybot.py)).
    It plays one episode for each seed.
    The recorder stores one frame per control tick, {_c["hz"]:.0f} times a second (T2).
    One frame holds these parts
    ([`robot_tidybot.py`](../../real2sim2real/plugins/robot_tidybot.py), the text at the top):

    | Part of a frame | Size |
    |---|---|
    | Exterior camera image | {_c["image"]} x {_c["image"]} x 3 |
    | Wrist camera image | {_c["image"]} x {_c["image"]} x 3 |
    | State: base x, y, heading, 7 arm joints, gripper | {_c["state_dims"]} numbers |
    | Action: the targets, in the same order | {_c["action_dims"]} numbers |
    | Instruction | "{_c["instruction"]}" |

    A failed episode would teach the failure. So the converter keeps only successful episodes
    ([`to_lerobot.py`](../../real2sim2real/policy/to_lerobot.py), function `main`). The recipe:

    1. Play $n$ episodes, one seed each.
    2. Drop every failed episode.
    3. Keep every tick of the rest as one frame.
    4. Count: frames = kept episodes $\times$ ticks per episode.

    The seed matters too. A seed fixes where the objects stand (T3;
    `reset` in [`tidybot.py`](../../real2sim2real/robots/tidybot.py)).
    The recorded expert run used seeds {_m["rec_first_seed"]} to {_m["rec_first_seed"] + _m["rec_episodes"] - 1}.
    The policy test uses seeds from {_c["test_first"]} on
    ([`rollout.py`](../../real2sim2real/policy/rollout.py), the default of `--seeds`). So no test layout is in the data.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    demos = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{kept, on average} &= \note{nn}{\tangle{n}} \cdot \note{pp}{\tangle{p}} \\"
                r"\text{frames} &= \text{kept} \cdot \note{tt}{\tangle{T}}"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 50, "min_value": 10, "max_value": 100, "step": 1, "digits": 0, "color": DATA},
                "p": {"value": 0.9, "min_value": 0.5, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "T": {"value": 140.5, "min_value": 50.0, "max_value": 300.0, "step": 0.5, "digits": 1, "color": MODEL},
            },
            notes={"nn": "episodes the teacher plays", "pp": "share that succeed", "tt": "ticks per episode"},
            theme="light",
        )
    )
    return (demos,)


@app.cell(hide_code=True)
def _(ObservablePlot, demos, mo):
    _n, _p, _T = int(demos.values["n"]), demos.values["p"], demos.values["T"]
    _keep = kept_mask(_n, _p)
    _rows = int(math.ceil(_n / 10))
    _cells = [{"col": int(_i % 10), "row": int(_i // 10), "status": "kept" if _k else "dropped"}
              for _i, _k in enumerate(_keep)]
    grid_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            padding: 0.12,
            marginTop: 6,
            color: { legend: true, domain: ["kept", "dropped"], range: ["#147a68", "#d9d9d9"] },
            x: { axis: null, domain: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] },
            y: { axis: null, domain: rows },
            marks: [ Plot.cell(cells, { x: "col", y: "row", fill: "status" }) ],
        })
        """,
        variables={"cells": _cells, "rows": list(range(_rows))},
        width=330,
        height=16 + 32 * _rows,
    )
    _k = int(_keep.sum())
    _frames = _k * _T
    _hz = recording()["hz"]
    mo.vstack(
        [
            demos,
            grid_plot,
            mo.md(
                rf"""
                Each square is one episode. Teal squares go into the set; gray ones fail and drop out.
                This draw keeps {_k} of {_n} episodes: {_k} $\times$ {_T:.1f} = {_frames:.0f} frames.
                At {_hz:.0f} frames per second that is {_frames / _hz:.0f} s of robot time, or {_frames / _hz / 60:.1f} minutes.
                On average a share $p$ keeps {_n * _p:.1f} episodes, that is {expected_frames(_n, _p, _T):.0f} frames.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    _rec_frames = _m["rec_episodes"] * _m["rec_ticks_mean"]
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Set $p$ to 1. How many squares turn gray?
    2. Lower $p$ to 0.7. Do the kept squares of $p$ = 0.9 stay kept?
    3. Double $T$. What happens to the frames, and to the kept episodes?

    **Observe.** The expert won {_m["rec_successes"]} of {_m["rec_episodes"]} recorded episodes,
    with {_m["rec_ticks_mean"]} ticks on average.
    These episodes hold {_m["rec_episodes"]} $\times$ {_m["rec_ticks_mean"]} = {_rec_frames:.0f} frames:
    {_rec_frames / recording()["hz"]:.1f} s, about {_rec_frames / recording()["hz"] / 60:.1f} minutes of robot time.
    On the held-out seeds {_m["held_first_seed"]} to {_m["held_first_seed"] + _m["held_episodes"] - 1}
    the expert won {_m["held_successes"]} of {_m["held_episodes"]}.
    With step targets in place of the servo ramp, it won {_m["step_successes"]} of {_m["step_episodes"]}.
    There the filter would drop {_m["step_outside_goal"]} episode
    ([`tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json)).

    **Gap check.** The filter keeps good episodes, but it cannot make a weak teacher good.
    A policy also makes errors that the teacher never showed; [compounding error](../learning/01_compounding_error.py)
    explains why they grow. [The scripted teacher](55_scripted_expert.py) shows the teacher's plan in depth.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_data = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_data])
    return (check_data,)


@app.cell(hide_code=True)
def _(check_data, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_data.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = recording()
    mo.md(rf"""
    ## 2. Three baselines, and the pilot

    **Analogy.** A new runner gets a time. Is it good? Compare it with a runner who never trained on this track.
    Then compare it with a runner who trained on a different track.

    A success rate means little alone. We need something to compare with.
    The plan tests three policies on the same held-out seeds.
    All three face the same success rule (`evaluate` in [`tidybot.py`](../../real2sim2real/robots/tidybot.py);
    [`docs/robots.md`](../../real2sim2real/docs/robots.md), "Policy"):

    | Baseline | Trained on | Question it answers |
    |---|---|---|
    | pi05_droid, zero-shot | DROID data of a Franka arm, never our scene | Does a policy from elsewhere work here? |
    | pi0.5 LoRA, this scene | demonstrations of this scene | Do demonstrations of this scene teach the task? |
    | pi0.5 LoRA, other scene | demonstrations of another scene | Does a policy from one scan work in another? |

    Both LoRA policies use the config `pi05_r2s_tidybot_lora`
    ([`openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py), function `lora_config`).
    It puts LoRA on Gemma 2B and on the action expert of pi0.5.

    pi05_droid needs a translation. DROID runs a Franka arm at {_c["droid_hz"]:.0f} Hz
    ([openpi `examples/droid/main.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/droid/main.py), line 23).
    The policy returns a chunk of {_c["droid_chunk"]} actions: 7 joint velocities and a gripper value (line 134).
    Our TidyBot has a Kinova arm and runs at {_c["hz"]:.0f} Hz. The rollout recipe
    ([`rollout.py`](../../real2sim2real/policy/rollout.py), functions `droid_actions` and `episode`):

    1. Send two camera images and the joint angles to the policy.
    2. Get a chunk of {_c["droid_chunk"]} actions back.
    3. Take the first {_c["replan"]} actions.
    4. For each one, add $v / {_c["hz"]:.0f}$ to each joint, then run one 0.1 s tick.
    5. Ask the policy again.

    The base stays where it is. In formulas: $q_{{k+1}} = q_k + v_k\,\Delta t$ with $\Delta t = 1/{_c["hz"]:.0f}$ s.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    clocks = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"q_{k+1} &= q_k + \note{vv}{\tangle{v}} \cdot \Delta t \\"
                r"\Delta t &= 1 / \note{hh}{\tangle{hz}}\ \text{s} \\"
                r"\text{window} &= \note{mm}{\tangle{m}} \cdot \Delta t"
                r"\end{aligned}"
            ),
            parameters={
                "v": {"value": 0.5, "min_value": -1.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": DATA},
                "hz": {"value": 10, "min_value": 5, "max_value": 30, "step": 1, "digits": 0, "color": MODEL},
                "m": {"value": 5, "min_value": 1, "max_value": 10, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"vv": "joint speed from the policy, rad/s", "hh": "our ticks per second",
                   "mm": "actions played per chunk"},
            theme="light",
        )
    )
    return (clocks,)


@app.cell(hide_code=True)
def _(ObservablePlot, clocks, mo):
    _c = recording()
    _v, _hz, _mm = clocks.values["v"], float(clocks.values["hz"]), int(clocks.values["m"])
    _droid = f"DROID clock, {_c['droid_hz']:.0f} Hz"
    _ours = f"our clock, {_hz:.0f} Hz"
    _bars = []
    for _row, _rate, _played in ((_droid, _c["droid_hz"], _c["droid_window"]), (_ours, _hz, _mm)):
        for _k in range(_c["droid_chunk"]):
            _bars.append({"row": _row, "x1": _k / _rate, "x2": (_k + 1) / _rate,
                          "status": "played" if _k < _played else "replaced by a new chunk"})
    time_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 140,
            color: { legend: true, domain: ["played", "replaced by a new chunk"], range: ["#147a68", "#d9d9d9"] },
            x: { label: "time (s)", domain: [0, 2.05], grid: true },
            y: { label: null, domain: [droid, ours] },
            marks: [ Plot.barX(bars, { x1: "x1", x2: "x2", y: "row", fill: "status", inset: 1.5 }) ],
        })
        """,
        variables={"bars": _bars, "droid": _droid, "ours": _ours},
        width=620,
        height=170,
    )
    _path = remap(0.0, [_v] * _mm, _hz)
    mo.vstack(
        [
            clocks,
            time_plot,
            mo.md(
                rf"""
                Each bar is one action of a chunk of {_c["droid_chunk"]}. Teal bars are played; gray bars are dropped
                when the next chunk arrives. Here one action lasts {1.0 / _hz:.3f} s, so {_mm} actions last
                {window_seconds(_mm, _hz):.2f} s. In that window the joint moves {_path[-1]:+.3f} rad,
                {_v / _hz:+.3f} rad per action. The whole chunk would last {window_seconds(_c["droid_chunk"], _hz):.2f} s.
                The DROID example plays {_c["droid_window"]} of the {_c["droid_chunk"]} actions:
                {window_seconds(_c["droid_window"], _c["droid_hz"]):.2f} s.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(clocks, mo):
    _c, _m = recording(), measured()
    _n = _c["test_end"] - _c["test_first"]
    _lo, _hi = wilson(_m["pilot_droid"], _m["pilot_episodes"])
    _lo100, _hi100 = wilson(0, _n)
    _lo50, _hi50 = wilson(_n // 2, _n)
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Set the rate to 15 Hz. How long do {_c["replan"]} actions last now?
    2. Keep 10 Hz and set $m$ to 10. Does the robot ask the policy more or less often?
    3. Make $v$ negative. Which way does the joint move?

    **Observe.** With your numbers the window lasts
    {window_seconds(clocks.values["m"], clocks.values["hz"]):.2f} s.
    Our default of {_c["replan"]} actions at {_c["hz"]:.0f} Hz lasts {window_seconds(_c["replan"], _c["hz"]):.2f} s,
    close to the {window_seconds(_c["droid_window"], _c["droid_hz"]):.2f} s of the DROID example.

    A pilot played {_m["pilot_episodes"]} test episodes with each of two policies:
    pi05_droid zero-shot, and a pilot LoRA run.
    Each won {_m["pilot_droid"]} of {_m["pilot_episodes"]} (`real2sim2real/results/pilot/`).
    The Wilson interval of 0 of {_m["pilot_episodes"]} is {_lo:.0f} to {_hi:.3f}
    ([`rollout.py`](../../real2sim2real/policy/rollout.py), function `wilson`).
    So {_m["pilot_episodes"]} tries cannot tell 0 % from 30 %.
    The full test plays {_n} held-out seeds, {_c["test_first"]} to {_c["test_end"] - 1}, for each policy.
    There, 0 of {_n} would give {_lo100:.0f} to {_hi100:.3f}.
    {_n // 2} of {_n} would give {_lo50:.3f} to {_hi50:.3f}.
    The full test of the first two policies: pi05_droid wins 0 of {_n}. The four LoRA seeds of this scene win
    5, 18, 29 and 10 of {_n} ([`real2sim2real/docs/robots.md`](../../real2sim2real/docs/robots.md), "pi0.5 LoRA policies").
    The success test of these runs did not check that the tin stood upright (a note of that section).

    **Gap check.** The remap fixes the clock and the units only. The Franka and the Kinova arm still differ in shape.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_baselines = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_baselines])
    return (check_baselines,)


@app.cell(hide_code=True)
def _(check_baselines, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_baselines.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: frames on average": mo.md(rf"""
            Why an average? Which episodes fail is chance, so the frame count is chance too.
            Each episode adds $T$ frames when it succeeds, else 0. Its average share is $p\,T$.
            Averages add, so $n$ episodes give $n\,p\,T$ frames on average.
            For $n$ = 50, $p$ = 0.9 and $T$ = 140.5 this is {expected_frames(50, 0.9, 140.5):.0f} frames.
            The test `test_mean_frames_match_monte_carlo` checks it with 20,000 seeded sets.
            """),
            "Derivation: how long a window lasts": mo.md(rf"""
            Why time, not actions? The world moves in seconds, and the policy sees the world only once per window.
            One action lasts $1/\text{{rate}}$ seconds. So $m$ actions last $m/\text{{rate}}$.
            Ours: {window_seconds(5, 10.0):.2f} s. DROID: {window_seconds(8, 15.0):.3f} s.
            The test `test_window_lengths` checks both.
            """),
            "Derivation: the upper end for 0 successes": mo.md(rf"""
            Why a formula for 0? Both pilots of section 2 won nothing, and $k/n = 0$ claims too much.
            Put $\hat p = 0$ into the Wilson formula. The centre and the half-width are both $\tfrac{{z^2/(2n)}}{{1 + z^2/n}}$.
            So the interval is $[0,\ z^2/(n + z^2)]$. For $n$ = 8 and $z$ = 1.96 the upper end is {wilson(0, 8)[1]:.3f}.
            The test `test_wilson_upper_end_for_zero_successes` finds the same end by bisection.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 3. Teach back

            **Teach back.** A friend says: "Our LoRA policy wins 50 of 50 on seeds 0 to 49, so it works."
            Which two questions do you ask? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            First: what does it win on held-out seeds from 1000 on? Seeds 0 to 49 made the demonstrations (T3).
            Second: what do the baselines win on the same seeds, with which intervals?
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread the end of section 1 and section 2.
            For the intervals, read [Evaluation](13_evaluation.py). For LoRA itself, read [LoRA](../post_training/02_lora.py).
            For pi0.5, read [pi0.5 and knowledge insulation](../vla/03_pi05_knowledge_insulation.py).
            [From recorded episodes to a training set](60_lerobot_dataset.py) covers the dataset format and its scale.
            The notebook [pi0.5 in one picture](61_pi05_picture.py) shows the model that learns from it.
            [Flow matching](62_flow_matching_chunk.py) draws its action chunk, and [LoRA](63_lora_small_parts.py) trains it.
            [The closed loop](64_closed_loop_rollout.py) runs the rollout and the DROID rate remap.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 4. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
