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
def code_constants():
    """Constants of the closed-loop test, each with its source.

    hz: CONTROL_HZ, robots/tidybot.py:43. replan: --replan default, policy/rollout.py:136. chunk: action_horizon of
    our LoRA configs, policy/openpi_r2s.py:97. check_every, hold: the success rule of rollout.episode,
    policy/rollout.py:82 (hold_ticks=10) and 100-103. max_ticks_tidybot, max_ticks_g1: MAX_TICKS defaults,
    real2sim2real/slurms/r2s_pi05.sh:35. droid_hz: DROID_HZ, policy/rollout.py:32 (openpi examples/droid/main.py:23).
    rest_speed: TidyBotEnv.evaluate, robots/tidybot.py:622 (speed < 0.02 m/s). goal_r: GOAL_RADIUS_M, tidybot.py:45.
    """
    return {"hz": 10.0, "replan": 5, "chunk": 10, "check_every": 5, "hold": 10, "max_ticks_tidybot": 300,
            "max_ticks_g1": 500, "droid_hz": 15.0, "rest_speed": 0.02, "goal_r": 0.07}


@app.function
def measured():
    """Measured lengths of the teacher's demos, the yardstick of the time budget.

    tb_ticks_mean, tb_ticks_max: real2sim2real/results/tidybot_expert_synthetic.json, recorded_seeds_0_49.ticks_mean
    and the largest recorded_rows[*].ticks. g1_ticks_mean: real2sim2real/results/g1_expert_tabletop_r2s.json,
    recorded_seeds.ticks_mean.
    lora_*, droid_*: the closed-loop runs of this rollout on 100 held-out seeds of the synthetic TidyBot scene,
    real2sim2real/results/pi05_tidybot_main_seed0.json, _seed1.json, _seed2.json, _seed3.json (pi0.5 LoRA, four
    training seeds)
    and real2sim2real/results/pi05_droid_tidybot_main.json (pi05_droid zero-shot): episodes, successes, wilson95.
    """
    return {"tb_ticks_mean": 140.5, "tb_ticks_max": 162, "g1_ticks_mean": 316.76,
            "lora_episodes": 100, "lora_successes": (5, 18, 29, 10),
            "lora_wilson95": ((0.02154336145631356, 0.11175196527208817), (0.11700131654251038, 0.26667536024213084),
                              (0.21014706973984146, 0.38539074940007934), (0.05522854161313613, 0.1743673043676654)),
            "droid_episodes": 100, "droid_successes": 0, "droid_wilson95": (0.0, 0.03699480747600191)}


@app.function
def mean_square_drift(replan, bias, noise):
    """Mean squared error over the replan ticks between two looks. The error grows by bias plus independent noise
    each tick and goes back to 0 at a look: E[e_j^2] = j^2 b^2 + j s^2, averaged over j = 1 .. R."""
    r = replan
    return bias ** 2 * (r + 1) * (2 * r + 1) / 6.0 + noise ** 2 * (r + 1) / 2.0


@app.function
def drift_run(replan, bias, noise, ticks, seed):
    """One seeded run of the drift toy: the error after each tick, and the ticks at which the robot looks."""
    steps = bias + noise * np.random.default_rng(seed).standard_normal(ticks)
    err, e, looks = np.zeros(ticks), 0.0, []
    for t in range(ticks):
        if t % replan == 0:
            e = 0.0
            looks.append(t)
        e += steps[t]
        err[t] = e
    return err, looks


@app.function
def rollout_stop(first_yes, length, hold=10, check_every=5, max_ticks=300):
    """The success rule of rollout.episode (policy/rollout.py:100-103), tick by tick.

    The check says yes on the ticks first_yes .. first_yes + length - 1. Every check_every ticks a yes adds
    check_every to a run counter and a no sets it to 0. The run stops when the counter reaches hold.
    Returns the stop tick, or None when the episode runs to max_ticks."""
    run = 0
    for tick in range(1, max_ticks + 1):
        if tick % check_every == 0:
            yes = first_yes <= tick < first_yes + length
            run = run + check_every if yes else 0
            if run >= hold:
                return tick
    return None


@app.function
def counted_share(length, hold=10, check_every=5):
    """Share of start ticks for which a yes stretch of `length` ticks ends the run early.

    It needs hold / check_every checks in a row, so length must cover that many multiples of check_every:
    clip((length - hold + check_every) / check_every, 0, 1)."""
    return min(1.0, max(0.0, (length - hold + check_every) / check_every))


@app.function
def droid_path(velocity, rate, steps=5):
    """Joint angle after k = 0 .. steps actions when each velocity holds for 1 / rate seconds: k * velocity / rate."""
    return np.arange(steps + 1) * velocity / rate


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How often does our rollout ask the policy server, and how many actions does it run?",
         "When its queue is empty: it keeps 5 of the 10 actions of each chunk, so it looks every 0.5 s."),
        ("Why does looking more often cut the drift?",
         "The error grows between two looks and starts again at each look. The mean square error grows like $R^{2}$ $b^{2}$ + R $s^{2}$."),
        ("When does the rollout stop early with a success?",
         "When two success checks in a row, 5 ticks apart, say yes. Otherwise it runs to its tick budget."),
        ("What does the success check of the pick and place task ask?",
         "The tin is inside the goal disk, resting (slower than 2 cm/s, upright, on the table), released, and nothing fell off."),
        ("How far does one DROID action move our joint, against what DROID meant?",
         "v / 10 instead of v / 15: 1.5 times as far, at the same speed, for 1.5 times as long."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Open loop is blind",
         "Open loop runs a plan without looking. Closed loop looks again after each part and plans anew."),
        ("T2", "Independent variances add",
         "The variance of a sum of independent errors is the sum of their variances."),
        ("T3", "R actions last R over f",
         "At f actions per second, R actions take R / f seconds."),
        ("T4", "Distance is speed times time",
         "A joint that turns at speed v for a time t moves by v t."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("A", "Looking again stops the drift", ["T1", "T2"]),
        ("B", "A success must hold", ["T3"]),
        ("C", "A recipe for another rate", ["T3", "T4"]),
        ("G", "A fair closed-loop test", ["A", "B", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    c = code_constants()
    hz, chunk, rep = c["hz"], c["chunk"], c["replan"]
    v = 0.3
    ours, meant = v / hz, v / c["droid_hz"]
    return [
        ("footing", "A robot runs a plan for 5 steps and never looks at the world. What kind of control is that?",
         "Open loop", ["Closed loop", "Feedback control"],
         "It never looks, so nothing feeds back (T1). Closed loop and feedback control both mean that it looks. "
         "If this was new, read [PID control](../robotics/14_pid_control.py), section 1."),
        ("footing", "Two independent errors have variances 4 and 1. What is the variance of their sum?",
         f"{4 + 1}", [f"{math.sqrt(4) + math.sqrt(1):.0f}", f"{(math.sqrt(4) + math.sqrt(1)) ** 2:.0f}", "2.5"],
         "Variances of independent errors add (T2): 4 + 1. Adding the standard deviations, 2 + 1, is the trap. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", f"A chunk holds {chunk} actions at {hz:.0f} Hz. How long does it last?",
         f"{chunk / hz:.0f} s", [f"{1 / hz:.1f} s", f"{chunk:.0f} s", f"{chunk * hz:.0f} s"],
         f"R / f = {chunk} / {hz:.0f} (T3). {1 / hz:.1f} s is one action only. "
         "If this was new, read [demos to policy](12_demos_to_policy.py), section 2."),
        (1, "With bias only, the error before the next look is b for R = 1. What is it for R = 4?",
         "4 b", ["2 b", "16 b", "1 b"],
         "A bias adds the same amount at every tick, so after 4 ticks it is 4 b. "
         "2 b is how independent noise grows: like the square root of the ticks (T2)."),
        (1, f"You look after every tick instead of every {rep}. What does it cost?",
         f"{rep} times as many queries", [f"{rep} times as much drift", "No extra cost", "Half as many queries"],
         f"Every look asks the policy server once. Looking every tick makes {rep} times as many requests, "
         "and each one takes time on the GPU. The drift goes down, not up."),
        (2, f"The check says yes for 7 ticks in a row. Checks run every {c['check_every']} ticks; two must say yes. "
            "Is it counted?",
         "For some start ticks", ["For every start tick", "For no start tick"],
         f"7 ticks hold two multiples of {c['check_every']} for {counted_share(7) * 5:.0f} of 5 start ticks: "
         f"a share of {counted_share(7):.1f}. From 10 ticks on it is always counted."),
        (2, "A tin slides through the goal disk at 0.05 m/s. What does the success check say while it is inside?",
         "It says no", ["It says yes", "It says yes at the first check only"],
         f"Resting needs a speed below {c['rest_speed']:.2f} m/s (robots/tidybot.py). "
         "Inside the disk is not enough: the check also asks for rest, release and an upright tin."),
        (3, f"DROID sends {v} rad/s for one action. How far does our TidyBot joint move for that action?",
         f"{ours:.3f} rad", [f"{meant:.3f} rad", f"{v:.3f} rad", f"{ours * c['droid_hz'] / hz:.3f} rad"],
         f"Our rollout holds each velocity for one tick of 1 / {hz:.0f} s: {v} / {hz:.0f} = {ours:.3f} rad. "
         f"{meant:.3f} rad is what DROID meant at {c['droid_hz']:.0f} Hz. {ours * c['droid_hz'] / hz:.3f} rad "
         "applies the ratio of the rates twice."),
        (3, "Over the 5 played actions, how far does our arm turn compared with DROID's plan?",
         f"{c['droid_hz'] / hz:.1f} times as far", ["The same distance", "Two thirds as far", "Twice as far"],
         f"Each action lasts 1 / {hz:.0f} s instead of 1 / {c['droid_hz']:.0f} s at the same speed (T4): "
         f"{c['droid_hz'] / hz:.1f} times as long, so {c['droid_hz'] / hz:.1f} times as far."),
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


# flow figure: begin (generated by interactive_math/real2sim2real/robot_policy_flows.py, do not edit)
@app.function
def flow_svg():
    """The tile flow picture of this notebook (shared/flow_figure.py style)."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 110 970 338" width="100%" style="max-width:970px;height:auto" role="img" aria-labelledby="r2s64-loop-title r2s64-loop-desc">
<title id="r2s64-loop-title">Look, act, look again</title>
<desc id="r2s64-loop-desc">The robot sends two images and its state to the policy server. The answer is a chunk of 10 actions. The robot runs 5 of them, checks for success and looks again. The run ends early only after two success checks in a row, 5 ticks apart.</desc>
<defs><marker id="r2s64-loop-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect y="110" width="100%" height="100%" fill="#ffffff"/>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s64-loop-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s64-loop-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s64-loop-head)"/>
<path d="M845 350.0 V398.0 Q845 408.0 835 408.0 H135 Q125 408.0 125 398.0 V350.0" fill="none" stroke="#1b1b1b" stroke-width="3" stroke-dasharray="10 7" marker-end="url(#r2s64-loop-head)"/>
<rect x="420.0" y="392.0" width="130.0" height="32" fill="#ffffff"/>
<text x="485.0" y="414.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-style="italic" fill="#1b1b1b" text-anchor="middle">look again</text>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"><path d="M8 50 C26 22 74 22 92 50 C74 78 26 78 8 50 Z"/><circle cx="50" cy="50" r="14"/></g><circle cx="50" cy="50" r="6" fill="#fff"/></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Look</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">2 images, state</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g stroke="#fff" stroke-width="3" stroke-linecap="round"><line x1="16" y1="26" x2="50" y2="16"/><line x1="16" y1="26" x2="50" y2="38"/><line x1="16" y1="26" x2="50" y2="62"/><line x1="16" y1="26" x2="50" y2="84"/><line x1="16" y1="50" x2="50" y2="16"/><line x1="16" y1="50" x2="50" y2="38"/><line x1="16" y1="50" x2="50" y2="62"/><line x1="16" y1="50" x2="50" y2="84"/><line x1="16" y1="74" x2="50" y2="16"/><line x1="16" y1="74" x2="50" y2="38"/><line x1="16" y1="74" x2="50" y2="62"/><line x1="16" y1="74" x2="50" y2="84"/><line x1="50" y1="16" x2="84" y2="36"/><line x1="50" y1="16" x2="84" y2="64"/><line x1="50" y1="38" x2="84" y2="36"/><line x1="50" y1="38" x2="84" y2="64"/><line x1="50" y1="62" x2="84" y2="36"/><line x1="50" y1="62" x2="84" y2="64"/><line x1="50" y1="84" x2="84" y2="36"/><line x1="50" y1="84" x2="84" y2="64"/></g><g fill="#fff"><circle cx="16" cy="26" r="8"/><circle cx="16" cy="50" r="8"/><circle cx="16" cy="74" r="8"/><circle cx="50" cy="16" r="8"/><circle cx="50" cy="38" r="8"/><circle cx="50" cy="62" r="8"/><circle cx="50" cy="84" r="8"/><circle cx="84" cy="36" r="8"/><circle cx="84" cy="64" r="8"/></g></g>
<g transform="translate(401.0 230.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Ask</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">policy server</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 90 H62 M24 90 V80 H52 V90"/><path d="M38 80 V66 L26 38 L66 20"/><circle cx="38" cy="66" r="6" fill="#fff"/><circle cx="26" cy="38" r="6" fill="#fff"/><path d="M66 20 L76 16 M84 6 L74 10 L80 26 L90 22"/></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Act</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">5 of 10 steps</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M50 8 L86 20 V48 C86 70 70 86 50 94 C30 86 14 70 14 48 V20 Z" fill="#fff"/><path d="M34 50 L46 62 L68 38" stroke="#f2b200" stroke-width="8"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Check</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">two yes in a row</text>
</svg>
"""
# flow figure: end


@app.function
def test_drift_with_one_tick_matches_the_closed_form():
    # R = 1: the error after one tick is b + s xi, so its mean square is b^2 + s^2 exactly (T2).
    for b, s in [(1.0, 2.0), (0.0, 1.0), (0.5, 0.0)]:
        assert abs(mean_square_drift(1, b, s) - (b * b + s * s)) < 1e-12
    # The average of j^2 b^2 + j s^2 over j = 1 .. R, summed term by term.
    for r in (2, 5, 10):
        direct = np.mean([j * j * 0.7 ** 2 + j * 1.3 ** 2 for j in range(1, r + 1)])
        assert abs(mean_square_drift(r, 0.7, 1.3) - direct) < 1e-12


@app.function
def test_drift_by_sampling():
    # 200,000 seeded ticks with R = 5, b = 1, s = 2: the mean of e^2 has a relative standard error near 0.5 %.
    # A tolerance of 3 % is about 6 standard errors: a correct closed form fails with a probability below 1e-8.
    err, _ = drift_run(5, 1.0, 2.0, 200_000, seed=64)
    assert abs(np.mean(err ** 2) / mean_square_drift(5, 1.0, 2.0) - 1.0) < 0.03


@app.function
def test_counted_share_against_the_tick_rule():
    # Run the rollout rule tick by tick for every start tick in one period of the checks and count early stops.
    for hold in (5, 10, 15):
        for length in range(1, 25):
            stops = [rollout_stop(50 + s, length, hold=hold) is not None for s in range(5)]
            assert abs(sum(stops) / 5 - counted_share(length, hold)) < 1e-12


@app.function
def test_stop_tick_of_a_long_yes():
    # A yes from tick 23 on: the checks at 25 and 30 say yes, so the run stops at 30. A yes of ticks 23 to 28
    # covers only the check at 25: no stop.
    assert rollout_stop(23, 100) == 30
    assert rollout_stop(23, 6) is None
    assert rollout_stop(25, 6) == 30


@app.function
def test_droid_path_by_summing_steps():
    # Sum the per-action moves one by one, as rollout.droid_actions does (q <- q + v / hz), against k v / hz.
    v, q = 0.3, 0.0
    for k in range(1, 6):
        q = q + v / 10.0
        assert abs(q - droid_path(v, 10.0)[k]) < 1e-12
    assert abs(droid_path(v, 10.0)[-1] / droid_path(v, 15.0)[-1] - 1.5) < 1e-12


@app.function
def test_tick_budget_covers_the_teacher():
    # The rollout budget against the measured length of the teacher's demos.
    c, m = code_constants(), measured()
    assert c["max_ticks_tidybot"] > m["tb_ticks_max"] and c["max_ticks_g1"] > m["g1_ticks_mean"]


@app.function
def test_policy_counts_match_their_intervals():
    # Wilson 95 % bounds recomputed from the counts of measured() with z = 1.96 (policy/rollout.py wilson),
    # against the bounds of the results files.
    m, z = measured(), 1.96

    def wilson(k, n):
        p = k / n
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return c - h, c + h
    for k, w in zip(m["lora_successes"], m["lora_wilson95"]):
        assert np.allclose(wilson(k, m["lora_episodes"]), w, atol=1e-9)
    assert np.allclose(wilson(m["droid_successes"], m["droid_episodes"]), m["droid_wilson95"], atol=1e-9)


@app.function
def test_quiz_answers():
    c = code_constants()
    # Bias only: after 4 ticks without a look the error is 4 b; the mean square of the 4 ticks is b^2 (1+4+9+16)/4.
    err, _ = drift_run(4, 1.0, 0.0, 4, seed=0)
    assert abs(mean_square_drift(4, 1.0, 0.0) - 30.0 / 4.0) < 1e-12
    assert abs(err[-1] - 4.0) < 1e-12
    assert abs(counted_share(7) - 0.4) < 1e-12 and counted_share(10) == 1.0 and counted_share(5) == 0.0
    assert abs(0.3 / c["hz"] - 0.03) < 1e-12 and abs(0.3 / c["droid_hz"] - 0.02) < 1e-12
    assert 0.05 >= c["rest_speed"]


@app.function
def test_flow_figure_is_current():
    # flow_svg() must equal a fresh render of its spec in robot_policy_flows.py (same folder).
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).resolve().parent / "robot_policy_flows.py"
    if not path.exists():
        return
    spec = importlib.util.spec_from_file_location("robot_policy_flows", path)
    flows = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flows)
    assert flows.svg("64_closed_loop_rollout") == flow_svg()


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
    _c = code_constants()
    mo.vstack(
        [
            mo.md(rf"""
            # The closed loop: look, act, look again, and count only real successes

            **Analogy.** Walk a few steps with your eyes closed, then open them. You have drifted a little.
            You correct, close your eyes again, and walk on. A waiter with a full tray looks every few steps for the same reason.

            We test a trained policy on the simulated robot, in the loop. The robot sends what it sees to a policy server.
            It gets a chunk of {_c["chunk"]} actions back and runs {_c["replan"]} of them. Then it looks again.
            This notebook shows why it looks again, when a success counts, and what a borrowed policy needs.
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. Orange is where each loop starts: the robot looks.
            The yellow tiles run in every loop; the chip marks the GPU. The dashed arrow closes the loop.

            | Where this idea lives in the repository | File |
            |---|---|
            | The closed-loop test: queue, success rule, DROID remap | [`real2sim2real/policy/rollout.py`](../../real2sim2real/policy/rollout.py) |
            | The robot step, the same servo ramp as in the demos | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), `TidyBotEnv` |
            | The policy server and the chunk length | [`real2sim2real/policy/openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py) |
            | The run script: tick budget, seeds | [`real2sim2real/slurms/r2s_pi05.sh`](../../real2sim2real/slurms/r2s_pi05.sh) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [Evaluation](13_evaluation.py) | how many test runs, and the interval of a success count |
            | [Success-rate intervals](../learning/04_success_rate_intervals.py) | the Wilson interval in depth |
            | [Flow matching](62_flow_matching_chunk.py) | how pi0.5 draws a chunk of actions |
            | [The scripted teacher](55_scripted_expert.py) | the demos that set the yardstick |

            Notation: $R$ actions run between two looks, $f$ actions per second, $b$ a bias, $s$ a noise size.
            """),
        ]
    )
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
    ## 1. Why the robot looks again

    A chunk is a short plan. While the robot runs it without looking, it runs open loop (T1).
    Small errors pile up: a steady **bias** (the same small mistake every tick) and noise.
    Each tick adds an independent bit of noise, so the variances add (T2).
    When the robot looks again, the new chunk starts from the true position of the hand.
    How does the error depend on $R$, the number of actions between two looks?

    **Analogy.** Carry a full tray across a room. Look down every step, and the tray stays level.
    Look only every ten steps, and the tea spills before you notice.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, drift_widget, mo):
    _v = drift_widget.values
    _r = int(_v["R"])
    _err, _looks = drift_run(_r, _v["b"], _v["s"], 60, seed=7)
    _rows = [{"t": _t + 1, "e": float(_e)} for _t, _e in enumerate(_err)]
    drift_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "tick", domain: [0, 60] },
            y: { label: "hand error (mm)", grid: true },
            marks: [
                Plot.ruleX(looks, { stroke: "#147a68", strokeDasharray: "3,3" }),
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(rows, { x: "t", y: "e", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(rows, { x: "t", y: "e", fill: "#b45b1b", r: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "looks": [_t for _t in _looks]},
        width=380,
        height=260,
    )
    _curve = [{"R": _j, "rms": math.sqrt(mean_square_drift(_j, _v["b"], _v["s"]))} for _j in range(1, 11)]
    rms_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "actions between two looks R", domain: [1, 10] },
            y: { label: "typical error (mm)", grid: true, zero: true },
            marks: [
                Plot.line(curve, { x: "R", y: "rms", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(curve.filter(d => d.R === now), { x: "R", y: "rms", fill: "#b45b1b", r: 5 }),
            ],
        })
        """,
        variables={"curve": _curve, "now": _r},
        width=260,
        height=260,
    )
    mo.vstack(
        [
            mo.hstack([drift_plot, rms_plot], justify="start", gap=1),
            mo.md("Left: the error of one seeded run over 60 ticks. A dashed teal line marks each look; "
                  "the error starts again from 0 there. Right: the typical error (the root of the mean square) "
                  "for each $R$; the dot is your $R$."),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, as the rollout runs it:

    1. When the queue of actions is empty, render both cameras and read the state.
    2. Send them with the instruction to the policy server.
    3. Keep the first $R$ actions of the chunk in the queue.
    4. Run one action per tick until the queue is empty. Then start again at step 1.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    drift_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\overline{e^2} &= \note{b}{\tangle{b}}^2 \cdot \frac{(R+1)(2R+1)}{6} + \note{s}{\tangle{s}}^2 \cdot \frac{R+1}{2} \\[6pt]"
                r"R &= \note{R}{\tangle{R}}"
                r"\end{aligned}"
            ),
            parameters={
                "b": {"value": 1.0, "min_value": 0.0, "max_value": 5.0, "step": 0.1, "digits": 1, "color": STATE},
                "s": {"value": 2.0, "min_value": 0.0, "max_value": 6.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "R": {"value": code_constants()["replan"], "min_value": 1, "max_value": 10, "step": 1, "digits": 0,
                      "color": MODEL},
            },
            notes={"b": "bias per tick in mm", "s": "noise per tick in mm", "R": "actions between two looks"},
            theme="light",
        )
    )
    return (drift_widget,)


@app.cell(hide_code=True)
def _(drift_widget, mo):
    _v = drift_widget.values
    _c = code_constants()
    _r = int(_v["R"])
    drift_rms = math.sqrt(mean_square_drift(_r, _v["b"], _v["s"]))
    drift_queries = math.ceil(_c["max_ticks_tidybot"] / _r)
    mo.vstack(
        [
            drift_widget,
            mo.md(
                rf"""
                With $R = {_r}$ the typical error is ${drift_rms:.2f}$ mm. The robot looks every {_r / _c["hz"]:.1f} s.
                In {_c["max_ticks_tidybot"]} ticks it asks the server {drift_queries} times.
                """
            ),
        ],
        gap=0.6,
    )
    return drift_queries, drift_rms


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    mo.md(rf"""
    Our rollout works this way. `episode` asks the server only when its queue is empty.
    It keeps the first {_c["replan"]} actions ([`policy/rollout.py:87`](../../real2sim2real/policy/rollout.py), lines 87 to 94).
    Our LoRA policies return chunks of {_c["chunk"]} actions ([`policy/openpi_r2s.py:97`](../../real2sim2real/policy/openpi_r2s.py)).
    So the robot looks every {_c["replan"] / _c["hz"]:.1f} s.
    Every action goes through `TidyBotEnv.step`, with the same servo ramp as in the demos
    ([`robots/tidybot.py:503`](../../real2sim2real/robots/tidybot.py)).
    The run gets {_c["max_ticks_tidybot"]} ticks on the TidyBot and {_c["max_ticks_g1"]} on the G1
    ([`real2sim2real/slurms/r2s_pi05.sh:35`](../../real2sim2real/slurms/r2s_pi05.sh)).
    On the TidyBot the teacher needed {_m["tb_ticks_mean"]} ticks on average and {_m["tb_ticks_max"]} at most.
    On the G1 it needed {_m["g1_ticks_mean"]} on average
    ([`results/tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json),
    [`results/g1_expert_tabletop_r2s.json`](../../real2sim2real/results/g1_expert_tabletop_r2s.json)).

    **Do.** Predict first, then drag to check:

    1. Set the noise $s$ to 0. How does the typical error grow with $R$ now?
    2. Set the bias $b$ to 0. Does the error still grow with $R$? Faster or slower?
    3. Set $R = 1$. What do you pay for the smallest error?
    """)
    return


@app.cell(hide_code=True)
def _(drift_queries, drift_rms, mo):
    mo.md(rf"""
    **Observe.** Now the typical error is {drift_rms:.2f} mm, with {drift_queries} questions to the server per run.
    A bias grows with $R$, so its square grows like $R^2$. Noise grows with the square root of $R$.
    A smaller $R$ costs more queries; each one takes time on the GPU.

    **Gap check.** In the toy a look removes the whole error. A real policy can misjudge what it sees, so some error stays.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_drift = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_drift])
    return (check_drift,)


@app.cell(hide_code=True)
def _(check_drift, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_drift.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    ## 2. A success must hold

    When is a run a success? The check asks four things. The tin lies inside the goal disk.
    It rests: slower than {_c["rest_speed"]:.2f} m/s, upright, on the table. The gripper has let go.
    No other object fell off the table.
    But a check can flicker: a tin that bounces can look still for one moment.
    So the rollout checks every {_c["check_every"]} ticks, a time of {_c["check_every"] / _c["hz"]:.1f} s (T3).
    It stops early only after two checks in a row say yes.

    **Analogy.** A referee counts a goal only when the ball stays over the line.
    A ball that touches the line and bounces back out does not count.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, hold_widget, mo):
    _v = hold_widget.values
    _c = code_constants()
    _d, _s, _h = int(_v["d"]), int(_v["t0"]), int(_v["h"])
    hold_stop = rollout_stop(_s, _d, hold=_h, check_every=_c["check_every"])
    _ticks = list(range(1, 41))
    _yes = [{"x1": _s - 0.5, "x2": min(_s + _d, 41) - 0.5, "y": "yes stretch"}]
    _checks = [{"t": _t, "y": "checks", "ok": "yes" if _s <= _t < _s + _d else "no"}
               for _t in _ticks if _t % _c["check_every"] == 0]
    tick_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 90,
            x: { label: "tick", domain: [0, 41], grid: true },
            y: { type: "band", label: null, domain: ["yes stretch", "checks"] },
            color: { domain: ["yes", "no"], range: ["#147a68", "#b45b1b"], legend: true },
            marks: [
                Plot.barX(yes, { x1: "x1", x2: "x2", y: "y", fill: "#147a68", fillOpacity: 0.5 }),
                Plot.dot(checks, { x: "t", y: "y", fill: "ok", r: 7 }),
                Plot.ruleX(stop, { stroke: "#222222", strokeWidth: 3 }),
            ],
        })
        """,
        variables={"yes": _yes, "checks": _checks, "stop": [hold_stop] if hold_stop is not None and hold_stop <= 40 else []},
        width=420,
        height=170,
    )
    _curve = [{"d": _j, "p": counted_share(_j, _h, _c["check_every"])} for _j in range(0, 26)]
    share_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "yes stretch in ticks", domain: [0, 25] },
            y: { label: "share counted", domain: [0, 1.05], grid: true },
            marks: [
                Plot.line(curve, { x: "d", y: "p", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(curve.filter(c => c.d === now), { x: "d", y: "p", fill: "#a23b78", r: 5 }),
            ],
        })
        """,
        variables={"curve": _curve, "now": _d},
        width=240,
        height=220,
    )
    mo.vstack(
        [
            mo.hstack([tick_plot, share_plot], justify="start", gap=1),
            mo.md("Left: the ticks of one run. The shaded bar is the yes stretch. Each dot is a check: teal yes, orange no. "
                  "A black line marks the early stop. Right: the share of start ticks for which a stretch of this length "
                  "ends the run early."),
        ],
        gap=0.6,
    )
    return (hold_stop,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, as the rollout runs it:

    1. After every fifth tick, run the success check.
    2. A yes adds 5 to a counter. A no sets the counter back to 0.
    3. When the counter reaches 10, stop the run: two checks in a row said yes.
    4. The score is the check at the stop, or at the last tick of the budget.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    hold_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"P_{\text{counted}} &= \mathrm{clip}\Big(\frac{\note{d}{\tangle{d}} - \note{h}{\tangle{h}} + 5}{5},\ 0,\ 1\Big) \\[6pt]"
                r"t_{\text{first yes}} &= \note{t0}{\tangle{t0}}"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 7, "min_value": 1, "max_value": 25, "step": 1, "digits": 0, "color": DATA},
                "h": {"value": code_constants()["hold"], "min_value": 5, "max_value": 20, "step": 5, "digits": 0,
                      "color": MODEL},
                "t0": {"value": 9, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"d": "yes stretch in ticks", "h": "hold ticks of the rule", "t0": "first tick that says yes"},
            theme="light",
        )
    )
    return (hold_widget,)


@app.cell(hide_code=True)
def _(hold_stop, hold_widget, mo):
    _v = hold_widget.values
    _c = code_constants()
    _d, _h, _s = int(_v["d"]), int(_v["h"]), int(_v["t0"])
    _share = counted_share(_d, _h, _c["check_every"])
    _this = (f"This stretch ends the run at tick {hold_stop}." if hold_stop is not None
             else "This stretch does not end the run: the episode goes on.")
    mo.vstack(
        [
            hold_widget,
            mo.md(
                rf"""
                A yes of {_d} ticks ends the run early for a share of ${_share:.1f}$ of the start ticks.
                It needs {_h // _c["check_every"]} checks in a row. {_this}
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    _slide = 2 * _c["goal_r"] / _c["rest_speed"]
    mo.md(rf"""
    Our rollout uses this rule. Every {_c["check_every"]} ticks it adds {_c["check_every"]} to `ok_run` on a yes.
    A no resets it. At {_c["hold"]} the run stops ([`policy/rollout.py:100`](../../real2sim2real/policy/rollout.py), lines 100 to 103).
    The success check itself is `TidyBotEnv.evaluate` ([`robots/tidybot.py:609`](../../real2sim2real/robots/tidybot.py)).
    The G1 check adds one more condition: the robot did not fall ([`robots/g1.py:633`](../../real2sim2real/robots/g1.py)).
    A resting tin must be slower than {_c["rest_speed"]:.2f} m/s.
    At that speed, a slide straight through the disk takes {_slide:.0f} s: far longer than the hold.

    **Do.** Predict first, then drag to check:

    1. Set $d = 5$. Can any start tick end the run?
    2. Set $d = 10$ and move the first yes tick. Does the run always stop?
    3. Raise $h$ to 15. How long must a yes last now to count for sure?
    """)
    return


@app.cell(hide_code=True)
def _(hold_widget, mo):
    _v = hold_widget.values
    _c = code_constants()
    _sure = int(_v["h"])
    mo.md(rf"""
    **Observe.** With $h = {_sure}$, a yes of {_sure} ticks or more always counts, and {_sure - _c["check_every"]} or fewer never does.
    Between the two, the start tick decides. So a short flicker of yes cannot end a run as a success.

    **Gap check.** If no stop comes, the score is the check at the last tick, with no hold.
    A tin that happens to rest in the disk at that tick counts.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_hold = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_hold])
    return (check_hold,)


@app.cell(hide_code=True)
def _(check_hold, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_hold.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    ## 3. A recipe written for another kitchen

    We also test a policy that never saw our robot: the published pi05_droid.
    It learned from [DROID](https://droid-dataset.github.io/), a large set of demos on a Franka arm.
    It returns joint **velocities** (how fast each joint should turn) for a loop of {_c["droid_hz"]:.0f} actions per second.
    Our robot runs {_c["hz"]:.0f} actions per second. How far does one action move our joint?
    A turn at speed $v$ for a time $t$ moves by $v\,t$ (T4).

    **Analogy.** A coach calls a new move every two seconds: "run left", "run right".
    Play the calls back slower, one every three seconds. You run at the same speed,
    but each move now carries you farther.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, droid_widget, mo):
    _v = droid_widget.values
    _meant = droid_path(_v["v"], _v["fs"])
    _ours = droid_path(_v["v"], _v["fo"])
    _rows = ([{"k": _k, "q": float(_q), "who": "as DROID meant"} for _k, _q in enumerate(_meant)]
             + [{"k": _k, "q": float(_q), "who": "our rollout"} for _k, _q in enumerate(_ours)])
    path_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "actions played", domain: [0, 5] },
            y: { label: "joint turn (rad)", grid: true, zero: true },
            color: { domain: ["as DROID meant", "our rollout"], range: ["#444444", "#246bce"], legend: true },
            marks: [
                Plot.line(rows, { x: "k", y: "q", stroke: "who", strokeWidth: 2 }),
                Plot.dot(rows, { x: "k", y: "q", fill: "who", r: 3 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=520,
        height=260,
    )
    mo.vstack(
        [
            path_plot,
            mo.md("The joint turn after each of the 5 played actions, for one steady velocity. "
                  "Gray: one action per DROID tick. Blue: one action per tick of our robot."),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, as the rollout runs it:

    1. Send the two images, the 7 arm joints and the gripper to pi05_droid.
    2. Keep the first 5 actions of the answer.
    3. For each action, add velocity divided by our rate to the joint targets.
    4. Map the gripper value from 0 to 1 onto 0 to 255. Keep the base where it is.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    _c = code_constants()
    droid_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\Delta q_{\text{meant}} &= \note{v}{\tangle{v}} / \note{fs}{\tangle{fs}} \\[6pt]"
                r"\Delta q_{\text{ours}} &= v / \note{fo}{\tangle{fo}}"
                r"\end{aligned}"
            ),
            parameters={
                "v": {"value": 0.3, "min_value": -1.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": STATE},
                "fs": {"value": _c["droid_hz"], "min_value": 5, "max_value": 30, "step": 1, "digits": 0, "color": MODEL},
                "fo": {"value": _c["hz"], "min_value": 5, "max_value": 30, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"v": "joint speed in rad/s", "fs": "rate DROID was made for", "fo": "rate of our robot"},
            theme="light",
        )
    )
    return (droid_widget,)


@app.cell(hide_code=True)
def _(droid_widget, mo):
    _v = droid_widget.values
    droid_ratio = _v["fs"] / _v["fo"]
    mo.vstack(
        [
            droid_widget,
            mo.md(
                rf"""
                One action moves ${_v["v"] / _v["fs"]:+.3f}$ rad as DROID meant and ${_v["v"] / _v["fo"]:+.3f}$ rad on our robot:
                {droid_ratio:.2f} times as far. The 5 played actions last {5 / _v["fs"]:.2f} s on DROID and {5 / _v["fo"]:.2f} s here.
                """
            ),
        ],
        gap=0.6,
    )
    return (droid_ratio,)


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    Our rollout does exactly this. `droid_actions` adds each velocity divided by {_c["hz"]:.0f}
    to the arm targets ([`policy/rollout.py:49`](../../real2sim2real/policy/rollout.py), lines 49 to 58).
    The base keeps its pose, and the gripper value goes from 0..1 to 0..255 (line 57).
    `DROID_HZ` = {_c["droid_hz"]:.0f} names the rate of the DROID example (line 32).
    The window of played actions in time, against the DROID example, is in [demos to policy](12_demos_to_policy.py).

    **Do.** Predict first, then drag to check:

    1. Set our rate equal to the DROID rate. What happens to the two lines?
    2. Make $v$ negative. Does the ratio change?
    3. Halve our rate. How far does one action go now?
    """)
    return


@app.cell(hide_code=True)
def _(droid_ratio, mo):
    _m = measured()
    _lora = ", ".join(f"{k}" for k in _m["lora_successes"][:-1]) + f" and {_m['lora_successes'][-1]} of {_m['lora_episodes']}"
    mo.md(rf"""
    **Observe.** The ratio is {droid_ratio:.2f} for every speed: it depends only on the two rates.
    The joint speed stays the same. Each action lasts longer, so the arm turns farther per action.

    **Gap check.** This baseline is a zero-shot remap, not a tuned controller.

    Our runs of this loop in simulation, on 100 new seeds each, give these counts.
    The remapped pi05_droid succeeded in {_m["droid_successes"]} of {_m["droid_episodes"]}
    (Wilson 95 % interval up to {_m["droid_wilson95"][1]:.3f}).
    Our pi0.5 LoRA policies, trained on the teacher's demos, succeeded in {_lora}.
    The four numbers come from four training seeds. Their spread is part of the result
    ([`results/pi05_tidybot_main_seed0.json`](../../real2sim2real/results/pi05_tidybot_main_seed0.json) and the files beside it).
    In the LoRA runs the check could not tell a standing tin from one on its head.
    See [`docs/robots.md`](../../real2sim2real/docs/robots.md), "pi0.5 LoRA policies".
    [Evaluation](13_evaluation.py) shows how to read such counts with their intervals.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_droid = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_droid])
    return (check_droid,)


@app.cell(hide_code=True)
def _(check_droid, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_droid.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the mean square drift": mo.md(r"""
            Why a sum? After $j$ ticks without a look, the error is $j\,b$ plus $j$ independent noise steps.
            The bias part does not change from run to run, so its square is $j^2 b^2$. The noise part has variance $j\,s^2$ (T2).
            The mean square is the sum: $j^2 b^2 + j\,s^2$.
            Average over $j = 1 \dots R$ with $\sum j = R(R+1)/2$ and $\sum j^2 = R(R+1)(2R+1)/6$.
            The tests `test_drift_with_one_tick_matches_the_closed_form` and `test_drift_by_sampling` check it.
            """),
            "Derivation: which yes stretches count": mo.md(r"""
            Why count multiples of 5? The check runs only at ticks that are multiples of 5.
            Two yes checks in a row need two multiples of 5 inside the stretch.
            A stretch of $d$ ticks holds either $\lfloor d/5 \rfloor$ or $\lceil d/5 \rceil$ of them, by its start.
            For $5 < d < 10$, exactly $d - 5$ of the 5 possible starts give two: a share of $(d-5)/5$.
            The test `test_counted_share_against_the_tick_rule` runs the rollout rule tick by tick.
            """),
            "Derivation: the remap ratio": mo.md(r"""
            Why a ratio of rates? One action holds the speed $v$ for one tick: $1/f$ seconds.
            So one action turns the joint by $v/f$ (T4). DROID meant $v/15$; our rollout gives $v/10$.
            The ratio is $(v/10)/(v/15) = 15/10$: the speed cancels.
            The test `test_droid_path_by_summing_steps` adds the moves one by one, as the rollout does.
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

            **Teach back.** The rollout looks again after 5 of the 10 actions. Why not after all 10, or after each one?
            Use T1 and T2. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Between two looks the robot runs open loop, and its error grows (T1).
            A bias grows with the number of actions, noise with its square root (T2).
            Looking after every action keeps the error smallest, but asks the server 10 times as often as a full chunk.
            Looking after 5 halves the open-loop stretch of a full chunk and still keeps the queries few.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation "the mean square drift".
            Then read [compounding error](../learning/01_compounding_error.py).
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
