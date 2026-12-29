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
    """Constants of the scripted teachers, each with its source line in real2sim2real/robots/.

    hz: CONTROL_HZ, tidybot.py:43. image: IMAGE_SIZE, tidybot.py:44 and g1.py:57. goal_r: GOAL_RADIUS_M,
    tidybot.py:45. omega: Expert.ANGULAR_SPEED, tidybot.py:722. close_step, grip_force: tidybot.py:723-724.
    settle: tidybot.py:878. squeeze_wait: tidybot.py:892. open_ramp, open_wait: tidybot.py:933-935.
    rest: tidybot.py:938. descend_m: pre = grip - 0.10 * approach axis, tidybot.py:762.
    lift_m: Task.lift_m default, tidybot.py:415. place_gap_m: tidybot.py:765. retreat_back_m, retreat_up_m:
    tidybot.py:766. speeds and holds: the Segment(...) calls of Expert.run, tidybot.py:883-937.
    tb_fovy: tidybot.py:277; tb_dist: np.arange(1.1, 0.5, -0.1), tidybot.py:287; tb_rise: tidybot.py:290.
    g1_fovy, g1_dist: g1.py:200; g1_rise, g1_lift: g1.py:212.
    """
    return {
        "hz": 10.0, "image": 224, "goal_r": 0.07, "omega": 1.0, "close_step": 40.0, "grip_force": 20.0,
        "settle": 5, "squeeze_wait": 3, "open_ramp": 3, "open_wait": 5, "rest": 10,
        "descend_m": 0.10, "lift_m": 0.12, "place_gap_m": 0.006, "retreat_back_m": 0.10, "retreat_up_m": 0.05,
        "speeds": {"approach": 0.25, "descend": 0.06, "lift": 0.06, "carry": 0.20, "lower": 0.05, "retreat": 0.15},
        "holds": {"approach": 0, "descend": 2, "lift": 2, "carry": 2, "lower": 1, "retreat": 0},
        "tb_fovy": 60.0, "tb_dist": (1.1, 0.6), "tb_rise": 0.6,
        "g1_fovy": 70.0, "g1_dist": 1.5, "g1_rise": 0.65, "g1_lift": 0.15,
    }


@app.function
def measured():
    """Measured numbers. Sources:

    tb_*: real2sim2real/results/tidybot_expert_synthetic.json: recorded_seeds_0_49.episodes, .ticks_mean;
    tb_ticks_min / tb_ticks_max = min / max of recorded_rows[*].ticks; tb_goal_seed0_m = recorded_rows[0].goal_distance_m;
    tb_tilt_seed0 = recorded_rows[0].tilt_deg.
    g1_*: real2sim2real/results/g1_expert_tabletop_r2s.json: recorded_seeds.episodes, .ticks_mean, .goal_distance_m_mean.
    run_*: Slurm job 26304797 log (pi0.5 data run of the tabletop scene): the expert summary line (episodes, successes,
    ticks_mean) and the to_lerobot line (episodes kept, frames).
    """
    return {
        "tb_episodes": 50, "tb_ticks_mean": 140.5, "tb_ticks_min": 127, "tb_ticks_max": 162,
        "tb_goal_seed0_m": 0.006043427151680811, "tb_tilt_seed0": 45.0,
        "g1_episodes": 50, "g1_ticks_mean": 316.76, "g1_goal_mean_m": 0.013701152202673548,
        "run_recorded": 400, "run_kept": 390, "run_frames": 67541, "run_ticks_mean": 173.3925,
    }


@app.function
def segment_ticks(dist, speed, turn=0.0, omega=1.0, hz=10.0, hold=0):
    """Ticks of one move of the teacher (tidybot.py:866): ceil(max(d / v, turn / omega) * hz), at least 1, plus hold."""
    return max(1, int(math.ceil(max(dist / speed, turn / omega) * hz))) + hold


@app.function
def retreat_distance(tilt_deg):
    """Length of the retreat move (tidybot.py:766): 0.10 m back along the approach axis and 0.05 m up.

    The approach axis points down, tilted by tilt_deg toward the robot (grasp_frame, tidybot.py:365)."""
    c = code_constants()
    a = math.radians(tilt_deg)
    return math.hypot(c["retreat_back_m"] * math.sin(a), c["retreat_back_m"] * math.cos(a) + c["retreat_up_m"])


@app.function
def example_layout():
    """One example layout (chosen, not measured): approach and carry distances and turns, closing steps.

    The tilt is the one of recorded seed 0 (measured()["tb_tilt_seed0"])."""
    return {"approach_m": 0.30, "approach_rad": 0.5, "carry_m": 0.30, "carry_rad": 0.8, "close_steps": 3,
            "tilt_deg": measured()["tb_tilt_seed0"]}


@app.function
def timeline(carry_m, carry_speed, carry_rad, lift_m):
    """The phases of the TidyBot teacher in run order (Expert.run, tidybot.py:878-939): (name, kind, ticks)."""
    c, ex = code_constants(), example_layout()
    v, h = c["speeds"], c["holds"]
    return [
        ("settle", "wait", c["settle"]),
        ("approach", "move", segment_ticks(ex["approach_m"], v["approach"], ex["approach_rad"], hold=h["approach"])),
        ("descend", "move", segment_ticks(c["descend_m"], v["descend"], hold=h["descend"])),
        ("close", "fingers", ex["close_steps"] + c["squeeze_wait"]),
        ("lift", "move", segment_ticks(lift_m, v["lift"], hold=h["lift"])),
        ("carry", "move", segment_ticks(carry_m, carry_speed, carry_rad, hold=h["carry"])),
        ("lower", "move", segment_ticks(lift_m - c["place_gap_m"], v["lower"], hold=h["lower"])),
        ("open", "fingers", c["open_ramp"] + c["open_wait"]),
        ("retreat", "move", segment_ticks(retreat_distance(ex["tilt_deg"]), v["retreat"], hold=h["retreat"])),
        ("rest", "wait", c["rest"]),
    ]


@app.function
def smoothstep(s):
    """The smooth start and stop of a move (tidybot.py:870): 3 s^2 - 2 s^3 for s in [0, 1]."""
    s = np.asarray(s, dtype=float)
    return s * s * (3.0 - 2.0 * s)


@app.function
def smoothstep_peak():
    """Peak slope of the smoothstep: d/ds (3 s^2 - 2 s^3) = 6 s - 6 s^2, largest at s = 1/2."""
    return 6.0 * 0.5 - 6.0 * 0.25


@app.function
def copy_success(f, k):
    """Success of a copy that learns the whole action mix: k decision states, wrong share f at each: (1 - f)^k."""
    return (1.0 - f) ** k


@app.function
def clone_from_demos(f, k, n, seed, keep_only_wins):
    """Section 2 by sampling. n teacher demos choose wrong with share f at each of k states (seeded).

    The copy learns the wrong share of each state from its data. Returns (demos used, success of the copy)."""
    wrong = np.random.default_rng(seed).random((n, k)) < f
    used = wrong[~wrong.any(axis=1)] if keep_only_wins else wrong
    learned = used.mean(axis=0) if len(used) else np.zeros(k)
    return len(used), float(np.prod(1.0 - learned))


@app.function
def pixel_size(dist, fovy_deg, pixels):
    """Metres of the scene that one pixel covers at distance dist, seen straight on: dist * 2 tan(fovy / 2) / pixels."""
    return dist * 2.0 * math.tan(math.radians(fovy_deg) / 2.0) / pixels


@app.function
def camera_to_table(horizontal, rise, lift=0.0):
    """Straight-line distance from the camera eye to the table centre on the top.

    The eye stands `horizontal` metres from the centre and rise * horizontal + lift metres above the top
    (tidybot.py:290: rise 0.6; g1.py:212: rise 0.65, lift 0.15)."""
    return math.hypot(horizontal, rise * horizontal + lift)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How many ticks does one move of the scripted teacher take?",
         "ceil(max(d / v, theta / omega) * f) plus the hold ticks of the segment. The slower limit sets the time."),
        ("Why does the training set keep only the successful demos?",
         "Behaviour cloning copies the actions of its data and has no reward. Failed demos teach the failure in the same share."),
        ("A copy learns the wrong share f at each of k decision states. How often does it get all k right?",
         "(1 - f)${}^{k}$: the same as the teacher at those states. Without the failed demos, the wrong share is 0."),
        ("How much of the table does one pixel cover?",
         "D * 2 tan(fovy / 2) / N at distance D, field of view fovy and N pixels across, seen straight on."),
        ("What does the teacher know that the student never gets?",
         "The true object pose from the simulator. The student gets two images, the robot state and the instruction."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    hz = code_constants()["hz"]
    return [
        ("T1", "Cloning copies, no reward",
         "Behaviour cloning trains a policy to output the actions of its data set. It uses no reward."),
        ("T2", "Phases run in fixed order",
         "The scripted teacher runs its phases in one fixed order. A phase ends when its stop rule holds."),
        ("T3", "Teacher sees truth, student pixels",
         "The teacher reads the true object pose from the simulator. "
         "The student policy gets two camera images, the robot state and the instruction."),
        ("T4", "One tick, one frame",
         f"The robot gets one action every {1 / hz:.1f} s. The recorder saves one frame at each of these ticks."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("A", "Tick rule sets demo length", ["T2", "T4"]),
        ("B", "Failed demos teach failure", ["T1"]),
        ("C", "Pixel size limits the view", ["T3"]),
        ("G", "Demos the student can copy", ["A", "B", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    c, ex = code_constants(), example_layout()
    hz, v = c["hz"], c["speeds"]["carry"]
    d, th = ex["carry_m"], ex["carry_rad"]
    n_right = segment_ticks(d, v, th, hold=0)
    n_turn = segment_ticks(0.0, v, th, hold=0)
    n_sum = int(math.ceil((d / v + th) * hz))
    near, far = camera_to_table(c["tb_dist"][1], c["tb_rise"]), camera_to_table(c["tb_dist"][0], c["tb_rise"])
    pix = pixel_size(far, c["tb_fovy"], c["image"])
    err_mm, err_px = 1000 * measured()["tb_goal_seed0_m"], measured()["tb_goal_seed0_m"] / pix
    disk_px = 2 * c["goal_r"] / pix
    return [
        ("footing", "A policy learns by behaviour cloning. What does it try to match?",
         "The actions in its training data",
         ["The reward of each episode", "The actions that score best in the simulator"],
         "Cloning copies actions; it never sees a reward. Picking the best-scoring actions is reinforcement learning. "
         "If this was new, read [compounding error](../learning/01_compounding_error.py), section 1."),
        ("footing", f"A robot gets a new action {hz:.0f} times per second. How long does one action last?",
         f"{1 / hz:.1f} s", [f"{1 / hz / 10:.2f} s", "1 s", f"{hz:.0f} s"],
         f"A rate of {hz:.0f} per second gives {hz:.0f} slots in one second: each lasts 1 / {hz:.0f} s. "
         "If this was new, read [demos to policy](12_demos_to_policy.py), section 1."),
        ("footing", "The camera moves farther from the table. What happens to the patch one pixel covers?",
         "It grows", ["It shrinks", "It stays the same"],
         "The image keeps its pixels, but they now spread over a larger view. The trap is to think of the object, "
         "which looks smaller. If this was new, read [cameras and frames](02_cameras_frames.py), section 1."),
        (1, f"The carry is {d:.2f} m at {v:.2f} m/s and turns {th:.1f} rad at {c['omega']:.0f} rad/s. "
            "How many ticks does it move?",
         f"{n_right}", [f"{n_turn}", f"{n_sum}", f"{n_right + n_turn + 2}"],
         f"Distance alone needs {d / v:.1f} s, the turn alone {th:.1f} s. Both happen at once, so the slower one "
         f"sets the time: {n_right} ticks. Adding the two times gives {n_sum}, as if the hand first moved, then turned."),
        (1, "A move covers its distance at the average speed v. How fast is the hand at the middle of the move?",
         f"{smoothstep_peak():.1f} v", ["1.0 v", "2.0 v", "3.0 v"],
         f"The smoothstep 3s^2 - 2s^3 has the slope 6s - 6s^2. At s = 1/2 that is {smoothstep_peak():.1f}. "
         "The answer 1.0 v forgets the soft start and stop: the hand must be faster in the middle to arrive in time."),
        (2, "Some demos close the fingers too early. You train on all demos. How often does the copy close too early?",
         "As often as the demos do", ["Never: the good demos outvote them", "Half of the time", "Every time"],
         "A policy that learns the whole mix of actions draws the wrong one with its share in the data (T1). "
         "Outvoting needs a vote; cloning has none. It copies the mix."),
        (2, "Each of 2 decision states has a wrong share of 0.1. How often does a copy of all demos get both right?",
         f"{copy_success(0.1, 2):.2f}", [f"{1 - 0.1:.2f}", f"{1 - 2 * 0.1:.2f}", f"{0.1 ** 2:.2f}"],
         f"Both must go right: (1 - 0.1)^2 = {copy_success(0.1, 2):.2f}. The answer {1 - 2 * 0.1:.2f} subtracts "
         "the two shares, which counts the case where both go wrong twice."),
        (3, f"The exterior camera moves from {far:.2f} m to {near:.2f} m. What happens to the size of one pixel?",
         "It shrinks by the same factor", ["It stays the same", "It grows by the same factor",
                                          "It shrinks with the square"],
         f"s = D * 2 tan(fovy/2) / N is proportional to D: {near / far:.2f} times the old size. "
         "The square is the rule for the area of a pixel, not for its side."),
        (3, f"The teacher lands the tin {err_mm:.0f} mm from the goal centre. The camera is {far:.2f} m away. "
            "About how many pixels is that?",
         "About one pixel", [f"About {err_mm:.0f} pixels", f"About {disk_px:.0f} pixels", "About a tenth of a pixel"],
         f"At {far:.2f} m, one pixel covers {1000 * pix:.1f} mm: the error is {err_px:.2f} pixels. "
         f"{err_mm:.0f} pixels would need one pixel per millimetre; {disk_px:.0f} pixels is the width of the whole disk."),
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
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 110 1210 338" width="100%" style="max-width:1210px;height:auto" role="img" aria-labelledby="r2s55-expert-title r2s55-expert-desc">
<title id="r2s55-expert-title">The scripted teacher</title>
<desc id="r2s55-expert-desc">The teacher reads the true pose, plans the key poses, runs its phases and records two cameras at 10 Hz. Only the episodes that succeed go into the training set; then the next seed starts.</desc>
<defs><marker id="r2s55-expert-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect y="110" width="100%" height="100%" fill="#ffffff"/>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s55-expert-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s55-expert-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s55-expert-head)"/>
<line x1="905.0" y1="210.0" x2="1031.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s55-expert-head)"/>
<path d="M1085 350.0 V398.0 Q1085 408.0 1075 408.0 H135 Q125 408.0 125 398.0 V350.0" fill="none" stroke="#1b1b1b" stroke-width="3" stroke-dasharray="10 7" marker-end="url(#r2s55-expert-head)"/>
<rect x="545.1" y="392.0" width="119.8" height="32" fill="#ffffff"/>
<text x="605.0" y="414.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-style="italic" fill="#1b1b1b" text-anchor="middle">next seed</text>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"><path d="M44 10 L78 28 L44 46 L10 28 Z"/><path d="M10 28 V66 L44 86 V46"/><path d="M78 28 V44"/><circle cx="72" cy="70" r="20" fill="#db6a2a"/><path d="M62 70 L70 78 L83 62" stroke-width="6"/></g></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">True pose</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">from the simulator</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M20 8 H60 L80 28 V92 H20 Z M60 8 V28 H80"/><path d="M32 44 H68 M32 58 H68 M32 72 H56" stroke-width="4"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Plan</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">tilt, key poses</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><circle cx="18" cy="24" r="6" fill="#fff"/><path d="M32 24 H86"/><circle cx="18" cy="50" r="6" fill="#fff"/><path d="M32 50 H72"/><circle cx="18" cy="76" r="6" fill="#fff"/><path d="M32 76 H80"/></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Phases</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">approach to retreat</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><rect x="10" y="18" width="80" height="64" rx="5"/><rect x="16" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="16" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="32" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="32" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="48" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="48" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="64" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="64" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="78" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="78" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><path d="M42 38 L62 50 L42 62 Z" fill="#fff"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Record</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">10 Hz, 2 cameras</text>
<rect x="1035.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1051.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round"><ellipse cx="50" cy="22" rx="30" ry="10"/><path d="M20 22 V76 C20 90 80 90 80 76 V22"/><path d="M20 40 C20 54 80 54 80 40"/><path d="M20 58 C20 72 80 72 80 58"/></g></g>
<text x="1085" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Keep wins</text>
<text x="1085" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">only successes</text>
</svg>
"""
# flow figure: end


@app.function
def test_tick_rule_matches_a_tick_by_tick_walk():
    # Walk tick by tick: each tick of 1 / hz seconds covers at most v / hz metres and omega / hz radians.
    # Count the ticks until both the distance and the turn are covered. No ceil formula involved.
    hz, omega = 10.0, 1.0
    for d, v, th in [(0.30, 0.20, 0.8), (0.10, 0.06, 0.0), (0.05, 0.25, 1.7), (0.7, 0.3, 2.0), (0.0, 0.1, 0.0)]:
        done_d = done_th = 0.0
        n = 0
        while n == 0 or done_d < d - 1e-12 or done_th < th - 1e-12:
            n += 1
            done_d += v / hz
            done_th += omega / hz
        assert segment_ticks(d, v, th, omega, hz) == n


@app.function
def test_smoothstep_peak_is_one_and_a_half():
    # Finite differences of 3 s^2 - 2 s^3 on a fine grid: the largest slope and where it lies.
    s = np.linspace(0.0, 1.0, 200_001)
    slope = np.diff(smoothstep(s)) / np.diff(s)
    assert abs(slope.max() - smoothstep_peak()) < 1e-6
    assert abs(s[np.argmax(slope)] - 0.5) < 1e-4
    assert smoothstep(0.0) == 0.0 and smoothstep(1.0) == 1.0


@app.function
def test_example_timeline_lies_in_the_measured_range():
    # The example layout must give a demo length that the recorded seeds also show (min to max of 50 rows).
    c, ex, m = code_constants(), example_layout(), measured()
    total = sum(t for _, _, t in timeline(ex["carry_m"], c["speeds"]["carry"], ex["carry_rad"], c["lift_m"]))
    assert m["tb_ticks_min"] <= total <= m["tb_ticks_max"]
    # The retreat of a 45 degree tilt: sqrt((0.1 sin a)^2 + (0.1 cos a + 0.05)^2) from a vector sum.
    a = math.radians(45.0)
    z = np.array([math.sin(a), 0.0, -math.cos(a)])
    assert abs(np.linalg.norm(-0.10 * z + np.array([0.0, 0.0, 0.05])) - retreat_distance(45.0)) < 1e-12


@app.function
def test_copy_success_by_sampling():
    # 200,000 seeded demos with k = 4 states and f = 0.05. The learned wrong share of each state has a standard
    # error of about sqrt(0.05 * 0.95 / 200,000) = 4.9e-4; the product moves by at most 4 times that per state.
    # A tolerance of 0.006 is more than 3 standard errors of the product: a correct claim fails with p < 0.003.
    f, k = 0.05, 4
    n_all, p_all = clone_from_demos(f, k, 200_000, seed=55, keep_only_wins=False)
    n_won, p_won = clone_from_demos(f, k, 200_000, seed=55, keep_only_wins=True)
    assert n_all == 200_000
    assert abs(p_all - copy_success(f, k)) < 0.006
    assert p_won == 1.0
    assert abs(n_won / n_all - copy_success(f, k)) < 0.006


@app.function
def test_pixel_size_matches_a_pinhole_projection():
    # Pinhole camera: focal length in pixels F = (N / 2) / tan(fovy / 2); a point at depth D and side offset x lands
    # at u = F x / D. Two points 1 mm apart, straight on, lie u2 - u1 pixels apart: their pixel size is 1 mm / (u2 - u1).
    for dist, fovy, n in [(1.283, 60.0, 224), (0.7, 60.0, 224), (1.875, 70.0, 224), (2.0, 90.0, 448)]:
        focal = (n / 2.0) / math.tan(math.radians(fovy) / 2.0)
        du = focal * 0.0015 / dist - focal * 0.0005 / dist
        assert abs(0.001 / du - pixel_size(dist, fovy, n)) < 1e-12
    c = code_constants()
    assert abs(camera_to_table(1.1, c["tb_rise"]) - 1.1 * math.sqrt(1 + 0.6 ** 2)) < 1e-12


@app.function
def test_measured_derived_numbers():
    # Frames per kept episode against the mean ticks of all recorded episodes of the same run: one frame per tick (T4).
    m = measured()
    per_kept = m["run_frames"] / m["run_kept"]
    assert abs(per_kept / m["run_ticks_mean"] - 1.0) < 0.01
    assert abs(m["run_kept"] / m["run_recorded"] - copy_success(0.025, 1)) < 1e-12


@app.function
def test_measured_matches_results_files():
    # The numbers of measured() against the results files of the repository (skipped outside the repository).
    import json
    import pathlib
    res = pathlib.Path(__file__).resolve().parents[2] / "real2sim2real" / "results"
    if not (res / "tidybot_expert_synthetic.json").exists():
        return
    m = measured()
    tb = json.loads((res / "tidybot_expert_synthetic.json").read_text())
    rows = tb["recorded_rows"]
    assert tb["recorded_seeds_0_49"]["ticks_mean"] == m["tb_ticks_mean"]
    assert min(r["ticks"] for r in rows) == m["tb_ticks_min"] and max(r["ticks"] for r in rows) == m["tb_ticks_max"]
    assert rows[0]["goal_distance_m"] == m["tb_goal_seed0_m"] and rows[0]["tilt_deg"] == m["tb_tilt_seed0"]
    g1 = json.loads((res / "g1_expert_tabletop_r2s.json").read_text())["recorded_seeds"]
    assert g1["ticks_mean"] == m["g1_ticks_mean"] and g1["goal_distance_m_mean"] == m["g1_goal_mean_m"]


@app.function
def test_quiz_answers():
    c, ex = code_constants(), example_layout()
    assert segment_ticks(ex["carry_m"], c["speeds"]["carry"], ex["carry_rad"]) == 15
    assert abs(smoothstep_peak() - 1.5) < 1e-12
    assert abs(copy_success(0.1, 2) - 0.81) < 1e-12
    near, far = camera_to_table(0.6, 0.6), camera_to_table(1.1, 0.6)
    assert abs(pixel_size(near, 60, 224) / pixel_size(far, 60, 224) - near / far) < 1e-12
    err_px = measured()["tb_goal_seed0_m"] / pixel_size(far, 60.0, 224)
    assert 0.5 < err_px < 1.5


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
    assert flows.svg("55_scripted_expert") == flow_svg()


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
    _m = measured()
    mo.vstack(
        [
            mo.md(rf"""
            # The scripted teacher: a plan of phases, and why only good examples count

            **Analogy.** You bake a cake from a recipe card. You do step 1, then step 2, always in order.
            Each step ends when something is true: the butter is soft, the oven is hot.

            pi0.5 learns to pick and place by copying examples. A program makes these examples: the scripted teacher.
            It knows the true position of the tin. It moves the hand through fixed phases, and a recorder saves every tick.
            In the tabletop run it recorded {_m["run_recorded"]} episodes. Only the {_m["run_kept"]} successful ones became training data.
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. Orange is where the work starts. The yellow tiles run in every episode.
            The green tile keeps only the wins. The dashed arrow starts the next seed.

            | Where this idea lives in the repository | File |
            |---|---|
            | TidyBot teacher: plan, phases, recorder | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), `Expert` |
            | G1 teacher: walk, grasp, carry around the corner | [`real2sim2real/robots/g1.py`](../../real2sim2real/robots/g1.py), `Expert` |
            | Demos stage: many seeds, one file per episode | [`real2sim2real/plugins/robot_tidybot.py`](../../real2sim2real/plugins/robot_tidybot.py), `demos` |
            | Only successful episodes into the data set | [`real2sim2real/policy/to_lerobot.py`](../../real2sim2real/policy/to_lerobot.py) |
            | Measured teacher runs | [`results/tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json), [`results/g1_expert_tabletop_r2s.json`](../../real2sim2real/results/g1_expert_tabletop_r2s.json) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [Compounding error](../learning/01_compounding_error.py) | the new mistakes of a copy that drifts off the demos |
            | [Demos to policy](12_demos_to_policy.py) | the data set and the baselines of this stage |
            | [Cameras and frames](02_cameras_frames.py) | how a camera turns the table into pixels |

            Notation: $d$ is a distance, $v$ a speed and $\theta$ a turn angle.
            In section 1, $f$ is the control rate. In section 2, $f$ is a share of demos.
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
    ## 1. How long the teacher takes

    Each tick of the teacher becomes one frame of the training set (T4).
    So the length of a demo decides how many frames the student sees.
    The phases run in one fixed order (T2). Most of them move the hand from one key pose to the next.
    How many ticks does one such move take?

    **Analogy.** You walk to a friend's house and turn at a corner.
    Your legs have a top speed, and so does your turning.
    The slower of the two decides how long the trip takes.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, plan_widget):
    _m = measured()
    _v, _v0 = plan_widget.values, plan_widget.committed_values
    phases = timeline(_v["d"], _v["v"], _v["th"], _v["h"])
    _before = timeline(_v0["d"], _v0["v"], _v0["th"], _v0["h"])
    total_ticks = sum(_t for _, _, _t in phases)
    _bars, _start = [], 0
    for _name, _kind, _t in phases:
        _bars.append({"phase": _name, "kind": _kind, "x1": _start, "x2": _start + _t, "ticks": _t})
        _start += _t
    timeline_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 70,
            x: { label: "tick", grid: true, domain: [0, xmax] },
            y: { label: null, domain: names },
            color: { domain: ["move", "fingers", "wait"], range: ["#246bce", "#a23b78", "#999999"], legend: true },
            marks: [
                Plot.barX(bars, { x1: "x1", x2: "x2", y: "phase", fill: "kind" }),
                Plot.text(bars, { x: "x2", y: "phase", text: d => String(d.ticks), dx: 4, textAnchor: "start", fontSize: 11 }),
                Plot.ruleX([mean], { stroke: "#222222", strokeDasharray: "4,4" }),
                Plot.ruleX([before], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.ruleX([total], { stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"bars": _bars, "names": [_p[0] for _p in phases], "mean": _m["tb_ticks_mean"],
                   "total": total_ticks, "before": sum(_t for _, _, _t in _before),
                   "xmax": max(220, total_ticks + 20)},
        width=640,
        height=300,
    )
    mo.vstack(
        [
            timeline_plot,
            mo.md("One demo, phase after phase. Blue bars move the hand. Pink bars move the fingers. Gray bars wait. "
                  "The blue line is the end of this demo. The dashed black line is the measured mean of the recorded seeds. "
                  "The dotted gray line is the end before your last drag."),
        ],
        gap=0.6,
    )
    return phases, total_ticks


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, as the code runs it:

    1. Measure the distance $d$ the hand must travel and the angle $\theta$ it must turn.
    2. Divide each by its speed limit: $d/v$ and $\theta/\omega$.
    3. Keep the larger time. Both limits must hold at once.
    4. Round up to whole ticks of $1/f$ seconds.
    5. Add the hold ticks of the move: a short pause at its end.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    _c, _ex = code_constants(), example_layout()
    plan_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"n_{\text{carry}} &= \Big\lceil \max\big(\note{d}{\tangle{d}} / \note{v}{\tangle{v}},\ "
                r"\note{th}{\tangle{th}} / \omega\big)\cdot f \Big\rceil \\[4pt]"
                r"n_{\text{lift}} &= \big\lceil \note{h}{\tangle{h}} / v_{\text{lift}}\cdot f \big\rceil"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": _ex["carry_m"], "min_value": 0.05, "max_value": 0.8, "step": 0.01, "digits": 2, "color": MODEL},
                "v": {"value": _c["speeds"]["carry"], "min_value": 0.05, "max_value": 0.5, "step": 0.01, "digits": 2, "color": WEIGHT},
                "th": {"value": _ex["carry_rad"], "min_value": 0.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": MODEL},
                "h": {"value": _c["lift_m"], "min_value": 0.05, "max_value": 0.3, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={
                "d": "carry distance in metres",
                "v": "carry speed limit in m/s",
                "th": "turn of the hand in radians",
                "h": "lift height in metres",
            },
            theme="light",
        )
    )
    return (plan_widget,)


@app.cell(hide_code=True)
def _(mo, phases, plan_widget, total_ticks):
    _c, _m = code_constants(), measured()
    _v = plan_widget.values
    _carry = [_t for _name, _, _t in phases if _name == "carry"][0]
    _active = "the distance" if _v["d"] / _v["v"] >= _v["th"] / _c["omega"] else "the turn"
    mo.vstack(
        [
            plan_widget,
            mo.md(
                rf"""
                Here $\omega = {_c["omega"]:.0f}$ rad/s, $f = {_c["hz"]:.0f}$ Hz and $v_{{\text{{lift}}}} = {_c["speeds"]["lift"]:.2f}$ m/s.
                The carry needs ${_v["d"] / _v["v"]:.2f}$ s for the distance and ${_v["th"] / _c["omega"]:.2f}$ s for the turn.
                So {_active} sets ${_carry - _c["holds"]["carry"]}$ ticks, plus {_c["holds"]["carry"]} hold ticks.
                The whole demo takes **{total_ticks} ticks**, {total_ticks / _c["hz"]:.1f} s.
                The recorded seeds took {_m["tb_ticks_mean"]} ticks on average.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _sp, _ho = _c["speeds"], _c["holds"]
    _rows = "\n".join(f"| {_k} | {_sp[_k]:.2f} | {_ho[_k]} |" for _k in _sp)
    mo.md(rf"""
    Our code runs this rule for every move.
    `Expert.run` turns each move into ticks ([`robots/tidybot.py:866`](../../real2sim2real/robots/tidybot.py)).
    Inside a move the hand target follows the smoothstep $3s^2 - 2s^3$
    ([`robots/tidybot.py:870`](../../real2sim2real/robots/tidybot.py)). It starts and stops softly.
    So $v$ is the average speed. At the middle of the move the target moves {smoothstep_peak():.1f} times faster.
    The fingers close in steps of {_c["close_step"]:.0f} until both pads touch and press with {_c["grip_force"]:.0f} N together.
    The moves of the TidyBot teacher, in run order:

    | Move | Speed limit (m/s) | Hold ticks |
    |---|---|---|
    {_rows}

    We measured the length too. Over {_m["tb_episodes"]} recorded seeds, the TidyBot teacher took
    {_m["tb_ticks_mean"]} ticks on average, from {_m["tb_ticks_min"]} to {_m["tb_ticks_max"]}
    ([`results/tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json), `recorded_seeds_0_49`).
    The G1 teacher also walks to the table and around its corner.
    Its demos take {_m["g1_ticks_mean"]} ticks on average
    ([`results/g1_expert_tabletop_r2s.json`](../../real2sim2real/results/g1_expert_tabletop_r2s.json), `recorded_seeds`).
    Both teachers also run a remove-and-hold task: lift the object off its support and hold it ([the friction hold](54_friction_hold.py)).

    **Do.** Predict first, then drag to check:

    1. Double $v$. Does the carry take half as many ticks?
    2. Raise $h$. Which two bars grow, and why both?
    3. Drag $\theta$ up. From which angle does the turn set the time?
    """)
    return


@app.cell(hide_code=True)
def _(mo, phases, total_ticks):
    _moves = sum(_t for _, _k, _t in phases if _k == "move")
    mo.md(rf"""
    **Observe.** Now the moves take {_moves} of the {total_ticks} ticks.
    A move counts the slower limit, never the sum of both.
    The lift height enters twice: once going up, once going down to the table.

    **Gap check.** The real plan finds its key poses with inverse kinematics.
    So the approach and the carry change with every layout; these bars show one example layout.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ticks = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_ticks])
    return (check_ticks,)


@app.cell(hide_code=True)
def _(check_ticks, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_ticks.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    mo.md(rf"""
    ## 2. Why only successful demos count

    The teacher is good, but not perfect.
    In the tabletop run it recorded {_m["run_recorded"]} episodes and succeeded in {_m["run_kept"]} (Slurm job 26304797).
    Should the other {_m["run_recorded"] - _m["run_kept"]} train the student too?
    A cloning student copies the actions of its data (T1). No reward tells it which actions were bad.
    First a new word. A **decision state** is a moment where the teacher must choose, for example where to close the fingers.

    **Analogy.** You learn a dance from videos of your teacher. In a few videos the teacher trips.
    Copy every video, and you trip in the same share of your dances.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mix_widget, mo):
    _v, _v0 = mix_widget.values, mix_widget.committed_values
    _f, _k = _v["f"], int(_v["k"])
    p_copy = copy_success(_f, _k)
    _curve = [{"k": _j, "p": copy_success(_f, _j)} for _j in range(1, 21)]
    _before = [{"k": _j, "p": copy_success(_v0["f"], _j)} for _j in range(1, 21)]
    mix_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "decision states k", domain: [1, 20] },
            y: { label: "share of runs the copy gets right", domain: [0, 1.05], grid: true },
            marks: [
                Plot.line(before, { x: "k", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleY([1], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.line(curve, { x: "k", y: "p", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot([{ k: k, p: p }], { x: "k", y: "p", fill: "#a23b78", r: 5 }),
            ],
        })
        """,
        variables={"curve": _curve, "before": _before, "k": _k, "p": p_copy},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            mix_plot,
            mo.md("How often a copy gets every choice right. Pink: a copy of all demos; the dot marks your $k$. "
                  "Teal: a copy of only the successful demos. Dashed gray: the pink curve before your last drag."),
        ],
        gap=0.6,
    )
    return (p_copy,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Find a decision state.
    2. Count the share $f$ of demos that choose wrong there.
    3. A student that learns the whole mix of actions chooses wrong with the same share.
    4. A run works only if all $k$ choices go right: the chance is $(1-f)^k$.
    5. Drop the failed demos. At these states the wrong share becomes 0.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    _m = measured()
    mix_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p_{\text{copy}} &= \big(1 - \note{f}{\tangle{f}}\big)^{k},\quad k = \note{k}{\tangle{k}} \\[4pt]"
                r"n_{\text{kept}} &= \note{n}{\tangle{n}} \cdot (1 - f)^{k}"
                r"\end{aligned}"
            ),
            parameters={
                "f": {"value": 0.025, "min_value": 0.0, "max_value": 0.3, "step": 0.005, "digits": 3, "color": WEIGHT},
                "k": {"value": 1, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": MODEL},
                "n": {"value": _m["run_recorded"], "min_value": 50, "max_value": 2000, "step": 50, "digits": 0, "color": DATA},
            },
            notes={
                "f": "wrong share at one decision state",
                "k": "decision states in one demo",
                "n": "demos the teacher recorded",
            },
            theme="light",
        )
    )
    return (mix_widget,)


@app.cell(hide_code=True)
def _(mix_widget, mo, p_copy):
    _v = mix_widget.values
    _f, _k, _n = _v["f"], int(_v["k"]), int(_v["n"])
    n_kept = _n * p_copy
    mo.vstack(
        [
            mix_widget,
            mo.md(
                rf"""
                A copy of all demos gets all {_k} choices right in $({1 - _f:.3f})^{{{_k}}} = {p_copy:.3f}$ of its runs.
                The teacher keeps {n_kept:.0f} of {_n} demos. A copy of only those makes none of the copied mistakes.
                """
            ),
        ],
        gap=0.6,
    )
    return (n_kept,)


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    mo.md(rf"""
    Our code keeps only the wins. `to_lerobot.py` reads the success flag of each episode file and skips the failures
    ([`policy/to_lerobot.py:47`](../../real2sim2real/policy/to_lerobot.py)).
    The flag comes from the success check at the end of the episode
    ([`robots/tidybot.py:944`](../../real2sim2real/robots/tidybot.py)).
    pi0.5 draws actions with flow matching ([notebook 62](62_flow_matching_chunk.py)).
    It learns the whole spread of the actions in its data, wrong ones included.
    The tabletop run kept {_m["run_kept"]} of {_m["run_recorded"]} episodes: {_m["run_frames"]:,} frames,
    {_m["run_frames"] / _m["run_kept"]:.1f} frames per kept episode (Slurm job 26304797).

    **Do.** Predict first, then drag to check:

    1. Set $f$ to 0. What do both lines show?
    2. Keep $f$ and double $k$. Does the pink dot fall to half?
    3. Find an $f$ with $k = 1$ that keeps {_m["run_kept"]} of {_m["run_recorded"]}.
    """)
    return


@app.cell(hide_code=True)
def _(mix_widget, mo, n_kept, p_copy):
    _n = int(mix_widget.values["n"])
    mo.md(rf"""
    **Observe.** Now a copy of all demos succeeds in {p_copy:.3f} of its runs at these states.
    The filter costs {_n - n_kept:.0f} of {_n} demos. Small shares pile up: the curve falls faster for larger $k$.

    **Gap check.** The filter removes only the teacher's mistakes.
    The student still makes new mistakes when it drifts into states that no demo shows.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_mix = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_mix])
    return (check_mix,)


@app.cell(hide_code=True)
def _(check_mix, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_mix.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    ## 3. What the student sees

    The teacher reads the true pose of the tin from the simulator (T3). The student never gets that pose.
    It sees two camera images of {_c["image"]} by {_c["image"]} pixels.
    How small a detail can such an image show? Each pixel covers a patch of the table.
    First a new word. The **field of view** is the angle the camera sees, from the top of the image to the bottom.

    **Analogy.** Look at a friend across the schoolyard. From far away you see a coat.
    Up close you see its buttons. A camera pixel works the same way.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, view_widget):
    _c, _m = code_constants(), measured()
    _v = view_widget.values
    pix_m = pixel_size(_v["D"], _v["phi"], _v["N"])
    _r = _c["goal_r"]
    _cells = max(2, int(math.ceil(2.6 * _r / pix_m)))  # camera pixels across the window
    _half = _cells * pix_m / 2.0                          # the window holds whole camera pixels
    _circle = [{"x": _r * math.cos(_a), "y": _r * math.sin(_a)} for _a in np.linspace(0.0, 2.0 * math.pi, 121)]
    disk_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "metres across the table", domain: [-half, half] },
            y: { label: null, domain: [-half, half] },
            color: { domain: [0, 1], range: ["#f2f2f2", "#147a68"] },
            marks: [
                Plot.raster({
                    x1: -half, x2: half, y1: -half, y2: half, width: cells, height: cells,
                    fill: (x, y) => (x * x + y * y <= r * r ? 1 : 0),
                    imageRendering: "pixelated",
                }),
                Plot.line(circle, { x: "x", y: "y", stroke: "#222222", strokeWidth: 1 }),
                Plot.dot([{ x: err, y: 0 }], { x: "x", y: "y", fill: "#222222", r: 4 }),
            ],
        })
        """,
        variables={"half": _half, "cells": _cells, "r": _r, "circle": _circle, "err": _m["tb_goal_seed0_m"]},
        width=360,
        height=340,
    )
    mo.vstack(
        [
            disk_plot,
            mo.md("The goal disk as the exterior camera sees it, straight on. Each square is one pixel. "
                  "A pixel is teal when its centre lies inside the disk (black circle). "
                  "The black dot is where the teacher put the tin on seed 0."),
        ],
        gap=0.6,
    )
    return (pix_m,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Take the field of view $\varphi$.
    2. At distance $D$ the image spans $2D\tan(\varphi/2)$ from top to bottom.
    3. Split that span into $N$ pixels. One pixel covers $s$.
    4. Divide any length on the table by $s$ to get pixels.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    _c = code_constants()
    view_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"s &= \note{D}{\tangle{D}} \cdot 2\tan(\note{phi}{\tangle{phi}}^{\circ}/2)\, /\, \note{N}{\tangle{N}} \\[4pt]"
                r"r_{\text{px}} &= r_{\text{goal}} / s"
                r"\end{aligned}"
            ),
            parameters={
                "D": {"value": round(camera_to_table(_c["tb_dist"][0], _c["tb_rise"]), 2), "min_value": 0.4,
                      "max_value": 3.0, "step": 0.01, "digits": 2, "color": MODEL},
                "phi": {"value": _c["tb_fovy"], "min_value": 30, "max_value": 100, "step": 1, "digits": 0, "color": MODEL},
                "N": {"value": _c["image"], "min_value": 64, "max_value": 448, "step": 16, "digits": 0, "color": DATA},
            },
            notes={
                "D": "camera distance in metres",
                "phi": "field of view in degrees",
                "N": "pixels from top to bottom",
            },
            theme="light",
        )
    )
    return (view_widget,)


@app.cell(hide_code=True)
def _(mo, pix_m, view_widget):
    _c, _m = code_constants(), measured()
    _r = _c["goal_r"]
    mo.vstack(
        [
            view_widget,
            mo.md(
                rf"""
                One pixel covers ${1000 * pix_m:.2f}$ mm. The goal disk of radius {1000 * _r:.0f} mm is
                ${_r / pix_m:.1f}$ pixels in radius. The teacher's landing error on seed 0,
                {1000 * _m["tb_goal_seed0_m"]:.1f} mm, is ${_m["tb_goal_seed0_m"] / pix_m:.2f}$ pixels.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _far = camera_to_table(_c["tb_dist"][0], _c["tb_rise"])
    _near = camera_to_table(_c["tb_dist"][1], _c["tb_rise"])
    _g1 = camera_to_table(_c["g1_dist"], _c["g1_rise"], _c["g1_lift"])
    mo.md(rf"""
    Our cameras follow this rule. The TidyBot exterior camera has a field of view of {_c["tb_fovy"]:.0f} degrees
    ([`robots/tidybot.py:277`](../../real2sim2real/robots/tidybot.py)).
    It starts {_c["tb_dist"][0]:.1f} m from the table centre, {_c["tb_rise"]:.1f} times that distance above the top.
    If a wall blocks the view, it moves closer, down to {_c["tb_dist"][1]:.1f} m
    ([`robots/tidybot.py:287`](../../real2sim2real/robots/tidybot.py)).
    Its distance to the table centre is then {_far:.2f} m to {_near:.2f} m.
    The G1 camera sees {_c["g1_fovy"]:.0f} degrees from {_g1:.2f} m
    ([`robots/g1.py:200`](../../real2sim2real/robots/g1.py)). Both robots render images of {_c["image"]} pixels.

    We measured where the teacher puts the tin. On seed 0 the TidyBot teacher put it
    {1000 * _m["tb_goal_seed0_m"]:.1f} mm from the goal centre
    ([`results/tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json), `recorded_rows[0]`).
    The G1 teacher missed the centre by {1000 * _m["g1_goal_mean_m"]:.1f} mm on average over {_m["g1_episodes"]} seeds
    ([`results/g1_expert_tabletop_r2s.json`](../../real2sim2real/results/g1_expert_tabletop_r2s.json)).

    **Do.** Predict first, then drag to check:

    1. Move the camera from {_far:.2f} m to {_near:.2f} m. What is the new pixel size?
    2. Double $N$. How many pixels wide is the disk now?
    3. Widen $\varphi$ to 90 degrees. Does the disk get more pixels or fewer?
    """)
    return


@app.cell(hide_code=True)
def _(mo, pix_m):
    mo.md(rf"""
    **Observe.** One pixel now covers {1000 * pix_m:.2f} mm.
    At the start values, the teacher's error is smaller than one pixel of the exterior camera.
    The wrist camera sees the tin from much closer, so its pixels cover far less.

    **Gap check.** The camera looks down at a slant. Along the line of sight a pixel covers a longer patch than this square view shows.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_view = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_view])
    return (check_view,)


@app.cell(hide_code=True)
def _(check_view, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_view.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.accordion(
        {
            "Derivation: why the slower limit sets the ticks": mo.md(rf"""
            Why a maximum? The hand moves and turns at the same time.
            In $t$ seconds it covers at most $v\,t$ metres and $\omega\,t$ radians.
            Both must reach their goal, so $t \ge d/v$ and $t \ge \theta/\omega$: $t = \max(d/v,\ \theta/\omega)$.
            Why round up? The robot acts only at ticks of $1/f$ s (T4). A shorter count would arrive late.
            The test `test_tick_rule_matches_a_tick_by_tick_walk` counts the ticks one by one.
            """),
            "Derivation: the smoothstep peak": mo.md(rf"""
            Why a smoothstep? A jump of the target jolts the arm. The smoothstep $3s^2 - 2s^3$ has slope 0 at both ends.
            Its slope is $6s - 6s^2$. Set the next derivative $6 - 12s$ to zero: $s = 1/2$.
            There the slope is ${smoothstep_peak():.1f}$, so the peak speed is ${smoothstep_peak():.1f}\,v$.
            The test `test_smoothstep_peak_is_one_and_a_half` checks it with finite differences.
            """),
            "Derivation: the copy inherits the mix": mo.md(r"""
            Why $(1-f)^k$? At each decision state the copy draws the wrong action with share $f$ (T1).
            The draws at different states are independent, so the chances of "right" multiply.
            The test `test_copy_success_by_sampling` trains the copy on sampled demos and checks both lines of the plot.
            """),
            "Derivation: the size of one pixel": mo.md(r"""
            Why $\tan$? The camera sees the angle $\varphi$ from top to bottom.
            Half of it, $\varphi/2$, and the distance $D$ form a right triangle.
            Its far side is $D\tan(\varphi/2)$: half of the span. The full span is twice that.
            $N$ pixels share the span equally, so one pixel covers $2D\tan(\varphi/2)/N$.
            The test `test_pixel_size_matches_a_pinhole_projection` projects two points with a pinhole camera.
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

            **Teach back.** A friend says: "Keep the failed demos too. The robot learns what not to do."
            What do you answer? Use T1. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            A cloning student has no reward (T1). It cannot tell a good action from a bad one.
            It copies the mix of its data, so failed demos teach it to fail in the same share.
            Learning from failures needs a signal that marks them, for example a reward in reinforcement learning.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation "the copy inherits the mix".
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
