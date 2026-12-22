# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "wigglystuff==0.6.2",
#     "numpy",
#     "scipy",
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
    """Constants of the grasp and of the hold check, as the code sets them.

    robots/hold.py HoldSpec: min_height_m 0.10, carry_m 0.15, hold_s 3.0, max_slip_m 0.010.
    robots/tidybot.py: CONTROL_HZ 10, Expert.GRIP_FORCE_N 20 (sum of both pads), Expert.BASE_SPEED 0.15 m/s,
    the hold phase runs need + 10 ticks (hold_s and 1 s more), the lift moves at 0.06 m/s.
    robots/g1.py: HAND_FRICTION 1.0, Expert.GRIP_FORCE_N 15, Task.back_m 0.35.
    """
    return {"min_height_m": 0.10, "carry_m": 0.15, "hold_s": 3.0, "max_slip_m": 0.010, "control_hz": 10.0,
            "tidybot_grip_force_n": 20.0, "g1_grip_force_n": 15.0, "base_speed_m_s": 0.15,
            "extra_hold_ticks": 10, "lift_speed_m_s": 0.06, "g1_hand_friction": 1.0, "g1_back_m": 0.35,
            "g": 9.81}


@app.function
def measured():
    """Measured numbers of the synthetic tabletop scene.

    tidybot_*: results/tidybot_grip_bench.json (rows: pad_normal_N, creep_mm_per_s; mass_kg, weight_N;
    held_total_N_min, creep_mm_per_s_max) and results/tidybot_expert_synthetic.json
    (heldout_seeds_1000_1199: carry_force_N_mean, slip_mm_max). pad friction 0.7 and 0.6: the pads field of
    the bench file (menagerie values).
    g1_*: results/g1_expert_tabletop_r2s.json (grip_bench: hand_normal_N of the rows, creep_mm_per_s_max,
    held_total_N_min; heldout_seeds: carry_force_min_N, slip_mm_max).
    counter_*: remove and hold in the Mip-NeRF 360 counter scene (target: a white candle on the kitchen counter).
    counter_tb_*: results/mipnerf360_counter_tidybot.json, heldout_seeds (episodes, successes, wilson95, and the hold
    keys friction_use_mean, friction_use_peak, hold_force_over_weight_mean, hold_normal_N_mean, hold_slip_mm_max).
    counter_g1_*: results/mipnerf360_counter_g1.json, heldout_seeds (episodes, successes, weight_N, and the hold keys
    friction_use_mean, friction_use_peak).
    """
    return {"mass_kg": 0.25, "weight_n": 2.4525,
            "tidybot_pad_friction": (0.7, 0.6),
            "tidybot_pad_normal_n": (107.05484972880498, 106.366, 82.9, 82.426, 105.058, 105.079, 107.458,
                                     106.244, 83.537, 105.05),
            "tidybot_creep_max_mm_s": 0.20784252261054145, "tidybot_held_total_min_n": 65.4525,
            "tidybot_carry_force_mean_n": 94.99096175118761, "tidybot_carry_slip_max_mm": 1.7538267022304028,
            "g1_hand_normal_n": (89.32984972969447, 89.106, 90.882, 92.227, 88.786, 90.207, 87.869, 91.568,
                                 90.182, 90.153),
            "g1_creep_max_mm_s": 0.22362747226974922, "g1_held_total_min_n": 76.4525,
            "g1_carry_force_min_n": 37.99195751899818, "g1_carry_slip_max_mm": 4.695800671301393,
            "counter_tb_episodes": 200, "counter_tb_successes": 186,
            "counter_tb_wilson95": (0.8859442178331628, 0.9578482170770813),
            "counter_tb_use_mean": 0.283138076113589, "counter_tb_use_peak": 0.9122140232066996,
            "counter_tb_force_over_weight": 1.0010069953964085, "counter_tb_normal_n": 99.87225296305448,
            "counter_tb_slip_max_mm": 8.955173307939758,
            "counter_g1_episodes": 200, "counter_g1_successes": 87, "counter_weight_n": 1.24560513,
            "counter_g1_use_mean": 0.5850328586174803, "counter_g1_use_peak": 0.999978067551838}


@app.function
def friction_use(tangential, normal, mu):
    """Friction use |f_t| / (mu f_n), as robots/hold.py object_contacts: 1 means the edge of the cone."""
    if normal <= 0.0 or mu <= 0.0:
        return math.inf
    return abs(tangential) / (mu * normal)


@app.function
def needed_force(mass, a_up, a_side, g=9.81):
    """Size of the force that the fingers must give along their pads: m |g + a| (Newton, T2)."""
    return mass * math.hypot(g + a_up, a_side)


@app.function
def min_squeeze(mass, a_up, a_side, mu, g=9.81):
    """Smallest summed squeeze of both pads that still holds: m |g + a| / mu."""
    return needed_force(mass, a_up, a_side, g) / mu


@app.function
def smooth_peak_accel(distance, speed):
    """Peak acceleration of a smoothstep move over `distance` that lasts distance / speed seconds: 6 d / T^2."""
    t = distance / speed
    return 6.0 * distance / (t * t)


@app.function
def fall_time(height, g=9.81):
    """Time to fall `height` from rest: sqrt(2 h / g)."""
    return math.sqrt(2.0 * height / g)


@app.function
def slip_trace(creep_mm_s, jolt_mm, jolt_s, seconds, hz=10.0):
    """In-hand position (m, one axis) of the object at each tick: steady creep plus one jolt."""
    t = np.arange(1, int(round(seconds * hz)) + 1) / hz
    return (creep_mm_s * t + jolt_mm * (t >= jolt_s)) / 1000.0


@app.function
def run_monitor(held, pos, need, max_slip):
    """The count of robots/hold.py HoldMonitor.update: held ticks in a row, the window starts again on a slip.

    Returns (success, streak at the end, best streak, restarts, streak after each tick).
    """
    streak, best, restarts, ref, trace = 0, 0, 0, None, []
    for h, p in zip(held, pos):
        if h:
            if ref is None:
                ref, streak = p, 0
            if abs(p - ref) > max_slip:
                ref, streak = p, 0
                restarts += 1
            streak += 1
        else:
            streak, ref = 0, None
        best = max(best, streak)
        trace.append(streak)
    return streak >= need, streak, best, restarts, trace


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("When does a finger contact stick, in the Coulomb model?",
         "When its sliding force is at most mu times its pressing force: |f_t| <= mu f_n. The force lies inside "
         "the friction cone."),
        ("What is the friction use that robots/hold.py logs?",
         "The sliding force the hand gives over the most it could give: sum |f_t| / sum mu f_n. 1 means the grasp "
         "is at the edge of its cones."),
        ("Two pads squeeze an object of mass m while the hand accelerates by a. What must friction give?",
         "m |g + a|: the weight plus the push for the acceleration, added as vectors. It holds if this is at most "
         "mu times the summed squeeze."),
        ("Why does a moving hold need more squeeze than a still hold?",
         "Friction must also speed the object up. Lifting with a upward needs m (g + a), more than the weight m g."),
        ("Name the four conditions of a held tick in remove and hold.",
         "Lifted 0.10 m above the support top, free of every non-hand contact, touched from two sides, removed "
         "(outside the support top or carried 0.15 m)."),
        ("When does remove and hold count as a success?",
         "After 3 s of held ticks in a row (30 ticks at 10 Hz) with less than 10 mm of slip in the hand; a larger "
         "slip starts the window again."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Coulomb: stick inside the cone",
         "In the Coulomb model, a contact sticks exactly when its sliding force is at most mu times its pressing "
         "force."),
        ("T2", "Newton: forces add to ma",
         "The forces on an object add up to its mass times its acceleration."),
        ("T3", "A finger pushes, never pulls",
         "A contact force presses the two bodies apart: its normal part is never negative."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "One finger: force inside cone", ["T1", "T3"]),
        ("S", "Two pads carry the weight", ["C", "T2"]),
        ("M", "A moving hand needs more", ["S"]),
        ("H", "The hold check counts", ["M"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A 0.25 kg box hangs still from a string. How hard does the string pull?",
         "About 2.45 N upward", ["About 0.25 N upward", "About 2.45 N downward", "Zero, the box is still"],
         "Still means no acceleration, so the forces cancel (Newton): the string pulls up with m g = 0.25 x 9.81 N. "
         "The answer zero confuses 'no motion' with 'no force'. "
         "If this was new, read [Pendulum dynamics](../robotics/17_pendulum_dynamics.py), section 1."),
        ("footing", "You push a book along a table with 10 N. Friction can give at most 6 N. What happens?",
         "It slides", ["It stays where it is", "It slides only if you also push down"],
         "The push is larger than the most friction can give, so the book slides. "
         "If this was new, read [A grasp by friction alone](09_friction_grasp.py) first."),
        (1, "mu = 0.5 and the finger presses with 10 N. What is the largest sliding force it holds?",
         "5 N", ["10 N", "20 N", "0.5 N"],
         "mu f_n = 0.5 x 10 N = 5 N. The answer 20 N divides by mu instead of multiplying."),
        (1, "The hold needs 3 N along the pad, mu = 0.5 and the press is 10 N. What is the friction use?",
         "0.6", ["0.3", "1.67", "0.15"],
         "Use = 3 / (0.5 x 10) = 0.6: the grasp spends 60 % of its friction. The answer 0.3 forgets mu."),
        (2, "The hand lifts the tin with an upward acceleration of half of g. What must friction give now?",
         "1.5 times the weight", ["The weight", "Half the weight", "Twice the weight"],
         "m (g + g/2) = 1.5 m g. The answer 'the weight' forgets that friction must also speed the tin up."),
        (2, "You double the squeeze of both pads. What happens to the friction use?",
         "It halves", ["It doubles", "It stays the same"],
         "The use is the needed force over mu times the squeeze. The needed force stays, the limit doubles."),
        (3, "The object creeps 0.2 mm per second in the hand. Does a 3 s hold stay inside the 10 mm limit?",
         "Yes, it moves 0.6 mm", ["No, it moves 6 mm", "No, any creep fails it", "Yes, it moves 0.06 mm"],
         "0.2 mm/s x 3 s = 0.6 mm, far below 10 mm. The answer 6 mm slips a factor of ten."),
        (3, "At 10 ticks per second, how many held ticks in a row does a 3 s hold need?",
         "30", ["3", "10", "300"],
         "3 s x 10 ticks per second = 30 ticks (HoldMonitor.need). The answer 3 counts seconds, not ticks."),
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
    """The tile flow picture of this notebook (tools/flow_figure.py style)."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1210 388" width="100%" style="max-width:1210px;height:auto" role="img" aria-labelledby="r2s54-hold-title r2s54-hold-desc">
<title id="r2s54-hold-title">Remove and hold</title>
<desc id="r2s54-hold-desc">The fingers squeeze the object, lift it off its support, back away and hold it still. A check reads the contacts: no support contact, enough height, little slip, for 3 s.</desc>
<defs><marker id="r2s54-hold-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect width="100%" height="100%" fill="#ffffff"/>
<rect x="265.0" y="24" width="680.0" height="340.0" rx="16" fill="none" stroke="#1b1b1b" stroke-width="2.5" stroke-dasharray="9 7"/>
<text x="605.0" y="116.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="27" font-weight="700" fill="#1b1b1b" text-anchor="middle">Friction only</text>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s54-hold-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s54-hold-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s54-hold-head)"/>
<line x1="905.0" y1="210.0" x2="1031.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s54-hold-head)"/>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"><rect x="38" y="34" width="24" height="40" rx="3"/><path d="M14 18 V60 H34"/><path d="M86 18 V60 H66"/><path d="M16 86 H30 M84 86 H70" stroke-width="4"/><path d="M24 80 L30 86 L24 92 M76 80 L70 86 L76 92" stroke-width="4" fill="#db6a2a"/></g></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Squeeze</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">until the force</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-linecap="round"><path d="M12 88 C30 88 32 60 50 58 S70 30 90 28" stroke-width="3" opacity=".7"/><path d="M12 80 C28 80 28 52 46 50 S66 22 88 20" stroke-width="5" stroke-dasharray="9 7"/><circle cx="12" cy="80" r="7" fill="#fff"/><circle cx="46" cy="50" r="7" fill="#fff"/><circle cx="88" cy="20" r="7" fill="#fff"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Lift</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">off the support</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M60 50 V36 L40 20 L58 10 M66 6 L58 10 L64 18"/><rect x="10" y="50" width="80" height="26" rx="6"/><circle cx="28" cy="82" r="8" fill="#f2b200"/><circle cx="72" cy="82" r="8" fill="#f2b200"/></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Back away</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">out of the footprint</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><circle cx="50" cy="50" r="38"/><path d="M50 14 V22" transform="rotate(-120 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(-80 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(-40 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(0 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(40 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(80 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(120 50 50)" stroke-width="4"/><path d="M50 50 L72 28" stroke-width="6"/><circle cx="50" cy="50" r="7" fill="#fff"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Hold</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">3 seconds</text>
<rect x="1035.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1051.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M50 8 L86 20 V48 C86 70 70 86 50 94 C30 86 14 70 14 48 V20 Z" fill="#fff"/><path d="M34 50 L46 62 L68 38" stroke="#5ba829" stroke-width="8"/></g></g>
<text x="1085" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Check</text>
<text x="1085" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">contacts, slip</text>
</svg>
"""
# flow figure: end


@app.function
def test_friction_use_matches_the_cone_angle():
    # A force sticks exactly when its angle to the normal is at most atan(mu): the use is then at most 1.
    rng = np.random.default_rng(0)
    for _ in range(2000):
        fn, ft, mu = rng.uniform(0.1, 10.0), rng.uniform(0.0, 10.0), rng.uniform(0.05, 1.5)
        inside = math.atan2(ft, fn) <= math.atan(mu) + 1e-12
        assert inside == (friction_use(ft, fn, mu) <= 1.0 + 1e-12)


@app.function
def test_two_pad_minimum_squeeze_matches_a_linear_program():
    # Two pads, each a friction disc of radius mu N in the pad plane, drawn as a 64-sided polygon. The LP finds the
    # largest force the two pads give along the needed direction, for a squeeze of 1 N on each pad.
    from scipy.optimize import linprog
    mu, mass, a_up, a_side = 0.6, 0.25, 1.2, 0.8
    k = 64
    ang = 2 * math.pi * np.arange(k) / k
    d = np.array([a_side, 9.81 + a_up]) / math.hypot(a_side, 9.81 + a_up)
    # variables: weights of the polygon corners of pad 1 and pad 2 (each sums to at most N = 1)
    corners = np.c_[np.cos(ang), np.sin(ang)] * mu
    c = -np.r_[corners @ d, corners @ d]
    a_ub = np.array([np.r_[np.ones(k), np.zeros(k)], np.r_[np.zeros(k), np.ones(k)]])
    res = linprog(c, A_ub=a_ub, b_ub=[1.0, 1.0], bounds=(0, None), method="highs")
    per_unit_squeeze = -res.fun  # force along d per newton of squeeze on each pad
    n_lp = needed_force(mass, a_up, a_side) / per_unit_squeeze * 2.0  # summed squeeze of both pads
    n_closed = min_squeeze(mass, a_up, a_side, mu)
    # The polygon lies inside the disc and its corners touch it, so the LP needs 1 to 1/cos(pi/64) times more.
    assert 1.0 - 1e-9 <= n_lp / n_closed <= 1.0 / math.cos(math.pi / k) + 1e-9


@app.function
def test_smoothstep_peak_acceleration():
    d, v = 0.30, 0.15
    t_total = d / v
    t = np.linspace(0.0, t_total, 200_001)
    s = t / t_total
    x = d * s * s * (3.0 - 2.0 * s)
    acc = np.gradient(np.gradient(x, t), t)
    assert abs(np.max(np.abs(acc[100:-100])) - smooth_peak_accel(d, v)) < 1e-3 * smooth_peak_accel(d, v)


@app.function
def test_monitor_matches_a_window_search():
    # An independent count: the success time is the first tick that closes 30 ticks in a row with all
    # positions within 10 mm of the window start, where a window starts at a held tick after a gap or a slip.
    rng = np.random.default_rng(4)
    for _ in range(300):
        n = 60
        held = rng.uniform(size=n) > 0.05
        pos = np.cumsum(rng.normal(0.0, 0.004, n))
        ok, streak, _, _, trace = run_monitor(held, pos, 30, 0.010)
        start, ref, count = None, None, 0
        for i in range(n):
            if not held[i]:
                ref, count = None, 0
                continue
            if ref is None or abs(pos[i] - ref) > 0.010:
                ref, count = pos[i], 0
            count += 1
            assert trace[i] == count
        assert ok == (count >= 30) and streak == count


@app.function
def test_measured_creep_stays_inside_the_window():
    m, c = measured(), code_constants()
    for v in (m["tidybot_creep_max_mm_s"], m["g1_creep_max_mm_s"]):
        assert v * c["hold_s"] < 1000.0 * c["max_slip_m"]
        ok, *_ = run_monitor([True] * 40, slip_trace(v, 0.0, 99.0, 4.0), 30, c["max_slip_m"])
        assert ok


@app.function
def test_counter_numbers_and_fall_time():
    # Free fall from rest against a fine Euler integration; the Wilson bounds of 186 of 200 against the formula.
    h, dt, z, v, t = 0.10, 1e-6, 0.0, 0.0, 0.0
    while z < h:
        v += 9.81 * dt
        z += v * dt
        t += dt
    assert abs(t - fall_time(0.10)) < 1e-4
    m = measured()
    k, n, zq = m["counter_tb_successes"], m["counter_tb_episodes"], 1.959963984540054
    p = k / n
    c = (p + zq * zq / (2 * n)) / (1 + zq * zq / n)
    half = zq * math.sqrt(p * (1 - p) / n + zq * zq / (4 * n * n)) / (1 + zq * zq / n)
    assert abs(c - half - m["counter_tb_wilson95"][0]) < 1e-6 and abs(c + half - m["counter_tb_wilson95"][1]) < 1e-6
    assert m["counter_tb_slip_max_mm"] < 1000.0 * code_constants()["max_slip_m"]


@app.function
def test_quiz_answers():
    assert abs(0.25 * 9.81 - 2.4525) < 1e-12
    assert abs(0.5 * 10.0 - 5.0) < 1e-12
    assert abs(friction_use(3.0, 10.0, 0.5) - 0.6) < 1e-12
    assert abs(needed_force(1.0, 9.81 / 2, 0.0) / needed_force(1.0, 0.0, 0.0) - 1.5) < 1e-12
    assert abs(friction_use(2.0, 20.0, 0.5) / friction_use(2.0, 10.0, 0.5) - 0.5) < 1e-12
    assert abs(0.2 * 3.0 - 0.6) < 1e-12
    assert int(math.ceil(3.0 * 10.0 - 1e-9)) == 30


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
    assert flows.svg("54_friction_hold") == flow_svg()


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            # Holding by friction: two fingers, the friction cone, remove and hold

            **Analogy.** Pick up a full glass between your thumb and one finger. Squeeze too little, and it slides down.
            Squeeze firmly, and it stays, even when you walk with it.

            Our robots hold objects only by friction at the fingers. There is no glue, no magnet and no hidden joint.
            In the remove-and-hold task the robot lifts an object off its support, backs away and holds it still.
            This notebook shows when friction is enough, and how the code decides that a hold counts.
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. The dashed frame marks the part where only friction holds the object.
            The green check at the end reads the contacts at every tick.

            | Where this idea lives in the repository | File |
            |---|---|
            | Hold check, contact forces, friction use | [`real2sim2real/robots/hold.py`](../../real2sim2real/robots/hold.py) |
            | TidyBot: close, lift, retract, back away, hold | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py) |
            | G1: grasp, lift, step back, hold | [`real2sim2real/robots/g1.py`](../../real2sim2real/robots/g1.py) |
            | Grip bench: squeeze, creep, load | [`real2sim2real/results/tidybot_grip_bench.json`](../../real2sim2real/results/tidybot_grip_bench.json) |
            | Tests of the hold check | [`real2sim2real/tests/test_hold.py`](../../real2sim2real/tests/test_hold.py) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [A grasp by friction alone](09_friction_grasp.py) | the lift condition and the friction test of the G1 hand |
            | [MuJoCo soft contact](40_mujoco_soft_contact.py) | how the simulator computes contact forces |
            | [Soft motors](53_soft_motors_pd.py) | the smooth moves whose acceleration the grip must carry |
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
    ## 1. One finger, one cone

    A finger touches the side of a tin. What can it do? It can press into the tin (T3). It cannot pull.
    Along the surface, friction holds the finger in place. But friction has a limit.
    T1 gives the limit: the sliding force may be at most $\mu$ times the press.
    The number $\mu$ is the **friction coefficient**: rubber on metal is near 1, ice is near 0.
    Draw all forces the finger can give without sliding. They fill a cone around the press direction.
    That is the **friction cone**.

    **Analogy.** Lean a ladder against a wall. A steep ladder stays. A ladder that leans too flat slides away.
    "Too flat" means its push has left the cone of the floor.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, cone_widget, mo):
    _v = cone_widget.values
    _half = math.atan(_v["mu"])
    _len = max(_v["fn"], math.hypot(_v["fn"], _v["ft"])) * 1.15
    _edges = [{"x": 0.0, "y": 0.0, "id": "left"}, {"x": -_len * math.sin(_half), "y": _len * math.cos(_half), "id": "left"},
              {"x": 0.0, "y": 0.0, "id": "right"}, {"x": _len * math.sin(_half), "y": _len * math.cos(_half), "id": "right"}]
    cone_use = friction_use(_v["ft"], _v["fn"], _v["mu"])
    _inside = cone_use <= 1.0
    cone_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-span, span], label: "force along the surface (N)" },
            y: { domain: [-0.1 * span, span], label: "press into the tin (N)" },
            marks: [
                Plot.areaY(fill, { x: "x", y1: "y1", y2: "y2", fill: "#6f5cbd", fillOpacity: 0.12 }),
                Plot.line(edges, { x: "x", y: "y", z: "id", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.arrow(force, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: color, strokeWidth: 3 }),
                Plot.ruleY([0], { stroke: "#444444" }),
            ],
        })
        """,
        variables={"edges": _edges,
                   "fill": [{"x": float(x), "y1": abs(float(x)) / _v["mu"], "y2": _len * math.cos(_half)}
                            for x in np.linspace(-_len * math.sin(_half), _len * math.sin(_half), 41)],
                   "force": [{"x": _v["ft"], "y": _v["fn"]}],
                   "color": "#147a68" if _inside else "#b45b1b", "span": float(_len * 1.1)},
        width=420,
        height=360,
    )
    mo.vstack(
        [
            cone_plot,
            mo.md("The purple wedge is the friction cone. The arrow is the force the finger must give. "
                  "Teal: inside, the finger sticks. Orange: outside, it slides."),
        ]
    )
    return (cone_use,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. The finger presses with force $f_n$, straight into the surface.
    2. Friction can give at most $\mu f_n$ along the surface.
    3. Find the sliding force $f_t$ that the hold needs.
    4. If $f_t \le \mu f_n$, the finger sticks. If not, it slides.
    5. The **friction use** $f_t / (\mu f_n)$ tells how much of the limit is spent. 1 is the edge.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    cone_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{use} &= \frac{\note{ft}{\tangle{ft}}}{\note{mu}{\tangle{mu}} \cdot \note{fn}{\tangle{fn}}}"
                r"\end{aligned}"
            ),
            parameters={
                "ft": {"value": 3.0, "min_value": 0.0, "max_value": 20.0, "step": 0.1, "digits": 1, "color": DATA},
                "mu": {"value": 0.5, "min_value": 0.05, "max_value": 1.5, "step": 0.05, "digits": 2, "color": MODEL},
                "fn": {"value": 10.0, "min_value": 0.5, "max_value": 20.0, "step": 0.5, "digits": 1, "color": STATE},
            },
            notes={"ft": "sliding force the hold needs", "mu": "friction coefficient", "fn": "press of the finger"},
            theme="light",
        )
    )
    return (cone_widget,)


@app.cell(hide_code=True)
def _(cone_use, cone_widget, mo):
    _v = cone_widget.values
    mo.vstack(
        [
            cone_widget,
            mo.md(
                rf"""
                The finger can hold up to $\mu f_n = {_v["mu"] * _v["fn"]:.2f}$ N along the surface.
                The hold needs {_v["ft"]:.1f} N, so the friction use is {cone_use:.2f}:
                {"the finger sticks" if cone_use <= 1.0 else "the finger slides"}.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    mo.md(rf"""
    Our code measures this at every held tick. `object_contacts` in
    [`robots/hold.py`](../../real2sim2real/robots/hold.py), lines 59 to 97, reads each contact force of the hand.
    It adds the sliding parts and divides by the sum of $\mu f_n$.
    That is the friction use of the whole hand.
    The fingers of the G1 have $\mu = {_c["g1_hand_friction"]}$ (`HAND_FRICTION` in
    [`robots/g1.py`](../../real2sim2real/robots/g1.py), line 60).
    The TidyBot pads keep the values of the robot model: {_m["tidybot_pad_friction"][0]} and
    {_m["tidybot_pad_friction"][1]} (MuJoCo Menagerie, `stanford_tidybot/tidybot.xml`, lines 58 to 63).
    What happens when $\mu$ is far too small is the topic of [A grasp by friction alone](09_friction_grasp.py).

    **Do.** Predict first, then drag to check:

    1. Raise the needed force until the arrow turns orange. What is the use then?
    2. Halve $\mu$. Does the cone get wider or narrower?
    3. Press harder with $f_n$. What happens to the use?
    """)
    return


@app.cell(hide_code=True)
def _(cone_use, cone_widget, mo):
    _v = cone_widget.values
    mo.md(rf"""
    **Observe.** The cone opens by $\arctan\mu = {math.degrees(math.atan(_v["mu"])):.1f}°$ to each side.
    A harder press makes the cone taller, so the same sliding force fits more easily. Now the use is {cone_use:.2f}.

    **Gap check.** In the simulator a contact is soft. A held object creeps a tiny bit even inside the cone.
    Section 3 measures that creep.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cone = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_cone])
    return (check_cone,)


@app.cell(hide_code=True)
def _(check_cone, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_cone.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Two pads carry the weight, also while the hand moves

    Now two pads squeeze a tin from both sides. The tin does not fly sideways.
    So by Newton (T2) the two presses cancel: each pad presses with the same force.
    Gravity pulls the tin down with $m g$. The friction of both pads must hold it up.
    Each pad gives at most $\mu$ times its press, so both together give at most $\mu$ times the **summed squeeze**.
    But the robot also moves the tin. When the hand speeds up by $a$, the tin must speed up too.
    Newton (T2) says the pads must then give $m(g + a)$, the weight plus the push.
    Up and sideways add as arrows: the size is $m\,\lvert g + a \rvert$.

    **Analogy.** Hold a full bag and jump on the spot. On the way up, the bag feels heavier.
    Your grip must be firm enough for the heaviest moment, not for the bag at rest.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, move_widget):
    _v = move_widget.values
    _need = needed_force(_v["m"], _v["az"], _v["ah"])
    _limit = _v["mu"] * _v["n"]
    move_use = _need / _limit
    _t = np.linspace(0.0, 2.0 * math.pi, 121)
    _disc = [{"x": float(_limit * math.cos(a)), "y": float(_limit * math.sin(a))} for a in _t]
    _span = 1.15 * max(_limit, _need)
    move_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-span, span], label: "sideways along the pads (N)" },
            y: { domain: [-span, span], label: "up along the pads (N)" },
            marks: [
                Plot.line(disc, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.arrow(need, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: color, strokeWidth: 3 }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", r: 3, fill: "#444444" }),
            ],
        })
        """,
        variables={"disc": _disc, "need": [{"x": _v["m"] * _v["ah"], "y": _v["m"] * (9.81 + _v["az"])}],
                   "color": "#147a68" if move_use <= 1.0 else "#b45b1b", "span": float(_span)},
        width=400,
        height=400,
    )
    mo.vstack(
        [
            move_plot,
            mo.md("Seen from the side of a pad. The purple circle holds every force that both pads can give "
                  "along their surfaces. The arrow is what the tin needs. Teal: held. Orange: it slips."),
        ]
    )
    return (move_use,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Add the weight and the push for the motion: $m\,(g + a)$, as arrows.
    2. Take its size: $m\,\lvert g + a \rvert$.
    3. Both pads together give at most $\mu$ times the summed squeeze $N$.
    4. The tin stays in the hand if $m\,\lvert g + a \rvert \le \mu N$.
    5. The smallest squeeze that still holds is $N_\text{min} = m\,\lvert g + a \rvert / \mu$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    move_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"m\,\lvert g + a \rvert &\le \mu N,\quad m = \note{m}{\tangle{m}}\,\text{kg} \\"
                r"a_\uparrow &= \note{az}{\tangle{az}},\ \ a_\rightarrow = \note{ah}{\tangle{ah}}\ \text{m/s}^2 \\"
                r"\mu &= \note{mu}{\tangle{mu}},\ \ N = \note{n}{\tangle{n}}\ \text{N}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 0.25, "min_value": 0.05, "max_value": 3.0, "step": 0.05, "digits": 2, "color": DATA},
                "az": {"value": 2.0, "min_value": -5.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": STATE},
                "ah": {"value": 1.0, "min_value": -10.0, "max_value": 10.0, "step": 0.5, "digits": 1, "color": STATE},
                "mu": {"value": 0.6, "min_value": 0.05, "max_value": 1.5, "step": 0.05, "digits": 2, "color": MODEL},
                "n": {"value": 20.0, "min_value": 1.0, "max_value": 120.0, "step": 1.0, "digits": 0, "color": STATE},
            },
            notes={"m": "mass of the object", "az": "hand speeds up upward", "ah": "hand speeds up sideways",
                   "mu": "friction coefficient", "n": "summed squeeze of both pads"},
            theme="light",
        )
    )
    return (move_widget,)


@app.cell(hide_code=True)
def _(mo, move_use, move_widget):
    _v = move_widget.values
    _need = needed_force(_v["m"], _v["az"], _v["ah"])
    mo.vstack(
        [
            move_widget,
            mo.md(
                rf"""
                The tin needs {_need:.2f} N along the pads. The pads give at most {_v["mu"] * _v["n"]:.1f} N.
                Friction use: {move_use:.2f}. The smallest squeeze that holds is
                {min_squeeze(_v["m"], _v["az"], _v["ah"], _v["mu"]):.2f} N.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _tb_lo, _tb_hi = min(_m["tidybot_pad_normal_n"]), max(_m["tidybot_pad_normal_n"])
    _use_tb = _m["weight_n"] / (min(_m["tidybot_pad_friction"]) * _tb_lo)
    _use_g1 = _m["weight_n"] / (_c["g1_hand_friction"] * _m["g1_carry_force_min_n"])
    _a_lift = smooth_peak_accel(0.12, _c["lift_speed_m_s"])
    _a_back = smooth_peak_accel(0.30, _c["base_speed_m_s"])
    mo.md(rf"""
    Our code closes the fingers until they press hard enough. The TidyBot expert closes the gripper step by step.
    It stops when both pads touch and press {_c["tidybot_grip_force_n"]:.0f} N together
    ([`robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), lines 885 to 891).
    The G1 stops at {_c["g1_grip_force_n"]:.0f} N, when the thumb and one finger touch
    ([`robots/g1.py`](../../real2sim2real/robots/g1.py), lines 868 to 875).
    The servos then press on. The grip bench measured a summed squeeze of {_tb_lo:.1f} N to {_tb_hi:.1f} N.
    The TidyBot tin weighs {_m["weight_n"]:.2f} N
    ([`results/tidybot_grip_bench.json`](../../real2sim2real/results/tidybot_grip_bench.json)).
    The pads carry the higher contact priority in the robot model.
    So a contact takes the pad friction: {_m["tidybot_pad_friction"][0]} or {_m["tidybot_pad_friction"][1]}.
    So a still hold spends at most {100 * _use_tb:.1f} % of the friction. On the G1 the weakest squeeze while walking was
    {_m["g1_carry_force_min_n"]:.1f} N with $\mu$ = {_c["g1_hand_friction"]}: a use of {100 * _use_g1:.1f} %
    ([`results/g1_expert_tabletop_r2s.json`](../../real2sim2real/results/g1_expert_tabletop_r2s.json)).
    The moves are gentle. The lift of 0.12 m at {_c["lift_speed_m_s"]} m/s peaks at {_a_lift:.2f} m/s².
    A base that backs 0.30 m at {_c["base_speed_m_s"]} m/s peaks at {_a_back:.2f} m/s².
    Both are small next to $g$ = {_c["g"]} m/s².

    The remove-and-hold runs measure all of this. The scene is the counter of Mip-NeRF 360.
    The robot lifts a white candle of {_m["counter_weight_n"]:.2f} N off a kitchen counter
    ([`results/mipnerf360_counter_tidybot.json`](../../real2sim2real/results/mipnerf360_counter_tidybot.json)).
    While the TidyBot held it, the hand force on the candle averaged {_m["counter_tb_force_over_weight"]:.3f} weights.
    That is Newton's balance (T2).
    The friction use was {_m["counter_tb_use_mean"]:.2f} on average and {_m["counter_tb_use_peak"]:.2f} at its highest.
    The weight alone would need about {_m["counter_weight_n"] / (min(_m["tidybot_pad_friction"]) * _m["counter_tb_normal_n"]):.2f}.
    The rest comes from the two pads pushing along the candle against each other. These inner forces cancel.
    The G1 hand works nearer the edge of its cones.
    Its use was {_m["counter_g1_use_mean"]:.2f} on average and {_m["counter_g1_use_peak"]:.2f} at its highest. It held the candle in {_m["counter_g1_successes"]} of
    {_m["counter_g1_episodes"]} new episodes
    ([`results/mipnerf360_counter_g1.json`](../../real2sim2real/results/mipnerf360_counter_g1.json)).

    **Do.** Predict first, then drag to check:

    1. Set $a_\uparrow$ to $9.8$. How much more squeeze does the tin need than at rest?
    2. Set $a_\uparrow$ to $-9.8$: the hand falls freely. What must friction give?
    3. Make the object 2 kg. Is a squeeze of 20 N still enough?
    """)
    return


@app.cell(hide_code=True)
def _(mo, move_use, move_widget):
    _v = move_widget.values
    _rest = needed_force(_v["m"], 0.0, 0.0)
    mo.md(rf"""
    **Observe.** At rest the tin needs {_rest:.2f} N. With your motion it needs
    {needed_force(_v["m"], _v["az"], _v["ah"]) / _rest:.2f} times as much. The friction use is {move_use:.2f}.
    An upward push adds to the need. A free fall removes it: the tin then floats in the hand.

    **Gap check.** A tin held off its centre also wants to turn in the hand.
    The fingers must then resist a twist as well, which this flat picture leaves out.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_move = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_move])
    return (check_move,)


@app.cell(hide_code=True)
def _(check_move, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_move.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    ## 3. Remove and hold: the check that counts

    In the **remove-and-hold** task the robot takes an object off its support and holds it in the air.
    When has it done that? A camera cannot tell from one picture. So the code reads the contacts at every tick.
    A **tick** is one control step: {_c["control_hz"]:.0f} per second. A tick counts as **held** when four things are true.
    The object is lifted {100 * _c["min_height_m"]:.0f} cm above the support top. It touches nothing but the hand.
    The hand touches it from two sides. It is removed: outside the support top, or carried
    {100 * _c["carry_m"]:.0f} cm. Then the hold needs {_c["hold_s"]:.0f} s of held ticks in a row.
    In that window the object may move less than {1000 * _c["max_slip_m"]:.0f} mm in the hand.
    A bigger slip starts the window again.

    **Analogy.** A referee counts a ball as caught only when the player holds it still for a moment.
    A juggle in between starts the count again.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, hold_widget, mo):
    _v = hold_widget.values
    _c = code_constants()
    _need = int(math.ceil(_c["hold_s"] * _c["control_hz"] - 1e-9))
    _n = _need + _c["extra_hold_ticks"]
    hold_pos = slip_trace(_v["v"], _v["jolt"], _v["tj"], _n / _c["control_hz"])
    hold_result = run_monitor([True] * _n, hold_pos, _need, _c["max_slip_m"])
    _rows = [{"t": (i + 1) / _c["control_hz"], "mm": 1000.0 * float(p), "count": int(k)}
             for i, (p, k) in enumerate(zip(hold_pos, hold_result[4]))]
    slip_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "time in the hold (s)" },
            y: { grid: true, label: "object moved in the hand (mm)" },
            marks: [
                Plot.ruleY([10], { stroke: "#6f5cbd", strokeDasharray: "4,4", strokeWidth: 2 }),
                Plot.line(rows, { x: "t", y: "mm", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(rows, { x: "t", y: "mm", r: 2, fill: "#b45b1b" }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=330,
        height=280,
    )
    count_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "time in the hold (s)" },
            y: { domain: [0, need + 12], grid: true, label: "held ticks in a row" },
            marks: [
                Plot.ruleY([need], { stroke: "#6f5cbd", strokeDasharray: "4,4", strokeWidth: 2 }),
                Plot.line(rows, { x: "t", y: "count", stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "need": _need},
        width=330,
        height=280,
    )
    mo.vstack(
        [
            mo.hstack([slip_plot, count_plot], justify="start", gap=1),
            mo.md("Left: how far the object moved in the hand; the dashed line is 10 mm. Right: the count of "
                  "held ticks in a row; the dashed line is the count that wins. The toy starts at the still hold."),
        ]
    )
    return hold_pos, hold_result


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, as `HoldMonitor.update` runs it:

    1. At each tick, test the four conditions.
    2. If one fails, set the count to zero.
    3. At the first held tick, note where the object sits in the hand.
    4. If it moves more than 10 mm from there, note the new place and count from zero again.
    5. Count the tick. A count of 30 in a row is a success.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    hold_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{slip}(t) &= \note{v}{\tangle{v}}\,\tfrac{\text{mm}}{\text{s}} \cdot t + \text{jolt} \\"
                r"\text{jolt} &= \note{j}{\tangle{jolt}}\,\text{mm}\ \text{at}\ t = \note{tj}{\tangle{tj}}\,\text{s}"
                r"\end{aligned}"
            ),
            parameters={
                "v": {"value": 0.2, "min_value": 0.0, "max_value": 6.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "jolt": {"value": 0.0, "min_value": 0.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": DATA},
                "tj": {"value": 1.5, "min_value": 0.1, "max_value": 3.9, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={"v": "steady creep in the hand", "j": "a sudden slip", "tj": "when it happens"},
            theme="light",
        )
    )
    return (hold_widget,)


@app.cell(hide_code=True)
def _(hold_pos, hold_result, hold_widget, mo):
    _c = code_constants()
    _ok, _streak, _best, _restarts, _ = hold_result
    mo.vstack(
        [
            hold_widget,
            mo.md(
                rf"""
                The object moved {1000 * float(hold_pos[-1]):.1f} mm in {len(hold_pos) / _c["control_hz"]:.0f} s.
                The window started again {_restarts} times. The last count is {_streak} ticks:
                {"a success" if _ok else "no success"}.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    mo.md(rf"""
    Our code: `HoldSpec` and `HoldMonitor` in [`robots/hold.py`](../../real2sim2real/robots/hold.py),
    lines 36 to 56 and 100 to 158. `hold_sample` in [`robots/tidybot.py`](../../real2sim2real/robots/tidybot.py),
    lines 516 to 532, tests the four conditions at every tick.
    The TidyBot expert lifts, pulls the object back over the table edge and backs the base away
    at {_c["base_speed_m_s"]} m/s. Then it holds still for the window and 1 s more (lines 908 to 925).
    The G1 brings the hand closer to its body and steps back {_c["g1_back_m"]} m
    ([`robots/g1.py`](../../real2sim2real/robots/g1.py)).
    How much does a held tin creep? The grip benches held a tin still for 2 s. The fastest creep was
    {_m["tidybot_creep_max_mm_s"]:.3f} mm/s on the TidyBot and {_m["g1_creep_max_mm_s"]:.3f} mm/s on the G1.
    In a 3 s window that is {_m["tidybot_creep_max_mm_s"] * _c["hold_s"]:.2f} mm and
    {_m["g1_creep_max_mm_s"] * _c["hold_s"]:.2f} mm, far below the 10 mm limit.
    Why {_c["hold_s"]:.0f} s? An object that slips out falls {100 * _c["min_height_m"]:.0f} cm in
    {fall_time(_c["min_height_m"]):.2f} s. The window is {_c["hold_s"] / fall_time(_c["min_height_m"]):.0f} times longer,
    so a grasp that fails shows inside it.
    In the counter scene the TidyBot held the candle in {_m["counter_tb_successes"]} of {_m["counter_tb_episodes"]} new episodes.
    The Wilson 95 % interval runs from {_m["counter_tb_wilson95"][0]:.3f} to {_m["counter_tb_wilson95"][1]:.3f}.
    The largest slip inside a hold window was {_m["counter_tb_slip_max_mm"]:.2f} mm, under the limit.

    **Do.** Predict first, then drag to check:

    1. Raise the creep until the hold fails. At what speed does that happen?
    2. Add a 12 mm jolt at 1.5 s. Does the hold still pass in the 4 s the expert holds?
    3. Move that jolt to 0.5 s. What changes?
    """)
    return


@app.cell(hide_code=True)
def _(hold_result, mo):
    _c = code_constants()
    _ok, _streak, _best, _restarts, _ = hold_result
    _limit_speed = 1000.0 * _c["max_slip_m"] / _c["hold_s"]
    mo.md(rf"""
    **Observe.** A steady creep below {_limit_speed:.2f} mm/s always passes: 3 s of creep stay under 10 mm.
    A jolt restarts the count, and the restart must still leave 30 ticks before the hold ends.
    The best count in this run was {_best} ticks.

    **Gap check.** The check only reads contacts and positions in the simulator.
    A real robot would need sensors to know them, and it would see noise.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_hold = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_hold])
    return (check_hold,)


@app.cell(hide_code=True)
def _(check_hold, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_hold.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: two pads give at most mu times the summed squeeze": mo.md(r"""
            Why can we add the two pads? Each pad sticks while its sliding force is at most $\mu N_i$ (T1).
            The two sliding forces add as arrows. The longest sum comes when both point the same way:
            $\mu N_1 + \mu N_2 = \mu N$. No split of the load can do better, by the triangle rule.
            The test `test_two_pad_minimum_squeeze_matches_a_linear_program` finds the best split with a linear program.
            """),
            "Derivation: the moving tin needs m |g + a|": mo.md(r"""
            Why add the acceleration? Newton (T2): the pad forces plus gravity equal $m a$.
            So the pads give $m a - m\,\vec g = m\,(a + g\,\hat z)$, the weight plus the push.
            Its size is $m\,\lvert g + a \rvert$. With $a = 0$ this is the weight $m g$.
            """),
            "Derivation: the peak acceleration of a smooth move": mo.md(r"""
            Why $6 d / T^2$? A smoothstep move is $x(t) = d\,(3 s^2 - 2 s^3)$ with $s = t/T$.
            Two derivatives give $\ddot x = \tfrac{d}{T^2}(6 - 12 s)$. Its largest size is at the start and the end:
            $6 d / T^2$. The test `test_smoothstep_peak_acceleration` checks it with finite differences.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _need = needed_force(0.5, 2.0, 0.0)
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A 0.5 kg box is lifted with an upward acceleration of 2 m/s².
            The pads have $\mu = 0.5$. What summed squeeze do they need at least? Answer aloud before you open it.
            """),
            mo.accordion({"Answer": mo.md(
                rf"""Friction must give $m(g + a) = 0.5 \times (9.81 + 2) = {_need:.2f}$ N.
                So the squeeze must be at least ${_need:.2f} / 0.5 = {_need / 0.5:.1f}$ N."""
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and its rule in steps.
            Then read the force balance in the docstring of `robots/hold.py`.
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
