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
    """Surprises of the G1 walking task, as the code sets them.

    gravity: real2sim2real/robots/g1_loco/env.py line 35. push_every_s, push_dv_ms: env.py line 68.
    payload_max_kg, payload_p_none, payload_every_s: env.py line 74. segment_s, p_default: arms.py lines 15 and 16.
    friction, frictionloss_scale, armature_scale, mass_scale, torso_kg: env.py domain_randomize, lines 417 to 422.
    base_height_m: layout.py line 26. foot_half_m: model.py line 50 (FOOT_BOX half length). dt: layout.py line 35.
    """
    return {
        "gravity": 9.81, "push_every_s": (5.0, 10.0), "push_dv_ms": (0.1, 1.5),
        "payload_max_kg": 0.5, "payload_p_none": 0.3, "payload_every_s": (5.0, 15.0),
        "segment_s": (1.0, 3.0), "p_default": 0.2,
        "friction": (0.4, 1.0), "frictionloss_scale": (0.5, 2.0), "armature_scale": (1.0, 1.05),
        "mass_scale": (0.9, 1.1), "torso_kg": (-1.0, 1.0),
        "base_height_m": 0.755, "foot_half_m": 0.09, "dt": 0.02,
    }


@app.function
def measured():
    """Numbers of the G1 with hands and of its sim2sim test.

    Model numbers: computed by interactive_math/real2sim2real/g1_model_facts.py from robots/g1_loco/model.py
    build_model(), MuJoCo 4.0.1, mj_forward at the key "knees_bent".
    total_kg: body_subtreemass of the world body. arm_kg: body_subtreemass of right_shoulder_pitch_link.
    com_height_m: height of the whole-body centre of mass (subtree_com of the world body).
    front_margin_m, back_margin_m: along x from the centre of mass to the front and back edge of the right foot box.
    Right arm straight and level forward (shoulder pitch -0.69 rad, shoulder roll 0, elbow 0, palm at shoulder height):
    arm_dx_m is the forward move of the arm's centre of mass, palm_x_m the palm ahead of the start centre of mass,
    com_dx_arm_m the measured forward move of the whole-body centre of mass, shoulder_palm_m shoulder to palm.
    palm_x0_m: the palm ahead of the centre of mass at the start pose.
    palm_offset_m: from the right palm site to the centre of mass of the right hand body (right_wrist_yaw_link).
    Evaluation: results/g1_loco.json runs[3].eval (the selected run seed3): episodes, seconds, and for the
    conditions no_payload and payload_0.3kg_one_hand the keys falls and segment_err_xy_l2_mean.
    """
    return {
        "total_kg": 34.394, "arm_kg": 4.046, "com_height_m": 0.666,
        "front_margin_m": 0.08975, "back_margin_m": 0.09025,
        "arm_dx_m": 0.1390, "palm_x_m": 0.3322, "palm_x0_m": 0.1110, "com_dx_arm_m": 0.01635,
        "shoulder_palm_m": 0.353, "palm_offset_m": 0.0026,
        "eval_episodes": 100, "eval_seconds": 20.0, "eval_load_kg": 0.3,
        "falls_none": 0, "falls_load": 0, "err_none_ms": 0.0557, "err_load_ms": 0.056,
    }


@app.function
def weighted_mean(masses, positions):
    """Centre of mass of point parts: sum m_i x_i / sum m_i (T1). positions: one row per part."""
    m = np.asarray(masses, dtype=float)
    x = np.asarray(positions, dtype=float)
    return (m[:, None] * x.reshape(len(m), -1)).sum(axis=0) / m.sum()


@app.function
def com_shift(total_kg, arm_kg, arm_dx, load_kg, load_x):
    """Forward move of the whole centre of mass when the arm's centre moves by arm_dx and a load sits at load_x.

    Positions count from the start centre of mass. From T1: (arm_kg arm_dx + load_kg load_x) / (total_kg + load_kg).
    """
    return (arm_kg * arm_dx + load_kg * load_x) / (total_kg + load_kg)


@app.function
def reach_pose(a):
    """Toy between two measured poses: a = 0 is the start pose, a = 1 the arm straight forward.

    Returns (forward move of the arm's centre, palm ahead of the start centre of mass), each slid on a straight line.
    """
    m = measured()
    return a * m["arm_dx_m"], m["palm_x0_m"] + a * (m["palm_x_m"] - m["palm_x0_m"])


@app.function
def arm_reach_sequence(seconds, dt, seed):
    """One number a(t) in [0, 1] for how far the arm is out, drawn with the rule of env.py.

    As _sample_goal, _sample_T and _seg_target (env.py lines 148 to 172): segments of 1 to 3 s, a goal amplitude
    uniform in [0, 1] or, with probability 0.2, the start pose (0); the smoothstep 3s^2 - 2s^3 in between. Seeded.
    """
    c = code_constants()
    rng = np.random.default_rng(seed)

    def goal():
        return 0.0 if rng.uniform() < c["p_default"] else float(rng.uniform(0.0, 1.0))

    start, end, t, span = 0.0, goal(), 0.0, float(rng.uniform(*c["segment_s"]))
    out = []
    for _ in range(int(round(seconds / dt))):
        s = min(max(t / span, 0.0), 1.0)
        out.append(start + (end - start) * s * s * (3.0 - 2.0 * s))
        t += dt
        if t >= span:
            start, end, t, span = end, goal(), 0.0, float(rng.uniform(*c["segment_s"]))
    return np.array(out)


@app.function
def payload_wrench(kg, r, g=9.81):
    """The hand load as env.py _payload_wrench (lines 201 to 207): force (0, 0, -m g) and its torque r x f.

    r runs from the hand body's centre of mass to the palm. Returns (force, torque) as arrays.
    """
    f = np.array([0.0, 0.0, -g * kg])
    return f, np.cross(np.asarray(r, dtype=float), f)


@app.function
def capture_distance(v, h, g=9.81):
    """Capture point of the linear inverted pendulum (Pratt et al. 2006): v sqrt(h / g) ahead of the centre of mass."""
    return v * math.sqrt(h / g)


@app.function
def largest_catch(margin, h, g=9.81):
    """The largest push speed whose capture point stays on the foot: margin sqrt(g / h)."""
    return margin * math.sqrt(g / h)


@app.function
def lipm_path(v0, h, p, t, g=9.81):
    """Closed form of x'' = (g / h)(x - p) with x(0) = 0, x'(0) = v0: the centre of mass over a fixed foot point p."""
    w = math.sqrt(g / h)
    t = np.asarray(t, dtype=float)
    return p - p * np.cosh(w * t) + (v0 / w) * np.sinh(w * t)


@app.function
def lipm_simulate(v0, h, p, seconds, dt, g=9.81):
    """The same pendulum stepped numerically (classic Runge-Kutta, order 4). Returns final position and speed."""
    w2 = g / h
    x, v = 0.0, v0
    for _ in range(int(round(seconds / dt))):
        k1x, k1v = v, w2 * (x - p)
        k2x, k2v = v + 0.5 * dt * k1v, w2 * (x + 0.5 * dt * k1x - p)
        k3x, k3v = v + 0.5 * dt * k2v, w2 * (x + 0.5 * dt * k2x - p)
        k4x, k4v = v + dt * k3v, w2 * (x + dt * k3x - p)
        x += dt * (k1x + 2 * k2x + 2 * k3x + k4x) / 6
        v += dt * (k1v + 2 * k2v + 2 * k3v + k4v) / 6
    return x, v


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    m, c = measured(), code_constants()
    return [
        ("What is the centre of mass of a robot made of parts?",
         "The mass-weighted mean of the centres of the parts: x = sum $m_{i}$ $x_{i}$ / sum $m_{i}$."),
        ("The G1 raises its right arm straight forward. How far does its whole centre of mass move?",
         f"About {m['com_dx_arm_m'] * 100:.1f} cm: {m['arm_kg']} kg of arm moves {m['arm_dx_m']} m, "
         f"divided by {m['total_kg']} kg."),
        ("Why does the training code add a torque to the hand load?",
         "MuJoCo applies xfrc_applied at the body's centre of mass. Moving the force there from the palm needs "
         "the torque r x f to keep the same push."),
        ("How does the sim2sim test load the hand?",
         "With a real mass body on the hand (model.py build_spec), not with a force."),
        ("Where does a pushed body come to rest in the linear inverted pendulum model?",
         "Over the capture point, v sqrt(h/g) ahead of its centre of mass."),
        ("Which pushes can the G1 foot catch without a step, in that model?",
         f"Up to about {largest_catch(m['front_margin_m'], m['com_height_m']):.2f} m/s: "
         f"{m['front_margin_m']:.3f} m of foot ahead of the centre, times sqrt(g/h)."),
        ("What does domain randomization change in each training world?",
         "Foot friction 0.4 to 1.0, joint friction loss x0.5 to x2, armature x1 to x1.05, link masses x0.9 to "
         f"x1.1 and the torso mass by plus or minus {c['torso_kg'][1]:.0f} kg."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Centre of mass: weighted mean",
         "The centre of mass of a body made of parts is the mass-weighted mean of the parts' centres: "
         "x = Σ mᵢ xᵢ / Σ mᵢ."),
        ("T2", "Torque is r cross f",
         "A force f that acts at a point r away from a pivot turns the body about that pivot "
         "with the torque τ = r × f."),
        ("T3", "Pendulum model: capture point",
         "In the linear inverted pendulum model (Pratt et al. 2006), a centre of mass at constant height h "
         "with speed v comes to rest over a foot point v √(h/g) ahead of it."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Arms and load shift the centre", ["T1"]),
        ("W", "Hand load as force and torque", ["T2"]),
        ("P", "Big pushes need a step", ["T3", "C"]),
        ("G", "A walker trained with surprises", ["C", "W", "P"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two children sit on a seesaw: 30 kg at x = -1 m and 20 kg at x = +2 m. "
         "Where is their centre of mass?",
         "x = +0.2 m", ["x = +0.5 m", "x = 0 m", "x = -0.2 m"],
         "(30 × (-1) + 20 × 2) / 50 = 0.2 m. The answer 0.5 m is the plain mean of the two places: it forgets the "
         "masses. If this was new, read [Physics: mass and the settle test](08_physics_mass_settle.py), section 3."),
        ("footing", "You push a door 0.8 m from its hinge with 10 N, at a right angle. What is the torque?",
         "8 N·m", ["10 N·m", "12.5 N·m", "0.08 N·m"],
         "Torque = lever × force = 0.8 × 10 = 8 N·m. The answer 10 N·m forgets the lever. "
         "If this was new, read [Pendulum dynamics](../robotics/17_pendulum_dynamics.py), section 1."),
        ("footing", "A broom stands upright on your hand and starts to tip. What happens if you do nothing?",
         "It tips faster and faster", ["It swings back up", "It tips at a steady speed", "It stays where it is"],
         "Upright is an unstable balance: gravity pulls harder the further it tips. "
         "If this was new, read [Pendulum dynamics](../robotics/17_pendulum_dynamics.py), section 3."),
        (1, "The 4.046 kg right arm moves its centre 0.139 m forward. The robot has 34.394 kg. "
         "How far does the whole centre move?",
         "0.016 m", ["0.139 m", "0 m", "0.019 m"],
         "4.046 × 0.139 / 34.394 = 0.016 m (T1). The answer 0.139 m moves the whole robot with the arm. "
         "The answer 0 m thinks a part cannot move the centre; 0.019 m divides by the body without the arm."),
        (1, "A load sits at the palm, 0.33 m ahead of the body centre. Which load moves the whole centre by 1 cm?",
         "About 1.1 kg", ["About 0.03 kg", "About 0.3 kg", "About 34 kg"],
         "m × 0.332 / (34.394 + m) = 0.01 gives m = 1.07 kg. "
         "The answer 0.03 kg compares the distances alone and forgets the mass of the robot."),
        (2, "A 0.3 kg load hangs 0.09 m to the side of the hand body's centre. "
         "What torque does the code add at the centre?",
         "0.26 N·m", ["2.94 N·m", "0.027 N·m", "0 N·m"],
         "τ = r m g = 0.09 × 0.3 × 9.81 = 0.26 N·m (T2). The answer 2.94 N·m is the force alone. "
         "The answer 0.027 N·m forgets g."),
        (2, "The code moves the load force from the palm to the body centre and adds r × f there. "
         "What changes for the robot?",
         "Nothing", ["The hand turns less", "The hand turns more", "The force grows"],
         "A force at one point equals the same force at another point plus r × f. "
         "Without the torque the hand would turn less, so the torque is there to keep the push the same."),
        (3, "h = 0.666 m and g = 9.81 m/s². A push gives the body 0.5 m/s. How far ahead is the capture point?",
         "0.13 m", ["0.5 m", "0.33 m", "0.034 m"],
         "0.5 × √(0.666 / 9.81) = 0.13 m (T3). The answer 0.33 m multiplies the speed by the height."),
        (3, "The push doubles. What happens to the capture distance?",
         "It doubles", ["It grows four times", "It grows by √2", "It stays the same"],
         "v √(h/g) is a straight line in v. The four times comes from energy, which grows with v²."),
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
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1210 388" width="100%" style="max-width:1210px;height:auto" role="img" aria-labelledby="r2s57-surprise-title r2s57-surprise-desc">
<title id="r2s57-surprise-title">Walking with surprises</title>
<desc id="r2s57-surprise-desc">During training the walker gets a walking command and three kinds of surprise: random arm motion, a load in one hand and pushes. The policy learns to walk through all of them.</desc>
<defs><marker id="r2s57-surprise-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect width="100%" height="100%" fill="#ffffff"/>
<rect x="265.0" y="24" width="680.0" height="340.0" rx="16" fill="none" stroke="#1b1b1b" stroke-width="2.5" stroke-dasharray="9 7"/>
<text x="605.0" y="116.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="27" font-weight="700" fill="#1b1b1b" text-anchor="middle">Surprises in training</text>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s57-surprise-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s57-surprise-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s57-surprise-head)"/>
<line x1="905.0" y1="210.0" x2="1031.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s57-surprise-head)"/>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-linecap="round"><path d="M12 88 C30 88 32 60 50 58 S70 30 90 28" stroke-width="3" opacity=".7"/><path d="M12 80 C28 80 28 52 46 50 S66 22 88 20" stroke-width="5" stroke-dasharray="9 7"/><circle cx="12" cy="80" r="7" fill="#fff"/><circle cx="46" cy="50" r="7" fill="#fff"/><circle cx="88" cy="20" r="7" fill="#fff"/></g></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Command</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">vx, vy, turn</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 90 H62 M24 90 V80 H52 V90"/><path d="M38 80 V66 L26 38 L66 20"/><circle cx="38" cy="66" r="6" fill="#fff"/><circle cx="26" cy="38" r="6" fill="#fff"/><path d="M66 20 L76 16 M84 6 L74 10 L80 26 L90 22"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Arm motion</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">random, smooth</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M34 36 C34 14 66 14 66 36"/><path d="M22 46 C22 38 78 38 78 46 L86 84 C86 90 14 90 14 84 Z" fill="#fff"/><text x="50" y="76" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="22" font-weight="700" fill="#f2b200" stroke="none" text-anchor="middle">kg</text></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Hand load</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">0 to 0.5 kg</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><rect x="14" y="14" width="72" height="72" rx="12"/><circle cx="32" cy="32" r="6" fill="#fff" stroke="none"/><circle cx="68" cy="32" r="6" fill="#fff" stroke="none"/><circle cx="50" cy="50" r="6" fill="#fff" stroke="none"/><circle cx="32" cy="68" r="6" fill="#fff" stroke="none"/><circle cx="68" cy="68" r="6" fill="#fff" stroke="none"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Push</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">every 5 to 10 s</text>
<rect x="1035.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1051.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><circle cx="50" cy="16" r="9" fill="#fff"/><path d="M50 28 V58 M50 34 L28 50 M50 34 L74 46 L80 36 M50 58 L36 92 M50 58 L64 92"/></g></g>
<text x="1085" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Walker</text>
<text x="1085" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">stays up</text>
</svg>
"""
# flow figure: end


@app.function
def test_centre_of_mass_formula_against_a_weighted_mean():
    # Twelve random parts (seeded): move one part, add a load, and compare the brute-force weighted means.
    rng = np.random.default_rng(7)
    masses, xs = rng.uniform(0.2, 6.0, 12), rng.uniform(-0.3, 0.3, 12)
    xs = xs - weighted_mean(masses, xs)[0]          # count positions from the start centre of mass
    arm, dx, load, load_x = 3, 0.14, 0.7, 0.33
    moved = xs.copy()
    moved[arm] += dx
    brute = weighted_mean(np.append(masses, load), np.append(moved, load_x))[0]
    assert abs(brute - com_shift(masses.sum(), masses[arm], dx, load, load_x)) < 1e-12


@app.function
def test_measured_arm_shift_matches_the_formula():
    # MuJoCo's whole-body shift for the arm straight forward against m_arm dx / M (rounded inputs: 1e-4).
    m = measured()
    assert abs(com_shift(m["total_kg"], m["arm_kg"], m["arm_dx_m"], 0.0, 0.0) - m["com_dx_arm_m"]) < 1e-4
    assert abs(m["front_margin_m"] + m["back_margin_m"] - 2 * code_constants()["foot_half_m"]) < 1e-4


@app.function
def test_force_at_the_palm_equals_force_at_the_centre_plus_torque():
    # Moment of the same force about 50 random pivots (seeded): at the palm, or at the centre plus r x f.
    rng = np.random.default_rng(3)
    centre, palm = rng.normal(size=3), rng.normal(size=3)
    f, tau = payload_wrench(0.4, palm - centre)
    for pivot in rng.normal(size=(50, 3)):
        assert np.allclose(np.cross(palm - pivot, f), np.cross(centre - pivot, f) + tau, atol=1e-12)
    # A horizontal lever r gives |tau| = r m g.
    _, tau = payload_wrench(0.3, [0.09, 0.0, 0.0])
    assert abs(np.linalg.norm(tau) - 0.09 * 0.3 * 9.81) < 1e-12


@app.function
def test_the_pendulum_comes_to_rest_over_the_capture_point():
    # Runge-Kutta, 1 ms steps, 2 s: with the foot point at the capture point the body stops there
    # (left: x_cp e^(-w t), about 6e-5 m); 1 cm short of it the body runs away. The closed form agrees
    # with the simulation over the first 0.5 s.
    h, v0 = 0.666, 0.5
    xcp = capture_distance(v0, h)
    x, v = lipm_simulate(v0, h, xcp, 2.0, 1e-3)
    assert abs(x - xcp) < 2e-4 and abs(v) < 1e-3
    x_short, _ = lipm_simulate(v0, h, xcp - 0.01, 2.0, 1e-3)
    assert x_short > xcp + 0.5
    x_half, _ = lipm_simulate(v0, h, 0.05, 0.5, 1e-3)
    assert abs(x_half - float(lipm_path(v0, h, 0.05, 0.5))) < 1e-9


@app.function
def test_largest_catch_puts_the_capture_point_on_the_foot_edge():
    m = measured()
    v = largest_catch(m["front_margin_m"], m["com_height_m"])
    assert abs(capture_distance(v, m["com_height_m"]) - m["front_margin_m"]) < 1e-12


@app.function
def test_arm_sequence_follows_the_training_rule():
    # Values stay in [0, 1]; the target moves smoothly: no step between two ticks is larger than the
    # steepest smoothstep slope 1.5 / (1 s) times dt; it rests at segment ends (finite differences).
    dt = code_constants()["dt"]
    a = arm_reach_sequence(60.0, dt, seed=0)
    assert a.min() >= 0.0 and a.max() <= 1.0
    assert np.abs(np.diff(a)).max() <= 1.5 * dt / code_constants()["segment_s"][0] + 1e-12
    s = np.linspace(0.0, 1.0, 100_001)
    slope = np.gradient(s * s * (3 - 2 * s), s)
    assert abs(slope[0]) < 1e-4 and abs(slope[-1]) < 1e-4 and abs(slope.max() - 1.5) < 1e-6


@app.function
def test_quiz_answers():
    # Footing: seesaw 0.2 m; door 8 N m.
    assert abs(weighted_mean([30.0, 20.0], [-1.0, 2.0])[0] - 0.2) < 1e-12
    assert abs(0.8 * 10.0 - 8.0) < 1e-12
    # Section 1: the arm moves the centre 0.016 m; a load of 1.07 kg moves it 1 cm.
    m = measured()
    assert round(com_shift(m["total_kg"], m["arm_kg"], m["arm_dx_m"], 0.0, 0.0), 3) == 0.016
    assert round(m["arm_kg"] * m["arm_dx_m"] / (m["total_kg"] - m["arm_kg"]), 3) == 0.019
    load = 0.01 * m["total_kg"] / (m["palm_x_m"] - 0.01)
    assert abs(com_shift(m["total_kg"], 0.0, 0.0, load, m["palm_x_m"]) - 0.01) < 1e-12 and round(load, 1) == 1.1
    # Section 2: torque 0.26 N m.
    _, tau = payload_wrench(0.3, [0.09, 0.0, 0.0])
    assert round(float(np.linalg.norm(tau)), 2) == 0.26
    # Section 3: capture distance 0.13 m, linear in v.
    assert round(capture_distance(0.5, 0.666), 2) == 0.13
    assert abs(capture_distance(1.0, 0.666) - 2 * capture_distance(0.5, 0.666)) < 1e-12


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
    assert flows.svg("57_walking_with_surprises") == flow_svg()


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
    mo.vstack(
        [
            mo.md(r"""
            # Walking with surprises: moving arms, a heavy hand and a push

            **Analogy.** You stand in a moving bus and the bus brakes. You carry a heavy bag in one hand.
            A friend bumps into you in the playground. Each time your feet and hips fix it, and you keep walking.

            The G1 walker controls only its legs and waist. Its arms belong to another program: they reach, carry and
            let go. So the walker must keep its balance while the arms move. It must also carry a load in one hand
            and survive a push. Training throws all three surprises at it, many times over.
            This notebook measures each surprise with one rule of physics.
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. The orange tile is the walking command.
            The dashed frame holds the three surprises of training. The green figure is the walker that stays up.

            | Where this idea lives in the repository | File |
            |---|---|
            | Arm motion, hand load, pushes, physics dice | [`real2sim2real/robots/g1_loco/env.py`](../../real2sim2real/robots/g1_loco/env.py) |
            | The same arm rule in NumPy | [`real2sim2real/robots/g1_loco/arms.py`](../../real2sim2real/robots/g1_loco/arms.py) |
            | The G1 model, its foot box and the test load | [`real2sim2real/robots/g1_loco/model.py`](../../real2sim2real/robots/g1_loco/model.py) |
            | Test walks with and without a load | [`real2sim2real/results/g1_loco.json`](../../real2sim2real/results/g1_loco.json) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [The G1 walking controller](11_g1_walking.py) | what the walker sees, the gait clock |
            | [Learning to walk by trial and error](56_ppo_trial_and_error.py) | the score card and PPO |
            | [Sim2sim](59_sim2sim.py) | the test walks in a second simulator |
            | [Pendulum dynamics](../robotics/17_pendulum_dynamics.py) | why upright is unstable |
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
    ## 1. Moving arms move the centre of mass

    A standing body stays up while its weight rests over its feet.
    The point that stands for the whole weight is the **centre of mass**.
    T1 says how to find it: the mean of the parts' centres, each counted by its mass.
    So when an arm reaches forward, the centre of mass moves forward too, by a part of the arm's move.
    A load in the hand pulls it further. How far, compared with the size of the foot?

    **Analogy.** You hold a full water bottle out in front of you. You lean back a little without thinking.
    Your body moves its centre back over your feet.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, com_widget, mo):
    _v, _m = com_widget.values, measured()
    _dx_arm, _x_load = reach_pose(_v["a"])
    com_now = com_shift(_m["total_kg"], _m["arm_kg"], _dx_arm, _v["m"], _x_load)
    _rows = [{"x": float(_dx_arm), "part": "arm centre"}, {"x": float(_x_load), "part": "load at the palm"},
             {"x": float(com_now), "part": "whole centre"}]
    side_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 110,
            x: { domain: [-0.15, 0.45], grid: true, label: "forward from the start centre of mass (m)" },
            y: { domain: ["load at the palm", "arm centre", "whole centre", "foot"], label: null },
            marks: [
                Plot.barX([foot], { x1: "x1", x2: "x2", y: "part", fill: "#999999" }),
                Plot.ruleX([0], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX([front], { stroke: "#b45b1b", strokeDasharray: "6,3" }),
                Plot.dot(rows, { x: "x", y: "part", r: 7,
                                 fill: d => d.part === "whole centre" ? "#246bce" : "#147a68" }),
            ],
        })
        """,
        variables={"rows": _rows, "front": _m["front_margin_m"],
                   "foot": {"x1": -_m["back_margin_m"], "x2": _m["front_margin_m"], "part": "foot"}},
        width=620,
        height=220,
    )
    _seq = arm_reach_sequence(10.0, code_constants()["dt"], seed=0)
    _shift = []
    for _a in _seq:
        _arm_dx, _load_x = reach_pose(float(_a))
        _shift.append(com_shift(_m["total_kg"], _m["arm_kg"], _arm_dx, _v["m"], _load_x))
    _ts = np.arange(len(_seq)) * code_constants()["dt"]
    time_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "time (s)" },
            y: { domain: [0, 0.1], grid: true, label: "whole centre forward (m)" },
            marks: [
                Plot.ruleY([front], { stroke: "#b45b1b", strokeDasharray: "6,3" }),
                Plot.line(rows, { x: "t", y: "s", stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": [{"t": float(t), "s": float(s)} for t, s in zip(_ts[::2], _shift[::2])],
                   "front": _m["front_margin_m"]},
        width=620,
        height=200,
    )
    mo.vstack(
        [
            side_plot,
            time_plot,
            mo.md("Top: a side view. Gray bar: the foot box. Dashed orange: its front edge. Blue dot: the whole "
                  "centre of mass. Bottom: 10 s of random arm motion with the training rule. The line shows where the "
                  "whole centre goes with your load."),
        ]
    )
    return (com_now,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. List the parts: the body without the moving arm, the arm, the load.
    2. Write down where the centre of each part is, measured forward.
    3. Multiply each position by its mass and add the products.
    4. Divide by the total mass: that is the centre of mass.
    5. Compare it with the front edge of the foot.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    com_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_c &= \frac{m_\text{arm}\,\Delta x_\text{arm}(a) + m\,x_\text{load}(a)}{M + m} \\[6pt]"
                r"a &= \note{a}{\tangle{a}},\qquad m = \note{m}{\tangle{m}}\ \text{kg}"
                r"\end{aligned}"
            ),
            parameters={
                "a": {"value": 0.5, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
                "m": {"value": 0.3, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": DATA},
            },
            notes={"a": "arm reach: 0 down, 1 forward", "m": "load in the right hand"},
            theme="light",
        )
    )
    return (com_widget,)


@app.cell(hide_code=True)
def _(com_now, com_widget, mo):
    _v, _m = com_widget.values, measured()
    _dx, _xl = reach_pose(_v["a"])
    mo.vstack(
        [
            com_widget,
            mo.md(
                rf"""
                $M = {_m["total_kg"]}$ kg, $m_\text{{arm}} = {_m["arm_kg"]}$ kg. Now the arm's centre moves
                {_dx:.3f} m forward and the palm sits {_xl:.3f} m ahead.
                The whole centre moves $x_c = {com_now:.4f}$ m. That is {100 * com_now / _m["front_margin_m"]:.0f} % of
                the {_m["front_margin_m"]:.3f} m from the centre to the front edge of the foot.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m, _c = measured(), code_constants()
    mo.md(rf"""
    Our code moves the arms with smooth random targets. `_sample_goal` draws a goal pose for each arm
    ([`robots/g1_loco/env.py`](../../real2sim2real/robots/g1_loco/env.py), lines 148 to 153).
    The goal lies a random share of the way from the start pose to a random pose.
    In {_c["p_default"]:.0%} of the draws it is the start pose itself.
    A segment lasts {_c["segment_s"][0]:.0f} to {_c["segment_s"][1]:.0f} s (`_sample_T`, lines 155 to 157).
    `_seg_target` blends with the smoothstep $3s^2 - 2s^3$ (lines 169 to 172). [`arms.py`](../../real2sim2real/robots/g1_loco/arms.py) has the same
    rule in NumPy for the test walks. The walker cannot move the arms, but it sees their angles in its observation.
    The masses come from the G1 model of [`model.py`](../../real2sim2real/robots/g1_loco/model.py) (`build_model`):
    {_m["total_kg"]} kg in all, {_m["arm_kg"]} kg for the right arm.
    With the right arm straight forward MuJoCo moves the whole centre {_m["com_dx_arm_m"]:.4f} m, the value of the
    formula. The foot box has a half length of {_c["foot_half_m"]} m (`FOOT_BOX`, line 50).

    **Do.** Predict first, then drag to check:

    1. Raise the arm fully with no load. Does the centre move more or less than 2 cm?
    2. Add the largest training load, {_c["payload_max_kg"]} kg. How much further does the centre move?
    3. Find a load that moves the centre halfway to the front edge.
    """)
    return


@app.cell(hide_code=True)
def _(com_now, mo):
    _m = measured()
    mo.md(rf"""
    **Observe.** The whole centre now sits {com_now * 100:.1f} cm ahead, with
    {(_m["front_margin_m"] - com_now) * 100:.1f} cm of foot left in front of it.
    An arm of {_m["arm_kg"]} kg moves a body of {_m["total_kg"]} kg only a little. But it does so on every reach.

    **Gap check.** This is a still picture. Section 3 adds motion: a push, and the step that catches it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_com = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_com])
    return (check_com,)


@app.cell(hide_code=True)
def _(check_com, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_com.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. A heavy hand: a force and a torque

    During training one hand carries a load now and then. The load pulls down with its weight, $m g$, at the palm.
    The simulator, MuJoCo, takes such an outside push on a body as a force at the body's centre of mass.
    But the palm is not that centre. A force at another point also turns the body (T2).
    The new word is **torque**: how hard a force turns something about a point.
    So the code moves the force to the centre. It adds the torque $\tau = r \times f$, with $r$ from the centre to the palm.
    The robot then feels the same push as from a force at the palm.

    **Analogy.** Push a door at the handle and it swings. Push it at the hinge with the same force and it barely moves.
    Where you push matters as much as how hard.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, wrench_widget):
    _v = wrench_widget.values
    _g = code_constants()["gravity"]
    wrench_force = _v["m"] * _g
    wrench_torque = _v["m"] * _g * _v["r"]
    _len = 0.03 + 0.12 * _v["m"] / 2.0
    _sweep = 330.0 * math.sqrt(min(wrench_torque / (2.0 * _g * 0.2), 1.0))
    _arc = [{"x": 0.035 * math.cos(math.radians(90 - s)), "y": 0.035 * math.sin(math.radians(90 - s))}
            for s in np.linspace(0.0, _sweep, 60)]

    def _panel(force_x, arc, title):
        return ObservablePlot(
            """
            Plot.plot({
                width, height, title,
                x: { domain: [-0.06, 0.22], label: null, ticks: [] },
                y: { domain: [-0.17, 0.06], label: null, ticks: [] },
                marks: [
                    Plot.line([{x: 0, y: 0}, {x: r, y: 0}], { x: "x", y: "y", stroke: "#999999", strokeWidth: 6 }),
                    Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", r: 6, fill: "#246bce" }),
                    Plot.dot([{x: r, y: 0}], { x: "x", y: "y", r: 5, fill: "#147a68" }),
                    Plot.arrow([{x1: fx, y1: 0, x2: fx, y2: -len}], { x1: "x1", y1: "y1", x2: "x2", y2: "y2",
                                stroke: "#b45b1b", strokeWidth: 3 }),
                    Plot.line(arc, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 3, markerEnd: "arrow" }),
                    Plot.text([{x: 0, y: 0}], { x: "x", y: "y", text: () => "centre", dx: -26 }),
                    Plot.text([{x: r, y: 0}], { x: "x", y: "y", text: () => "palm", dx: 22 }),
                ],
            })
            """,
            variables={"r": float(_v["r"]), "fx": float(force_x), "len": float(max(_len, 1e-4)), "arc": arc,
                       "title": title},
            width=300,
            height=220,
        )

    mo.vstack(
        [
            mo.hstack([_panel(_v["r"], [], "Load force at the palm"),
                       _panel(0.0, _arc, "Code: force at the centre, plus torque")], justify="start", gap=1),
            mo.md("Blue: the hand body's centre of mass. Green: the palm. Orange arrow: the weight of the load. "
                  "Purple arc: the torque the code adds; a longer arc means more torque. Both pictures push alike. "
                  "The arrow and the arc grow with the load, not to scale."),
        ]
    )
    return wrench_force, wrench_torque


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, as `_payload_wrench` runs it on every step:

    1. Weight of the load: $f = (0, 0, -m g)$.
    2. Lever: $r$ = palm position minus the hand body's centre of mass.
    3. Torque: $\tau = r \times f$.
    4. Put $f$ and $\tau$ on the hand body; MuJoCo applies them at its centre of mass.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    wrench_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"F &= m\,g,\qquad \lVert\tau\rVert = r\,m\,g \\[6pt]"
                r"m &= \note{m}{\tangle{m}}\ \text{kg},\qquad r = \note{r}{\tangle{r}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 0.3, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": DATA},
                "r": {"value": 0.09, "min_value": 0.0, "max_value": 0.2, "step": 0.001, "digits": 3, "color": MODEL},
            },
            notes={"m": "load in the hand", "r": "sideways lever: centre to palm"},
            theme="light",
        )
    )
    return (wrench_widget,)


@app.cell(hide_code=True)
def _(mo, wrench_force, wrench_torque, wrench_widget):
    _v, _m, _g = wrench_widget.values, measured(), code_constants()["gravity"]
    mo.vstack(
        [
            wrench_widget,
            mo.md(
                rf"""
                The load pulls with $F = {wrench_force:.2f}$ N. The code adds $\lVert\tau\rVert = {wrench_torque:.4f}$ N·m
                at the hand body's centre. About the shoulder, with the arm straight forward
                ({_m["shoulder_palm_m"]} m to the palm), the same load pulls with {_v["m"] * _g * _m["shoulder_palm_m"]:.2f} N·m.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m, _c = measured(), code_constants()
    _tmax = _c["payload_max_kg"] * _c["gravity"] * _m["palm_offset_m"]
    mo.md(rf"""
    Our code: `_payload_wrench` ([`robots/g1_loco/env.py`](../../real2sim2real/robots/g1_loco/env.py),
    lines 201 to 207) puts the force and the torque into `xfrc_applied` of each hand.
    `_sample_payload` (lines 159 to 164) draws 0 to {_c["payload_max_kg"]} kg for one hand.
    In {_c["payload_p_none"]:.0%} of the draws there is no load. A new draw comes every
    {_c["payload_every_s"][0]:.0f} to {_c["payload_every_s"][1]:.0f} s (lines 312 to 316).
    The palm point (`PALM_POS`, [`model.py`](../../real2sim2real/robots/g1_loco/model.py) line 49) lies only
    {_m["palm_offset_m"] * 1000:.1f} mm from the hand body's centre of mass. We measured that distance on `build_model`.
    So the torque stays below {_tmax:.4f} N·m. The big effect of the load is its weight far out on the arm.
    The test walks use no such force. There `build_spec` adds a real mass body to the hand (lines 127 to 135).
    Without a load, the selected policy fell {_m["falls_none"]} times in {_m["eval_episodes"]} simulated walks of
    {_m["eval_seconds"]:.0f} s. With {_m["eval_load_kg"]} kg in one hand it fell {_m["falls_load"]} times.
    Its walking error was {_m["err_none_ms"]} m/s and {_m["err_load_ms"]} m/s
    ([`results/g1_loco.json`](../../real2sim2real/results/g1_loco.json)).

    **Do.** Predict first, then drag to check:

    1. Set $r$ to the measured {_m["palm_offset_m"]} m. How large is the torque for {_m["eval_load_kg"]} kg?
    2. Double the load. What happens to the force and to the torque?
    3. Set $r$ to 0. Does the force at the centre change?
    """)
    return


@app.cell(hide_code=True)
def _(mo, wrench_torque, wrench_widget):
    _v = wrench_widget.values
    mo.md(rf"""
    **Observe.** Force and torque both grow in step with the load. The torque also grows with the lever: now
    {wrench_torque:.4f} N·m for {_v["r"]:.3f} m. With $r = 0$ the force alone gives the same push, and the code
    adds nothing.

    **Gap check.** A real held object also swings and has its own size. The training force is a point weight
    fixed to the palm.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_wrench = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_wrench])
    return (check_wrench,)


@app.cell(hide_code=True)
def _(check_wrench, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_wrench.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A push, and the dice of physics

    Every few seconds training gives the walker a shove: a sudden extra speed of the hips.
    Where must the next foot go to stop the body? A simple model answers it: the **linear inverted pendulum**.
    It puts all the mass in one point at height $h$. A stick of no weight joins that point to the foot.
    T3 gives the answer: the body stops over a foot point $v\sqrt{h/g}$ ahead, the **capture point**.
    If that point lies on the foot, the ankle can push the body back. If not, the walker must step.

    **Analogy.** A friend bumps into you from behind. A small bump: you rock on your toes and stay.
    A big bump: you take a quick step forward, and that step lands where the bump would carry you.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, push_widget):
    _v, _m = push_widget.values, measured()
    push_xcp = capture_distance(_v["dv"], _v["h"])
    _edge = _m["front_margin_m"]
    _ts = np.linspace(0.0, 1.5, 151)
    _top = min(0.6, max(0.15, 1.4 * push_xcp))
    _held = np.minimum(lipm_path(_v["dv"], _v["h"], min(push_xcp, _edge), _ts), _top)
    _step = lipm_path(_v["dv"], _v["h"], push_xcp, _ts)
    _rows = [{"t": float(t), "x": float(x), "id": "foot pushes at its best point"} for t, x in zip(_ts, _held)]
    if push_xcp > _edge:
        _rows += [{"t": float(t), "x": float(x), "id": "a step onto the capture point"} for t, x in zip(_ts, _step)]
    push_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "time after the push (s)" },
            y: { domain: [0, top], grid: true, label: "centre of mass forward (m)" },
            color: { legend: true, domain: ["foot pushes at its best point", "a step onto the capture point"],
                     range: ["#b45b1b", "#147a68"] },
            marks: [
                Plot.ruleY([edge], { stroke: "#999999", strokeWidth: 3 }),
                Plot.ruleY([xcp], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "x", stroke: "id", z: "id", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "edge": _edge, "xcp": float(min(push_xcp, _top)), "top": _top},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            push_plot,
            mo.md("Gray line: the front edge of the foot. Dashed purple: the capture point. Orange: the centre of "
                  "mass when the foot pushes at the best point it has. If that path runs away, the teal path shows "
                  "a step that lands on the capture point."),
        ]
    )
    return (push_xcp,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Read the speed $v$ that the push adds.
    2. Read the height $h$ of the centre of mass.
    3. Capture point: $v\sqrt{h/g}$ ahead of the centre of mass.
    4. On the foot: rock back with the ankle. Past the foot: step onto the capture point.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    push_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_\text{cp} &= \Delta v\,\sqrt{h / g} \\[6pt]"
                r"\Delta v &= \note{v}{\tangle{dv}}\ \text{m/s},\qquad h = \note{h}{\tangle{h}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "dv": {"value": 0.3, "min_value": 0.05, "max_value": 2.0, "step": 0.05, "digits": 2,
                       "color": UNCERTAINTY},
                "h": {"value": 0.666, "min_value": 0.3, "max_value": 1.2, "step": 0.001, "digits": 3,
                      "color": STATE},
            },
            notes={"v": "speed the push adds", "h": "height of the centre of mass"},
            theme="light",
        )
    )
    return (push_widget,)


@app.cell(hide_code=True)
def _(mo, push_widget, push_xcp):
    _v, _m = push_widget.values, measured()
    _catch = largest_catch(_m["front_margin_m"], _v["h"])
    _verdict = "it lies on the foot: no step needed" if push_xcp <= _m["front_margin_m"] else \
        "it lies past the foot: the walker must step"
    mo.vstack(
        [
            push_widget,
            mo.md(
                rf"""
                $\sqrt{{g/h}} = {math.sqrt(9.81 / _v["h"]):.2f}$ per second. The capture point lies
                $x_\text{{cp}} = {push_xcp:.3f}$ m ahead: {_verdict}. At this height the foot catches pushes up to
                {_catch:.2f} m/s.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m, _c = measured(), code_constants()
    _lo, _hi = _c["push_dv_ms"]
    mo.md(rf"""
    Our code: every {_c["push_every_s"][0]:.0f} to {_c["push_every_s"][1]:.0f} s, `step` adds {_lo} to {_hi} m/s to the
    pelvis speed. The direction is random ([`robots/g1_loco/env.py`](../../real2sim2real/robots/g1_loco/env.py),
    line 68 and lines 270 to 275). The whole centre of mass of the G1 sits {_m["com_height_m"]} m high (measured on
    `build_model`). The pelvis sits at {_c["base_height_m"]} m (`BASE_HEIGHT` in
    [`layout.py`](../../real2sim2real/robots/g1_loco/layout.py)). So in the model the foot alone catches pushes up to
    {largest_catch(_m["front_margin_m"], _m["com_height_m"]):.2f} m/s. The largest training push puts the capture point
    {capture_distance(_hi, _m["com_height_m"]):.2f} m ahead, past the foot: the model asks for a step.

    Training also rolls dice for the physics itself. `domain_randomize` (lines 411 to 430) gives each training
    world its own numbers. So the walker cannot rely on one exact robot:

    | What | Range in each world |
    |---|---|
    | Foot friction | {_c["friction"][0]} to {_c["friction"][1]} |
    | Joint friction loss | × {_c["frictionloss_scale"][0]} to × {_c["frictionloss_scale"][1]} |
    | Joint armature (motor inertia) | × {_c["armature_scale"][0]} to × {_c["armature_scale"][1]} |
    | Mass of each link | × {_c["mass_scale"][0]} to × {_c["mass_scale"][1]} |
    | Torso mass | {_c["torso_kg"][0]:+.0f} kg to {_c["torso_kg"][1]:+.0f} kg |

    **Do.** Predict first, then drag to check:

    1. Push with the largest training push, {_hi} m/s. Can the foot alone stop it?
    2. Make the body taller. Does the capture point move nearer or further?
    3. Find the largest push that the foot catches at $h = {_m["com_height_m"]}$ m.
    """)
    return


@app.cell(hide_code=True)
def _(mo, push_widget, push_xcp):
    _v = push_widget.values
    mo.md(rf"""
    **Observe.** The capture point grows in step with the push: now {push_xcp:.3f} m for {_v["dv"]:.2f} m/s.
    A taller body falls more slowly, so its capture point lies further ahead.

    **Gap check.** The pendulum is a model: a point mass at fixed height, no arms, no knees.
    The test walks in CPU MuJoCo use no pushes. A separate push test measures the recovery.
    The selected walker survives 71 % of 2,880 simulated pushes of 1.0 to 3.5 m/s while it walks
    ([`results/g1_loco_push.json`](../../real2sim2real/results/g1_loco_push.json)).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_push = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_push])
    return (check_push,)


@app.cell(hide_code=True)
def _(check_push, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_push.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: how far the centre of mass moves": mo.md(r"""
            Why start from the mean? T1 defines the centre of mass as a weighted mean, so every move must come from it.
            Count positions from the start centre of mass, so the start sum $\sum m_i x_i$ is 0.
            The arm moves by $\Delta x$: the sum grows by $m_\text{arm}\Delta x$.
            A load $m$ at $x_\text{load}$ adds $m\,x_\text{load}$ to the sum and $m$ to the total mass.
            So $x_c = (m_\text{arm}\Delta x + m\,x_\text{load})/(M + m)$.
            The test `test_centre_of_mass_formula_against_a_weighted_mean` checks it with twelve random parts.
            """),
            "Derivation: moving a force to another point": mo.md(r"""
            Why may the code move the force? A rigid body feels a force through two things: the push and the turn.
            The push is $f$, the same at any point. The turn about any pivot $P$ is $(p - P) \times f$ (T2).
            Split $p - P = (c - P) + (p - c)$. The cross product shares out:
            $(p - P)\times f = (c - P)\times f + (p - c)\times f$.
            So $f$ at $c$ plus the torque $(p - c)\times f$ turns the body exactly as $f$ at $p$, about every pivot.
            The test `test_force_at_the_palm_equals_force_at_the_centre_plus_torque` checks 50 pivots.
            """),
            "Derivation: the capture point": mo.md(r"""
            Why this model? It keeps only what decides a fall: a point mass at height $h$ above a foot point $p$.
            Gravity then pushes the mass away from $p$: $\ddot x = \omega^2 (x - p)$ with $\omega = \sqrt{g/h}$.
            Look at $\xi = x + \dot x/\omega$. Its rate is $\dot\xi = \dot x + \ddot x/\omega = \omega(\xi - p)$.
            So $\xi$ runs away from $p$, unless $p = \xi$: then $\xi$ stays put.
            With $\xi$ fixed, $\dot x = \omega(\xi - x)$, and $x$ slides to $\xi$ and stops.
            Start at $x = 0$ with speed $v$: $\xi = v/\omega = v\sqrt{h/g}$.
            The test `test_the_pendulum_comes_to_rest_over_the_capture_point` steps the pendulum and checks it.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    _x = com_shift(_m["total_kg"], _m["arm_kg"], _m["arm_dx_m"], 0.5, _m["palm_x_m"])
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** The G1 holds its right arm straight forward with 0.5 kg in the hand.
            How far does its centre of mass move, and is it still over the foot? Answer aloud first.
            """),
            mo.accordion({"Answer": mo.md(
                rf"""$({_m["arm_kg"]} \cdot {_m["arm_dx_m"]} + 0.5 \cdot {_m["palm_x_m"]}) / ({_m["total_kg"]} + 0.5)
                = {_x:.4f}$ m. That is {100 * _x / _m["front_margin_m"]:.0f} % of the
                {_m["front_margin_m"]:.3f} m to the front edge: still over the foot."""
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then drag the widget of section 1 to the same numbers.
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
