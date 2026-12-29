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
def code():
    """Constants of the servos and moves, as the code sets them.

    third_party/mujoco_menagerie stanford_tidybot/tidybot.xml at commit c78175e (lines 25 to 29 and 298 to 304):
    joints 1 to 4 kp 2000, kv 100, force limit 105 N m; joints 5 to 7 kp 500, kv 50, force limit 52 N m.
    real2sim2real/robots/g1_loco/model.py: shoulder and elbow kp 75, damping 2; wrists kp 20, damping 1
    (lines 44 to 47); the Playground wrists had kp 2 and damping 0.2 (docstring, lines 10 to 11);
    actuator bias -kp (line 114) and joint damping (line 110).
    real2sim2real/robots/tidybot.py: CONTROL_HZ 10 (line 43), ANGULAR_SPEED 1 rad/s (line 722), segment speeds
    in m/s (lines 883 to 937): approach 0.25, descend 0.06, lift 0.06, carry 0.20, lower 0.05, retreat 0.15.
    real2sim2real/robots/g1_loco/arms.py: segments of 1 s to 3 s (line 15), default pose with chance 0.2 (line 16).
    """
    return {"tidy_kp": (2000.0, 500.0), "tidy_kv": (100.0, 50.0), "tidy_force": (105.0, 52.0),
            "g1_arm_kp": 75.0, "g1_arm_b": 2.0, "g1_wrist_kp": 20.0, "g1_wrist_b": 1.0,
            "pg_wrist_kp": 2.0, "pg_wrist_b": 0.2, "control_hz": 10.0, "angular_speed": 1.0,
            "speeds": {"approach": 0.25, "descend": 0.06, "lift": 0.06, "carry": 0.20, "lower": 0.05, "retreat": 0.15},
            "segment_s": (1.0, 3.0), "p_default": 0.2, "g": 9.81}


@app.function
def measured():
    """Measured numbers.

    ticks_*: real2sim2real/results/tidybot_expert_synthetic.json, recorded_seeds_0_49.ticks_mean and
    heldout_seeds_1000_1199.ticks_mean; control_hz from the key control_hz of the same file.
    wrist_*: interactive_math/real2sim2real/g1_model_facts.py (MuJoCo 4.0.1, model of robots/g1_loco/model.py,
    key "knees_bent"; the load is a 0.3 kg point mass with its centre at the right palm site):
    hold torque = |qfrc_bias| and inertia = diagonal entry of the mass matrix (mj_mulM) of right_wrist_pitch_joint.
    payload_kg: real2sim2real/results/g1_loco.json, runs[seed3].eval.conditions.payload_0.3kg_one_hand.payload_kg.
    """
    return {"ticks_mean": 140.5, "ticks_mean_heldout": 140.47, "control_hz": 10.0,
            "wrist_hold_Nm": 0.76490, "wrist_hold_load_Nm": 1.01751,
            "wrist_inertia": 0.023520, "wrist_inertia_load": 0.029216, "payload_kg": 0.3}


@app.function
def damping_ratio(kp, b, inertia):
    """Damping ratio of I q'' = -kp q - b q': zeta = b / (2 sqrt(kp I))."""
    return b / (2.0 * math.sqrt(kp * inertia))


@app.function
def overshoot(zeta):
    """Share by which a step response passes its target: exp(-pi zeta / sqrt(1 - zeta^2)) for zeta < 1, else 0."""
    return math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta * zeta)) if zeta < 1.0 else 0.0


@app.function
def simulate_joint(kp, b, inertia, u, load=0.0, seconds=1.5, dt=1e-3):
    """One joint with a position servo: I q'' = kp (u - q) - b q' - load, from rest at q = 0 (RK4, fixed step).

    `load` is a constant torque that pulls the joint down, as gravity on a held hand.
    Returns the times and the angles.
    """
    def acc(q, v):
        return (kp * (u - q) - b * v - load) / inertia

    n = int(round(seconds / dt))
    qs = np.empty(n + 1)
    q, v = 0.0, 0.0
    qs[0] = q
    for i in range(n):
        k1q, k1v = v, acc(q, v)
        k2q, k2v = v + 0.5 * dt * k1v, acc(q + 0.5 * dt * k1q, v + 0.5 * dt * k1v)
        k3q, k3v = v + 0.5 * dt * k2v, acc(q + 0.5 * dt * k2q, v + 0.5 * dt * k2v)
        k4q, k4v = v + dt * k3v, acc(q + dt * k3q, v + dt * k3v)
        q += dt / 6.0 * (k1q + 2 * k2q + 2 * k3q + k4q)
        v += dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        qs[i + 1] = q
    return np.linspace(0.0, n * dt, n + 1), qs


@app.function
def rest_angle(u, tau, kp, ff=0.0):
    """Angle where the servo torque kp (target - q) equals the load tau; the target is u + ff tau / kp."""
    return u + ff * tau / kp - tau / kp


@app.function
def effective_lever():
    """Lever in m that turns the 0.3 kg palm load into the extra hold torque of the model: dtau / (m g)."""
    m, c = measured(), code()
    return (m["wrist_hold_load_Nm"] - m["wrist_hold_Nm"]) / (m["payload_kg"] * c["g"])


@app.function
def smoothstep(x):
    """3 x^2 - 2 x^3 on [0, 1]: from 0 to 1 with zero slope at both ends."""
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@app.function
def bezier_rise(x):
    """The cubic Bezier of the Playground swing height: x^3 + 3 x^2 (1 - x)."""
    x = np.asarray(x, dtype=float)
    return x ** 3 + 3.0 * x ** 2 * (1.0 - x)


@app.function
def ticks_for(dist, speed, angle=0.0, angular_speed=1.0, hz=10.0):
    """Ticks of one expert move: ceil(max(dist / speed, angle / angular speed) * hz), at least 1 (Expert.move)."""
    return max(1, math.ceil(max(dist / speed, angle / angular_speed) * hz))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What torque does a MuJoCo position servo apply?",
         "kp (u - q) - kv q': a spring toward the target u and a damper against the speed."),
        ("Write the damping ratio of a servo joint, and the overshoot it gives.",
         "zeta = b / (2 sqrt(kp I)); overshoot exp(-pi zeta / sqrt(1 - zeta^2)) for zeta < 1."),
        ("A servo with gain kp holds a load torque tau. Where does it rest?",
         "tau / kp below its target: at rest the servo torque kp (u - q) must equal tau."),
        ("What does ArmIK.ctrl send instead of the planned angle q?",
         "q + g(q) / kp, with g(q) from mj_rne: the sag is added in advance, so the joint rests at q."),
        ("Which weight does the feed-forward of ArmIK.ctrl not know?",
         "A held object: it is a separate body, so only the stiff servo (kp) limits its sag."),
        ("How fast is a smoothstep move at its middle, and how many ticks does the expert give it?",
         "1.5 times the mean speed. n = ceil(max(distance / speed, angle / 1 rad/s) * 10) ticks at 10 Hz."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Servo: spring and damper",
         r"A MuJoCo position servo with gain $k_p$ and damping $k_v$ pushes its joint with "
         r"$k_p\,(u - q) - k_v\,\dot q$. Here $u$ is the target angle."),
        ("T2", "Newton: torques set the motion",
         r"Newton's second law for a joint: $I\,\ddot q$ equals the sum of the torques on it. "
         r"At rest that sum is zero."),
        ("T3", "Smoothstep starts and stops flat",
         r"The smoothstep $s(x) = 3x^2 - 2x^3$ goes from $s(0) = 0$ to $s(1) = 1$, with slope zero at both ends."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("O", "Damping ratio sets the overshoot", ["T1", "T2"]),
        ("S", "Sag equals torque over kp", ["T1", "T2"]),
        ("F", "Feed-forward removes the sag", ["S"]),
        ("M", "Smoothstep makes soft moves", ["T3"]),
        ("G", "Joint follows the plan", ["O", "F", "M"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A spring of stiffness 20 N m per rad is twisted by 0.1 rad. How hard does it push back?",
         "2 N m", ["200 N m", "0.005 N m", "20 N m"],
         "Torque = stiffness times twist = 20 × 0.1 = 2 N m. 200 divides where it should multiply. "
         "If this was new, read [PID control](../robotics/14_pid_control.py), section 1."),
        ("footing", "A controller with only P and D holds a mass against a constant push. Where does it stop?",
         "Short of the target", ["On the target", "Past the target"],
         "At rest only the P term can push back, so it needs a gap: the push divided by the gain. "
         "If this was new, read [PID control](../robotics/14_pid_control.py), section 2."),
        ("footing", "What is the slope of the curve y = x² at x = 0?",
         "0", ["1", "2", "-1"],
         "The slope is 2x, and 2 × 0 = 0. The answer 2 forgets the x. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 1."),
        (1, "The G1 wrist has kp = 20, b = 1 and I = 0.0235 kg m². What is its damping ratio ζ?",
         "0.73", ["1.46", "0.05", "0.36"],
         "ζ = b / (2 √(kp I)) = 1 / (2 × 0.686) = 0.73. The answer 1.46 forgets the 2; 0.05 is b / kp."),
        (1, "You make kp four times larger and keep b and I. What happens to ζ?",
         "It halves", ["It doubles", "It stays the same", "It falls to a quarter"],
         "ζ has √kp below the line: √4 = 2, so ζ halves. A stiffer spring with the same damper rings more."),
        (2, "A servo with kp = 20 N m per rad holds a load torque of 1.0 N m, without feed-forward. How far does it sag?",
         "0.05 rad", ["20 rad", "0 rad", "0.5 rad"],
         "At rest kp (u - q) = τ, so u - q = 1.0 / 20 = 0.05 rad. Zero sag needs a feed-forward or an I term."),
        (2, "The code adds τ / kp to the planned angle. Where does the joint rest?",
         "At the planned angle", ["τ / kp below the planned angle", "τ / kp above the planned angle"],
         "The target sits τ / kp above the plan, and the load pulls the joint τ / kp back down onto it."),
        (3, "A move of 0.3 m at 0.25 m/s runs at 10 Hz. How many ticks does the expert give it?",
         "12", ["2", "13", "120"],
         "0.3 / 0.25 = 1.2 s, and 1.2 × 10 = 12 ticks. The answer 120 multiplies by 100."),
        (3, "A smoothstep move covers d in T seconds. How fast is it in the middle?",
         "1.5 d / T", ["d / T", "2 d / T", "3 d / T"],
         "The slope of 3x² - 2x³ is 6x(1 - x): 1.5 at x = 1/2. d / T is only the mean speed."),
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
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 110 1210 278" width="100%" style="max-width:1210px;height:auto" role="img" aria-labelledby="r2s53-servo-title r2s53-servo-desc">
<title id="r2s53-servo-title">From a planned angle to a moving joint</title>
<desc id="r2s53-servo-desc">The plan gives a target angle. A smoothstep makes the start and the stop soft. The gravity feed-forward adds the sag in advance. The servo pulls like a spring with a damper.</desc>
<defs><marker id="r2s53-servo-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect y="110" width="100%" height="100%" fill="#ffffff"/>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s53-servo-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s53-servo-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s53-servo-head)"/>
<line x1="905.0" y1="210.0" x2="1011" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s53-servo-head)"/>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><circle cx="50" cy="50" r="38"/><path d="M50 14 V22" transform="rotate(-120 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(-80 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(-40 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(0 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(40 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(80 50 50)" stroke-width="4"/><path d="M50 14 V22" transform="rotate(120 50 50)" stroke-width="4"/><path d="M50 50 L72 28" stroke-width="6"/><circle cx="50" cy="50" r="7" fill="#fff"/></g></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Target angle</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">from the plan</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M10 50 H92" stroke-width="3" stroke-dasharray="6 6"/><path d="M10 50 C22 14 34 14 46 50 S70 86 82 50 S90 30 92 34"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Smoothstep</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">soft start, stop</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M34 36 C34 14 66 14 66 36"/><path d="M22 46 C22 38 78 38 78 46 L86 84 C86 90 14 90 14 84 Z" fill="#fff"/><text x="50" y="76" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="22" font-weight="700" fill="#f2b200" stroke="none" text-anchor="middle">kg</text></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Feed-forward</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">plus gravity sag</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g stroke="none"><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(0 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(45 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(90 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(135 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(180 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(225 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(270 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(315 50 50)"/><circle cx="50" cy="50" r="28" fill="#fff"/><circle cx="50" cy="50" r="12" fill="#f2b200"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Servo</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">spring and damper</text>
<g transform="translate(1015 136)" fill="none" stroke="#5ba829" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"><path d="M28 128 H112"/><path d="M44 128 V112 H96 V128"/><path d="M70 112 V98"/><path d="M70 92 L44 46"/><path d="M44 46 L106 24"/><path d="M106 24 L112 22"/><path d="M123 7 L108 12 L116 34 L131 29"/><circle cx="70" cy="92" r="9" fill="#fff"/><circle cx="44" cy="46" r="9" fill="#fff"/><circle cx="106" cy="24" r="7" fill="#fff"/></g>
<text x="1085" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Joint moves</text>
<text x="1085" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">TidyBot, G1</text>
</svg>
"""
# flow figure: end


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
    assert flows.svg("53_soft_motors_pd") == flow_svg()


@app.function
def test_simulated_overshoot_matches_the_closed_form():
    # RK4 at dt = 1e-4 against exp(-pi zeta / sqrt(1 - zeta^2)). Deterministic: no random numbers.
    for zeta in (0.2, 0.46, 0.73):
        kp, inertia = 20.0, 0.0235
        b = 2.0 * zeta * math.sqrt(kp * inertia)
        _, q = simulate_joint(kp, b, inertia, 1.0, seconds=2.0, dt=1e-4)
        assert abs((q.max() - 1.0) - overshoot(zeta)) < 1e-4


@app.function
def test_rest_angle_is_target_minus_tau_over_kp():
    # A long, well damped run settles where the servo torque balances the load (T2); feed-forward moves it onto u.
    for kp, tau in ((20.0, 0.765), (2.0, 0.765), (75.0, 2.0)):
        inertia = 0.039
        b = 2.0 * math.sqrt(kp * inertia)  # zeta = 1: settles without ringing
        for ff in (0.0, 1.0):
            u = 0.5 + ff * tau / kp
            _, q = simulate_joint(kp, b, inertia, u, load=tau, seconds=8.0, dt=1e-3)
            assert abs(q[-1] - rest_angle(0.5, tau, kp, ff)) < 1e-6
        assert abs(rest_angle(0.5, tau, kp, 1.0) - 0.5) < 1e-12


@app.function
def test_smoothstep_peak_speed_by_finite_differences():
    # Central differences of d * s(t / T): peak speed 1.5 d / T at the middle, peak acceleration 6 d / T^2 at the ends,
    # zero speed at both ends (T3).
    d, T = 0.3, 1.2
    t = np.linspace(0.0, T, 120_001)
    x = d * smoothstep(t / T)
    v = np.gradient(x, t)
    a = np.gradient(v, t)
    assert abs(v.max() / (d / T) - 1.5) < 1e-6 and abs(t[np.argmax(v)] - T / 2) < 1e-4
    assert abs(np.abs(a[5:-5]).max() / (d / T ** 2) - 6.0) < 1e-2
    # One-sided differences at the ends carry the error 6 d / T^2 * dt / 2, about 6e-6 m/s here.
    assert abs(v[0]) < 1e-4 * (d / T) and abs(v[-1]) < 1e-4 * (d / T)


@app.function
def test_bezier_equals_smoothstep():
    x = np.linspace(0.0, 1.0, 1001)
    assert np.allclose(bezier_rise(x), smoothstep(x), atol=1e-15)


@app.function
def test_measured_numbers_and_derived_values():
    # Damping ratios and sags from the measured wrist inertia and hold torques; the ticks of the recorded run.
    m, c = measured(), code()
    zeta = damping_ratio(c["g1_wrist_kp"], c["g1_wrist_b"], m["wrist_inertia"])
    zeta_pg = damping_ratio(c["pg_wrist_kp"], c["pg_wrist_b"], m["wrist_inertia"])
    assert f"{zeta:.2f}" == "0.73" and f"{zeta_pg:.2f}" == "0.46"
    assert abs(m["wrist_hold_Nm"] / c["g1_wrist_kp"] - 0.0382) < 1e-4
    assert abs(effective_lever() - 0.0858) < 1e-4
    assert abs(m["ticks_mean"] / m["control_hz"] - 14.05) < 1e-9
    assert m["ticks_mean"] > 0 and m["ticks_mean_heldout"] > 0


@app.function
def test_quiz_answers():
    # Footing: 20 x 0.1 = 2; PD rests short by push / gain; slope of x^2 at 0.
    assert abs(20 * 0.1 - 2.0) < 1e-12
    assert rest_angle(1.0, 0.5, 10.0) < 1.0
    assert abs((0.001 ** 2 - (-0.001) ** 2) / 0.002) < 1e-12
    # Section 1: zeta = 0.73 at kp 20, b 1, I 0.0235 (1.46 without the 2, 0.05 = b / kp); four times kp halves zeta.
    z = damping_ratio(20.0, 1.0, 0.0235)
    assert f"{z:.2f}" == "0.73" and f"{2 * z:.2f}" == "1.46" and f"{1.0 / 20.0:.2f}" == "0.05"
    assert abs(damping_ratio(80.0, 1.0, 0.0235) / z - 0.5) < 1e-12
    # Section 2: sag 1.0 / 20 = 0.05 rad; full feed-forward rests on the plan.
    assert abs(0.5 - rest_angle(0.5, 1.0, 20.0) - 0.05) < 1e-12 and abs(rest_angle(0.5, 1.0, 20.0, 1.0) - 0.5) < 1e-12
    # Section 3: 12 ticks; the slope 6 x (1 - x) is 1.5 at the middle.
    assert ticks_for(0.3, 0.25) == 12
    assert abs(6 * 0.5 * 0.5 - 1.5) < 1e-12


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            # Soft motors: a spring, a damper and the sag of a heavy hand

            **Analogy.** A door closer pulls an open door back like a spring. Its damper stops the door from slamming.
            Hang a bag on a rubber band: the band stretches until its pull matches the weight of the bag.

            The robots in this benchmark move their joints through position servos. A servo is a motor that chases a target angle.
            In MuJoCo it behaves like a spring and a damper. Three questions follow.
            Does the joint ring past its target? How far does a heavy hand sag? How do we start and stop a move softly?
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. The plan gives an angle, and the smoothstep shapes the move.
            The feed-forward adds the expected sag, and the servo pulls the joint.

            | Where this idea lives in the repository | File |
            |---|---|
            | Gravity feed-forward `ArmIK.ctrl`, smoothstep moves | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), lines 349 to 362 and 860 to 875 |
            | The same for the G1 arm | [`real2sim2real/robots/g1.py`](../../real2sim2real/robots/g1.py), lines 272 to 283 and 770 to 781 |
            | G1 servo gains, wrist kp, palm point | [`real2sim2real/robots/g1_loco/model.py`](../../real2sim2real/robots/g1_loco/model.py), lines 38 to 49 and 107 to 117 |
            | Random smooth arm targets of the walker | [`real2sim2real/robots/g1_loco/arms.py`](../../real2sim2real/robots/g1_loco/arms.py) |
            | TidyBot servo gains | [`tidybot.xml`](https://github.com/google-deepmind/mujoco_menagerie/blob/c78175e250ba36b0c131b8886bdce64eb77bb22a/stanford_tidybot/tidybot.xml), lines 25 to 29 |
            | Measured episode length | [`real2sim2real/results/tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [PID control](../robotics/14_pid_control.py) | P, I and D terms, and why PD stops short under a load |
            | [Rotations, quaternions, slerp](51_rotations_quaternions.py) | the turn that the smoothstep paces |
            | [Moving the hand to a point](52_hand_to_point_ik.py) | the joint angles that the servos chase |
            | [From demos to a policy](12_demos_to_policy.py) | the expert's result with step targets in place of the servo ramp |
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
    ## 1. A spring and a damper: does the joint ring?

    The plan asks a joint to jump to a new angle. The servo pulls with the spring term $k_p\,(u - q)$ (T1).
    Newton (T2) turns that torque into motion: $I\,\ddot q = k_p\,(u - q) - b\,\dot q$.
    Here $I$ is the inertia: how hard the joint is to spin up. $b$ is the damping.
    A strong spring with a weak damper swings past the target and back.
    A strong damper makes the joint creep. One number tells which: the damping ratio $\zeta$.

    **Analogy.** Push a swing once. Without friction it swings for a long time.
    In thick mud it creeps back to the middle and stops.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, servo):
    _v = servo.values
    zeta_now = damping_ratio(_v["kp"], _v["b"], _v["inertia"])
    _t, _q = simulate_joint(_v["kp"], _v["b"], _v["inertia"], 1.0)
    over_sim = max(0.0, float(_q.max()) - 1.0)
    _rows = [{"t": float(a), "q": float(b)} for a, b in zip(_t[::5], _q[::5])]
    step_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44,
            x: { label: "time (s)", domain: [0, 1.5] },
            y: { label: "angle / target", domain: [0, 1.8], grid: true },
            marks: [
                Plot.ruleY([1], { stroke: "#147a68", strokeDasharray: "5,4" }),
                Plot.line(rows, { x: "t", y: "q", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.ruleY([1 + over], { stroke: "#b45b1b", strokeDasharray: "2,3" }),
            ],
        })
        """,
        variables={"rows": _rows, "over": over_sim},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            step_plot,
            mo.md(r"""
            Blue: the joint angle after the target jumps by one unit at time 0. Teal dashed: the target.
            Orange dotted: the highest point of the swing.
            """),
        ]
    )
    return over_sim, zeta_now


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule as a recipe:

    1. Read the spring gain $k_p$, the damping $b$ and the inertia $I$ of the joint.
    2. Compute $\zeta = b / (2\sqrt{k_p I})$.
    3. If $\zeta \ge 1$, the joint never passes the target.
    4. If $\zeta < 1$, it passes it by the share $e^{-\pi\zeta/\sqrt{1 - \zeta^2}}$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    servo = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"k_p &= \note{kp}{\tangle{kp}},\quad b = \note{bb}{\tangle{b}} \\"
                r"\zeta &= \frac{b}{2\sqrt{k_p\,I}} \\"
                r"I &= \note{ii}{\tangle{inertia}}\ \text{kg m}^2"
                r"\end{aligned}"
            ),
            parameters={
                "kp": {"value": 20.0, "min_value": 1.0, "max_value": 100.0, "step": 1.0, "digits": 0, "color": WEIGHT},
                "b": {"value": 1.0, "min_value": 0.0, "max_value": 5.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "inertia": {"value": 0.0235, "min_value": 0.01, "max_value": 0.1, "step": 0.0005, "digits": 4,
                            "color": MODEL},
            },
            notes={"kp": "spring: N m per rad", "bb": "damper: N m per rad/s", "ii": "inertia of the moving parts"},
            theme="light",
        )
    )
    return (servo,)


@app.cell(hide_code=True)
def _(mo, over_sim, servo, zeta_now):
    _v = servo.values
    mo.vstack(
        [
            servo,
            mo.md(
                rf"""
                Now $\zeta$ = {zeta_now:.3f} and the swing frequency is $\sqrt{{k_p / I}}$ = {math.sqrt(_v["kp"] / _v["inertia"]):.1f} rad/s.
                The formula predicts an overshoot of {100 * overshoot(zeta_now):.1f} %; the simulation shows {100 * over_sim:.1f} %.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code(), measured()
    _z = damping_ratio(_c["g1_wrist_kp"], _c["g1_wrist_b"], _m["wrist_inertia"])
    _zp = damping_ratio(_c["pg_wrist_kp"], _c["pg_wrist_b"], _m["wrist_inertia"])
    mo.md(rf"""
    How our code does it. The TidyBot arm comes from MuJoCo Menagerie
    ([`tidybot.xml`](https://github.com/google-deepmind/mujoco_menagerie/blob/c78175e250ba36b0c131b8886bdce64eb77bb22a/stanford_tidybot/tidybot.xml), lines 25 to 29).
    Joints 1 to 4 have $k_p$ = {_c["tidy_kp"][0]:.0f} and $k_v$ = {_c["tidy_kv"][0]:.0f}; joints 5 to 7 have {_c["tidy_kp"][1]:.0f} and {_c["tidy_kv"][1]:.0f}.
    The G1 model sets the same equation in [`model.py`](../../real2sim2real/robots/g1_loco/model.py).
    The actuator bias is $-k_p$ (line 114) and the damper is a joint damping (line 110).
    Shoulder and elbow get $k_p$ = {_c["g1_arm_kp"]:.0f} and $b$ = {_c["g1_arm_b"]:.0f}; the wrists $k_p$ = {_c["g1_wrist_kp"]:.0f} and $b$ = {_c["g1_wrist_b"]:.0f} (lines 44 to 47).
    In the model, the right wrist pitch has the inertia {_m["wrist_inertia"]:.4f} kg m² at the start pose.
    That gives $\zeta$ = {_z:.2f} and an overshoot of {100 * overshoot(_z):.1f} %.
    The Playground wrist gains, $k_p$ = {_c["pg_wrist_kp"]:.0f} and $b$ = {_c["pg_wrist_b"]}, give $\zeta$ = {_zp:.2f} and {100 * overshoot(_zp):.1f} %.

    **Do.** Predict first, then drag to check:

    1. Set $k_p$ = 2 and $b$ = 0.2, the Playground wrist. Does the joint ring more or less?
    2. Make $k_p$ four times larger. Predict the new $\zeta$.
    3. Raise $b$ until the overshoot is gone. Read $\zeta$ there.
    """)
    return


@app.cell(hide_code=True)
def _(mo, zeta_now):
    mo.md(rf"""
    **Observe.** With $\zeta$ = {zeta_now:.2f} the formula and the simulation agree to a tenth of a percent.
    This holds while the first peak lies inside the 1.5 s of the plot.
    The overshoot vanishes at $\zeta = 1$; above it the joint creeps.

    **Gap check.** $I$ is not fixed. In the G1 model, a 0.3 kg palm load raises the wrist inertia from {measured()["wrist_inertia"]:.4f} to {measured()["wrist_inertia_load"]:.4f} kg m².
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ring = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_ring])
    return (check_ring,)


@app.cell(hide_code=True)
def _(check_ring, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_ring.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The sag of a heavy hand, and the feed-forward

    Gravity pulls on the hand all the time. Where does the joint come to rest?
    At rest the torques sum to zero (T2). So the spring must push exactly as hard as gravity pulls:
    $k_p\,(u - q) = \tau$. The joint rests $\tau / k_p$ below its target. This gap is the sag.
    A stiffer spring sags less, but never zero.
    The cure is a feed-forward: aim higher by the sag you expect. The load then pulls the joint onto the plan.

    **Analogy.** A shelf on a soft spring sinks when you load it. If you know the load, you can hang the shelf higher.
    The loaded shelf then sinks to the right height.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, load, mo):
    _v, _m, _c = load.values, measured(), code()
    tau_now = _v["m"] * _c["g"] * _v["lever"]
    _u = 0.5 + _v["ff"] * tau_now / _v["kp"]
    _b = 2.0 * math.sqrt(_v["kp"] * _m["wrist_inertia_load"])  # zeta = 1 for a clean picture
    _t, _q = simulate_joint(_v["kp"], _b, _m["wrist_inertia_load"], _u, load=tau_now, seconds=1.5)
    rest_now = rest_angle(0.5, tau_now, _v["kp"], _v["ff"])
    _rows = [{"t": float(a), "q": math.degrees(float(b))} for a, b in zip(_t[::5], _q[::5])]
    sag_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44,
            x: { label: "time (s)", domain: [0, 1.5] },
            y: { label: "joint angle (degrees)", domain: [lo, hi], grid: true },
            marks: [
                Plot.ruleY([plan], { stroke: "#147a68", strokeDasharray: "5,4" }),
                Plot.ruleY([aim], { stroke: "#a23b78", strokeDasharray: "2,3" }),
                Plot.line(rows, { x: "t", y: "q", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.text([{t: 1.45, q: plan}], { x: "t", y: "q", text: () => "plan", dy: -8, textAnchor: "end", fill: "#147a68" }),
            ],
        })
        """,
        variables={"rows": _rows, "plan": math.degrees(0.5), "aim": math.degrees(_u),
                   "lo": min(0.0, math.degrees(rest_now)) - 5.0, "hi": max(math.degrees(0.5), math.degrees(_u)) + 5.0},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            sag_plot,
            mo.md(r"""
            Blue: the joint. Teal dashed: the planned angle. Pink dotted: the target that the servo gets.
            The damping is set to $\zeta = 1$ here, so the picture shows the rest angle without swinging.
            """),
        ]
    )
    return rest_now, tau_now


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule as a recipe:

    1. Compute the gravity torque $\tau$ on the joint at the planned angle.
    2. Without feed-forward, the joint rests $\tau / k_p$ below the plan (T2).
    3. With feed-forward, send the target $u = q_{\text{plan}} + \tau / k_p$.
    4. The load pulls the joint $\tau / k_p$ down, onto $q_{\text{plan}}$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    load = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\tau &= \note{mm}{\tangle{m}}\,\text{kg} \cdot g \cdot \note{ll}{\tangle{lever}}\,\text{m} \\"
                r"q_{\text{rest}} &= q_{\text{plan}} - (1 - f)\,\tau / k_p \\"
                r"k_p &= \note{kp}{\tangle{kp}},\quad f = \note{ff}{\tangle{ff}}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 0.3, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": DATA},
                "lever": {"value": 0.09, "min_value": 0.02, "max_value": 0.30, "step": 0.01, "digits": 2, "color": MODEL},
                "kp": {"value": 2.0, "min_value": 1.0, "max_value": 100.0, "step": 1.0, "digits": 0, "color": WEIGHT},
                "ff": {"value": 0.0, "min_value": 0.0, "max_value": 1.0, "step": 0.25, "digits": 2, "color": WEIGHT},
            },
            notes={"mm": "mass in the hand", "ll": "its distance from the axis", "kp": "spring of the servo",
                   "ff": "share of the sag aimed in advance"},
            theme="light",
        )
    )
    return (load,)


@app.cell(hide_code=True)
def _(load, mo, rest_now, tau_now):
    _v = load.values
    mo.vstack(
        [
            load,
            mo.md(
                rf"""
                The load torque is $\tau$ = {tau_now:.3f} N m. The joint rests at {math.degrees(rest_now):.2f}°,
                {math.degrees(0.5 - rest_now):.2f}° below the plan of {math.degrees(0.5):.2f}°.
                Without feed-forward the sag would be {math.degrees(tau_now / _v["kp"]):.2f}°.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code(), measured()
    _h, _hl = _m["wrist_hold_Nm"], _m["wrist_hold_load_Nm"]
    _add = _hl - _h
    mo.md(rf"""
    How our code does it. `ArmIK.ctrl` in [`tidybot.py`](../../real2sim2real/robots/tidybot.py) (lines 349 to 362) is step 3.
    It asks MuJoCo for the torque that holds the arm still (`mj_rne` without speed), then sends $q + g(q)/k_p$.
    The G1 expert uses the same function for both arms ([`g1.py`](../../real2sim2real/robots/g1.py), lines 272 to 283).
    How big is the sag it removes? In the G1 model, the right wrist pitch needs {_h:.3f} N m to hold the hand at the start pose.
    With the Playground wrist ($k_p$ = {_c["pg_wrist_kp"]:.0f}) that is a sag of {math.degrees(_h / _c["pg_wrist_kp"]):.1f}°.
    With our $k_p$ = {_c["g1_wrist_kp"]:.0f} it is {math.degrees(_h / _c["g1_wrist_kp"]):.1f}°, and the feed-forward removes it.
    A {_m["payload_kg"]} kg mass at the palm adds {_add:.3f} N m: a lever of {effective_lever():.3f} m.
    The feed-forward knows only the robot's own parts. A held object is a separate body, so its weight still sags the joint.
    With $k_p$ = {_c["g1_wrist_kp"]:.0f} that sag is {math.degrees(_add / _c["g1_wrist_kp"]):.1f}°; with $k_p$ = {_c["pg_wrist_kp"]:.0f} it would be {math.degrees(_add / _c["pg_wrist_kp"]):.1f}°.
    So `model.py` raises the wrist gain, to let a hand hold a load (docstring, lines 10 to 11).

    **Do.** Predict first, then drag to check:

    1. Keep $k_p$ = 2 and raise $f$ to 1. Where does the joint rest now?
    2. Set $f$ = 0 and $k_p$ = 20. Predict the sag, then check.
    3. Double the mass. Does the sag double?
    """)
    return


@app.cell(hide_code=True)
def _(load, mo, tau_now):
    _v = load.values
    mo.md(rf"""
    **Observe.** The sag is $(1 - f)\,\tau / k_p$ = {(1 - _v["ff"]) * tau_now / _v["kp"]:.4f} rad.
    It grows in proportion to the mass and the lever, and shrinks as $k_p$ grows.

    **Gap check.** The real load torque changes with the pose, so the code computes $g(q)$ again at every tick.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_sag = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_sag])
    return (check_sag,)


@app.cell(hide_code=True)
def _(check_sag, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_sag.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Smooth moves: a soft start and a soft stop

    A target that jumps at once kicks the joint (section 1). A target that moves at a constant speed is better.
    But it still starts and stops with a jolt: its speed jumps from zero to full.
    The smoothstep $s(x) = 3x^2 - 2x^3$ has slope zero at both ends (T3).
    So a move that follows it starts from rest and ends at rest. The price: the middle runs faster.

    **Analogy.** A good driver does not stamp on the pedal at a green light.
    The car rolls off gently, speeds up, and slows down gently before the next light.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, move):
    _v, _c = move.values, code()
    n_ticks = ticks_for(_v["d"], _v["v"], hz=_c["control_hz"])
    _T = n_ticks / _c["control_hz"]
    _ts = np.linspace(0.0, _T, 241)
    _rows = []
    for _name, _x in (("smoothstep", smoothstep(_ts / _T)), ("constant speed", _ts / _T)):
        _rows += [{"t": float(a), "x": 100.0 * _v["d"] * float(b), "id": _name} for a, b in zip(_ts, _x)]
    _ticks = [{"t": k / _c["control_hz"], "x": 100.0 * _v["d"] * float(smoothstep(k / n_ticks))} for k in range(n_ticks + 1)]
    _speed = [{"t": float(a), "s": float(100.0 * _v["d"] / _T * 6 * (a / _T) * (1 - a / _T)), "id": "smoothstep"} for a in _ts]
    _speed += [{"t": float(a), "s": float(100.0 * _v["d"] / _T), "id": "constant speed"} for a in _ts]
    pos_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44,
            color: { legend: true, domain: ["smoothstep", "constant speed"], range: ["#246bce", "#888888"] },
            x: { label: "time (s)" },
            y: { label: "hand travel (cm)", grid: true },
            marks: [
                Plot.line(rows, { x: "t", y: "x", stroke: "id", strokeWidth: 2 }),
                Plot.dot(ticks, { x: "t", y: "x", fill: "#246bce", r: 3 }),
            ],
        })
        """,
        variables={"rows": _rows, "ticks": _ticks},
        width=320,
        height=280,
    )
    speed_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44,
            color: { domain: ["smoothstep", "constant speed"], range: ["#246bce", "#888888"] },
            x: { label: "time (s)" },
            y: { label: "speed (cm/s)", grid: true },
            marks: [
                Plot.ruleY([0]),
                Plot.line(speed, { x: "t", y: "s", stroke: "id", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"speed": _speed},
        width=320,
        height=280,
    )
    mo.vstack(
        [
            mo.hstack([pos_plot, speed_plot], justify="start", gap=1),
            mo.md(r"""
            Left: how far the hand target has moved. The dots are the 10 Hz ticks of the expert.
            Right: the speed. Blue starts and ends at zero and peaks in the middle; gray jumps at both ends.
            """),
        ]
    )
    return (n_ticks,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule as a recipe, as `Expert.move` runs it:

    1. Measure the distance and the turn of the move.
    2. Count the ticks: $n = \lceil \max(d / v,\ \theta / \omega) \cdot 10 \rceil$ at 10 Hz.
    3. At tick $k$, set $x = k / n$ and $s = 3x^2 - 2x^3$.
    4. Move the hand target a share $s$ of the way, and turn it by slerp to $s$.
    5. Solve the arm for that target and send it to the servos.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    move = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"s(x) &= 3x^2 - 2x^3,\quad x = k / n \\"
                r"n &= \lceil 10 \cdot d / v \rceil \\"
                r"d &= \note{dd}{\tangle{d}}\ \text{m},\quad v = \note{vv}{\tangle{v}}\ \text{m/s}"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 0.30, "min_value": 0.02, "max_value": 0.60, "step": 0.01, "digits": 2, "color": STATE},
                "v": {"value": 0.25, "min_value": 0.05, "max_value": 0.50, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={"dd": "distance of the move", "vv": "planned mean speed"},
            theme="light",
        )
    )
    return (move,)


@app.cell(hide_code=True)
def _(mo, move, n_ticks):
    _v = move.values
    _T = n_ticks / code()["control_hz"]
    mo.vstack(
        [
            move,
            mo.md(
                rf"""
                The move gets $n$ = {n_ticks} ticks, so it lasts {_T:.1f} s.
                The mean speed is {_v["d"] / _T:.3f} m/s; the peak speed is {1.5 * _v["d"] / _T:.3f} m/s in the middle.
                The largest acceleration is {6 * _v["d"] / _T ** 2:.3f} m/s², at the start and at the end.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code(), measured()
    _s = _c["speeds"]
    mo.md(rf"""
    How our code does it. `Expert.move` in [`tidybot.py`](../../real2sim2real/robots/tidybot.py)
    counts the ticks on line 866 and applies the smoothstep on lines 869 to 870. The G1 expert uses `_smooth` ([`g1.py`](../../real2sim2real/robots/g1.py), lines 678 to 679).
    The TidyBot speeds are {_s["approach"]} m/s to approach, {_s["descend"]} m/s to descend and {_s["lift"]} m/s to lift.
    It carries at {_s["carry"]} m/s, lowers at {_s["lower"]} m/s and retreats at {_s["retreat"]} m/s (lines 883 to 937).
    The turn has its own limit of {_c["angular_speed"]:.0f} rad/s.
    A recorded TidyBot episode takes {_m["ticks_mean"]} ticks on average: {_m["ticks_mean"] / _m["control_hz"]:.2f} s at {_m["control_hz"]:.0f} Hz.
    The same curve drives the random arm targets of the G1 walker ([`arms.py`](../../real2sim2real/robots/g1_loco/arms.py), lines 20 to 22).
    Each such segment lasts {_c["segment_s"][0]:.0f} s to {_c["segment_s"][1]:.0f} s.
    The Playground gait lifts each foot along the cubic Bezier $x^3 + 3x^2(1 - x)$
    ([`gait.py`](https://github.com/google-deepmind/mujoco_playground/blob/ed49b250021e827ef1bb296e66df6b1e80b2794f/rss2025/mujoco_playground/_src/gait.py), lines 32 to 42).
    Multiply it out: it is the same smoothstep.

    **Do.** Predict first, then drag to check:

    1. Halve the speed $v$. How many ticks does the move get now?
    2. Double the distance $d$ at the same speed. Does the peak speed change?
    3. Find a distance where one more centimetre adds one more tick.
    """)
    return


@app.cell(hide_code=True)
def _(mo, move, n_ticks):
    _v = move.values
    _T = n_ticks / code()["control_hz"]
    mo.md(rf"""
    **Observe.** The peak speed is always 1.5 times the mean speed: here {1.5 * _v["d"] / _T:.3f} against {_v["d"] / _T:.3f} m/s.
    The tick count rounds up, so the real mean speed is at most the planned {_v["v"]:.2f} m/s.

    **Gap check.** The targets change only at 10 Hz. Between two ticks, `TidyBotEnv.step` ramps each target
    ([`tidybot.py`](../../real2sim2real/robots/tidybot.py)).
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
            "Derivation: the overshoot of a spring and a damper": mo.md(r"""
            Why divide by $I$? Newton (T2) gives $I\,\ddot q = k_p(u - q) - b\,\dot q$.
            With $\omega_n = \sqrt{k_p / I}$ and $\zeta = b / (2\sqrt{k_p I})$ this reads $\ddot e + 2\zeta\omega_n \dot e + \omega_n^2 e = 0$ for $e = q - u$.
            Why try an exponential? Its derivatives are copies of itself. For $\zeta < 1$ the roots are $-\zeta\omega_n \pm i\,\omega_n\sqrt{1-\zeta^2}$.
            The first peak comes after half a swing, at $t = \pi / (\omega_n\sqrt{1 - \zeta^2})$.
            There the decay $e^{-\zeta\omega_n t}$ equals $e^{-\pi\zeta/\sqrt{1-\zeta^2}}$: the overshoot.
            The test `test_simulated_overshoot_matches_the_closed_form` checks it with a fine simulation.
            """),
            "Derivation: the sag and the feed-forward": mo.md(r"""
            Why set the torques to zero? At rest $\ddot q = 0$ and $\dot q = 0$ (T2).
            The equation $0 = k_p(u - q) - \tau$ gives $q = u - \tau / k_p$.
            With $u = q_{\text{plan}} + f\,\tau / k_p$, the rest angle is $q_{\text{plan}} - (1 - f)\,\tau / k_p$. For $f = 1$ it is the plan.
            The test `test_rest_angle_is_target_minus_tau_over_kp` runs the joint until it rests and compares.
            """),
            "Derivation: the peak speed of the smoothstep": mo.md(r"""
            Why differentiate? Speed is the slope of the position. The slope of $3x^2 - 2x^3$ is $6x(1 - x)$.
            It is zero at $x = 0$ and $x = 1$ (T3), and largest at $x = 1/2$, where it is $1.5$.
            The position is $d\,s(t/T)$, so the peak speed is $1.5\,d/T$.
            The second slope is $6 - 12x$: largest at the ends, so the peak acceleration is $6\,d/T^2$.
            The Bezier $x^3 + 3x^2(1 - x) = x^3 + 3x^2 - 3x^3 = 3x^2 - 2x^3$.
            The tests `test_smoothstep_peak_speed_by_finite_differences` and `test_bezier_equals_smoothstep` check both.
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

            **Teach back.** A friend sees the robot hand droop a little when it picks up a tin.
            Explain why a position servo droops under a load, and what the code does about it. Answer aloud first.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The servo is a spring: it pushes only when the joint is away from its target.
            At rest its push must match the load, so the joint rests $\tau / k_p$ below the target.
            The code adds the sag of the arm's own weight to the target in advance (`ArmIK.ctrl`).
            A held object is not in that sum. A stiff wrist ($k_p$ = 20 on the G1) keeps its sag small.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the second derivation.
            Then read [PID control](../robotics/14_pid_control.py), section 2, for the I term.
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
