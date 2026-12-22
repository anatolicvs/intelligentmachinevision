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
    """Constants of the arm solvers, as the code sets them.

    real2sim2real/robots/tidybot.py, ArmIK (lines 300 to 362): damping 0.02 and rotation weight 0.3 (line 307),
    joint limits minus 0.02 rad (line 316), tolerances 0.5 mm and 5 mrad and null gain 0.05 (lines 328 to 329),
    step clip 0.25 rad (line 344), success within 4 times the tolerances (line 347).
    Expert.run, move: 40 iterations a tick (line 872). ready_posture (lines 376 to 398): 200 starts, 300 iterations.
    real2sim2real/robots/g1.py, ArmIK (lines 222 to 283): damping 0.03, clip 0.2 rad, tolerances 1 mm and 10 mrad.
    real2sim2real/plugins/robot_tidybot.py, reach_band (lines 54 to 82): radii 0.25 m to 0.95 m in steps of
    0.025 m, at 0 and +-40 degrees; lines 147 to 148: inner edge at least base radius + clearance + 0.06 m,
    outer edge minus 0.02 m. robots/tidybot.py lines 38 and 39: base radius 0.284 m, clearance 0.03 m.
    """
    return {"lam": 0.02, "rot_weight": 0.3, "clip": 0.25, "tol_p_mm": 0.5, "tol_r_mrad": 5.0, "null_gain": 0.05,
            "limit_margin": 0.02, "success_factor": 4, "iters_tick": 40, "ready_tries": 200, "ready_iters": 300,
            "g1_lam": 0.03, "g1_clip": 0.2, "g1_tol_p_mm": 1.0, "g1_tol_r_mrad": 10.0,
            "band_grid": (0.25, 0.95, 0.025), "sector_deg": 40.0, "outer_trim_m": 0.02, "inner_extra_m": 0.06,
            "base_radius_m": 0.284, "clearance_m": 0.03, "arm_joints": 7, "pose_numbers": 6}


@app.function
def measured():
    """Measured numbers. Source: real2sim2real/results/tidybot_expert_synthetic.json, keys named per line."""
    return {
        "reach_band_m": (0.37399999999999994, 0.8050000000000005),  # reach_band_m
        "episodes_recorded": 50,                                    # recorded_seeds_0_49.episodes
        "failure_none_recorded": 50,                                # recorded_seeds_0_49.failure_modes.none
        "episodes_heldout": 200,                                    # heldout_seeds_1000_1199.episodes
        "failure_none_heldout": 200,                                # heldout_seeds_1000_1199.failure_modes.none
    }


@app.function
def toy():
    """The toy arms of this notebook: a 2-link arm (section 1) and a 3-link arm (sections 2 and 3), lengths in m."""
    return {"two": np.array([0.4, 0.4]), "three": np.array([0.35, 0.30, 0.20]), "aim_rad": 0.35,
            "start_two": np.array([0.9, -1.6]), "start_three": np.array([0.0, 1.4, 1.0]),
            "goal_three": np.array([0.45, 0.30]), "rest_three": np.array([0.4, 1.5, 0.4]),
            "pose_target": np.array([0.5, 0.5, 0.0]), "pose_test": np.array([0.2, 0.2, 2.0]),
            "lo": np.array([-1.5, -1.0, -2.5]), "hi": np.array([2.0, 2.6, 1.5])}


@app.function
def fk(q, lengths):
    """Hand position (x, y) of a planar arm: each joint angle adds to the direction of the next link."""
    a = np.cumsum(np.asarray(q, dtype=float))
    return np.array([np.sum(lengths * np.cos(a)), np.sum(lengths * np.sin(a))])


@app.function
def joints(q, lengths):
    """Points of a planar arm from the shoulder to the hand, for drawing."""
    a = np.cumsum(np.asarray(q, dtype=float))
    steps = np.c_[lengths * np.cos(a), lengths * np.sin(a)]
    return np.vstack([[0.0, 0.0], np.cumsum(steps, axis=0)])


@app.function
def jacobian(q, lengths):
    """2 x n Jacobian of the hand position of a planar arm: column i is the hand velocity per unit speed of joint i."""
    a = np.cumsum(np.asarray(q, dtype=float))
    s, c = lengths * np.sin(a), lengths * np.cos(a)
    return np.vstack([-np.cumsum(s[::-1])[::-1], np.cumsum(c[::-1])[::-1]])


@app.function
def dls_step(J, e, lam):
    """Damped least squares step: J^T (J J^T + lam^2 I)^-1 e (robots/tidybot.py ArmIK.solve, lines 340 to 341)."""
    J = np.asarray(J, dtype=float)
    return J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(J.shape[0]), np.asarray(e, dtype=float))


@app.function
def ik_run(target, q0, lengths, lam, clip, iters=60, tol=5e-4, rest=None, k=0.0, lim=None):
    """The loop of ArmIK.solve on a planar arm: stop at the tolerance, damped step, null-space pull, clip, limits."""
    q = np.array(q0, dtype=float)
    errs, hands, steps = [], [fk(q, lengths)], []
    for _ in range(iters):
        e = np.asarray(target, dtype=float) - fk(q, lengths)
        errs.append(float(np.linalg.norm(e)))
        if errs[-1] < tol:
            break
        J = jacobian(q, lengths)
        jinv = J.T @ np.linalg.inv(J @ J.T + lam * lam * np.eye(2))
        dq = jinv @ e
        if rest is not None:
            dq = dq + (np.eye(len(q)) - jinv @ J) @ (k * (np.asarray(rest) - q))
        dq = np.clip(dq, -clip, clip)
        steps.append(float(np.linalg.norm(dq)))
        q = q + dq
        if lim is not None:
            q = np.clip(q, -lim, lim)
        hands.append(fk(q, lengths))
    else:
        errs.append(float(np.linalg.norm(np.asarray(target) - fk(q, lengths))))
    return {"q": q, "errs": np.array(errs), "hands": np.array(hands), "steps": np.array(steps),
            "reached": errs[-1] < tol}


@app.function
def move_run(q0, target, lengths, k, rest, ticks=20, lam=0.02):
    """A move as Expert.move runs it: the hand target slides to `target` in `ticks` smoothstep ticks,
    and each tick calls the solver (40 iterations at most) from the last joint angles."""
    q = np.array(q0, dtype=float)
    p0 = fk(q, lengths)
    for i in range(1, ticks + 1):
        s = i / ticks
        s = s * s * (3 - 2 * s)
        q = ik_run(p0 + s * (np.asarray(target) - p0), q, lengths, lam, 0.25, iters=40, rest=rest, k=k)["q"]
    return q


@app.function
def pose_batch(target, starts, lengths, lo, hi, lam=0.02, clip=0.25, iters=300, wr=0.3):
    """Many starts at once for a planar pose (x, y, hand angle), with joint limits lo, hi, as ready_posture tries them.

    Returns the final joint angles and the success flags (within 4 times 0.5 mm and 5 mrad, as ArmIK.solve).
    """
    Q = np.clip(np.array(starts, dtype=float), lo, hi)
    done = np.zeros(len(Q), dtype=bool)

    def errors(Q):
        A = np.cumsum(Q, axis=1)
        ep = np.c_[target[0] - (lengths * np.cos(A)).sum(1), target[1] - (lengths * np.sin(A)).sum(1)]
        er = (target[2] - A[:, -1] + math.pi) % (2 * math.pi) - math.pi
        return A, ep, er

    for _ in range(iters):
        A, ep, er = errors(Q)
        done |= (np.hypot(ep[:, 0], ep[:, 1]) < 5e-4) & (np.abs(er) < 5e-3)
        s, c = np.sin(A) * lengths, np.cos(A) * lengths
        J = np.stack([-np.cumsum(s[:, ::-1], 1)[:, ::-1], np.cumsum(c[:, ::-1], 1)[:, ::-1],
                      np.full_like(s, wr)], axis=1)
        M = J @ np.transpose(J, (0, 2, 1)) + lam * lam * np.eye(3)
        e = np.c_[ep, wr * er]
        dq = np.einsum("nji,nj->ni", J, np.linalg.solve(M, e[..., None])[..., 0])
        dq[done] = 0.0
        Q = np.clip(Q + np.clip(dq, -clip, clip), lo, hi)
    _, ep, er = errors(Q)
    ok = (np.hypot(ep[:, 0], ep[:, 1]) < 4 * 5e-4) & (np.abs(er) < 4 * 5e-3)
    return Q, ok


@app.function
def p_at_least_one(p, n):
    """Chance that at least one of n independent starts succeeds, each with chance p: 1 - (1 - p)^n."""
    return 1.0 - (1.0 - p) ** n


@app.function
def starts_needed(p, goal):
    """Smallest n with 1 - (1 - p)^n >= goal, for 0 < p < 1."""
    return math.ceil(math.log(1.0 - goal) / math.log(1.0 - p))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the damped least squares step and the cost it minimizes.",
         "dq = $J^{\\top}$ (J $J^{\\top}$ + $\\lambda^{2}$ I)${}^{-1}$ e. It minimizes |J dq - e|${}^{2}$ + $\\lambda^{2}$ |dq|${}^{2}$."),
        ("How large can one damped step be, for an error e?",
         "At most |e| / (2 lambda): each singular value s gives the gain s / ($s^{2}$ + $\\lambda^{2}$) <= 1 / (2 lambda)."),
        ("Which damping, step clip and tolerances does the TidyBot ArmIK use?",
         "TidyBot: lambda = 0.02, clip 0.25 rad, 0.5 mm and 5 mrad. G1: 0.03, 0.2 rad, 1 mm and 10 mrad."),
        ("How does the 6D error mix position and turn?",
         "e = (position error, 0.3 times the turn error): a turn error of 1 rad counts like 0.3 m."),
        ("What does the term (I - J+ J) k (rest - q) do?",
         "It pulls the joints toward the rest posture only along directions that do not move the hand."),
        ("Why does ready_posture try 200 random starts?",
         "One start can get stuck at a joint limit. With chance p each, 200 starts fail together only with (1 - p)${}^{200}$."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Jacobian maps joint to hand",
         r"The Jacobian $J$ holds the first derivatives of the hand position by the joint angles. "
         r"To first order, a joint change $\delta q$ moves the hand by $J\,\delta q$."),
        ("T2", "Damped step is a penalized fit",
         r"The damped step is defined as the $\delta q$ that makes "
         r"$\lVert J\,\delta q - e\rVert^2 + \lambda^2\lVert\delta q\rVert^2$ smallest."),
        ("T3", "Null space leaves hand still",
         r"A joint change $n$ with $J\,n = 0$ lies in the null space of $J$. To first order it moves the hand nowhere."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("D", "Damped step stays bounded", ["T1", "T2"]),
        ("N", "Spare joint pulls toward rest", ["T3", "D"]),
        ("M", "Many starts find a solution", ["D"]),
        ("G", "Hand reaches the grasp pose", ["N", "M"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "An arm has the Jacobian J = [[2, 0], [0, 3]] (m per rad). Joint 1 turns by 0.01 rad. How far does the hand move?",
         "0.02 m", ["0.03 m", "0.05 m", "0.01 m"],
         "Column 1 of J is (2, 0), so the hand moves 2 × 0.01 = 0.02 m along x. The answer 0.03 m reads column 2. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 2."),
        ("footing", "Which x makes the squared error of A x - b smallest?",
         "The x with AᵀA x = Aᵀb", ["The x with A x = 0", "The x with x = A b"],
         "The slope of the squared error is zero there: the normal equations. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        ("footing", "What is the null space of a matrix J?",
         "All vectors n with J n = 0", ["All vectors n with J n = n", "Only the zero vector"],
         "The null space holds every vector that J sends to zero. It holds more than zero when J has fewer rows than columns. "
         "If this was new, read [Rank and null space](../linear_algebra/03_rank_null_space.py), section 3."),
        (1, "With damping λ = 0.02, how many radians per metre of error can one damped step take at most?",
         "25 rad per metre", ["50 rad per metre", "No limit at all", "0.02 rad per metre"],
         "Each direction gets the gain σ / (σ² + λ²), which peaks at 1 / (2λ) = 25 when σ = λ. "
         "50 is 1/λ; no limit holds for the plain pseudo-inverse."),
        (1, "Near full stretch the smallest singular value σ of J goes to zero. What does the plain step do along it?",
         "It grows like 1/σ", ["It shrinks like σ", "It stays the same size"],
         "The plain pseudo-inverse divides by σ. The damped step multiplies by σ / (σ² + λ²), which goes to zero instead."),
        (2, "A 3-link planar arm puts its hand on a point. How many joint directions leave the hand still?",
         "One", ["Zero", "Two", "Three"],
         "Three joints, two numbers to match: 3 - 2 = 1 free direction. The TidyBot arm has 7 joints for 6 numbers: also one."),
        (2, "What does (I - J⁺J) do to a joint change?",
         "It removes the part that moves the hand", ["It removes the part that moves nothing", "It scales it by the damping"],
         "J (I - J⁺J) = 0, so what is left moves the hand nowhere (T3). The pull uses only that part."),
        (3, "One random start succeeds with chance p = 0.3. What is the chance that at least one of 5 starts succeeds?",
         "0.83", ["1.50", "0.30", "0.00"],
         "All 5 fail with 0.7⁵ = 0.17, so at least one succeeds with 0.83. Adding 5 × 0.3 = 1.50 counts overlaps twice; "
         "0.3⁵ is the chance that all five succeed."),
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
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 110 1210 338" width="100%" style="max-width:1210px;height:auto" role="img" aria-labelledby="r2s52-ik-title r2s52-ik-desc">
<title id="r2s52-ik-title">The inverse kinematics loop</title>
<desc id="r2s52-ik-desc">The error between the hand and its target goes through the damped Jacobian step. The step is clipped and the joint limits hold. The loop repeats until the hand is close.</desc>
<defs><marker id="r2s52-ik-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect y="110" width="100%" height="100%" fill="#ffffff"/>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s52-ik-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s52-ik-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s52-ik-head)"/>
<line x1="905.0" y1="210.0" x2="1031.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s52-ik-head)"/>
<path d="M845 350.0 V398.0 Q845 408.0 835 408.0 H375 Q365 408.0 365 398.0 V350.0" fill="none" stroke="#1b1b1b" stroke-width="3" stroke-dasharray="10 7" marker-end="url(#r2s52-ik-head)"/>
<rect x="499.2" y="392.0" width="211.6" height="32" fill="#ffffff"/>
<text x="605.0" y="414.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-style="italic" fill="#1b1b1b" text-anchor="middle">repeat until close</text>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><circle cx="50" cy="50" r="38"/><circle cx="50" cy="50" r="24"/><circle cx="50" cy="50" r="9" fill="#fff"/><path d="M50 50 L88 12 M76 12 H88 V24" stroke-width="5"/></g></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Target pose</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">where the hand goes</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M30 84 V14 M22 24 L30 12 L38 24"/><path d="M14 84 H90 M80 76 L92 84 L80 92"/><path d="M46 84 V76 M62 84 V76 M78 84 V78" stroke-width="3.5"/><path d="M30 84 L72 42 M60 40 L74 40 L74 54" stroke-width="4"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Error</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">position, turn</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g stroke="none"><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(0 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(45 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(90 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(135 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(180 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(225 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(270 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(315 50 50)"/><circle cx="50" cy="50" r="28" fill="#fff"/><circle cx="50" cy="50" r="12" fill="#f2b200"/></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Damped step</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">Jacobian, lambda</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M50 8 L86 20 V48 C86 70 70 86 50 94 C30 86 14 70 14 48 V20 Z" fill="#fff"/><path d="M34 50 L46 62 L68 38" stroke="#f2b200" stroke-width="8"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Clip, limits</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">0.25 rad, ranges</text>
<rect x="1035.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1051.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round"><ellipse cx="50" cy="22" rx="30" ry="10"/><path d="M20 22 V76 C20 90 80 90 80 76 V22"/><path d="M20 40 C20 54 80 54 80 40"/><path d="M20 58 C20 72 80 72 80 58"/></g></g>
<text x="1085" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Joint angles</text>
<text x="1085" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">7 numbers</text>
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
    assert flows.svg("52_hand_to_point_ik") == flow_svg()


@app.function
def test_damped_step_minimizes_the_penalized_cost():
    # Independent route: the normal equations (J^T J + lam^2 I) dq = J^T e, and random nudges that never lower
    # the cost. Seeded matrices; the cost is a strict convex quadratic, so no nudge can win (no false failure).
    rng = np.random.default_rng(5)
    for rows, cols in ((2, 2), (2, 3), (6, 7)):
        for _ in range(50):
            J, e, lam = rng.normal(size=(rows, cols)), rng.normal(size=rows), rng.uniform(0.01, 0.5)
            dq = dls_step(J, e, lam)
            normal = np.linalg.solve(J.T @ J + lam * lam * np.eye(cols), J.T @ e)
            assert np.allclose(dq, normal, atol=1e-9)
            cost = lambda x: float(np.sum((J @ x - e) ** 2) + lam * lam * np.sum(x ** 2))  # noqa: E731
            assert all(cost(dq + 1e-3 * rng.normal(size=cols)) > cost(dq) for _ in range(20))


@app.function
def test_damped_step_is_bounded_by_one_over_two_lambda():
    # The bound |dq| <= |e| / (2 lam) on random and on nearly singular Jacobians, and the peak gain at sigma = lam.
    rng = np.random.default_rng(6)
    for _ in range(300):
        J = rng.normal(size=(2, 3))
        J[1] = J[0] * rng.choice([1.0, 1.0 + 1e-6])  # half of them nearly singular
        e, lam = rng.normal(size=2), rng.uniform(0.005, 0.3)
        assert np.linalg.norm(dls_step(J, e, lam)) <= np.linalg.norm(e) / (2 * lam) * (1 + 1e-9)
    lam = 0.02
    sigma = np.linspace(1e-4, 0.2, 200_001)
    gain = sigma / (sigma ** 2 + lam ** 2)
    assert abs(sigma[np.argmax(gain)] - lam) < 1e-5 and abs(gain.max() - 1 / (2 * lam)) < 1e-6


@app.function
def test_null_space_moves_nothing():
    # J (I - J+ J) = 0 with the plain pseudo-inverse, and a finite move along n changes the hand only to second order.
    rng = np.random.default_rng(7)
    lengths = toy()["three"]
    for _ in range(100):
        q = rng.uniform(-2, 2, 3)
        J = jacobian(q, lengths)
        P = np.eye(3) - np.linalg.pinv(J) @ J
        assert np.abs(J @ P).max() < 1e-12
        n = P @ rng.normal(size=3)
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        assert np.linalg.norm(fk(q + 1e-4 * n, lengths) - fk(q, lengths)) < 1e-7  # O(h^2) with h = 1e-4


@app.function
def test_jacobian_by_central_differences():
    rng = np.random.default_rng(8)
    for lengths in (toy()["two"], toy()["three"]):
        for _ in range(50):
            q = rng.uniform(-3, 3, len(lengths))
            h = 1e-6
            num = np.column_stack([(fk(q + h * d, lengths) - fk(q - h * d, lengths)) / (2 * h) for d in np.eye(len(q))])
            assert np.allclose(num, jacobian(q, lengths), atol=1e-8)


@app.function
def test_pull_keeps_the_hand_on_the_target():
    # A move with the code's null gain 0.05 ends within the 0.5 mm tolerance, and nearer to the rest posture.
    t = toy()
    for rest_elbow in (0.6, 1.5, 2.2):
        rest = np.array([t["rest_three"][0], rest_elbow, t["rest_three"][2]])
        free = move_run(t["start_three"], t["goal_three"], t["three"], 0.0, rest)
        pulled = move_run(t["start_three"], t["goal_three"], t["three"], code()["null_gain"], rest)
        assert np.linalg.norm(fk(pulled, t["three"]) - t["goal_three"]) < code()["tol_p_mm"] / 1000
        assert np.linalg.norm(pulled - rest) < np.linalg.norm(free - rest)


@app.function
def test_many_starts_match_the_formula():
    # 4,000 seeded starts of the toy pose solver give p_hat; 800 groups of 5 starts give the share of groups with
    # at least one success. Its standard error is near 0.016; a tolerance of 0.08 (5 standard errors) fails a
    # correct formula with a probability below 1e-6.
    t = toy()
    rng = np.random.default_rng(9)
    _, ok = pose_batch(t["pose_test"], rng.uniform(t["lo"], t["hi"], (4000, 3)), t["three"], t["lo"], t["hi"])
    p_hat = float(ok.mean())
    assert 0.1 < p_hat < 0.9
    groups = ok.reshape(800, 5).any(axis=1).mean()
    assert abs(groups - p_at_least_one(p_hat, 5)) < 0.08


@app.function
def test_measured_band_and_episodes():
    m, c = measured(), code()
    lo, hi = m["reach_band_m"]
    # Inner edge: base radius + clearance + 0.06 m. Outer edge + 0.02 m lies on the 2.5 cm grid from 0.25 m.
    assert abs(lo - (c["base_radius_m"] + c["clearance_m"] + c["inner_extra_m"])) < 1e-9
    k = (hi + c["outer_trim_m"] - c["band_grid"][0]) / c["band_grid"][2]
    assert abs(k - round(k)) < 1e-9 and round(k) == 23
    assert m["failure_none_recorded"] == m["episodes_recorded"] and m["failure_none_heldout"] == m["episodes_heldout"]


@app.function
def test_quiz_answers():
    # Footing: column 1 of diag(2, 3) times 0.01 rad; normal equations equal numpy's least squares; null space of J.
    assert np.allclose(np.array([[2.0, 0.0], [0.0, 3.0]]) @ [0.01, 0.0], [0.02, 0.0])
    A, b = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]), np.array([1.0, 2.0, 2.0])
    assert np.allclose(np.linalg.solve(A.T @ A, A.T @ b), np.linalg.lstsq(A, b, rcond=None)[0])
    J = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    assert np.allclose(J @ np.array([1.0, -1.0, 1.0]), 0.0)
    # Section 1: 1 / (2 lam) = 25 at lam = 0.02 (50 is 1 / lam); the plain gain 1 / sigma grows without bound.
    assert abs(1 / (2 * 0.02) - 25.0) < 1e-12 and abs(1 / 0.02 - 50.0) < 1e-12
    assert dls_step(np.array([[1e-6, 0.0], [0.0, 1.0]]), [1.0, 0.0], 0.0)[0] > 1e5
    # Section 2: 3 - 2 = 1 free direction; the TidyBot arm 7 - 6 = 1.
    q = np.array([0.3, 0.8, 0.5])
    assert np.linalg.matrix_rank(jacobian(q, toy()["three"])) == 2
    assert code()["arm_joints"] - code()["pose_numbers"] == 1
    # Section 3: 1 - 0.7^5 = 0.83; 5 x 0.3 = 1.50; 0.3^5 rounds to 0.00.
    assert f"{p_at_least_one(0.3, 5):.2f}" == "0.83" and f"{5 * 0.3:.2f}" == "1.50" and f"{0.3 ** 5:.2f}" == "0.00"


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            # Moving the hand to a point: small steps, a damper and a resting pose

            **Analogy.** Reach for a jar on a high shelf. With a bent arm, a small hand move needs a small arm move.
            At full stretch, the same small hand move needs a big arm move, or no move works at all.

            The TidyBot arm has 7 joints. The plan gives a hand pose: a point and an orientation ([notebook 51](51_rotations_quaternions.py)).
            Which 7 joint angles put the hand there? No formula gives them directly.
            So the solver takes small steps: measure the error, step, measure again.
            This search is inverse kinematics, IK for short.
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. The error goes into a damped step, and the code clips the step.
            The dashed arrow repeats the loop until the hand is close.

            | Where this idea lives in the repository | File |
            |---|---|
            | `ArmIK`: damped steps, null-space pull, clip, limits | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), lines 300 to 362 |
            | `ready_posture`: many random starts | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), lines 376 to 398 |
            | The G1 arm solver | [`real2sim2real/robots/g1.py`](../../real2sim2real/robots/g1.py), lines 222 to 283 |
            | The reach band of the robot stage | [`real2sim2real/plugins/robot_tidybot.py`](../../real2sim2real/plugins/robot_tidybot.py), lines 54 to 82 |
            | Measured reach band and episodes | [`real2sim2real/results/tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [Arm kinematics](../robotics/02_arm_kinematics.py) | the Jacobian and the theory of damped least squares |
            | [Rank and null space](../linear_algebra/03_rank_null_space.py) | self-motion: postures that keep the hand still |
            | [Minimum-norm solutions](../linear_algebra/05_minimum_norm_mpc.py) | the smallest step that meets a target |
            | [Where the robot stands](50_where_the_robot_stands.py) | the reach ring that this solver measures |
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
    ## 1. One damped step at a time

    How big should each step be? The Jacobian (T1) says how a small joint change moves the hand.
    So we look for a step $\delta q$ with $J\,\delta q = e$, where $e$ is the error: target minus hand.
    Near full stretch, $J$ loses one direction. The exact answer then asks for a huge step.
    The damped step adds a cost for big steps (T2). The number $\lambda$, the damping, sets that cost.
    The toy below is a 2-link arm with links of 0.4 m. Its hand reaches 0.8 m at full stretch.

    **Analogy.** On ice, a big turn of the steering wheel does little and risks a spin.
    A careful driver turns a little, looks, and turns again. The damping is that care.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, reach):
    _v, _t = reach.values, toy()
    _aim = _t["aim_rad"]
    target_s1 = _v["r"] * np.array([math.cos(_aim), math.sin(_aim)])
    run_plain = ik_run(target_s1, _t["start_two"], _t["two"], 0.0, _v["clip"])
    run_damped = ik_run(target_s1, _t["start_two"], _t["two"], _v["lam"], _v["clip"])
    _circle = [{"x": 0.8 * math.cos(a), "y": 0.8 * math.sin(a)} for a in np.linspace(-0.6, 1.6, 90)]
    _arms, _paths = [], []
    for _name, _run in (("plain, λ = 0", run_plain), ("damped", run_damped)):
        _arms += [{"x": float(x), "y": float(y), "id": _name} for x, y in joints(_run["q"], _t["two"])]
        _paths += [{"x": float(x), "y": float(y), "id": _name} for x, y in _run["hands"]]
    _start = [{"x": float(x), "y": float(y)} for x, y in joints(_t["start_two"], _t["two"])]
    arm_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginBottom: 36,
            x: { domain: [-0.2, 1.0], label: "x (m)" },
            y: { domain: [-0.5, 0.7], label: "y (m)" },
            color: { legend: true, domain: ["plain, λ = 0", "damped"], range: ["#888888", "#246bce"] },
            marks: [
                Plot.line(circle, { x: "x", y: "y", stroke: "#cccccc", strokeDasharray: "4,4" }),
                Plot.line(start, { x: "x", y: "y", stroke: "#cccccc", strokeWidth: 3 }),
                Plot.dot(paths, { x: "x", y: "y", fill: "id", r: 2.2 }),
                Plot.line(arms, { x: "x", y: "y", z: "id", stroke: "id", strokeWidth: 3 }),
                Plot.dot([target], { x: "x", y: "y", fill: "#147a68", r: 6 }),
            ],
        })
        """,
        variables={"circle": _circle, "arms": _arms, "paths": _paths, "start": _start,
                   "target": {"x": float(target_s1[0]), "y": float(target_s1[1])}},
        width=320,
        height=320,
    )
    _rows = []
    for _name, _run in (("plain, λ = 0", run_plain), ("damped", run_damped)):
        _rows += [{"i": i, "e": max(1000.0 * float(x), 1e-3), "id": _name} for i, x in enumerate(_run["errs"])]
    err_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { label: "iteration", domain: [0, 60] },
            y: { type: "log", label: "hand error (mm)", domain: [0.001, 1000], grid: true },
            color: { domain: ["plain, λ = 0", "damped"], range: ["#888888", "#246bce"] },
            marks: [
                Plot.ruleY([tol], { stroke: "#a23b78", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "i", y: "e", stroke: "id", strokeWidth: 2 }),
                Plot.dot(rows, { x: "i", y: "e", fill: "id", r: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "tol": code()["tol_p_mm"]},
        width=330,
        height=300,
    )
    mo.vstack(
        [
            mo.hstack([arm_plot, err_plot], justify="start", gap=1),
            mo.md(r"""
            Left: the toy arm. Gray: the start pose and the reach circle. Teal: the target. Dots: the hand after each step.
            Right: the hand error at each iteration. The dashed line is the 0.5 mm tolerance of the code.
            """),
        ]
    )
    return run_damped, run_plain, target_s1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule as a recipe, as `ArmIK.solve` runs it:

    1. Measure the error $e$: target minus hand. With an orientation, add 0.3 times the turn error.
    2. Stop if the error is below the tolerance.
    3. Build the Jacobian $J$ at the current joint angles.
    4. Take the damped step $\delta q = J^\top (J J^\top + \lambda^2 I)^{-1} e$.
    5. Clip each joint change, then clip the angles to the joint limits. Go to step 1.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, WEIGHT, mo):
    reach = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r &= \note{rr}{\tangle{r}}\ \text{m} \\"
                r"\delta q &= J^\top \big(J J^\top + \lambda^2 I\big)^{-1} e \\"
                r"\lambda &= \note{la}{\tangle{lam}},\quad \text{clip} = \note{cl}{\tangle{clip}}\ \text{rad}"
                r"\end{aligned}"
            ),
            parameters={
                "r": {"value": 0.85, "min_value": 0.40, "max_value": 0.95, "step": 0.01, "digits": 2, "color": STATE},
                "lam": {"value": 0.10, "min_value": 0.0, "max_value": 0.20, "step": 0.005, "digits": 3, "color": WEIGHT},
                "clip": {"value": 0.25, "min_value": 0.05, "max_value": 1.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={"rr": "distance of the target", "la": "damping: the price of a big step",
                   "cl": "largest change of one joint"},
            theme="light",
        )
    )
    return (reach,)


@app.cell(hide_code=True)
def _(mo, reach, run_damped, run_plain):
    _v = reach.values

    def _say(run):
        n = len(run["errs"]) - 1
        return f"reaches 0.5 mm after {n} steps" if run["reached"] else f"ends {1000 * run['errs'][-1]:.1f} mm away"

    _bound = "no bound" if _v["lam"] == 0 else f"{1 / (2 * _v['lam']):.0f} rad per metre"
    _big_p = float(run_plain["steps"].max()) if len(run_plain["steps"]) else 0.0
    _big_d = float(run_damped["steps"].max()) if len(run_damped["steps"]) else 0.0
    mo.vstack(
        [
            reach,
            mo.md(
                rf"""
                The plain step {_say(run_plain)}. The damped step {_say(run_damped)}.
                The largest joint change: plain {_big_p:.2f} rad, damped {_big_d:.2f} rad.
                One damped step can take at most {_bound} of error.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code()
    mo.md(rf"""
    How our code does it. `ArmIK.solve` in [`tidybot.py`](../../real2sim2real/robots/tidybot.py)
    (lines 328 to 347) is this recipe on 7 joints. It uses $\lambda$ = {_c["lam"]} and clips each joint to {_c["clip"]} rad.
    The joint limits keep {_c["limit_margin"]} rad away from the ends (line 316).
    It stops below {_c["tol_p_mm"]} mm and {_c["tol_r_mrad"]:.0f} mrad. After the last iteration it accepts {_c["success_factor"]} times these tolerances.
    The error has 6 numbers: 3 for position, 3 for the turn from `rotvec` ([notebook 51](51_rotations_quaternions.py)).
    The turn counts with the weight {_c["rot_weight"]}: a turn error of 1 rad counts like {_c["rot_weight"]} m.
    The G1 solver in [`g1.py`](../../real2sim2real/robots/g1.py) (lines 251 to 270) uses $\lambda$ = {_c["g1_lam"]}.
    It clips at {_c["g1_clip"]} rad and stops below {_c["g1_tol_p_mm"]:.0f} mm and {_c["g1_tol_r_mrad"]:.0f} mrad.

    **Do.** Predict first, then drag to check:

    1. Keep $r$ = 0.85 m, past the reach. Lower $\lambda$ to 0.02, the value of the code. Does the error still settle?
    2. Set $r$ to 0.79 m, 1 cm inside the reach. Which step gets there first?
    3. Set $r$ to 0.70 m and shrink the clip to 0.05 rad. Does the hand still get there, and how fast?
    """)
    return


@app.cell(hide_code=True)
def _(mo, reach, run_damped):
    _v = reach.values
    _short = max(0.0, _v["r"] - 0.8)
    _end = float(run_damped["errs"][-1])
    if run_damped["reached"]:
        _how = "The damped hand reaches the target."
    elif _end < _short + 0.002:
        _how = "The damped hand settles at the closest point it can reach."
    else:
        _how = "The damped hand keeps jumping: its steps stay large, and only the clip holds them."
    mo.md(rf"""
    **Observe.** Your target lies {1000 * _short:.0f} mm beyond the reach circle, and the damped hand ends {1000 * _end:.0f} mm away.
    {_how}

    **Gap check.** Damping slows the last steps near full stretch; the reach band of section 3 stays 2 cm inside that edge.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_step = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_step])
    return (check_step,)


@app.cell(hide_code=True)
def _(check_step, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_step.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. A spare joint: pull toward a resting pose

    The TidyBot arm has 7 joints, and a hand pose fixes 6 numbers: 3 for position, 3 for orientation.
    So one joint direction is spare. Moving along it changes the posture, but not the hand (T3).
    Without care, the elbow drifts a little with every move. After many moves it can end in an odd posture.
    The solver uses the spare direction. It nudges the arm toward a resting pose, but only inside the null space.
    The toy below has 3 links for a 2D point: one spare direction as well.

    **Analogy.** Put your hand flat on a table and keep it still. You can still lift or drop your elbow.
    The hand does not move.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pull):
    _v, _t = pull.values, toy()
    rest_s2 = np.array([_t["rest_three"][0], math.radians(_v["elbow"]), _t["rest_three"][2]])
    q_free = move_run(_t["start_three"], _t["goal_three"], _t["three"], 0.0, rest_s2)
    q_pull = move_run(_t["start_three"], _t["goal_three"], _t["three"], _v["k"], rest_s2)
    _arms = []
    for _name, _q in (("rest pose", rest_s2), ("no pull, k = 0", q_free), ("with your pull", q_pull)):
        _arms += [{"x": float(x), "y": float(y), "id": _name} for x, y in joints(_q, _t["three"])]
    pose_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginBottom: 36,
            x: { domain: [-0.3, 0.7], label: "x (m)" },
            y: { domain: [-0.3, 0.7], label: "y (m)" },
            color: { legend: true, domain: ["rest pose", "no pull, k = 0", "with your pull"],
                     range: ["#cccccc", "#888888", "#246bce"] },
            marks: [
                Plot.line(arms, { x: "x", y: "y", z: "id", stroke: "id", strokeWidth: 3 }),
                Plot.dot(arms, { x: "x", y: "y", fill: "id", r: 3 }),
                Plot.dot([goal], { x: "x", y: "y", fill: "#147a68", r: 6 }),
            ],
        })
        """,
        variables={"arms": _arms, "goal": {"x": float(_t["goal_three"][0]), "y": float(_t["goal_three"][1])}},
        width=360,
        height=360,
    )
    mo.vstack(
        [
            pose_plot,
            mo.md(r"""
            Both arms end with the hand on the teal target. The blue arm used the pull during the move; the dark gray arm did not.
            The light gray arm is the rest pose itself.
            """),
        ]
    )
    return q_free, q_pull, rest_s2


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule as a recipe:

    1. Take the damped step of section 1.
    2. Compute the wish $k\,(q_{\text{rest}} - q)$: a small move toward the rest pose.
    3. Remove from the wish the part that moves the hand: multiply by $(I - J^{+}J)$.
    4. Add what is left to the step. Then clip and repeat, as before.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    pull = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\delta q &\mathrel{+}= \big(I - J^{+}J\big)\,k\,\big(q_{\text{rest}} - q\big) \\"
                r"k &= \note{kk}{\tangle{k}},\quad q_{2,\text{rest}} = \note{el}{\tangle{elbow}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 0.05, "min_value": 0.0, "max_value": 0.30, "step": 0.01, "digits": 2, "color": WEIGHT},
                "elbow": {"value": 90.0, "min_value": 10.0, "max_value": 140.0, "step": 5.0, "digits": 0, "color": MODEL},
            },
            notes={"kk": "strength of the pull", "el": "elbow angle of the rest pose"},
            theme="light",
        )
    )
    return (pull,)


@app.cell(hide_code=True)
def _(mo, pull, q_free, q_pull, rest_s2):
    _t = toy()
    _e_free = 1000 * float(np.linalg.norm(fk(q_free, _t["three"]) - _t["goal_three"]))
    _e_pull = 1000 * float(np.linalg.norm(fk(q_pull, _t["three"]) - _t["goal_three"]))
    mo.vstack(
        [
            pull,
            mo.md(
                rf"""
                Hand error: {_e_free:.3f} mm without the pull, {_e_pull:.3f} mm with it.
                Distance to the rest pose: {float(np.linalg.norm(q_free - rest_s2)):.3f} rad without, {float(np.linalg.norm(q_pull - rest_s2)):.3f} rad with.
                The elbow ends at {math.degrees(q_free[1]):.0f}° without and {math.degrees(q_pull[1]):.0f}° with the pull.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code()
    mo.md(rf"""
    How our code does it. `ArmIK.solve` adds the pull in [`tidybot.py`](../../real2sim2real/robots/tidybot.py)
    (lines 342 to 343), with $k$ = {_c["null_gain"]} (line 329). The rest pose is the ready posture of the task.
    The expert passes it at every tick of a move (`Expert.run`, line 872, at most {_c["iters_tick"]} iterations).
    The toy above runs a move of 20 such ticks.
    The G1 solver does the same with its own ready posture ([`g1.py`](../../real2sim2real/robots/g1.py), lines 265 to 266).

    **Do.** Predict first, then drag to check:

    1. Set $k$ to 0. Do the two arms differ?
    2. Raise $k$ to 0.05, the value of the code. Does the hand still reach the target?
    3. Change the rest elbow angle. Which way does the blue elbow follow?
    """)
    return


@app.cell(hide_code=True)
def _(mo, pull, q_pull, rest_s2):
    _k = pull.values["k"]
    _t = toy()
    _J = jacobian(q_pull, _t["three"])
    _leak = float(np.abs(_J @ (np.eye(3) - np.linalg.pinv(_J) @ _J)).max())
    mo.md(rf"""
    **Observe.** With $k$ = {_k:.2f}, the hand stays on the target and the elbow moves toward the rest angle.
    With the plain pseudo-inverse, $J\,(I - J^{{+}}J)$ has no entry above {_leak:.0e}: the pull moves the hand nowhere.

    **Gap check.** The code builds $(I - J^{{+}}J)$ from the damped inverse, so a little pull leaks into the hand; later iterations remove it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_null = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_null])
    return (check_null,)


@app.cell(hide_code=True)
def _(check_null, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_null.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code()
    mo.md(rf"""
    ## 3. Many random starts, keep the best

    The damped step only looks downhill from where it starts (section 1).
    From a bad start it can get stuck against a joint limit. Then the hand never reaches the target.
    The cure costs only time: try many starts. Each start succeeds with some chance $p$.
    If the starts are independent, all $N$ fail together only with the chance $(1 - p)^N$.
    The task needs one ready posture, so `ready_posture` tries {_c["ready_tries"]} random starts.

    **Analogy.** You lost your keys. Each place you search has a small chance to hold them.
    Search enough places, and you are almost sure to find them.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _t = toy()
    _rng = np.random.default_rng(12)
    toy_final, toy_ok = pose_batch(_t["pose_target"], _rng.uniform(_t["lo"], _t["hi"], (400, 3)), _t["three"],
                                   _t["lo"], _t["hi"])
    p_toy = float(toy_ok.mean())
    _margin = np.min(np.minimum(toy_final - _t["lo"], _t["hi"] - toy_final), axis=1)
    best_toy = toy_final[np.argmax(np.where(toy_ok, _margin, -np.inf))]
    best_margin = float(np.max(np.where(toy_ok, _margin, -np.inf)))
    mo.md(rf"""
    The toy: the 3-link arm must put its hand on a point, with a given hand angle.
    Each joint has its own limits, as on a real arm.
    Of 400 random starts, {int(toy_ok.sum())} reach the pose: $p$ = {p_toy:.2f}.
    """)
    return best_margin, best_toy, p_toy, toy_final, toy_ok


@app.cell(hide_code=True)
def _(ObservablePlot, best_toy, mo, starts, toy_final, toy_ok):
    _p, _n = starts.values["p"], int(starts.values["n"])
    _ns = np.unique(np.round(np.geomspace(1, 400, 120)).astype(int))
    _curve = [{"n": int(n), "P": p_at_least_one(_p, n)} for n in _ns]
    chance_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44,
            x: { type: "log", domain: [1, 400], label: "number of starts N" },
            y: { domain: [0, 1], label: "chance of at least one success", grid: true },
            marks: [
                Plot.line(curve, { x: "n", y: "P", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot([now], { x: "n", y: "P", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"curve": _curve, "now": {"n": _n, "P": p_at_least_one(_p, _n)}},
        width=320,
        height=300,
    )
    _t = toy()
    _arms = []
    for _i in np.flatnonzero(toy_ok)[:40]:
        _arms += [{"x": float(x), "y": float(y), "id": f"s{_i}"} for x, y in joints(toy_final[_i], _t["three"])]
    _best = [{"x": float(x), "y": float(y)} for x, y in joints(best_toy, _t["three"])]
    sol_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginBottom: 36,
            x: { domain: [-0.4, 0.6], label: "x (m)" },
            y: { domain: [-0.3, 0.7], label: "y (m)" },
            marks: [
                Plot.line(arms, { x: "x", y: "y", z: "id", stroke: "#bbbbbb", strokeWidth: 1 }),
                Plot.line(best, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 3.5 }),
                Plot.dot(best, { x: "x", y: "y", fill: "#246bce", r: 3 }),
            ],
        })
        """,
        variables={"arms": _arms, "best": _best},
        width=320,
        height=300,
    )
    mo.vstack(
        [
            mo.hstack([chance_plot, sol_plot], justify="start", gap=1),
            mo.md(r"""
            Left: the chance that at least one start succeeds, against the number of starts, for your $p$.
            Right: the toy postures that reach the pose (gray). Blue: the one farthest from its joint limits.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule as a recipe, as `ready_posture` runs it:

    1. Draw a random start posture inside the joint limits.
    2. Run the solver from there.
    3. Keep the result if it reaches the target pose.
    4. Repeat for all starts.
    5. Of the good results, keep the one farthest from its joint limits.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    starts = mo.ui.anywidget(
        TangleLatex(
            latex=r"P = 1 - \big(1 - \note{pp}{\tangle{p}}\big)^{\note{nn}{\tangle{n}}}",
            parameters={
                "p": {"value": 0.30, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "n": {"value": 5, "min_value": 1, "max_value": 400, "step": 1, "digits": 0, "color": STATE},
            },
            notes={"pp": "chance that one start succeeds", "nn": "number of random starts"},
            theme="light",
        )
    )
    return (starts,)


@app.cell(hide_code=True)
def _(mo, p_toy, starts):
    _p, _n = starts.values["p"], int(starts.values["n"])
    mo.vstack(
        [
            starts,
            mo.md(
                rf"""
                With $p$ = {_p:.2f} and $N$ = {_n}, at least one start succeeds with the chance {p_at_least_one(_p, _n):.4f}.
                On average {_n * _p:.1f} starts succeed.
                With the toy's $p$ = {p_toy:.2f}, {starts_needed(p_toy, 0.999)} starts give a chance of 0.999.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(best_margin, mo):
    _c, _m = code(), measured()
    _lo, _hi = _m["reach_band_m"]
    _g = _c["band_grid"]
    mo.md(rf"""
    How our code does it. `ready_posture` is in [`tidybot.py`](../../real2sim2real/robots/tidybot.py) (lines 376 to 398).
    It tries the grip 0.25 m, 0.20 m and 0.15 m above the table, tilted 30°, 45° and 60°.
    For each candidate it runs {_c["ready_tries"]} random starts of {_c["ready_iters"]} iterations.
    It keeps the solution with the largest margin to the joint limits, as the blue toy arm (margin {best_margin:.2f} rad).
    This ready posture is the rest pose of section 2.

    The robot stage then measures the reach band with the same solver (`reach_band` in
    [`robot_tidybot.py`](../../real2sim2real/plugins/robot_tidybot.py), lines 54 to 82).
    It tries radii from {_g[0]} m to {_g[1]} m in steps of {_g[2]} m.
    It checks each radius straight ahead and {_c["sector_deg"]:.0f}° to each side.
    The measured band is {_lo:.3f} m to {_hi:.3f} m. The outer edge keeps {_c["outer_trim_m"]} m inside the last radius that solves.
    The base, not the arm, sets the inner edge (lines 147 to 148).
    All {_m["episodes_recorded"]} recorded and all {_m["episodes_heldout"]} held-out episodes ended without a failure mode,
    so no plan was out of reach.

    **Do.** Predict first, then drag to check:

    1. Set $p$ to the toy's value and $N$ to 1. Then raise $N$ to 200. Predict the chance first.
    2. Set $p$ to 0.01. How many starts give a chance above one half?
    3. Double $N$. Does the chance of failure halve, or shrink faster?
    """)
    return


@app.cell(hide_code=True)
def _(mo, starts):
    _p, _n = starts.values["p"], int(starts.values["n"])
    _fail = (1 - _p) ** _n
    _fail_text = f"{_fail:.4f}" if _fail >= 1e-3 else f"{_fail:.1e}"
    mo.md(rf"""
    **Observe.** All {_n} starts fail with the chance {_fail_text}.
    Doubling $N$ squares this number, so the failure chance shrinks much faster than by half.

    **Gap check.** The formula needs independent starts; starts that share a trap fail together more often than $(1-p)^N$ says.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_starts = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_starts])
    return (check_starts,)


@app.cell(hide_code=True)
def _(check_starts, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_starts.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the damped step from its cost": mo.md(r"""
            Why set a slope to zero? The cost of T2 is a sum of squares, and it is smallest where its slope is zero.
            The slope by $\delta q$ is $2J^\top(J\,\delta q - e) + 2\lambda^2\,\delta q$. Set it to zero:

            $$\big(J^\top J + \lambda^2 I\big)\,\delta q = J^\top e.$$

            Why switch to the short form? $J$ has fewer rows than columns, so the smaller matrix is cheaper to invert.
            The identity $\big(J^\top J + \lambda^2 I\big)^{-1}J^\top = J^\top\big(J J^\top + \lambda^2 I\big)^{-1}$ gives the code's form.
            The test `test_damped_step_minimizes_the_penalized_cost` checks both forms and the minimum.
            """),
            r"Derivation: one step is at most $\lvert e \rvert / (2\lambda)$": mo.md(r"""
            Why look at singular values? They split $J$ into independent directions.
            Along a direction with singular value $\sigma$, the damped step multiplies the error by $\sigma/(\sigma^2 + \lambda^2)$.
            Why is this at most $1/(2\lambda)$? Because $\sigma^2 + \lambda^2 \ge 2\sigma\lambda$, since $(\sigma - \lambda)^2 \ge 0$.
            The peak sits at $\sigma = \lambda$. The plain step multiplies by $1/\sigma$, without any bound.
            The test `test_damped_step_is_bounded_by_one_over_two_lambda` checks the bound on random and nearly singular $J$.
            """),
            "Derivation: the pull leaves the hand still": mo.md(r"""
            Why multiply by $(I - J^{+}J)$? The pseudo-inverse satisfies $J\,J^{+}J = J$.
            So $J\,(I - J^{+}J) = J - J = 0$: whatever comes out of the bracket lies in the null space (T3).
            The test `test_null_space_moves_nothing` checks this, and that a small move along it shifts the hand only to second order.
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

            **Teach back.** A friend asks why the solver does not solve $J\,\delta q = e$ exactly.
            Explain what goes wrong near full stretch, and what $\lambda$ changes. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Near full stretch one singular value of $J$ goes to zero. The exact step divides by it and becomes huge.
            The damped step pays $\lambda^2$ for each unit of step size squared.
            So no direction gets more than $1/(2\lambda)$ radians per metre of error, and the arm stays calm.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the second derivation.
            Then read [Arm kinematics](../robotics/02_arm_kinematics.py), section 3.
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
