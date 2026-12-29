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
    """Constants of the G1 walking code (paths below real2sim2real/).

    height: robots/g1_loco/layout.py line 26 (BASE_HEIGHT, pelvis height of the default pose).
    gravity: robots/g1_loco/env.py line 35. ctrl_dt, sim_dt: layout.py lines 35 and 36 (10 physics steps per action).
    fall_height, fall_torso_up: robots/g1_loco/player.py lines 29 and 30.
    episodes, seconds, payload_kg: robots/g1_loco/evaluate.py lines 222 to 224. z: evaluate.py line 73 (_wilson).
    layout_gate: robots/g1_loco/export.py line 151.
    """
    return {"height": 0.755, "gravity": 9.81, "ctrl_dt": 0.02, "sim_dt": 0.002, "fall_height": 0.4,
            "fall_torso_up": 0.3, "episodes": 100, "seconds": 20.0, "payload_kg": 0.3, "z": 1.96,
            "layout_gate": 1e-3}


@app.function
def measured():
    """Measured numbers.

    obs_layout: real2sim2real/results/g1_loco.json, runs[3].policy_meta.check_obs_layout_max_abs (selected walker).
    eval: the same file, runs[3].eval.conditions: falls, episodes, fall_rate_ci95 and segment_err_xy_l2_mean
    of no_payload and payload_0.3kg_one_hand (Slurm job 26304643).
    solvers: real2sim2real/results/g1_expert_tabletop_r2s.json, walking_check.train_solver and
    walking_check.composed_solver: solver settings, falls, fall_rate_ci95, segment_err_xy_l2_mean.
    """
    return {
        "obs_layout": 5.960464477539063e-08,
        "eval": {"no load": {"falls": 0, "walks": 100, "ci": (0.0, 0.037), "seg_err": 0.0557},
                 "0.3 kg in one hand": {"falls": 0, "walks": 100, "ci": (0.0, 0.037), "seg_err": 0.056}},
        "solvers": {"training solver": {"cone": "pyramidal", "impratio": 1.0, "iterations": 3, "falls": 0,
                                        "ci": (0.0, 0.037), "seg_err": 0.0557},
                    "robot-stage solver": {"cone": "elliptic", "impratio": 10.0, "iterations": 30, "falls": 0,
                                           "ci": (0.0, 0.037), "seg_err": 0.0543}},
    }


@app.function
def omega2():
    """g / h of the stick model: gravity over the pelvis height (1/s^2)."""
    c = code_constants()
    return c["gravity"] / c["height"]


@app.function
def loop_rates(kp, kd):
    """The two growth rates lambda of delta'' = (g/h) delta - kp delta - kd delta'.

    Put delta = e^(lambda t) in: lambda^2 + kd lambda + (kp - g/h) = 0.
    """
    return np.roots([1.0, float(kd), float(kp) - omega2()]).astype(complex)


@app.function
def gap_curve(d0, kp, kd, t):
    """delta(t) for delta(0) = d0, delta'(0) = 0, in closed form.

    The loop is x' = A x with x = (delta, delta'), A = [[0, 1], [g/h - kp, -kd]]. For a 2 x 2 matrix,
    e^(A t) = e^(tr t / 2) (cosh(mu t) I + sinh(mu t) / mu (A - tr / 2 I)), mu^2 = tr^2 / 4 - det.
    sinh(mu t) / mu becomes t when mu is 0.
    """
    t = np.asarray(t, dtype=float)
    tr, det = -float(kd), -(omega2() - float(kp))
    mu = np.sqrt(complex(tr * tr / 4.0 - det))
    ch = np.cosh(mu * t)
    sh = t if abs(mu) < 1e-12 else np.sinh(mu * t) / mu
    # First row of e^(A t) times (d0, 0): cosh(mu t) + sinh(mu t) / mu * (0 - tr / 2).
    return np.real(np.exp(tr * t / 2.0) * (ch - sh * tr / 2.0)) * float(d0)


@app.function
def rk4_gap(d0, kp, kd, t_end, dt=1e-4):
    """delta(t) by fourth-order Runge-Kutta steps of size dt: an independent route for the tests."""
    w2 = omega2()

    def f(x):
        return np.array([x[1], (w2 - kp) * x[0] - kd * x[1]])

    x = np.array([float(d0), 0.0])
    out = [x[0]]
    for _ in range(int(round(t_end / dt))):
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(x[0])
    return np.array(out)


@app.function
def rot_x(a):
    """Rotation by a (rad) about the x axis (front)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


@app.function
def rot_y(a):
    """Rotation by a (rad) about the y axis (left)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@app.function
def rot_z(a):
    """Rotation by a (rad) about the z axis (up)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@app.function
def body_rotation(roll_deg, pitch_deg, yaw_deg):
    """R = Rz(yaw) Ry(pitch) Rx(roll). Its columns are the body axes in world coordinates, like MuJoCo's xmat."""
    return rot_z(math.radians(yaw_deg)) @ rot_y(math.radians(pitch_deg)) @ rot_x(math.radians(roll_deg))


@app.function
def down_in_body(r):
    """World down (0, 0, -1) in body coordinates: R^T (0, 0, -1), as player.py and env.py compute it."""
    return r.T @ np.array([0.0, 0.0, -1.0])


@app.function
def down_wrong(r):
    """The frame mix-up: R (0, 0, -1) in place of R^T (0, 0, -1)."""
    return r @ np.array([0.0, 0.0, -1.0])


@app.function
def read_lean(g):
    """The lean that a down vector g in body coordinates shows: (roll, pitch) in degrees."""
    roll = math.degrees(math.atan2(-g[1], -g[2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, g[0]))))
    return roll, pitch


@app.function
def at_most_k(k, n, p):
    """Chance of k or fewer falls in n independent walks, each falling with chance p."""
    p = np.asarray(p, dtype=float)
    return sum(math.comb(int(n), j) * p ** j * (1.0 - p) ** (int(n) - j) for j in range(int(k) + 1))


@app.function
def upper_bound(k, n, level=0.05):
    """The largest fall chance p that k or fewer falls in n walks do not rule out at `level` (bisection)."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(at_most_k(k, n, mid)) > level:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@app.function
def wilson(k, n, z=1.96):
    """The Wilson interval of k falls in n walks, as robots/g1_loco/evaluate.py _wilson (without its rounding)."""
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return c - h, c + h


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is sim2sim, in our G1 walker?",
         "A test of the policy in a second simulator: trained in MJX on a GPU (float32), tested in CPU MuJoCo (float64)."),
        ("Why do tiny float32 and float64 differences not pile up in the walker?",
         "In a stable closed loop every difference shrinks like $e^{\\lambda  t}$, with a negative real part of lambda."),
        ("When is the loop delta'' = (g/h) delta - kp delta - kd delta' stable?",
         "When kp > g/h and kd > 0: then both roots of $\\lambda^{2}$ + kd lambda + kp - g/h = 0 have negative real parts."),
        ("How does the walker get down in its pelvis frame?",
         "$g_{b}$ = $R^{\\top}$ (0, 0, -1), with R the rotation matrix of the pelvis sensor: its columns are the pelvis axes."),
        ("Why does a test that only turns the robot about the vertical miss an R versus $R^{\\top}$ mix-up?",
         "For a pure turn about z, R (0, 0, -1) and $R^{\\top}$ (0, 0, -1) are both (0, 0, -1)."),
        ("0 falls in n walks: what is the 95 % upper bound of the fall chance?",
         "1 - $0.05^{1/n}$, close to 3/n (rule of three). The Wilson upper end of the code is $z^{2}$ / (n + $z^{2}$)."),
        ("What did the test walks of the selected walker show in CPU MuJoCo?",
         "0 falls in 100 walks of 20 s without load and 0 in 100 with 0.3 kg in one hand. Wilson upper end 0.037."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "One model, two engines",
         "Training and the CPU test build the G1 from one function, `model.build_model()`. "
         "In our runs MJX steps it in float32, CPU MuJoCo in float64."),
        ("T2", "Differences obey the same law",
         "For a linear system $\\dot x = A x$, the difference $\\delta$ of two runs obeys the same law: "
         "$\\dot\\delta = A \\delta$."),
        ("T3", "R transposed turns world into body",
         "The columns of a rotation matrix $R$ are the body axes in world coordinates. "
         "So $R^\\top v$ gives a world vector $v$ in body coordinates."),
        ("T4", "Independent chances multiply",
         "If each walk falls with chance $p$, independent of the others, then 0 falls in $n$ walks "
         "have the chance $(1 - p)^n$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "A stable loop forgets differences", ["T1", "T2"]),
        ("O", "The same 89 numbers", ["T1", "T3"]),
        ("W", "A bound from 100 walks", ["T4"]),
        ("G", "Trust the walker in CPU MuJoCo", ["S", "O", "W"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A fair coin shows heads with chance 1/2. What is the chance of 3 heads in 3 throws?",
         "1/8", ["3/2", "1/2", "1/6"],
         "Independent chances multiply: (1/2)${}^{3}$ = 1/8. The answer 3/2 adds them and gives more than 1. "
         "If this was new, read [Success-rate intervals](../learning/04_success_rate_intervals.py), section 1."),
        ("footing", "A robot turns 90 degrees to its left. A door was straight ahead. Where is the door now, "
         "seen from the robot?",
         "On its right", ["Still straight ahead", "On its left", "Behind it"],
         "The robot turned left, so the world turned right as the robot sees it. The answer 'on its left' "
         "turns the door with the robot. "
         "If frames are new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "You balance a broom upright on your palm and keep the hand still. A tiny lean appears. "
         "What happens?",
         "The lean grows until it falls", ["The lean stays as it is", "The lean shrinks to zero",
                                           "The broom swings to and fro"],
         "Gravity pulls the top further the more it leans. A hanging pendulum swings; a standing one tips over. "
         "If this was new, read [Pendulum dynamics](../robotics/17_pendulum_dynamics.py), section 1."),
        (1, "Without control, a gap of 1e-6 rad grows like cosh(3.6 t). About how large is it after 1 s?",
         "About 2e-5 rad", ["About 4e-6 rad", "About 1e-6 rad", "About 1e-3 rad"],
         "cosh(3.6) is about 18, so the gap becomes about 1.8e-5 rad. The answer 4e-6 grows the gap in a straight line, "
         "but a falling stick speeds up."),
        (1, "A stable loop. You make the starting gap 10 times larger. What is the gap after 1 s?",
         "10 times larger too", ["The same as before", "100 times larger", "Exactly zero"],
         "The law is linear (T2): twice the start gives twice the gap at every time. A stable loop shrinks the gap, "
         "but it never reaches exactly zero."),
        (2, "The robot only turns about the vertical axis. What does the wrong formula R (0, 0, -1) give?",
         "The same vector as the right one", ["A vector that points up", "A vector turned by the yaw angle",
                                              "A vector of length 2"],
         "Down lies on the turning axis, so a turn about the vertical leaves it alone, with R or with its transpose. "
         "That is why a turn-only test misses the bug."),
        (2, "The robot leans 10 degrees to one side. With R in place of its transpose, what lean does the walker read?",
         "10 degrees to the other side", ["10 degrees to the same side", "No lean at all", "20 degrees to the same side"],
         "R and its transpose turn in opposite directions. The wrong formula mirrors the lean, "
         "so the walker would push the wrong way."),
        (3, "0 falls in 100 walks. What does the Wilson interval of the code say?",
         "The fall chance is below 0.037, at 95 %",
         ["The fall chance is exactly 0", "The fall chance is below 0.0037, at 95 %", "The fall chance is exactly 0.037"],
         "0 falls rule out large fall chances, not small ones. The Wilson upper end is $z^{2}$ / (n + $z^{2}$) = 0.037."),
        (3, "With 0 falls, how many walks bring the rule-of-three bound down to 1 %?",
         "300", ["100", "30", "3,000"],
         "3/n = 0.01 gives n = 300. The answer 100 forgets the 3 in the rule."),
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
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 110 1210 278" width="100%" style="max-width:1210px;height:auto" role="img" aria-labelledby="r2s59-sim2sim-title r2s59-sim2sim-desc">
<title id="r2s59-sim2sim-title">Sim2sim: a second simulator</title>
<desc id="r2s59-sim2sim-desc">The policy trains in MJX on a GPU, goes out as an ONNX file and walks in CPU MuJoCo. One hundred test walks of 20 s, with and without a hand load, give the score.</desc>
<defs><marker id="r2s59-sim2sim-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect y="110" width="100%" height="100%" fill="#ffffff"/>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s59-sim2sim-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s59-sim2sim-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s59-sim2sim-head)"/>
<line x1="905.0" y1="210.0" x2="1031.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s59-sim2sim-head)"/>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g stroke="#fff" stroke-width="3" stroke-linecap="round"><line x1="16" y1="26" x2="50" y2="16"/><line x1="16" y1="26" x2="50" y2="38"/><line x1="16" y1="26" x2="50" y2="62"/><line x1="16" y1="26" x2="50" y2="84"/><line x1="16" y1="50" x2="50" y2="16"/><line x1="16" y1="50" x2="50" y2="38"/><line x1="16" y1="50" x2="50" y2="62"/><line x1="16" y1="50" x2="50" y2="84"/><line x1="16" y1="74" x2="50" y2="16"/><line x1="16" y1="74" x2="50" y2="38"/><line x1="16" y1="74" x2="50" y2="62"/><line x1="16" y1="74" x2="50" y2="84"/><line x1="50" y1="16" x2="84" y2="36"/><line x1="50" y1="16" x2="84" y2="64"/><line x1="50" y1="38" x2="84" y2="36"/><line x1="50" y1="38" x2="84" y2="64"/><line x1="50" y1="62" x2="84" y2="36"/><line x1="50" y1="62" x2="84" y2="64"/><line x1="50" y1="84" x2="84" y2="36"/><line x1="50" y1="84" x2="84" y2="64"/></g><g fill="#fff"><circle cx="16" cy="26" r="8"/><circle cx="16" cy="50" r="8"/><circle cx="16" cy="74" r="8"/><circle cx="50" cy="16" r="8"/><circle cx="50" cy="38" r="8"/><circle cx="50" cy="62" r="8"/><circle cx="50" cy="84" r="8"/><circle cx="84" cy="36" r="8"/><circle cx="84" cy="64" r="8"/></g></g>
<g transform="translate(161.0 230.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Train</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">MJX on a GPU</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 8 H50 L64 22 V90 H14 Z M50 8 V22 H64"/><path d="M38 56 H90 M78 44 L90 56 L78 68" stroke-width="6"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">ONNX file</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">the same policy</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g stroke="none"><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(0 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(45 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(90 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(135 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(180 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(225 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(270 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(315 50 50)"/><circle cx="50" cy="50" r="28" fill="#fff"/><circle cx="50" cy="50" r="12" fill="#f2b200"/></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">CPU MuJoCo</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">a second engine</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M30 14 H70"/><path d="M36 14 L30 48 L38 80 H22"/><path d="M64 14 L74 44 L66 74 H82"/><circle cx="30" cy="48" r="5" fill="#fff"/><circle cx="74" cy="44" r="5" fill="#fff"/><path d="M10 92 H90" stroke-width="3.5" stroke-dasharray="7 6"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">100 walks</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">20 s, two loads</text>
<rect x="1035.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1051.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-linecap="round" stroke-linejoin="round"><path d="M14 10 V86 H92" stroke-width="5"/><path d="M22 22 C30 56 40 64 52 68 S76 74 88 75" stroke-width="5"/><path d="M22 78 C34 74 42 60 52 46 S72 26 88 24" stroke-width="4" stroke-dasharray="7 6"/></g></g>
<text x="1085" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Score</text>
<text x="1085" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">falls, error</text>
</svg>
"""
# flow figure: end


@app.function
def test_open_loop_grows_at_sqrt_g_over_h():
    # A straight-line fit of log(delta) on t in [1, 3] s of an RK4 run. log cosh(w t) has slope w minus less
    # than 2 w e^(-2 w), about 0.005; the tolerance of 0.5 % covers that, a wrong rate misses by far more.
    w = math.sqrt(omega2())
    d = rk4_gap(1e-6, 0.0, 0.0, 3.0, dt=1e-3)
    t = np.arange(len(d)) * 1e-3
    keep = t >= 1.0
    slope = np.polyfit(t[keep], np.log(d[keep]), 1)[0]
    assert abs(slope / w - 1.0) < 5e-3
    assert np.allclose(loop_rates(0.0, 0.0).real, sorted([w, -w], reverse=True)) or \
        np.allclose(sorted(loop_rates(0.0, 0.0).real), [-w, w])


@app.function
def test_closed_form_matches_rk4():
    # RK4 with dt = 1e-4 s has an error near dt^4 per unit time: far below the tolerance of 1e-6 (relative to d0).
    w2 = omega2()
    for kp, kd in [(0.0, 0.0), (40.0, 12.0), (20.0, 4.0), (60.0, 10.0), (w2 + 16.0, 8.0), (5.0, 3.0)]:
        ref = rk4_gap(1.0, kp, kd, 1.0)
        t = np.arange(len(ref)) * 1e-4
        assert np.max(np.abs(gap_curve(1.0, kp, kd, t) - ref)) < 1e-6 * max(1.0, float(np.max(np.abs(ref))))


@app.function
def test_stable_exactly_when_kp_above_g_over_h_and_kd_positive():
    w2 = omega2()
    for kp in np.linspace(0.0, 100.0, 41):
        for kd in np.linspace(0.0, 30.0, 31):
            if abs(kp - w2) < 1e-9 or kd == 0.0:
                continue
            stable = bool(np.max(loop_rates(kp, kd).real) < 0)
            assert stable == (kp > w2 and kd > 0)


@app.function
def test_down_in_the_body_frame():
    rng = np.random.default_rng(4)
    g = np.array([0.0, 0.0, -1.0])
    for roll, pitch, yaw in rng.uniform(-80.0, 80.0, size=(50, 3)):
        r = body_rotation(roll, pitch, yaw)
        inv = rot_x(math.radians(-roll)) @ rot_y(math.radians(-pitch)) @ rot_z(math.radians(-yaw))
        right = down_in_body(r)
        assert np.allclose(right, inv @ g) and np.allclose(right, np.linalg.solve(r, g))
        a, b = math.radians(roll), math.radians(pitch)
        assert np.allclose(right, [math.sin(b), -math.cos(b) * math.sin(a), -math.cos(b) * math.cos(a)])
        assert np.allclose(read_lean(right), (roll, pitch))
    for yaw in (-170.0, -30.0, 45.0, 90.0):
        r = body_rotation(0.0, 0.0, yaw)
        assert np.allclose(down_wrong(r), down_in_body(r))
    for lean in (-25.0, 10.0, 40.0):
        assert abs(read_lean(down_wrong(body_rotation(lean, 0.0, 0.0)))[0] + lean) < 1e-9
        assert abs(read_lean(down_wrong(body_rotation(0.0, lean, 0.0)))[1] + lean) < 1e-9


@app.function
def test_wilson_matches_the_results_file():
    c, m = code_constants(), measured()
    lo, hi = wilson(0, 100, c["z"])
    assert (round(lo, 4), round(hi, 4)) == m["eval"]["no load"]["ci"] == m["solvers"]["robot-stage solver"]["ci"]
    for n in (10, 50, 100, 1000):
        assert abs(wilson(0, n, c["z"])[1] - c["z"] ** 2 / (n + c["z"] ** 2)) < 1e-15


@app.function
def test_exact_bound_and_rule_of_three():
    for n in (10, 100, 1000):
        assert abs(upper_bound(0, n) - (1.0 - 0.05 ** (1.0 / n))) < 1e-12
    assert abs(100_000 * upper_bound(0, 100_000) + math.log(0.05)) < 1e-3
    # Monte Carlo at the bound: 0 falls in 100 walks must come out with chance 0.05. 200,000 seeded runs give a
    # standard error of 0.00049; a tolerance of 0.003 is 6 standard errors (false failure below 1e-8).
    rng = np.random.default_rng(8)
    share = float(np.mean(rng.binomial(100, upper_bound(0, 100), size=200_000) == 0))
    assert abs(share - 0.05) < 0.003
    # A second route for k > 0: brute force over a grid of p.
    grid = np.linspace(0.0, 0.2, 200_001)
    cdf = at_most_k(2, 100, grid)
    assert abs(grid[np.argmax(cdf <= 0.05)] - upper_bound(2, 100)) < 2e-6


@app.function
def test_measured_layout_gap_is_one_float32_step():
    m, c = measured(), code_constants()
    assert m["obs_layout"] == 2.0 ** -24 == float(np.spacing(np.float32(0.5)))
    assert m["obs_layout"] < c["layout_gate"]


@app.function
def test_quiz_answers():
    assert 0.5 ** 3 == 1 / 8
    door = rot_z(math.radians(90.0)).T @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(door, [0.0, -1.0, 0.0])          # -y: the right side of the robot
    assert float(gap_curve(1e-6, 0.0, 0.0, 3.0)) > 100 * 1e-6
    after = float(gap_curve(1e-6, 0.0, 0.0, 1.0))
    assert abs(math.sqrt(omega2()) - 3.6) < 0.01 and 1.5e-5 < after < 2.5e-5
    assert abs(float(gap_curve(10.0, 40.0, 12.0, 1.0)) - 10.0 * float(gap_curve(1.0, 40.0, 12.0, 1.0))) < 1e-12
    r = body_rotation(0.0, 0.0, 70.0)
    assert np.allclose(down_wrong(r), down_in_body(r))
    assert abs(read_lean(down_wrong(body_rotation(10.0, 0.0, 0.0)))[0] + 10.0) < 1e-9
    assert round(wilson(0, 100)[1], 4) == 0.037
    assert abs(3.0 / 300 - 0.01) < 1e-15 and 0.5 ** 10 == 1 / 1024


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
    assert flows.svg("59_sim2sim") == flow_svg()


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # One color for each role, the same in every chapter (AUTHORING.md).
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    return DATA, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            # Sim2sim: the walker meets a second simulator

            **Analogy.** You practise football on grass. The match is in a sports hall with a smooth floor.
            The ball rolls a little differently there. A good player adjusts with every step and still plays well.

            The G1 walker learned in MJX, the GPU version of MuJoCo, with the Warp back end. MJX computes in float32.
            In the robot stage the walker runs in CPU MuJoCo, which computes in float64.
            The robot model comes from the same function. The engine differs.
            Does the walker still walk? **Sim2sim** means: test a policy in a second simulator before you trust it.
            This notebook asks three questions. Why do small differences not pile up?
            Does the walker read the same 89 numbers? How many test walks are enough?
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. Orange is where the work starts: training on the graphics card.
            The yellow tiles run on a normal CPU. Green is the score of the test.

            | Where this idea lives in the repository | File |
            |---|---|
            | One model for training and test | [`real2sim2real/robots/g1_loco/model.py`](../../real2sim2real/robots/g1_loco/model.py) |
            | The CPU player and its 89 numbers | [`real2sim2real/robots/g1_loco/player.py`](../../real2sim2real/robots/g1_loco/player.py) |
            | The training task and its 89 numbers | [`real2sim2real/robots/g1_loco/env.py`](../../real2sim2real/robots/g1_loco/env.py) |
            | The test walks and the Wilson interval | [`real2sim2real/robots/g1_loco/evaluate.py`](../../real2sim2real/robots/g1_loco/evaluate.py) |
            | The walks under the solver of the robot stage | [`real2sim2real/experiments/g1_manip.py`](../../real2sim2real/experiments/g1_manip.py) |
            | Measured walks | [`real2sim2real/results/g1_loco.json`](../../real2sim2real/results/g1_loco.json) |
            | Measured walks, robot-stage solver | [`real2sim2real/results/g1_expert_tabletop_r2s.json`](../../real2sim2real/results/g1_expert_tabletop_r2s.json) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [Many worlds and a small file](58_many_worlds_onnx.py) | how training makes and checks the ONNX file |
            | [Walking with surprises](57_walking_with_surprises.py) | arm motion, hand load and pushes in training |
            | [G1 walking](11_g1_walking.py) | the observation, the gait clock, the segment error |
            | [Evaluation](13_evaluation.py) | the Wilson interval of the benchmark |
            | [Success-rate intervals](../learning/04_success_rate_intervals.py) | Wilson and its cousins in depth |
            | [LQR](../robotics/15_lqr.py) | stable feedback loops in depth |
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
    _c = code_constants()
    mo.md(rf"""
    ## 1. Why small differences do not pile up

    The two engines never agree to the last digit. float32 and float64 round differently at every 2 ms step (T1).
    So two runs of the walker drift apart a little at every step. Will that drift grow into a fall?
    The motion decides, not the engine. Look at the simplest balance problem: a stick that stands on a hand.
    We call it an **inverted pendulum**. Its lean $\delta$ obeys $\ddot\delta = (g/h)\,\delta$.
    The more it leans, the faster it falls. Here $h$ = {_c["height"]} m, the pelvis height of the G1.
    The difference between two runs obeys the same law (T2).
    Without help, a gap grows like $e^{{t\sqrt{{g/h}}}}$.
    A **controller** pushes back with $-k_p\,\delta - k_d\,\dot\delta$. With enough push, every gap shrinks.

    **Analogy.** Balance a broom on your palm. Hold the hand still, and a tiny lean grows until the broom falls.
    Move your hand under the lean, and the lean shrinks again.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, loop_widget, mo):
    _v, _v0 = loop_widget.values, loop_widget.committed_values
    _t = np.linspace(0.0, 2.0, 201)
    _d0 = _v["d0"] * 1e-6
    _floor = 1e-12

    def _rows(d, name):
        return [{"t": float(a), "g": float(max(abs(b), _floor)), "run": name} for a, b in zip(_t, d)]

    _rows_all = (_rows(gap_curve(_d0, 0.0, 0.0, _t), "no control")
                 + _rows(gap_curve(_d0, _v["kp"], _v["kd"], _t), "with control"))
    _before = _rows(gap_curve(_v0["d0"] * 1e-6, _v0["kp"], _v0["kd"], _t), "before")
    loop_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 60,
            x: { label: "time (s)" },
            y: { type: "log", domain: [1e-12, 1], label: "gap between two runs (rad)", tickFormat: ".0e" },
            color: { legend: true, domain: ["no control", "with control"], range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.line(before, { x: "t", y: "g", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "g", z: "run", stroke: "run", strokeWidth: 2 }),
                Plot.ruleX([1], { stroke: "#444444", strokeOpacity: 0.4 }),
            ],
        })
        """,
        variables={"rows": _rows_all, "before": _before},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            loop_plot,
            mo.md("The gap between two runs that start a little apart, on a log scale. Orange: no control. "
                  "Blue: with your controller. Dashed gray: your controller before the last drag. "
                  "A dip to the floor means the gap crosses zero."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    The rule in steps:

    1. Write the lean law: $\ddot\delta = (g/h)\,\delta$, with $g/h$ = {omega2():.2f} per second squared.
    2. Add the push of the controller: $-k_p\,\delta - k_d\,\dot\delta$.
    3. Find the two growth rates $\lambda$ of the loop: $\lambda^2 + k_d\,\lambda + (k_p - g/h) = 0$.
    4. If both have a negative real part, every gap shrinks like $e^{{\lambda t}}$.
    5. Then a new small gap at each step fades as well. The gaps stay small.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    loop_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\delta(0) &= \note{d}{\tangle{d0}}\ \mu\text{rad} \\[10pt]"
                r"\ddot\delta &= \tfrac{g}{h}\,\delta - k_p\,\delta - k_d\,\dot\delta \\[10pt]"
                r"k_p &= \note{kp}{\tangle{kp}},\quad k_d = \note{kd}{\tangle{kd}}"
                r"\end{aligned}"
            ),
            parameters={
                "d0": {"value": 1.0, "min_value": 0.1, "max_value": 10.0, "step": 0.1, "digits": 1,
                       "color": UNCERTAINTY},
                "kp": {"value": 40.0, "min_value": 0.0, "max_value": 100.0, "step": 1.0, "digits": 0, "color": WEIGHT},
                "kd": {"value": 12.0, "min_value": 0.0, "max_value": 30.0, "step": 0.5, "digits": 1, "color": WEIGHT},
            },
            notes={"d": "gap at the start", "kp": "push back per unit of lean",
                   "kd": "brake per unit of lean speed"},
            theme="light",
        )
    )
    return (loop_widget,)


@app.cell(hide_code=True)
def _(loop_widget, mo):
    _v = loop_widget.values
    _d0 = _v["d0"] * 1e-6
    _open = float(gap_curve(_d0, 0.0, 0.0, 1.0))
    _closed = float(gap_curve(_d0, _v["kp"], _v["kd"], 1.0))
    _rates = loop_rates(_v["kp"], _v["kd"])
    _fmt = ", ".join(f"{z.real:.2f}" + (f" {'+' if z.imag >= 0 else '-'} {abs(z.imag):.2f}i" if abs(z.imag) > 1e-9 else "")
                     for z in _rates)
    _stable = bool(np.max(_rates.real) < 0)
    mo.vstack(
        [
            loop_widget,
            mo.md(
                rf"""
                After 1 s without control the gap is {_open:.3g} rad: {_open / _d0:.1f} times the start.
                With your controller it is {abs(_closed):.3g} rad: {abs(_closed) / _d0:.3g} times the start.
                The growth rates are $\lambda$ = {_fmt} per second:
                {"both real parts are negative, so the loop is stable" if _stable else "one real part is not negative, so the gap grows"}.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _ev = _m["eval"]
    mo.md(rf"""
    Our code: [`model.py`](../../real2sim2real/robots/g1_loco/model.py) builds the robot for both engines (lines 150 to 155).
    Its docstring says that the training task and the CPU player load the same model.
    Lines 77 to 80 fix the physics step for both: Euler, {_c["sim_dt"] * 1000:.0f} ms, 3 solver iterations.
    [`env.py`](../../real2sim2real/robots/g1_loco/env.py), line 88, hands the model to MJX; our runs chose Warp.
    [`player.py`](../../real2sim2real/robots/g1_loco/player.py), lines 132 to 135, runs
    {int(round(_c["ctrl_dt"] / _c["sim_dt"]))} CPU steps of MuJoCo per action.
    The walking policy plays the role of the controller. Each {_c["ctrl_dt"] * 1000:.0f} ms it reads the lean and the spin and pushes back.
    The test walks show the result ([`results/g1_loco.json`](../../real2sim2real/results/g1_loco.json)).
    Without load the walker fell {_ev["no load"]["falls"]} times in {_ev["no load"]["walks"]} walks of {_c["seconds"]:.0f} s.
    With {_c["payload_kg"]} kg in one hand it fell {_ev["0.3 kg in one hand"]["falls"]} times in {_ev["0.3 kg in one hand"]["walks"]} walks.

    **Do.** Predict first, then drag to check:

    1. Set $k_p$ below $g/h$ = {omega2():.2f}. What does the blue curve do?
    2. Raise $k_d$ from 12 to 25. Does the gap after 1 s get smaller or larger?
    3. Make the starting gap 10 times larger. What happens to the gap after 1 s?
    """)
    return


@app.cell(hide_code=True)
def _(loop_widget, mo):
    _v = loop_widget.values
    _slow = float(np.max(loop_rates(_v["kp"], _v["kd"]).real))
    mo.md(rf"""
    **Observe.** Without control the growth of the gap tends to a factor $e^{{\sqrt{{g/h}}}}$ = {math.exp(math.sqrt(omega2())):.1f} per second,
    whatever its start. With your controller the slower rate is {_slow:.2f} per second.
    So in the long run the gap changes by a factor of {math.exp(_slow):.3g} per second. A larger brake does not always help:
    too much $k_d$ makes one rate slow, and the gap fades late. The gap after 1 s scales with the starting gap.

    **Gap check.** The walker is no single stick. Feet hit the floor, and the stick model has no contacts.
    Only the test walks of section 3 measure the whole loop.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_loop = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_loop])
    return (check_loop,)


@app.cell(hide_code=True)
def _(check_loop, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_loop.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Do both engines hand the walker the same 89 numbers?

    The walker sees the world through 89 numbers. If the CPU player builds one of them differently,
    the walker acts on a wrong picture. The most delicate number is the direction of down.
    The walker reads it in the **pelvis frame**. That is three directions fixed to the pelvis, like front, left and up for you.
    MuJoCo stores the turn of the pelvis as a rotation matrix $R$. Its columns are the pelvis axes in the world (T3).
    So down, seen from the pelvis, is $g_b = R^\top (0, 0, -1)$.
    A frame mix-up writes $R$ in place of $R^\top$.
    For a turn about the vertical axis both give the same answer. A test that only turns the robot misses the bug.

    **Analogy.** You lean to the left. Your inner ear says: down is towards my left side.
    A mirror picture would say: down is towards my right side. If you trusted the mirror, you would lean further and fall.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, frame_widget, mo):
    _v = frame_widget.values
    _r = body_rotation(_v["roll"], _v["pitch"], _v["yaw"])
    _right, _wrong = down_in_body(_r), down_wrong(_r)
    _axes = ["x (front)", "y (left)", "z (up)"]
    _rows_right = [{"axis": a, "value": float(b), "which": "right: R transposed"} for a, b in zip(_axes, _right)]
    _rows_wrong = [{"axis": a, "value": float(b), "which": "wrong: R"} for a, b in zip(_axes, _wrong)]
    frame_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: axes, label: "part of down, in the pelvis frame" },
            y: { domain: [-1.05, 1.05], grid: true, label: "value" },
            color: { legend: true, domain: ["right: R transposed", "wrong: R"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.ruleY([0]),
                Plot.dot(right, { x: "axis", y: "value", fill: "which", r: 7, dx: -10 }),
                Plot.dot(wrong, { x: "axis", y: "value", fill: "which", r: 7, dx: 10 }),
            ],
        })
        """,
        variables={"right": _rows_right, "wrong": _rows_wrong, "axes": _axes},
        width=520,
        height=280,
    )
    mo.vstack(
        [
            frame_plot,
            mo.md("The three parts of down as the walker reads it. Blue: with $R^\\top$, as the code does. "
                  "Orange: with the mix-up $R$."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, as the player builds the 89 numbers:

    1. Take the rotation matrix $R$ of the pelvis sensor from the physics state.
    2. Turn world down into the pelvis frame: $g_b = R^\top (0, 0, -1)$.
    3. Read the lean from $g_b$. Its y and z parts give the side lean, its x part the forward lean.
    4. Pack $g_b$ with the 86 other numbers, in the fixed order of `OBS_FIELDS`.
    5. Compare with the training task on the same state. The largest difference must stay below the gate.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    frame_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\varphi &= \note{r}{\tangle{roll}}^\circ,\quad \theta = \note{p}{\tangle{pitch}}^\circ \\[10pt]"
                r"g_b &= R^\top (0, 0, -1),\quad R = R_z(\psi)\,R_y(\theta)\,R_x(\varphi) \\[10pt]"
                r"\psi &= \note{y}{\tangle{yaw}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "roll": {"value": 10.0, "min_value": -60.0, "max_value": 60.0, "step": 1.0, "digits": 0, "color": STATE},
                "pitch": {"value": 0.0, "min_value": -60.0, "max_value": 60.0, "step": 1.0, "digits": 0, "color": STATE},
                "yaw": {"value": 0.0, "min_value": -180.0, "max_value": 180.0, "step": 5.0, "digits": 0, "color": STATE},
            },
            notes={"r": "side lean (roll)", "p": "forward lean (pitch)", "y": "turn about the vertical (yaw)"},
            theme="light",
        )
    )
    return (frame_widget,)


@app.cell(hide_code=True)
def _(frame_widget, mo):
    _v = frame_widget.values
    _r = body_rotation(_v["roll"], _v["pitch"], _v["yaw"])
    _right, _wrong = down_in_body(_r), down_wrong(_r)
    _rr, _rp = read_lean(_right)
    _wr, _wp = read_lean(_wrong)
    _angle = math.degrees(math.acos(max(-1.0, min(1.0, float(_right @ _wrong)))))
    mo.vstack(
        [
            frame_widget,
            mo.md(
                rf"""
                Right: $g_b$ = ({_right[0]:+.3f}, {_right[1]:+.3f}, {_right[2]:+.3f}). The walker reads a side lean of
                {_rr:+.1f}° and a forward lean of {_rp:+.1f}°.
                Wrong: ({_wrong[0]:+.3f}, {_wrong[1]:+.3f}, {_wrong[2]:+.3f}), read as {_wr:+.1f}° and {_wp:+.1f}°.
                The two vectors are {_angle:.1f}° apart.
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
    Our code: `observation_from_data` in [`player.py`](../../real2sim2real/robots/g1_loco/player.py), line 48,
    computes down with `.T`, the transpose. `_get_obs` in [`env.py`](../../real2sim2real/robots/g1_loco/env.py),
    line 344, does the same in JAX. `obs_crosscheck` in [`export.py`](../../real2sim2real/robots/g1_loco/export.py),
    lines 104 to 125, gives 30 training states to both and compares all 89 numbers.
    The largest difference was {_m["obs_layout"]:.3g}, exactly $2^{{-24}}$
    ([`results/g1_loco.json`](../../real2sim2real/results/g1_loco.json)).
    That is one last-bit step of a float32 number between 0.5 and 1. The gate is {_c["layout_gate"]:g} (line 151).
    The player computes in float64 and stores the 89 numbers as float32
    ([`layout.py`](../../real2sim2real/robots/g1_loco/layout.py), line 103).

    **Do.** Predict first, then drag to check:

    1. Keep the side lean at 10° and the rest at 0. What does the wrong formula read?
    2. Set both leans to 0 and turn the yaw to 90°. Do right and wrong agree?
    3. Lean 10° to the side and 10° forward, then turn the yaw. Which reading changes?
    """)
    return


@app.cell(hide_code=True)
def _(frame_widget, mo):
    _v = frame_widget.values
    _r = body_rotation(_v["roll"], _v["pitch"], 0.0)
    _flat = read_lean(down_in_body(_r))
    mo.md(rf"""
    **Observe.** The right reading never depends on the yaw: with yaw 0 it reads the same {_flat[0]:+.1f}° and {_flat[1]:+.1f}°.
    A turn about the vertical does not move down. The wrong reading mirrors the lean, and with yaw it also wanders.
    A walker that trusts it pushes the wrong way.

    **Gap check.** This check feeds both programs the same physics state. It tests the 89 numbers,
    not the physics that makes the next state.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_frame = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_frame])
    return (check_frame,)


@app.cell(hide_code=True)
def _(check_frame, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_frame.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _ev = _m["eval"]
    mo.md(rf"""
    ## 3. How many test walks are enough?

    The test: {_c["episodes"]} walks of {_c["seconds"]:.0f} s each, with random commands and random arm motion.
    It runs twice: with no load, and with {_c["payload_kg"]} kg in one hand.
    The selected walker fell {_ev["no load"]["falls"]} times without load and {_ev["0.3 kg in one hand"]["falls"]} times with it.
    Does it never fall, then? Nobody can say that. A rare fall can hide in {_c["episodes"]} walks.
    Say each walk falls with chance $p$, independent of the others (T4).
    Then 0 falls in $n$ walks have the chance $(1 - p)^n$. For a large $p$ that chance is tiny.
    We **rule out** a $p$ when our result would have a chance below 5 % under it.
    The largest $p$ that is not ruled out is the **upper bound**.
    For 0 falls it is $1 - 0.05^{{1/n}}$, close to $3/n$. People call this the **rule of three**.

    **Analogy.** You flip a coin 10 times and never see heads. With a fair coin that happens once in
    {2 ** 10:,} tries. So you doubt that the coin is fair. A coin that rarely shows heads fits better.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, walks_widget):
    _v = walks_widget.values
    _n, _k = int(_v["n"]), int(_v["k"])
    _bound = upper_bound(_k, _n)
    _wil = wilson(_k, _n, code_constants()["z"])[1]
    _xmax = min(1.0, max(0.1, 2.2 * max(_bound, _wil)))
    _p = np.linspace(0.0, _xmax, 241)
    _rows = [{"p": float(a), "P": float(b)} for a, b in zip(_p, at_most_k(_k, _n, _p))]
    walks_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, xmax], label: "fall chance p of one walk" },
            y: { domain: [0, 1], grid: true, label: "chance of k or fewer falls" },
            marks: [
                Plot.ruleY([0.05], { stroke: "#6f5cbd", strokeDasharray: "6,4" }),
                Plot.text([{ p: xmax, P: 0.05, t: "5 %" }], { x: "p", y: "P", text: "t", dy: -8, textAnchor: "end", fill: "#6f5cbd" }),
                Plot.line(rows, { x: "p", y: "P", stroke: "#246bce", strokeWidth: 2 }),
                Plot.ruleX([bound], { stroke: "#246bce", strokeDasharray: "2,3" }),
                Plot.ruleX([wil], { stroke: "#147a68", strokeDasharray: "6,3" }),
                Plot.text([{ p: bound, P: 0.85, t: "upper bound" }], { x: "p", y: "P", text: "t", dx: left ? -6 : 6, textAnchor: left ? "end" : "start", fill: "#246bce" }),
                Plot.text([{ p: wil, P: 0.7, t: "Wilson upper end" }], { x: "p", y: "P", text: "t", dx: 6, textAnchor: "start", fill: "#147a68" }),
            ],
        })
        """,
        variables={"rows": _rows, "xmax": float(_xmax), "bound": float(_bound), "wil": float(_wil),
                   "left": bool(_bound > 0.2 * _xmax)},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            walks_plot,
            mo.md("Blue: the chance of your result for each fall chance $p$. Every $p$ where the curve lies below 5 % "
                  "is ruled out. Dotted blue: the upper bound. Dashed teal: the upper end of the Wilson interval."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Count the walks $n$ and the falls $k$.
    2. For each fall chance $p$, compute the chance of $k$ or fewer falls.
    3. Rule out each $p$ where that chance is below 5 %.
    4. The largest $p$ left is the upper bound. For $k = 0$ it is $1 - 0.05^{1/n}$, close to $3/n$.
    5. The code reports the Wilson interval at 95 %, a two-sided cousin of this bound.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    walks_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"n &= \note{n}{\tangle{n}}\ \text{walks},\quad k = \note{k}{\tangle{k}}\ \text{falls} \\[10pt]"
                r"P(\le k) &= \sum_{j=0}^{k} \binom{n}{j}\, p^j (1-p)^{n-j}"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 100, "min_value": 10, "max_value": 1000, "step": 10, "digits": 0, "color": DATA},
                "k": {"value": 0, "min_value": 0, "max_value": 10, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"n": "test walks", "k": "falls seen"},
            theme="light",
        )
    )
    return (walks_widget,)


@app.cell(hide_code=True)
def _(mo, walks_widget):
    _v = walks_widget.values
    _n, _k = int(_v["n"]), int(_v["k"])
    _lo, _hi = wilson(_k, _n, code_constants()["z"])
    _bound = upper_bound(_k, _n)
    mo.vstack(
        [
            walks_widget,
            mo.md(
                rf"""
                With {_k} falls in {_n:,} walks the upper bound is {_bound:.4f}.
                For 0 falls the rule of three gives $3/n$ = {3.0 / _n:.4f}.
                The Wilson interval of the code runs from {_lo:.4f} to {_hi:.4f}.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _ev, _so = _m["eval"], _m["solvers"]
    _tr, _rs = _so["training solver"], _so["robot-stage solver"]
    mo.md(rf"""
    Our code: [`evaluate.py`](../../real2sim2real/robots/g1_loco/evaluate.py) plays {_c["episodes"]} walks of
    {_c["seconds"]:.0f} s for each load (lines 222 to 224). A new command comes every 3 to 8 s,
    and the arms move to random targets (lines 42 to 70). A walk counts as a fall when the pelvis drops below
    {_c["fall_height"]} m. It also counts when the torso tips over
    ([`player.py`](../../real2sim2real/robots/g1_loco/player.py), lines 29 and 30).
    `_wilson` (lines 73 to 80) gives the interval with $z$ = {_c["z"]}.
    The **segment error** is the gap between the commanded speed and the mean speed over a stretch of walking.

    | Test (selected walker, 100 walks of 20 s) | Falls | Wilson 95 % | Segment error |
    |---|---|---|---|
    | No load | {_ev["no load"]["falls"]} | {_ev["no load"]["ci"][0]} to {_ev["no load"]["ci"][1]} | {_ev["no load"]["seg_err"]} m/s |
    | {_c["payload_kg"]} kg in one hand | {_ev["0.3 kg in one hand"]["falls"]} | {_ev["0.3 kg in one hand"]["ci"][0]} to {_ev["0.3 kg in one hand"]["ci"][1]} | {_ev["0.3 kg in one hand"]["seg_err"]} m/s |
    | Training solver: {_tr["cone"]} cone, {_tr["iterations"]} iterations | {_tr["falls"]} | {_tr["ci"][0]} to {_tr["ci"][1]} | {_tr["seg_err"]} m/s |
    | Robot-stage solver: {_rs["cone"]} cone, impratio {_rs["impratio"]:g}, {_rs["iterations"]} iterations | {_rs["falls"]} | {_rs["ci"][0]} to {_rs["ci"][1]} | {_rs["seg_err"]} m/s |

    The first two rows come from [`results/g1_loco.json`](../../real2sim2real/results/g1_loco.json).
    The robot stage solves contacts more carefully than training ([`robots/g1.py`](../../real2sim2real/robots/g1.py), line 63).
    So `walking_check` in [`experiments/g1_manip.py`](../../real2sim2real/experiments/g1_manip.py) walks again under both solvers.
    The last two rows come from [`results/g1_expert_tabletop_r2s.json`](../../real2sim2real/results/g1_expert_tabletop_r2s.json).

    **Do.** Predict first, then drag to check:

    1. With $n$ = 100 and $k$ = 0, is the bound nearer 0.03 or 0.3?
    2. Drag $n$ to 300. Where does the bound go?
    3. Set $k$ = 1. How far does one fall move the bound?
    """)
    return


@app.cell(hide_code=True)
def _(mo, walks_widget):
    _v = walks_widget.values
    _n = int(_v["n"])
    _b0 = upper_bound(0, _n)
    mo.md(rf"""
    **Observe.** With 0 falls, $n$ times the bound is {_n * _b0:.3f}: it nears 3 as $n$ grows.
    Ten times the walks give a bound about ten times smaller. One fall at $n$ = {_n:,} moves the bound from
    {_b0:.4f} to {upper_bound(1, _n):.4f}.

    **Gap check.** The test walks have no pushes and no sensor noise, unlike training.
    They measure the walker in CPU MuJoCo only; no real robot walked.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_walks = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_walks])
    return (check_walks,)


@app.cell(hide_code=True)
def _(check_walks, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_walks.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    _z2 = _c["z"] ** 2
    mo.accordion(
        {
            "Derivation: the growth rates of the loop": mo.md(rf"""
            Why try $e^{{\lambda t}}$? Its derivative is $\lambda$ times itself, so the law turns into plain algebra.
            Put $\delta = e^{{\lambda t}}$ into $\ddot\delta = (g/h)\,\delta - k_p\,\delta - k_d\,\dot\delta$:
            $\lambda^2 = g/h - k_p - k_d\,\lambda$, so $\lambda^2 + k_d\,\lambda + (k_p - g/h) = 0$.
            Without control the roots are $\pm\sqrt{{g/h}} = \pm${math.sqrt(omega2()):.3f} per second.
            The two roots multiply to $k_p - g/h$ and add to $-k_d$.
            Both real parts are negative exactly when $k_p > g/h$ and $k_d > 0$.
            `test_stable_exactly_when_kp_above_g_over_h_and_kd_positive` checks this on a grid.
            `test_closed_form_matches_rk4` checks the curve against a numerical run.
            """),
            "Derivation: the rule of three": mo.md(r"""
            Why 3? Set the chance of 0 falls to 5 %: $(1 - p)^n = 0.05$, so $p = 1 - 0.05^{1/n}$.
            For a small $p$, $(1 - p)^n$ is close to $e^{-np}$. Then $np = -\ln 0.05 = 2.996$, close to 3.
            `test_exact_bound_and_rule_of_three` checks the bound by bisection, by a grid and by 200,000 simulated tests.
            """),
            "Derivation: the Wilson upper end for 0 falls": mo.md(rf"""
            Why $z^2/(n + z^2)$? With $k = 0$ the Wilson centre and its half width are equal.
            Both are $\tfrac{{z^2}}{{2n}} / (1 + \tfrac{{z^2}}{{n}})$. Their sum is $z^2/(n + z^2)$.
            With $z$ = {_c["z"]} and $n$ = 100: {_z2:.4f} / {100 + _z2:.4f} = {_z2 / (100 + _z2):.4f}.
            The results file rounds it to {round(_z2 / (100 + _z2), 4)}.
            `test_wilson_matches_the_results_file` checks it.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _n = 50
    _c = code_constants()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A new walker shows 0 falls in {_n} test walks. A teammate says: it never falls.
            What can you say instead, with a number? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"""The fall chance of one walk is below {upper_bound(0, _n):.3f}, at 95 %: $1 - 0.05^{{1/{_n}}}$.
                The rule of three gives {3 / _n:.2f}. The Wilson upper end of the code is {wilson(0, _n, _c["z"])[1]:.3f}.
                A bound of 1 % needs about 300 walks without a fall."""
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and the derivation of the rule of three.
            Then read `_wilson` and `summarize` in `robots/g1_loco/evaluate.py`.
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
