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
    from scipy.optimize import brentq, linprog


@app.function
def default_solimp():
    """MuJoCo default solimp (d0, d_width, width, midpoint, power): doc/modeling.rst line 301."""
    return (0.9, 0.95, 0.001, 0.5, 2.0)


@app.function
def export_contact():
    """Contact settings of plugins/export.py: option line 104, collision class line 108."""
    return {"timestep": 0.002, "cone": "elliptic", "impratio": 10.0, "condim": 4, "timeconst": 0.004, "dampratio": 1.0}


@app.function
def impedance(r, solimp):
    """d(r) as in MuJoCo 3.1.1 getimpedance (src/engine/engine_core_constraint.c, lines 1342 to 1390), margin 0."""
    d0, dw, width, mid, power = solimp
    if d0 == dw or width <= 1e-15:
        return 0.5 * (d0 + dw)
    x = abs(r) / width
    if x >= 1.0:
        return dw
    if x <= 0.0:
        return d0
    if power == 1.0:
        y = x
    elif x <= mid:
        y = x**power / mid ** (power - 1.0)
    else:
        y = 1.0 - (1.0 - x) ** power / (1.0 - mid) ** (power - 1.0)
    return d0 + y * (dw - d0)


@app.function
def reference_gains(timeconst, dampratio, d_width, timestep=0.002):
    """b and K of solref in the (timeconst, dampratio) format; the stiffness of the docs is k = d(r) K.

    doc/modeling.rst lines 386 to 389; source lines 1429 to 1440. The time constant is clamped to
    2 x timestep (refsafe, source lines 1266 to 1268).
    """
    tc = max(timeconst, 2.0 * timestep)
    return 2.0 / (d_width * tc), 1.0 / (d_width**2 * tc**2 * dampratio**2)


@app.function
def resting_sink(timeconst, dampratio, solimp, g=9.81):
    """Penetration p of one resting contact in the idealized case: d(p) k(p) p = (1 - d(p)) g.

    From a_c + d (b v + k r) = (1 - d) a_u (doc/modeling.rst line 274) with a_c = 0, v = 0, a_u = -g.
    """
    _, big_k = reference_gains(timeconst, dampratio, solimp[1])
    return brentq(lambda p: impedance(p, solimp) ** 2 * big_k * p - (1.0 - impedance(p, solimp)) * g, 0.0, 10.0)


@app.function
def sink_history(timeconst, dampratio, solimp, g=9.81, n=3000):
    """Penetration over time after first touch (p = 0, at rest) in the idealized 1D model. Returns (t, p)."""
    b, big_k = reference_gains(timeconst, dampratio, solimp[1])
    tc = max(timeconst, 0.004)
    dt = 12.0 * tc * max(dampratio, 1.0) / n
    p = v = 0.0
    ts, ps = [], []
    for i in range(n):
        d = impedance(p, solimp)
        v += dt * ((1.0 - d) * g - d * b * v - d * d * big_k * p)
        p += dt * v
        ts.append((i + 1) * dt)
        ps.append(p)
    return np.array(ts), np.array(ps)


@app.function
def pyramid_limit(mu, normal, phi_deg):
    """Largest friction force in the tangent direction phi for the condim 3 pyramid: mu N / (|cos| + |sin|)."""
    phi = math.radians(phi_deg)
    return mu * normal / (abs(math.cos(phi)) + abs(math.sin(phi)))


@app.function
def friction_impedance(d, impratio):
    """Impedance of a friction row: R_f = R / impratio (source lines 1466 to 1467) with R = (1 - d) / d A_hat."""
    return d * impratio / (d * impratio + 1.0 - d)


@app.function
def creep_speed(d, impratio, a_t, timeconst=0.004, d_width=0.95):
    """Steady slip speed of one idealized contact under a tangential pull a_t (m/s^2).

    A friction row has r = 0, so a_ref = -b v (source lines 1424 to 1427). The idealized row
    a_c = d_f a_ref + (1 - d_f) a_u (doc/computation/index.rst lines 1378 to 1382) is zero at a steady speed.
    """
    b, _ = reference_gains(timeconst, 1.0, d_width)
    d_f = friction_impedance(d, impratio)
    return (1.0 - d_f) * a_t / (d_f * b)


@app.function
def wilson_upper(k, n, z=1.96):
    """Upper end of the Wilson score interval for k successes in n trials."""
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + half) / (1 + z * z / n)


@app.function
def measured():
    """Measured numbers of the benchmark. Each comment names the results file and the key."""
    return {
        "walks": 100,                  # results/g1_expert_tabletop_r2s.json walking_check.episodes
        "walk_s": 20.0,                # walking_check.seconds
        "falls_train": 0,              # walking_check.train_solver.falls
        "falls_composed": 0,           # walking_check.composed_solver.falls
        "fall_ci_hi": 0.037,           # walking_check.*.fall_rate_ci95[1]
        "xy_err_train": 0.0557,        # walking_check.train_solver.segment_err_xy_l2_mean (m/s)
        "xy_err_composed": 0.0543,     # walking_check.composed_solver.segment_err_xy_l2_mean (m/s)
        "yaw_err_train": 0.0272,       # walking_check.train_solver.segment_err_yaw_mean (rad/s)
        "yaw_err_composed": 0.0348,    # walking_check.composed_solver.segment_err_yaw_mean (rad/s)
        "impratio": 10.0,              # contacts.impratio
        "iterations": 30,              # contacts.iterations
        "ls_iterations": 20,           # contacts.ls_iterations
        "hand_friction": 1.0,          # contacts.hand_friction
        "creep_g1_mm_s": 0.224,        # grip_bench.creep_mm_per_s_max
        "creep_tidybot_mm_s": 0.208,   # results/tidybot_grip_bench.json creep_mm_per_s_max
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does solref = (timeconst, dampratio) set in MuJoCo?",
         "The spring and damper of the reference acceleration $a_{\\mathrm{ref}}$ = -b v - k r: b = 2/($d_{w}$ tc), k = d(r)/($d_{w}^{2}$ $tc^{2}$ zeta^2)."),
        ("What does the impedance d of solimp do?",
         "It blends: in the idealized case $a_{c}$ = d $a_{\\mathrm{ref}}$ + (1 - d) $a_{u}$. solimp makes d a function of the penetration."),
        ("How deep does one idealized contact rest under gravity?",
         "p = (1 - d) g / (d k) = (1 - d) g $d_{w}^{2}$ $tc^{2}$ zeta^2 / $d^{2}$, with d = d(p)."),
        ("What is special about solref 0.004 at a time step of 0.002 s?",
         "0.004 s is the stiffest time constant that refsafe allows (2 x time step). At a fixed d the resting sink scales with $tc^{2}$."),
        ("How much friction does the condim 3 pyramid allow in tangent direction phi?",
         "mu N / (|cos phi| + |sin phi|): mu N on the axes, mu N / sqrt(2) halfway between them."),
        ("What does impratio do?",
         "It divides the regularizer of the friction rows: $R_{f}$ = R / impratio. Friction gets stiffer at the same mu."),
        ("How does impratio change the creep of one idealized contact?",
         "The steady slip speed (1 - d) $a_{t}$ / (d impratio b) falls as 1 / impratio."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Spring and damper accelerate",
         r"A spring of stiffness $k$ and a damper $b$ give a unit mass the acceleration $a = -k\,x - b\,v$."),
        ("T2", "At rest, nothing accelerates",
         "A body at rest has zero velocity and zero acceleration."),
        ("T3", "Elliptic cone: mu N everywhere",
         r"In the elliptic cone, a contact with normal force $N$ carries at most $\mu N$ of friction in every tangent direction."),
        ("T4", "Pyramid: sums of edges",
         r"The pyramidal cone holds the sums with non-negative weights of its edges $n \pm \mu\,t_i$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("R", "Reference: spring-damper from solref", ["T1"]),
        ("D", "Impedance d blends the reference", ["R"]),
        ("P", "Resting sink of a contact", ["D", "T2"]),
        ("C", "Pyramid is weaker between axes", ["T3", "T4"]),
        ("F", "impratio slows friction creep", ["D", "T3"]),
        ("G", "Contact settings of the export", ["P", "C", "F"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A unit mass on a spring k = 100 and damper b = 20 sits 0.01 m from rest, still. Its acceleration?",
         "1 m/s2 towards rest", ["0 m/s2", "20 m/s2 towards rest", "1 m/s2 away from rest"],
         "a = -k x - b v = -100 x 0.01 - 0 = -1 m/s2 (T1). The damper adds nothing at zero speed, so 20 is the trap. "
         "If this was new, read [pendulum dynamics](../robotics/17_pendulum_dynamics.py), section 3."),
        ("footing", "Friction 0.5, normal force 4 N. What is the largest friction force along the surface?",
         "2 N", ["4 N", "8 N", "0.5 N"],
         "Coulomb: mu times the normal force, 0.5 x 4 = 2 N (T3). "
         "If this was new, read [physics: mass, inertia, settle](08_physics_mass_settle.py), section 3."),
        (1, "You halve timeconst, and d stays the same. How deep does the contact rest now?",
         "A quarter as deep", ["Half as deep", "As deep as before", "Twice as deep"],
         "k grows as 1 / timeconst^2, and the sink is (1 - d) g / (d k). Half as deep would hold if k grew only as 1 / timeconst."),
        (1, "You raise dampratio from 1 to 2 at the same timeconst, and d stays the same. What happens to the resting sink?",
         "It grows 4 times", ["It stays the same", "It halves", "It doubles"],
         "MuJoCo keeps b fixed and divides k by dampratio^2 (modeling.rst lines 386 to 389). "
         "The damper itself does nothing at rest; the trap is to forget that dampratio also sets k."),
        (2, "mu = 1 and N = 10 N. The pull points halfway between the two tangent axes. Most friction with the pyramid?",
         "7.07 N", ["10 N", "14.1 N", "5 N"],
         "mu N / (|cos 45| + |sin 45|) = 10 / 1.414 = 7.07 N. 10 N is the elliptic answer, true only along an axis."),
        (2, "In which tangent direction do both cones allow the same friction force?",
         "Along a tangent axis", ["Halfway between the axes", "In every direction", "In no direction"],
         "On an axis, |cos| + |sin| = 1, and the pyramid edge reaches mu N. Between the axes the pyramid is smaller."),
        (3, "impratio goes from 1 to 10. What happens to the creep speed of one idealized contact?",
         "It falls to a tenth", ["It stays the same", "It grows ten times", "It falls to a third"],
         "(1 - $d_{f}$) / $d_{f}$ = (1 - d) / (d impratio), so the steady speed scales as 1 / impratio. "
         "A third would come from the square root in the regularized mu of the source, which sets no speed."),
        (3, "What does impratio change in a MuJoCo contact?",
         "How stiff friction is at the same mu", ["The friction coefficient mu", "The stiffness of the normal push",
                                                  "The number of pyramid edges"],
         "XMLreference.rst lines 1789 to 1795: friction gets harder, 'without increasing the actual friction coefficient'."),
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
def test_impedance_matches_its_definition():
    s = default_solimp()
    d0, dw, width = s[0], s[1], s[2]
    assert impedance(0.0, s) == d0 and impedance(width, s) == dw and impedance(3 * width, s) == dw
    assert abs(impedance(0.5 * width, s) - 0.5 * (d0 + dw)) < 1e-12        # midpoint 0.5: halfway
    assert impedance(-0.3 * width, s) == impedance(0.3 * width, s)          # depends on |r| only
    r = np.linspace(0.0, width, 1001)
    assert np.all(np.diff([impedance(x, s) for x in r]) >= 0.0)
    lin = (0.5, 0.9, 0.01, 0.3, 1.0)
    assert abs(impedance(0.004, lin) - (0.5 + 0.4 * 0.4)) < 1e-12           # power 1: linear


@app.function
def test_resting_sink_matches_time_stepping():
    # Integrate the idealized 1D contact to rest with tiny steps; the end state must solve the balance.
    for tc, zeta in ((0.004, 1.0), (0.02, 1.0), (0.01, 0.7)):
        _, p = sink_history(tc, zeta, default_solimp(), n=40_000)
        assert abs(p[-1] / resting_sink(tc, zeta, default_solimp()) - 1.0) < 2e-3


@app.function
def test_effective_damping_ratio_is_dampratio():
    # With a constant d the idealized row is p'' + d b p' + d k p = const. Its roots give the damping ratio.
    for zeta in (0.3, 0.5, 0.8):
        flat = (0.9, 0.9, 0.001, 0.5, 2.0)
        b, big_k = reference_gains(0.01, zeta, flat[1])
        d = impedance(0.0, flat)
        root = np.roots([1.0, d * b, d * d * big_k])[0]
        assert abs(-root.real / abs(root) - zeta) < 1e-9


@app.function
def test_pyramid_limit_by_linear_program():
    # Edge weights w >= 0 with normal sum N; maximize the tangential force along (cos phi, sin phi).
    mu, normal = 0.8, 5.0
    edges = np.array([[mu, 0.0], [-mu, 0.0], [0.0, mu], [0.0, -mu]])
    for phi in (0.0, 20.0, 45.0, 110.0, 200.0):
        u = np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi))])
        # Maximize t with edges^T w = t u, sum w = N, w >= 0; variables (w1..w4, t).
        a_eq = np.vstack([np.c_[edges.T, -u], np.r_[np.ones(4), 0.0]])
        res = linprog(c=np.r_[np.zeros(4), -1.0], A_eq=a_eq, b_eq=np.r_[0.0, 0.0, normal],
                      bounds=[(0, None)] * 5, method="highs")
        assert res.success and abs(-res.fun - pyramid_limit(mu, normal, phi)) < 1e-9


@app.function
def test_pyramid_lies_inside_the_elliptic_cone():
    # doc/computation/index.rst lines 975 to 976: every non-negative sum of edges lies in the elliptic cone.
    rng = np.random.default_rng(4)
    mu = 0.7
    edges = np.array([[1, mu, 0], [1, -mu, 0], [1, 0, mu], [1, 0, -mu]], dtype=float)
    f = rng.uniform(0.0, 1.0, (20_000, 4)) @ edges
    assert np.all(np.hypot(f[:, 1], f[:, 2]) <= mu * f[:, 0] + 1e-12)


@app.function
def test_creep_speed_by_time_stepping():
    # v' = -d_f b v + (1 - d_f) a_t from rest; the end speed is the steady creep speed.
    for impratio in (1.0, 10.0):
        b, _ = reference_gains(0.004, 1.0, 0.95)
        d_f = friction_impedance(0.9, impratio)
        v, dt = 0.0, 1e-5
        for _ in range(20_000):
            v += dt * (-d_f * b * v + (1.0 - d_f) * 9.81)
        assert abs(v / creep_speed(0.9, impratio, 9.81) - 1.0) < 1e-6
    assert abs(creep_speed(0.9, 1.0, 9.81) / creep_speed(0.9, 10.0, 9.81) - 10.0) < 1e-9


@app.function
def test_equal_contacts_share_the_creep():
    # n equal contacts on one body of unit mass: A = 1 1^T (all rows move together), R = (1-d)/d I with A_hat = 1.
    # Solve a = A f + a_u with f = (A + R)^-1 (a_ref - a_u), a_ref = -b v; time-step the common speed v.
    b, _ = reference_gains(0.004, 1.0, 0.95)
    for n in (1, 3, 6):
        a_mat = np.ones((n, n))
        r_mat = (1.0 - 0.9) / 0.9 * np.eye(n)
        v, dt = 0.0, 1e-5
        for _ in range(20_000):
            f = np.linalg.solve(a_mat + r_mat, np.full(n, -b * v - 9.81))
            v += dt * (a_mat @ f + 9.81)[0]
        assert abs(v * n / creep_speed(0.9, 1.0, 9.81) - 1.0) < 1e-6


@app.function
def test_measured_numbers_agree():
    v = measured()
    assert abs(wilson_upper(v["falls_train"], v["walks"]) - v["fall_ci_hi"]) < 5e-4
    assert abs(wilson_upper(v["falls_composed"], v["walks"]) - v["fall_ci_hi"]) < 5e-4
    assert v["impratio"] == export_contact()["impratio"]
    assert v["hand_friction"] <= 2.0  # the friction cap of core/audit.py line 28


@app.function
def test_quiz_answers():
    assert abs(-100.0 * 0.01 - 20.0 * 0.0 - (-1.0)) < 1e-12
    assert abs(0.5 * 4.0 - 2.0) < 1e-12
    flat = (0.9, 0.9, 0.001, 0.5, 2.0)
    assert abs(resting_sink(0.02, 1.0, flat) / resting_sink(0.01, 1.0, flat) - 4.0) < 1e-6
    assert abs(resting_sink(0.02, 2.0, flat) / resting_sink(0.02, 1.0, flat) - 4.0) < 1e-6
    assert abs(pyramid_limit(1.0, 10.0, 45.0) - 7.07) < 0.005
    assert abs(pyramid_limit(1.0, 10.0, 0.0) - 10.0) < 1e-12 and abs(pyramid_limit(1.0, 10.0, 90.0) - 10.0) < 1e-9
    assert abs(creep_speed(0.9, 10.0, 9.81) / creep_speed(0.9, 1.0, 9.81) - 0.1) < 1e-12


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
    mo.md(r"""
    # MuJoCo soft contact: solref, solimp, the cone and impratio

    A tin rests on a table in MuJoCo, and later it sits in a robot hand. Each contact is soft.
    The tin sinks a little into the table, and friction lets it creep a little in the hand.
    Three settings decide how much: `solref`, `solimp` and `impratio`, plus the shape of the friction cone.
    The export stage and the G1 robot set them. This notebook shows what each setting does inside the solver.

    | Where this idea lives in the repository | File |
    |---|---|
    | Scene options (cone, impratio, time step), line 104; collision class (condim 4, solref), line 108 | [`real2sim2real/plugins/export.py`](../../real2sim2real/plugins/export.py) |
    | Hand friction, condim and solver of the G1, lines 60 to 63 and 124 to 138 | [`real2sim2real/robots/g1.py`](../../real2sim2real/robots/g1.py) |
    | Solver of the walking policy in training, lines 77 to 81 | [`real2sim2real/robots/g1_loco/model.py`](../../real2sim2real/robots/g1_loco/model.py) |
    | Walking check under both solvers, lines 42 and 77 to 86 | [`real2sim2real/experiments/g1_manip.py`](../../real2sim2real/experiments/g1_manip.py) |
    | Measured numbers | [`real2sim2real/results/g1_expert_tabletop_r2s.json`](../../real2sim2real/results/g1_expert_tabletop_r2s.json) |

    The MuJoCo sources are the docs and the C code of version 3.1.1, commit `3ed81f8`:
    [`doc/modeling.rst`](https://github.com/google-deepmind/mujoco/blob/3ed81f864c75957b507a9f9453d112f2cb9d243f/doc/modeling.rst), [`doc/computation/index.rst`](https://github.com/google-deepmind/mujoco/blob/3ed81f864c75957b507a9f9453d112f2cb9d243f/doc/computation/index.rst),
    [`doc/XMLreference.rst`](https://github.com/google-deepmind/mujoco/blob/3ed81f864c75957b507a9f9453d112f2cb9d243f/doc/XMLreference.rst) and
    [`src/engine/engine_core_constraint.c`](https://github.com/google-deepmind/mujoco/blob/3ed81f864c75957b507a9f9453d112f2cb9d243f/src/engine/engine_core_constraint.c).
    The line numbers below refer to these files.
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
    mo.md(r"""
    ## 1. The reference spring, the impedance and the resting sink

    MuJoCo treats each contact as a soft constraint (computation/index.rst, line 1088).
    For the penetration $r$ (negative when the bodies overlap) the solver aims at a reference acceleration.
    It is a spring and a damper (T1): $a_\text{ref} = -b\,v - k\,r$ (computation/index.rst, lines 1390 to 1391).
    The impedance $d$ between 0 and 1 says how much of that aim the solver reaches.
    The docs give an idealized case: one constraint, with an exact diagonal.
    There the acceleration is a blend, $a_c = d\,a_\text{ref} + (1 - d)\,a_u$ (lines 1378 to 1382).
    Here $a_u$ is the acceleration without the contact.

    `solref` = (timeconst $\tau$, dampratio $\zeta$) gives the spring and damper (modeling.rst, lines 386 to 389):
    $b = 2 / (d_w \tau)$ and $k = d(r) / (d_w^2 \tau^2 \zeta^2)$.
    `solimp` gives $d(r)$: it runs from $d_0$ at zero to $d_w$ at the width $w$ (lines 301 to 318).
    At rest (T2), $a_c = 0$ and $v = 0$. Gravity gives $a_u = -g$. Line 274 then leaves one balance:

    $$p = \frac{(1 - d)\,g}{d\,k} = \frac{(1 - d)\,g\,d_w^2\,\tau^2\,\zeta^2}{d^2}, \qquad d = d(p).$$
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    soft = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{solref} &= (\note{tc}{\tangle{tc}},\ \note{z}{\tangle{zeta}}) \\[4pt]"
                r"\text{solimp} &= (\note{d0}{\tangle{d0}},\ \note{dw}{\tangle{dw}},\ \note{w}{\tangle{w}},\ 0.5,\ 2)"
                r"\end{aligned}"
            ),
            parameters={
                "tc": {"value": 0.004, "min_value": 0.004, "max_value": 0.05, "step": 0.001, "digits": 3, "color": MODEL},
                "zeta": {"value": 1.0, "min_value": 0.3, "max_value": 3.0, "step": 0.1, "digits": 1, "color": MODEL},
                "d0": {"value": 0.9, "min_value": 0.5, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "dw": {"value": 0.95, "min_value": 0.5, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "w": {"value": 0.001, "min_value": 0.0001, "max_value": 0.01, "step": 0.0001, "digits": 4, "color": MODEL},
            },
            notes={"tc": "time constant in s", "z": "damping ratio",
                   "d0": "impedance at zero depth", "dw": "impedance at full width",
                   "w": "width of the soft layer, m"},
            theme="light",
        )
    )
    return (soft,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, soft):
    _v = soft.values
    _s = (_v["d0"], _v["dw"], _v["w"], 0.5, 2.0)
    sink = resting_sink(_v["tc"], _v["zeta"], _s)
    _b, _big_k = reference_gains(_v["tc"], _v["zeta"], _v["dw"])
    d_rest = impedance(sink, _s)
    _rs = np.linspace(0.0, 2.0 * _v["w"], 121)
    _curve = [{"r": float(r * 1e3), "d": impedance(r, _s)} for r in _rs]
    imp_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "penetration (mm)" },
            y: { label: "impedance d", grid: true, domain: [0.45, 1] },
            marks: [
                Plot.line(curve, { x: "r", y: "d", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot([rest], { x: "r", y: "d", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"curve": _curve, "rest": {"r": sink * 1e3, "d": d_rest}},
        width=320,
        height=260,
    )
    _t, _p = sink_history(_v["tc"], _v["zeta"], _s)
    _rows = [{"t": float(a * 1e3), "p": float(b * 1e6)} for a, b in zip(_t[::10], _p[::10])]
    sink_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "time after first touch (ms)" },
            y: { label: "sink (micrometres)", grid: true, zero: true },
            marks: [
                Plot.ruleY([rest], { stroke: "#222222", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "p", stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "rest": sink * 1e6},
        width=400,
        height=260,
    )
    mo.vstack(
        [
            soft,
            mo.hstack([imp_plot, sink_plot], justify="start", gap=1),
            mo.md(
                rf"""
                $b = {_b:.1f}\ \text{{s}}^{{-1}}$ and $k = d\,K$ with $K = {_big_k:,.0f}\ \text{{s}}^{{-2}}$.
                The contact rests at $p = {sink * 1e6:.2f}$ micrometres, where $d = {d_rest:.4f}$.
                Left: the impedance $d$ against the penetration, with the resting point in blue.
                Right: the sink over time in the idealized model, with the resting value dashed.
                """
            ),
        ],
        gap=0.6,
    )
    return d_rest, sink


@app.cell(hide_code=True)
def _(d_rest, mo, sink):
    _e = export_contact()
    _ours = resting_sink(_e["timeconst"], _e["dampratio"], default_solimp())
    _default = resting_sink(0.02, 1.0, default_solimp())
    mo.md(rf"""
    **Analogy.** A mattress holds you with springs. Stiffer springs let you sink less.
    The impedance decides how much of the spring push you actually get.

    **Do.** Predict first, then drag to check:

    1. Double $\tau$. How much deeper does the contact rest?
    2. Raise $\zeta$ from 1 to 2. Does the resting sink change?
    3. Raise $d_0$ towards 0.99. What happens to the sink and to the time it takes?

    **Observe.** Now $p = {sink * 1e6:.2f}$ micrometres at $d = {d_rest:.4f}$.
    The export uses `solref="{_e["timeconst"]} {_e["dampratio"]:.0f}"` and the default `solimp` (export.py, line 108).
    That gives {_ours * 1e6:.2f} micrometres. The MuJoCo default `solref` 0.02 gives {_default * 1e6:.0f} micrometres,
    {_default / _ours:.1f} times deeper. Not 25 times: $d$ grows with the depth.
    The time step is {_e["timestep"]} s, and MuJoCo clamps $\tau$ to at least twice the step (modeling.rst, line 391).
    So 0.004 s is the stiffest time constant the export can ask for.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_soft = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_soft])
    return (check_soft,)


@app.cell(hide_code=True)
def _(check_soft, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_soft.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The elliptic cone and the pyramid

    The solver must keep each contact force inside a friction cone. Which cone?
    The elliptic cone allows $\mu N$ of friction in every tangent direction (T3; computation/index.rst, lines 945 to 956).
    The pyramidal cone is the MuJoCo default (XMLreference.rst, line 1864).
    It holds the non-negative sums of $2(n-1)$ edges $n \pm \mu\,t_i$ (T4; lines 1408 to 1410; source lines 1026 to 1030).
    For condim 3 there are four edges. Their tangential parts span a diamond, not a circle.
    In the tangent direction $\varphi$ the pyramid reaches only

    $$f_\text{max}(\varphi) = \frac{\mu N}{\lvert\cos\varphi\rvert + \lvert\sin\varphi\rvert}.$$
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    cone = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\mu &= \note{mu}{\tangle{mu}},\quad N = \note{n}{\tangle{n}}\ \text{N} \\[4pt]"
                r"\varphi &= \note{phi}{\tangle{phi}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "mu": {"value": 1.0, "min_value": 0.1, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "n": {"value": 10.0, "min_value": 1.0, "max_value": 100.0, "step": 1.0, "digits": 0, "color": STATE},
                "phi": {"value": 30.0, "min_value": 0.0, "max_value": 360.0, "step": 1.0, "digits": 0, "color": STATE},
            },
            notes={"mu": "friction coefficient", "n": "normal force", "phi": "direction of the pull in the tangent plane"},
            theme="light",
        )
    )
    return (cone,)


@app.cell(hide_code=True)
def _(ObservablePlot, cone, mo):
    _v = cone.values
    ell = _v["mu"] * _v["n"]
    pyr = pyramid_limit(_v["mu"], _v["n"], _v["phi"])
    _ph = math.radians(_v["phi"])
    _a = np.linspace(0.0, 2.0 * math.pi, 181)
    _circle = [{"x": float(ell * math.cos(a)), "y": float(ell * math.sin(a))} for a in _a]
    _diamond = [{"x": ell * x, "y": ell * y} for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 0))]
    _ray = [{"x": 0.0, "y": 0.0}, {"x": 1.15 * ell * math.cos(_ph), "y": 1.15 * ell * math.sin(_ph)}]
    _dots = [{"x": ell * math.cos(_ph), "y": ell * math.sin(_ph), "cone": "elliptic"},
             {"x": pyr * math.cos(_ph), "y": pyr * math.sin(_ph), "cone": "pyramid"}]
    cone_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["elliptic", "pyramid"], range: ["#246bce", "#b45b1b"] },
            x: { domain: [-1.25 * ell, 1.25 * ell], label: "friction along t1 (N)" },
            y: { domain: [-1.25 * ell, 1.25 * ell], label: "friction along t2 (N)" },
            marks: [
                Plot.ruleX([0], { stroke: "#cccccc" }),
                Plot.ruleY([0], { stroke: "#cccccc" }),
                Plot.line(circle, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2 }),
                Plot.line(diamond, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.line(ray, { x: "x", y: "y", stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.dot(dots, { x: "x", y: "y", fill: "cone", r: 5 }),
            ],
        })
        """,
        variables={"circle": _circle, "diamond": _diamond, "ray": _ray, "dots": _dots, "ell": ell},
        width=380,
        height=400,
    )
    mo.vstack(
        [
            cone,
            cone_plot,
            mo.md(
                rf"""
                In the direction $\varphi = {_v["phi"]:.0f}^\circ$ the elliptic cone allows {ell:.2f} N.
                The pyramid allows {pyr:.2f} N, which is {100 * pyr / ell:.1f} % of it.
                Blue circle: the elliptic limit. Orange diamond: the pyramid limit. Dashed: the pull direction.
                """
            ),
        ],
        gap=0.6,
    )
    return ell, pyr


@app.cell(hide_code=True)
def _(ell, mo, pyr):
    _e = export_contact()
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Drag $\varphi$ to 45 degrees. How much smaller is the pyramid limit?
    2. Drag $\varphi$ to 90 degrees. Where do the two limits meet?
    3. Double $N$. Does the ratio of the two limits change?

    **Observe.** Now the pyramid keeps {pyr:.2f} N of the elliptic {ell:.2f} N.
    The worst ratio is $1/\sqrt{{2}} = {1 / math.sqrt(2):.3f}$ at 45 degrees between the axes.
    A grasp that just holds in the elliptic model can slip in the pyramid model.
    So the export sets `cone="{_e["cone"]}"` (export.py, line 104).
    `compose()` of the G1 sets it too (g1.py, lines 63 and 135).
    The walking policy trained with the default pyramid (g1_loco/model.py, lines 77 to 81).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cone = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_cone])
    return (check_cone,)


@app.cell(hide_code=True)
def _(check_cone, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_cone.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. impratio: stiffer friction at the same mu

    A held tin stays inside the cone, yet it can creep. Why? Friction is a soft constraint as well.
    A friction row has no position, so its reference is a pure damper: $a_\text{ref} = -b\,v$ (source lines 1424 to 1427).
    Under a steady tangential pull $a_t$, the idealized row of section 1 stops accelerating at one slip speed.
    `impratio` divides the regularizer of the friction rows: $R_f = R / \text{impratio}$ (source lines 1466 to 1467).
    With $R = \frac{1-d}{d}\hat A$ (computation/index.rst, line 1372), the friction impedance $d_f$ follows.
    The steady speed then is

    $$v = \frac{(1 - d_f)\,a_t}{d_f\,b} = \frac{(1 - d)\,a_t}{d \cdot \text{impratio} \cdot b}.$$

    XMLreference.rst, lines 1789 to 1795, says it in words: friction gets "harder", without a larger friction coefficient.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    creep = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{impratio} &= \note{ir}{\tangle{ir}},\quad d = \note{d}{\tangle{d}} \\[4pt]"
                r"a_t &= \note{at}{\tangle{at}}\ \text{m/s}^2"
                r"\end{aligned}"
            ),
            parameters={
                "ir": {"value": 10.0, "min_value": 1.0, "max_value": 100.0, "step": 1.0, "digits": 0, "color": MODEL},
                "d": {"value": 0.9, "min_value": 0.5, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "at": {"value": 3.0, "min_value": 0.1, "max_value": 20.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={"ir": "friction-to-normal impedance ratio", "d": "impedance of the normal row",
                   "at": "tangential pull per unit mass"},
            theme="light",
        )
    )
    return (creep,)


@app.cell(hide_code=True)
def _(ObservablePlot, creep, mo):
    _v = creep.values
    speed = creep_speed(_v["d"], _v["ir"], _v["at"])
    d_f = friction_impedance(_v["d"], _v["ir"])
    _irs = np.geomspace(1.0, 100.0, 81)
    _rows = [{"ir": float(i), "v": creep_speed(_v["d"], i, _v["at"]) * 1e3} for i in _irs]
    _marks = [{"ir": i, "v": creep_speed(_v["d"], i, _v["at"]) * 1e3} for i in (1.0, 10.0)]
    creep_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", label: "impratio", tickFormat: "~g" },
            y: { type: "log", label: "creep speed (mm/s)", grid: true, tickFormat: "~g" },
            marks: [
                Plot.line(rows, { x: "ir", y: "v", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(marks, { x: "ir", y: "v", stroke: "#222222", r: 5 }),
                Plot.dot([now], { x: "ir", y: "v", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "marks": _marks, "now": {"ir": _v["ir"], "v": speed * 1e3}},
        width=620,
        height=260,
    )
    mo.vstack(
        [
            creep,
            creep_plot,
            mo.md(
                rf"""
                $d_f = {d_f:.4f}$, so one idealized contact creeps at {speed * 1e3:.4f} mm/s.
                Line: creep speed against impratio. Open dots: impratio 1 and 10. Blue: your setting.
                The time constant is the export value 0.004 s with $d_w$ = 0.95.
                """
            ),
        ],
        gap=0.6,
    )
    return (speed,)


@app.cell(hide_code=True)
def _(creep, mo, speed):
    _v = creep.values
    _m = measured()
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Drag impratio from 10 to 1. How much faster does the contact creep?
    2. Raise $d$ towards 0.99. Which factor of the formula shrinks?
    3. Double $a_t$. Does the creep speed double?

    **Observe.** Now the speed is {speed * 1e3:.4f} mm/s; at impratio 1 it would be {creep_speed(_v["d"], 1.0, _v["at"]) * 1e3:.4f} mm/s.
    The export and the G1 use impratio {_m["impratio"]:.0f}, with {_m["iterations"]} solver and {_m["ls_iterations"]} line-search iterations.
    The walking policy trained with impratio 1, the pyramid and 3 and 5 iterations.
    The walking check ran {_m["walks"]} walks of {_m["walk_s"]:.0f} s under each solver.
    Falls: {_m["falls_train"]} and {_m["falls_composed"]}, Wilson upper bound {_m["fall_ci_hi"]} each.
    Speed error: {_m["xy_err_train"]} and {_m["xy_err_composed"]} m/s. Turn error: {_m["yaw_err_train"]} and {_m["yaw_err_composed"]} rad/s.
    A real grasp has many contacts. The grip bench measured a creep of at most {_m["creep_g1_mm_s"]} mm/s on the G1 hand.
    The hold itself is in [a grasp by friction alone](09_friction_grasp.py).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_creep = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_creep])
    return (check_creep,)


@app.cell(hide_code=True)
def _(check_creep, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_creep.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the resting sink": mo.md(r"""
            Why start from line 274 of modeling.rst? It is the constraint dynamics in one line:
            $a_c + d\,(b\,v + k\,r) = (1 - d)\,a_u$.
            At rest (T2) the acceleration $a_c$ and the speed $v$ are zero, so the damper drops out.
            Gravity pulls the body into the surface: $a_u = -g$. What is left is $d\,k\,r = -(1 - d)\,g$.
            The penetration is $p = -r = (1 - d)\,g / (d\,k)$.
            Why does $d$ appear twice? The stiffness of the docs already holds one $d$: $k = d\,K$ with $K = 1/(d_w^2 \tau^2 \zeta^2)$.
            So $p = (1 - d)\,g / (d^2 K)$, and $d = d(p)$ makes it an equation in $p$. `resting_sink` solves it.
            `test_resting_sink_matches_time_stepping` reaches the same depth by stepping the dynamics.
            """),
            "Derivation: the pyramid limit": mo.md(r"""
            Why a linear program? The pyramid allows every sum of its edges with non-negative weights (T4).
            For condim 3, the edges are $n + \mu t_1$, $n - \mu t_1$, $n + \mu t_2$, $n - \mu t_2$.
            Weights $w_i \ge 0$ with $\sum w_i = N$ give the friction $\mu\,(w_1 - w_2,\ w_3 - w_4)$.
            Its two parts obey $\lvert f_1\rvert + \lvert f_2\rvert \le \mu N$: a diamond.
            Along the direction $(\cos\varphi, \sin\varphi)$ the largest force $f$ meets the diamond edge:
            $f\,(\lvert\cos\varphi\rvert + \lvert\sin\varphi\rvert) = \mu N$.
            `test_pyramid_limit_by_linear_program` solves the linear program with scipy and compares.
            """),
            "Derivation: impratio and the creep speed": mo.md(r"""
            Why a first-order equation? A friction row has $r = 0$, so its reference is $-b\,v$ alone.
            The idealized row reads $\dot v = d_f(-b\,v) + (1 - d_f)\,a_t$. It settles where $\dot v = 0$:
            $v = (1 - d_f)\,a_t / (d_f\,b)$.
            Why does impratio enter this way? From $R = \frac{1-d}{d}\hat A$ we get $\frac{1-d_f}{d_f} = R_f / \hat A$.
            The source sets $R_f = R / \text{impratio}$, so $\frac{1-d_f}{d_f} = \frac{1-d}{d \cdot \text{impratio}}$.
            `test_creep_speed_by_time_stepping` checks the steady speed. `test_equal_contacts_share_the_creep` checks
            that $n$ equal contacts on one body slide $n$ times slower in the same model.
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

            **Teach back.** A friend sets `solref="0.002 1"` with a time step of 0.002 s and expects a four times smaller sink.
            What does MuJoCo do, and what else could the friend change? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            MuJoCo clamps the time constant to twice the time step, here 0.004 s (source lines 1266 to 1268).
            The sink stays as with 0.004. A smaller time step allows a smaller time constant.
            A larger $d$ in `solimp` also cuts the sink, through the factor $(1 - d) / d^2$.
            """)}),
            mo.md(r"""
            **Gap check.** Every formula here assumes the idealized case of the docs: one row, an exact diagonal.
            A tin in a hand has several coupled contacts, so the numbers above set scales, not predictions.
            If the answer did not come, reread section 1 and the first derivation.
            [Holding by friction](54_friction_hold.py) shows the friction use that the hold check logs.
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
