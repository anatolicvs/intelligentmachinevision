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
def mujoco_doc(path, first, last):
    """Web address of lines first..last of a MuJoCo file at the commit of the mujoco_3.1.1 submodule."""
    return (f"https://github.com/google-deepmind/mujoco/blob/3ed81f864c75957b507a9f9453d112f2cb9d243f/"
            f"{path}#L{first}-L{last}")


@app.function
def settle_rules():
    """The constants of the settle check: plugins/export.py, lines 23 to 26, and the time step of line 104."""
    return {"seconds": 5.0, "shift_m": 0.005, "turn_deg": 3.0, "penetration_m": 0.002, "timestep": 0.002,
            "gravity": 9.81}  # gravity in m/s^2: the option element of plugins/export.py, line 104


@app.function
def settle_steps(seconds, timestep):
    """Number of mj_step calls: int(round(seconds / timestep)) (plugins/export.py, line 138)."""
    return int(round(seconds / timestep))


@app.function
def drift_limits(seconds, shift_max):
    """Smallest constant speed and smallest constant acceleration (from rest) that move a body past shift_max."""
    return {"v": shift_max / seconds, "a": 2.0 * shift_max / seconds ** 2}


@app.function
def drift_shift(a, t):
    """Distance a body covers from rest under a constant acceleration a in the time t (t can be an array)."""
    return 0.5 * a * np.asarray(t, dtype=float) ** 2


@app.function
def simulate_drift(a, timestep, steps):
    """Semi-implicit Euler, as MuJoCo's default integrator: v += a dt, then x += v dt. Returns the distance."""
    v = x = 0.0
    for _ in range(steps):
        v += a * timestep
        x += v * timestep
    return x


@app.function
def quat_mul(a, b):
    """Hamilton product a * b of two quaternions in the order (w, x, y, z)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


@app.function
def axis_angle_quat(axis, angle):
    """Unit quaternion (w, x, y, z) of a turn by `angle` (rad) about `axis` (MuJoCo doc/modeling.rst, 221-222)."""
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    return np.array([math.cos(angle / 2.0), *(math.sin(angle / 2.0) * u)])


@app.function
def quat_matrix(q):
    """Rotation matrix of a unit quaternion (w, x, y, z), as in plugins/objects_r2s2r.py, lines 658 to 662."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@app.function
def turn_angle(q, q0):
    """The turn of plugins/export.py, line 144: degrees(2 arccos(min(1, |q . q0|)))."""
    return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(q, q0))))))


@app.function
def turn_angle_signed(q, q0):
    """The same formula without the absolute value: 2 arccos(q . q0), clipped to [-1, 1]."""
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, float(np.dot(q, q0))))))


@app.function
def matrix_angle(r, r0):
    """Angle of the relative rotation from the trace: cos(theta) = (tr(R0^T R) - 1) / 2."""
    c = (float(np.trace(r0.T @ r)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


@app.function
def smallest_turn(theta_deg):
    """The smallest angle between two orientations that differ by a turn of theta_deg about one axis."""
    t = theta_deg % 360.0
    return min(t, 360.0 - t)


@app.function
def start_quat(psi_deg):
    """Start orientation q0: a yaw of psi_deg about the vertical axis."""
    return axis_angle_quat((0.0, 0.0, 1.0), math.radians(psi_deg))


@app.function
def turned_quat(psi_deg, theta_deg, tilt_deg):
    """q = q0 * turn(theta) about an axis tilted by tilt_deg from the vertical (in the body x-z plane)."""
    axis = (math.sin(math.radians(tilt_deg)), 0.0, math.cos(math.radians(tilt_deg)))
    return quat_mul(start_quat(psi_deg), axis_angle_quat(axis, math.radians(theta_deg)))


@app.function
def acos_floor_deg():
    """Smallest nonzero angle that 2 arccos(d) gives in float64: d = 1 - 2^-53 is the double just below 1."""
    return math.degrees(2.0 * math.acos(1.0 - 2.0 ** -53))


@app.function
def chord(r, theta_deg):
    """How far a turn by theta about an axis moves a point at distance r from that axis: 2 r sin(theta / 2)."""
    return 2.0 * np.asarray(r, dtype=float) * math.sin(math.radians(theta_deg) / 2.0)


@app.function
def critical_radius(shift_max, turn_max_deg):
    """Distance from the turn axis at which a turn of turn_max_deg alone moves a point by shift_max."""
    return shift_max / (2.0 * math.sin(math.radians(turn_max_deg) / 2.0))


@app.function
def start_penetration(distances):
    """The rule of plugins/export.py, lines 130 to 134 and 145: minus the most negative contact distance, else 0."""
    return -min([0.0, *distances])


@app.function
def verdict(shift_m, turn_deg, penetration_m, rules=None):
    """The stable flag of plugins/export.py, line 147: all three values strictly below their thresholds."""
    t = rules or settle_rules()
    return bool(shift_m < t["shift_m"] and turn_deg < t["turn_deg"] and penetration_m < t["penetration_m"])


@app.function
def measured():
    """The settle report of the public kitchen scan: results/public_scan_kitchen.json (key in each comment)."""
    return {
        "seconds": 5.0,                                 # settle.seconds
        "timestep": 0.002,                              # settle.timestep
        "body": "lego_bulldozer",                       # settle.bodies[0].body
        "shift_m": 5.260133162762284e-06,               # settle.bodies[0].shift_m
        "turn_deg": 0.0010963610539843002,              # settle.bodies[0].turn_deg
        "start_penetration_m": 1.2016980299713742e-07,  # settle.bodies[0].start_penetration_m
        "stable": True,                                 # settle.bodies[0].stable
        "all_stable": True,                             # settle.all_stable
        "max_shift_m": 5.260133162762284e-06,           # stages.export.mujoco_urdf.result.max_shift_m
        "thresholds": {"shift_m": 0.005, "turn_deg": 3.0, "start_penetration_m": 0.002},  # settle.thresholds
    }


@app.function
def kitchen_shares():
    """Each measured kitchen value as a share of its threshold."""
    k = measured()
    t = k["thresholds"]
    return {"shift": k["shift_m"] / t["shift_m"], "turn": k["turn_deg"] / t["turn_deg"],
            "penetration": k["start_penetration_m"] / t["start_penetration_m"]}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    r = settle_rules()
    n = settle_steps(r["seconds"], r["timestep"])
    return [
        ("How many steps does the settle check take, and how does the code count them?",
         f"{n}: int(round({r['seconds']:g} / {r['timestep']:g})). The round guards against a quotient such as 2.9999999999999996."),
        ("Which constant acceleration from rest sits at the limit of a settle test of length T and shift limit $s_{\\mathrm{max}}$?",
         "a* = 2 $s_{\\mathrm{max}}$ / $T^{2}$. Doubling T cuts it to a quarter."),
        ("How does line 144 turn two unit quaternions into an angle?",
         "theta = 2 arccos(min(1, |q . q0|)). The dot product is the w part of the relative turn ${q_{0}}^{-1}$ * q."),
        ("Why the absolute value, and why the min(1, ...)?",
         "q and -q are one orientation. Rounding can push |q . q0| a little above 1, and arccos would fail there."),
        ("How far does a turn by theta move a point at distance r from the turn axis?",
         "2 r sin(theta / 2), the chord. A turn can fail the shift test without failing the turn test."),
        ("How does the export measure the start penetration?",
         "After mj_forward, before any step: minus the most negative contact distance of the body, else 0."),
        ("Name the three thresholds of the settle check and the stable rule.",
         f"Shift {1000 * r['shift_m']:g} mm, turn {r['turn_deg']:g} degrees, start penetration {1000 * r['penetration_m']:g} mm; "
         "stable means all three strictly below."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Constant acceleration from rest",
         r"A body that starts at rest with a constant acceleration $a$ covers $a\,t^2/2$ in the time $t$."),
        ("T2", "Unit quaternion: one turn",
         r"A turn by the angle $a$ about the unit axis $u$ is the unit quaternion "
         r"$(\cos\tfrac{a}{2},\ \sin\tfrac{a}{2}\,u)$. The quaternions $q$ and $-q$ give the same turn."),
        ("T3", "Contact distance: its sign",
         "MuJoCo gives each contact a distance: positive when the two geoms are apart, zero when they touch, "
         "negative when they overlap."),
        ("T4", "A turn moves points on chords",
         r"A turn by the angle $\theta$ about an axis moves each point at distance $r$ from the axis "
         r"by $2r\sin(\theta/2)$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("N", "2500 steps and a drift limit", ["T1"]),
        ("A", "Turn angle from two quaternions", ["T2"]),
        ("C", "A turn also shifts the origin", ["T4", "A"]),
        ("P", "Start penetration from contact distance", ["T3"]),
        ("G", "Three thresholds judge each body", ["N", "C", "P"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Which unit quaternion (w, x, y, z) turns by 90 degrees about the z axis?",
         "(0.707, 0, 0, 0.707)", ["(0, 0, 0, 1)", "(0.707, 0.707, 0, 0)", "(0.866, 0, 0, 0.5)"],
         "w = cos 45° and z = sin 45° (T2). The list (0, 0, 0, 1) uses the full angle, not the half angle: "
         "it is a half turn. If this was new, read "
         "[Turning without fear](51_rotations_quaternions.py), section 1."),
        ("footing", "A wheel of radius 0.1 m turns by 60 degrees. How far does a point on its rim move in a straight line?",
         "0.1 m", ["0.105 m", "0.05 m", "0.2 m"],
         "The straight line is the chord 2 r sin(θ/2) = 2 · 0.1 · sin 30° = 0.1 m (T4). "
         "0.105 m is the arc along the rim, not the straight line. If this was new, read "
         "[Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        (1, "The settle check runs 5 s at a time step of 0.002 s. How many times does mj_step run?",
         "2500", ["250", "25000", "2499"],
         "5 / 0.002 = 2500 (export.py, line 138). The code rounds the quotient. "
         "A plain int() would cut 0.3 / 0.1 = 2.9999999999999996 down to 2."),
        (1, "You double the settle time from 5 s to 10 s. What happens to the smallest constant acceleration it catches?",
         "It falls to a quarter", ["It falls to a half", "It stays the same", "It doubles"],
         "a* = 2 $s_{\\mathrm{max}}$ / T², and T enters squared (T1). A half holds for a constant speed, v* = $s_{\\mathrm{max}}$ / T."),
        (2, "A body turns by 200 degrees about one axis. What angle does line 144 report?",
         "160 degrees", ["200 degrees", "20 degrees", "340 degrees"],
         "The formula gives the smallest angle between the two orientations. A turn by 200° in one direction "
         "equals 160° in the other (T2). 200° would need the sign of the dot product, and the absolute value drops it."),
        (2, "The body starts with a yaw of 90 degrees instead of 0 and makes the same turn. What happens to θ?",
         "It stays the same", ["It grows by 90 degrees", "It shrinks by 90 degrees", "It changes its sign"],
         "The dot product of q0 with q0 * r equals the w part of the turn r (first derivation). "
         "So θ depends on the turn alone, never on the start pose."),
        (3, "A body tips by 2.5 degrees about an edge 0.15 m from its body origin. Which test fails?",
         "Only the shift test", ["Only the turn test", "Both tests", "Neither test"],
         "The origin moves 2 · 0.15 m · sin 1.25° = 6.5 mm (T4), above 5 mm. The turn of 2.5° stays below 3°. "
         "A tip far from the origin trips the shift test first."),
        (3, "After mj_forward the contacts of a body report 0.4 mm, -0.3 mm and -1.1 mm. What start penetration is recorded?",
         "1.1 mm", ["0.3 mm", "1.4 mm", "0 mm"],
         "The code keeps the most negative distance and flips its sign (export.py, lines 130 to 134 and 145). "
         "A positive distance is a gap (T3). 1.4 mm adds overlaps of different contacts."),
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
def test_step_count_and_rounding():
    r = settle_rules()
    assert settle_steps(r["seconds"], r["timestep"]) == 2500
    # By hand: 0.3 / 0.1 is 2.9999999999999996 in float64. int() cuts it to 2, round() gives 3.
    assert int(0.3 / 0.1) == 2 and settle_steps(0.3, 0.1) == 3
    for seconds in np.arange(0.5, 20.01, 0.5):
        for dt in np.arange(0.0005, 0.01001, 0.0005):
            n = settle_steps(float(seconds), float(dt))
            assert abs(n * dt - seconds) <= dt / 2 + 1e-12


@app.function
def test_drift_limit_by_simulation():
    # Independent route: step a body with the limit acceleration a* through the whole check (semi-implicit Euler).
    # The integrator overshoots a T^2 / 2 by a T dt / 2, a relative error of dt / T = 4e-4 here. Deterministic.
    r = settle_rules()
    lim = drift_limits(r["seconds"], r["shift_m"])
    n = settle_steps(r["seconds"], r["timestep"])
    x = simulate_drift(lim["a"], r["timestep"], n)
    assert abs(x / r["shift_m"] - 1.0) < 2 * r["timestep"] / r["seconds"]
    assert abs(float(drift_shift(lim["a"], r["seconds"])) - r["shift_m"]) < 1e-15
    assert abs(lim["v"] * r["seconds"] - r["shift_m"]) < 1e-15


@app.function
def test_turn_angle_matches_the_matrix_angle():
    # Independent route: the trace of the relative rotation matrix. Seeded draws; above 1 degree both routes
    # agree to 1e-6 degrees, far from the arccos floor near 0. False-failure probability 0 (deterministic seed).
    rng = np.random.default_rng(4)
    for _ in range(200):
        q0 = rng.normal(size=4)
        q0 /= np.linalg.norm(q0)
        theta = float(rng.uniform(1.0, 359.0))
        axis = rng.normal(size=3)
        q = quat_mul(q0, axis_angle_quat(axis, math.radians(theta)))
        code = turn_angle(q, q0)
        assert abs(code - matrix_angle(quat_matrix(q), quat_matrix(q0))) < 1e-6
        assert abs(code - smallest_turn(theta)) < 1e-6


@app.function
def test_sign_of_q_does_not_matter():
    q0 = start_quat(30.0)
    q = turned_quat(30.0, 40.0, 25.0)
    assert abs(turn_angle(-q, q0) - turn_angle(q, q0)) < 1e-9
    # Without the absolute value, -q (the same orientation, T2) reads as 360 - 40 = 320 degrees.
    assert abs(turn_angle_signed(-q, q0) - 320.0) < 1e-6
    # A body that never moved but comes back as -q: 0 degrees with the code, 360 without the absolute value.
    assert turn_angle(-q0, q0) == 0.0 and abs(turn_angle_signed(-q0, q0) - 360.0) < 1e-9


@app.function
def test_clamp_and_arccos_floor():
    # A unit quaternion times itself rounds above 1 for some draws; math.acos then raises. Seeded search.
    rng = np.random.default_rng(0)
    above = []
    for _ in range(200):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        if float(np.dot(q, q)) > 1.0:
            above.append(q)
    assert above, "expected at least one dot product above 1"
    assert turn_angle(above[0], above[0]) == 0.0
    try:
        math.acos(float(np.dot(above[0], above[0])))
        raised = False
    except ValueError:
        raised = True
    assert raised
    # Floor: 2 arccos(1 - 2^-53) equals 2 sqrt(2^-52) to first order (cos x = 1 - x^2 / 2).
    assert abs(acos_floor_deg() / math.degrees(2.0 * math.sqrt(2.0 ** -52)) - 1.0) < 1e-6
    assert measured()["turn_deg"] / acos_floor_deg() > 100.0


@app.function
def test_chord_by_turning_a_point():
    # Independent route: turn a point about an axis through a pivot with the quaternion matrix, measure the move.
    rng = np.random.default_rng(9)
    for _ in range(50):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        pivot = rng.normal(size=3)
        side = np.cross(axis, rng.normal(size=3))
        side /= np.linalg.norm(side)
        r = float(rng.uniform(0.01, 0.3))
        point = pivot + r * side + float(rng.normal()) * axis  # distance r from the axis
        theta = float(rng.uniform(0.0, 180.0))
        moved = pivot + quat_matrix(axis_angle_quat(axis, math.radians(theta))) @ (point - pivot)
        assert abs(np.linalg.norm(moved - point) - float(chord(r, theta))) < 1e-12
    rules = settle_rules()
    assert abs(float(chord(critical_radius(rules["shift_m"], rules["turn_deg"]), rules["turn_deg"])) - rules["shift_m"]) < 1e-15


@app.function
def test_start_penetration_rule():
    assert abs(start_penetration([0.0004, -0.0003, -0.0011]) - 0.0011) < 1e-15
    assert start_penetration([0.001, 0.002]) == 0.0
    assert start_penetration([]) == 0.0
    assert verdict(0.0049, 2.9, 0.0019) and not verdict(0.005, 0.0, 0.0) and not verdict(0.0, 3.0, 0.0)


@app.function
def test_measured_kitchen_is_consistent():
    # One free body: the stage result max_shift_m equals the shift of that body; the stable flag follows line 147.
    k = measured()
    r = settle_rules()
    assert k["max_shift_m"] == k["shift_m"]
    t = {"shift_m": k["thresholds"]["shift_m"], "turn_deg": k["thresholds"]["turn_deg"],
         "penetration_m": k["thresholds"]["start_penetration_m"]}
    assert t == {key: r[key] for key in t}
    assert k["stable"] == k["all_stable"] == verdict(k["shift_m"], k["turn_deg"], k["start_penetration_m"], r)
    assert settle_steps(k["seconds"], k["timestep"]) == settle_steps(r["seconds"], r["timestep"]) == 2500
    assert max(kitchen_shares().values()) < 0.01


@app.function
def test_quiz_answers():
    q = axis_angle_quat((0.0, 0.0, 1.0), math.pi / 2)
    assert np.allclose(np.round(q, 3), [0.707, 0.0, 0.0, 0.707])
    assert abs(float(chord(0.1, 60.0)) - 0.1) < 1e-12 and round(0.1 * math.pi / 3, 3) == 0.105
    assert settle_steps(5.0, 0.002) == 2500
    assert abs(drift_limits(10.0, 0.005)["a"] / drift_limits(5.0, 0.005)["a"] - 0.25) < 1e-12
    assert abs(turn_angle(turned_quat(0.0, 200.0, 0.0), start_quat(0.0)) - 160.0) < 1e-9
    assert abs(turn_angle(turned_quat(90.0, 40.0, 30.0), start_quat(90.0))
               - turn_angle(turned_quat(0.0, 40.0, 30.0), start_quat(0.0))) < 1e-9
    d = float(chord(0.15, 2.5))
    assert round(1000 * d, 1) == 6.5 and not verdict(d, 2.5, 0.0) and 2.5 < settle_rules()["turn_deg"]
    assert abs(start_penetration([0.0004, -0.0003, -0.0011]) - 0.0011) < 1e-15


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    _r = settle_rules()
    mo.md(rf"""
    # The settle test: 5 s of physics as a scene check

    The export stage loads its own `scene.xml` into MuJoCo and lets gravity act for {_r["seconds"]:g} s.
    A scene with a floating, sinking or tipping object fails here, before any robot touches it.
    Each free body gets three numbers: its shift, its turn and its start depth inside another body.

    | Where this idea lives in the repository | File |
    |---|---|
    | The settle check and its three thresholds | [`real2sim2real/plugins/export.py`](../../real2sim2real/plugins/export.py), lines 23 to 26 and 124 to 150 |
    | Time step of the exported scene | [`real2sim2real/plugins/export.py`](../../real2sim2real/plugins/export.py), line 104 |
    | Bottom of a scanned object placed on its support | [`real2sim2real/plugins/segment_assets.py`](../../real2sim2real/plugins/segment_assets.py), lines 158 to 167 |
    | Test: the truth scene settles | [`real2sim2real/tests/test_export_audit.py`](../../real2sim2real/tests/test_export_audit.py), lines 24 to 28 |
    | Settle report of the public kitchen scan | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json), key `settle` |

    Section 3 of [Physics: mass from density, inertia, and the settle test](08_physics_mass_settle.py) says when a body slides or tips.
    This notebook explains how the check measures. The free joint and the quaternion order are in [MJCF and URDF export](42_mjcf_urdf_export.py).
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
            Read the map from the top. An arrow means: the lower box needs the upper box.
            The bottom box is the goal of this notebook.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _r = settle_rules()
    _n = settle_steps(_r["seconds"], _r["timestep"])
    _lim = drift_limits(_r["seconds"], _r["shift_m"])
    mo.md(rf"""
    ## 1. Five seconds are {_n} steps

    How long must the check run? A body that creeps slowly needs time to show its motion.
    The export runs `mj_step` {_n} times: {_r["seconds"]:g} s divided by the time step {_r["timestep"]:g} s (export.py, lines 104 and 138).
    The code rounds the quotient. A plain cut would fail on a quotient such as 0.3 / 0.1, which lands a hair below 3.

    Which slow motion does the shift limit of {1000 * _r["shift_m"]:g} mm still catch? Take a body at constant speed $v$.
    It moves $v\,T$, so the check catches $v > s_{{\max}} / T = {1000 * _lim["v"]:g}$ mm/s.
    Take a body that starts at rest with a constant acceleration $a$ (T1). It covers $a\,T^2/2$.
    The check catches $a > 2\,s_{{\max}} / T^2 = {1000 * _lim["a"]:.2g}$ mm/s².
    Drag the numbers: the plot shows the distance of a creeping body over twice the test time.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    creep = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"N &= \note{T}{\tangle{T}}\ \text{s}\ \big/\ \note{dt}{\tangle{dt}}\ \text{s} \\[4pt]"
                r"s(T) &= \tfrac{1}{2}\,\note{a}{\tangle{a}}\,\tfrac{\text{mm}}{\text{s}^2} \cdot T^2"
                r"\ \ \text{vs.}\ \ \note{smax}{\tangle{smax}}\ \text{mm}"
                r"\end{aligned}"
            ),
            parameters={
                "T": {"value": 5.0, "min_value": 0.5, "max_value": 20, "step": 0.5, "digits": 1, "color": MODEL},
                "dt": {"value": 0.002, "min_value": 0.0005, "max_value": 0.01, "step": 0.0005, "digits": 4, "color": MODEL},
                "a": {"value": 0.2, "min_value": 0.01, "max_value": 5, "step": 0.01, "digits": 2, "color": STATE},
                "smax": {"value": 5.0, "min_value": 0.5, "max_value": 20, "step": 0.5, "digits": 1, "color": MODEL},
            },
            notes={
                "T": "how long gravity acts",
                "dt": "time step of the scene",
                "a": "acceleration of a creeping body",
                "smax": "shift threshold",
            },
            theme="light",
        )
    )
    return (creep,)


@app.cell(hide_code=True)
def _(ObservablePlot, creep, mo):
    _v, _v0 = creep.values, creep.committed_values
    creep_steps = settle_steps(_v["T"], _v["dt"])
    creep_lim = drift_limits(_v["T"], _v["smax"])
    creep_end = float(drift_shift(_v["a"], _v["T"]))
    creep_cross = math.sqrt(2.0 * _v["smax"] / _v["a"])
    _ts = np.linspace(0.0, 2.0 * _v["T"], 161)
    _rows = [{"t": float(_t), "s": float(_s)} for _t, _s in zip(_ts, drift_shift(_v["a"], _ts))]
    _ts0 = np.linspace(0.0, 2.0 * _v0["T"], 161)
    _before = [{"t": float(_t), "s": float(_s)} for _t, _s in zip(_ts0, drift_shift(_v0["a"], _ts0))]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { grid: true, label: "distance from the start (mm)", domain: [0, Math.max(2 * smax, send * 1.05)] },
            x: { label: "time (s)" },
            marks: [
                Plot.rectX([{ x1: tend, x2: 2 * tend }], { x1: "x1", x2: "x2", fill: "#eeeeee" }),
                Plot.ruleY([smax], { stroke: "#6f5cbd", strokeDasharray: "6,4", strokeWidth: 2 }),
                Plot.ruleX([tend], { stroke: "#444444" }),
                Plot.line(before, { x: "t", y: "s", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "s", stroke: "#246bce", strokeWidth: 2 }),
                Plot.text([{ x: 1.5 * tend, y: 1.9 * smax }], { x: "x", y: "y", text: () => "after the test", fill: "#444444" }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "smax": _v["smax"], "tend": _v["T"],
                   "send": float(drift_shift(_v["a"], 2.0 * _v["T"]))},
        width=620,
        height=280,
    )
    _seen = "catches" if creep_end > _v["smax"] else "misses"
    mo.vstack(
        [
            creep,
            _plot,
            mo.md(
                rf"""
                $N = {creep_steps}$ steps. In $T$ the body covers ${creep_end:.3g}$ mm, so the check {_seen} it.
                It crosses the threshold after ${creep_cross:.2f}$ s. Limits for this $T$: $v^* = {creep_lim["v"]:.3g}$ mm/s and $a^* = {creep_lim["a"]:.3g}$ mm/s².
                Blue: the creeping body. Purple dashed: the threshold. Gray area: time after the test ends.
                The dashed gray curve is the body before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return creep_cross, creep_end, creep_lim


@app.cell(hide_code=True)
def _(creep, creep_cross, creep_end, creep_lim, mo):
    _v = creep.values
    _g = 1000.0 * settle_rules()["gravity"]  # mm/s^2
    mo.md(rf"""
    **Analogy.** A clock hand moves too slowly to see in one second. Watch it for a minute and you see it move.
    The settle check watches each body for {_v["T"]:g} s.

    **Do.** Predict first, then drag to check:

    1. Find the acceleration $a$ at which the blue curve touches the threshold at the end of the test.
    2. Double $T$. How does the limit $a^*$ change?
    3. Change $\Delta t$ alone. Does the verdict change, or only the number of steps?

    **Observe.** The limit acceleration is now {creep_lim["a"]:.3g} mm/s², or {100 * creep_lim["a"] / _g:.2g} % of gravity.
    Your body ends at {creep_end:.3g} mm and needs {creep_cross:.2f} s to reach the threshold.
    A creep slower than the limit passes the check. The motion of a real object over minutes stays untested.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_steps = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_steps])
    return (check_steps,)


@app.cell(hide_code=True)
def _(check_steps, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_steps.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    ## 2. The turn angle from two quaternions

    The check stores the orientation $q_0$ of each free body before the first step and $q$ after the last.
    MuJoCo keeps both as unit quaternions $(w, x, y, z)$ (T2).
    How far did the body turn? Line 144 of export.py answers with one dot product:
    $\theta = 2 \arccos \min(1, \lvert q \cdot q_0 \rvert)$.

    Why does a dot product give an angle? The turn from $q_0$ to $q$ is $r = q_0^{{-1}} \otimes q$.
    Its first number $w$ equals $q_0 \cdot q$, and $w = \cos(\theta/2)$ by T2.
    Why the absolute value? $q$ and $-q$ are one orientation (T2). A body that turns once around comes back as $-q$.
    Why the `min(1, ...)`? Rounding can push the dot product of two unit quaternions a hair above 1. There arccos fails.
    The angle of the turn also follows from the rotation matrices: $\cos\theta = (\operatorname{{tr}}(R_0^{{\top}} R) - 1)/2$.
    In the widget below, the axis of $r$ tilts by $\alpha$ from the vertical.
    MuJoCo's free joint stores its quaternion in world axes ([overview.rst, lines 958 to 959]({mujoco_doc("doc/overview.rst", 958, 959)})).
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    tilt = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"q_0 &= \text{yaw}\big(\note{psi}{\tangle{psi}}^{\circ}\big),\quad"
                r" q = q_0 \otimes \text{turn}\big(\note{th}{\tangle{th}}^{\circ}\big) \\[4pt]"
                r"\theta &= 2 \arccos \min\big(1, \lvert q \cdot q_0 \rvert\big),\ \ "
                r"\alpha = \note{al}{\tangle{al}}^{\circ}"
                r"\end{aligned}"
            ),
            parameters={
                "psi": {"value": 30, "min_value": -180, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
                "th": {"value": 40, "min_value": 0, "max_value": 360, "step": 1, "digits": 0, "color": STATE},
                "al": {"value": 30, "min_value": 0, "max_value": 90, "step": 1, "digits": 0, "color": STATE},
            },
            notes={
                "psi": "start yaw of the body",
                "th": "true turn during the test",
                "al": "tilt of the turn axis",
            },
            theme="light",
        )
    )
    return (tilt,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tilt):
    _v, _v0 = tilt.values, tilt.committed_values
    _q0 = start_quat(_v["psi"])
    _q = turned_quat(_v["psi"], _v["th"], _v["al"])
    tilt_code = turn_angle(_q, _q0)
    tilt_signed = turn_angle_signed(_q, _q0)
    tilt_matrix = matrix_angle(quat_matrix(_q), quat_matrix(_q0))
    _rows = []
    for _th in range(0, 361, 3):
        _qq = turned_quat(_v["psi"], float(_th), _v["al"])
        _rows += [{"true": _th, "angle": turn_angle(_qq, _q0), "rule": "line 144: with the absolute value"},
                  {"true": _th, "angle": turn_angle_signed(_qq, _q0), "rule": "without the absolute value"}]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["line 144: with the absolute value", "without the absolute value"],
                     range: ["#246bce", "#b45b1b"] },
            y: { grid: true, label: "reported angle (degrees)", domain: [0, 360] },
            x: { label: "true turn θ (degrees)", domain: [0, 360] },
            marks: [
                Plot.ruleY([3], { stroke: "#6f5cbd", strokeDasharray: "6,4" }),
                Plot.ruleX([before], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { filter: (d) => d.rule !== "line 144: with the absolute value",
                                  x: "true", y: "angle", stroke: "rule", strokeWidth: 2, strokeDasharray: "5,3" }),
                Plot.line(rows, { filter: (d) => d.rule === "line 144: with the absolute value",
                                  x: "true", y: "angle", stroke: "rule", strokeWidth: 2.5 }),
                Plot.dot([{ x: th, y: code }], { x: "x", y: "y", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "th": _v["th"], "code": tilt_code, "before": _v0["th"]},
        width=620,
        height=300,
    )
    _f = lambda q: ", ".join(f"{x:.3f}" for x in q)  # noqa: E731
    mo.vstack(
        [
            tilt,
            _plot,
            mo.md(
                rf"""
                $q_0 = ({_f(_q0)})$ and $q = ({_f(_q)})$. Their dot product is ${float(np.dot(_q, _q0)):.4f}$.
                Line 144 reports $\theta = {tilt_code:.2f}°$; the rotation matrices give ${tilt_matrix:.2f}°$.
                Without the absolute value the formula gives ${tilt_signed:.2f}°$.
                Blue: the code. Orange dashed: without the absolute value. Purple dashed: the turn threshold.
                The dashed gray line marks $\theta$ before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return tilt_code, tilt_signed


@app.cell(hide_code=True)
def _(mo, tilt, tilt_code, tilt_signed):
    _v = tilt.values
    _k = measured()
    mo.md(rf"""
    **Analogy.** Two compass readings, 350° and 10°, differ by 20°, not by 340°.
    The code measures the short way round, as you do on a compass.

    **Do.** Predict first, then drag to check:

    1. Drag the start yaw $\psi$. Does the reported angle change?
    2. Drag $\theta$ past 180°. What does line 144 report at 200°?
    3. Drag the tilt $\alpha$. Which numbers change, and which stay?

    **Observe.** With your true turn of {_v["th"]:g}°, the code reports {tilt_code:.2f}° and the signed formula {tilt_signed:.2f}°.
    The smallest nonzero angle that arccos can return in double precision is {acos_floor_deg():.2g}°.
    The kitchen bulldozer turned {_k["turn_deg"]:.2g}°, about {_k["turn_deg"] / acos_floor_deg():.0f} times that floor.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_turn = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_turn])
    return (check_turn,)


@app.cell(hide_code=True)
def _(check_turn, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_turn.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _r = settle_rules()
    _k = measured()
    _s = kitchen_shares()
    mo.md(rf"""
    ## 3. Start penetration, and three thresholds judge each body

    Sections 1 and 2 measure motion. One more failure hides before the first step: a body that starts inside another one.
    The check calls `mj_forward` once, then reads the distance of every contact (export.py, lines 129 to 134).
    MuJoCo gives an overlap a negative distance (T3,
    [computation/index.rst, lines 885 to 886]({mujoco_doc("doc/computation/index.rst", 885, 886)})).
    The start penetration of a body is minus its most negative distance, else 0 (line 145).
    Why care? The contact pushes an overlapping body out in the first steps.
    [MuJoCo soft contact](40_mujoco_soft_contact.py) explains that push.

    The check measures the shift at the body origin, `xpos` (lines 136 and 143), not at the centre of mass.
    A turn alone therefore also moves the origin (T4). Line 147 marks a body as stable only if all three values stay strictly below their thresholds:

    | Threshold (export.py, lines 24 to 26) | Value | A body that fails it | Kitchen bulldozer | Share of the threshold |
    |---|---|---|---|---|
    | shift of the body origin | {1000 * _r["shift_m"]:g} mm | slides, falls or drifts | {1e6 * _k["shift_m"]:.2f} µm | {100 * _s["shift"]:.3f} % |
    | turn angle | {_r["turn_deg"]:g}° | tips, rocks or spins | {_k["turn_deg"]:.4f}° | {100 * _s["turn"]:.3f} % |
    | start penetration | {1000 * _r["penetration_m"]:g} mm | starts inside another body | {1e6 * _k["start_penetration_m"]:.2f} µm | {100 * _s["penetration"]:.4f} % |

    The kitchen bulldozer starts almost exactly on the table. The assets stage puts the bottom of its hull on the support plane
    (segment_assets.py, lines 161 to 167).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    pivot = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"d &= 2\,\note{r}{\tangle{r}}\ \text{m} \cdot \sin\frac{\note{th}{\tangle{th}}^{\circ}}{2} \\[4pt]"
                r"r^{*} &= \frac{s_{\max}}{2 \sin(\theta_{\max}/2)}"
                r"\end{aligned}"
            ),
            parameters={
                "r": {"value": 0.1, "min_value": 0.0, "max_value": 0.3, "step": 0.005, "digits": 3, "color": MODEL},
                "th": {"value": 2.5, "min_value": 0.0, "max_value": 10, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={
                "r": "body origin to the turn axis",
                "th": "turn during the test",
            },
            theme="light",
        )
    )
    return (pivot,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pivot):
    _v, _v0 = pivot.values, pivot.committed_values
    _r = settle_rules()
    pivot_d = float(chord(_v["r"], _v["th"]))
    pivot_rstar = critical_radius(_r["shift_m"], _r["turn_deg"])
    _rs = np.linspace(0.0, 0.3, 61)
    _rows = [{"r": float(_x), "d": 1000 * float(_d)} for _x, _d in zip(_rs, chord(_rs, _v["th"]))]
    _before = [{"r": float(_x), "d": 1000 * float(_d)} for _x, _d in zip(_rs, chord(_rs, _v0["th"]))]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { grid: true, label: "move of the body origin (mm)", domain: [0, Math.max(12, dmax)] },
            x: { label: "distance of the origin from the turn axis (m)" },
            marks: [
                Plot.ruleY([smax], { stroke: "#6f5cbd", strokeDasharray: "6,4", strokeWidth: 2 }),
                Plot.ruleX([rstar], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "r", y: "d", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "r", y: "d", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot([{ r: r, d: d }], { x: "r", y: "d", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "smax": 1000 * _r["shift_m"], "rstar": pivot_rstar,
                   "r": _v["r"], "d": 1000 * pivot_d, "dmax": 1000 * float(chord(0.3, _v["th"]))},
        width=420,
        height=280,
    )
    _s = kitchen_shares()
    _share_rows = [{"test": "shift", "share": 100 * _s["shift"]}, {"test": "turn", "share": 100 * _s["turn"]},
                   {"test": "start penetration", "share": 100 * _s["penetration"]}]
    _kitchen = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 110,
            x: { type: "log", domain: [1e-3, 200], grid: true, label: "kitchen value, % of threshold",
                 ticks: [0.001, 0.01, 0.1, 1, 10, 100], tickFormat: (d) => `${d}` },
            y: { label: null, domain: ["shift", "turn", "start penetration"] },
            marks: [
                Plot.ruleX([100], { stroke: "#6f5cbd", strokeDasharray: "6,4", strokeWidth: 2 }),
                Plot.link(rows, { x1: 1e-3, x2: "share", y1: "test", y2: "test", stroke: "#444444" }),
                Plot.dot(rows, { x: "share", y: "test", fill: "#444444", r: 5 }),
            ],
        })
        """,
        variables={"rows": _share_rows},
        width=300,
        height=280,
    )
    _shift_ok = pivot_d < _r["shift_m"]
    _turn_ok = _v["th"] < _r["turn_deg"]
    mo.vstack(
        [
            pivot,
            mo.hstack([_plot, _kitchen], justify="start", gap=1),
            mo.md(
                rf"""
                The origin moves $d = {1000 * pivot_d:.2f}$ mm: the shift test {"passes" if _shift_ok else "fails"},
                the turn test {"passes" if _turn_ok else "fails"}. At the turn threshold, an origin farther than
                $r^* = {1000 * pivot_rstar:.1f}$ mm from the axis fails the shift test first (dotted line).
                Left, blue: the move for your turn; dashed gray: before your last drag. Right: the kitchen values on a log scale.
                """
            ),
        ],
        gap=0.6,
    )
    return pivot_d, pivot_rstar


@app.cell(hide_code=True)
def _(mo, pivot, pivot_d, pivot_rstar):
    _v = pivot.values
    _r = settle_rules()
    _verdict = verdict(pivot_d, _v["th"], 0.0)
    mo.md(rf"""
    **Analogy.** Open a door by a small angle. The handle moves a little, but the far edge moves more.
    The settle check watches the body origin, so a turn far from the origin counts as a shift too.

    **Do.** Predict first, then drag to check:

    1. Set $\theta$ to {_r["turn_deg"]:g}°. At which $r$ does the blue curve meet the shift threshold?
    2. Keep $\theta$ at 2.5° and drag $r$ up. When does the shift test fail?
    3. Set $r$ to 0. What does the body do that only the turn test sees?

    **Observe.** Now $d = {1000 * pivot_d:.2f}$ mm. With no start penetration, the body is {"stable" if _verdict else "not stable"} by line 147.
    The critical distance $r^* = {1000 * pivot_rstar:.1f}$ mm comes from both thresholds alone.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_thresholds = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_thresholds])
    return (check_thresholds,)


@app.cell(hide_code=True)
def _(check_thresholds, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_thresholds.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the smallest acceleration that the check sees": mo.md(rf"""
            Why a limit at all? The check watches for a fixed time, so a slow enough motion stays below the threshold.
            A body that starts at rest with a constant acceleration $a$ covers $a\,T^2/2$ (T1).
            The check fails it when $a\,T^2/2 \ge s_{{\max}}$, so for $a \ge 2\,s_{{\max}}/T^2$.
            A body at constant speed $v$ covers $v\,T$ and fails for $v \ge s_{{\max}}/T$.
            `test_drift_limit_by_simulation` steps a body with $a^*$ through the {settle_steps(5.0, 0.002)} steps.
            Semi-implicit Euler overshoots $a\,T^2/2$ by $a\,T\,\Delta t/2$, a relative error of $\Delta t/T$.
            """),
            "Derivation: the turn angle from a dot product": mo.md(r"""
            Why a product of quaternions? The turn $r$ that carries $q_0$ to $q$ solves $q = q_0 \otimes r$, so $r = q_0^{-1} \otimes q$.
            For a unit quaternion the inverse is the conjugate $(w_0, -x_0, -y_0, -z_0)$.
            The first number of the Hamilton product is then $w_0 w + x_0 x + y_0 y + z_0 z = q_0 \cdot q$.
            Why does that give the angle? T2 says this first number is $\cos(\theta/2)$, so $\theta = 2\arccos(q_0 \cdot q)$.
            Why the absolute value? $-q$ is the same orientation (T2) and flips the sign of the dot product.
            With $\lvert q_0 \cdot q \rvert$ the formula returns the smallest angle, between 0° and 180°.
            `test_turn_angle_matches_the_matrix_angle` checks it against $\cos\theta = (\operatorname{tr}(R_0^{\top}R) - 1)/2$.
            `test_clamp_and_arccos_floor` shows a dot product above 1 and the floor of arccos near 1.
            """),
            "Derivation: the chord of a turn": mo.md(r"""
            Why does a turn move the origin? The origin keeps its distance $r$ from the turn axis.
            It moves on a circle and ends at the angle $\theta$ from its start.
            The start, the end and the circle centre form a triangle. Two of its sides are $r$, with the angle $\theta$ between them.
            Split it in half: each half has the angle $\theta/2$ and the side $r$. The base is $2 r \sin(\theta/2)$ (T4).
            Set the base equal to $s_{\max}$ and $\theta$ to $\theta_{\max}$: $r^* = s_{\max} / (2\sin(\theta_{\max}/2))$.
            `test_chord_by_turning_a_point` turns seeded points with the quaternion matrix and measures the move.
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

            **Teach back.** A body spins once around its vertical axis and ends in its start pose. MuJoCo then holds $-q_0$.
            Explain what line 144 reports and what the formula would report without the absolute value.
            """),
            mo.accordion({"Answer": mo.md(r"""
            $-q_0$ is the same orientation (T2). The dot product is $-1$, and line 144 takes $\lvert -1 \rvert = 1$: the turn is 0°.
            Without the absolute value, $2\arccos(-1) = 360°$, and the check would fail a body that ends where it started.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and its first derivation.
            Then read export.py, lines 124 to 150, line by line.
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
