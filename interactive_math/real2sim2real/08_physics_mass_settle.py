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
def sci(x, digits=3):
    """x as LaTeX text: mantissa times a power of ten."""
    mantissa, exponent = f"{x:.{digits}e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


@app.function
def materials():
    """The material table of plugins/segment_assets.py, MATERIALS: words, density in kg/m3, friction."""
    return [
        ("metal_container", ("tin", "can"), 450.0, 0.6),
        ("ceramic_cup", ("mug", "cup"), 600.0, 0.8),
        ("cardboard", ("box", "carton"), 250.0, 0.7),
        ("wood", ("block", "table", "board"), 600.0, 0.7),
        ("plastic_toy", ("lego", "toy", "plastic"), 200.0, 0.5),
    ]


@app.function
def material_of(label):
    """(material, density, friction) as physics_table of segment_assets.py chooses it.

    The first table entry with a word of the lower-case label wins (also as a plural with s). No match: density 500, friction 0.7.
    """
    text = label.lower().replace("_", " ").split()
    for name, words, density, mu in materials():
        if any(w in text or w + "s" in text for w in words):
            return name, density, mu
    return "unknown", 500.0, 0.7


@app.function
def tin_truth():
    """The tea tin of the synthetic scene, fixtures/tabletop.py, OBJECTS: radius, half height in m, mass in kg, friction."""
    return {"r": 0.035, "half_h": 0.06, "mass": 0.25, "mu": 0.8}


@app.function
def cylinder_volume(r, h):
    """Volume of a solid cylinder of radius r and height h."""
    return math.pi * r * r * h


@app.function
def mass_estimate(density, overfill, volume):
    """physics_table (segment_assets.py): mass = density x hull volume, with a hull (1 + overfill) times too big."""
    return density * (1.0 + overfill) * volume


@app.function
def cylinder_inertia(m, r, h):
    """Principal moments of a uniform solid cylinder about its centre of mass: (I_axis, I_tumble)."""
    return m * r * r / 2.0, m * (3.0 * r * r + h * h) / 12.0


@app.function
def sampled_inertia(m, r, h, n, seed):
    """Inertia of the same cylinder from n seeded uniform points: I = sum m_i (|p|^2 E - p p^T). Returns (I_axis, I_tumble)."""
    rng = np.random.default_rng(seed)
    rad = r * np.sqrt(rng.uniform(0.0, 1.0, n))
    ang = rng.uniform(0.0, 2.0 * math.pi, n)
    p = np.stack([rad * np.cos(ang), rad * np.sin(ang), rng.uniform(-h / 2.0, h / 2.0, n)], axis=1)
    w = m / n
    inertia = w * (np.sum(p * p) * np.eye(3) - p.T @ p)
    return float(inertia[2, 2]), float(0.5 * (inertia[0, 0] + inertia[1, 1]))


@app.function
def limit_angles(mu, half_width, com_height):
    """Tilt angles in degrees where an object starts to slide (tan = mu) and to tip (tan = half width / COM height)."""
    return math.degrees(math.atan(mu)), math.degrees(math.atan(half_width / com_height))


@app.function
def tilt_verdict(theta_deg, mu, half_width, com_height):
    """What a slow tilt to theta does to the object: 'stays', 'slides', 'tips' or 'slides and tips'."""
    t = math.tan(math.radians(theta_deg))
    slide, tip = t > mu, t > half_width / com_height
    return {(False, False): "stays", (True, False): "slides", (False, True): "tips", (True, True): "slides and tips"}[(slide, tip)]


@app.function
def side_view(theta_deg, half_width, com_height):
    """Side view of an object on a support tilted by theta: polygon, centre of mass, downhill edge, plumb foot."""
    th = math.radians(theta_deg)
    u = np.array([math.cos(th), -math.sin(th)])   # along the support, downhill to the right
    n = np.array([math.sin(th), math.cos(th)])    # support normal
    corners = [-half_width * u, half_width * u, half_width * u + 2 * com_height * n, -half_width * u + 2 * com_height * n]
    com = com_height * n
    foot_y = -com[0] * math.tan(th)                # the support line is y = -x tan(theta)
    return {"poly": [*corners, corners[0]], "com": com, "edge": half_width * u, "foot": np.array([com[0], foot_y])}


@app.function
def export_constants():
    """Settle thresholds of plugins/export.py: SETTLE_SECONDS, MAX_SHIFT_M, MAX_TURN_DEG, MAX_START_PENETRATION_M."""
    return {"seconds": 5.0, "shift_m": 0.005, "turn_deg": 3.0, "start_penetration_m": 0.002}


@app.function
def measured():
    """Measured numbers of the benchmark. Each comment names the results file and the key."""
    return {
        "tin_mass_kg": 0.25,          # results/tidybot_grip_bench.json rows[*].mass_kg
        "tin_weight_N": 2.4525,       # results/tidybot_grip_bench.json rows[*].weight_N
        "dozer_volume_m3": 0.007335,  # results/public_scan_kitchen.json assets[1].volume_m3 (lego_bulldozer)
        "shift_m": 5.26e-6,           # results/public_scan_kitchen.json settle.bodies[0].shift_m
        "turn_deg": 0.0011,           # results/public_scan_kitchen.json settle.bodies[0].turn_deg
        "start_pen_m": 1.2e-7,        # results/public_scan_kitchen.json settle.bodies[0].start_penetration_m
        "limit_shift_m": 0.005,       # results/public_scan_kitchen.json settle.thresholds.shift_m
        "limit_turn_deg": 3.0,        # results/public_scan_kitchen.json settle.thresholds.turn_deg
        "limit_pen_m": 0.002,         # results/public_scan_kitchen.json settle.thresholds.start_penetration_m
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does the physics stage of real2sim2real get a mass without a scale?",
         "A word of the label picks a material and its density; mass = density x convex hull volume (segment_assets.py)."),
        ("A hull is 20 % bigger than the object. What happens to the mass estimate?",
         "It grows by 20 %: the mass is linear in the volume."),
        ("Give the inertia of a solid cylinder about its axis and about a tumble axis.",
         "m $r^{2}$ / 2 about the axis; m (3 $r^{2}$ + $h^{2}$) / 12 about an axis through the centre, across the cylinder."),
        ("Which code computes the inertia of an exported object, and with which assumption?",
         "plugins/export.py _inertia: trimesh on the collision parts, uniform density mass / volume."),
        ("When does an object on a support tilted by theta start to slide?",
         "When tan(theta) > mu: the needed friction m g sin(theta) exceeds mu m g cos(theta)."),
        ("When does it tip?",
         "When tan(theta) > a / c: the plumb line through the centre of mass passes the downhill edge."),
        ("Scale a body by s in every direction at the same density. What happens to mass, inertia and tip angle?",
         "Mass grows by $s^{3}$, inertia by $s^{5}$, and the tip angle stays: a / c does not change."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Mass is density times volume",
         r"A solid of uniform density $\rho$ and volume $V$ has the mass $m = \rho V$."),
        ("T2", "Inertia is an integral",
         r"The inertia tensor about a point is $I = \int \rho\,(\lVert p\rVert^2 E - p\,p^\top)\,dV$, with $p$ measured from that point."),
        ("T3", "Coulomb: friction has a ceiling",
         r"In the Coulomb model, a contact carries a tangential force of at most $\mu$ times its normal force."),
        ("T4", "Gravity acts at the centre",
         "Uniform gravity on a rigid body acts as one force m g at its centre of mass."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "Mass from label and hull", ["T1"]),
        ("I", "Inertia of a uniform solid", ["T1", "T2"]),
        ("S", "Slide when tan exceeds mu", ["T3", "T4"]),
        ("P", "Tip when weight passes edge", ["T4"]),
        ("G", "Numbers the simulator can trust", ["M", "I", "S", "P"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A solid cube has 0.1 m sides and density 500 kg/m3. What is its mass?",
         "0.5 kg", ["5 kg", "50 kg", "0.05 kg"],
         "The volume is 0.1 cubed = 0.001 m3, and 500 x 0.001 = 0.5 kg (T1). The answer 5 kg uses the area 0.01 m2. "
         "If volumes of hulls are new, read [assets and convex hulls](07_assets_convex.py) first."),
        ("footing", "A tin presses on a table with 3 N. The friction coefficient is 0.5. What is the largest friction force?",
         "1.5 N", ["3 N", "6 N", "0.5 N"],
         "Coulomb (T3): at most mu times the normal force, 0.5 x 3 = 1.5 N. The answer 6 N divides instead. "
         "The friction cone of MuJoCo is in [MuJoCo soft contact](40_mujoco_soft_contact.py), section 2."),
        (1, "The label is 'blue tea tin' and the hull volume is 0.0004 m3. What mass does physics_table give?",
         "0.18 kg", ["0.2 kg", "0.24 kg", "0.25 kg"],
         "The word 'tin' picks metal_container with 450 kg/m3, and 450 x 0.0004 = 0.18 kg. "
         "0.2 kg uses the default 500 kg/m3; 0.25 kg is the synthetic truth, which the table does not know."),
        (1, "The hull is 20 % bigger than the object. What happens to the mass estimate?",
         "It grows by 20 %", ["It stays the same", "It grows by 44 %", "It falls by 20 %"],
         "Mass is density times hull volume (T1), so it is linear in the volume. 44 % squares the error, as for an area."),
        (2, "A cylinder keeps its mass, and its radius doubles. What happens to its inertia about its axis?",
         "It grows 4 times", ["It doubles", "It stays the same", "It grows 8 times"],
         "I = m $r^{2}$ / 2: the radius enters squared. 8 times cubes the radius instead of squaring it."),
        (2, "Two tins have the same mass and radius. One is twice as tall. Which inertia changes?",
         "Only the tumble inertia", ["Only the axis inertia", "Both inertias", "Neither inertia"],
         "The height enters only m (3 $r^{2}$ + $h^{2}$) / 12. About the axis, each point keeps its distance from the axis."),
        (3, "An object has mu 0.5, half width 5 cm and its centre of mass 5 cm high. The support tilts 20 degrees.",
         "It stays", ["It slides", "It tips", "It slides and tips"],
         "tan 20 degrees = 0.36. That is below mu = 0.5 and below a / c = 1, so both limits hold."),
        (3, "You make an object twice as tall at the same footprint and friction. Which limit angle falls?",
         "Only the tip angle", ["Only the slide angle", "Both angles", "Neither angle"],
         "The centre of mass rises, so a / c halves and the tip angle falls. The slide angle atan(mu) has no length in it."),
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
def test_label_lookup_follows_the_code():
    assert material_of("blue tea tin")[:2] == ("metal_container", 450.0)
    assert material_of("wooden table")[:2] == ("wood", 600.0)
    assert material_of("yellow lego bulldozer")[:2] == ("plastic_toy", 200.0)
    assert material_of("plate")[:2] == ("unknown", 500.0)
    assert material_of("white candle")[:2] == ("unknown", 500.0)  # "can" inside "candle" does not count
    # The kitchen bulldozer: 200 kg/m3 x 0.007335 m3.
    assert abs(mass_estimate(200.0, 0.0, measured()["dozer_volume_m3"]) - 1.467) < 1e-9


@app.function
def test_inertia_matches_monte_carlo():
    # 400,000 uniform points: the relative standard error of each moment is below 0.2 %.
    # A 1.5 % tolerance is over 7 standard errors: a correct formula fails with p < 1e-12.
    m, r, h = 0.25, 0.035, 0.12
    axis, tumble = cylinder_inertia(m, r, h)
    s_axis, s_tumble = sampled_inertia(m, r, h, 400_000, seed=5)
    assert abs(s_axis / axis - 1.0) < 0.015 and abs(s_tumble / tumble - 1.0) < 0.015


@app.function
def test_axis_inertia_by_radial_grid():
    # I_axis = integral of rho rho_r^2 over the solid: rings of radius s carry the mass share 2 s ds / r^2.
    m, r = 0.25, 0.035
    s = np.linspace(0.0, r, 200_001)
    grid = np.trapezoid(m * s**2 * 2.0 * s / r**2, s)
    assert abs(grid - cylinder_inertia(m, r, 0.12)[0]) < 1e-12


@app.function
def test_48_sided_prism_is_within_the_export_test_tolerance():
    # The test of the export accepts 1.5 % for a 48-sided mesh of the tin.
    # Exact polar moment of a polygon from its triangles (0, p1, p2): area/6 (|p1|^2 + |p2|^2 + p1.p2).
    m, r, n = 0.25, 0.035, 48
    ang = 2.0 * math.pi * np.arange(n + 1) / n
    p = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)
    p1, p2 = p[:-1], p[1:]
    area = 0.5 * (p1[:, 0] * p2[:, 1] - p1[:, 1] * p2[:, 0])
    polar = area / 6.0 * (np.sum(p1**2, 1) + np.sum(p2**2, 1) + np.sum(p1 * p2, 1))
    prism = m * polar.sum() / area.sum()
    assert abs(prism / cylinder_inertia(m, r, 0.12)[0] - 1.0) < 0.015


@app.function
def test_slide_angle_by_force_balance():
    # The needed friction m g sin(theta) passes the ceiling mu m g cos(theta) at atan(mu).
    for mu in (0.3, 0.6, 0.8, 1.2):
        th = np.radians(np.linspace(0.0, 89.0, 89_001))
        first = np.degrees(th[np.argmax(np.sin(th) > mu * np.cos(th))])
        assert abs(first - limit_angles(mu, 1.0, 1.0)[0]) < 2e-3


@app.function
def test_tip_angle_by_torque_about_the_edge():
    # Gravity turns the body over the downhill edge once the centre of mass lies beyond it in x.
    for a, c in ((0.035, 0.06), (0.05, 0.05), (0.02, 0.1)):
        angles = np.linspace(0.0, 89.0, 8_901)
        over = [side_view(t, a, c)["com"][0] > side_view(t, a, c)["edge"][0] for t in angles]
        assert abs(angles[int(np.argmax(over))] - limit_angles(1.0, a, c)[1]) < 0.011


@app.function
def test_measured_numbers_agree():
    v = measured()
    assert abs(v["tin_mass_kg"] * 9.81 - v["tin_weight_N"]) < 1e-9
    assert abs(v["tin_mass_kg"] - tin_truth()["mass"]) < 1e-12
    c = export_constants()
    assert (v["limit_shift_m"], v["limit_turn_deg"], v["limit_pen_m"]) == (c["shift_m"], c["turn_deg"], c["start_penetration_m"])
    assert v["shift_m"] < v["limit_shift_m"] and v["turn_deg"] < v["limit_turn_deg"] and v["start_pen_m"] < v["limit_pen_m"]


@app.function
def test_quiz_answers():
    assert abs(500.0 * 0.1**3 - 0.5) < 1e-12
    assert abs(0.5 * 3.0 - 1.5) < 1e-12
    assert abs(mass_estimate(material_of("blue tea tin")[1], 0.0, 0.0004) - 0.18) < 1e-12
    assert abs(mass_estimate(450.0, 0.2, 1.0) / mass_estimate(450.0, 0.0, 1.0) - 1.2) < 1e-12
    assert abs(cylinder_inertia(1.0, 2.0, 1.0)[0] / cylinder_inertia(1.0, 1.0, 1.0)[0] - 4.0) < 1e-12
    a1, t1 = cylinder_inertia(1.0, 1.0, 1.0)
    a2, t2 = cylinder_inertia(1.0, 1.0, 2.0)
    assert a1 == a2 and t2 > t1
    assert tilt_verdict(20.0, 0.5, 0.05, 0.05) == "stays"
    s1, p1 = limit_angles(0.5, 0.05, 0.05)
    s2, p2 = limit_angles(0.5, 0.05, 0.10)
    assert s1 == s2 and p2 < p1
    # Teach back: scale 1.1 at the same density: mass x 1.33, inertia x 1.61, tip angle unchanged.
    m1, m2 = cylinder_volume(1.0, 1.0), cylinder_volume(1.1, 1.1)
    assert abs(m2 / m1 - 1.331) < 1e-12
    assert abs(cylinder_inertia(m2, 1.1, 1.1)[0] / cylinder_inertia(m1, 1.0, 1.0)[0] - 1.1**5) < 1e-12
    assert abs(limit_angles(0.5, 1.1, 1.1)[1] - limit_angles(0.5, 1.0, 1.0)[1]) < 1e-12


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Physics: mass from density, inertia, and the settle test

    A robot will lift a tin from the reconstructed table. The simulator needs the mass, the inertia and the friction of the tin.
    The photos show only its shape and a label. The physics stage turns a label word and a hull volume into these numbers.
    The export then asks one question: does each object stay put on its support?

    | Where this idea lives in the repository | File |
    |---|---|
    | Material table and mass, `MATERIALS` and function `physics_table` | [`real2sim2real/plugins/segment_assets.py`](../../real2sim2real/plugins/segment_assets.py) |
    | Inertia of the collision parts, function `_inertia` | [`real2sim2real/plugins/export.py`](../../real2sim2real/plugins/export.py) |
    | Settle thresholds and settle run, the constants from `SETTLE_SECONDS` on and function `settle` | [`real2sim2real/plugins/export.py`](../../real2sim2real/plugins/export.py) |
    | The tea tin of the synthetic scene, list `OBJECTS` | [`real2sim2real/fixtures/tabletop.py`](../../real2sim2real/fixtures/tabletop.py) |
    | Kitchen scan with its settle report | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json) |

    The previous stage is [assets and convex hulls](07_assets_convex.py). The settle measurement itself is in
    [the settle test](43_settle_test.py). The grasp that needs these numbers is in [a grasp by friction alone](09_friction_grasp.py).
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
    _t = tin_truth()
    mo.md(rf"""
    ## 1. Mass from a label word and the hull volume

    The simulator needs a mass, but no scale ever weighed the tin. What does the pipeline know?
    It knows a label from the segmentation stage and a convex hull from the asset stage.
    `physics_table` connects the two with a material table (T1). The first entry with a word of the label wins.
    That entry gives a density $\rho$. The mass is then $m = \rho\,V_\text{{hull}}$.
    The hull differs from the object: noisy points and the convex shape add volume, the overfill $o$.

    The synthetic tea tin is a cylinder: radius {_t["r"] * 100:.1f} cm, height {2 * _t["half_h"] * 100:.0f} cm, mass {_t["mass"]:.2f} kg.
    Its word "tin" picks the density of a metal container.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    mass_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"m &= \note{rho}{\tangle{rho}} \cdot (1 + \note{o}{\tangle{o}}) \cdot V_\text{tin}"
                r"\end{aligned}"
            ),
            parameters={
                "rho": {"value": 450.0, "min_value": 100.0, "max_value": 1200.0, "step": 10.0, "digits": 0, "color": MODEL},
                "o": {"value": 0.0, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={"rho": "density of the label's material, kg/m3", "o": "hull overfill: extra volume share"},
            theme="light",
        )
    )
    return (mass_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mass_widget, mo):
    _v, _v0 = mass_widget.values, mass_widget.committed_values
    _t = tin_truth()
    vol_tin = cylinder_volume(_t["r"], 2 * _t["half_h"])
    mass_now = mass_estimate(_v["rho"], _v["o"], vol_tin)
    _os = np.linspace(0.0, 1.0, 101)
    _rows = [{"o": float(o), "m": mass_estimate(_v["rho"], o, vol_tin)} for o in _os]
    _before = [{"o": float(o), "m": mass_estimate(_v0["rho"], o, vol_tin)} for o in _os]
    mass_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "hull overfill o", domain: [0, 1] },
            y: { label: "mass (kg)", grid: true, domain: [0, top] },
            marks: [
                Plot.ruleY([truth], { stroke: "#222222", strokeWidth: 1.5 }),
                Plot.text([{ o: 0.02, m: truth }], { x: "o", y: "m", text: () => "synthetic truth", dy: -8, textAnchor: "start" }),
                Plot.line(before, { x: "o", y: "m", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "o", y: "m", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot([now], { x: "o", y: "m", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "truth": _t["mass"], "now": {"o": _v["o"], "m": mass_now},
                   "top": 1.15 * max(0.5, max(r["m"] for r in _rows + _before))},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            mass_widget,
            mass_plot,
            mo.md(
                rf"""
                $V_\text{{tin}} = \pi r^2 h = {vol_tin * 1e6:.1f}\ \text{{cm}}^3$, so
                $m = {_v["rho"]:.0f} \cdot {1 + _v["o"]:.2f} \cdot {sci(vol_tin)} = {mass_now:.3f}$ kg.
                The truth is {_t["mass"]:.2f} kg: the error is {100 * (mass_now / _t["mass"] - 1):+.0f} %.
                Purple: mass against overfill. Black: the synthetic truth. Dashed gray: before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return mass_now, vol_tin


@app.cell(hide_code=True)
def _(mass_now, mass_widget, mo, vol_tin):
    _v = mass_widget.values
    _tin = mass_estimate(material_of("tea tin")[1], 0.0, vol_tin)
    _dozer = mass_estimate(material_of("yellow lego bulldozer")[1], 0.0, measured()["dozer_volume_m3"])
    mo.md(rf"""
    **Analogy.** You guess the weight of a closed parcel. You know its size and you read "books" on the label.
    You multiply the size by a typical book density. A parcel with extra padding fools the guess.

    **Do.** Predict first, then drag to check:

    1. Drag the overfill $o$ to 0.2. By how many percent does the mass grow?
    2. Find the density that hits the truth at $o = 0$.
    3. Set $o = 0.5$. Which density now hits the truth?

    **Observe.** Now $m = {mass_now:.3f}$ kg at $\rho = {_v["rho"]:.0f}$ and $o = {_v["o"]:.2f}$.
    The mass is linear in both numbers. With an exact hull, the table gives {_tin:.3f} kg for the tin.
    The truth is {tin_truth()["mass"]:.2f} kg, so the label word misses by {100 * (_tin / tin_truth()["mass"] - 1):+.0f} %.
    In the kitchen scan, "lego" picks 200 kg/m3. The bulldozer hull of {measured()["dozer_volume_m3"]:.6f} m3 then weighs {_dozer:.3f} kg.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_mass = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_mass])
    return (check_mass,)


@app.cell(hide_code=True)
def _(check_mass, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_mass.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Inertia of a uniform solid

    A mass alone does not say how the tin turns. When the hand rotates it, or when it starts to tip, the inertia decides.
    The inertia sums mass times squared distance over the body (T2). A uniform solid has the density $m / V$ everywhere (T1).
    `_inertia` in `export.py` does exactly this: trimesh joins the collision parts and spreads the mass evenly.
    For a cylinder the integral has a closed form. Points far from an axis count most.

    $$I_\text{axis} = \tfrac{1}{2} m r^2, \qquad I_\text{tumble} = \tfrac{1}{12} m\,(3 r^2 + h^2)$$
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    inertia_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"m &= \note{m}{\tangle{m}}\ \text{kg} \\"
                r"r &= \note{r}{\tangle{r}}\ \text{m},\quad h = \note{h}{\tangle{h}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 0.25, "min_value": 0.05, "max_value": 2.0, "step": 0.01, "digits": 2, "color": MODEL},
                "r": {"value": 0.035, "min_value": 0.01, "max_value": 0.1, "step": 0.001, "digits": 3, "color": MODEL},
                "h": {"value": 0.12, "min_value": 0.02, "max_value": 0.3, "step": 0.005, "digits": 3, "color": MODEL},
            },
            notes={"m": "mass of the solid", "r": "radius", "h": "height"},
            theme="light",
        )
    )
    return (inertia_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, inertia_widget, mo):
    _v = inertia_widget.values
    i_axis, i_tumble = cylinder_inertia(_v["m"], _v["r"], _v["h"])
    s_axis, s_tumble = sampled_inertia(_v["m"], _v["r"], _v["h"], 4000, seed=2)
    _hs = np.linspace(0.02, 0.3, 57)
    _rows = []
    for _h in _hs:
        _a, _b = cylinder_inertia(_v["m"], _v["r"], _h)
        _rows += [{"h": float(_h), "I": _a * 1e4, "axis": "about the axis"}, {"h": float(_h), "I": _b * 1e4, "axis": "tumble axis"}]
    _dots = [{"h": _v["h"], "I": s_axis * 1e4, "axis": "about the axis"}, {"h": _v["h"], "I": s_tumble * 1e4, "axis": "tumble axis"}]
    inertia_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["about the axis", "tumble axis"], range: ["#246bce", "#a23b78"] },
            x: { label: "height h (m)" },
            y: { label: "inertia (1e-4 kg m2)", grid: true, zero: true },
            marks: [
                Plot.line(rows, { x: "h", y: "I", stroke: "axis", strokeWidth: 2 }),
                Plot.dot(dots, { x: "h", y: "I", stroke: "#222222", fill: "axis", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "dots": _dots},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            inertia_widget,
            inertia_plot,
            mo.md(
                rf"""
                Closed form: $I_\text{{axis}} = {sci(i_axis)}$ and $I_\text{{tumble}} = {sci(i_tumble)}\ \text{{kg m}}^2$.
                From 4,000 seeded points: ${sci(s_axis)}$ and ${sci(s_tumble)}$.
                Lines: closed form against the height. Dots: the sampled solid at your height.
                """
            ),
        ],
        gap=0.6,
    )
    return i_axis, i_tumble


@app.cell(hide_code=True)
def _(i_axis, i_tumble, inertia_widget, mo):
    _v = inertia_widget.values
    _cross = math.sqrt(3.0) * _v["r"]
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Double $r$. How much does the axis inertia grow?
    2. Drag $h$ up and down. Which line moves?
    3. Find the height where both inertias are equal.

    **Observe.** The ratio $I_\text{{tumble}} / I_\text{{axis}}$ is now {i_tumble / i_axis:.2f}.
    The two lines cross at $h = \sqrt{{3}}\,r = {_cross:.3f}$ m. A taller tin is harder to tumble, not harder to spin.
    The export test accepts 1.5 % between a 48-sided mesh of the tin and $m r^2 / 2$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_inertia = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_inertia])
    return (check_inertia,)


@app.cell(hide_code=True)
def _(check_inertia, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_inertia.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Slide or tip: when does an object stay put?

    The metric stage finds up from a fitted plane, and a fitted plane carries some error.
    How much tilt can an object take before it moves? Two limits decide, and each comes from one truth.
    Gravity acts at the centre of mass (T4). Split it along and across the support.
    Friction can hold the part along the support up to $\mu$ times the part across it (T3).
    So the object slides when $\tan\theta > \mu$.
    It tips when the plumb line through the centre of mass passes the downhill edge: $\tan\theta > a / c$.
    Here $a$ is the half width and $c$ the height of the centre of mass.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    tilt_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\theta &= \note{th}{\tangle{theta}}^\circ,\quad \mu = \note{mu}{\tangle{mu}} \\"
                r"a &= \note{a}{\tangle{a}}\ \text{m},\quad c = \note{c}{\tangle{c}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "theta": {"value": 10.0, "min_value": 0.0, "max_value": 60.0, "step": 0.5, "digits": 1, "color": STATE},
                "mu": {"value": 0.6, "min_value": 0.05, "max_value": 1.5, "step": 0.05, "digits": 2, "color": MODEL},
                "a": {"value": 0.035, "min_value": 0.005, "max_value": 0.1, "step": 0.001, "digits": 3, "color": MODEL},
                "c": {"value": 0.06, "min_value": 0.01, "max_value": 0.15, "step": 0.001, "digits": 3, "color": MODEL},
            },
            notes={"th": "tilt of the support", "mu": "friction coefficient", "a": "half width of the footprint",
                   "c": "height of the centre of mass"},
            theme="light",
        )
    )
    return (tilt_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tilt_widget):
    _v = tilt_widget.values
    slide_deg, tip_deg = limit_angles(_v["mu"], _v["a"], _v["c"])
    verdict = tilt_verdict(_v["theta"], _v["mu"], _v["a"], _v["c"])
    _sv = side_view(_v["theta"], _v["a"], _v["c"])
    _span = 2.2 * max(_v["a"], 2 * _v["c"], 0.05)
    _th = math.radians(_v["theta"])
    _support = [{"x": float(s * math.cos(_th)), "y": float(-s * math.sin(_th))} for s in (-_span, _span)]
    _poly = [{"x": float(p[0]), "y": float(p[1])} for p in _sv["poly"]]
    _plumb = [{"x": float(_sv["com"][0]), "y": float(_sv["com"][1])}, {"x": float(_sv["foot"][0]), "y": float(_sv["foot"][1])}]
    _fill = {"stays": "#147a68", "slides": "#b45b1b", "tips": "#b45b1b", "slides and tips": "#b45b1b"}[verdict]
    tilt_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-span, span], label: "m" },
            y: { domain: [-span, span], label: "m" },
            marks: [
                Plot.line(support, { x: "x", y: "y", stroke: "#444444", strokeWidth: 3 }),
                Plot.line(poly, { x: "x", y: "y", stroke: fill, strokeWidth: 2, fill: fill, fillOpacity: 0.25 }),
                Plot.line(plumb, { x: "x", y: "y", stroke: "#222222", strokeDasharray: "4,4" }),
                Plot.dot([plumb[0]], { x: "x", y: "y", fill: "#222222", r: 5 }),
                Plot.dot([edge], { x: "x", y: "y", fill: "#6f5cbd", r: 5 }),
            ],
        })
        """,
        variables={"support": _support, "poly": _poly, "plumb": _plumb, "fill": _fill, "span": _span,
                   "edge": {"x": float(_sv["edge"][0]), "y": float(_sv["edge"][1])}},
        width=380,
        height=380,
    )
    mo.vstack(
        [
            tilt_widget,
            tilt_plot,
            mo.md(
                rf"""
                At $\theta = {_v["theta"]:.1f}^\circ$ the object **{verdict}**.
                Slide limit: $\arctan\mu = {slide_deg:.1f}^\circ$. Tip limit: $\arctan(a/c) = {tip_deg:.1f}^\circ$.
                Here $\tan\theta = {math.tan(math.radians(_v["theta"])):.3f}$, $\mu = {_v["mu"]:.2f}$ and $a/c = {_v["a"] / _v["c"]:.3f}$.
                Black dot: centre of mass, with its plumb line. Purple dot: the downhill edge.
                Green fill: the object stays. Orange fill: it moves.
                """
            ),
        ],
        gap=0.6,
    )
    return slide_deg, tip_deg


@app.cell(hide_code=True)
def _(mo, slide_deg, tip_deg):
    _t = tin_truth()
    _s_table, _p_tin = limit_angles(material_of("tea tin")[2], _t["r"], _t["half_h"])
    _s_truth = limit_angles(_t["mu"], 1.0, 1.0)[0]
    _v, _c = measured(), export_constants()
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Raise $\theta$ slowly. Which limit does the tea tin hit first?
    2. Make the object twice as tall ($c$ doubled). Which limit angle moves?
    3. Set $\mu = 1.5$. Can the object still slide before it tips?

    **Observe.** Now the slide limit is {slide_deg:.1f} degrees and the tip limit is {tip_deg:.1f} degrees.
    The tea tin tips at {_p_tin:.1f} degrees. With the table friction 0.6 it would slide at {_s_table:.1f} degrees.
    With its synthetic friction {_t["mu"]:.1f} it would slide at {_s_truth:.1f} degrees.
    The settle test of [notebook 43](43_settle_test.py) runs MuJoCo for {_c["seconds"]:.0f} s on the real meshes.
    It passes below {_c["shift_m"] * 1000:.0f} mm shift, {_c["turn_deg"]:.0f} degrees turn and {_c["start_penetration_m"] * 1000:.0f} mm start penetration.
    The kitchen bulldozer moved {_v["shift_m"] * 1e6:.2f} micrometres and turned {_v["turn_deg"]:.4f} degrees.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_tilt = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_tilt])
    return (check_tilt,)


@app.cell(hide_code=True)
def _(check_tilt, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_tilt.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the inertia of a solid cylinder": mo.md(r"""
            Why an integral? The inertia adds mass times squared distance over every bit of the body (T2).
            Take the axis $z$. A thin ring of radius $s$ and width $ds$ holds the mass share $2 s\,ds / r^2$ (T1).
            Each of its points lies at distance $s$ from the axis. So

            $$I_\text{axis} = \int_0^r m\,s^2\,\frac{2 s}{r^2}\,ds = \tfrac{1}{2} m r^2.$$

            Why split the tumble axis? The squared distance to the $x$ axis is $y^2 + z^2$.
            The $y^2$ part is half of the axis integral, $\tfrac{1}{4} m r^2$, by symmetry of $x$ and $y$.
            The $z^2$ part is the variance of a uniform height on $[-h/2, h/2]$, times $m$: $\tfrac{1}{12} m h^2$.
            Their sum is $\tfrac{1}{12} m (3 r^2 + h^2)$.
            `test_axis_inertia_by_radial_grid` and `test_inertia_matches_monte_carlo` check both moments.
            """),
            "Derivation: the slide limit": mo.md(r"""
            Why split the weight? The contact can push only across the support and rub only along it.
            Gravity $m g$ acts at the centre of mass (T4). On a tilt $\theta$ it has the part $m g \cos\theta$ across the support.
            It has the part $m g \sin\theta$ along it. At rest the contact must cancel both.
            Coulomb (T3) allows a friction force of at most $\mu\,m g \cos\theta$.
            So the object holds while $m g \sin\theta \le \mu\,m g\cos\theta$, that is $\tan\theta \le \mu$.
            The mass cancels: a heavy and a light tin slide at the same angle. `test_slide_angle_by_force_balance` checks it.
            """),
            "Derivation: the tip limit": mo.md(r"""
            Why the downhill edge? When the object starts to tip, it turns about that edge, and only there the support still pushes.
            Gravity acts at the centre of mass (T4). Its torque about the edge points downhill once the centre passes the edge.
            In the frame of the support, the centre lies $a$ uphill of the edge and $c$ above the support.
            The plumb line through the centre reaches the edge when $\tan\theta = a / c$.
            `test_tip_angle_by_torque_about_the_edge` finds this angle from the rotated geometry.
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

            **Teach back.** A reconstructed mug comes out 10 % too large in every direction. Its label and density stay right.
            What happens to its mass, its inertia and its tip angle? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The volume grows by $1.1^3 = 1.33$, so the mass grows by 33 % (T1).
            The inertia is mass times squared length, so it grows by $1.1^5 = 1.61$ (T2).
            The tip angle uses only the ratio $a / c$, so it stays. The slide angle uses only $\mu$, so it stays too.
            """)}),
            mo.md(r"""
            **Gap check.** This notebook treats each object as a uniform solid. A real mug is a hollow shell with a handle.
            The table densities of `segment_assets.py` are bulk values over the hull volume for that reason.
            If the answer did not come, reread sections 1 and 2 and the first derivation.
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
