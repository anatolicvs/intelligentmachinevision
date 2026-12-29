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
def measured():
    """Every measured number of this notebook.

    Source: real2sim2real/results/newton_table.json (rest), contact_shapes.json (shapes).

    rest: how far each thing moved in 5 s and how far it turned, for three ways to compute the contacts. Nobody touches it.
    shapes: worlds against world steps per second and GB, and PPO policies tested in the detailed world.
    """
    return {
        "rest": {
            "one point": {"orange cutter": (12.718, 1.16), "banana": (30.706, 12.91), "purple bottle": (3.713, 1.34)},
            "up to four": {"orange cutter": (0.006, 0.0), "banana": (0.005, 0.0), "purple bottle": (0.005, 0.0)},
            "XPBD": {"orange cutter": (0.278, 0.22), "banana": (0.307, 0.25), "purple bottle": (0.254, 0.0)},
        },
        "shapes": {
            "worlds": [256, 2048, 8192, 16384, 32768, 65536],
            "steps_per_second": {
                "all convex parts": [117584, 573709, 1033408, 1176129, 1239752, 1226322],
                "only the hand": [117461, 593039, 1196142, 1429973, 1555090, 1577857],
                "boxes and cylinders": [130839, 560389, 811356, 854870, 853210, 815332],
            },
            "gb_65536": {"all convex parts": 55.61, "only the hand": 55.58, "boxes and cylinders": 26.93},
            "lifted_at_home_percent": {"only the hand": [81, 63, 87, 82], "boxes and cylinders": [0, 0, 0, 0]},
            "lifted_in_detail": {"only the hand": (800, 800), "boxes and cylinders": (0, 800)},
        },
    }


@app.function
def two_pushes(c, x1, x2, weight):
    """The pushes (left, right) in N that hold a body still on two points x1 < x2. None: both points are one place.

    c is the place of the centre of mass. A negative push means that the point would have to pull.
    """
    if x2 - x1 < 1e-9:
        return None
    right = weight * (c - x1) / (x2 - x1)
    return weight - right, right


@app.function
def rock(points, c, dt, seconds=1.0, tilt0=0.005, m=0.1, b=0.03, h=0.05, k=2000.0, zeta=0.4):
    """The toy of section 2: height and tilt of a box, 2 b wide and 2 h high, on a soft table.

    points: how many corners push in one step, the deepest first. c: centre of mass, right of the middle, in m.
    A corner under the table pushes like a spring k with a damper. Returns the tilt in rad and the two pushes in N, step by step.
    """
    damper, inertia = 2 * zeta * math.sqrt(k * m), m * ((2 * b) ** 2 + (2 * h) ** 2) / 12
    y, tilt, vy, turn = -m * 9.81 / k, tilt0, 0.0, 0.0
    left, right = -b - c, b - c
    steps = round(seconds / dt)
    tilts, pushes = np.empty(steps), np.empty((steps, 2))
    for i in range(steps):
        z1, z2 = y + left * tilt, y + right * tilt
        n1 = max(0.0, -k * z1 - damper * (vy + left * turn)) if z1 < 0 else 0.0
        n2 = max(0.0, -k * z2 - damper * (vy + right * turn)) if z2 < 0 else 0.0
        if points == 1:
            n1, n2 = (n1, 0.0) if z1 <= z2 else (0.0, n2)
        vy += dt * ((n1 + n2) / m - 9.81)
        turn += dt * (n1 * left + n2 * right) / inertia
        y += dt * vy
        tilt += dt * turn
        tilts[i], pushes[i] = tilt, (n1, n2)
    return tilts, pushes


@app.function
def rocking_facts(points, c, dt, **more):
    """What the second half of the toy run shows: (range of the tilt in degrees, jumps per second, share of the left corner)."""
    seconds = more.get("seconds", 1.0)
    tilts, pushes = rock(points, c, dt, **more)
    half = len(tilts) // 2
    late = pushes[half:]
    corner = np.argmax(late, axis=1)[late.sum(axis=1) > 0]
    jumps = int((np.diff(corner) != 0).sum()) if points == 1 else 0
    return float(np.degrees(np.ptp(tilts[half:]))), jumps / (seconds / 2), float(late[:, 0].sum() / late.sum())


@app.function
def things_within(mark_mm, way):
    """How many of the three things moved by less than the mark in the measured table."""
    return sum(moved < mark_mm for moved, _ in measured()["rest"][way].values())


@app.function
def edge_distance(corners, radius):
    """Distance from the centre to the nearest edge of a bottom with evenly spaced corners on a circle."""
    return radius * math.cos(math.pi / corners)


@app.function
def tip_angle(corners, radius, height):
    """The lean in degrees at which a thing tips over its weakest edge. height: centre of mass above the bottom."""
    return math.degrees(math.atan2(edge_distance(corners, radius), height))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("When can two touch points hold a body still?",
         "When the centre of mass lies between them. Outside, one point would have to pull, and a contact cannot pull."),
        ("Why does a box rock when a simulator keeps only its deepest touch point?",
         "The push stands beside the centre of mass and turns the box. Then the other corner is deepest, and the push jumps there."),
        ("What does the MuJoCo flag multiccd do?",
         "It lets the general collision test of two convex shapes return several touch points for one pair instead of one."),
        ("How far did a banana wander in 5 seconds in Newton with one touch point for each pair, and how far with up to four?",
         "30.7 mm against 0.005 mm. Nobody touched it in either run."),
        ("The hull of a round cup keeps only three evenly spaced corners in the bottom. What does that change?",
         "The nearest edge is only half a radius away from the middle. So the cup tips at a smaller lean."),
        ("A policy that trained in a world of boxes lifts 0 of 800 tins in the detailed world. Does the transfer fail?",
         "Unknown. It lifted nothing in its own world either, so there was no skill to transfer."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A contact pushes, never pulls",
         "A touch point pushes on a body at its own place. It never pulls."),
        ("T2", "Forces and turning moments balance",
         "A body lies still only if all forces on it add up to zero, and all turning moments too."),
        ("T3", "Time moves in steps",
         "A simulation moves in time steps. Within one step it works with one fixed list of touch points."),
        ("T4", "A file says only so much",
         "A program that reads a file knows only what the file says. For everything else it uses its own default."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("B", "Two points hold a body", ["T1", "T2"]),
        ("R", "One point has to jump", ["B", "T3"]),
        ("M", "Five seconds of rest, measured", ["R", "T4"]),
        ("L", "Few corners, less support", ["B"]),
        ("S", "Simpler contact shapes", ["B", "L"]),
        ("G", "Test again after every move", ["M", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "A weight of 3 N hangs 2 cm beside a pivot. How large is its turning moment?",
         "6 N cm", ["1.5 N cm", "5 N cm"],
         "Force times lever: 3 N x 2 cm = 6 N cm. If this was new, read [Walking with surprises](57_walking_with_surprises.py), section 2."),
        ("footing", "A simulator replaces a scanned mug by convex parts. What is a convex part?",
         "A shape without dents", ["A shape without corners", "A shape without weight"],
         "A straight line between two of its points never leaves it. If this was new, read [Convex hulls](41_convex_hull_decomposition.py)."),
        (1, "A box stands on two points, 4 cm left and 4 cm right of the middle. The centre of mass moves to 5 cm right. What happens?",
         "It tips to the right", ["It slides to the left", "It stands on both points"],
         "The centre of mass left the space between the points. The left point would have to pull, and it cannot (T1)."),
        (1, "The same box, centre of mass 2 cm right of the middle. Which share of the weight does the right point carry?",
         "Three quarters", ["One quarter", "One half"],
         "The share is (2 + 4) / 8 = 3/4. The nearer point carries more."),
        (2, "A solver keeps one touch point and picks the deepest one. Where does it push on a box that lies flat?",
         "At one corner, then at another", ["In the middle of the bottom", "At all four corners"],
         "The push at one corner lifts that corner. Then the opposite corner is deeper, and the push jumps."),
        (2, "In the toy the pushes of one point follow the balance rule on average. Why does the box still rock?",
         "No single step is in balance", ["The average is wrong", "The spring is too soft"],
         "T2 must hold in each step. An average over many steps does not stop the turning within a step."),
        (3, "You load a MuJoCo file into another program. The file does not mention touch points. How many do you get?",
         "The default of that program", ["The default of MuJoCo", "Always four for a pair"],
         "The file says nothing, so the reader uses its own default (T4). Newton 1.9.0 takes one point for a pair."),
        (4, "A round bottom keeps three evenly spaced corners. How far is the nearest edge from the middle?",
         "Half a radius", ["A third of a radius", "A full radius"],
         "The distance is r times the cosine of 60 degrees, and this cosine is one half."),
        (4, "The bottom gets twelve corners instead of three. What happens to the angle at which the cup tips?",
         "It grows", ["It shrinks", "It stays the same"],
         "The nearest edge moves from 50 % to 97 % of the radius. So the centre of mass passes it later."),
        (5, "Policies that trained with boxes lift 0 of 800 tins in the detailed world, and nothing in their own world. What follows?",
         "They learned no grasp", ["Boxes never transfer", "The test was too hard"],
         "A transfer test needs a policy that works where it trained. This one did not."),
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
def test_two_pushes_against_a_solved_system():
    # Second way: solve the two balance equations (forces, moments about the origin) as a linear system.
    rng = np.random.default_rng(0)
    for _ in range(200):
        x1, x2 = np.sort(rng.uniform(-5, 5, 2))
        c, w = rng.uniform(-6, 6), rng.uniform(0.1, 20)
        want = np.linalg.solve(np.array([[1.0, 1.0], [x1, x2]]), np.array([w, w * c]))
        assert np.allclose(two_pushes(c, x1, x2, w), want, rtol=1e-6, atol=1e-6)
    assert two_pushes(1.0, 0.0, 0.0, 3.0) is None


@app.function
def test_the_body_stands_only_between_its_points():
    # Brute force: many points hold the body if one pair of them does so with two pushes that are not negative.
    rng = np.random.default_rng(1)
    for _ in range(300):
        xs, c = np.sort(rng.uniform(-5, 5, 5)), rng.uniform(-6, 6)
        pairs = [two_pushes(c, xs[i], xs[j], 1.0) for i in range(5) for j in range(i + 1, 5)]
        assert any(min(p) >= 0 for p in pairs) == (xs[0] <= c <= xs[-1])


@app.function
def test_one_point_rocks_and_two_rest():
    # Six start tilts instead of one: the headline of section 2 must not hang on a lucky start.
    for tilt0 in (0.0, 0.002, -0.002, 0.005, -0.005, 0.01):
        for c in (0.0, 0.005, 0.01, 0.02, 0.025):
            for dt in (0.0005, 0.001, 0.002):
                one, two = rocking_facts(1, c, dt, tilt0=tilt0), rocking_facts(2, c, dt, tilt0=tilt0)
                assert one[0] > 0.003 and one[1] > 40 and two[0] < 0.0005 and two[1] == 0
                rule = two_pushes(100 * c, -3.0, 3.0, 1.0)[0]
                assert abs(one[2] - rule) < 0.02 and abs(two[2] - rule) < 0.001


@app.function
def test_edge_distance_against_the_drawn_polygon():
    # Second way: the smallest distance of the centre to the edges of the drawn polygon.
    for n in (3, 4, 5, 12, 24):
        a = 2 * np.pi * np.arange(n) / n
        p = 3.0 * np.c_[np.cos(a), np.sin(a)]
        s = (p[None] + np.linspace(0, 1, 201)[:, None, None] * (np.roll(p, -1, axis=0) - p)[None]).reshape(-1, 2)
        assert abs(np.linalg.norm(s, axis=1).min() - edge_distance(n, 3.0)) < 1e-9
    assert abs(tip_angle(3, 4.0, 2.0) - 45.0) < 1e-9


@app.function
def test_numbers_that_the_text_quotes():
    d = measured()
    assert [things_within(0.5, w) for w in ("one point", "up to four", "XPBD")] == [0, 3, 3]
    assert [things_within(10.0, w) for w in ("one point", "up to four", "XPBD")] == [1, 3, 3]
    assert [sum(things_within(10**k, w) for w in d["rest"]) for k in (1.4, 1.5)] == [8, 9]
    assert [round(x, 2) for x in two_pushes(1.0, -4.0, 4.0, 0.35 * 9.81)] == [1.29, 2.15]
    best = {k: max(v) for k, v in d["shapes"]["steps_per_second"].items()}
    assert best == {"all convex parts": 1239752, "only the hand": 1577857, "boxes and cylinders": 854870}
    assert edge_distance(3, 1.0) < 0.5 + 1e-9 and round(edge_distance(12, 1.0), 2) == 0.97
    # Quiz: the shares of a box on two points, and the recall cards.
    assert two_pushes(5.0, -4.0, 4.0, 1.0)[0] < 0 and two_pushes(2.0, -4.0, 4.0, 1.0)[1] == 0.75
    assert d["rest"]["one point"]["banana"][0] == 30.706 and d["rest"]["up to four"]["banana"][0] == 0.005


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
    _d = measured()["rest"]
    mo.md(rf"""
    # Touch points: why the same twin lies still here and wanders there

    A digital twin of a table lies in a simulator. Nobody touches it. After 5 seconds a banana has moved by {_d["one point"]["banana"][0]:.0f} mm.
    With one other setting the same banana moves by {_d["up to four"]["banana"][0]:.3f} mm. Neither run stops with an error.
    A robot that practices in the first world works at a table that does not lie still.

    The cause is small: how many touch points the simulator keeps for two shapes that touch.
    This notebook computes why one point is not enough. Then it asks what a contact shape with few corners costs.
    At the end it shows a test with simple shapes in place of detailed ones.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The rest test in Newton with three solvers | [`newton_scene.py`](../../real2sim2real/experiments/newton_scene.py), [`newton_table.json`](../../real2sim2real/results/newton_table.json) |
    | Simple contact shapes | [`contact_shapes.py`](../../real2sim2real/experiments/contact_shapes.py), [`contact_shapes.json`](../../real2sim2real/results/contact_shapes.json) |

    | Neighbors | Topic |
    |:---|:---|
    | [MuJoCo soft contact](40_mujoco_soft_contact.py) | how hard one touch point pushes |
    | [Convex hulls and convex parts](41_convex_hull_decomposition.py) | where the contact shapes come from |
    | [The settle test](43_settle_test.py) | how the pipeline measures "lies still" |
    | [Sim2sim](59_sim2sim.py) | a walking robot in a second simulator |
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
    _w = 0.35 * 9.81
    _n1, _n2 = two_pushes(1.0, -4.0, 4.0, _w)
    mo.md(rf"""
    ## 1. Two points hold a body, one does not

    Look at a tin from the side. Gravity pulls at its centre of mass, at the place $c$. The table pushes up where the tin touches it.
    Two touch points stand at $x_1$ and $x_2$ and push with the forces $N_1$ and $N_2$ (in newtons).
    Two things must balance (T2). The pushes together carry the weight $W$. And the turning moments around any point cancel:

    $$N_1 + N_2 = W, \qquad N_1\,x_1 + N_2\,x_2 = W\,c.$$

    Take a tin of 0.35 kg. Then $W = {_w:.2f}$ N.
    Put the points at -4 cm and 4 cm, and the centre of mass at 1 cm.
    Then $N_2 = {_w:.2f} \cdot (1 + 4) / 8 = {_n2:.2f}$ N, and $N_1 = {_n1:.2f}$ N is left for the other point.

    The nearer point carries more. Predict before you drag: what must happen to $N_1$ when $c$ moves past $x_2$?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    stand = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"N_2 &= W\,\frac{c - x_1}{x_2 - x_1},\qquad N_1 = W - N_2,\qquad c = \note{cc}{\tangle{c}}\ \text{cm} \\[8pt]"
                r"x_1 &= \note{x1x1}{\tangle{x1}}\ \text{cm},\qquad x_2 = \note{x2x2}{\tangle{x2}}\ \text{cm}"
                r"\end{aligned}"
            ),
            parameters={
                "c": {"value": 1.0, "min_value": -4.5, "max_value": 4.5, "step": 0.1, "digits": 1, "color": STATE},
                "x1": {"value": -4.0, "min_value": -5.0, "max_value": 0.0, "step": 0.1, "digits": 1, "color": DATA},
                "x2": {"value": 4.0, "min_value": 0.0, "max_value": 5.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={"cc": "centre of mass", "x1x1": "left touch point", "x2x2": "right touch point"},
            theme="light",
        )
    )
    return (stand,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, stand):
    _c, _x1, _x2 = stand.values["c"], stand.values["x1"], stand.values["x2"]
    _w = 0.35 * 9.81
    _both = two_pushes(_c, _x1, _x2, _w)
    _pushes = [(_x1, _w, "end")] if _both is None else [(_x1, _both[0], "end"), (_x2, _both[1], "start")]
    _long = max(_w, *(abs(n) for _, n, _ in _pushes))
    _arrows = [{"x": x, "y1": -3.2 * n / _long if n >= 0 else 0.0, "y2": 0.0 if n >= 0 else 3.2 * n / _long,
                "ok": "pushes" if n >= 0 else "would have to pull"} for x, n, _ in _pushes]
    _labels = [{"x": x + (0.3 if side == "start" else -0.3), "y": -3.9, "t": f"{n:.2f} N", "side": side,
                "ok": "pushes" if n >= 0 else "would have to pull"} for x, n, side in _pushes]
    stand_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 20, marginRight: 20,
            x: { domain: [-7, 7], label: "cm" }, y: { domain: [-4.6, 9], axis: null },
            color: { legend: true, domain: ["pushes", "would have to pull"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.rect([{}], { x1: -5, x2: 5, y1: 0, y2: 8.4, fill: "#246bce", fillOpacity: 0.12, stroke: "#246bce" }),
                Plot.ruleY([0], { stroke: "#444444", strokeWidth: 2 }),
                Plot.arrow([{}], { x1: c, y1: 4.2, x2: c, y2: 4.2 - 3.2 * weight / long, stroke: "#246bce", strokeWidth: 3 }),
                Plot.dot([{}], { x: c, y: 4.2, r: 6, fill: "#246bce" }),
                Plot.text([{}], { x: c, y: 5.2, text: d => "weight " + weight.toFixed(2) + " N", fill: "#246bce", fontSize: 12 }),
                Plot.arrow(arrows, { x1: "x", y1: "y1", x2: "x", y2: "y2", stroke: "ok", strokeWidth: 3 }),
                Plot.dot(arrows, { x: "x", y: 0, r: 4, fill: "ok" }),
                Plot.text(labels.filter(d => d.side == "end"), { x: "x", y: "y", text: "t", fill: "ok", textAnchor: "end", fontSize: 13 }),
                Plot.text(labels.filter(d => d.side == "start"), { x: "x", y: "y", text: "t", fill: "ok", textAnchor: "start", fontSize: 13 }),
            ],
        })
        """,
        variables={"arrows": _arrows, "labels": _labels, "c": _c, "weight": _w, "long": _long},
        width=640,
        height=330,
    )
    if _both is None:
        _say = f"Both points are one place now. It carries the whole weight, and a turning moment of **{_w * _c:.2f} N cm** stays. Nothing cancels it."
    elif min(_both) < 0:
        _say = f"One point would have to pull with **{-min(_both):.2f} N**. It cannot (T1), so the tin tips to the **{'right' if _both[0] < 0 else 'left'}**."
    else:
        _say = f"Both points push: **{_both[0]:.2f} N** on the left and **{_both[1]:.2f} N** on the right. The tin stands."
    mo.vstack([stand, stand_plot, mo.md(_say)], gap=0.6)
    return


@app.cell(hide_code=True)
def _(mo):
    _w = 0.35 * 9.81
    _pull = two_pushes(1.0, -4.0, 0.5, _w)[0]
    mo.md(rf"""
    **Analogy.** Carry a ladder with a friend, one at each end. The one nearer to the heavy end carries more.
    If you both grab it on the same side of its middle, one of you must pull down.

    **Do.** Predict first, then drag to check:

    1. Keep $x_1 = -4$ and $x_2 = 4$. Move $c$ from left to right. Where do both points carry the same?
    2. Set $c = 1$. Drag $x_2$ toward 0. At which place does the tin tip?
    3. Drag both points to 0. What is left over?

    **Observe.** The tin stands as long as $c$ lies between the points. With $c = 1$ it tips once $x_2$ is smaller than 1.
    At $x_2 = 0.5$ the left point would have to pull with {-_pull:.2f} N.
    With one point only the exact spot under the centre of mass would do. Any other spot leaves a turning moment.

    A real tin stands in three dimensions. There two points give only a line, and the tin falls over that line.
    So it needs three points around the centre of mass, and they must not lie on one line.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_stand = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_stand])
    return (check_stand,)


@app.cell(hide_code=True)
def _(check_stand, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_stand.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. One touch point has to jump

    A simulator must find the touch points itself, again in each time step.
    Take two convex shapes, such as two scanned hulls. The general test returns one touch point for the pair.
    A flat box on a flat table touches along its whole bottom. So which point is it?

    This toy shows what follows. A box lies on a soft table, and we see it from the side. It weighs 100 g and is 6 cm wide.
    In each step of length $\Delta t$ only the $p$ deepest corners push. The centre of mass stands $c$ to the right of the middle.
    We start with a tilt of 0.29 degrees. The box cannot slide sideways here.
    Predict before you drag: does the box come to rest with $p = 1$?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    toy = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"p = \note{pp}{\tangle{p}},\qquad c = \note{cc}{\tangle{c}}\ \text{cm},\qquad"
                r"\Delta t = \note{tt}{\tangle{dt}}\ \text{ms}"
            ),
            parameters={
                "p": {"value": 1, "min_value": 1, "max_value": 2, "step": 1, "digits": 0, "color": DATA},
                "c": {"value": 1.0, "min_value": 0.0, "max_value": 2.5, "step": 0.1, "digits": 1, "color": STATE},
                "dt": {"value": 2.0, "min_value": 0.5, "max_value": 2.0, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={"pp": "touch points", "cc": "centre of mass", "tt": "time step"},
            theme="light",
        )
    )
    return (toy,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, toy):
    _p, _c, _dt = int(toy.values["p"]), toy.values["c"] / 100, toy.values["dt"] / 1000
    _tilts, _push = rock(_p, _c, _dt)
    _n = int(0.2 / _dt)
    _rows = [{"t": 1000 * (i + 1) * _dt, "tilt": float(np.degrees(_tilts[i]))} for i in range(_n)]
    _marks = [{"t": 1000 * (i + 1) * _dt, "corner": name} for i in range(_n) for j, name in enumerate(("left", "right")) if _push[i, j] > 0]
    tilt_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 60, marginBottom: 36,
            x: { label: "time, ms", domain: [0, 200] }, y: { label: "tilt, degrees", grid: true, nice: true },
            marks: [ Plot.ruleY([0]), Plot.line(rows, { x: "t", y: "tilt", stroke: "#246bce", strokeWidth: 2 }) ],
        })
        """,
        variables={"rows": _rows},
        width=640,
        height=220,
    )
    push_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 60, marginBottom: 36,
            x: { label: "time, ms", domain: [0, 200] }, y: { label: null, domain: ["left", "right"] },
            marks: [ Plot.tickX(marks, { x: "t", y: "corner", stroke: "#147a68", strokeWidth: 2 }) ],
        })
        """,
        variables={"marks": _marks},
        width=640,
        height=110,
    )
    _range, _jumps, _share = rocking_facts(_p, _c, _dt)
    _rule = two_pushes(100 * _c, -3.0, 3.0, 1.0)[0]
    _verdict = "The box rests." if _range < 0.0005 else "The box never rests."
    mo.vstack(
        [
            toy,
            tilt_plot,
            push_plot,
            mo.md(rf"""
            Top: the tilt in the first 0.2 s. Bottom: each line is one step in which this corner pushes. This is the toy, not a measurement.
            From 0.5 s to 1 s the tilt moves within **{_range:.3f} degrees**, and the push jumps **{_jumps:.0f} times a second**. {_verdict}
            The left corner gives {100 * _share:.0f} % of the push on average. The balance rule of section 1 asks for {100 * _rule:.0f} %.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _start, _fine = rocking_facts(1, 0.01, 0.002), rocking_facts(1, 0.01, 0.0005)
    _two = np.degrees(rock(2, 0.01, 0.002)[0])
    _calm = 2 * (np.flatnonzero(np.abs(_two - _two[-1]) > 0.01)[-1] + 2)  # ms: the first step after the last large difference
    mo.md(rf"""
    **Analogy.** Try to hold a tray on one fingertip. You keep moving the finger to the side that sinks. The tray never lies still.

    **Do.** Predict first, then drag to check:

    1. Keep $p = 1$ and look at the lower plot. Which corner pushes more often?
    2. Set $p = 2$. How long does the start tilt live now?
    3. Go back to $p = 1$ and make the time step four times smaller. Does the rocking stop?

    **Observe.** With one point the tilt keeps moving within {_start[0]:.2f} degrees, and the push jumps {_start[1]:.0f} times a second.
    On average each corner carries its share of section 1. But the balance must hold in every step, and here it holds in none.
    With two points the box comes to rest after about {_calm} ms. It keeps a tilt of {abs(_two[-1]):.2f} degrees, because the corner with more load sinks deeper.
    A step of 0.5 ms makes the rocking smaller, {_fine[0]:.2f} degrees, but does not end it.

    The toy leaves out the sideways motion. In a real simulator friction acts at the jumping point as well.
    The [MuJoCo documentation](https://mujoco.readthedocs.io/en/latest/XMLreference.html#option-flag-multiccd) names the result: sliding or wobbling.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_jump = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_jump])
    return (check_jump,)


@app.cell(hide_code=True)
def _(check_jump, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_jump.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Five seconds of rest, measured

    Now a measured test, still in simulation, on the twin of a table. The table comes from a phone film of the public data set WildRGB-D.
    Three things lie on it, and nobody touches them.
    The simulator is Newton 1.9.0. We ran the same file for 5 seconds with three ways to compute the contacts, once each:

    | Name in the plot | What it is |
    |:---|:---|
    | one point | the solver MuJoCo Warp as Newton sets it up, one touch point for each pair of convex shapes |
    | up to four | the same solver with `enable_multiccd=True`, up to four points for each pair |
    | XPBD | another solver, which corrects positions directly. Its touch points come from the contact search of Newton |

    Where do you draw the line between "lies still" and "wanders"? Set the mark $s$. The exponent $k$ moves it by factors.
    Predict before you drag: at which mark do all nine dots pass?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    mark = mo.ui.anywidget(
        TangleLatex(
            latex=r"s = 10^{\,\note{kk}{\tangle{k}}}\ \text{mm}",
            parameters={"k": {"value": -0.3, "min_value": -2.5, "max_value": 1.7, "step": 0.1, "digits": 1, "color": UNCERTAINTY}},
            notes={"kk": "exponent of the mark"},
            theme="light",
        )
    )
    return (mark,)


@app.cell(hide_code=True)
def _(ObservablePlot, mark, mo):
    _s = 10 ** mark.values["k"]
    _rest = measured()["rest"]
    rest_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 100, marginBottom: 40, marginRight: 30,
            x: { type: "log", domain: [0.002, 60], label: "moved in 5 s, mm", grid: true, tickFormat: "~g", ticks: 5 },
            y: { domain: things, label: null },
            color: { legend: true, domain: ["one point", "XPBD", "up to four"], range: ["#b45b1b", "#246bce", "#147a68"] },
            marks: [
                Plot.ruleX([mark], { stroke: "#444444", strokeWidth: 2, strokeDasharray: "4,4" }),
                Plot.dot(rows, { x: "moved", y: "thing", fill: "way", r: 7 }),
            ],
        })
        """,
        variables={"rows": [{"way": way, "thing": thing, "moved": v[0]} for way, things in _rest.items() for thing, v in things.items()],
                   "things": list(_rest["one point"]), "mark": _s},
        width=640,
        height=210,
    )
    _counts = ", ".join(f"{way}: **{things_within(_s, way)} of 3**" for way in _rest)
    mo.vstack([mark, rest_plot, mo.md(f"Your mark is {_s:.3g} mm. Things that stay within it: {_counts}.")], gap=0.6)
    return


@app.cell(hide_code=True)
def _(mo):
    _rest = measured()["rest"]
    _rows = "\n".join(
        f"    | {thing} | " + " | ".join(f"{_rest[way][thing][0]:.3f} mm, {_rest[way][thing][1]:.1f}°" for way in _rest) + " |" for thing in _rest["one point"])
    mo.md(rf"""
    **Analogy.** Put a glass on a table and leave the room. If it stands somewhere else when you return, you ask questions.

    **Do.** Predict first, then drag to check:

    1. Set $k = -0.3$, so the mark is 0.5 mm. Our gate allows this much sideways motion.
    2. Set $k = 1$, a mark of 10 mm. Which thing passes now with one point?
    3. Look for marks that give the three ways the same verdict.

    **Observe.** At 0.5 mm one point fails with all three things, and the other two ways pass with all three.
    At 10 mm the bottle passes with one point. It is still wandering: 3.7 mm in 5 seconds.
    All nine dots pass only from 31 mm on, at $k = 1.5$. Such a mark finds nothing.

    | Thing | one point | up to four | XPBD |
    |:---|:---:|:---:|:---:|
{_rows}

    Each cell shows how far the thing moved and how far it turned.
    This is one table, one run for each column, and a simulation. It shows the size of the effect, not a rate.

    The setting has a name. In MuJoCo it is the flag `multiccd`, and it lets the general test return several points for a pair.
    MuJoCo turns it on by default [since version 3.8.0](https://mujoco.readthedocs.io/en/latest/changelog.html#version-3-8-0-april-24-2026). Newton 1.9.0 leaves it off.
    So the same file gets several points in one program and one point in the other. If the file does not mention the flag, each reader fills the gap (T4).

    In our test the repair was one argument of the Newton solver: `enable_multiccd=True`.
    In a MuJoCo file the flag stands inside `<option>`: `<flag multiccd="enable"/>`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_rest = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_rest])
    return (check_rest,)


@app.cell(hide_code=True)
def _(check_rest, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_rest.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. What few corners cost

    A thing stands if its centre of mass lies between its touch points (section 1). The corners of its contact shape decide where these points can be.
    A simulator can keep fewer corners than the scan has.
    In MuJoCo the attribute [`maxhullvert`](https://mujoco.readthedocs.io/en/latest/XMLreference.html#asset-mesh-maxhullvert) sets the largest number of corners of a hull.

    Take a cup with a round bottom of radius $r$. Its hull keeps $n$ corners there, evenly spaced on the circle.
    The nearest edge of this bottom is $d$ away from the middle. The centre of mass is $h$ above the bottom.
    At the lean $\alpha$ the centre of mass stands over that edge. If the cup leans more, it tips over.
    Predict before you drag: how much of the radius is left with three corners?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    cup = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"d &= r\cos\frac{180^\circ}{n},\qquad \alpha = \arctan\frac{d}{h},\qquad n = \note{nn}{\tangle{n}} \\[8pt]"
                r"r &= \note{rr}{\tangle{r}}\ \text{cm},\qquad h = \note{hh}{\tangle{h}}\ \text{cm}"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 3, "min_value": 3, "max_value": 16, "step": 1, "digits": 0, "color": DATA},
                "r": {"value": 3.0, "min_value": 2.0, "max_value": 5.0, "step": 0.1, "digits": 1, "color": STATE},
                "h": {"value": 5.0, "min_value": 2.0, "max_value": 12.0, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={"nn": "corners in the bottom", "rr": "radius of the bottom", "hh": "height of the centre of mass"},
            theme="light",
        )
    )
    return (cup,)


@app.cell(hide_code=True)
def _(ObservablePlot, cup, mo):
    _n, _r, _h = int(cup.values["n"]), cup.values["r"], cup.values["h"]
    _d, _tip = edge_distance(_n, _r), tip_angle(_n, _r, _h)
    _ring = [{"x": float(math.cos(a)), "y": float(math.sin(a))} for a in np.linspace(0, 2 * math.pi, 121)]
    _poly = [{"x": _r * math.sin(2 * math.pi * i / _n), "y": _r * math.cos(2 * math.pi * i / _n)} for i in range(_n + 1)]
    _a = math.pi / _n
    cup_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, margin: 34, marginBottom: 40,
            x: { domain: [-5.4, 5.4], label: "cm" }, y: { domain: [-5.4, 5.4], label: "cm" },
            marks: [
                Plot.line(ring, { x: d => r * d.x, y: d => r * d.y, stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(poly, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2, fill: "#147a68", fillOpacity: 0.12 }),
                Plot.dot(poly, { x: "x", y: "y", fill: "#147a68", r: 5 }),
                Plot.arrow([{}], { x1: 0, y1: 0, x2: foot[0], y2: foot[1], stroke: "#b45b1b", strokeWidth: 3 }),
                Plot.dot([{}], { x: 0, y: 0, fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"ring": _ring, "poly": _poly, "r": _r, "foot": [_d * math.sin(_a), _d * math.cos(_a)]},
        width=360,
        height=360,
    )
    mo.vstack(
        [
            cup,
            cup_plot,
            mo.md(rf"""
            The bottom from below. Dashed: the round bottom. Green: the hull with your corners. Orange: the shortest way $d$ to an edge.
            Here $d$ is **{_d:.2f} cm**, or {100 * _d / _r:.0f} % of the radius. The thing tips at a lean of **{_tip:.1f} degrees**.
            This is a toy with evenly spaced corners, not a measurement.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _few, _many = tip_angle(3, 3.0, 5.0), tip_angle(12, 3.0, 5.0)
    mo.md(rf"""
    **Analogy.** A stool with three legs stands on any floor. But lean over between two legs, and it tips sooner than a round tub.

    **Do.** Predict first, then drag to check:

    1. Start with $n = 3$. How much of the radius is left to the nearest edge?
    2. Drag $n$ up to 12. From where on do more corners hardly matter?
    3. Raise the centre of mass $h$. Does a tall cup need more corners or fewer?

    **Observe.** Three corners keep 50 % of the radius, twelve keep {100 * edge_distance(12, 1.0):.0f} %.
    With the start values the toy cup tips at {_few:.1f} degrees with 3 corners and at {_many:.1f} degrees with 12.
    It is the rule of section 1 again. The centre of mass must stay over the area that the touch points span.
    A hull with fewer corners moves these points inward.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_move = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_move])
    return (check_move,)


@app.cell(hide_code=True)
def _(check_move, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_move.value)})
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _s = measured()["shapes"]
    _gb, _home, _far = _s["gb_65536"], _s["lifted_at_home_percent"], _s["lifted_in_detail"]

    def _row(name, text):
        _best = max(_s["steps_per_second"][name]) / 1e6
        _span = sorted({min(_home[name]), max(_home[name])}) if name in _home else []
        _own = " to ".join(map(str, _span)) + " %" if _span else "not trained"
        _test = "{} of {}".format(*_far[name]) if name in _far else "not trained"
        return f"            | {text} | {_best:.2f} million | {_gb[name]:.0f} GB | {_own} | {_test} |"

    _table = "\n".join([_row("all convex parts", "all convex parts"), _row("only the hand", "convex parts, only the hand touches"),
                        _row("boxes and cylinders", "boxes, cylinders and capsules")])
    shapes_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20,
            x: { type: "log", base: 2, label: "worlds at the same time", ticks: worlds, tickFormat: d => d.toLocaleString("en-US") },
            y: { label: "million steps per second", grid: true, domain: [0, 1.7] },
            color: { legend: true, domain: ["all convex parts", "only the hand", "boxes and cylinders"], range: ["#246bce", "#147a68", "#b45b1b"] },
            marks: [
                Plot.line(rows, { x: "w", y: "v", stroke: "name", strokeWidth: 2 }),
                Plot.dot(rows, { x: "w", y: "v", fill: "name", r: 4 }),
            ],
        })
        """,
        variables={"rows": [{"name": n, "w": w, "v": v / 1e6} for n, vs in _s["steps_per_second"].items() for w, v in zip(_s["worlds"], vs)],
                   "worlds": _s["worlds"]},
        width=640,
        height=260,
    )
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Can simple shapes replace the detailed ones?

            A convex part can have many corners, a box has eight. So why not use boxes?
            Applied Intuition [trains with a few simple shapes](https://www.appliedintuition.com/research-blog/primitive-simulation-models-for-contact-rich-rl) and tests in the detailed simulator.
            We asked the same question for a robot arm that lifts a tin from a table. The table is a box in the simulator.
            Its height comes from a 3D model of the Eyeful Tower kitchen, a public data set of Meta.

            There were three versions of the contact shapes. In the first, all convex parts touch. In the second, only the convex parts of the hand do.
            The third has fitted boxes, cylinders and capsules in place of all convex parts.
            In the last two we trained PPO, a method that learns from rewards. It got four seeds and one hour each on one H200.
            Then every policy had to work in the detailed world, with 200 new places for each seed.
            """),
            shapes_plot,
            mo.md(rf"""
            | Shapes that touch | Most steps per second | Memory for 65,536 worlds | Tins lifted in its own world | Tins lifted in the detailed world |
            |:---|:---:|:---:|:---:|:---:|
{_table}

            "Its own world" means the version of the world where the policy trained, at the end of the training.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _s = measured()["shapes"]
    _at = _s["worlds"].index(65536)
    _more = 100 * (_s["steps_per_second"]["only the hand"][_at] / _s["steps_per_second"]["all convex parts"][_at] - 1)
    mo.md(rf"""
    Read the last row with care. The policies from the box world lifted 0 of 800 tins in the detailed world.
    That sounds like a failed transfer. But they lifted 0 % in their own world too, with all four seeds. There was no skill to transfer.
    The fitted boxes change the shape of the fingers, and the grasp depends on the fingers. So this run says nothing about boxes in general.

    The boxes halved the memory, but they were the slowest version from 2,048 worlds on. We did not look for the cause.
    Fewer touching parts did help. With 65,536 worlds the hand alone gave {_more:.0f} % more steps than all parts.
    Its policies lifted 800 of 800 tins in the detailed world.
    So leave out the contacts that the task does not need, and keep the detail where the robot touches.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_shapes = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(5)])
    mo.vstack([mo.md("Check section 5 before you go on. Answer, then open the line below."), *check_shapes])
    return (check_shapes,)


@app.cell(hide_code=True)
def _(check_shapes, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(5, check_shapes.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the pushes at two points": mo.md(r"""
            Take the turning moments around the left point $x_1$. Its own push has no lever there and drops out.
            The weight turns with $W (c - x_1)$, the right push turns back with $N_2 (x_2 - x_1)$. Both must be equal (T2):

            $$N_2 = W\,\frac{c - x_1}{x_2 - x_1}.$$

            The forces give the rest: $N_1 = W - N_2 = W\,(x_2 - c)/(x_2 - x_1)$.
            Both are positive exactly when $x_1 < c < x_2$. `test_two_pushes_against_a_solved_system` solves the two equations as a linear system.
            With three or more points on a line, many splits balance. `test_the_body_stands_only_between_its_points` shows that the rule stays the same.
            """),
            "Derivation: the toy box": mo.md(r"""
            A corner at the lever $a$ from the centre of mass has the height $z = y + a\,\theta$ for a small tilt $\theta$.
            If $z < 0$, it pushes with a spring and a damper: $N = -k z - b\,\dot z$, and never below zero (T1).
            Then Newton's law gives $m\ddot y = N_1 + N_2 - m g$ and $I\ddot\theta = N_1 a_1 + N_2 a_2$.
            With $p = 1$ the code sets the push of the higher corner to zero. That is the only difference between the two runs.
            The box has $m = 0.1$ kg and $k = 2000$ N/m. It sinks by $m g / k = 0.49$ mm when the push stands under the centre of mass.
            `test_one_point_rocks_and_two_rest` repeats the comparison for six start tilts, five places of the centre of mass and three time steps.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. After every move, test again

    | Test | What it finds | What it misses |
    |:---|:---|:---|
    | Count the parts before and after | lost bodies, motors and tendons | changed values |
    | Nobody touches anything for 5 seconds | one touch point, things that start above or inside the table | everything that only shows when the robot moves |
    | Replay a recorded job | errors that only show in motion | errors that this job does not meet |

    The second row needs one file, 5 simulated seconds and no robot. So repeat it after each change of simulator, version or setting.
    [The gate before the robot](46_gate_before_the_robot.py) turns this test into a fixed pass mark.

    | Lesson with code | Why read it |
    |:---|:---|
    | [`mujoco_basics`](../../fundamentals/mujoco_basics/README.md), section 9 | a resting box, its contacts and the forces that carry it |
    | [`newton_lab.py`](../../fundamentals/gpu_physics/newton_lab.py) | the same arm in four solvers of Newton: which ones agree, and why |
    | [Lesson 04, the drop test](../../physical_ai/lesson04_drop_test/README.md) | each missing part of a scene file has its own symptom |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 7. Teach back

            **Teach back.** A colleague loads your scene into a new simulator and says: "It works. There is no error, and it looks right."
            Which test do you ask for first? What does it show if a mug has moved by 4 mm, and which setting do you check?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Ask for 5 seconds without any touch, and compare the places before and after.
            A mug that wanders by 4 mm has no steady support. One touch point for a pair is a likely reason.
            Check how many points the program keeps for two convex shapes. In MuJoCo the flag is `multiccd`, in Newton `enable_multiccd`.
            Then replay a job, because no robot moves in the first test.
            """)}),
            mo.md(r"""
            **Gap check.** If you cannot say why one point turns the mug, reread section 1. If you trust the rest test alone, reread section 6.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 8. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
