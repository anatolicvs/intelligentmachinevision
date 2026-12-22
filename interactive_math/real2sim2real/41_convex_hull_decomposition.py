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
    from scipy.spatial import ConvexHull


@app.function
def measured():
    """Measured numbers of the kitchen run. The comment beside each value names its results file and key."""
    return {
        "table_volume_m3": 0.6736,  # results/public_scan_kitchen.json assets[0].volume_m3 (wooden_table)
        "support_height_m": 0.75,  # stages["metric.mono_depth"].result.support_heights_m[0]
        "table_extent_m": (1.396, 0.786),  # assets[0].extent_m[0:2], rounded
    }


@app.function
def settings():
    """Settings in the code (not measurements), each with its file and line."""
    return {
        "threshold": 0.05,  # plugins/objects_r2s2r.py line 90 (COACD_THRESHOLD)
        "max_parts": 16,  # plugins/objects_r2s2r.py line 91 (COACD_MAX_PARTS)
        "resolution": 1000,  # plugins/objects_r2s2r.py line 92 (COACD_OPTIONS)
        "mcts_iterations": 80,  # plugins/objects_r2s2r.py line 92
        "mcts_nodes": 15,  # plugins/objects_r2s2r.py line 92
        "mcts_max_depth": 2,  # plugins/objects_r2s2r.py line 93
        "max_ch_vertex": 128,  # plugins/objects_r2s2r.py line 93
        "preprocess_resolution": 50,  # plugins/objects_r2s2r.py line 92
        "inflation_cap_m": 0.003,  # plugins/objects_r2s2r.py line 539 (undo_inflation cap)
        "rv_k": 0.3,  # CoACD 1.0.14 src/config.h line 58; paper appendix C (k = 0.3)
        "default_threshold": 0.05,  # CoACD 1.0.14 coacd/__init__.py line 83
        "mug_radius_m": 0.04,  # fixtures/tabletop.py line 24 (mug, cylinder radius)
        "mug_height_m": 0.10,  # fixtures/tabletop.py line 24 (half height 0.05)
    }


@app.function
def cross2(a, b):
    """The 2D cross product a_x b_y - a_y b_x: positive for a left turn from a to b (T1)."""
    return float(a[0] * b[1] - a[1] * b[0])


@app.function
def monotone_chain(points):
    """2D convex hull, counter-clockwise: the monotone chain of robots/tidybot.py lines 97 to 115."""
    P = np.unique(np.round(np.asarray(points, float), 6), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and cross2(h[-1] - h[-2], p - h[-2]) <= 0:
                h.pop()
            h.append(p)
        return h

    lower, upper = half(P), half(P[::-1])
    return np.array(lower[:-1] + upper[:-1])


@app.function
def chain_trace(points):
    """The monotone chain step by step: one event for each point of each pass (stack, pops, turn tests)."""
    P = np.unique(np.round(np.asarray(points, float), 6), axis=0)
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    events = []
    for name, seq in (("lower", P), ("upper", P[::-1])):
        h = []
        for p in seq:
            pops, crosses = [], []
            while len(h) >= 2:
                c = cross2(h[-1] - h[-2], p - h[-2])
                crosses.append(c)
                if c > 0:
                    break
                pops.append(h.pop())
            h.append(p)
            events.append({"pass": name, "p": p, "pops": pops, "crosses": crosses, "stack": [q for q in h]})
    return P, events


@app.function
def demo_points(y_p, n=12, seed=31):
    """n seeded points in the unit square plus the point P = (0.5, y_p) that you drag."""
    rng = np.random.default_rng(seed)
    return np.vstack([rng.uniform(0.08, 0.92, (n, 2)), [[0.5, y_p]]])


@app.function
def tet_volume(o, a, b, c):
    """Volume of the tetrahedron o, a, b, c: |det[a - o, b - o, c - o]| / 6 (T3)."""
    return abs(float(np.linalg.det(np.array([a - o, b - o, c - o])))) / 6.0


@app.function
def prism_triangles(radius, height, sides):
    """Corners and face triangles of the regular n-gon prism that stands for the hull of a cylinder."""
    ang = 2.0 * np.pi * np.arange(sides) / sides
    ring = np.column_stack([radius * np.cos(ang), radius * np.sin(ang)])
    bottom = np.column_stack([ring, np.zeros(sides)])
    top = np.column_stack([ring, np.full(sides, height)])
    tris = []
    for i in range(sides):
        j = (i + 1) % sides
        tris += [(bottom[i], bottom[j], top[j]), (bottom[i], top[j], top[i])]
    for i in range(1, sides - 1):
        tris += [(bottom[0], bottom[i + 1], bottom[i]), (top[0], top[i], top[i + 1])]
    return np.vstack([bottom, top]), tris


@app.function
def hull_volume_by_tetrahedra(corners, triangles):
    """Sum of the tetrahedra from one inside point (the mean corner) to each face triangle."""
    o = np.mean(corners, axis=0)
    return sum(tet_volume(o, a, b, c) for a, b, c in triangles)


@app.function
def cup_volumes(radius, height, wall):
    """(material volume, hull volume, cavity volume) of a cup: open cylinder, wall and bottom of thickness wall."""
    cavity = math.pi * (radius - wall) ** 2 * (height - wall)
    hull = math.pi * radius ** 2 * height
    return hull - cavity, hull, cavity


@app.function
def r_v(delta_volume):
    """Radius of the sphere with the volume difference: cbrt(3 dV / (4 pi)) (CoACD paper, eq. 5)."""
    return (3.0 * abs(delta_volume) / (4.0 * math.pi)) ** (1.0 / 3.0)


@app.function
def segment_area(r, theta):
    """Area between an arc of radius r and angle theta and its chord: r^2 (theta - sin theta) / 2."""
    return 0.5 * r * r * (theta - math.sin(theta))


@app.function
def cut_plan(radius, height, wall, pieces, eps):
    """Concavity of the whole cup and of one wall piece when the wall is cut into `pieces` radial pieces.

    The plan is ours: m radial cuts of the wall plus the bottom disk. CoACD searches its own planes.
    Concavity = max(H_b, k R_v) as in CoACD (paper eq. 6, src/cost.cpp lines 76 to 82), then scaled
    by 2 / L: CoACD scales the mesh so that its longest side L becomes 2 (public/coacd.cpp line 77).
    """
    k = settings()["rv_k"]
    L = max(2.0 * radius, height)
    r_in = radius - wall
    _, _, cavity = cup_volumes(radius, height, wall)
    whole_hb = min(r_in, height - wall)
    whole = max(whole_hb, k * r_v(cavity)) * 2.0 / L
    theta = 2.0 * np.pi / pieces
    hb = r_in * (1.0 - math.cos(theta / 2.0))
    rv = k * r_v(segment_area(r_in, theta) * (height - wall))
    piece = max(hb, rv) * 2.0 / L
    return {"whole": whole, "hb": hb * 2.0 / L, "rv": rv * 2.0 / L, "piece": piece, "pass": piece < eps,
            "parts": pieces + 1, "eps_m": eps * L / 2.0, "L": L}


@app.function
def fewest_pieces(radius, height, wall, eps, most=200):
    """The smallest number of radial wall pieces whose concavity passes eps."""
    for m in range(2, most + 1):
        if cut_plan(radius, height, wall, m, eps)["pass"]:
            return m
    return None


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does the sign of $a_{x}$ $b_{y}$ - $a_{y}$ $b_{x}$ tell you?",
         "Positive: b turns left (counter-clockwise) from a. Zero: a and b are parallel. Negative: a right turn."),
        ("How does the monotone chain build the lower hull?",
         "Sort by x, then y. Push each point; before the push, pop the top while the last turn is not a left turn."),
        ("Why does the monotone chain run in O(n log n)?",
         "The sort costs n log n. Each point is pushed once and popped at most once in each pass."),
        ("How do you get the volume of a convex polyhedron from its faces?",
         "Pick one inside point. Add the tetrahedra from it to each face triangle: |det| / 6 each."),
        ("How does CoACD define the concavity of a shape?",
         "max($H_{b}$, $H_{i}$): Hausdorff distances between shape and hull, on the boundary and inside. It computes max($H_{b}$, 0.3 $R_{v}$)."),
        ("What length does the CoACD threshold 0.05 mean for a mug 10 cm tall?",
         "CoACD scales the longest side to 2, so 0.05 is 2.5 % of the longest side: 2.5 mm."),
        ("What does CoACD 1.0.14 do when the cuts give more parts than max_convex_hull?",
         "It merges the cheapest pairs until the limit holds, even above the threshold."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Cross product sign: left turn",
         "For 2D vectors a and b, $a_{x}$ $b_{y}$ - $a_{y}$ $b_{x}$ is positive exactly when b turns counter-clockwise from a."),
        ("T2", "Hull: smallest convex superset",
         "The convex hull of a finite point set is the smallest convex set that holds all points; its corners are points of the set."),
        ("T3", "Tetrahedron: determinant over six",
         r"The tetrahedron with corners o, a, b, c has the volume $\lvert \det[a - o, b - o, c - o] \rvert / 6$."),
        ("T4", "Hausdorff: worst nearest distance",
         "The Hausdorff distance of two sets is the largest distance from a point of either set to the nearest point of the other."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "Monotone chain keeps left turns", ["T1", "T2"]),
        ("V", "Hull volume as tetrahedra", ["M", "T3"]),
        ("K", "Concavity: worst gap to the hull", ["T4", "V"]),
        ("G", "Cut until every part passes", ["K"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "The matrix with columns (2, 0) and (1, 3). What is its determinant?",
         "6", ["5", "-6", "2"],
         "det = 2 x 3 - 1 x 0 = 6: the signed area of the parallelogram of the two columns. "
         "The answer 5 adds the diagonal. "
         "If this was new, read [Linear maps](../foundations/01_linear_maps.py), section 1."),
        ("footing", "MuJoCo collides a mug mesh with one geom. What happens to its cavity?",
         "The hull fills it", ["It stays open", "MuJoCo rejects the mesh"],
         "MuJoCo collides a mesh by its convex hull, and the hull closes the opening. "
         "If this was new, read [Assets](07_assets_convex.py), section 1."),
        (1, "Lower pass: the stack ends with a, b. The next point c gives cross(b - a, c - a) = -0.2. What happens?",
         "b is popped", ["c is skipped", "b stays, c is pushed"],
         "A value at or below 0 is no left turn (T1), so b cannot be a corner of the lower hull. "
         "The loop pops b and tests again; c is pushed in the end."),
        (1, "Three points lie on one line, the middle one between the others. Is it a corner of the tidybot.py hull?",
         "No", ["Yes", "Only in the upper pass"],
         "The turn test gives cross = 0, and the code pops at cross <= 0 (line 110). So the hull keeps only the two ends."),
        (2, "A tetrahedron has corners at the origin and at the three unit points on the axes. What is its volume?",
         "1/6", ["1/3", "1/2", "1"],
         "The determinant of the identity is 1, and the tetrahedron is 1/6 of the unit cube (T3)."),
        (2, "The mug wall gets thinner. What happens to its hull volume?",
         "It stays the same", ["It shrinks with the wall", "It grows"],
         "The hull depends only on the outer corners (T2). A thinner wall only makes the cavity, and the overfill, larger."),
        (3, "CoACD runs with threshold 0.05 on a mug 10 cm tall and 8 cm wide. What gap does the threshold allow?",
         "2.5 mm", ["5.0 mm", "4.0 mm", "5.0 cm"],
         "CoACD scales the longest side, 10 cm, to 2 units. So 0.05 units are 0.05 x 10 cm / 2 = 2.5 mm. "
         "The answer 5 mm forgets the factor 2."),
        (3, "The cuts give 20 parts, but max_convex_hull is 16. What does CoACD 1.0.14 do?",
         "It merges parts down to 16", ["It returns all 20 parts", "It raises an error"],
         "With a limit set, the merge step joins the cheapest pairs until 16 remain, above the threshold if needed "
         "(src/process.cpp lines 364 to 378 at tag 1.0.14)."),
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
def test_monotone_chain_matches_qhull():
    # Qhull (scipy) is an independent hull algorithm. 30 seeded clouds of 5 to 200 points.
    rng = np.random.default_rng(1)
    for k in range(30):
        P = np.round(rng.normal(size=(5 + 7 * k, 2)), 6)
        mine = monotone_chain(P)
        assert {tuple(np.round(p, 6)) for p in mine} == {tuple(np.round(p, 6)) for p in P[ConvexHull(P).vertices]}
        # Counter-clockwise and every point on the inner side of every edge.
        for i in range(len(mine)):
            a, b = mine[i], mine[(i + 1) % len(mine)]
            assert all(cross2(b - a, p - a) >= -1e-9 for p in P)


@app.function
def test_trace_ends_in_the_hull():
    P, events = chain_trace(demo_points(0.55))
    lower = events[len(P) - 1]["stack"]
    upper = events[-1]["stack"]
    hull = np.array(lower[:-1] + upper[:-1])
    assert np.allclose(hull, monotone_chain(demo_points(0.55)))
    # Each point is pushed once per pass and popped at most once per pass: pops never exceed pushes.
    assert sum(len(e["pops"]) for e in events) <= 2 * len(P)


@app.function
def test_tetrahedra_match_qhull_and_the_closed_form():
    # Textbook value: the corner tetrahedron of the unit cube has volume 1/6.
    o = np.zeros(3)
    assert abs(tet_volume(o, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])) - 1 / 6) < 1e-15
    for sides in (3, 8, 64):
        corners, tris = prism_triangles(0.04, 0.10, sides)
        v = hull_volume_by_tetrahedra(corners, tris)
        assert abs(v - ConvexHull(corners).volume) < 1e-12
        assert abs(v - sides / 2 * 0.04 ** 2 * math.sin(2 * math.pi / sides) * 0.10) < 1e-12


@app.function
def test_segment_area_and_sagitta():
    # Grid integral of the circular segment: 4 million cells of a 2,000 x 2,000 grid; error far below 1e-3.
    r, theta = 1.0, 1.2
    x = np.linspace(-1, 1, 2000) + 1 / 2000
    xx, yy = np.meshgrid(x, x)
    inside = (xx ** 2 + yy ** 2 <= r * r) & (yy >= r * math.cos(theta / 2))
    assert abs(inside.mean() * 4 / segment_area(r, theta) - 1.0) < 1e-2
    # Hausdorff distance (T4) between the inner arc and its chord: the sagitta r (1 - cos(theta / 2)).
    t = np.linspace(-theta / 2, theta / 2, 2001)
    arc = np.column_stack([r * np.sin(t), r * np.cos(t)])
    chord = np.column_stack([np.linspace(-r * math.sin(theta / 2), r * math.sin(theta / 2), 2001),
                             np.full(2001, r * math.cos(theta / 2))])
    d = np.linalg.norm(arc[:, None, :] - chord[None, :, :], axis=2)
    haus = max(d.min(axis=1).max(), d.min(axis=0).max())
    assert abs(haus - r * (1 - math.cos(theta / 2))) < 1e-5


@app.function
def test_measured_numbers_are_consistent():
    # The table footprint is a 2D hull of top points (segment_assets.py lines 185 to 189): it fits in their box.
    m = measured()
    area = m["table_volume_m3"] / m["support_height_m"]
    assert area <= m["table_extent_m"][0] * m["table_extent_m"][1]
    # The plugin keeps the CoACD default threshold and sets a part limit (the default -1 means no limit).
    s = settings()
    assert s["threshold"] == s["default_threshold"] and s["max_parts"] > 0


@app.function
def test_quiz_answers():
    assert abs(np.linalg.det(np.array([[2.0, 1.0], [0.0, 3.0]])) - 6.0) < 1e-12
    hull = monotone_chain([(0, 0), (1, 0), (2, 0), (1, 1)])
    assert {tuple(p) for p in hull} == {(0.0, 0.0), (2.0, 0.0), (1.0, 1.0)}
    assert cup_volumes(0.04, 0.10, 0.002)[1] == cup_volumes(0.04, 0.10, 0.006)[1]
    assert abs(cut_plan(0.04, 0.10, 0.004, 8, 0.05)["eps_m"] - 0.0025) < 1e-12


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Convex hulls and convex parts: monotone chain, volume, CoACD

    MuJoCo collides a mesh by its convex hull, so every asset of the benchmark passes through a hull.
    The TidyBot code finds the outline of a table with a 2D hull. The library mugs and cups get convex parts from CoACD.
    This notebook opens both tools: how to find a hull, how its volume follows, and when CoACD cuts.

    | Where this idea lives in the repository | File |
    |---|---|
    | Monotone chain and the smallest rectangle of a table top | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py) |
    | 2D footprint hull of a support (scipy Qhull) | [`real2sim2real/plugins/segment_assets.py`](../../real2sim2real/plugins/segment_assets.py) |
    | CoACD settings and the call | [`real2sim2real/plugins/objects_r2s2r.py`](../../real2sim2real/plugins/objects_r2s2r.py) |
    | Tests: each part convex, 1 to 16 parts | [`real2sim2real/tests/test_objects_r2s2r.py`](../../real2sim2real/tests/test_objects_r2s2r.py) |

    CoACD sources: the paper by Wei et al., SIGGRAPH 2022 ([arXiv 2205.02961](https://arxiv.org/abs/2205.02961)),
    and the code at [tag 1.0.14](https://github.com/SarahWeiii/CoACD/tree/1401ce2a7ae1ed89c65ab958b48d489350c233c7).
    That is the version pinned in [`real2sim2real/envs/core.pins.txt`](../../real2sim2real/envs/core.pins.txt).
    What the hull does to an asset is the topic of the stage notebook [07](07_assets_convex.py).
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
    ## 1. The monotone chain: keep only left turns

    The TidyBot must stand beside the table. So the code needs the outline of the table top (`tidybot.py`, lines 180 to 184).
    The outline of a point cloud is its convex hull (T2). How do we find its corners without testing every triple?
    Walk around the hull counter-clockwise: at each corner the path turns left.
    So sort the points by $x$, then by $y$ (lines 97 to 115). Then walk from left to right along the bottom.
    Push each point on a stack. Before the push, look at the last two stack points and the new point.
    If they make no left turn (T1), the middle one lies inside: pop it and test again.
    A second walk from right to left builds the top. The two walks together give the hull.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    chain = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"&\text{pop while } a_x b_y - a_y b_x \le 0 \\[2pt]"
                r"&a = h_{-1} - h_{-2},\quad b = p - h_{-2} \\[4pt]"
                r"&\text{step } \note{kk}{\tangle{k}},\quad y_P = \note{yy}{\tangle{y}}"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 6, "min_value": 1, "max_value": 26, "step": 1, "digits": 0, "color": MODEL},
                "y": {"value": 0.55, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": DATA},
            },
            notes={"kk": "point processed so far", "yy": "height of point P"},
            theme="light",
        )
    )
    return (chain,)


@app.cell(hide_code=True)
def _(ObservablePlot, chain, mo):
    _pts = demo_points(chain.values["y"])
    _P, _events = chain_trace(_pts)
    _k = int(min(max(chain.values["k"], 1), len(_events)))
    event = _events[_k - 1]
    final = monotone_chain(_pts)
    _n = len(_P)
    _lower_done = _events[_n - 1]["stack"] if event["pass"] == "upper" else []
    _dots = [{"x": float(p[0]), "y": float(p[1]), "i": str(i + 1)} for i, p in enumerate(_P)]
    _stack = [{"x": float(p[0]), "y": float(p[1])} for p in event["stack"]]
    _lower = [{"x": float(p[0]), "y": float(p[1])} for p in _lower_done]
    _popped = [{"x": float(p[0]), "y": float(p[1])} for p in event["pops"]]
    _final = [{"x": float(p[0]), "y": float(p[1])} for p in np.vstack([final, final[:1]])]
    _pp = {"x": 0.5, "y": float(chain.values["y"])}
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 1], label: "x" },
            y: { domain: [0, 1], label: "y" },
            marks: [
                Plot.line(final, { x: "x", y: "y", stroke: "#bbbbbb", strokeWidth: 6 }),
                Plot.line(lower, { x: "x", y: "y", stroke: "#246bce", strokeOpacity: 0.4, strokeWidth: 2 }),
                Plot.line(stack, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(dots, { x: "x", y: "y", fill: "#444444", r: 3 }),
                Plot.text(dots, { x: "x", y: "y", text: "i", dx: 9, dy: -7, fill: "#444444", fontSize: 10 }),
                Plot.dot([pp], { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2, r: 8 }),
                Plot.dot(popped, { x: "x", y: "y", symbol: "times", stroke: "#b45b1b", strokeWidth: 3, r: 7 }),
                Plot.dot([cur], { x: "x", y: "y", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"final": _final, "lower": _lower, "stack": _stack, "dots": _dots, "popped": _popped,
                   "pp": _pp, "cur": {"x": float(event["p"][0]), "y": float(event["p"][1])}},
        width=420,
        height=420,
    )
    if not event["crosses"]:
        _test = "The stack holds fewer than two points, so the point goes on the stack."
    else:
        _ends = "a left turn" if event["crosses"][-1] > 0 else "a stack of one point"
        _test = (f"Turn tests: {', '.join(f'{c:.3f}' for c in event['crosses'])}. "
                 f"Each value at most 0 pops one point; {_ends} ends the loop. Then the point goes on the stack.")
    _is_corner = any(np.allclose(q, [0.5, chain.values["y"]]) for q in final)
    mo.vstack(
        [
            chain,
            _plot,
            mo.md(
                rf"""
                Step {_k} of {len(_events)}: the {event["pass"]} pass takes point ({event["p"][0]:.2f}, {event["p"][1]:.2f}), the blue dot.
                {_test} Blue line: the stack after this step. Orange crosses: points popped in this step.
                Thick gray: the final hull with {len(final)} corners. The green ring is P: {"a corner" if _is_corner else "not a corner"}.
                """
            ),
        ],
        gap=0.6,
    )
    return event, final


@app.cell(hide_code=True)
def _(chain, event, final, mo):
    _pts = demo_points(chain.values["y"])
    _pops = sum(len(e["pops"]) for e in chain_trace(_pts)[1])
    mo.md(rf"""
    **Analogy.** Stretch a rubber band around nails in a board and let go. It touches only the outer nails.

    **Do.** Predict first, then drag to check:

    1. Step through the lower pass. Which points get popped, and why?
    2. Drag $y_P$ to 0. Does P become a corner of the hull?
    3. Step to the end of the lower pass, step 13. Which points form the lower hull?

    **Observe.** This step makes {len(event["crosses"])} turn test(s) and pops {len(event["pops"])} point(s).
    Over both passes the {len(_pts)} points cause {_pops} pops in total, never more than one per point and pass.
    So after the sort both walks take linear time: $O(n \log n)$ in all.
    The hull has {len(final)} corners. `min_area_rect` then tries each hull edge as a side of the rectangle (lines 118 to 134).
    The support footprint of the assets stage uses scipy's Qhull for the same 2D job (`segment_assets.py`, lines 185 to 189).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_chain = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_chain])
    return (check_chain,)


@app.cell(hide_code=True)
def _(check_chain, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_chain.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = settings()
    mo.md(rf"""
    ## 2. The volume of a hull: a fan of tetrahedra

    Mass needs volume, and CoACD compares the volume of a part with the volume of its hull. How do we get it?
    A hull has flat faces. Cut each face into triangles and join each triangle to one inside point (section 1 gives the corners).
    Each triangle and the point make a tetrahedron, and its volume is a determinant over six (T3).
    The hull volume is the sum, because the tetrahedra fill the hull without overlap.
    Take a mug with the outer size of the synthetic mug: radius {100 * _s["mug_radius_m"]:.0f} cm, height {100 * _s["mug_height_m"]:.0f} cm (`fixtures/tabletop.py`, line 24).
    A hull with $n$ side faces stands for its cylinder. The mug has a wall and a bottom of thickness $t$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    cup = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"V &= \textstyle\sum_{\triangle} \tfrac{1}{6}\,\big\lvert\det[a - o,\, b - o,\, c - o]\big\rvert \\[4pt]"
                r"n &= \note{nn}{\tangle{n}},\quad t = \note{tt}{\tangle{t}}\ \text{mm}"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 12, "min_value": 3, "max_value": 64, "step": 1, "digits": 0, "color": MODEL},
                "t": {"value": 4.0, "min_value": 1.0, "max_value": 15.0, "step": 0.5, "digits": 1, "color": MODEL},
            },
            notes={"nn": "side faces of the hull", "tt": "wall and bottom thickness"},
            theme="light",
        )
    )
    return (cup,)


@app.cell(hide_code=True)
def _(ObservablePlot, cup, mo):
    _s = settings()
    _R, _H = _s["mug_radius_m"], _s["mug_height_m"]
    _n, _t = int(cup.values["n"]), cup.values["t"] / 1000.0
    _corners, _tris = prism_triangles(_R, _H, _n)
    v_tet = hull_volume_by_tetrahedra(_corners, _tris)
    material, hull_cyl, cavity = cup_volumes(_R, _H, _t)
    _ring = [{"x": 100 * float(c[0]), "y": 100 * float(c[1])} for c in np.vstack([_corners[:_n], _corners[:1]])]
    _fan = [{"x1": 0.0, "y1": 0.0, "x2": 100 * float(c[0]), "y2": 100 * float(c[1])} for c in _corners[:_n]]
    _circle = [{"x": 100 * _R * math.cos(a), "y": 100 * _R * math.sin(a)} for a in np.linspace(0, 2 * np.pi, 121)]
    _inner = [{"x": 100 * (_R - _t) * math.cos(a), "y": 100 * (_R - _t) * math.sin(a)} for a in np.linspace(0, 2 * np.pi, 121)]
    _top = ObservablePlot(
        """
        Plot.plot({
            width, height, title: "top view",
            x: { domain: [-5, 5], label: "cm" },
            y: { domain: [-5, 5], label: "cm" },
            marks: [
                Plot.line(inner, { x: "x", y: "y", fill: "#b45b1b", fillOpacity: 0.3, stroke: null }),
                Plot.line(circle, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "3,3" }),
                Plot.link(fan, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeOpacity: 0.5 }),
                Plot.line(ring, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"inner": _inner, "circle": _circle, "fan": _fan, "ring": _ring},
        width=300,
        height=300,
    )
    _R_cm, _H_cm, _t_cm = 100 * _R, 100 * _H, 100 * _t
    _walls = [{"x1": -_R_cm, "x2": -_R_cm + _t_cm, "y1": 0, "y2": _H_cm}, {"x1": _R_cm - _t_cm, "x2": _R_cm, "y1": 0, "y2": _H_cm},
              {"x1": -_R_cm, "x2": _R_cm, "y1": 0, "y2": _t_cm}]
    _hole = [{"x1": -_R_cm + _t_cm, "x2": _R_cm - _t_cm, "y1": _t_cm, "y2": _H_cm}]
    _side = ObservablePlot(
        """
        Plot.plot({
            width, height, title: "cut through the middle",
            x: { domain: [-5, 5], label: "cm" },
            y: { domain: [-0.5, 11], label: "cm" },
            marks: [
                Plot.rect(hole, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#b45b1b", fillOpacity: 0.3 }),
                Plot.rect(walls, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#246bce", fillOpacity: 0.6 }),
                Plot.rect([{ x1: -r, x2: r, y1: 0, y2: h }], { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "none",
                                                               stroke: "#222222", strokeDasharray: "6,4" }),
            ],
        })
        """,
        variables={"hole": _hole, "walls": _walls, "r": _R_cm, "h": _H_cm},
        width=300,
        height=300,
    )
    mo.vstack(
        [
            cup,
            mo.hstack([_top, _side], justify="start", gap=1),
            mo.md(
                rf"""
                The {len(_tris)} face triangles give $V = {1e6 * v_tet:.1f}$ cm³ for the {_n}-sided hull; the cylinder holds {1e6 * hull_cyl:.1f} cm³.
                Blue: the material, {1e6 * material:.1f} cm³. Orange: the cavity, {1e6 * cavity:.1f} cm³, which the hull fills.
                The hull holds {hull_cyl / material:.2f} times the material. Purple: the fan from the centre in the top view.
                """
            ),
        ],
        gap=0.6,
    )
    return cavity, hull_cyl, material, v_tet


@app.cell(hide_code=True)
def _(cavity, cup, hull_cyl, material, mo, v_tet):
    _n = int(cup.values["n"])
    mo.md(rf"""
    **Analogy.** Cut a round cake from its centre into slices. The slices fill the cake, and their volumes add up.

    **Do.** Predict first, then drag to check:

    1. Set $n = 3$. Which share of the cylinder does the hull keep?
    2. Raise $n$ to 64. How close does $V$ come to the cylinder?
    3. Drag $t$ from 4 mm to 1 mm. Does the hull volume change?

    **Observe.** With {_n} sides the hull keeps {100 * v_tet / hull_cyl:.1f} % of the cylinder.
    The closed form is $\tfrac{{n}}{{2}} R^2 \sin\tfrac{{2\pi}}{{n}}\,H$, and `test_tetrahedra_match_qhull_and_the_closed_form` checks it.
    The cavity, {100 * cavity / material:.0f} % of the material, decides how wrong a single hull is.
    A mug of hull volume would weigh {hull_cyl / material:.1f} times too much at a fixed density.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_volume = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_volume])
    return (check_volume,)


@app.cell(hide_code=True)
def _(check_volume, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_volume.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = settings()
    mo.md(rf"""
    ## 3. CoACD: cut until every part is almost convex

    One hull fills the cavity of a mug (section 2). Many small parts can follow its wall. But how many, and where to cut?
    CoACD measures how far a part is from its hull with its concavity (paper, section 4.1).
    The concavity is a Hausdorff distance (T4) between the part and its hull, on their boundaries and inside.
    Inside distances are slow to sample. So the code takes $R_v$, the radius of a sphere with the volume gap (eq. 5).
    It uses $\max(H_b,\ k R_v)$ with $k = {_s["rv_k"]}$ (eq. 6; `src/cost.cpp`, lines 76 to 82).
    A tree search picks a plane that cuts each part above the threshold. Both halves go back in the queue (Algorithm 1).
    Then neighbours merge while the merged part still passes (section 6.5).
    The threshold acts on a scaled mesh: its longest side $L$ becomes 2 (`public/coacd.cpp`, line 77).
    The plan below is ours: radial cuts of the mug wall and one bottom part, judged by the same test.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    coacd = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{conc} &= \tfrac{2}{L}\max\big(H_b,\ 0.3\,R_v\big),\ R_v = \sqrt[3]{3\,\Delta V / 4\pi} \\[4pt]"
                r"m &= \note{mm}{\tangle{m}},\quad \text{accept if conc} < \note{ee}{\tangle{eps}}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 8, "min_value": 2, "max_value": 30, "step": 1, "digits": 0, "color": MODEL},
                "eps": {"value": 0.05, "min_value": 0.01, "max_value": 0.30, "step": 0.005, "digits": 3, "color": MODEL},
            },
            notes={"mm": "radial pieces of the wall", "ee": "concavity threshold"},
            theme="light",
        )
    )
    return (coacd,)


@app.cell(hide_code=True)
def _(ObservablePlot, coacd, cup, mo):
    _s = settings()
    _R, _H, _t = _s["mug_radius_m"], _s["mug_height_m"], cup.values["t"] / 1000.0
    _m, _eps = int(coacd.values["m"]), coacd.values["eps"]
    plan = cut_plan(_R, _H, _t, _m, _eps)
    _ri = _R - _t
    _pieces = []
    for _j in range(_m):
        _a0, _a1 = 2 * np.pi * _j / _m, 2 * np.pi * (_j + 1) / _m
        _arc = np.linspace(_a0, _a1, 16)
        _outline = [(_R * math.cos(a), _R * math.sin(a)) for a in _arc] + [(_ri * math.cos(a), _ri * math.sin(a)) for a in _arc[::-1]]
        _outline.append(_outline[0])
        _pieces += [{"x": 100 * x, "y": 100 * y, "j": _j} for x, y in _outline]
    _chords = [{"x1": 100 * _ri * math.cos(2 * np.pi * j / _m), "y1": 100 * _ri * math.sin(2 * np.pi * j / _m),
                "x2": 100 * _ri * math.cos(2 * np.pi * (j + 1) / _m), "y2": 100 * _ri * math.sin(2 * np.pi * (j + 1) / _m)}
               for j in range(_m)]
    _ring = ObservablePlot(
        """
        Plot.plot({
            width, height, title: "top view of the wall pieces and their hull chords",
            x: { domain: [-5, 5], axis: null },
            y: { domain: [-5, 5], axis: null },
            marks: [
                Plot.line(pieces, { x: "x", y: "y", z: "j", fill: ok ? "#147a68" : "#b45b1b", fillOpacity: 0.45,
                                    stroke: "#444444", strokeWidth: 0.8 }),
                Plot.link(chords, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#222222", strokeDasharray: "3,2" }),
            ],
        })
        """,
        variables={"pieces": _pieces, "chords": _chords, "ok": plan["pass"]},
        width=300,
        height=300,
    )
    _rows = []
    for _mm in range(2, 31):
        _p = cut_plan(_R, _H, _t, _mm, _eps)
        _rows += [{"m": _mm, "c": _p["hb"], "k": "H_b (sagitta)"}, {"m": _mm, "c": _p["rv"], "k": "0.3 R_v (volume gap)"}]
    _curve = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["H_b (sagitta)", "0.3 R_v (volume gap)"], range: ["#6f5cbd", "#b45b1b"] },
            x: { domain: [2, 30], label: "wall pieces m" },
            y: { type: "log", domain: [0.005, 0.6], grid: true, label: "scaled concavity of one piece (log)",
                 ticks: [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5], tickFormat: (d) => String(d) },
            marks: [
                Plot.ruleY([eps], { stroke: "#222222", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "m", y: "c", stroke: "k", strokeWidth: 2 }),
                Plot.dot([now], { x: "m", y: "c", fill: "#222222", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "eps": _eps, "now": {"m": _m, "c": plan["piece"]}},
        width=380,
        height=300,
    )
    mo.vstack(
        [
            coacd,
            mo.hstack([_ring, _curve], justify="start", gap=1),
            mo.md(
                rf"""
                The whole mug scores {plan["whole"]:.3f}: far above {_eps:.3f}, so CoACD cuts it.
                One of {_m} wall pieces scores {plan["piece"]:.4f} ({"passes" if plan["pass"] else "fails"}): sagitta term {plan["hb"]:.4f}, volume term {plan["rv"]:.4f}.
                With $L = {100 * plan["L"]:.0f}$ cm the threshold allows {1000 * plan["eps_m"]:.2f} mm. Green pieces pass, orange pieces fail.
                """
            ),
        ],
        gap=0.6,
    )
    return (plan,)


@app.cell(hide_code=True)
def _(coacd, cup, mo, plan):
    _s = settings()
    _eps = coacd.values["eps"]
    _need = fewest_pieces(_s["mug_radius_m"], _s["mug_height_m"], cup.values["t"] / 1000.0, _eps)
    _parts = None if _need is None else _need + 1
    mo.md(rf"""
    **Analogy.** Tile a curved wall with flat tiles. Smaller tiles leave smaller gaps behind them.

    **Do.** Predict first, then drag to check:

    1. Raise $m$ until the pieces turn green. Which term decides the count?
    2. Set the threshold to 0.1. How many pieces does the plan need now?
    3. Make the wall thicker in section 2. Does the plan need more or fewer pieces?

    **Observe.** At threshold {_eps:.3f} this plan needs {_need} wall pieces and one bottom: {_parts} parts.
    The plugin allows at most {_s["max_parts"]} (`objects_r2s2r.py`, line 91).
    With more parts than the limit, CoACD 1.0.14 merges the cheapest pairs (`src/process.cpp`, lines 364 to 378).
    It stops when the limit holds.
    The merged parts can then exceed the threshold.
    The plugin runs CoACD with a lighter tree search than the default (lines 92 to 93).
    It uses {_s["mcts_iterations"]} iterations, {_s["mcts_nodes"]} nodes and depth {_s["mcts_max_depth"]}.
    A manifold step first rebuilds the surface at resolution {_s["preprocess_resolution"]}; it inflates the mesh a little.
    `undo_inflation` moves the outer faces back, by at most {1000 * _s["inflation_cap_m"]:.0f} mm (lines 539 to 559).
    The test `test_coacd_parts_are_convex` checks 1 to {_s["max_parts"]} parts per object, each convex (`tests/test_objects_r2s2r.py`, lines 123 to 131).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_coacd = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_coacd])
    return (check_coacd,)


@app.cell(hide_code=True)
def _(check_coacd, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_coacd.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why the monotone chain finds the hull": mo.md(r"""
            Why sort first? Along the lower hull from left to right, the $x$ values grow. So the sorted order visits its corners in order.
            Why pop at a non-left turn? Let $h_{-2}, h_{-1}, p$ turn right or go straight (T1).
            Then $h_{-1}$ lies above or on the segment from $h_{-2}$ to $p$. It cannot be a corner of the lower hull (T2).
            Why stop at a left turn? Every earlier corner already passed this test with the points before it.
            Each point enters once and leaves at most once, so a pass costs $O(n)$ after the $O(n \log n)$ sort.
            The test `test_monotone_chain_matches_qhull` compares 30 clouds with Qhull.
            """),
            "Derivation: the volume of a regular prism hull": mo.md(r"""
            Why tetrahedra? A tetrahedron is the simplest solid with flat faces, and its volume is one determinant (T3).
            Join the inside point $o$ to each face triangle. The tetrahedra meet only on shared faces and fill the hull.
            For the $n$-sided prism of radius $R$: its base has area $\tfrac{n}{2} R^2 \sin\tfrac{2\pi}{n}$, so $V = \tfrac{n}{2}R^2\sin\tfrac{2\pi}{n}\,H$.
            As $n$ grows, $\tfrac{n}{2}\sin\tfrac{2\pi}{n} \to \pi$: the cylinder.
            """),
            "Derivation: the concavity of a wall piece": mo.md(r"""
            Why the sagitta? A wall piece of angle $\theta = 2\pi/m$ has a concave inner arc. Its hull replaces that arc by the chord.
            The worst distance between arc and chord (T4) is at the middle: $s = r\,(1 - \cos\tfrac{\theta}{2})$ with $r = R - t$.
            Why the segment area? The volume gap is the circular segment, $\tfrac{r^2}{2}(\theta - \sin\theta)$, times the wall height $H - t$.
            Why scale by $2/L$? CoACD moves the mesh into a box whose longest side is 2 (`src/model_obj.cpp`, lines 622 to 649).
            For the whole mug the worst gap is $\min(R - t,\ H - t)$. It runs from the middle of the opening to the wall or the bottom.
            The test `test_segment_area_and_sagitta` checks the area with a grid and the Hausdorff distance with sampled points.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _s = settings()
    _wall = 0.004
    _need = fewest_pieces(_s["mug_radius_m"], _s["mug_height_m"], _wall, _s["threshold"])
    _whole = cut_plan(_s["mug_radius_m"], _s["mug_height_m"], _wall, _need, _s["threshold"])["whole"]
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** Explain to a friend why CoACD cuts a mug into many parts at threshold {_s["threshold"]}.
            Explain also why a tea tin stays one part. Take a wall of {1000 * _wall:.0f} mm. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            A tin is a cylinder: convex, so its hull is the tin and its concavity is 0. One part passes.
            A mug has a cavity: its scaled concavity is {_whole:.2f}, far above {_s["threshold"]}.
            Each cut makes the curved wall pieces flatter. A piece passes when its gap to its hull drops below 2.5 % of the mug height.
            In our radial plan the volume term $0.3\,R_v$ decides: {_need} wall pieces plus the bottom pass.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and its last derivation.
            Then read the CoACD paper, sections 4.1 and 4.2 (concavity) and Algorithm 1.
            [Where the robot stands](50_where_the_robot_stands.py) turns the hull of a table top into its smallest box.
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
