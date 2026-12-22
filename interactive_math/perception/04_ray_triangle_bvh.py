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
def ray_triangle(origin, direction, a, b, c):
    """Solve origin + t d = A + u (B - A) + v (C - A). Returns (t, u, v), or None if the ray is parallel to the triangle.

    The solution uses Cramer's rule in the order of Moller and Trumbore (1997). The ray hits if
    t > 0, u >= 0, v >= 0 and u + v <= 1.
    """
    e1, e2 = b - a, c - a
    p = np.cross(direction, e2)
    det = float(e1 @ p)
    if abs(det) < 1e-12:
        return None
    s = origin - a
    q = np.cross(s, e1)
    return float(e2 @ q) / det, float(s @ p) / det, float(direction @ q) / det


@app.function
def is_hit(tuv):
    """True if the solution of ray_triangle lies on the ray and inside the triangle."""
    return tuv is not None and tuv[0] > 0 and tuv[1] >= 0 and tuv[2] >= 0 and tuv[1] + tuv[2] <= 1


@app.function
def slab_intervals(origin, direction, low, high):
    """For each axis, the interval (t_in, t_out) in which the ray is between the two planes of the box."""
    out = []
    for o, d, lo, hi in zip(origin, direction, low, high):
        if d == 0.0:
            out.append((-math.inf, math.inf) if lo <= o <= hi else (math.inf, -math.inf))
        else:
            t0, t1 = (lo - o) / d, (hi - o) / d
            out.append((min(t0, t1), max(t0, t1)))
    return out


@app.function
def ray_box(origin, direction, low, high):
    """Entry distance of the ray into the box, or infinity if it misses."""
    parts = slab_intervals(origin, direction, low, high)
    enter, leave = max(0.0, max(p[0] for p in parts)), min(p[1] for p in parts)
    return enter if enter <= leave else math.inf


@app.function
def terrain(k):
    """A bumpy ground of 2^k triangles, 20 m x 20 m, in front of the sensor. Shape (2^k, 3, 3)."""
    ny = 2 ** ((k - 1) // 2)
    nx = 2 ** (k - 1) // ny
    x, y = np.linspace(1.0, 21.0, nx + 1), np.linspace(-10.0, 10.0, ny + 1)
    gx, gy = np.meshgrid(x, y, indexing="ij")
    p = np.stack([gx, gy, 0.35 * np.sin(0.9 * gx) * np.cos(0.7 * gy)], axis=-1)
    a, b, c, d = p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]
    return np.concatenate([np.stack([a, b, c], axis=2).reshape(-1, 3, 3), np.stack([a, c, d], axis=2).reshape(-1, 3, 3)])


@app.function
def build_tree(tris):
    """A binary tree of boxes over 2^k triangles: split at the median of the longest side until one triangle is left.

    Returns (order, levels). levels[l] = (low, high) of the 2^l boxes of level l; the children of box i are 2i and 2i + 1.
    Leaf i holds triangle order[i].
    """
    n = len(tris)
    centres, order, levels = tris.mean(axis=1), np.arange(n), []
    for level in range(int(round(math.log2(n))) + 1):
        groups = order.reshape(2**level, -1)
        corners = tris[groups].reshape(2**level, -1, 3)
        levels.append((corners.min(axis=1), corners.max(axis=1)))
        if groups.shape[1] > 1:
            pts = centres[groups]
            axis = np.argmax(pts.max(axis=1) - pts.min(axis=1), axis=1)
            keys = np.take_along_axis(pts, axis[:, None, None], axis=2)[:, :, 0]
            order = np.take_along_axis(groups, np.argsort(keys, axis=1, kind="stable"), axis=1).reshape(-1)
    return order, levels


@app.function
def cast_tree(origin, direction, tris, tree):
    """First hit through the tree. Returns (t, index of the triangle, box tests, triangle tests)."""
    order, levels = tree
    best, best_id, boxes, triangles = math.inf, -1, 1, 0
    stack = [(ray_box(origin, direction, levels[0][0][0], levels[0][1][0]), 0, 0)]
    while stack:
        enter, level, i = stack.pop()
        if enter >= best:
            continue
        if level == len(levels) - 1:
            triangles += 1
            tuv = ray_triangle(origin, direction, *tris[order[i]])
            if is_hit(tuv) and tuv[0] < best:
                best, best_id = tuv[0], int(order[i])
            continue
        low, high = levels[level + 1]
        children = [(ray_box(origin, direction, low[j], high[j]), level + 1, j) for j in (2 * i, 2 * i + 1)]
        boxes += 2
        stack += sorted(children, reverse=True)  # the nearer child comes off the stack first
    return best, best_id, boxes, triangles


@app.function
def cast_all(origin, direction, tris):
    """First hit by brute force: every triangle, no tree. Returns (t, index)."""
    a, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    det = np.where(np.abs(det) < 1e-12, np.nan, det)
    s = origin - a
    q = np.cross(s, e1)
    t, u, v = np.einsum("ij,ij->i", e2, q) / det, np.einsum("ij,ij->i", s, p) / det, q @ direction / det
    t = np.where((t > 0) & (u >= 0) & (v >= 0) & (u + v <= 1), t, np.inf)
    i = int(np.argmin(t))
    return (float(t[i]), i) if np.isfinite(t[i]) else (math.inf, -1)


@app.function
def beams(count, seed=0):
    """Seeded unit directions of LiDAR beams that look forward and down."""
    rng = np.random.default_rng(seed)
    azimuth = np.radians(rng.uniform(-25.0, 25.0, count))
    elevation = np.radians(rng.uniform(-25.0, -6.0, count))
    return np.stack([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)], axis=1)


@app.function
def mean_tests(k, count=24):
    """Mean number of box tests plus triangle tests for one beam on the terrain with 2^k triangles."""
    tris = terrain(k)
    tree = build_tree(tris)
    origin = np.array([0.0, 0.0, 1.8])
    return float(np.mean([sum(cast_tree(origin, d, tris, tree)[2:]) for d in beams(count)]))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Which three unknowns does the ray-triangle test solve for?",
         "The distance t along the ray and the weights u and v of two corners. Three coordinates give three equations."),
        ("When does the solution (t, u, v) count as a hit?",
         "When t > 0, u >= 0, v >= 0 and u + v <= 1."),
        ("How does the slab test decide whether a ray enters a box?",
         "Each axis gives an interval of t. The ray enters if the three intervals share a common part."),
        ("Why may a renderer skip all triangles in a box that the ray misses?",
         "Every triangle lies inside its box, so a ray that misses the box misses them all."),
        ("Why does a tree of boxes need about log n tests for one beam?",
         "Each level halves the triangles. If the beam enters only a few boxes per level, the work grows with the number of levels."),
        ("When does the tree lose its advantage?",
         "When many boxes overlap or the beam grazes along many of them. Then it enters most branches."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A ray: origin plus distance",
         "Every point of a ray is its origin plus a distance t >= 0 along its direction."),
        ("T2", "Three equations, three unknowns",
         "A linear system with three equations, three unknowns and a determinant other than 0 has exactly one solution."),
        ("T3", "A box contains its content",
         "A ray that misses a box misses everything inside that box."),
        ("T4", "k halvings reach one",
         "A set of 2^k items has one item left after k halvings."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("H", "Hit test of one triangle", ["T1", "T2"]),
        ("S", "Box test by overlapping intervals", ["T1"]),
        ("L", "Tree: about log n tests", ["H", "S", "T3", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "How often can you halve 1,024 items until one is left?",
         "10 times", ["512 times", "32 times", "1,023 times"],
         "1,024 is 2 to the power 10. The answer 512 is one halving, and 32 is the square root."),
        ("footing", "A pixel has the weights 0.2, 0.3 and 0.5 in a triangle. Where is it?",
         "Inside", ["Outside", "On a side", "On a corner"],
         "All weights are positive and sum to 1. "
         "If this was new, read [Visibility and the depth buffer](03_visibility_z_buffer.py), section 1."),
        (1, "The solver returns t = 3, u = 0.7 and v = 0.6. Does the beam hit the triangle?",
         "No, it passes beside it", ["Yes, at a distance of 3", "Yes, but at a corner", "No, it is behind the sensor"],
         "u + v is 1.3, so the third weight is -0.3. The beam meets the plane outside the triangle."),
        (1, "The solver returns t = -2, u = 0.2 and v = 0.2. What does that mean?",
         "The triangle is behind the sensor", ["The beam hits at a distance of 2", "The beam is parallel to the triangle"],
         "The line through the beam meets the triangle, but against the direction of the beam. A parallel beam has no solution."),
        (2, "A ray is between the x planes for t from 2 to 5, and between the y planes for t from 6 to 8. What happens?",
         "It misses the box", ["It enters the box at 2", "It enters the box at 6", "It enters the box at 5"],
         "The two intervals share no t. The ray leaves the x slab before it reaches the y slab."),
        (2, "A ray enters the box of a chair. What do you know about the chair?",
         "The ray can still miss it", ["The ray hits it at the entry point", "The ray hits it somewhere in the box"],
         "The box test only rules things out. A chair leaves much of its box empty, so the triangles need their own test."),
        (3, "A mesh grows from 1,000 to 1,000,000 triangles. By which factor does the number of levels grow?",
         "About 2", ["About 1,000", "About 32", "About 10"],
         "The levels are log2 n: about 10 and about 20. The square root would give 32."),
        (3, "The robot arm moves a little between two images. What is the cheap update of the tree?",
         "Keep the tree and recompute its boxes", ["Keep the tree and its old boxes", "Test all triangles for this image"],
         "Old boxes no longer contain the moved triangles, so hits get lost. New boxes on the old tree stay correct. "
         "They only fit less well after large motions."),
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
def test_hit_point_lies_on_the_ray_and_in_the_plane():
    rng = np.random.default_rng(3)
    for _ in range(200):
        a, b, c = rng.normal(size=(3, 3))
        o, d = rng.normal(size=3) * 3, rng.normal(size=3)
        t, u, v = ray_triangle(o, d, a, b, c)
        assert np.allclose(o + t * d, (1 - u - v) * a + u * b + v * c, atol=1e-6 * (1 + abs(t)))


@app.function
def test_ray_triangle_equals_a_linear_solver():
    rng = np.random.default_rng(6)
    for _ in range(200):
        a, b, c = rng.normal(size=(3, 3))
        o, d = rng.normal(size=3), rng.normal(size=3)
        x = np.linalg.solve(np.column_stack([-d, b - a, c - a]), o - a)
        assert np.allclose(x, ray_triangle(o, d, a, b, c), rtol=1e-6, atol=1e-6)


@app.function
def test_parallel_ray_has_no_solution():
    a, b, c = np.eye(3)[0], np.eye(3)[1], np.zeros(3)
    assert ray_triangle(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), a, b, c) is None


@app.function
def test_ray_box_against_small_steps():
    # Walk along the ray in steps of 1 mm and look for the first point inside the box.
    rng = np.random.default_rng(9)
    ts = np.arange(0.0, 12.0, 1e-3)
    for _ in range(60):
        low = rng.uniform(-3, 2, 3)
        high = low + rng.uniform(0.5, 3, 3)
        o, d = rng.uniform(-4, 4, 3), rng.normal(size=3)
        d /= np.linalg.norm(d)
        pts = o + ts[:, None] * d
        inside = np.all((pts >= low) & (pts <= high), axis=1)
        enter = ray_box(o, d, low, high)
        if inside.any():
            assert abs(ts[np.argmax(inside)] - enter) < 1.1e-3
        elif enter < 12.0:  # a corner cut shorter than one step can be missed by the walk
            leave = min(p[1] for p in slab_intervals(o, d, low, high))
            assert leave - enter < 1.1e-3


@app.function
def test_tree_gives_the_same_hit_as_brute_force():
    tris = terrain(9)
    tree = build_tree(tris)
    origin = np.array([0.0, 0.0, 1.8])
    hits = 0
    for d in beams(200, seed=4):
        t, _, _, _ = cast_tree(origin, d, tris, tree)
        t_all, i_all = cast_all(origin, d, tris)
        hits += i_all >= 0
        assert t == t_all or abs(t - t_all) < 1e-9
    assert hits > 150


@app.function
def test_each_box_contains_its_triangles():
    tris = terrain(7)
    order, levels = build_tree(tris)
    assert sorted(order.tolist()) == list(range(len(tris)))
    for level, (low, high) in enumerate(levels):
        corners = tris[order.reshape(2**level, -1)].reshape(2**level, -1, 3)
        assert np.all(corners >= low[:, None] - 1e-12) and np.all(corners <= high[:, None] + 1e-12)


@app.function
def test_tests_grow_like_the_levels():
    # 64 times more triangles: brute force costs 64 times more, the tree less than 3 times more.
    small, large = mean_tests(6), mean_tests(12)
    assert len(terrain(12)) == 4096 and large < 3.0 * small and large < 4096 / 20


@app.function
def test_quiz_answers():
    assert math.log2(1024) == 10 and abs(0.2 + 0.3 + 0.5 - 1.0) < 1e-12
    assert not is_hit((3.0, 0.7, 0.6)) and not is_hit((-2.0, 0.2, 0.2)) and is_hit((3.0, 0.2, 0.2))
    # x slab for t in 2..5, y slab for t in 6..8: a ray along (1, 1).
    assert slab_intervals((0, 0), (1, 1), (2, 6), (5, 8)) == [(2.0, 5.0), (6.0, 8.0)]
    assert math.isinf(ray_box((0, 0), (1, 1), (2, 6), (5, 8)))
    assert abs(math.log2(1e6) / math.log2(1e3) - 2.0) < 1e-12


@app.function
def test_teach_back_numbers():
    assert 2**17 == 131072 and 32 * 512 * 10 == 163840
    assert ray_box((0, 0), (1, 0.5), (2, 0), (4, 3)) == 2.0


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

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Rays, triangles and trees: how a simulated LiDAR sees

    A LiDAR sends out a beam and measures the distance to the first surface. A simulator must do the same with a mesh.
    One turn of our simulated sensor has 32 x 512 beams, and it makes 10 turns per second.
    A mesh can have a million triangles. Testing each beam against each triangle is hopeless.
    This notebook builds the test for one triangle, then the tree that avoids almost all tests.

    | Where this idea lives in the repository | File |
    |---|---|
    | A LiDAR in a simulated building, all beams of a turn in one call | [`integrations/plain_slam/scene.py`](../../integrations/plain_slam/scene.py) |
    | Three odometry methods on simulated LiDAR loops | [`integrations/pelorus/README.md`](../../integrations/pelorus/README.md) |
    | A GPU renderer that updates its tree and casts one ray per pixel | [`fundamentals/gpu_physics/mjwarp_render.py`](../../fundamentals/gpu_physics/mjwarp_render.py) |
    | Convex parts for collision checks | [`real2sim2real/41_convex_hull_decomposition.py`](../real2sim2real/41_convex_hull_decomposition.py) |
    | Rays through soft Gaussians instead of hard triangles | [`real2sim2real/31_3dgrt_ray_tracing.py`](../real2sim2real/31_3dgrt_ray_tracing.py) |

    Data to try this on: [our simulated LiDAR loops](https://huggingface.co/datasets/anatolicvs/simulated-lidar-imu-loops) hold the clouds of a robot on a 132 m path.

    Notation: $o$ is the origin of the ray and $d$ its direction. $t$ is the distance along it. $n$ is the number of triangles.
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
    ## 1. One beam, one triangle

    The beam is $o + t\,d$ (T1). The triangle is flat, so each of its points is $A + u\,(B - A) + v\,(C - A)$.
    The beam hits where both describe the same point. That is one equation for each of $x$, $y$ and $z$.
    The unknowns are $t$, $u$ and $v$. Three equations fix three unknowns (T2).
    So one small linear system tells the distance and the place on the triangle at once.
    The place decides: $u$ and $v$ must not be negative, and $u + v$ must not exceed 1.

    The sensor stands at $o = (0, 0, 1)$. The triangle has $A = (4, -1, 0)$, $B = (4, 1.5, 0.2)$ and $C = (5, 0, 2.2)$.
    Aim the beam. Drag the colored numbers sideways, or click one to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    aim = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{pmatrix} 0 \\ 0 \\ 1 \end{pmatrix} + t \begin{pmatrix} 1 \\ \note{yy}{\tangle{dy}} \\ \note{zz}{\tangle{dz}} \end{pmatrix}"
                r" = A + u\,(B - A) + v\,(C - A)"
            ),
            parameters={
                "dy": {"value": 0.05, "min_value": -0.5, "max_value": 0.5, "step": 0.01, "digits": 2, "color": DATA},
                "dz": {"value": -0.10, "min_value": -0.4, "max_value": 0.4, "step": 0.01, "digits": 2, "color": DATA},
            },
            notes={"yy": "aim left or right", "zz": "aim up or down"},
            theme="light",
        )
    )
    return (aim,)


@app.cell(hide_code=True)
def _(ObservablePlot, aim, mo):
    _o = np.array([0.0, 0.0, 1.0])
    _tri = np.array([[4.0, -1.0, 0.0], [4.0, 1.5, 0.2], [5.0, 0.0, 2.2]])

    def _solve(vals):
        return ray_triangle(_o, np.array([1.0, vals["dy"], vals["dz"]]), *_tri)

    t_hit, u_hit, v_hit = _solve(aim.values)
    _t0, _u0, _v0 = _solve(aim.committed_values)
    aim_hit = is_hit((t_hit, u_hit, v_hit))
    aim_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-1.2, 2.2], grid: true, label: "u" },
            y: { domain: [-1.2, 2.2], grid: true, label: "v" },
            marks: [
                Plot.line(tri, { x: "u", y: "v", fill: "#6f5cbd", fillOpacity: 0.2, stroke: "#6f5cbd", strokeWidth: 2, curve: "linear-closed" }),
                Plot.text(tri, { x: "tu", y: "v", text: "name", fontSize: 15, fill: "#222222" }),
                Plot.dot(old, { x: "u", y: "v", stroke: "#888888", r: 6, clip: true }),
                Plot.dot(now, { x: "u", y: "v", fill: hit ? "#147a68" : "#b45b1b", r: 7, clip: true }),
            ],
        })
        """,
        variables={
            "tri": [{"name": "A", "u": 0, "tu": -0.13, "v": 0}, {"name": "B", "u": 1, "tu": 1.13, "v": 0},
                    {"name": "C", "u": 0, "tu": -0.13, "v": 1}],
            "now": [{"u": u_hit, "v": v_hit}], "old": [{"u": _u0, "v": _v0}], "hit": bool(aim_hit),
        },
        width=440,
        height=380,
    )
    mo.vstack(
        [
            aim,
            aim_plot,
            mo.md(
                rf"""
                The solution is $t = {t_hit:.2f}$, $u = {u_hit:.2f}$, $v = {v_hit:.2f}$ and $u + v = {u_hit + v_hit:.2f}$: **{"a hit" if aim_hit else "a miss"}**.
                The plot shows the plane of the triangle in the coordinates $u$ and $v$. There, every triangle looks like this one.
                The gray ring is the beam before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return aim_hit, t_hit, u_hit, v_hit


@app.cell(hide_code=True)
def _(aim, aim_hit, mo, t_hit, u_hit, v_hit):
    _d = math.sqrt(1.0 + aim.values["dy"] ** 2 + aim.values["dz"] ** 2)
    mo.md(rf"""
    **Analogy.** You throw a dart at a kite. The plane of the kite tells when the dart arrives.
    The two weights tell whether it lands on the kite or flies past.

    **Do.** Predict first, then drag to check:

    1. Aim at corner $A$. Which values do $u$ and $v$ take?
    2. Leave the triangle across the side $BC$. Which of the three conditions breaks?
    3. Find the beam with the smallest $t$ that still hits.

    **Observe.** The beam direction has length {_d:.3f}, so this $t$ is a range of {t_hit * _d:.2f} m.
    The weight of corner $A$ is $1 - u - v = {1 - u_hit - v_hit:.2f}$. {"All three weights are positive." if aim_hit else "At least one of the three weights is negative, so the sensor hears nothing from this triangle."}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_triangle = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_triangle])
    return (check_triangle,)


@app.cell(hide_code=True)
def _(check_triangle, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_triangle.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Ask the box first

    Most beams miss most objects, and each miss costs a full triangle test. Can one cheap test rule out a whole chair?
    Put the chair into a box with sides along the axes. A beam that misses the box misses the chair (T3).
    For the box, look at one axis at a time. Two parallel planes bound it there.
    The beam is between them from one $t$ to another, because $o_x + t\,d_x$ reaches each plane once (T1).
    The beam is in the box while it is between all pairs of planes. So the intervals must overlap.

    The picture shows two axes, seen from above. The sensor sits at $(0, 0)$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    slab = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x:\quad & \note{x0}{\tangle{xl}} \le t \cos \note{aa}{\tangle{a}}^\circ \le \note{x1}{\tangle{xh}} \\"
                r"y:\quad & \note{y0}{\tangle{yl}} \le t \sin \tangle{a}^\circ \le \note{y1}{\tangle{yh}}"
                r"\end{aligned}"
            ),
            parameters={
                "a": {"value": 25, "min_value": 1, "max_value": 85, "step": 1, "digits": 0, "color": DATA},
                "xl": {"value": 3.0, "min_value": 0.5, "max_value": 5.0, "step": 0.1, "digits": 1, "color": MODEL},
                "xh": {"value": 6.0, "min_value": 5.1, "max_value": 9.5, "step": 0.1, "digits": 1, "color": MODEL},
                "yl": {"value": 2.0, "min_value": 0.2, "max_value": 3.0, "step": 0.1, "digits": 1, "color": MODEL},
                "yh": {"value": 4.0, "min_value": 3.1, "max_value": 5.8, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={"aa": "beam angle in degrees", "x0": "left", "x1": "right", "y0": "bottom", "y1": "top"},
            theme="light",
        )
    )
    return (slab,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, slab):
    _v, _v0 = slab.values, slab.committed_values
    _d = (math.cos(math.radians(_v["a"])), math.sin(math.radians(_v["a"])))
    _d0 = (math.cos(math.radians(_v0["a"])), math.sin(math.radians(_v0["a"])))
    _low, _high = (_v["xl"], _v["yl"]), (_v["xh"], _v["yh"])
    spans = slab_intervals((0.0, 0.0), _d, _low, _high)
    t_in, t_out = max(spans[0][0], spans[1][0]), min(spans[0][1], spans[1][1])
    slab_hit = t_in <= t_out
    _inside = [{"x": _t * _d[0], "y": _t * _d[1]} for _t in (t_in, t_out)] if slab_hit else []
    top_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 10], grid: true, label: "x (m)" },
            y: { domain: [0, 6], grid: true, label: "y (m)" },
            marks: [
                Plot.rect(box, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#6f5cbd", fillOpacity: 0.2, stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.line(old, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(ray, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2, clip: true }),
                Plot.line(inside, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 7, clip: true }),
                Plot.dot([[0, 0]], { fill: "#222222", r: 6 }),
            ],
        })
        """,
        variables={
            "box": [{"x1": _low[0], "x2": _high[0], "y1": _low[1], "y2": _high[1]}], "inside": _inside,
            "ray": [{"x": 0, "y": 0}, {"x": 12 * _d[0], "y": 12 * _d[1]}],
            "old": [{"x": 0, "y": 0}, {"x": 12 * _d0[0], "y": 12 * _d0[1]}],
        },
        width=420,
        height=290,
    )
    span_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 70,
            x: { domain: [0, 12], grid: true, label: "t (m)" },
            y: { label: null, domain: ["x slab", "y slab", "both"] },
            marks: [
                Plot.barX(rows, { x1: "lo", x2: "hi", y: "axis", fill: d => d.axis == "both" ? "#147a68" : "#b9a8ff", insetTop: 12, insetBottom: 12, clip: true }),
            ],
        })
        """,
        variables={
            "rows": [{"axis": _n, "lo": _s[0], "hi": min(_s[1], 40.0)} for _n, _s in zip(("x slab", "y slab"), spans)]
            + ([{"axis": "both", "lo": t_in, "hi": t_out}] if slab_hit else [])
        },
        width=330,
        height=290,
    )
    mo.vstack(
        [
            slab,
            mo.hstack([top_plot, span_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the beam and the box. Right: the stretch of $t$ between each pair of planes, and their common part.
                The x slab holds the beam from {spans[0][0]:.2f} to {spans[0][1]:.2f} m. The y slab holds it from {spans[1][0]:.2f} to {spans[1][1]:.2f} m.
                {f"It is in the box from {t_in:.2f} to {t_out:.2f} m." if slab_hit else "The two stretches share nothing, so the beam misses the box."}
                """
            ),
        ],
        gap=0.6,
    )
    return slab_hit, t_in, t_out


@app.cell(hide_code=True)
def _(mo, slab_hit, t_in, t_out):
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Turn the beam until it just touches the upper left corner. What happens to the bar "both"?
    2. Which angle gives the longest way through the box?
    3. Make the box taller. Which of the two bars grows?

    **Observe.** The later entry is at {t_in:.2f} m and the earlier exit at {t_out:.2f} m: {"entry before exit, a hit" if slab_hit else "exit before entry, a miss"}.
    One box costs six divisions and a few comparisons in 3D. Collision checks use the same trick without a beam.
    Two boxes that share no interval on one axis cannot touch, so their contents cannot collide.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_box = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_box])
    return (check_box,)


@app.cell(hide_code=True)
def _(check_box, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_box.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A tree of boxes

    One box around the whole mesh saves nothing when the beam enters it. So split the mesh into two halves, each with its own box.
    If the beam misses one box, half of the triangles are gone after one test (section 2, T3).
    Split each half again, until one triangle is left. With $n = 2^k$ triangles that takes $k$ levels (T4).
    The beam walks down the tree. It enters the nearer box first, and at the bottom it uses the triangle test (section 1).
    Once it has a hit, it skips every box that starts behind that hit.
    Such a tree is called a bounding volume hierarchy, or BVH.

    The ground below has $2^k$ triangles. The counts come from real walks of 24 beams, not from a formula.
    """)
    return


@app.cell(hide_code=True)
def _():
    # One table for all sizes: it does not depend on a widget, so a drag does not build the trees again.
    TESTS = {k: mean_tests(k) for k in range(3, 13)}
    return (TESTS,)


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    load = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"n &= 2^{\note{kk}{\tangle{k}}}\ \text{triangles} \\"
                r"N &= \note{rr}{\tangle{rings}} \cdot 512 \cdot \note{hh}{\tangle{hz}}\ \text{beams per second}"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 10, "min_value": 3, "max_value": 12, "step": 1, "digits": 0, "color": MODEL},
                "rings": {"value": 32, "min_value": 1, "max_value": 128, "step": 1, "digits": 0, "color": DATA},
                "hz": {"value": 10, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"kk": "levels of the tree", "rr": "rings of the LiDAR", "hh": "turns per second"},
            theme="light",
        )
    )
    return (load,)


@app.cell(hide_code=True)
def _(ObservablePlot, TESTS, load, mo):
    _v = load.values
    k_now = int(round(_v["k"]))
    n_tri = 2**k_now
    per_beam = TESTS[k_now]
    beams_s = int(round(_v["rings"])) * 512 * int(round(_v["hz"]))
    _rows = [{"n": 2**_k, "tests": _t, "way": "tree"} for _k, _t in TESTS.items()]
    _rows += [{"n": 2**_k, "tests": 2**_k, "way": "every triangle"} for _k in TESTS]
    tree_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 55,
            color: { legend: true, domain: ["every triangle", "tree"], range: ["#b45b1b", "#246bce"] },
            x: { type: "log", base: 2, grid: true, label: "triangles in the mesh" },
            y: { type: "log", grid: true, label: "tests for one beam", ticks: 5, tickFormat: "~s" },
            marks: [
                Plot.line(rows, { x: "n", y: "tests", stroke: "way", strokeWidth: 2 }),
                Plot.dot(rows, { x: "n", y: "tests", fill: "way", r: 3 }),
                Plot.dot(now, { x: "n", y: "tests", stroke: "way", r: 9, strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": [r for r in _rows if r["n"] == n_tri]},
        width=620,
        height=310,
    )
    mo.vstack(
        [
            load,
            tree_plot,
            mo.md(
                rf"""
                With {n_tri:,} triangles, one beam needs {per_beam:.0f} tests in the tree and {n_tri:,} without it.
                The sensor sends {beams_s:,} beams per second. That is {beams_s * per_beam / 1e6:.1f} million tests per second with the tree.
                Without it: {beams_s * n_tri / 1e6:,.0f} million.
                """
            ),
        ],
        gap=0.6,
    )
    return beams_s, k_now, n_tri, per_beam


@app.cell(hide_code=True)
def _(TESTS, k_now, mo, n_tri, per_beam):
    _growth = (TESTS[12] - TESTS[6]) / 6
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Raise $k$ by 1. How many triangles are new, and how many tests are new?
    2. For which small mesh is the tree not worth its tests?
    3. Double the rings of the LiDAR. Does the tree help with that factor?

    **Observe.** From 64 to 4,096 triangles, each doubling adds about {_growth:.1f} tests to a beam. Brute force doubles its work instead.
    Here the tree does {per_beam / k_now:.1f} tests per level and saves a factor of {n_tri / per_beam:.1f}.
    The logarithm is no law of nature. A beam that grazes the ground passes many boxes and enters many branches.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_tree = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_tree])
    return (check_tree,)


@app.cell(hide_code=True)
def _(check_tree, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_tree.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: three determinants": mo.md(r"""
            Why bring the unknowns to one side? Then the equation is a linear system, and Cramer's rule solves it.
            Write $e_1 = B - A$, $e_2 = C - A$ and $s = o - A$. The hit condition of section 1 becomes

            $$-t\,d + u\,e_1 + v\,e_2 = s.$$

            Why cross products? The determinant of three columns is a triple product, and one cross product serves two of them.
            With $p = d \times e_2$ and $q = s \times e_1$:

            $$t = \frac{e_2 \cdot q}{e_1 \cdot p}, \qquad u = \frac{s \cdot p}{e_1 \cdot p}, \qquad v = \frac{d \cdot q}{e_1 \cdot p}.$$

            If $e_1 \cdot p = 0$, the beam is parallel to the triangle, and (T2) does not apply.
            The test `test_ray_triangle_equals_a_linear_solver` compares 200 random cases with a general solver.
            Source: T. Möller and B. Trumbore, *Fast, Minimum Storage Ray/Triangle Intersection*, Journal of Graphics Tools 2(1), 1997.
            """),
            "Derivation: why about log n": mo.md(r"""
            Why count per level? All boxes of one level together hold the whole mesh, so each level asks the same question.
            Let the beam enter about $c$ boxes on each level. Each of them costs two box tests for its children.
            The tree has $\log_2 n$ levels (T4), so the beam needs about $2 c \log_2 n$ box tests and a few triangle tests.
            The number $c$ depends on the scene. It is small when the boxes of one level hardly overlap.
            It approaches the number of boxes when the beam runs along all of them. Then nothing is saved.
            The test `test_tree_gives_the_same_hit_as_brute_force` checks 200 beams: the tree changes the work, never the answer.
            The slab test and hierarchies of volumes are in T. Kay and J. Kajiya, *Ray Tracing Complex Scenes*, SIGGRAPH 1986.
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

            **Teach back.** A scan of a workshop has 131,072 triangles. A LiDAR with 32 rings, 512 columns and 10 turns per second looks at it.
            How many levels has the tree? How many beams per second does it serve? Why is the answer still exact?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                r"131,072 is $2^{17}$, so the tree has 17 levels. The sensor sends $32 \cdot 512 \cdot 10 = 163{,}840$ beams per second. "
                r"The tree skips only boxes that the beam misses or that start behind a known hit. Nothing in them can be the first hit.")}),
            mo.md(r"""
            **Gap check.** If the exactness was unclear, reread T3 and section 2. If the levels were unclear, open the second derivation.
            To see what a robot does with such ranges, read [the beam sensor model](../robotics/04_beam_sensor_model.py).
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
