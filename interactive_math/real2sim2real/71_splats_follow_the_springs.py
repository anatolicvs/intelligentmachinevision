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
def rope_nodes(n=13, bend_deg=0.0, length=0.3):
    """Nodes of a rope in the plane: straight along x, or bent into a circular arc with the total turn bend_deg.

    The arc keeps the length of the rope. Node 0 stays at the origin, and the tangent there stays along +x.
    """
    s = np.linspace(0.0, length, n)
    return arc_point(s, np.zeros(n), bend_deg, length)


@app.function
def arc_point(s, y, bend_deg, length=0.3):
    """Exact place of the material point (s along the rope, y off its axis) after the rope bends into the arc."""
    s, y = np.asarray(s, dtype=float), np.asarray(y, dtype=float)
    th = math.radians(bend_deg)
    if abs(th) < 1e-9:
        return np.stack([s, y], axis=-1)
    R = length / th  # radius of the arc; the centre lies at (0, R)
    phi = s / R
    return np.stack([(R - y) * np.sin(phi), R - (R - y) * np.cos(phi)], axis=-1)


@app.function
def tangent_angle_deg(s, bend_deg, length=0.3):
    """Direction of the rope axis at arc length s, in degrees: it turns evenly from 0 to bend_deg."""
    return bend_deg * np.asarray(s, dtype=float) / length


@app.function
def idw_weights(p, nodes, k):
    """Inverse-distance weights of the k nearest nodes, as knn_weights of gs_renderer.py:202-211: (indices, weights)."""
    d = np.linalg.norm(np.asarray(nodes) - np.asarray(p), axis=-1)
    idx = np.argsort(d)[:k]
    w = 1.0 / (d[idx] + 1e-6)
    return idx, w / w.sum()


@app.function
def kabsch_angle(a, b):
    """Rotation angle (radians) that best maps the 2-D vectors a_i onto b_i in least squares: atan2(sum cross, sum dot)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    cross = float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    dot = float(np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]))
    return math.atan2(cross, dot)


@app.function
def rot(t):
    """2-D rotation matrix of the angle t (radians)."""
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


@app.function
def node_angles(old, new, k_rel=4):
    """Rotation of each node, fitted to the motion of its k_rel nearest neighbours (interpolate_motions, TU:77-100)."""
    old, new = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
    out = np.empty(len(old))
    for i in range(len(old)):
        d = np.linalg.norm(old - old[i], axis=1)
        nb = np.argsort(d)[1:k_rel + 1]
        out[i] = kabsch_angle(old[nb] - old[i], new[nb] - new[i])
    return out


@app.function
def skin(points, old, new, k=4, k_rel=4, rotate=True):
    """Move points with the nodes: sum over the k nearest nodes of w_b (R_b (p - b) + b + t_b).

    rotate=False keeps R_b = I: each point then only shifts by the blended node motion.
    """
    old, new = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
    ang = node_angles(old, new, k_rel) if rotate else np.zeros(len(old))
    out = []
    for p in np.asarray(points, dtype=float):
        idx, w = idw_weights(p, old, k)
        moved = [rot(ang[b]) @ (p - old[b]) + new[b] for b in idx]
        out.append(np.sum(w[:, None] * np.array(moved), axis=0))
    return np.array(out)


@app.function
def splat_layout(length=0.3, r=0.01, n=7):
    """Material coordinates (s, y) of splat centres: two rows at y = +r and y = -r along the rope."""
    s = np.linspace(0.02, length - 0.02, n)
    return np.concatenate([s, s]), np.concatenate([np.full(n, r), np.full(n, -r)])


@app.function
def skin_errors(bend_deg, r, k=4, k_rel=4):
    """Mean distance (m) between skinned and exact splat centres, with and without the node rotations."""
    s, y = splat_layout(r=r)
    rest = np.stack([s, y], axis=-1)
    old, new = rope_nodes(), rope_nodes(bend_deg=bend_deg)
    truth = arc_point(s, y, bend_deg)
    lbs = np.linalg.norm(skin(rest, old, new, k, k_rel, True) - truth, axis=1).mean()
    shift = np.linalg.norm(skin(rest, old, new, k, k_rel, False) - truth, axis=1).mean()
    return float(lbs), float(shift)


@app.function
def ellipse(center, angle_deg, a, b, n=48):
    """Outline points of an ellipse with half axes a and b, turned by angle_deg."""
    t = np.linspace(0, 2 * math.pi, n)
    pts = np.stack([a * np.cos(t), b * np.sin(t)], axis=-1) @ rot(math.radians(angle_deg)).T
    return pts + np.asarray(center)


@app.function
def footprint_miss(angle_deg, aspect):
    """Share of the true footprint of an elongated kernel that a kernel with the wrong turn misses (grid count).

    Half axes 1 and 1/aspect; the kept kernel points along x, the true one is turned by angle_deg.
    """
    g = np.linspace(-1.05, 1.05, 301)
    X, Yg = np.meshgrid(g, g)
    b = 1.0 / aspect
    inside_kept = (X / 1.0) ** 2 + (Yg / b) ** 2 <= 1.0
    c, s_ = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    u, v = c * X + s_ * Yg, -s_ * X + c * Yg
    inside_true = u**2 + (v / b) ** 2 <= 1.0
    return float(np.sum(inside_true & ~inside_kept) / max(np.sum(inside_true), 1))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does a splat of the rope know where to go when the nodes move?",
         "It takes its nearest nodes, weights them by one over the distance, and blends their motions."),
        ("Why do the weights sum to one?",
         "Then a common shift of all nodes moves the splat by exactly that shift."),
        ("How does each node get a rotation?",
         "It compares the offsets to its neighbours before and after the step and fits the best rotation (Kabsch)."),
        ("What goes wrong if the nodes only shift and never turn?",
         "A splat keeps the old direction of its offset d from its nodes. After a turn by theta it lands 2 d sin(theta/2) away."),
        ("What does the upstream code do with the orientation of each Gaussian of a soft object?",
         "It keeps it as scanned. Only the centres move (gs_renderer.py:739-747)."),
        ("Which Gaussians hide that orientation error?",
         "Round ones and very small ones: turning them changes little on the screen."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Weights summing to one keep shifts",
         "If weights sum to 1 and every point moves by the same t, their weighted mean moves by t."),
        ("T2", "Rotations keep lengths and angles",
         "A rotation keeps the length of every vector and the angle between every two vectors."),
        ("T3", "A smooth minimum has zero slope",
         "At a minimum of a smooth function of one variable, its derivative is zero."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("W", "Inverse-distance weights", ["T1"]),
        ("M", "A common shift moves splats exactly", ["W", "T1"]),
        ("K", "A node rotation from neighbours", ["T2", "T3"]),
        ("L", "Skinning: turn, then shift", ["W", "K"]),
        ("O", "Kernel axes stay as scanned", ["L", "T2"]),
        ("G", "Splats that bend with the rope", ["M", "L", "O"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "You turn the vector (1, 0) by 90 degrees counterclockwise. What do you get?",
         "(0, 1)", ["(1, 1)", "(-1, 0)"],
         "A quarter turn counterclockwise takes the x axis to the y axis. The answer (-1, 0) is a half turn. "
         "If this was new, read [Rotations and quaternions](51_rotations_quaternions.py)."),
        ("footing", "Weights 0.25 and 0.75 blend the values 0 and 10. What is the blend?",
         "7.5", ["5.0", "2.5"],
         "0.25 x 0 + 0.75 x 10 = 7.5. The answer 2.5 swaps the weights; 5.0 ignores them. "
         "If this was new, read [Gaussian splatting](30_gaussian_splatting.py), the alpha blend."),
        (1, "A splat is 1 cm from node A and 3 cm from node B. With weights 1 / distance, what weight gets node A?",
         "0.75", ["0.25", "0.50"],
         "1/1 and 1/3 sum to 4/3, so A gets 1 / (4/3) = 0.75. The answer 0.25 gives the near node the small weight."),
        (1, "Every node moves by (2, 0) cm. How far does each splat move?",
         "By (2, 0) cm", ["Less than (2, 0) cm", "It depends on k"],
         "The weights sum to 1 (T1), so a common shift passes through unchanged, whatever k is."),
        (2, "Each splat follows one node. The rope turns 90 degrees as a whole; a splat sits 1 cm from its node. Without node turns, how far off does it land?",
         "1.41 cm", ["1.00 cm", "0.00 cm"],
         "Its offset keeps its old direction, but the true offset turned by 90 degrees. "
         "The gap is 2 r sin(45 degrees) = 1.41 cm. The answer 1.00 cm is the offset itself."),
        (2, "Neighbour offsets (1, 0) and (0, 1) become (0, 1) and (-1, 0). What rotation does the fit find?",
         "90 degrees", ["45 degrees", "180 degrees"],
         "Each offset turned a quarter turn: cross products sum to 2, dot products to 0, atan2(2, 0) = 90 degrees."),
        (3, "The rope bends by 30 degrees at a splat stretched along it. How far off is its long axis in the upstream code?",
         "30 degrees", ["0 degrees", "15 degrees"],
         "The code keeps the scanned orientation, so the kernel still points the old way. The axis turned by 30 degrees."),
        (3, "Which Gaussian shows no orientation error after a bend?",
         "A round one", ["A long thin one", "One on the axis"],
         "A round kernel looks the same at every turn. A thin kernel on the axis still points the old way."),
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
def test_weights_sum_to_one_and_a_common_shift_passes_through():
    rng = np.random.default_rng(0)  # exact identities; the seed picks the test points
    nodes = rope_nodes()
    for _ in range(30):
        p = rng.uniform([-0.02, -0.03], [0.32, 0.03])
        for k in (1, 3, 6):
            idx, w = idw_weights(p, nodes, k)
            d = [np.linalg.norm(nodes[i] - p) for i in idx]
            assert abs(w.sum() - 1.0) < 1e-12 and all(d[j] <= d[j + 1] + 1e-15 for j in range(k - 1))
        t = rng.normal(size=2)
        assert np.allclose(skin([p], nodes, nodes + t)[0], p + t, atol=1e-12)


@app.function
def test_kabsch_angle_matches_a_brute_force_search():
    rng = np.random.default_rng(1)  # the search grid has a step of 1e-4 rad
    grid = np.linspace(-math.pi, math.pi, 62832)
    for _ in range(10):
        a = rng.normal(size=(5, 2))
        b = a @ rot(rng.uniform(-3, 3)).T + 0.1 * rng.normal(size=(5, 2))
        cost = [np.sum((a @ rot(t).T - b) ** 2) for t in grid[::50]]
        coarse = grid[::50][int(np.argmin(cost))]
        fine = grid[(grid > coarse - 0.01) & (grid < coarse + 0.01)]
        best = fine[int(np.argmin([np.sum((a @ rot(t).T - b) ** 2) for t in fine]))]
        assert abs(math.remainder(kabsch_angle(a, b) - best, 2 * math.pi)) < 2e-4


@app.function
def test_rigid_turn_is_exact_with_rotations_and_wrong_without():
    old = rope_nodes()
    s, y = splat_layout(r=0.01)
    rest = np.stack([s, y], axis=-1)
    for deg in (20.0, 90.0, 150.0):
        R = rot(math.radians(deg))
        new = old @ R.T
        assert np.allclose(skin(rest, old, new, rotate=True), rest @ R.T, atol=1e-10)
        # Shift only: p + sum w (R - I) n = R p - (R - I)(p - m), m = the weighted node mean of p. Gap 2 |p - m| sin(theta/2).
        err = np.linalg.norm(skin(rest, old, new, rotate=False) - rest @ R.T, axis=1)
        for p, e in zip(rest, err):
            idx, w = idw_weights(p, old, 4)
            dist = np.linalg.norm(p - w @ old[idx])
            assert abs(e - 2 * dist * math.sin(math.radians(deg) / 2)) < 1e-10


@app.function
def test_bend_error_is_small_with_rotations():
    for deg in (45.0, 120.0):
        lbs, shift = skin_errors(deg, 0.01)
        assert lbs < 0.25 * shift and lbs < 0.002


@app.function
def test_kept_orientation_misses_by_the_bend_angle():
    # The arc turns its tangent evenly; a kernel that keeps angle 0 is off by the local tangent angle.
    pts = arc_point([0.0, 0.15, 0.3], [0, 0, 0], 60.0)
    tang = np.diff(arc_point(np.array([0.15, 0.15001]), [0, 0], 60.0), axis=0)[0]
    assert abs(math.degrees(math.atan2(tang[1], tang[0])) - tangent_angle_deg(0.15, 60.0)) < 1e-2
    assert np.allclose(pts[0], [0, 0]) and footprint_miss(0.0, 4.0) == 0.0
    # A round kernel misses nothing at any turn; a thin one misses more as the turn grows.
    assert footprint_miss(40.0, 1.0) < 1e-3 and footprint_miss(10.0, 6.0) < footprint_miss(40.0, 6.0)


@app.function
def test_widget_edges_stay_finite():
    for deg in (0.0, 180.0):
        for r in (0.002, 0.03):
            assert all(math.isfinite(x) for x in skin_errors(deg, r))
    for k in (1, 8):
        assert np.all(np.isfinite(idw_weights([0.3, 0.05], rope_nodes(), k)[1]))


@app.function
def test_quiz_answers():
    assert np.allclose(rot(math.pi / 2) @ [1, 0], [0, 1], atol=1e-12)
    assert abs(0.25 * 0 + 0.75 * 10 - 7.5) < 1e-12
    _, w = idw_weights([0.0, 0.0], np.array([[0.01, 0.0], [0.03, 0.0]]), 2)
    assert abs(w[0] - 0.75) < 1e-4
    assert round(2 * 1.0 * math.sin(math.radians(45)), 2) == 1.41
    assert abs(math.degrees(kabsch_angle([[1, 0], [0, 1]], [[0, 1], [-1, 0]])) - 90.0) < 1e-12
    assert abs(tangent_angle_deg(0.3, 30.0) - 30.0) < 1e-12
    assert footprint_miss(30.0, 1.0) < 1e-3 < footprint_miss(30.0, 5.0)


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

    # Role palette of interactive_math/curriculum.json. Positions are state, counts and angles of the model are
    # model, offsets and aspect ratios of the scan are data.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Splats that follow the springs: skinning a soft object

    The rope twin of the previous notebook moves a few thousand nodes. The camera image needs more.
    Real2Sim-Eval draws the rope with Gaussian splats from a phone scan, many more than nodes.
    Each frame, every splat must find its new place from the moved nodes. This notebook shows how, and where it cuts a corner.

    | Where this idea lives in the repository | File |
    |---|---|
    | The soft-body evaluation stage | [`real2sim2real/softbody_eval/README.md`](../../real2sim2real/softbody_eval/README.md) |
    | The spring-mass twin under the splats | [`70_spring_mass_soft_body.py`](70_spring_mass_soft_body.py) |
    | How one splat is drawn | [`30_gaussian_splatting.py`](30_gaussian_splatting.py) |
    | Rotations in 3D | [`51_rotations_quaternions.py`](51_rotations_quaternions.py) |

    | Term | Meaning |
    |---|---|
    | splat | One Gaussian of the scan: a centre, an orientation, three sizes, a colour |
    | node | One mass of the spring-mass twin, also called a bone here |
    | skinning | Moving many splats with few nodes, as a character skin follows its bones |
    | offset | The vector from a node to a splat, or from a node to a neighbour node |

    Sources: Zhang et al., [arXiv 2511.04665](https://arxiv.org/abs/2511.04665), section III-C4, and the
    [real2sim-eval code](https://github.com/kywind/real2sim-eval/tree/8bd70918307aa23d0ebdd3c231aac18300533dab):
    `sim/utils/gs/transform_utils.py` (TU) and `sim/renderer/gs_renderer.py`. This notebook works in 2D; the code does the same in 3D.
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
    ## 1. Which nodes carry a splat: inverse-distance weights

    A splat lies between nodes, not on one. So its motion must come from several nodes at once.
    The code takes the $k$ nearest nodes and weights each one by one over its distance.
    Then it rescales the weights to sum to 1:

    $$w_b = \frac{1/d_b}{\sum_{j \le k} 1/d_j}, \qquad \sum_b w_b = 1 .$$

    The near nodes count most. Because the weights sum to 1, a shift of all nodes moves the splat by the same shift (T1).
    The code uses $k = 16$ for the weights (gs_renderer.py:35). Drag the splat and $k$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    weight_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{splat at } &(\note{nx}{\tangle{x}},\ \tangle{y})\ \text{cm} \\"
                r"k &= \note{nk}{\tangle{k}}\ \text{nearest nodes}"
                r"\end{aligned}"
            ),
            parameters={
                "x": {"value": 12.0, "min_value": -2.0, "max_value": 32.0, "step": 0.5, "digits": 1, "color": STATE},
                "y": {"value": 1.0, "min_value": -3.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": DATA},
                "k": {"value": 4, "min_value": 1, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"nx": "position along and across the rope", "nk": "nodes that carry the splat"},
            theme="light",
        )
    )
    return (weight_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, weight_widget):
    _v = weight_widget.values
    _p = np.array([float(_v["x"]), float(_v["y"])]) / 100.0
    _nodes = rope_nodes()
    _idx, _w = idw_weights(_p, _nodes, int(_v["k"]))
    weight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 44,
            x: { domain: [-3, 33], label: "x (cm)" }, y: { domain: [-4, 4], label: "y (cm)" },
            marks: [
                Plot.line(nodes, { x: "x", y: "y", stroke: "#cccccc", strokeWidth: 6 }),
                Plot.link(links, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeOpacity: 0.6,
                                   strokeWidth: (d) => 1 + 8 * d.w }),
                Plot.dot(nodes, { x: "x", y: "y", fill: "#888888", r: 3 }),
                Plot.dot([p], { x: "x", y: "y", fill: "#246bce", r: 7 }),
            ],
        })
        """,
        variables={"nodes": [{"x": float(a) * 100, "y": float(b) * 100} for a, b in _nodes],
                   "links": [{"x1": float(_p[0]) * 100, "y1": float(_p[1]) * 100, "x2": float(_nodes[i][0]) * 100,
                              "y2": float(_nodes[i][1]) * 100, "w": float(w)} for i, w in zip(_idx, _w)],
                   "p": {"x": float(_p[0]) * 100, "y": float(_p[1]) * 100}},
        width=470,
        height=200,
    )
    bar_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 44,
            x: { label: "node" }, y: { domain: [0, 1], grid: true, label: "weight" },
            marks: [ Plot.barY(rows, { x: "n", y: "w", fill: "#6f5cbd" }), Plot.ruleY([0]) ],
        })
        """,
        variables={"rows": [{"n": f"#{int(i)}", "w": float(w)} for i, w in zip(_idx, _w)]},
        width=240,
        height=200,
    )
    mo.vstack(
        [
            weight_widget,
            mo.hstack([weight_plot, bar_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the rope (gray), its 13 nodes (gray dots) and the splat (blue). Purple lines join the splat to its $k$ nodes; thicker means a larger weight.
                Right: the weights of these nodes.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, weight_widget):
    _v = weight_widget.values
    _p = np.array([float(_v["x"]), float(_v["y"])]) / 100.0
    _idx, _w = idw_weights(_p, rope_nodes(), int(_v["k"]))
    _t = np.array([0.02, -0.01])
    _moved = skin([_p], rope_nodes(), rope_nodes() + _t)[0]
    mo.md(rf"""
    **Analogy.** A boat tied to three posts moves with the nearest post most. If the whole pier slides, the boat slides the same way.

    **Do.** Predict first, then drag to check:

    1. Put the splat right on a node. Which weight goes to almost 1?
    2. Move the splat far off the rope. Do the weights become more even or less even?
    3. Raise $k$ from 1 to 8. When does the largest weight drop below 0.5?

    **Observe.** The largest weight is {float(_w.max()):.3f}, on node #{int(_idx[int(np.argmax(_w))])}. The weights sum to {float(_w.sum()):.6f}.
    Shift all nodes by (2, -1) cm: the splat moves by ({(_moved[0] - _p[0]) * 100:.3f}, {(_moved[1] - _p[1]) * 100:.3f}) cm.

    A shift is the easy case. When the rope bends, the nodes also turn. Section 2 adds that turn.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_weights = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_weights])
    return (check_weights,)


@app.cell(hide_code=True)
def _(check_weights, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_weights.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Each node also turns: skinning

    A rope has thickness. A splat on its surface sits a few millimetres off the axis.
    When the rope bends, that offset must turn with it. A pure shift keeps the offset pointing the old way.
    So each node needs a rotation. The code fits it from the node's neighbours: their offsets before and after the step.
    In 2D the best angle has a closed form (derivation below, from T2 and T3):

    $$\theta_b = \operatorname{atan2}\Big(\sum_j \mathbf a_j \times \mathbf b_j,\ \sum_j \mathbf a_j \cdot \mathbf b_j\Big),
    \qquad \mathbf p' = \sum_b w_b\big(R(\theta_b)(\mathbf p - \mathbf n_b) + \mathbf n_b'\big).$$

    The code uses 8 neighbours for each rotation (gs_renderer.py:34). Drag the bend of the rope and the offset of the splats.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    bend_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{bend } &= \note{nb}{\tangle{bend}}^\circ \\"
                r"\text{offset } r &= \note{nr}{\tangle{r}}\ \text{cm}"
                r"\end{aligned}"
            ),
            parameters={
                "bend": {"value": 120.0, "min_value": 0.0, "max_value": 180.0, "step": 5.0, "digits": 0, "color": MODEL},
                "r": {"value": 1.0, "min_value": 0.2, "max_value": 3.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={"nb": "total turn of the rope", "nr": "splat distance from the axis"},
            theme="light",
        )
    )
    return (bend_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, bend_widget, mo):
    _deg, _r = float(bend_widget.values["bend"]), float(bend_widget.values["r"]) / 100.0
    _s, _y = splat_layout(r=_r)
    _rest = np.stack([_s, _y], axis=-1)
    _old, _new = rope_nodes(), rope_nodes(bend_deg=_deg)
    _rows = []
    for _name, _pts in (("exact", arc_point(_s, _y, _deg)), ("skinning", skin(_rest, _old, _new, rotate=True)),
                        ("shift only", skin(_rest, _old, _new, rotate=False))):
        _rows += [{"x": float(a) * 100, "y": float(b) * 100, "m": _name} for a, b in _pts]
    bend_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 44,
            x: { label: "x (cm)" }, y: { label: "y (cm)" }, aspectRatio: 1,
            color: { legend: true, domain: ["exact", "skinning", "shift only"], range: ["#147a68", "#246bce", "#b45b1b"] },
            marks: [
                Plot.line(rope, { x: "x", y: "y", stroke: "#cccccc", strokeWidth: 6 }),
                Plot.dot(rows, { x: "x", y: "y", stroke: "m", r: 4, strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rope": [{"x": float(a) * 100, "y": float(b) * 100} for a, b in _new], "rows": _rows},
        width=420,
        height=360,
    )
    _grid = np.arange(0, 181, 15.0)
    _errs = [skin_errors(_d, _r) for _d in _grid]
    err_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 52,
            x: { label: "bend (degrees)" }, y: { grid: true, label: "mean error (mm)" },
            color: { legend: true, domain: ["skinning", "shift only"], range: ["#246bce", "#b45b1b"] },
            marks: [ Plot.line(rows, { x: "d", y: "e", stroke: "m", strokeWidth: 2 }), Plot.ruleX([now], { stroke: "#888888" }) ],
        })
        """,
        variables={"rows": [{"d": float(d), "e": e[0] * 1000, "m": "skinning"} for d, e in zip(_grid, _errs)]
                   + [{"d": float(d), "e": e[1] * 1000, "m": "shift only"} for d, e in zip(_grid, _errs)], "now": _deg},
        width=280,
        height=360,
    )
    mo.vstack(
        [
            bend_widget,
            mo.hstack([bend_plot, err_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the bent rope (gray) and three answers for the splat centres.
                Teal is exact, blue is skinning with node turns, orange is shift only.
                Right: the mean distance to the exact place over all bends, for this offset.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(bend_widget, mo):
    _deg, _r = float(bend_widget.values["bend"]), float(bend_widget.values["r"]) / 100.0
    _lbs, _shift = skin_errors(_deg, _r)
    mo.md(rf"""
    **Analogy.** Paint a stripe along one side of a garden hose, then curl the hose.
    The stripe stays on the outer side because the surface turns with the hose.

    **Do.** Predict first, then drag to check:

    1. Set the bend to 0. Do the three colours agree?
    2. Bend to 180 degrees. Which colour ends up on the wrong side of the rope?
    3. Halve the offset. By how much does the orange error shrink?

    **Observe.** The bend is {_deg:.0f} degrees and the offset {_r * 100:.1f} cm.
    Skinning misses by {_lbs * 1000:.2f} mm on average, shift only by {_shift * 1000:.2f} mm.
    The orange error grows with the offset and the local turn: about $2 d \sin(\theta / 2)$.
    Here $d$ is the distance to the carrying nodes.

    Skinning places the centres well. It also returns a rotation for each splat, but the code drops it. Section 3 shows what that costs.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bend = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_bend])
    return (check_bend,)


@app.cell(hide_code=True)
def _(check_bend, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_bend.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The kernels keep their scanned orientation

    A splat is not a point. It is an ellipsoid, often long and thin along the rope fibres.
    After a bend, the true ellipsoid points along the new rope direction.
    The upstream renderer calls the skinning with `quat=None` and keeps the old orientation (gs_renderer.py:739-769, T2).
    So a kernel at a place where the rope turned by $\theta$ points $\theta$ off.
    Drag the local turn and the length-to-width ratio of the kernel.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    kernel_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{local turn } &= \note{nt}{\tangle{turn}}^\circ \\"
                r"\text{length / width } &= \note{na}{\tangle{aspect}}"
                r"\end{aligned}"
            ),
            parameters={
                "turn": {"value": 30.0, "min_value": 0.0, "max_value": 90.0, "step": 5.0, "digits": 0, "color": MODEL},
                "aspect": {"value": 4.0, "min_value": 1.0, "max_value": 8.0, "step": 0.5, "digits": 1, "color": DATA},
            },
            notes={"nt": "rope turn at the kernel", "na": "shape of the kernel"},
            theme="light",
        )
    )
    return (kernel_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, kernel_widget, mo):
    _t, _a = float(kernel_widget.values["turn"]), float(kernel_widget.values["aspect"])
    _rows = [{"x": float(x), "y": float(y), "m": "true kernel", "i": i} for i, (x, y) in enumerate(ellipse([0, 0], _t, 1.0, 1.0 / _a))]
    _rows += [{"x": float(x), "y": float(y), "m": "kept kernel", "i": i} for i, (x, y) in enumerate(ellipse([0, 0], 0.0, 1.0, 1.0 / _a))]
    kernel_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 30, aspectRatio: 1,
            x: { domain: [-1.1, 1.1], axis: null }, y: { domain: [-1.1, 1.1], axis: null },
            color: { legend: true, domain: ["true kernel", "kept kernel"], range: ["#147a68", "#b45b1b"] },
            marks: [ Plot.line(rows, { x: "x", y: "y", z: "m", stroke: "m", strokeWidth: 2.5, sort: "i" }) ],
        })
        """,
        variables={"rows": _rows},
        width=300,
        height=300,
    )
    _turns = np.arange(0, 91, 5.0)
    miss_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 52,
            x: { label: "local turn (degrees)" }, y: { domain: [0, 1], grid: true, label: "share of footprint missed" },
            marks: [ Plot.line(rows, { x: "t", y: "m", stroke: "#b45b1b", strokeWidth: 2 }), Plot.ruleX([now], { stroke: "#888888" }) ],
        })
        """,
        variables={"rows": [{"t": float(t), "m": footprint_miss(float(t), _a)} for t in _turns], "now": _t},
        width=320,
        height=300,
    )
    mo.vstack(
        [
            kernel_widget,
            mo.hstack([kernel_plot, miss_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the outline that the kernel should have (teal) and the outline it keeps (orange).
                Right: the share of the true footprint that the kept kernel does not cover, over the turn, for this shape.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(kernel_widget, mo):
    _t, _a = float(kernel_widget.values["turn"]), float(kernel_widget.values["aspect"])
    mo.md(rf"""
    **Analogy.** Bend a bundle of uncooked spaghetti held in the middle. If the sticks kept pointing straight ahead, the bundle would look like a fan, not a curve.

    **Do.** Predict first, then drag to check:

    1. Set the ratio to 1. How much does the kept kernel miss at 90 degrees?
    2. Set the ratio to 8 and the turn to 10 degrees. Is the miss small or large?
    3. Which rope looks worse in the sim: a thick fuzzy one or a thin smooth one?

    **Observe.** At a turn of {_t:.0f} degrees a kernel with ratio {_a:.1f} misses {100 * footprint_miss(_t, _a):.0f} % of its true footprint.
    The rope scan has many small kernels, so each miss is a few pixels. The policy camera may still see a rough rope where it bends.
    The paper text says "transform each kernel"; the code moves only the centres. The digest lists this gap in section 4.
    The fix is cheap: multiply each quaternion by the blended rotation that the skinning already computes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_kernel = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_kernel])
    return (check_kernel,)


@app.cell(hide_code=True)
def _(check_kernel, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_kernel.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: a common shift passes through the weights": mo.md(r"""
            Why check this first? A skinning rule that drifts under a plain shift would move a resting rope.
            Let every node move by $\mathbf t$ and keep every rotation at $I$.
            Then $\mathbf p' = \sum_b w_b(\mathbf p - \mathbf n_b + \mathbf n_b + \mathbf t) = \mathbf p + \mathbf t\sum_b w_b = \mathbf p + \mathbf t$ (T1).
            Test: `test_weights_sum_to_one_and_a_common_shift_passes_through`.
            """),
            "Derivation: the best rotation angle in 2D": mo.md(r"""
            Why a closed form? Each node needs its rotation every frame, so the fit must be cheap.
            Minimise $C(\theta) = \sum_j \lVert R(\theta)\mathbf a_j - \mathbf b_j\rVert^2$.
            A rotation keeps $\lVert\mathbf a_j\rVert$ (T2), so only the cross term depends on $\theta$:
            $C(\theta) = \text{const} - 2\sum_j \mathbf b_j \cdot R(\theta)\mathbf a_j = \text{const} - 2(D\cos\theta + X\sin\theta)$,
            with $D = \sum_j \mathbf a_j\cdot\mathbf b_j$ and $X = \sum_j \mathbf a_j\times\mathbf b_j$.
            At the minimum the slope is zero (T3): $-D\sin\theta + X\cos\theta = 0$. The minimum, not the maximum, is $\theta = \operatorname{atan2}(X, D)$.
            In 3D the code solves the same problem with an SVD (Kabsch, TU:77-100).
            Test: `test_kabsch_angle_matches_a_brute_force_search`.
            """),
            "Derivation: the error of a pure shift": mo.md(r"""
            Why $2d\sin(\theta/2)$? Turn the whole rope by $\theta$, so each node moves by $(R - I)\mathbf n_b$.
            A pure shift gives $\mathbf p + \sum_b w_b (R - I)\mathbf n_b = R\mathbf p - (R - I)(\mathbf p - \mathbf m)$, with $\mathbf m = \sum_b w_b \mathbf n_b$.
            The vectors $\mathbf p - \mathbf m$ and $R(\mathbf p - \mathbf m)$ have the same length $d$ (T2) and the angle $\theta$.
            So the gap is the chord $2d\sin(\theta/2)$. With one carrying node, $d$ is the distance to that node.
            With node turns the skinning is exact for a rigid turn, because every node fits the same $\theta$.
            Tests: `test_rigid_turn_is_exact_with_rotations_and_wrong_without`, `test_bend_error_is_small_with_rotations`.
            """),
            "Derivation: the orientation error": mo.md(r"""
            Why the local turn? The arc turns its tangent evenly, by $\theta s / \ell$ at the arc length $s$.
            A kernel that keeps its scanned axis is off by exactly that angle. The footprint test counts grid cells inside each ellipse.
            Test: `test_kept_orientation_misses_by_the_bend_angle`.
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

            **Teach back.** Your sim rope looks fine when straight but grainy where the gripper bends it.
            A colleague blames the springs. Explain the two steps from nodes to pixels, and say where to look first.
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(r"""
                    Step one: each splat centre follows its nearest nodes with weights 1 / distance, and each node turns with its neighbours.
                    Step two: the rasteriser draws each splat with its centre, orientation and sizes.
                    The centres can be right while the orientations are not: the code keeps the scanned quaternions.
                    Long thin kernels at a sharp bend then point the wrong way, and the rope looks grainy exactly there.
                    Check that first: render once with the blended rotation applied to each quaternion. The springs may be fine.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the two steps did not come, reread sections 1 and 2.
            If the orientation cause did not come, rerun section 3 with a ratio of 8.
            The next step is [`72_sim_real_rank_agreement.py`](72_sim_real_rank_agreement.py): how to judge whether the simulator ranks policies like the robot.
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
