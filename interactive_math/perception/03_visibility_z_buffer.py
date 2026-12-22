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
def edge(a, b, p):
    """Twice the signed area of the triangle (a, b, p). Its sign tells on which side of the line a to b the point p lies."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


@app.function
def weights(a, b, c, p):
    """Barycentric weights (w_a, w_b, w_c) of p in the triangle (a, b, c). They sum to 1."""
    total = edge(a, b, c)
    return edge(b, c, p) / total, edge(c, a, p) / total, edge(a, b, p) / total


@app.function
def blend_depth(ws, zs):
    """Depth inside a projected triangle: blend 1/z with the image weights, then invert."""
    return 1.0 / sum(w / z for w, z in zip(ws, zs))


@app.function
def rasterize(corners, zs, width, height):
    """(mask, depth) of one triangle on a pixel grid. corners in pixels, zs are the z-depths of the corners."""
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    ws = weights(*corners, (u, v))
    mask = (ws[0] >= 0) & (ws[1] >= 0) & (ws[2] >= 0)
    inverse = sum(w / z for w, z in zip(ws, zs))
    return mask, np.where(mask, 1.0 / np.where(mask, inverse, 1.0), np.inf)


@app.function
def stored_depth(z, near, far, bits):
    """The whole number that a depth buffer keeps for z: 0 at the near plane, 2^bits - 1 at the far plane."""
    d = far * (z - near) / (z * (far - near))
    return np.round(np.clip(d, 0.0, 1.0) * (2**bits - 1))


@app.function
def depth_step(z, near, far, bits):
    """Depth difference between two neighbouring stored values at depth z."""
    return z * z * (far - near) / (near * far * (2**bits - 1))


@app.function
def label_scene(z, gap, near, far, bits, width=48, height=36):
    """A triangular label in front of a slightly tilted wall. Returns (full label mask, mask of the pixels where it wins)."""
    corners = [(8.0, 6.0), (42.0, 11.0), (19.0, 32.0)]
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)

    def wall(uu, vv):
        return z / (1.0 + 0.0011 * (uu - width / 2) + 0.0007 * (vv - height / 2))

    zs = [wall(*c) - gap for c in corners]
    full, label = rasterize(corners, zs, width, height)
    label_stored = stored_depth(np.where(full, label, far), near, far, bits)
    return full, full & (label_stored < stored_depth(wall(u, v), near, far, bits))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does a renderer test whether a pixel lies inside a triangle?",
         "It takes one signed area for each side. The pixel is inside if all three have the same sign."),
        ("What are barycentric weights?",
         "The three signed areas over the area of the triangle. They sum to 1, and each is 1 at its own corner."),
        ("Which quantity do you blend across the image to get the depth inside a triangle?",
         "1/z. It is linear in the image coordinates for a plane; z is not."),
        ("What does a depth buffer do at each pixel?",
         "It keeps the smallest depth so far and the color or object id of that surface."),
        ("How does the step of a classic b-bit depth buffer grow with depth?",
         "With the square of z: about z^2 / (near 2^b) when far is large."),
        ("Two surfaces flicker through each other in a simulated camera. What do you change first?",
         "Move the near plane away from the camera. The step falls in proportion to 1/near."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Signed area flips its sign",
         "The signed area of a triangle changes its sign when one corner crosses the line through the other two."),
        ("T2", "Pinhole projection",
         "A pinhole camera draws the point (X, Y, Z) at x = f X / Z and y = f Y / Z, measured from the image centre."),
        ("T3", "Plane: one linear equation",
         "The points of a plane satisfy a X + b Y + c Z = h with four fixed numbers a, b, c and h."),
        ("T4", "b bits, 2^b values",
         "A number with b bits has exactly 2^b different values."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("I", "Inside test and weights", ["T1"]),
        ("L", "1/z is linear in the image", ["T2", "T3", "I"]),
        ("B", "Nearest surface, within one step", ["L", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two points lie on one pixel ray, at depths of 1 m and 3 m. Which one does the camera see?",
         "The point at 1 m", ["The point at 3 m", "A mix of both points"],
         "The nearer opaque surface blocks the light of the other. "
         "If this was new, read [Rays and depth](02_rays_and_depth.py), section 1."),
        ("footing", "A pole of fixed height moves from 2 m to 4 m. What happens to its height in the image?",
         "It halves", ["It stays the same", "It falls to a quarter", "It falls by 2 pixels"],
         "The height is f H / Z, so twice the depth gives half the height. "
         "If this was new, read [The pinhole camera](01_pinhole_camera.py), section 2."),
        (1, "A pixel has the weights 0.5, 0.6 and -0.1. Where is it?",
         "Outside the triangle", ["Inside, near the third corner", "Exactly on one side", "At the centre of the triangle"],
         "One weight is negative, so the pixel lies beyond the side opposite to that corner. On a side, a weight is 0."),
        (1, "What are the three weights at the middle of side AB?",
         "0.5, 0.5 and 0", ["1/3, 1/3 and 1/3", "0, 0 and 1", "0.5, 0.5 and 0.5"],
         "The point has the same share of A and B and none of C. The weights 1/3 belong to the centroid."),
        (2, "A floor line runs from 1 m to 3 m depth. What is the depth at the middle of its image?",
         "1.5 m", ["2 m", "2.5 m", "1.73 m"],
         "Blend 1/z: half of 1 + 1/3 is 2/3, and its inverse is 1.5. The answer 2 blends z itself."),
        (2, "For which triangle does the plain blend of z give the right depth everywhere?",
         "A triangle that faces the camera at one depth", ["A triangle that is large in the image",
                                                          "A triangle that is far to the side"],
         "With equal corner depths both blends give the same number. A tilt in depth makes them differ."),
        (3, "You move the near plane from 1 cm to 10 cm. The far plane is very far away. What happens to the depth step?",
         "It becomes 10 times smaller", ["It becomes 10 times larger", "It stays the same", "It becomes 100 times smaller"],
         "The step is about z squared over near times 2^b. The near plane is the strongest handle on it."),
        (3, "A finger covers half of a cup in a rendered image. What does the object mask of the cup hold?",
         "Only the visible half of the cup", ["The whole outline of the cup", "The finger and the cup together"],
         "The mask holds the pixels where the cup won the depth test. The hidden half lost to the finger."),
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
def test_weights_rebuild_the_point():
    a, b, c = (1.0, 1.0), (9.0, 2.0), (4.0, 8.0)
    rng = np.random.default_rng(1)
    for p in rng.uniform(0, 10, (200, 2)):
        ws = weights(a, b, c, p)
        assert abs(sum(ws) - 1.0) < 1e-12
        assert np.allclose(sum(w * np.array(q) for w, q in zip(ws, (a, b, c))), p)


@app.function
def test_inside_test_agrees_with_angles():
    # Independent path: from an inside point, the three corners are seen under angles that sum to a full turn.
    corners = [np.array(q) for q in ((1.0, 1.0), (9.0, 2.0), (4.0, 8.0))]
    rng = np.random.default_rng(4)
    for p in rng.uniform(0, 10, (300, 2)):
        ws = weights(*corners, p)
        if min(abs(w) for w in ws) < 1e-6:
            continue
        rays = [(q - p) / np.linalg.norm(q - p) for q in corners]
        turn = sum(math.acos(max(-1.0, min(1.0, float(rays[i] @ rays[(i + 1) % 3])))) for i in range(3))
        assert (min(ws) > 0) == (abs(turn - 2 * math.pi) < 1e-6)


@app.function
def test_blend_depth_equals_ray_plane_intersection():
    f = 500.0
    tri = np.array([[-0.5, -0.2, 1.0], [0.8, 0.1, 2.5], [0.0, 0.9, 4.0]])
    pix = [(f * p[0] / p[2], f * p[1] / p[2]) for p in tri]
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    rng = np.random.default_rng(8)
    for ws in rng.dirichlet([1, 1, 1], 100):
        x, y = (sum(w * q[k] for w, q in zip(ws, pix)) for k in (0, 1))
        ray = np.array([x / f, y / f, 1.0])
        z_true = normal @ tri[0] / (normal @ ray)
        assert abs(blend_depth(ws, tri[:, 2]) - z_true) < 1e-9


@app.function
def test_rasterized_area():
    # The pixel count approaches the area of the triangle. Its error is of the order of the outline, below 2 %.
    corners = [(20.0, 30.0), (280.0, 60.0), (120.0, 230.0)]
    mask, depth = rasterize(corners, [1.0, 1.0, 1.0], 300, 250)
    assert abs(mask.sum() / (abs(edge(*corners)) / 2.0) - 1.0) < 0.02
    assert np.allclose(depth[mask], 1.0) and np.all(np.isinf(depth[~mask]))


@app.function
def test_depth_step_matches_the_stored_numbers():
    near, far, bits, z = 0.05, 50.0, 16, 2.0
    # Walk away from z and count how many stored values pass. The mean step must match the formula.
    end = z + 0.05
    passed = stored_depth(end, near, far, bits) - stored_depth(z, near, far, bits)
    middle = depth_step(math.sqrt(z * end), near, far, bits)
    assert abs((end - z) / passed / middle - 1.0) < 0.05


@app.function
def test_label_wins_with_a_gap_above_one_step():
    near, far, bits, z = 0.1, 50.0, 16, 2.0
    step = depth_step(z, near, far, bits)
    full, seen = label_scene(z, 3.0 * step, near, far, bits)
    assert seen.sum() == full.sum()
    _, hidden = label_scene(z, 0.2 * step, near, far, bits)
    assert hidden.sum() < 0.5 * full.sum()


@app.function
def test_quiz_answers():
    a, b, c = (1.0, 1.0), (9.0, 2.0), (4.0, 8.0)
    assert np.allclose(weights(a, b, c, (5.0, 1.5)), (0.5, 0.5, 0.0))
    p = 0.5 * np.array(a) + 0.6 * np.array(b) - 0.1 * np.array(c)
    assert min(weights(a, b, c, p)) < 0
    assert abs(blend_depth((0.5, 0.5), (1.0, 3.0)) - 1.5) < 1e-12
    assert abs(depth_step(2.0, 0.01, 1e9, 16) / depth_step(2.0, 0.10, 1e9, 16) - 10.0) < 1e-6
    assert abs((1.0 / 4.0) / (1.0 / 2.0) - 0.5) < 1e-12


@app.function
def test_teach_back_numbers():
    assert abs(blend_depth((0.75, 0.25), (1.0, 5.0)) - 1.25) < 1e-12
    assert abs(0.75 * 1.0 + 0.25 * 5.0 - 2.0) < 1e-12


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
    # Visibility: which surface does a pixel see?

    Robots learn from millions of simulated camera images. Each pixel of them must show the nearest surface.
    The same test gives the object masks for training, and it hides the cup behind the finger.
    A renderer needs three small ideas for a full image: a side test, a blend and a comparison.

    | Where this idea lives in the repository | File |
    |---|---|
    | A depth test joins a rendered gate with a real background | [`integrations/drone_mujoco/splat/foreground.py`](../../integrations/drone_mujoco/splat/foreground.py) |
    | Depth and the object id of each pixel, by rays | [`fundamentals/gpu_physics/so101.py`](../../fundamentals/gpu_physics/so101.py) |
    | Object masks for a 3D object map | [`perception/object_map/scene.py`](../../perception/object_map/scene.py) |
    | Camera images for many simulated worlds on one GPU | [`integrations/mujofil/README.md`](../../integrations/mujofil/README.md) |
    | Transparent Gaussians: sort and blend, no single winner | [`real2sim2real/30_gaussian_splatting.py`](../real2sim2real/30_gaussian_splatting.py) |

    Images to try this on: [our rendered fly-throughs](https://huggingface.co/datasets/anatolicvs/mujoco-flythroughs-depth-poses) hold a depth image for every frame.

    Notation: $A$, $B$, $C$ are the corners of a triangle in the image. $w_A$, $w_B$, $w_C$ are the weights of a pixel.
    $z$ is the depth along the optical axis. $n$ and $f$ are the depths of the near and the far plane.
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
    ## 1. Is the pixel inside the triangle?

    A robot model is a mesh: thousands of small triangles. For each one the renderer asks which pixels it covers.
    A triangle has three sides, so ask three times: on which side of this line is the pixel?
    The signed area of the triangle (line, pixel) answers, since it flips its sign at the line (T1).
    If all three areas have the same sign, the pixel is inside.
    The areas do more. Divide each one by the full area and you get three weights that sum to 1.
    A weight says how close the pixel is to the corner on the other side.

    Here $A = (1, 1)$, $B = (9, 2)$ and $C = (4, 8)$. Drag the colored numbers sideways, or click one to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    pixel = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"E_{AB} &= 8 \cdot (\note{yy}{\tangle{y}} - 1) - 1 \cdot (\note{xx}{\tangle{x}} - 1) \\"
                r"E_{BC} &= -5 \cdot (\tangle{y} - 2) - 6 \cdot (\tangle{x} - 9) \\"
                r"E_{CA} &= -3 \cdot (\tangle{y} - 8) + 7 \cdot (\tangle{x} - 4)"
                r"\end{aligned}"
            ),
            parameters={
                "x": {"value": 5.0, "min_value": 0.0, "max_value": 10.0, "step": 0.1, "digits": 1, "color": DATA},
                "y": {"value": 4.0, "min_value": 0.0, "max_value": 9.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={"xx": "column of the pixel", "yy": "row of the pixel"},
            theme="light",
        )
    )
    return (pixel,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pixel):
    _p = (pixel.values["x"], pixel.values["y"])
    _p0 = (pixel.committed_values["x"], pixel.committed_values["y"])
    _corners = {"A": (1.0, 1.0), "B": (9.0, 2.0), "C": (4.0, 8.0)}
    areas = [edge(_corners[i], _corners[j], _p) for i, j in (("A", "B"), ("B", "C"), ("C", "A"))]
    ws_pixel = weights(*_corners.values(), _p)
    inside = min(ws_pixel) >= 0
    _parts = []
    for _name, _i, _j in (("weight of C", "A", "B"), ("weight of A", "B", "C"), ("weight of B", "C", "A")):
        _parts += [{"x": _q[0], "y": _q[1], "part": _name} for _q in (_corners[_i], _corners[_j], _p)]
    side_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["weight of A", "weight of B", "weight of C"], range: ["#6f5cbd", "#147a68", "#b45b1b"] },
            x: { domain: [0, 10], grid: true, label: "x" },
            y: { domain: [9, 0], grid: true, label: "y" },
            marks: [
                Plot.line(parts, { x: "x", y: "y", fill: "part", z: "part", fillOpacity: inside ? 0.35 : 0.12, curve: "linear-closed" }),
                Plot.line(corners, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, curve: "linear-closed" }),
                Plot.text(corners, { x: "x", y: "ty", text: "name", fontSize: 15, fill: "#222222" }),
                Plot.dot(old, { x: "x", y: "y", stroke: "#888888", r: 6 }),
                Plot.dot(now, { x: "x", y: "y", fill: "#222222", r: 6 }),
            ],
        })
        """,
        variables={
            "parts": _parts, "inside": bool(inside),
            "corners": [{"name": _k, "x": _q[0], "y": _q[1], "ty": _q[1] + (0.5 if _k == "C" else -0.5)} for _k, _q in _corners.items()],
            "now": [{"x": _p[0], "y": _p[1]}], "old": [{"x": _p0[0], "y": _p0[1]}],
        },
        width=520,
        height=380,
    )
    mo.vstack(
        [
            pixel,
            side_plot,
            mo.md(
                rf"""
                $E_{{AB}} = {areas[0]:.1f}$, $E_{{BC}} = {areas[1]:.1f}$, $E_{{CA}} = {areas[2]:.1f}$. The pixel is **{"inside" if inside else "outside"}**.
                The weights are $w_A = {ws_pixel[0]:.2f}$, $w_B = {ws_pixel[1]:.2f}$ and $w_C = {ws_pixel[2]:.2f}$.
                The colored parts are the three areas. The gray ring is the pixel before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return areas, inside, ws_pixel


@app.cell(hide_code=True)
def _(areas, inside, mo, ws_pixel):
    mo.md(rf"""
    **Analogy.** Walk around a field along its fence. If the ball is always on your left, it lies in the field.
    The sign of each area says left or right.

    **Do.** Predict first, then drag to check:

    1. Put the pixel on corner $A$. What are the three weights?
    2. Cross the side $AB$. Which area changes its sign?
    3. Find the point where all three weights are 1/3.

    **Observe.** The areas sum to {sum(areas):.0f}, twice the area of the triangle, wherever the pixel is.
    The smallest weight is {min(ws_pixel):.2f}, so the pixel is {"covered" if inside else "not covered"}.
    A GPU tests many pixels at once, because each area is only two products and a few differences.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_inside = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_inside])
    return (check_inside,)


@app.cell(hide_code=True)
def _(check_inside, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_inside.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The depth between the corners

    Only the corners of a triangle have a known depth. A pixel inside needs its own depth.
    The weights (section 1) can blend the corner depths. But is a blend of $z$ correct?
    Think of a straight road to the horizon. The middle of the road in the image is not the middle of the road.
    The far half of the road shrinks to a short piece near the horizon.
    Divide the plane equation (T3) by $z$ and use the projection (T2). Then $1/z$ is a linear function of $x$ and $y$.
    So blend $1/z$ and invert at the end. The widget shows one edge between two corners.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    road = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\frac{1}{z} = \frac{1 - \note{ss}{\tangle{s}}}{\note{aa}{\tangle{za}}\,\text{m}}"
                r" + \frac{\tangle{s}}{\note{bb}{\tangle{zb}}\,\text{m}}"
            ),
            parameters={
                "s": {"value": 0.5, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": DATA},
                "za": {"value": 1.0, "min_value": 0.3, "max_value": 6.0, "step": 0.1, "digits": 1, "color": STATE},
                "zb": {"value": 5.0, "min_value": 0.3, "max_value": 6.0, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={"ss": "share of the way in the image", "aa": "depth of corner A", "bb": "depth of corner B"},
            theme="light",
        )
    )
    return (road,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, road):
    _v, _v0 = road.values, road.committed_values
    _s = np.linspace(0, 1, 101)
    z_right = float(blend_depth((1 - _v["s"], _v["s"]), (_v["za"], _v["zb"])))
    z_plain = (1 - _v["s"]) * _v["za"] + _v["s"] * _v["zb"]
    _rows = [{"s": float(_a), "z": float(_z), "blend": "blend of 1/z"}
             for _a, _z in zip(_s, blend_depth((1 - _s, _s), (_v["za"], _v["zb"])))]
    _rows += [{"s": float(_a), "z": float((1 - _a) * _v["za"] + _a * _v["zb"]), "blend": "blend of z"} for _a in _s]
    _old = [{"s": float(_a), "z": float(_z)} for _a, _z in zip(_s, blend_depth((1 - _s, _s), (_v0["za"], _v0["zb"])))]
    road_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["blend of 1/z", "blend of z"], range: ["#246bce", "#b45b1b"] },
            x: { label: "share of the way from A to B in the image" },
            y: { domain: [0, 6.2], grid: true, label: "depth (m)" },
            marks: [
                Plot.line(old, { x: "s", y: "z", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "s", y: "z", stroke: "blend", strokeWidth: 2 }),
                Plot.dot(now, { x: "s", y: "z", fill: "blend", r: 6 }),
            ],
        })
        """,
        variables={
            "rows": _rows, "old": _old,
            "now": [{"s": _v["s"], "z": z_right, "blend": "blend of 1/z"}, {"s": _v["s"], "z": z_plain, "blend": "blend of z"}],
        },
        width=620,
        height=290,
    )
    mo.vstack(
        [
            road,
            road_plot,
            mo.md(
                rf"""
                The true depth at this pixel is {z_right:.2f} m. The plain blend of $z$ gives {z_plain:.2f} m, so it is off by {abs(z_plain - z_right):.2f} m.
                Dashed: the blue curve before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return z_plain, z_right


@app.cell(hide_code=True)
def _(mo, road, z_plain, z_right):
    _v = road.values
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Make both corner depths equal. What happens to the gap between the curves?
    2. Put $A$ at 0.3 m and $B$ at 6 m. How far along the image do you reach a depth of 1 m?
    3. Swap the two depths. Which corner pulls the depth towards itself?

    **Observe.** At {_v["s"] * 100:.0f} % of the way in the image, the road is {z_right:.2f} m deep and not {z_plain:.2f} m.
    The near corner always wins more than its share. A wrong blend moves surfaces back and lets hidden parts show through.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_blend = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_blend])
    return (check_blend,)


@app.cell(hide_code=True)
def _(check_blend, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_blend.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The nearest surface wins, if the numbers can tell

    Several triangles cover one pixel. Sorting them all is slow, and triangles that cut each other have no order.
    The depth buffer needs no order. It stores one depth for each pixel and starts with the far plane.
    A new surface replaces the old one only if its depth (section 2) is smaller. Then the color or the object id changes too.
    The ids at the end are the masks: each pixel names the surface that won.

    The buffer has $b$ bits, so it knows only $2^b$ depths (T4). A classic buffer spreads them evenly over $1/z$, not over $z$.
    The step between two values at depth $z$ is then $\Delta z$ below, in metres. A label that is closer to its wall than one step loses pixels.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    buffer = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\text{gap} = \note{gg}{\tangle{gap}}\,\text{mm}, \qquad "
                r"\Delta z \approx \frac{\note{zz}{\tangle{z}}^2}{2^{\note{bb}{\tangle{bits}}}} \cdot "
                r"\left(\frac{1}{\note{nn}{\tangle{near}}} - \frac{1}{\note{ff}{\tangle{far}}}\right)"
            ),
            parameters={
                "z": {"value": 2.0, "min_value": 0.5, "max_value": 6.0, "step": 0.1, "digits": 1, "color": STATE},
                "far": {"value": 50, "min_value": 7, "max_value": 100, "step": 1, "digits": 0, "color": MODEL},
                "near": {"value": 0.02, "min_value": 0.01, "max_value": 0.40, "step": 0.01, "digits": 2, "color": MODEL},
                "bits": {"value": 16, "min_value": 14, "max_value": 24, "step": 1, "digits": 0, "color": MODEL},
                "gap": {"value": 2.0, "min_value": 0.1, "max_value": 10.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={"zz": "depth of the wall (m)", "ff": "far plane (m)", "nn": "near plane (m)", "bb": "bits",
                   "gg": "label in front of the wall"},
            theme="light",
        )
    )
    return (buffer,)


@app.cell(hide_code=True)
def _(ObservablePlot, buffer, mo):
    _v, _v0 = buffer.values, buffer.committed_values
    _bits = int(round(_v["bits"]))
    step_mm = 1000.0 * depth_step(_v["z"], _v["near"], _v["far"], _bits)
    _full, _seen = label_scene(_v["z"], _v["gap"] / 1000.0, _v["near"], _v["far"], _bits)
    share_seen = float(_seen.sum() / _full.sum())
    _rows = [{"u": int(_c), "v": int(_r), "id": "label wins" if _seen[_r, _c] else "wall wins on the label"}
             for _r, _c in zip(*np.nonzero(_full))]
    mask_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["label wins", "wall wins on the label"], range: ["#246bce", "#e8b48c"] },
            x: { domain: [0, 48], label: "u (pixels)" },
            y: { domain: [36, 0], label: "v (pixels)" },
            marks: [
                Plot.rect(rows, { x1: "u", x2: d => d.u + 1, y1: "v", y2: d => d.v + 1, fill: "id" }),
                Plot.frame({ stroke: "#222222" }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=370,
        height=310,
    )
    _zs = np.linspace(0.5, 6.0, 80)

    def _curve(vals):
        return [{"z": float(_z), "step": float(1000 * depth_step(_z, vals["near"], vals["far"], int(round(vals["bits"]))))} for _z in _zs]

    step_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { label: "depth of the wall (m)" },
            y: { type: "log", domain: [0.001, 1000], grid: true, label: "step (mm)", ticks: 6, tickFormat: "~g" },
            marks: [
                Plot.ruleY([gap], { stroke: "#b45b1b", strokeDasharray: "2,3", strokeWidth: 2 }),
                Plot.line(old, { x: "z", y: "step", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(curve, { x: "z", y: "step", stroke: "#6f5cbd", strokeWidth: 2, clip: true }),
                Plot.dot(now, { x: "z", y: "step", fill: "#246bce", r: 6, clip: true }),
            ],
        })
        """,
        variables={"curve": _curve(_v), "old": _curve(_v0), "gap": _v["gap"], "now": [{"z": _v["z"], "step": step_mm}]},
        width=330,
        height=310,
    )
    mo.vstack(
        [
            buffer,
            mo.hstack([mask_plot, step_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the mask of a triangular label on a slightly tilted wall. The label wins {share_seen * 100:.0f} % of its pixels.
                Right: the step of the buffer against depth. The blue dot is this wall: $\Delta z = {step_mm:.3g}$ mm.
                The dotted line is the gap of {_v["gap"]:.1f} mm. Dashed: the curve before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return share_seen, step_mm


@app.cell(hide_code=True)
def _(buffer, mo, share_seen, step_mm):
    _v = buffer.values
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Move the near plane from 0.02 m to 0.20 m. What happens to the stripes?
    2. Move the far plane from 50 m to 100 m. Why does almost nothing happen?
    3. Double the depth of the wall. By which factor does the step grow?

    **Observe.** The gap is {_v["gap"] / step_mm:.2f} steps wide, and the mask holds {share_seen * 100:.0f} % of the label.
    Stripes in a simulated camera image are a fault of the near plane, not of the mesh.
    A wrist camera needs a small near plane, so give it more bits or a renderer that casts rays.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_buffer = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_buffer])
    return (check_buffer,)


@app.cell(hide_code=True)
def _(check_buffer, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_buffer.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: 1/z is linear in the image": mo.md(r"""
            Why divide by $Z$? The image coordinates are ratios with $Z$ below the line, so a division makes them appear.
            Start with the plane $a X + b Y + c Z = h$ (T3) and divide by $Z$.
            The projection (T2) gives $X/Z = x/f_{px}$ and $Y/Z = y/f_{px}$, with the focal length $f_{px}$ in pixels:

            $$\frac{h}{Z} = \frac{a}{f_{px}}\,x + \frac{b}{f_{px}}\,y + c.$$

            The right side is linear in $x$ and $y$. The barycentric weights reproduce every linear function from its corner values.
            So $1/Z = w_A/Z_A + w_B/Z_B + w_C/Z_C$.
            The test `test_blend_depth_equals_ray_plane_intersection` meets the plane with 100 pixel rays instead.
            The three side tests go back to J. Pineda, *A Parallel Algorithm for Polygon Rasterization*, SIGGRAPH 1988.
            """),
            "Derivation: the step of the depth buffer": mo.md(r"""
            Why a derivative? The stored value changes by one unit, and we want the change of $z$ that belongs to it.
            The buffer keeps $d$ with $d = 0$ at the near plane and $d = 1$ at the far plane, linear in $1/z$:

            $$d(z) = \frac{f\,(z - n)}{z\,(f - n)}, \qquad \frac{\mathrm{d}d}{\mathrm{d}z} = \frac{f\,n}{(f - n)\,z^2}.$$

            One unit is $1/2^b$, more exactly $1/(2^b - 1)$ (T4). Divide it by the slope:

            $$\Delta z = \frac{z^2\,(f - n)}{f\,n\,2^b} = \frac{z^2}{2^b}\left(\frac{1}{n} - \frac{1}{f}\right).$$

            For a far plane at infinity this becomes $z^2 / (n\,2^b)$. The far plane drops out, and the near plane stays.
            The test `test_depth_step_matches_the_stored_numbers` counts the stored values over 5 cm.
            Many current renderers store $1 - d$ as a float. That spends the fine steps of floats on the far range.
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

            **Teach back.** A table edge runs from 1 m to 5 m depth. A pixel lies at one quarter of the way in the image.
            What is its depth? What would the plain blend say? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                r"$1/z = 0.75/1 + 0.25/5 = 0.8$, so $z = 1.25$ m. The plain blend gives $0.75 \cdot 1 + 0.25 \cdot 5 = 2$ m. "
                r"A cup at 1.5 m would then seem to stand in front of the table edge.")}),
            mo.md(r"""
            **Gap check.** If the depth did not come, reread section 2 and the first derivation.
            The next notebook asks the same question for a single ray: [Rays, triangles and trees](04_ray_triangle_bvh.py).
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
