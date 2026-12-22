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
        "support_height_m": 0.75,  # results/public_scan_kitchen.json stages["metric.mono_depth"].result.support_heights_m[0]
        "floor_source": "table_height_prior",  # stages["metric.mono_depth"].result.floor_source
        "table_extent_m": (1.396, 0.786, 0.091),  # assets[0].extent_m (wooden_table), rounded
        "table_volume_m3": 0.6736,  # assets[0].volume_m3
        "bulldozer_extent_m": (0.356, 0.312, 0.192),  # assets[1].extent_m (lego_bulldozer), rounded
        "bulldozer_volume_m3": 0.007335,  # assets[1].volume_m3
        "movable": 1,  # stages["curate.geometric"].result.movable
    }


@app.function
def settings():
    """Settings in the code and the test thresholds (not measurements), each with its file and line."""
    return {
        "support_margin_m": 0.005,  # plugins/segment_assets.py line 161
        "plane_band_m": 0.03,  # plugins/segment_assets.py lines 142 and 147
        "z_max": 4.0,  # plugins/segment_assets.py line 106 (robust filter)
        "mad_scale": 1.4826,  # plugins/segment_assets.py line 108
        "max_movable_m3": 0.05,  # plugins/segment_assets.py line 252, plugins.yaml curate.geometric defaults
        "volume_band": (0.85, 1.15),  # tests/test_assets_hull.py line 49
        "height_tol_m": 0.01,  # tests/test_assets_hull.py line 51
        "coacd_threshold": 0.05,  # plugins/objects_r2s2r.py line 90
        "coacd_max_parts": 16,  # plugins/objects_r2s2r.py line 91
        "tin_radius_m": 0.035,  # fixtures/tabletop.py line 23 (tea_tin, cylinder radius)
        "tin_height_m": 0.12,  # fixtures/tabletop.py line 23 (half height 0.06)
        "mug_radius_m": 0.04,  # fixtures/tabletop.py line 24 (mug, cylinder radius)
        "mug_height_m": 0.10,  # fixtures/tabletop.py line 24 (half height 0.05)
    }


@app.function
def shoelace(poly):
    """Area of a simple polygon from its corners in order (positive when counter-clockwise)."""
    p = np.asarray(poly, float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


@app.function
def u_channel(width, height, notch_w, notch_d):
    """Corners (counter-clockwise) of a U cross-section and its three convex parts (left, right, base)."""
    t = (width - notch_w) / 2.0
    floor = height - notch_d
    poly = [(0, 0), (width, 0), (width, height), (width - t, height), (width - t, floor), (t, floor), (t, height), (0, height)]
    parts = [[(0, 0), (t, 0), (t, height), (0, height)],
             [(width - t, 0), (width, 0), (width, height), (width - t, height)],
             [(t, 0), (width - t, 0), (width - t, floor), (t, floor)]]
    return poly, parts


@app.function
def u_overfill(width, height, notch_w, notch_d):
    """(true area, hull area, extra share) of the U: the hull is the full rectangle."""
    true = width * height - notch_w * notch_d
    return true, width * height, notch_w * notch_d / true


@app.function
def frustum_volume(h, r_bottom, r_top):
    """Volume of a frustum: pi h (r0^2 + r0 r1 + r1^2) / 3."""
    return math.pi * h * (r_bottom ** 2 + r_bottom * r_top + r_top ** 2) / 3.0


@app.function
def completion(h, r0, r1, z_min):
    """Hulls of a round object (radius r0 at the foot, r1 at the top, height h) seen from z_min upward.

    Returns true volume, the hull of the seen points alone, and the hull with the footprint copied
    down to the support (segment_assets.py lines 161 to 164): volumes and heights.
    """
    r_a = r0 + (r1 - r0) * z_min / h  # radius of the lowest seen ring
    true = frustum_volume(h, r0, r1)
    seen = frustum_volume(h - z_min, r_a, r1)
    if r1 >= r_a:
        filled = math.pi * r1 ** 2 * h  # the wide top, copied down: a cylinder
    else:
        filled = math.pi * r_a ** 2 * z_min + frustum_volume(h - z_min, r_a, r1)
    return {"true": true, "seen": seen, "filled": filled, "h_seen": h - z_min, "h_filled": h, "r_a": r_a}


@app.function
def monotone_chain(points):
    """2D convex hull, counter-clockwise: the monotone chain of robots/tidybot.py lines 97 to 115."""
    P = np.unique(np.round(np.asarray(points, float), 6), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and cross(h[-1] - h[-2], p - h[-2]) <= 0:
                h.pop()
            h.append(p)
        return h

    lower, upper = half(P), half(P[::-1])
    return np.array(lower[:-1] + upper[:-1])


@app.function
def robust_keep(P, z_max=4.0):
    """The mask of robust_filter (segment_assets.py lines 106 to 109): MAD z-score below z_max on every axis."""
    P = np.asarray(P, float)
    med = np.median(P, axis=0)
    mad = np.median(np.abs(P - med), axis=0) * settings()["mad_scale"] + 1e-9
    return np.all(np.abs(P - med) / mad < z_max, axis=1)


@app.function
def table_points(extent_x, extent_y, top_z, n=600, seed=3):
    """n seeded points spread over a rectangular table top centred at the origin, at height top_z."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-0.5, 0.5, (n, 2)) * np.array([extent_x, extent_y])
    return np.column_stack([xy, np.full(n, top_z)])


@app.function
def support_prism(extent_x, extent_y, top_z, outlier_d):
    """Footprint hull and prism volume of a table top with one stray point outlier_d past its short edge."""
    P = table_points(extent_x, extent_y, top_z)
    stray = np.array([[extent_x / 2.0 + outlier_d, 0.0, top_z]])
    allp = np.vstack([P, stray])
    keep = robust_keep(allp, settings()["z_max"])
    clean = monotone_chain(P[:, :2])
    hull = monotone_chain(allp[keep][:, :2])
    return {"points": P, "stray": stray[0], "stray_kept": bool(keep[-1]), "hull": hull, "clean": clean,
            "area": shoelace(hull), "clean_area": shoelace(clean), "volume": shoelace(hull) * top_z}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    m = measured()
    return [
        ("Which shape does MuJoCo use when it collides a mesh geom?",
         "The convex hull of the mesh vertices (MuJoCo XML reference, mesh element)."),
        ("What does the convex hull do to a U-shaped object?",
         "It fills the notch. The extra share is (notch width x notch depth) / true area."),
        ("How many convex parts cover a U-shaped channel exactly?", "Three: two walls and the base."),
        ("Why does assets.hull copy the footprint down to the support?",
         "The camera never sees the bottom. Without the copy the hull starts at the lowest seen point and floats."),
        ("What does tests/test_assets_hull.py demand of each reconstructed object?",
         "Volume within 15 % of the true volume and height within 1 cm."),
        ("How does assets.hull build a support such as a table?",
         "A prism: the 2D hull of the top points, extruded from the floor up to the fitted plane height."),
        ("What is the footprint area of the kitchen table prism?",
         f"Volume / height = {m['table_volume_m3']} / {m['support_height_m']} = {m['table_volume_m3'] / m['support_height_m']:.3f} m^2."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Convex: segments stay inside",
         "A set is convex when the segment between any two of its points lies inside the set."),
        ("T2", "MuJoCo collides the mesh hull",
         "MuJoCo collides a mesh geom by the convex hull of its vertices (XML reference, mesh element)."),
        ("T3", "Prism: base times height",
         "The volume of a prism is the area of its base times its height."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("O", "The hull fills every notch", ["T1", "T2"]),
        ("C", "Convex parts follow the notch", ["O"]),
        ("B", "Copy the footprint down", ["T2"]),
        ("P", "Support prism: area times height", ["T3"]),
        ("G", "Collision shapes for each asset", ["C", "B", "P"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Which of these shapes is convex?",
         "A filled disk", ["A filled letter L", "A ring", "A filled star"],
         "In a filled disk every segment between two points stays inside. The L, the ring and the star each have "
         "two points whose segment leaves the shape. "
         "If this was new, read [Convex hulls and convex parts](41_convex_hull_decomposition.py), section 1."),
        ("footing", "The segment stage pastes a mask for each object. What does the assets stage get from it?",
         "The object pixels of each frame", ["The 3D mesh of each object", "The mass of each object"],
         "The segment stage writes label images. The assets stage lifts the labelled depth pixels to 3D points. "
         "If this was new, read [Segmentation](06_segmentation_masks.py), section 3."),
        (1, "A channel 10 cm high has a notch 7 cm deep. A small cube falls into the notch in MuJoCo. Where does it stop?",
         "On the hull, 7 cm above the notch floor", ["On the notch floor", "Below the channel, on the table"],
         "MuJoCo collides the convex hull (T2). The hull closes the notch at the top, so the cube rests on it."),
        (1, "How many convex parts cover a U-shaped channel exactly?",
         "3", ["1", "2", "4"],
         "A part with points of both walls would hold the segment across the notch (T1). A part with a wall top and "
         "the base middle holds a segment through the notch too. So three parts: two walls and the base."),
        (2, "Without the copy, the camera sees a 12 cm tin down to 3 cm above the table. How tall is its hull?",
         "9 cm", ["12 cm", "15 cm"],
         "The hull of the seen points starts at the lowest seen point: 12 - 3 = 9 cm. "
         "The test demands the height within 1 cm, so this hull fails."),
        (2, "A bowl is wider at its rim than at its foot. What does the copied footprint add?",
         "Volume under the rim", ["Nothing: the hull stays exact", "Volume inside the foot only"],
         "The footprint is the shadow of the widest ring, the rim. Copied down, it makes a cylinder of the rim radius."),
        (3, "The kitchen table prism holds 0.6736 m^3 and stands 0.75 m high. What is its footprint area?",
         "About 0.90 m^2", ["About 0.51 m^2", "About 1.10 m^2", "About 0.67 m^2"],
         "Area = volume / height = 0.6736 / 0.75 = 0.898 m^2 (T3). The answer 0.51 multiplies instead of dividing; "
         "1.10 is the box around the kept points."),
        (3, "One stray point lies 0.5 m past the short edge of the table top. What happens to the footprint?",
         "It grows to the point", ["It keeps its shape", "It shrinks"],
         "The robust filter keeps the point (its bound lies near 2 m here), and a hull contains every point it gets."),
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
def test_u_channel_areas():
    # Shoelace of the U corners against the closed form, and scipy's Qhull hull area against the rectangle.
    for notch_w, notch_d in [(6.0, 7.0), (1.0, 0.5), (7.6, 9.5)]:
        poly, parts = u_channel(8.0, 10.0, notch_w, notch_d)
        true, hull, _ = u_overfill(8.0, 10.0, notch_w, notch_d)
        assert abs(shoelace(poly) - true) < 1e-9
        assert abs(ConvexHull(np.array(poly)).volume - hull) < 1e-9
        assert abs(sum(shoelace(p) for p in parts) - true) < 1e-9


@app.function
def test_completion_matches_qhull():
    # Rings of 720 points on the seen side, the top disk and (with completion) the footprint copy, hulled by Qhull.
    # A 720-gon has (720 / 2 pi) sin(2 pi / 720) = 0.99999 of the disk area: a 1e-3 tolerance is ample.
    ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    for h, r0, r1, z_min in [(12.0, 3.5, 3.5, 2.0), (12.0, 3.5, 2.0, 3.0), (12.0, 3.5, 6.0, 1.0), (10.0, 4.0, 5.0, 4.0)]:
        res = completion(h, r0, r1, z_min)
        zs = np.linspace(z_min, h, 9)
        side = np.vstack([np.column_stack([(r0 + (r1 - r0) * z / h) * np.cos(ang), (r0 + (r1 - r0) * z / h) * np.sin(ang),
                                           np.full_like(ang, z)]) for z in zs])
        seen_vol = ConvexHull(side).volume
        foot = side.copy()
        foot[:, 2] = 0.0
        filled_vol = ConvexHull(np.vstack([side, foot])).volume
        assert abs(seen_vol / res["seen"] - 1.0) < 1e-3 and abs(filled_vol / res["filled"] - 1.0) < 1e-3
        assert abs(ConvexHull(np.column_stack([r0 * np.cos(ang), r0 * np.sin(ang), np.zeros_like(ang)]).tolist()
                              + np.column_stack([r1 * np.cos(ang), r1 * np.sin(ang), np.full_like(ang, h)]).tolist())
                   .volume / res["true"] - 1.0) < 1e-3


@app.function
def test_monotone_chain_matches_qhull():
    rng = np.random.default_rng(12)
    for _ in range(20):
        P = rng.normal(size=(60, 2))
        mine = monotone_chain(P)
        ref = P[ConvexHull(P).vertices]
        assert {tuple(np.round(p, 6)) for p in mine} == {tuple(np.round(p, 6)) for p in ref}
        assert shoelace(mine) > 0  # counter-clockwise


@app.function
def test_prism_volume_and_robust_bound():
    res = support_prism(1.396, 0.786, 0.75, 0.0)
    corners = np.vstack([np.column_stack([res["hull"], np.zeros(len(res["hull"]))]),
                         np.column_stack([res["hull"], np.full(len(res["hull"]), 0.75)])])
    assert abs(ConvexHull(corners).volume - res["volume"]) < 1e-9  # prism = base area x height (T3)
    # The robust bound on x: a stray point just inside the bound stays, just outside it goes.
    P = table_points(1.396, 0.786, 0.75)
    med_x = np.median(np.append(P[:, 0], 5.0))
    mad_x = np.median(np.abs(np.append(P[:, 0], 5.0) - med_x)) * 1.4826
    bound = med_x + 4.0 * mad_x
    for x, expect in ((bound - 1e-3, True), (bound + 1e-3, False)):
        Q = np.vstack([P, [x, 0.0, 0.75]])
        assert bool(robust_keep(Q)[-1]) == expect


@app.function
def test_measured_numbers_are_consistent():
    m, s = measured(), settings()
    # The table is a prism from the floor to the support height: its footprint fits in the box of its kept points.
    area = m["table_volume_m3"] / m["support_height_m"]
    assert area <= m["table_extent_m"][0] * m["table_extent_m"][1]
    assert abs(area - 0.898) < 1e-3
    # Curation: the bulldozer hull is below the Movable limit, and the run reports one Movable object.
    assert m["bulldozer_volume_m3"] < s["max_movable_m3"] < m["table_volume_m3"] and m["movable"] == 1


@app.function
def test_quiz_answers():
    poly, parts = u_channel(10.0, 10.0, 6.0, 7.0)
    assert len(parts) == 3 and abs(sum(shoelace(p) for p in parts) - shoelace(poly)) < 1e-9
    assert abs(completion(12.0, 3.5, 3.5, 3.0)["h_seen"] - 9.0) < 1e-12
    bowl = completion(10.0, 3.0, 6.0, 1.0)
    assert bowl["filled"] > bowl["true"] * 1.3
    assert abs(0.6736 / 0.75 - 0.898) < 1e-3 and abs(0.6736 * 0.75 - 0.505) < 1e-3
    assert abs(1.396 * 0.786 - 1.097) < 1e-3
    res = support_prism(1.396, 0.786, 0.75, 0.5)
    assert res["stray_kept"] and res["area"] > res["clean_area"]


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Assets: carving, the support prism and convex parts

    A robot can only push, lift and place what the simulator can collide.
    The assets stage turns the object points of each mask into a closed mesh for MuJoCo.
    This notebook shows why that mesh must be convex, what convexity costs, and how the stage closes the hidden bottom.

    | Where this idea lives in the repository | File |
    |---|---|
    | `assets.hull`: points, filters, support prism, hull | [`real2sim2real/plugins/segment_assets.py`](../../real2sim2real/plugins/segment_assets.py) |
    | Volume and height thresholds of the assets | [`real2sim2real/tests/test_assets_hull.py`](../../real2sim2real/tests/test_assets_hull.py) |
    | Convex parts of library objects (CoACD) | [`real2sim2real/plugins/objects_r2s2r.py`](../../real2sim2real/plugins/objects_r2s2r.py) |
    | One MuJoCo geom per collision part | [`real2sim2real/plugins/export.py`](../../real2sim2real/plugins/export.py) |
    | Kitchen results | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json) |

    How to compute a hull, and how CoACD cuts a mesh into parts, is the topic of
    [notebook 41](41_convex_hull_decomposition.py). Here we use hulls and look at what they do to an asset.
    [Notebook 08](08_physics_mass_settle.py) then turns the hull volumes into masses.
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
    _s = settings()
    mo.md(rf"""
    ## 1. MuJoCo sees the hull: it fills every notch

    A scan gives points, and a mug or a toy has notches and hollows. Which shape does the simulator collide?
    MuJoCo collides each mesh geom by the convex hull of its vertices (T2).
    The [MuJoCo XML reference](https://github.com/google-deepmind/mujoco/blob/3ed81f864c75957b507a9f9453d112f2cb9d243f/doc/XMLreference.rst), lines 1453 to 1454, says so.
    A convex set holds every segment between two of its points (T1), so the hull closes every notch.
    Take a U-shaped channel with the outer size of the synthetic mug: {100 * 2 * _s["mug_radius_m"]:.0f} cm wide, {100 * _s["mug_height_m"]:.0f} cm high.
    Its notch has width $w$ and depth $c$. The hull is the full rectangle, so it adds the area $w\,c$.
    Several convex parts can follow the notch: each part becomes its own geom (`export.py`, lines 90 to 92).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    notch = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\frac{A_{\text{hull}} - A}{A} = \frac{w\,c}{W H - w\,c},\quad "
                r"w = \note{ww}{\tangle{w}},\ c = \note{cc}{\tangle{c}}"
            ),
            parameters={
                "w": {"value": 6.0, "min_value": 1.0, "max_value": 7.6, "step": 0.1, "digits": 1, "color": MODEL},
                "c": {"value": 7.0, "min_value": 0.0, "max_value": 9.5, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={"ww": "notch width, cm", "cc": "notch depth, cm"},
            theme="light",
        )
    )
    return (notch,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, notch):
    _s = settings()
    _W, _H = 100 * 2 * _s["mug_radius_m"], 100 * _s["mug_height_m"]
    _w, _c = notch.values["w"], notch.values["c"]
    _poly, _parts = u_channel(_W, _H, _w, _c)
    true_area, hull_area, extra = u_overfill(_W, _H, _w, _c)
    _t = (_W - _w) / 2.0
    _shape = [{"x": x, "y": y} for x, y in _poly + [_poly[0]]]
    _gap = [{"x": x, "y": y} for x, y in [(_t, _H - _c), (_W - _t, _H - _c), (_W - _t, _H), (_t, _H), (_t, _H - _c)]]
    _parts_rows = [{"x": x, "y": y, "k": k} for k, part in enumerate(_parts) for x, y in part + [part[0]]]
    _hull = [{"x": x, "y": y} for x, y in [(0, 0), (_W, 0), (_W, _H), (0, _H), (0, 0)]]
    _cube = 0.6
    _rest = [{"x1": _W / 2 - _cube, "x2": _W / 2 + _cube, "y1": _H, "y2": _H + 2 * _cube, "c": "on the hull (MuJoCo)"},
             {"x1": _W / 2 - _cube, "x2": _W / 2 + _cube, "y1": _H - _c, "y2": _H - _c + 2 * _cube, "c": "on the true floor"}]
    _shape_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["on the hull (MuJoCo)", "on the true floor"], range: ["#b45b1b", "#888888"] },
            x: { domain: [-1, 9], label: "cm" },
            y: { domain: [-0.5, 12], label: "cm" },
            marks: [
                Plot.line(gap, { x: "x", y: "y", fill: "#b45b1b", fillOpacity: 0.35, stroke: null }),
                Plot.line(shape, { x: "x", y: "y", fill: "#246bce", fillOpacity: 0.35, stroke: "#246bce", strokeWidth: 2 }),
                Plot.line(parts, { x: "x", y: "y", z: "k", stroke: "#6f5cbd", strokeWidth: 1, strokeDasharray: "3,2" }),
                Plot.line(hull, { x: "x", y: "y", stroke: "#222222", strokeDasharray: "6,4" }),
                Plot.rect(rest, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", stroke: "c", strokeWidth: 2, fill: "white", fillOpacity: 0.6 }),
            ],
        })
        """,
        variables={"gap": _gap, "shape": _shape, "parts": _parts_rows, "hull": _hull, "rest": _rest},
        width=300,
        height=330,
    )
    _cs = np.linspace(0.0, 9.5, 96)
    _curve = [{"c": float(x), "e": 100 * u_overfill(_W, _H, _w, float(x))[2]} for x in _cs]
    _curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 9.5], label: "notch depth c, cm" },
            y: { grid: true, label: "extra area of the hull, % of the true area" },
            marks: [
                Plot.line(curve, { x: "c", y: "e", stroke: "#444444", strokeWidth: 2 }),
                Plot.dot([now], { x: "c", y: "e", fill: "#6f5cbd", r: 6 }),
            ],
        })
        """,
        variables={"curve": _curve, "now": {"c": _c, "e": 100 * extra}},
        width=360,
        height=330,
    )
    mo.vstack(
        [
            notch,
            mo.hstack([_shape_plot, _curve_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Blue: the U, {true_area:.1f} cm². Dashed black: its hull, {hull_area:.1f} cm². Orange: the filled notch.
                The hull adds {100 * extra:.0f} % of the true area. Dotted purple: three convex parts that cover the U exactly.
                Squares: where a {2 * _cube:.1f} cm cube rests in MuJoCo with one hull, and on the true floor.
                """
            ),
        ],
        gap=0.6,
    )
    return extra, hull_area, true_area


@app.cell(hide_code=True)
def _(extra, mo, notch):
    _m, _s = measured(), settings()
    _c = notch.values["c"]
    _box = float(np.prod(_m["bulldozer_extent_m"]))
    mo.md(rf"""
    **Analogy.** Shrink-wrap a cup. The foil spans the opening: a marble placed on top rolls on the foil, not into the cup.

    **Do.** Predict first, then drag to check:

    1. Set $c = 0$. What extra area does the hull add?
    2. Drag $c$ to 9.5 with $w = 7.6$. How many times the true area does the hull hold?
    3. Which notch, wide or deep, raises the resting cube more?

    **Observe.** Now the hull adds {100 * extra:.0f} %. The cube rests {_c:.1f} cm above the true floor of the notch.
    The library objects (mugs, cups, bowls) get convex parts from CoACD when `objects_r2s2r.py` converts them.
    It runs with the threshold {_s["coacd_threshold"]} and at most {_s["coacd_max_parts"]} parts (`objects_r2s2r.py`, lines 90 to 91).
    Scanned objects get one hull: `segment_assets.py` line 11 leaves non-convex scans to a later plugin.
    The kitchen bulldozer hull holds {_m["bulldozer_volume_m3"]:.6f} m³, {100 * _m["bulldozer_volume_m3"] / _box:.0f} % of the box around its kept points.
    The run has no true bulldozer volume, so nobody knows its overfill.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_notch = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_notch])
    return (check_notch,)


@app.cell(hide_code=True)
def _(check_notch, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_notch.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = settings()
    mo.md(rf"""
    ## 2. The hidden bottom: copy the footprint down

    The cameras look from above and from the side. No camera sees the face that rests on the table.
    The plugin also drops points within {1000 * _s["support_margin_m"]:.0f} mm of the support, the table pixels inside the mask (line 161).
    So the lowest seen point sits a height $z_{{\min}}$ above the table. The hull of the seen points starts there and floats (T2).
    The plugin knows that the object rests on the support. So it copies every point down onto the support plane (lines 162 to 164).
    The hull of points and copies reaches the table. Take the tea tin of the synthetic scene and let its top radius differ.
    The test of the stage demands two things (`tests/test_assets_hull.py`, lines 49 and 51).
    The volume must lie within 15 % and the height within 1 cm of the truth.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    bottom = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"z_{\min} &= \note{zz}{\tangle{zmin}}\ \text{cm} \\[4pt]"
                r"r_{\text{top}} &= \note{tt}{\tangle{taper}} \cdot r_{\text{foot}}"
                r"\end{aligned}"
            ),
            parameters={
                "zmin": {"value": 2.0, "min_value": 0.5, "max_value": 8.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "taper": {"value": 1.00, "min_value": 0.50, "max_value": 2.00, "step": 0.02, "digits": 2, "color": MODEL},
            },
            notes={"zz": "lowest seen height", "tt": "top radius over foot radius"},
            theme="light",
        )
    )
    return (bottom,)


@app.cell(hide_code=True)
def _(ObservablePlot, bottom, mo):
    _s = settings()
    _h, _r0 = 100 * _s["tin_height_m"], 100 * _s["tin_radius_m"]
    _z, _k = bottom.values["zmin"], bottom.values["taper"]
    _r1 = _k * _r0
    fill = completion(_h, _r0, _r1, _z)
    _ra = fill["r_a"]
    _truth = [{"x": x, "y": y} for x, y in [(-_r0, 0), (_r0, 0), (_r1, _h), (-_r1, _h), (-_r0, 0)]]
    _seen = [{"x": x, "y": y} for x, y in [(-_ra, _z), (_ra, _z), (_r1, _h), (-_r1, _h), (-_ra, _z)]]
    _rf = max(_ra, _r1)
    if _r1 >= _ra:
        _filled = [(-_r1, 0), (_r1, 0), (_r1, _h), (-_r1, _h), (-_r1, 0)]
    else:
        _filled = [(-_ra, 0), (_ra, 0), (_ra, _z), (_r1, _h), (-_r1, _h), (-_ra, _z), (-_ra, 0)]
    _filled = [{"x": x, "y": y} for x, y in _filled]
    _dots = [{"x": float(s * r), "y": float(zz)} for zz in np.linspace(_z, _h, 8)
             for r in [_r0 + (_r1 - _r0) * zz / _h] for s in (-1, 1)]
    _foot = [{"x": float(x), "y": 0.0} for x in np.linspace(-_rf, _rf, 9)]
    _profile = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["true shape", "hull of seen points", "hull with the copied footprint"],
                     range: ["#888888", "#b45b1b", "#246bce"] },
            x: { domain: [-8, 8], label: "cm" },
            y: { domain: [-1, 14], label: "height above the table, cm" },
            marks: [
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(truth, { x: "x", y: "y", fill: "#888888", fillOpacity: 0.25, stroke: "#888888" }),
                Plot.line(filled, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2 }),
                Plot.line(seen, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2, strokeDasharray: "5,4" }),
                Plot.dot(dots, { x: "x", y: "y", fill: "#147a68", r: 3 }),
                Plot.dot(foot, { x: "x", y: "y", stroke: "#147a68", r: 3 }),
            ],
        })
        """,
        variables={"truth": _truth, "seen": _seen, "filled": _filled, "dots": _dots, "foot": _foot},
        width=330,
        height=330,
    )
    _zs = np.linspace(0.5, 8.0, 76)
    _rows = []
    for _zz in _zs:
        _r = completion(_h, _r0, _r1, float(_zz))
        _rows += [{"z": float(_zz), "v": _r["seen"] / _r["true"], "k": "hull of seen points"},
                  {"z": float(_zz), "v": _r["filled"] / _r["true"], "k": "hull with the copied footprint"}]
    _lo, _hi = _s["volume_band"]
    _ratio = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { domain: ["hull of seen points", "hull with the copied footprint"], range: ["#b45b1b", "#246bce"] },
            x: { domain: [0.5, 8], label: "lowest seen height, cm" },
            y: { domain: [0.3, 2.5], grid: true, label: "hull volume / true volume" },
            marks: [
                Plot.rectY([{ x1: 0.5, x2: 8, y1: lo, y2: hi }], { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#147a68", fillOpacity: 0.12 }),
                Plot.line(rows, { x: "z", y: "v", stroke: "k", strokeWidth: 2 }),
                Plot.ruleX([now], { stroke: "#b45b1b", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"rows": _rows, "lo": _lo, "hi": _hi, "now": _z},
        width=330,
        height=330,
    )
    mo.vstack(
        [
            bottom,
            mo.hstack([_profile, _ratio], justify="start", gap=1),
            mo.md(
                rf"""
                Left: side view of the tin ({_h:.0f} cm high, foot radius {_r0:.1f} cm). Teal dots: seen points; circles: their copies.
                Right: volume ratios against $z_{{\min}}$; the green band is the {_lo:.2f} to {_hi:.2f} band of the test.
                Seen points only: height {fill["h_seen"]:.1f} cm, volume ratio {fill["seen"] / fill["true"]:.3f}.
                With the copy: height {fill["h_filled"]:.1f} cm, volume ratio {fill["filled"] / fill["true"]:.3f}.
                """
            ),
        ],
        gap=0.6,
    )
    return (fill,)


@app.cell(hide_code=True)
def _(bottom, fill, mo):
    _s = settings()
    _lo, _hi = _s["volume_band"]
    _ok_seen = _lo < fill["seen"] / fill["true"] < _hi and abs(fill["h_seen"] - fill["h_filled"]) < 100 * _s["height_tol_m"]
    _ok_fill = _lo < fill["filled"] / fill["true"] < _hi
    mo.md(rf"""
    **Analogy.** A photo of a parked car never shows its underside. You still know that the wheels touch the road.

    **Do.** Predict first, then drag to check:

    1. Keep the taper at 1 and raise $z_{{\min}}$. At which height does the plain hull leave the band?
    2. Set the taper to 1.6, a bowl. Which hull is too large now, and why?
    3. Set the taper to 0.6, a cone. Does the copy still help?

    **Observe.** With the taper {bottom.values["taper"]:.2f} the plain hull {"passes" if _ok_seen else "fails"} the test of volume and height.
    The hull with the copy {"passes" if _ok_fill else "fails"} the volume test, and its height is always exact.
    The copy assumes walls that go straight down. An object wider at the top than at its foot gets extra volume under its rim.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bottom = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_bottom])
    return (check_bottom,)


@app.cell(hide_code=True)
def _(check_bottom, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_bottom.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _m, _s = measured(), settings()
    mo.md(rf"""
    ## 3. The support prism: area times height

    A table is a support: its top matches a plane of the metric stage (lines 141 to 143).
    The match tolerance is {100 * _s["plane_band_m"]:.0f} cm.
    The cameras see its top, rarely its legs. The plugin does not try to rebuild the legs.
    It takes the 2D hull of the top points near the plane (lines 144 to 150).
    Then it extrudes that footprint from the floor up to the plane height.
    The volume is the footprint area times the height (T3). The prism is solid down to the floor.
    So the robot base must stay outside its edge (`robots/tidybot.py`, lines 211 to 215).
    One stray top point can stretch the footprint, because a hull holds every point it gets (section 1).
    The robust filter drops points far from the median first (lines 106 to 109). How far must a point be?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    prism = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"V = A_{\text{foot}} \cdot \note{hh}{\tangle{h}}\ \text{m},\quad "
                r"\text{stray point } \note{dd}{\tangle{d}}\ \text{m out}"
            ),
            parameters={
                "h": {"value": 0.75, "min_value": 0.30, "max_value": 1.20, "step": 0.01, "digits": 2, "color": DATA},
                "d": {"value": 0.00, "min_value": 0.00, "max_value": 3.00, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={"hh": "height of the fitted top plane", "dd": "past the short edge"},
            theme="light",
        )
    )
    return (prism,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, prism):
    _m = measured()
    _ex, _ey = _m["table_extent_m"][0], _m["table_extent_m"][1]
    sup = support_prism(_ex, _ey, prism.values["h"], prism.values["d"])
    _P = sup["points"]
    _pts = [{"x": float(a), "y": float(b)} for a, b in _P[:, :2]]
    _hull = [{"x": float(a), "y": float(b)} for a, b in np.vstack([sup["hull"], sup["hull"][:1]])]
    _clean = [{"x": float(a), "y": float(b)} for a, b in np.vstack([sup["clean"], sup["clean"][:1]])]
    _xs = np.append(_P[:, 0], sup["stray"][0])
    _med = float(np.median(_xs))
    _bound = _med + 4.0 * float(np.median(np.abs(_xs - _med))) * settings()["mad_scale"]
    _top = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-0.9, 3.0], label: "x, m" },
            y: { domain: [-0.9, 0.9], label: "y, m" },
            marks: [
                Plot.ruleX([bound], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
                Plot.text([{ x: bound, y: 0.8, t: "robust bound" }], { x: "x", y: "y", text: "t", textAnchor: "end", dx: -4, fill: "#6f5cbd" }),
                Plot.dot(pts, { x: "x", y: "y", fill: "#888888", r: 1.5 }),
                Plot.line(clean, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,3" }),
                Plot.line(hull, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot([stray], { x: "x", y: "y", fill: kept ? "#b45b1b" : "white", stroke: "#b45b1b", r: 5 }),
            ],
        })
        """,
        variables={"pts": _pts, "hull": _hull, "clean": _clean, "bound": _bound, "kept": sup["stray_kept"],
                   "stray": {"x": float(sup["stray"][0]), "y": float(sup["stray"][1])}},
        width=640,
        height=320,
    )
    mo.vstack(
        [
            prism,
            _top,
            mo.md(
                rf"""
                Top view: {len(_P)} seeded points on a {_ex:.3f} m by {_ey:.3f} m top.
                That is the box of the kept kitchen table points.
                Blue: the footprint hull, {sup["area"]:.3f} m². Dashed gray: the hull without the stray point, {sup["clean_area"]:.3f} m².
                The robust filter {"keeps" if sup["stray_kept"] else "drops"} the stray point (filled: kept). Prism volume: {sup["volume"]:.3f} m³.
                """
            ),
        ],
        gap=0.6,
    )
    return (sup,)


@app.cell(hide_code=True)
def _(mo, sup):
    _m = measured()
    _area = _m["table_volume_m3"] / _m["support_height_m"]
    _box = _m["table_extent_m"][0] * _m["table_extent_m"][1]
    mo.md(rf"""
    **Analogy.** A cake tin seen from above. Trace its outline on paper, and the outline times the depth gives its volume.

    **Do.** Predict first, then drag to check:

    1. Drag the stray point to 1 m. How much area does the footprint gain?
    2. Drag it past the purple line. What happens to the footprint?
    3. Raise the height by 10 %. By how much does the volume grow?

    **Observe.** Now the stray point adds {100 * (sup["area"] / sup["clean_area"] - 1):.1f} % of footprint area.
    The robust bound sits near 2 m here: closer stray points stay in the hull.
    In the kitchen the metric stage found no plane 0.4 m below the table (`metric_mono.py`, lines 151 to 156).
    So it put the floor {_m["support_height_m"]} m below the top: the table-height prior.
    The table prism holds {_m["table_volume_m3"]} m³, so its footprint is {_area:.3f} m².
    The box around its kept points is {_m["table_extent_m"][0]} m by {_m["table_extent_m"][1]} m, {_box:.3f} m².
    The footprint fills {100 * _area / _box:.0f} % of that box: the top is not a full rectangle in the scan.
    The curation stage then calls the table a Support and the {_m["bulldozer_volume_m3"]:.4f} m³ bulldozer Movable (line 252).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_prism = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_prism])
    return (check_prism,)


@app.cell(hide_code=True)
def _(check_prism, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_prism.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the extra area of a U": mo.md(r"""
            Why is the hull a rectangle? The four outer corners lie on the U. Their rectangle is convex (T1) and holds the U.
            No smaller convex set holds the four corners, so it is the hull.
            The U is the rectangle minus the notch: $A = WH - wc$. The hull adds $wc$, a share $wc/(WH - wc)$.
            Why three parts? Two points on the two wall tops have their segment across the notch. A convex part cannot hold both.
            The tests `test_u_channel_areas` (Qhull and shoelace) check the areas.
            """),
            "Derivation: the hulls of a round object": mo.md(r"""
            Why frustums? A round object with straight sides is a frustum: radius $r_0$ at the foot, $r_1$ at the top.
            Its volume is $\pi h (r_0^2 + r_0 r_1 + r_1^2)/3$. The lowest seen ring has radius $r_a = r_0 + (r_1 - r_0)\,z_{\min}/h$.
            The plain hull is the frustum from $z_{\min}$ to $h$. Why a cylinder after the copy, when $r_1 \ge r_a$?
            The copies form a disk of radius $r_1$ on the table. The top is a disk of radius $r_1$ too: their hull is a cylinder.
            When $r_1 < r_a$, a short cylinder of radius $r_a$ up to $z_{\min}$ joins the seen frustum.
            The test `test_completion_matches_qhull` checks all three volumes against Qhull on sampled rings.
            """),
            "Derivation: the prism and the robust bound": mo.md(r"""
            Why area times height? A prism stacks equal copies of its base (T3). Qhull of the extruded corners gives the same volume.
            Why a bound near 2 m? The filter keeps a point when $\lvert x - \text{median}\rvert < 4 \cdot 1.4826\,\text{MAD}$.
            Spread points evenly over a top of length $L$. Their MAD is $L/4$, so the bound lies $1.48\,L$ from the centre.
            The test `test_prism_volume_and_robust_bound` checks both.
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

            **Teach back.** A tea tin, a mug and a table come out of a scan. For each one, say which collision shape the
            stage builds, and what the shape gets wrong. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The tin gets one convex hull with its footprint copied to the table. A cylinder is convex, so the hull fits.
            The mug gets one hull too: it fills the cavity and the handle hole. Convex parts from CoACD would follow them.
            The table gets a prism from the floor to its top plane: the space between the legs becomes solid.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 3.
            For the hull algorithm and the CoACD cut test, read notebook 41.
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
