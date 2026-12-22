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


@app.function
def code_constants():
    """Constants of the robot stage, as the code sets them.

    robots/tidybot.py lines 38, 39 and 45: base radius, clearance, goal radius.
    plugins/robot_tidybot.py line 39: half angle of the reach sector; lines 147 to 148: the inner edge of the
    ring keeps 0.06 m more than the base edge, the outer edge gives up 0.02 m.
    robots/tidybot.py lines 676 and 682: 2 cm margin to the table edge, 5 cm free beside the target.
    """
    return {"base_radius_m": 0.284, "clearance_m": 0.03, "goal_radius_m": 0.07, "sector_deg": 40.0,
            "ring_inner_extra_m": 0.06, "ring_outer_trim_m": 0.02, "edge_margin_m": 0.02,
            "finger_gap_m": 0.05, "other_gap_m": 0.02, "tries": 500}


@app.function
def measured():
    """Numbers of the synthetic tabletop scene (real2sim2real/fixtures/tabletop.py and its results).

    table_half_m, table_top_m: fixtures/tabletop.py line 28 (TABLE). target_half_m: the tea tin, radius 0.035 m
    (fixtures/tabletop.py line 23), so its square footprint has half sizes 0.035 m.
    reach_band_m, goal_center_m: results/tidybot_expert_synthetic.json, keys reach_band_m and goal_region.center.
    heldout_*: the same file, key heldout_seeds_1000_1199 (episodes, successes,
    episodes_with_distractor_moved_1cm).
    """
    return {"table_half_m": (0.45, 0.35), "table_top_m": 0.74, "target_half_m": (0.035, 0.035),
            "reach_band_m": (0.37399999999999994, 0.8050000000000005),
            "goal_center_m": (0.3442931134383527, -0.25368744515439723),
            "heldout_episodes": 200, "heldout_successes": 200, "heldout_distractor_moved_1cm": 0}


@app.function
def convex_hull_2d(points):
    """Monotone chain (A. M. Andrew, 1979), as robots/tidybot.py lines 101 to 119. Vertices counter-clockwise."""
    p = np.unique(np.round(np.asarray(points, dtype=float), 6), axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (q[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(q)
        return h

    lower, upper = half(p), half(p[::-1])
    return np.array(lower[:-1] + upper[:-1])


@app.function
def box_at(points, theta):
    """The box with its first side at angle theta (rad) that holds all points: (centre, axes rows, half sizes)."""
    u = np.array([math.cos(theta), math.sin(theta)])
    axes = np.array([u, [-u[1], u[0]]])
    loc = np.asarray(points, dtype=float) @ axes.T
    lo, hi = loc.min(0), loc.max(0)
    return ((lo + hi) / 2) @ axes, axes, (hi - lo) / 2


@app.function
def box_area(points, theta):
    """Area of the box of box_at()."""
    _, _, h = box_at(points, theta)
    return float(4.0 * h[0] * h[1])


@app.function
def min_area_rect(points):
    """Smallest box: try the angle of each hull edge (robots/tidybot.py lines 122 to 138).

    Returns centre, axes (rows), half sizes, the best edge angle (rad) and all edge angles (rad, modulo 90 deg).
    """
    hull = convex_hull_2d(points)
    best, angles = None, []
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        if np.linalg.norm(e) < 1e-9:
            continue
        th = math.atan2(e[1], e[0]) % (math.pi / 2)
        angles.append(th)
        area = box_area(hull, th)
        if best is None or area < best[0]:
            best = (area, th)
    c, axes, h = box_at(hull, best[1])
    return c, axes, h, best[1], np.array(sorted(angles))


@app.function
def table_points(yaw_deg, noise_m, seed=0, n=300):
    """Seeded scan points on the table top (half sizes of measured()), turned by yaw_deg, with scan noise.

    The points fill the top and its border: a scan sees the whole top surface.
    """
    rng = np.random.default_rng(seed)
    hx, hy = measured()["table_half_m"]
    inner = rng.uniform([-hx, -hy], [hx, hy], size=(n, 2))
    t = rng.uniform(-1.0, 1.0, size=n // 2)
    side = rng.integers(0, 4, size=n // 2)
    border = np.where(side[:, None] == 0, np.c_[t * hx, np.full_like(t, hy)],
                      np.where(side[:, None] == 1, np.c_[t * hx, np.full_like(t, -hy)],
                               np.where(side[:, None] == 2, np.c_[np.full_like(t, hx), t * hy],
                                        np.c_[np.full_like(t, -hx), t * hy])))
    pts = np.vstack([inner, border]) + rng.normal(0.0, noise_m, size=(n + n // 2, 2))
    a = math.radians(yaw_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return pts @ rot.T


@app.function
def place_base(half, target_xy, clearance_m):
    """Base centre and heading for a table at the origin with axes x, y (robots/tidybot.py lines 215 to 226).

    The base stands at the middle of the long side nearest the target, base radius plus clearance outside
    the edge, and faces the table.
    """
    k = int(np.argmin(half))
    s = 1.0 if target_xy[k] >= 0 else -1.0
    n = np.zeros(2)
    n[k] = s
    xy = n * (half[k] + code_constants()["base_radius_m"] + clearance_m)
    return xy, math.atan2(-n[1], -n[0])


@app.function
def ring_inner_edge(clearance_m):
    """Inner edge of the reach ring: base edge plus 0.06 m (plugins/robot_tidybot.py lines 147 to 148)."""
    c = code_constants()
    return c["base_radius_m"] + clearance_m + c["ring_inner_extra_m"]


@app.function
def in_ring(base_xy, heading, point, r_lo, r_hi, sector_deg):
    """Distance and angle of a point seen from the arm axis, and whether it lies in the ring sector."""
    v = np.asarray(point, float) - np.asarray(base_xy, float)
    r = float(np.linalg.norm(v))
    ang = math.degrees((math.atan2(v[1], v[0]) - heading + math.pi) % (2 * math.pi) - math.pi)
    return r, ang, bool(r_lo <= r <= r_hi and abs(ang) <= sector_deg)


@app.function
def sample_layout(seed, n_others, other_radius, finger_gap, tries=500):
    """Rejection sampling of one layout, as robots/tidybot.py lines 662 to 696, on the synthetic table.

    The base stands at the middle of the near long side; the target lands in the reach ring and sector, the
    other objects anywhere on the top. Returns placed (x, y, radius, name), rejected draws and draws per object.
    """
    rng = np.random.default_rng(seed)
    c, m = code_constants(), measured()
    half = np.array(m["table_half_m"])
    base, heading = place_base(half, (0.0, -1.0), c["clearance_m"])
    r_lo, r_hi = m["reach_band_m"]
    goal, goal_r = np.array(m["goal_center_m"]), c["goal_radius_m"]
    rt = float(np.linalg.norm(m["target_half_m"]))
    placed, rejected, draws = [], [], []
    for k in range(tries):
        r, a = rng.uniform(r_lo, r_hi), heading + math.radians(rng.uniform(-c["sector_deg"], c["sector_deg"]))
        xy = base + r * np.array([math.cos(a), math.sin(a)])
        inside = bool(np.all(np.abs(xy) <= half - rt - c["edge_margin_m"]))
        if inside and np.linalg.norm(xy - goal) > goal_r + rt + 0.06:
            placed.append((xy[0], xy[1], rt, finger_gap, "target"))
            draws.append(k + 1)
            break
        rejected.append(xy)
    else:
        return placed, rejected, draws
    for i in range(n_others):
        lo, hi = -half + other_radius + c["edge_margin_m"], half - other_radius - c["edge_margin_m"]
        for k in range(tries):
            xy = rng.uniform(lo, hi)
            far = np.linalg.norm(xy - goal) >= goal_r + other_radius + 0.02
            if far and all(np.hypot(xy[0] - px, xy[1] - py) > other_radius + pr + pg for px, py, pr, pg, _ in placed):
                placed.append((xy[0], xy[1], other_radius, c["other_gap_m"], f"object {i + 1}"))
                draws.append(k + 1)
                break
            rejected.append(xy)
        else:
            break
    return placed, rejected, draws


@app.function
def acceptance(placed, other_radius, draws=4000, seed=1):
    """Share of uniform draws that would fit one more object next to `placed` (Monte Carlo, seeded)."""
    rng = np.random.default_rng(seed)
    c, m = code_constants(), measured()
    half = np.array(m["table_half_m"])
    xy = rng.uniform(-half + other_radius + c["edge_margin_m"], half - other_radius - c["edge_margin_m"],
                     size=(draws, 2))
    ok = np.linalg.norm(xy - np.array(m["goal_center_m"]), axis=1) >= c["goal_radius_m"] + other_radius + 0.02
    for px, py, pr, pg, _ in placed:
        ok &= np.hypot(xy[:, 0] - px, xy[:, 1] - py) > other_radius + pr + pg
    return float(ok.mean())


@app.function
def circle(cx, cy, r, tag, n=48):
    """Points of a circle for a line plot."""
    t = np.linspace(0.0, 2.0 * math.pi, n)
    return [{"x": float(cx + r * math.cos(a)), "y": float(cy + r * math.sin(a)), "id": tag} for a in t]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does the robot stage find the smallest rectangle around the table top?",
         "It builds the convex hull of the top points, tries the angle of each hull edge and keeps the box "
         "with the smallest area."),
        ("Why is it enough to try the hull edges?",
         "The smallest box around a convex polygon has one side on a polygon edge (Freeman and Shapira, 1975)."),
        ("Where does the TidyBot base park?",
         "At the middle of the long side nearest the target, base radius 0.284 m plus 0.03 m outside the edge, "
         "facing the table."),
        ("What is the reach ring, and where does its inner edge come from?",
         "The band of distances from the arm axis where the grasp, the pre-grasp and the lift all solve. Its inner "
         "edge is the base edge plus 0.06 m: 0.284 + 0.03 + 0.06 = 0.374 m."),
        ("How does reset() find a layout without overlaps?",
         "Rejection sampling: draw a place at random, keep it if it fits, else draw again, up to 500 tries."),
        ("A draw fits with probability p. How many draws does it take on average?",
         "1/p. If the first draw fails, you are back at the start one draw later: E = 1 + (1 - p) E."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Smallest box touches a hull edge",
         "The smallest rectangle around a convex polygon has one side on a polygon edge (Freeman and Shapira, 1975)."),
        ("T2", "Inside a box: two tests",
         "A point p lies in a box with centre c, unit axes u and v and half sizes a and b exactly when "
         "the absolute values of (p - c) . u and (p - c) . v are at most a and b."),
        ("T3", "Discs overlap when centres are close",
         "Two discs overlap exactly when the distance between their centres is less than the sum of their radii."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("R", "Table as its smallest box", ["T1"]),
        ("B", "Base beside the long side", ["R", "T2"]),
        ("G", "Reach ring around the arm", ["B"]),
        ("L", "Random layout by rejection", ["G", "T3"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A table has half sizes 0.45 m and 0.35 m. A point has table coordinates (0.30, -0.40). "
         "Is it on the top?",
         "No, it is 0.05 m past the long edge",
         ["Yes, both numbers are below 0.45", "Yes, it is 0.5 m from the centre", "No, it is past the short edge"],
         "Each coordinate gets its own test: |0.30| <= 0.45 holds, but |-0.40| <= 0.35 fails. "
         "The tempting answer uses one limit for both axes. "
         "If coordinates in a turned frame are new, read [Rotations and transforms](../foundations/02_rotations_transforms.py)."),
        ("footing", "Two coins of radius 1 cm lie with their centres 1.5 cm apart. Do they overlap?",
         "Yes, by 0.5 cm", ["No, they only touch", "No, there is 0.5 cm between them"],
         "They overlap because 1.5 cm is less than 1 + 1 = 2 cm. The trap compares the distance with one radius. "
         "If random places and their chances are new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py)."),
        ("footing", "A spinner lands on green with chance 1/4. On average, how many spins until the first green?",
         "4", ["1/4", "2", "3"],
         "The mean wait of a chance p is 1/p, here 4. The answer 1/4 confuses the chance with the wait. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py)."),
        (1, "You turn all scan points by 30 degrees. What does the smallest-box search return?",
         "The same box, turned by 30 degrees",
         ["A larger box at 0 degrees", "The same box at 0 degrees", "A smaller box, turned by 30 degrees"],
         "The search tries the hull edges, and the hull turns with the points. So the box turns with them and "
         "keeps its size. The tempting answer thinks the search only knows the x and y axes."),
        (1, "At what angle does the smallest box lie?",
         "At the angle of one hull edge",
         ["Always at 0 degrees", "At the angle of the longest diagonal", "Always at 45 degrees"],
         "T1: one side of the smallest box lies on a hull edge. That is why the code tries only those angles."),
        (2, "The target moves from y = +0.2 m to y = -0.2 m on the synthetic table. Where does the base go?",
         "To the other long side", ["It stays where it is", "To the nearer short side", "To a corner"],
         "The base parks on the long side on the target's half of the table. Crossing y = 0 switches the side."),
        (2, "Half size 0.35 m, base radius 0.284 m, clearance 0.03 m. How far is the base centre from the table centre?",
         "0.664 m", ["0.634 m", "0.314 m", "0.35 m"],
         "0.35 + 0.284 + 0.03 = 0.664 m. The answer 0.634 m forgets the clearance; 0.314 m forgets the table."),
        (3, "One draw fits with chance 0.2. How many draws does the sampler need on average?",
         "5", ["0.2", "2", "20"],
         "The mean wait is 1/p = 1/0.2 = 5 draws. The answer 0.2 confuses the chance with the wait."),
        (3, "You add more objects to the table. What happens to the chance that the next draw fits?",
         "It falls", ["It stays the same", "It rises"],
         "Each placed object blocks a disc of free space, so less of the top is left for the next one."),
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
    """The tile flow picture of this notebook (tools/flow_figure.py style)."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1210 388" width="100%" style="max-width:1210px;height:auto" role="img" aria-labelledby="r2s50-stand-title r2s50-stand-desc">
<title id="r2s50-stand-title">Where the robot stands</title>
<desc id="r2s50-stand-desc">The scanned table top becomes its smallest rectangle. The base parks beside the long side. The arm reaches a ring of distances. Each seed then draws a new layout inside the ring.</desc>
<defs><marker id="r2s50-stand-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect width="100%" height="100%" fill="#ffffff"/>
<rect x="265.0" y="24" width="680.0" height="340.0" rx="16" fill="none" stroke="#1b1b1b" stroke-width="2.5" stroke-dasharray="9 7"/>
<text x="605.0" y="116.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="27" font-weight="700" fill="#1b1b1b" text-anchor="middle">Robot stage, once</text>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s50-stand-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s50-stand-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s50-stand-head)"/>
<line x1="905.0" y1="210.0" x2="1031.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s50-stand-head)"/>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="3.5"><ellipse cx="36" cy="40" rx="24" ry="12" transform="rotate(-30 36 40)" fill="#fff" fill-opacity="0.35"/><ellipse cx="62" cy="36" rx="20" ry="10" transform="rotate(25 62 36)" fill="#fff" fill-opacity="0.5"/><ellipse cx="50" cy="62" rx="28" ry="13" transform="rotate(10 50 62)" fill="#fff" fill-opacity="0.3"/><ellipse cx="30" cy="70" rx="14" ry="8" transform="rotate(50 30 70)" fill="#fff" fill-opacity="0.6"/><ellipse cx="72" cy="66" rx="15" ry="9" transform="rotate(-40 72 66)" fill="#fff" fill-opacity="0.45"/></g></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Table top</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">scanned points</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M30 84 V14 M22 24 L30 12 L38 24"/><path d="M14 84 H90 M80 76 L92 84 L80 92"/><path d="M46 84 V76 M62 84 V76 M78 84 V78" stroke-width="3.5"/><path d="M30 84 L72 42 M60 40 L74 40 L74 54" stroke-width="4"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Rectangle</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">smallest box</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M60 50 V36 L40 20 L58 10 M66 6 L58 10 L64 18"/><rect x="10" y="50" width="80" height="26" rx="6"/><circle cx="28" cy="82" r="8" fill="#f2b200"/><circle cx="72" cy="82" r="8" fill="#f2b200"/></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Park base</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">beside long side</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><circle cx="50" cy="50" r="38"/><circle cx="50" cy="50" r="24"/><circle cx="50" cy="50" r="9" fill="#fff"/><path d="M50 50 L88 12 M76 12 H88 V24" stroke-width="5"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Reach ring</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">where IK solves</text>
<rect x="1035.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1051.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><rect x="14" y="14" width="72" height="72" rx="12"/><circle cx="32" cy="32" r="6" fill="#fff" stroke="none"/><circle cx="68" cy="32" r="6" fill="#fff" stroke="none"/><circle cx="50" cy="50" r="6" fill="#fff" stroke="none"/><circle cx="32" cy="68" r="6" fill="#fff" stroke="none"/><circle cx="68" cy="68" r="6" fill="#fff" stroke="none"/></g></g>
<text x="1085" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Layout</text>
<text x="1085" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">new for each seed</text>
</svg>
"""
# flow figure: end


@app.function
def test_hull_matches_scipy():
    from scipy.spatial import ConvexHull
    pts = table_points(23.0, 0.01, seed=5)
    ours = {tuple(np.round(p, 6)) for p in convex_hull_2d(pts)}
    ref = {tuple(np.round(p, 6)) for p in pts[ConvexHull(pts).vertices]}
    assert ours == ref


@app.function
def test_edge_search_beats_a_fine_angle_scan():
    # The edge search must find an area no larger than the best of 9,000 angles, and the scan cannot beat it.
    for seed, yaw, noise in [(0, 0.0, 0.0), (1, 17.0, 0.005), (2, 63.0, 0.015), (3, 40.0, 0.02)]:
        pts = table_points(yaw, noise, seed=seed)
        _, _, h, _, _ = min_area_rect(pts)
        edge = 4.0 * h[0] * h[1]
        scan = min(box_area(pts, t) for t in np.linspace(0.0, math.pi / 2, 9000, endpoint=False))
        assert edge <= scan + 1e-5 and scan - edge < 2e-3 * edge


@app.function
def test_turned_table_is_found_exactly():
    hx, hy = measured()["table_half_m"]
    for yaw in (0.0, 12.0, 47.0, 81.0):
        c, axes, h, th, _ = min_area_rect(table_points(yaw, 0.0, seed=4))
        # The hull rounds points to 1e-6 m (as the code does), so sizes and angles agree to about 1e-5.
        assert np.allclose(sorted(h), sorted((hx, hy)), atol=1e-5) and np.allclose(c, 0.0, atol=1e-5)
        assert abs((th - math.radians(yaw)) % (math.pi / 2)) < 1e-5 or \
            abs((th - math.radians(yaw)) % (math.pi / 2) - math.pi / 2) < 1e-5


@app.function
def test_base_never_overlaps_the_table():
    # The base disc stays out of the table box for targets all over the top.
    half = np.array(measured()["table_half_m"])
    radius = code_constants()["base_radius_m"]
    for tx in np.linspace(-0.45, 0.45, 7):
        for ty in np.linspace(-0.35, 0.35, 7):
            xy, yaw = place_base(half, (tx, ty), 0.03)
            gap = np.maximum(np.abs(xy) - half, 0.0)
            assert np.linalg.norm(gap) >= radius
            assert abs(math.cos(yaw) * -xy[0] + math.sin(yaw) * -xy[1] - np.linalg.norm(xy)) < 1e-12


@app.function
def test_inner_ring_edge_matches_the_results_file():
    assert abs(ring_inner_edge(code_constants()["clearance_m"]) - measured()["reach_band_m"][0]) < 1e-12


@app.function
def test_acceptance_matches_the_area_rule():
    # One placed disc in the middle of the free area: p = 1 - (blocked disc area + goal disc area) / sampled area.
    # 4,000 draws give a standard error of about 0.007; a tolerance of 0.04 fails a correct sampler with p < 1e-8.
    # The goal disc reaches past the sampled box, so its blocked part is measured on a fine grid.
    c, m = code_constants(), measured()
    r, rp, gap = 0.04, 0.05, 0.02
    half = np.array(m["table_half_m"])
    lim = half - r - c["edge_margin_m"]
    gx, gy = np.meshgrid(np.linspace(-lim[0], lim[0], 1601), np.linspace(-lim[1], lim[1], 1201))
    goal = np.array(m["goal_center_m"])
    goal_part = float(np.mean(np.hypot(gx - goal[0], gy - goal[1]) < c["goal_radius_m"] + r + 0.02))
    disc_part = math.pi * (r + rp + gap) ** 2 / float(4.0 * lim[0] * lim[1])
    p = acceptance([(0.0, 0.0, rp, gap, "x")], r, draws=4000, seed=9)
    assert abs(p - (1.0 - goal_part - disc_part)) < 0.04


@app.function
def test_mean_wait_is_one_over_p():
    # 200,000 geometric draws: the mean has a standard error near 0.009 for p = 0.2; tolerance 0.06 (p < 1e-10).
    rng = np.random.default_rng(3)
    assert abs(rng.geometric(0.2, 200_000).mean() - 5.0) < 0.06


@app.function
def test_every_seed_finds_a_layout():
    for seed in range(30):
        placed, _, draws = sample_layout(seed, 3, 0.05, code_constants()["finger_gap_m"])
        assert len(placed) == 4 and len(draws) == 4
        for i, (x1, y1, r1, g1, _) in enumerate(placed):
            for x2, y2, r2, _, _ in placed[i + 1:]:
                assert math.hypot(x1 - x2, y1 - y2) > r1 + r2


@app.function
def test_quiz_answers():
    half = np.array(measured()["table_half_m"])
    loc = np.array([0.30, -0.40])
    assert abs(loc[0]) <= half[0] and abs(abs(loc[1]) - half[1] - 0.05) < 1e-12
    assert abs(1.5 - (1.0 + 1.0) + 0.5) < 1e-12
    assert abs(1.0 / 0.25 - 4.0) < 1e-12
    xy, _ = place_base(half, (0.0, 0.2), 0.03)
    xy2, _ = place_base(half, (0.0, -0.2), 0.03)
    assert xy[1] > 0 > xy2[1] and abs(np.linalg.norm(xy) - 0.664) < 1e-12
    assert abs(1.0 / 0.2 - 5.0) < 1e-12
    pts = table_points(0.0, 0.0, seed=4)
    a0 = 4.0 * np.prod(min_area_rect(pts)[2])
    a30 = 4.0 * np.prod(min_area_rect(table_points(30.0, 0.0, seed=4))[2])
    assert abs(a0 - a30) < 1e-5  # the hull rounds points to 1e-6 m
    few, _, _ = sample_layout(0, 1, 0.05, 0.05)
    many, _, _ = sample_layout(0, 5, 0.05, 0.05)
    assert acceptance(many, 0.05) < acceptance(few, 0.05)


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
    assert flows.svg("50_where_the_robot_stands") == flow_svg()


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
    mo.vstack(
        [
            mo.md(r"""
            # Where the robot stands: the table box, the reach ring and a random layout

            **Analogy.** You push a shopping cart to a shelf. You park beside the shelf, not under it.
            You park near the thing you want. From there your arm reaches only so far.

            A scan gives the robot a cloud of points on a table top. Before any grasp, the robot stage must decide
            three things. Where does the base stand? How far can the arm reach? Where do the objects lie in each episode?
            This notebook builds each answer from one fact.
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. Orange is where the work starts. The yellow tiles run once for a scene.
            The green tile changes with every episode.

            | Where this idea lives in the repository | File |
            |---|---|
            | Box, base, layout, reset | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py) |
            | Reach ring, goal, the robot stage | [`real2sim2real/plugins/robot_tidybot.py`](../../real2sim2real/plugins/robot_tidybot.py) |
            | The same ideas for the G1 humanoid | [`real2sim2real/robots/g1.py`](../../real2sim2real/robots/g1.py) |
            | Measured reach ring and goal | [`real2sim2real/results/tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [Convex hull and decomposition](41_convex_hull_decomposition.py) | how the hull of the points is built |
            | [Moving the hand to a point](52_hand_to_point_ik.py) | the inverse kinematics that decides the reach |
            | [The scripted teacher](55_scripted_expert.py) | what the robot does once it stands |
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
    mo.md(r"""
    ## 1. The table top as its smallest box

    The scanned table arrives as a mesh with many corner points.
    The robot needs a clean table: a centre, two directions, two sizes.
    So we draw a box around the points. But which box? A box can lie at any angle.
    We want the tightest one: the box with the smallest area.
    First a new word. The **convex hull** is the shape a rubber band makes around nails in a board.
    T1 says the smallest box has one side on a hull edge. So we only try those angles.

    **Analogy.** Lay a toy on paper and draw the tightest box around it. Turn the box and draw again.
    The smallest box always has one side flat against a flat side of the toy.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, box_widget, mo):
    _v = box_widget.values
    _pts = table_points(_v["psi"], _v["sigma"], seed=0)
    _hull = convex_hull_2d(_pts)
    best_c, best_axes, best_half, best_theta, edge_angles = min_area_rect(_pts)

    def _corners(c, axes, h, tag):
        _sx = [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]
        return [{"x": float(p[0]), "y": float(p[1]), "id": tag}
                for p in (c + a * h[0] * axes[0] + b * h[1] * axes[1] for a, b in _sx)]

    trial_c, trial_axes, trial_half = box_at(_pts, math.radians(_v["theta"]))
    _lines = (_corners(trial_c, trial_axes, trial_half, "your box")
              + [{"x": float(p[0]), "y": float(p[1]), "id": "hull"} for p in np.vstack([_hull, _hull[:1]])])
    _best_lines = _corners(best_c, best_axes, best_half, "smallest box")
    top_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-0.8, 0.8], label: "x (m)" },
            y: { domain: [-0.8, 0.8], label: "y (m)" },
            color: { legend: true, domain: ["hull", "your box", "smallest box"], range: ["#444444", "#246bce", "#222222"] },
            marks: [
                Plot.dot(pts, { x: "x", y: "y", r: 1.2, fill: "#999999" }),
                Plot.line(lines, { x: "x", y: "y", z: "id", stroke: "id", strokeWidth: 2 }),
                Plot.line(best, { x: "x", y: "y", stroke: "id", strokeWidth: 2, strokeDasharray: "5,4" }),
            ],
        })
        """,
        variables={"pts": [{"x": float(p[0]), "y": float(p[1])} for p in _pts], "lines": _lines,
                   "best": _best_lines},
        width=340,
        height=340,
    )
    _th = np.linspace(0.0, 90.0, 181)
    _curve = [{"t": float(t), "a": box_area(_pts, math.radians(t))} for t in _th]
    _dots = [{"t": math.degrees(a), "a": box_area(_pts, a)} for a in edge_angles]
    area_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 90], label: "angle of the box (degrees)" },
            y: { grid: true, label: "box area (m²)" },
            marks: [
                Plot.line(curve, { x: "t", y: "a", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.dot(dots, { x: "t", y: "a", fill: "#6f5cbd", r: 3 }),
                Plot.ruleX([now], { stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"curve": _curve, "dots": _dots, "now": float(_v["theta"] % 90.0)},
        width=320,
        height=300,
    )
    mo.vstack(
        [
            mo.hstack([top_plot, area_plot], justify="start", gap=1),
            mo.md("Left: scan points (gray), their hull, your box (blue) and the smallest box (dashed). "
                  "Right: the area of the box for every angle. Purple dots mark the angles of the hull edges."),
        ]
    )
    return best_half, best_theta, edge_angles


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, as the code runs it:

    1. Keep the mesh points within 1 cm of the highest point: the top.
    2. Build the convex hull of their x and y.
    3. For each hull edge, turn the box so that one side lies on that edge.
    4. Measure the box: the smallest and largest value along each side.
    5. Keep the box with the smallest area.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    box_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"A(\theta) &= \text{width} \cdot \text{length},\quad \theta = \note{th}{\tangle{theta}}^\circ \\"
                r"\text{scan:}\ \psi &= \note{ps}{\tangle{psi}}^\circ,\ \ \sigma = \note{sg}{\tangle{sigma}}\,\text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "theta": {"value": 30.0, "min_value": 0, "max_value": 89, "step": 1, "digits": 0, "color": STATE},
                "psi": {"value": 20.0, "min_value": 0, "max_value": 89, "step": 1, "digits": 0, "color": STATE},
                "sigma": {"value": 0.005, "min_value": 0.0, "max_value": 0.03, "step": 0.001, "digits": 3,
                          "color": UNCERTAINTY},
            },
            notes={"th": "turn of your box", "ps": "turn of the table", "sg": "scan noise"},
            theme="light",
        )
    )
    return (box_widget,)


@app.cell(hide_code=True)
def _(best_half, best_theta, box_widget, edge_angles, mo):
    _v = box_widget.values
    _pts = table_points(_v["psi"], _v["sigma"], seed=0)
    _hx, _hy = measured()["table_half_m"]
    _area_now = box_area(_pts, math.radians(_v["theta"]))
    _best = 4.0 * float(best_half[0] * best_half[1])
    mo.vstack(
        [
            box_widget,
            mo.md(
                rf"""
                Your box: {_area_now:.4f} m². The smallest box: {_best:.4f} m² at {math.degrees(best_theta):.1f}°,
                one of {len(edge_angles)} hull-edge angles. Its half sizes are
                {max(best_half):.3f} m and {min(best_half):.3f} m. The true table has {_hx:.2f} m and {_hy:.2f} m.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _top = measured()["table_top_m"]
    mo.md(rf"""
    Our code does exactly this. `table_top` keeps the top points
    ([`robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), lines 184 to 188).
    `min_area_rect` tries each hull edge (lines 122 to 138).
    On the synthetic scene the top lies at {_top:.2f} m.
    A test checks that the stage finds it to 1 mm
    ([`tests/test_tidybot.py`](../../real2sim2real/tests/test_tidybot.py), line 68).

    **Do.** Predict first, then drag to check:

    1. Drag the angle of your box until its area is smallest. Is that angle a purple dot?
    2. Turn the table with $\psi$. Does the smallest area change?
    3. Raise the scan noise $\sigma$. Do the half sizes grow or shrink?
    """)
    return


@app.cell(hide_code=True)
def _(best_half, box_widget, mo):
    _v = box_widget.values
    _hx, _hy = measured()["table_half_m"]
    mo.md(rf"""
    **Observe.** The lowest point of the curve sits on a purple dot.
    With noise {_v["sigma"]:.3f} m the box grows by {max(best_half) - _hx:+.3f} m and {min(best_half) - _hy:+.3f} m
    in half size. Stray points push the box out.

    **Gap check.** One stray point far off the table can grow the box a lot.
    In our chain the table is its own body, built from the points inside its segmentation mask.
    So the robot stage sees only the table's own points.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_box = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_box])
    return (check_box,)


@app.cell(hide_code=True)
def _(check_box, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_box.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Where the base parks, and the ring the arm reaches

    Now the table is a box. Where should the round base stand?
    Never under the top: a scanned table reaches down to the floor as one solid shape.
    Close to the target, so that the arm reaches it.
    From a long side the table is shallow, so the arm has less to cover.
    So the base parks beside a **long side**, at its middle, on the target's half of the table.
    T2 tells us which half: the sign of the target's coordinate across the long sides.
    From there the arm reaches a **ring**: a band of distances around the arm axis.
    The ring is cut to a slice of 40° to each side.

    **Analogy.** Stand at a kitchen counter with your arm straight out. Things too near your belly are hard to grab.
    Things too far you cannot reach at all. What you can grab forms a ring around you.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, base_widget, mo):
    _v = base_widget.values
    _c, _m = code_constants(), measured()
    _half = np.array(_m["table_half_m"])
    base_xy, base_heading = place_base(_half, (_v["tx"], _v["ty"]), _v["clear"])
    r_lo, r_hi = ring_inner_edge(_v["clear"]), _m["reach_band_m"][1]
    _sec = math.radians(_c["sector_deg"])
    _ang = np.linspace(base_heading - _sec, base_heading + _sec, 41)
    _ring = ([{"x": float(base_xy[0] + r_lo * math.cos(a)), "y": float(base_xy[1] + r_lo * math.sin(a)), "id": "ring"} for a in _ang]
             + [{"x": float(base_xy[0] + r_hi * math.cos(a)), "y": float(base_xy[1] + r_hi * math.sin(a)), "id": "ring"} for a in _ang[::-1]])
    _ring.append(dict(_ring[0]))
    _table = [{"x": float(sx * _half[0]), "y": float(sy * _half[1]), "id": "table"}
              for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]]
    _shapes = _table + _ring + circle(base_xy[0], base_xy[1], _c["base_radius_m"], "base")
    base_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-1.1, 1.1], label: "x (m)" },
            y: { domain: [-1.1, 1.1], label: "y (m)" },
            color: { legend: true, domain: ["table", "base", "ring"], range: ["#444444", "#246bce", "#6f5cbd"] },
            marks: [
                Plot.line(shapes, { x: "x", y: "y", z: "id", stroke: "id", strokeWidth: 2 }),
                Plot.dot(target, { x: "x", y: "y", r: 6, fill: "#147a68" }),
                Plot.dot(axis, { x: "x", y: "y", r: 3, fill: "#246bce" }),
            ],
        })
        """,
        variables={"shapes": _shapes, "target": [{"x": _v["tx"], "y": _v["ty"]}],
                   "axis": [{"x": float(base_xy[0]), "y": float(base_xy[1])}]},
        width=420,
        height=420,
    )
    mo.vstack(
        [
            base_plot,
            mo.md("Top view of the synthetic table. Blue: the base and its arm axis. Purple: the reach ring. "
                  "Teal: the target. The ring is where the arm can grasp, lift and pre-grasp."),
        ]
    )
    return base_heading, base_xy, r_hi, r_lo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Write the target in table coordinates.
    2. Take the axis with the smaller half size $h_k$: it points across the long sides.
    3. Pick the long side on the target's half.
    4. Put the base centre $h_k + R + \delta$ out from the table centre: $R$ is the base radius, $\delta$ the clearance.
    5. Turn the base to face the table. The ring then starts $0.06$ m outside the base edge.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    base_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                rf"b &= c + n\,(h_k + {code_constants()['base_radius_m']} + \note{{cl}}{{\tangle{{clear}}}}) \\"
                r"\text{target} &= (\note{tx}{\tangle{tx}},\ \note{ty}{\tangle{ty}})\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "clear": {"value": 0.03, "min_value": 0.0, "max_value": 0.15, "step": 0.01, "digits": 2, "color": MODEL},
                "tx": {"value": 0.10, "min_value": -0.40, "max_value": 0.40, "step": 0.01, "digits": 2, "color": DATA},
                "ty": {"value": -0.05, "min_value": -0.30, "max_value": 0.30, "step": 0.01, "digits": 2, "color": DATA},
            },
            notes={"cl": "clearance outside the edge", "tx": "target x", "ty": "target y"},
            theme="light",
        )
    )
    return (base_widget,)


@app.cell(hide_code=True)
def _(base_heading, base_widget, base_xy, mo, r_hi, r_lo):
    _v = base_widget.values
    _r, _a, _ok = in_ring(base_xy, base_heading, (_v["tx"], _v["ty"]), r_lo, r_hi, code_constants()["sector_deg"])
    mo.vstack(
        [
            base_widget,
            mo.md(
                rf"""
                The base stands at ({base_xy[0]:.3f}, {base_xy[1]:.3f}) m and faces {math.degrees(base_heading):.0f}°.
                The ring runs from {r_lo:.3f} m to {r_hi:.3f} m. The target is {_r:.3f} m away, {_a:+.0f}° off the middle:
                {"inside the ring" if _ok else "outside the ring"}.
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
    Our code: `place_base` in [`robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), lines 215 to 226.
    The base radius is {_c["base_radius_m"]} m and the clearance {_c["clearance_m"]} m (lines 38 and 39).
    `reach_band` in [`plugins/robot_tidybot.py`](../../real2sim2real/plugins/robot_tidybot.py), lines 54 to 82,
    tries radii from 0.25 m to 0.925 m. It keeps a radius when the arm solves three poses there:
    the pre-grasp, the grasp and the lift. It tries them straight ahead and at ±{_c["sector_deg"]:.0f}°.
    Lines 147 and 148 trim the band.
    The measured ring of the synthetic scene runs from {_m["reach_band_m"][0]:.3f} m to {_m["reach_band_m"][1]:.3f} m
    ([`results/tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json)).
    Its inner edge is the base rule: {_c["base_radius_m"]} + {_c["clearance_m"]} + {_c["ring_inner_extra_m"]}
    = {ring_inner_edge(_c["clearance_m"]):.3f} m. The arm could reach nearer, but the base edge comes first.
    The G1 uses the same idea with a stance: `stance_for` in [`robots/g1.py`](../../real2sim2real/robots/g1.py),
    lines 304 to 310. It puts the target 0.30 m ahead of the pelvis and 0.15 m to its right.

    **Do.** Predict first, then drag to check:

    1. Drag the target y from $-0.05$ to $+0.05$. What does the base do?
    2. Drag the target x to $0.40$. Does the base follow it along the side?
    3. Raise the clearance. What happens to the inner edge of the ring?
    """)
    return


@app.cell(hide_code=True)
def _(base_widget, base_xy, mo, r_lo):
    _v = base_widget.values
    mo.md(rf"""
    **Observe.** The base sits at x = {base_xy[0]:.2f} m for every target x: it always parks at the middle of its side.
    Only the sign of the target y moves it to the other long side. With clearance {_v["clear"]:.2f} m the ring starts
    at {r_lo:.3f} m.

    **Gap check.** The outer edge here stays at the measured value. In the code it comes from the inverse kinematics,
    so a new clearance would also move it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_base = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_base])
    return (check_base,)


@app.cell(hide_code=True)
def _(check_base, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_base.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A new layout for each episode: draw, test, draw again

    Each episode needs a fresh start. The target must lie in the ring. The other objects lie anywhere on the top.
    Nothing may overlap. A formula for "all free places" is hard to write.
    So the code does something easier to trust. It draws a place at random and tests it. A good draw stays.
    A bad draw is thrown away, and it draws again. This is **rejection sampling**.
    The test for two objects is T3: their discs must not overlap. The **seed** is the number that starts the dice;
    the same seed gives the same layout.

    **Analogy.** You drop a coin on a busy table. If it lands on another coin, you pick it up and drop it again.
    When the table is crowded, you drop it many times.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, layout_widget, mo):
    _v = layout_widget.values
    _c, _m = code_constants(), measured()
    layout, layout_rejected, layout_draws = sample_layout(int(_v["seed"]), int(_v["k"]), _v["r"], _v["g"])
    _half = np.array(_m["table_half_m"])
    _shapes = [{"x": float(sx * _half[0]), "y": float(sy * _half[1]), "id": "table", "kind": "table"}
               for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]]
    _goal = _m["goal_center_m"]
    _shapes += [dict(p, kind="goal") for p in circle(_goal[0], _goal[1], _c["goal_radius_m"], "goal")]
    for _x, _y, _r, _g, _name in layout:
        _shapes += [dict(p, kind="target" if _name == "target" else "object") for p in circle(_x, _y, _r, _name)]
    layout_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-0.5, 0.5], label: "x (m)" },
            y: { domain: [-0.42, 0.42], label: "y (m)" },
            color: { legend: true, domain: ["table", "goal", "target", "object", "thrown away"],
                     range: ["#444444", "#6f5cbd", "#147a68", "#246bce", "#b45b1b"] },
            marks: [
                Plot.dot(rejected, { x: "x", y: "y", r: 2.5, symbol: "times", stroke: "#b45b1b", fill: "#b45b1b" }),
                Plot.line(shapes, { x: "x", y: "y", z: "id", stroke: "kind", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"shapes": _shapes,
                   "rejected": [{"x": float(p[0]), "y": float(p[1])} for p in layout_rejected]},
        width=480,
        height=420,
    )
    mo.vstack(
        [
            layout_plot,
            mo.md("The synthetic table seen from above. Each cross is a draw that the test threw away. "
                  "The purple disc is the goal; nothing may start on it."),
        ]
    )
    return layout, layout_draws, layout_rejected


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, as `reset()` runs it:

    1. Draw a distance in the ring and an angle in the 40° slice. That is a place for the target.
    2. Keep it if the target fits on the top with 2 cm to spare and stays clear of the goal.
    3. Draw a place for the next object anywhere on the top.
    4. Keep it if its disc stays clear of every disc placed before. The target asks for 5 cm extra, for the fingers.
    5. If 500 draws in a row fail, give up on this seed.

    A draw that fits with chance $p$ needs on average
    $$\mathbb{E}[\text{draws}] = \frac{1}{p}.$$
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    layout_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{objects}\ k &= \note{k}{\tangle{k}},\quad r = \note{r}{\tangle{r}}\,\text{m} \\"
                r"\text{gap}\ g &= \note{g}{\tangle{g}}\,\text{m},\quad \text{seed} = \note{s}{\tangle{seed}}"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 5, "min_value": 1, "max_value": 9, "step": 1, "digits": 0, "color": MODEL},
                "r": {"value": 0.06, "min_value": 0.02, "max_value": 0.09, "step": 0.005, "digits": 3, "color": DATA},
                "g": {"value": 0.05, "min_value": 0.0, "max_value": 0.12, "step": 0.01, "digits": 2, "color": MODEL},
                "seed": {"value": 0, "min_value": 0, "max_value": 99, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"k": "how many other objects", "r": "radius of each object",
                   "g": "free gap beside the target", "s": "which episode"},
            theme="light",
        )
    )
    return (layout_widget,)


@app.cell(hide_code=True)
def _(layout, layout_draws, layout_widget, mo):
    _v = layout_widget.values
    _before = layout[:-1] if len(layout) > 1 else layout
    _p = acceptance(_before, _v["r"])
    _wait = 1.0 / _p if _p > 0 else float("inf")
    _miss = (1.0 - _p) ** code_constants()["tries"]
    _miss_text = "below one in a million" if _miss < 1e-6 else f"{_miss:.4f}"
    _placed = len(layout)
    mo.vstack(
        [
            layout_widget,
            mo.md(
                rf"""
                Placed {_placed} of {int(_v["k"]) + 1} objects with {sum(layout_draws)} draws in all.
                A draw for the last object fits with chance $p = {_p:.3f}$,
                so it takes $1/p = {_wait:.1f}$ draws on average.
                The chance that 500 draws all fail is {_miss_text}.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    mo.md(rf"""
    Our code: `sample_layout` in [`robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), lines 662 to 696.
    `reset()` calls it (lines 473 to 487); reset is the only place that sets positions by hand.
    After that, only the physics moves anything.
    The G1 version in [`robots/g1.py`](../../real2sim2real/robots/g1.py), lines 372 to 405, keeps two strips free.
    They are the paths of the arm to the target and to the goal.
    On the {_m["heldout_episodes"]} held-out seeds of the synthetic scene every seed found a layout, and the expert
    succeeded {_m["heldout_successes"]} times. In {_m["heldout_distractor_moved_1cm"]} of them another object moved
    by 1 cm or more ([`results/tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json)).

    **Do.** Predict first, then drag to check:

    1. Raise the number of objects to 9. What happens to $p$ and to the mean wait?
    2. Make the objects larger. Does the sampler ever give up?
    3. Drag the seed. Does the same seed always give the same layout?
    """)
    return


@app.cell(hide_code=True)
def _(layout_rejected, layout_widget, mo):
    _v = layout_widget.values
    mo.md(rf"""
    **Observe.** This layout threw away {len(layout_rejected)} draws. More or larger objects leave less free top,
    so $p$ falls and the wait $1/p$ grows. The same seed gives the same crosses and the same discs.

    **Gap check.** The code wraps each footprint rectangle in a disc, as here.
    A disc covers more than its rectangle, so the test is safe but a little strict.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_layout = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_layout])
    return (check_layout,)


@app.cell(hide_code=True)
def _(check_layout, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_layout.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why the lowest area sits at a hull edge": mo.md(r"""
            Why look between two edge angles? Between them, the same four hull points touch the box.
            Each side length is then a fixed distance seen from a turning angle: $d\cos(\theta - \varphi)$.
            The area is the product of two such terms:
            $\tfrac{1}{2} d_1 d_2 \big(\cos(2\theta - \varphi_1 - \varphi_2) + \cos(\varphi_1 - \varphi_2)\big)$.
            Freeman and Shapira (1975) prove that the smallest area sits at the end of such a stretch.
            That end is an edge angle (T1). Here we only check it.
            The test `test_edge_search_beats_a_fine_angle_scan` compares the edge search with 9,000 angles.
            """),
            "Derivation: the mean wait is 1/p": mo.md(r"""
            Why can we say "on average"? Each draw is a fresh throw of the dice, with the same chance $p$.
            Call the mean number of draws $E$. One draw always happens.
            With chance $1 - p$ it fails, and you stand at the start again, one draw later.
            So $E = 1 + (1 - p)\,E$, which gives $E = 1/p$.
            The test `test_mean_wait_is_one_over_p` checks it with 200,000 seeded draws.
            """),
            "Derivation: the inner edge of the ring": mo.md(r"""
            Why does the ring start at 0.374 m? A grasp too near the base would put the gripper over the base edge.
            The code trims the band to start 0.06 m outside the base edge: $0.284 + 0.03 + 0.06 = 0.374$ m.
            The results file shows the same inner edge, so on this table the trim, not the arm, set it.
            The test `test_inner_ring_edge_matches_the_results_file` checks the sum against the file.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _xy, _ = place_base(np.array([0.6, 0.3]), (0.0, 0.1), code_constants()["clearance_m"])
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A new scan gives a table of 1.2 m by 0.6 m, and the target lies near one long side.
            Where does the TidyBot park, and how far from the table centre? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"""At the middle of the long side on the target's half, facing the table.
                The distance is $0.3 + 0.284 + 0.03 = {np.linalg.norm(_xy):.3f}$ m from the centre."""
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and its rule in steps.
            Then read `place_base` in `robots/tidybot.py` once more.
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
