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
    """All measured numbers of this notebook.

    Source: real2sim2real/results/openreal2sim_tricks.json, the parts "pose" and "rest".
    pose: method: (right way round of 120, 95 % interval, remote, mug and stapler of 40 each, median shift in mm, median seconds on one core).
    pairs: starts by (five photos right, one photo right). kept: starts whose way round ICP left as it was, of 120.
    rest: repair: (scenes that hold still of 100, 95 % interval, things that hold still of 400, median of the largest shift in mm).
    one_thing: scenes of the 14 failures of the gap rule in which exactly one thing moved.
    disturbance: the errors that the script adds to each thing.
    """
    return {
        "pose": {
            "start": (30, (0.181, 0.334), (10, 10, 10), 14.4, 0.0),
            "ICP on depth points": (30, (0.181, 0.334), (10, 10, 10), 13.6, 0.06),
            "ours, outline only": (70, (0.494, 0.668), (14, 31, 25), 4.8, 4.7),
            "ours, 1 photo": (103, (0.785, 0.910), (40, 33, 30), 9.5, 0.9),
            "ours": (108, (0.833, 0.942), (40, 38, 30), 8.1, 4.6),
            "ours, choose before refine": (91, (0.674, 0.826), (39, 24, 28), 8.3, 2.4),
            "ours, colour per channel": (107, (0.823, 0.936), (40, 36, 31), 7.8, 4.9),
            "upstream rules": (84, (0.613, 0.775), (30, 35, 19), 8.7, 2.4),
        },
        "pairs": {(True, True): 99, (True, False): 9, (False, True): 4, (False, False): 8},
        "kept": 120,
        "rest": {
            "no repair": (0, (0.000, 0.037), 12, 218.3),
            "lift out of the table only": (0, (0.000, 0.037), 54, 14.0),
            "rest, box face, gap rule (upstream)": (86, (0.779, 0.915), 386, 0.5),
            "rest, hull face, gap rule": (86, (0.779, 0.915), 386, 0.5),
            "rest, hull face, neighbour rule": (100, (0.963, 1.000), 400, 0.5),
        },
        "one_thing": 14,
        "disturbance": {"tilt_deg": "0 to 15", "height_mm": "-20 to 20", "xy_mm": "-5 to 5"},
    }


@app.function
def turned(points, degrees):
    """Points (n, 2) after a turn about the origin."""
    t = np.radians(degrees)
    c, s = np.cos(t), np.sin(t)
    return np.asarray(points, float) @ np.array([[c, s], [-s, c]])


@app.function
def outline(bump=0.0, spacing=0.4):
    """Points on the outline of a remote control seen from above, 16 x 4.4 cm. One end sticks out by `bump` cm.

    The middle of the length lies at the origin. Returns an array (n, 2) in cm.
    """
    corners = [(-8.0, -2.2), (8.0, -2.2), (8.0 + bump, -1.0), (8.0 + bump, 1.0), (8.0, 2.2), (-8.0, 2.2)]
    if bump == 0:
        corners = [corners[i] for i in (0, 1, 4, 5)]
    corners, points = np.array(corners), []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        n = max(int(round(np.linalg.norm(b - a) / spacing)), 1)
        points.append(a + (b - a) * np.arange(n)[:, None] / n)
    return np.concatenate(points) - [bump / 2, 0.0]


@app.function
def scan_of(model, seed=0, noise=0.1):
    """The scanned points: the model in its true place, each point with noise in cm."""
    return model + np.random.default_rng(seed).normal(0.0, noise, model.shape)


@app.function
def nearest(points, scan):
    """For each point the number of the nearest scan point and the squared distance to it."""
    d2 = np.square(points[:, None] - scan[None]).sum(-1)
    j = d2.argmin(1)
    return j, d2[np.arange(len(points)), j]


@app.function
def point_cost(points, scan):
    """Root mean square distance to the nearest scan point, in cm: what ICP makes small."""
    return float(np.sqrt(nearest(points, scan)[1].mean()))


@app.function
def icp(points, scan, rounds=60):
    """Iterative closest point in the plane. Returns the turn in degrees, the moved points and the cost after each round."""
    moved, total, costs = np.array(points, float), 0.0, [point_cost(points, scan)]
    for _ in range(rounds):
        pairs = scan[nearest(moved, scan)[0]]
        a, b = moved - moved.mean(0), pairs - pairs.mean(0)
        turn = np.degrees(np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum()))
        moved, total = turned(a, turn) + pairs.mean(0), total + turn
        costs.append(point_cost(moved, scan))
        if abs(turn) < 1e-4:
            break
    return total, moved, costs


@app.function
def picture(twin, degrees=0.0, lift=0.0):
    """The toy remote control from above: color (h, w, 3), height in cm (h, w) and mask (h, w), 4 pixels per cm.

    twin 0: as placed, 1: half turn, 2: upside down, 3: upside down with a half turn. `degrees` turns it further.
    Sizes and colors are those of the remote control in real2sim2real/openreal2sim/experiments.py.
    """
    x, y = np.meshgrid(np.arange(-10.0, 10.01, 0.25), np.arange(-6.0, 6.01, 0.25))
    t = np.radians(degrees + (180.0 if twin % 2 else 0.0))
    u, v = np.cos(t) * x + np.sin(t) * y, -np.sin(t) * x + np.cos(t) * y
    color, height = np.zeros((*x.shape, 3)), np.zeros(x.shape)
    parts = [(0.0, 8.0, 2.2, 2.0, (50, 52, 60)), (5.5, 1.2, 1.4, 2.5, (205, 45, 35)), (-3.0, 3.0, 1.4, 2.3, (190, 190, 185))]
    mask = (np.abs(u) <= 8.0) & (np.abs(v) <= 2.2)
    for middle, long, wide, top, rgb in parts if twin < 2 else [(0.0, 8.0, 2.2, 2.5, (50, 52, 60))]:
        here = (np.abs(u - middle) <= long) & (np.abs(v) <= wide)
        color[here], height[here] = rgb, top
    return color, height + lift * mask, mask


@app.function
def photo(seed=0):
    """The toy photo: the remote control in its true pose, with a shadow from left to right and noise in color and height."""
    rng = np.random.default_rng(seed)
    color, height, mask = picture(0)
    light = np.linspace(0.75, 1.05, mask.shape[1])[None, :, None]
    color = np.clip(color * light + rng.normal(0.0, 12.0, color.shape) * mask[..., None], 0, 255)
    return color, height + rng.normal(0.0, 0.3, mask.shape) * mask, mask


@app.function
def cost_terms(drawn, seen, scale=16.8 / 4):
    """The three terms of placement.score_render: outline, color and depth, each between 0 and 1.

    `scale` is a quarter of the diagonal of the thing, here in cm. The camera looks straight down, so heights stand for depths.
    """
    (c1, h1, m1), (c2, h2, m2) = drawn, seen
    both = m1 & m2
    if both.sum() < 25:
        return np.array([1.0 - both.sum() / max((m1 | m2).sum(), 1), 1.0, 1.0])
    unit = lambda c: (c[both] - c[both].mean()) / max(c[both].std(), 1e-6)
    r = float(np.mean(unit(c1) * unit(c2)))
    return np.array([1.0 - both.sum() / (m1 | m2).sum(), min(max(0.5 * (1.0 - r), 0.0), 1.0),
                     min(float(np.median(np.abs(h1[both] - h2[both]))) / scale, 1.0)])


@app.function
def small_moves(seen, twin, degrees, lift, weight=1.0, rounds=3):
    """The refinement in the toy: try small turns and lifts, keep what lowers the cost, halve the step. Cap: 45 degrees."""
    w = np.array([1.0, weight, 1.0])
    best, step = (float(degrees), float(lift)), np.array([8.0, 0.8])
    cost, tried = float(w @ cost_terms(picture(twin, *best), seen)), {best}
    for _ in range(rounds):
        better = True
        while better:
            better = False
            for move in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                trial = tuple(np.round(np.array(best) + step * move, 6).tolist())
                if abs(trial[0] - degrees) > 45.0 or trial in tried:
                    continue
                tried.add(trial)
                c = float(w @ cost_terms(picture(twin, *trial), seen))
                if c < cost - 1e-6:
                    best, cost, better = trial, c, True
        step = step / 2
    return best


@app.function
def twin_table(degrees, lift, weight, seed=0):
    """For the four twins: the three terms as placed and after small moves, the color term times its weight. Shape (4, 2, 3)."""
    seen, w = photo(seed), np.array([1.0, weight, 1.0])
    return np.array([[w * cost_terms(picture(k, degrees, lift), seen),
                      w * cost_terms(picture(k, *small_moves(seen, k, degrees, lift, weight)), seen)] for k in range(4)])


@app.function
def wedge(apex, tilt=0.0):
    """A wedge in side view: the corners (0, 0), (6, 0) and (apex, 7) in cm, turned by `tilt` degrees, lowest point at 0."""
    p = turned([(0.0, 0.0), (6.0, 0.0), (apex, 7.0)], tilt)
    return p - [0.0, p[:, 1].min()]


@app.function
def hull_face(corners):
    """The side a convex body can stand on that looks down most: (angle to the table in degrees, side number) or None.

    A side counts if it looks down by less than 60 degrees and the centre of mass lies above it.
    The rule of placement.support_normal_hull, for a triangle or another convex polygon with corners in counterclockwise order.
    """
    p, found = np.asarray(corners, float), []
    a, b = p - p[0], np.roll(p, -1, axis=0) - p[0]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    centre = p[0] + ((a + b) * area[:, None]).sum(0) / (3.0 * area.sum())
    for i in range(len(p)):
        d = p[(i + 1) % len(p)] - p[i]
        angle = np.degrees(np.arctan2(d[1], d[0]))
        if abs(angle) < 60.0 and 0.0 < (centre - p[i]) @ d < d @ d:
            found.append((abs(angle), float(angle), i))
    return min(found)[1:] if found else None


@app.function
def box_face(corners):
    """The same angle from the upstream rule: the side of the smallest box around the shape that looks down most."""
    p, boxes = np.asarray(corners, float), []
    for i in range(len(p)):
        d = p[(i + 1) % len(p)] - p[i]
        angle = np.degrees(np.arctan2(d[1], d[0]))
        q = turned(p, -angle)
        turn = (angle + 45.0) % 90.0 - 45.0  # the side of this box that is closest to level
        boxes.append((round(float(np.prod(np.ptp(q, axis=0))), 6), abs(turn), float(turn)))
    return min(boxes)[2]


@app.function
def put_down(corners, angle):
    """Turn the shape by -angle and move it until its lowest point touches the table at height 0."""
    p = turned(corners, -angle)
    return p - [0.0, p[:, 1].min()]


@app.function
def stands(corners):
    """True if the shape, as it lies there, has a side flat on the table below its centre of mass."""
    p = np.asarray(corners, float)
    low = p[p[:, 1] < p[:, 1].min() + 1e-6, 0]
    a, b = p - p[0], np.roll(p, -1, axis=0) - p[0]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    x = p[0, 0] + ((a + b)[:, 0] * area).sum() / (3.0 * area.sum())
    return bool(low.min() < x < low.max())


@app.function
def gap_of_block(height, tilt, half=25.0):
    """Gap in mm between the table and the lowest corner of a 5 cm block. Its centre is `height` mm too high, its tilt in degrees."""
    t = np.radians(tilt)
    return float(height + half * (1.0 - np.cos(t)) - half * np.sin(t))


@app.function
def first_half_second(gap, seconds=0.5, dt=0.002, tau=0.004, g=9.81):
    """Height in mm of the lowest point over the time, for a point mass that starts `gap` mm above the table (below: negative).

    The contact is the spring and damper of MuJoCo with the settings of our exporter, for one contact on one line:
    solref 0.004 s and 1, solimp 0.9 to 0.95 over 1 mm. The table can push and never pull.
    """
    r, v, out = gap / 1000.0, 0.0, [gap / 1000.0]
    for _ in range(int(round(seconds / dt))):
        a = -g
        if r < 0:
            x = min(-r / 0.001, 1.0)
            d = 0.9 + 0.05 * (2 * x * x if x < 0.5 else 1 - 2 * (1 - x) ** 2)
            a = max(-g, -d * (2.0 / (0.95 * tau) * v + d / (0.95 * tau) ** 2 * r) - (1.0 - d) * g)
        v += dt * a
        r += dt * v
        out.append(r)
    return 1000.0 * np.array(out)


@app.function
def verdicts(height, tilt, half=25.0):
    """What four repairs do with the block: rows of (repair, start gap in mm, turn in degrees, shift in mm, holds still).

    The tilted block falls back onto its bottom side about its lowest corner. Limits of the settle test: 2 mm start
    penetration, 5 mm shift, 3 degrees turn. Turn and shift are None if the table throws the block.
    """
    t, gap = math.radians(tilt), gap_of_block(height, tilt, half)
    tall = 2.0 * half * (math.sin(t) + math.cos(t))
    rock = 2.0 * math.sqrt(2.0) * half * math.sin(t / 2.0)

    def left(start_gap, shift):
        if start_gap < -2.0:
            return round(start_gap, 1), None, None, False
        return round(start_gap, 1), tilt, shift, tilt <= 3.0 and shift <= 5.0

    as_it_is = left(gap, math.hypot(height, half * (1.0 - math.cos(t)) + half * math.sin(t)))
    flat = (0.5, 0.0, 0.5, True)
    return [("none", *as_it_is), ("move to contact, no turn", *left(0.5, rock + 0.5)),
            ("turn and drop, gap rule", *(as_it_is if gap > 0.2 * tall else flat)),
            ("turn and drop, neighbour rule", *flat)]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why does ICP leave a remote control turned by half a turn?",
         "The point cost has a second valley there. Each round of ICP walks downhill, so it ends in the valley of its start."),
        ("What does render-and-compare add to a comparison of points?",
         "It draws each twin and compares outline, color and depth with the photo. The color shows on which end the button sits."),
        ("Why does the search refine the best three twins before it chooses?",
         "A small error of the start can cost more than a wrong twin that sits exactly."),
        ("On which side can a rigid body stand?",
         "On a flat side with the centre of mass above it. The plumb line must hit the inside of the side."),
        ("A thing starts a few millimetres inside the table. What does the simulator do?",
         "The contact pushes it out and throws it up. At 10 mm the toy gives 1.25 m/s and a jump of 7 cm."),
        ("What does the neighbour rule know that the gap rule does not?",
         "It knows if another thing lies below. If nothing does, a floating thing belongs on the table."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "ICP only walks downhill",
         "ICP pairs each point with the nearest scan point and moves the shape to these pairs. No round raises the mean squared distance."),
        ("T2", "IoU measures two outlines",
         "The IoU is the common area of two outlines divided by the area of their union. It is 1 for equal outlines and 0 for outlines apart."),
        ("T3", "Standing needs a side below",
         "A rigid body stands on a flat side on a level table if the plumb line from its centre of mass hits the inside of that side."),
        ("T4", "Speed and height of a fall",
         "Without air, a body that falls from rest by the height h reaches the speed √(2gh). Thrown up with this speed, it rises by h."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("V", "Two valleys of the point cost", ["T1"]),
        ("C", "Color picks the right twin", ["V", "T2"]),
        ("N", "The side that carries it", ["T3"]),
        ("S", "Touch the table, no overlap", ["N", "T4"]),
        ("G", "A scene that starts at rest", ["C", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "Two outlines share 6 cm² and together cover 8 cm². What is their IoU?",
         "0.75", ["0.43", "1.33"],
         "Common area over union: 6 / 8 = 0.75 (T2). The chapter on [masks](06_segmentation_masks.py) uses it for pixels."),
        ("footing", "What does one round of ICP do?",
         "Pair with the nearest points, then move", ["Try many turns and keep the best", "Compare the colors of two photos"],
         "It repeats these two steps (T1). If this was new, read [ICP](../robotics/12_icp_procrustes.py), section 3."),
        (1, "The remote control starts 135 degrees off. Where does ICP end?",
         "At the half turn", ["At the right pose", "Back at 135 degrees"],
         "From 135 degrees it is downhill to 180. ICP never climbs over the hill at 90 degrees (T1)."),
        (1, "One end gets a bump of 2 cm. What changes for ICP from a start at 135 degrees?",
         "The cost at its end is higher", ["It now ends at the right pose", "It now needs no start"],
         "The valley at 180 degrees gets less deep, but it is still a valley. ICP stays in it."),
        (2, "The color weight is 0. Which twins can the cost still tell apart after the small moves?",
         "None of the four", ["The half turn from the start", "Upside down from the start"],
         "All four outlines and heights fit almost equally well. Only the color shows where the button is."),
        (2, "Why does the search move the best twins a little before it chooses?",
         "A start error costs more than a twin", ["The photos are too dark to compare", "A twin needs less time that way"],
         "In the toy, a start with a turn error of 20 degrees costs 0.81. A half turn that sits exactly costs 0.63."),
        (3, "The tip of the wedge moves from 11 to 13 cm. What changes?",
         "The bottom no longer carries it", ["The wedge gets a new corner", "The wedge gets lighter"],
         "The centre of mass moves past the edge at 6 cm, so the plumb line misses the bottom side (T3)."),
        (4, "A block has the right height, and only its tilt is wrong by 10 degrees. What happens first?",
         "The table throws its corner up", ["It falls on the table from above", "It stays, and friction holds it"],
         "The tilt alone puts one corner 4 mm below the table top. The contact pushes it out."),
        (4, "A tin of 12 cm and a block of 5 cm both float by 15 mm. Which one does the gap rule leave in the air?",
         "The block", ["The tin", "Both of them"],
         "A fifth of the height is 24 mm for the tin and 10 mm for the block. 15 mm lies between them."),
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
def test_icp_ends_in_the_valley_of_its_start():
    # Six seeds and three shapes. Starts up to 85 degrees end at the right pose, starts from 100 to 260 at the half turn.
    for bump in (0.0, 0.3, 2.0):
        model = outline(bump)
        for seed in range(6):
            scan = scan_of(model, seed)
            for start in (0, 45, 80, 85, 100, 135, 180, 225, 260):
                turn, _, costs = icp(turned(model, start), scan)
                end = (start + turn) % 360
                assert abs((end - (180 if 100 <= start <= 260 else 0) + 180) % 360 - 180) < 8
                assert all(b <= a + 1e-9 for a, b in zip(costs, costs[1:]))


@app.function
def test_icp_turn_against_a_search():
    # Second way: for fixed pairs, try 7,201 turns and keep the best one. The first round of icp must find the same.
    model = outline(0.3)
    scan, start = scan_of(model), turned(model, 30.0)
    pairs = scan[nearest(start, scan)[0]]
    a, b = start - start.mean(0), pairs - pairs.mean(0)
    tried = np.linspace(-90.0, 90.0, 7201)
    best = tried[np.argmin([np.square(turned(a, t) - b).sum() for t in tried])]
    assert abs(icp(start, scan, rounds=1)[0] - best) < 0.03


@app.function
def test_cost_terms_by_hand():
    # The IoU of the same rectangle moved by 1 cm along its length: 15 of 17 parts. The color term from numpy's correlation.
    seen, drawn = photo(3), picture(0, 7.0)
    both = seen[2] & drawn[2]
    r = np.corrcoef(seen[0][both].ravel(), drawn[0][both].ravel())[0, 1]
    assert abs(cost_terms(drawn, seen)[1] - (1 - r) / 2) < 1e-9
    a = np.zeros((10, 40), bool)
    b = a.copy()
    a[2:8, 4:20], b[2:8, 5:21] = True, True
    flat = np.zeros((10, 40, 3))
    assert abs(cost_terms((flat, a * 1.0, a), (flat, b * 1.0, b))[0] - (1 - 15 / 17)) < 1e-12


@app.function
def test_the_right_twin_wins_for_every_seed():
    for seed in range(6):
        for degrees in (0.0, 12.0, 20.0):
            before, after = twin_table(degrees, 0.4, 1.0, seed).sum(-1).T
            assert before.argmin() == 0 and after.argmin() == 0 and after[1:].min() - after[0] > 0.4
        assert twin_table(20.0, 0.4, 1.0, seed).sum(-1)[0, 0] > twin_table(0.0, 0.4, 1.0, seed).sum(-1)[1, 0]
        assert np.ptp(twin_table(12.0, 0.4, 0.0, seed).sum(-1)[:, 1]) < 0.02


@app.function
def test_the_side_that_carries():
    # Second way: the bottom carries the wedge while the mean of its three corners lies left of the edge at 6 cm.
    for apex in np.arange(6.5, 15.01, 0.25):
        angle, side = hull_face(wedge(apex, -6.0))
        assert side == (0 if (0 + 6 + apex) / 3 < 6 else 1) and abs(angle) < 45
        assert stands(put_down(wedge(apex, -6.0), angle)) and not stands(put_down(wedge(apex, -6.0), box_face(wedge(apex, -6.0))))
    for tilt in (-10.0, 5.0):  # on a rectangle both rules agree
        block = turned([(0, 0), (5, 0), (5, 3), (0, 3)], tilt)
        assert abs(hull_face(block)[0] - tilt) < 1e-9 and abs(box_face(block) - tilt) < 1e-9


@app.function
def test_gap_and_throw():
    # The gap from the four corners of the block. The first contact step gives p / (2 tau), here p / 8 ms.
    for height, tilt in ((0.0, 10.0), (-12.0, 4.0), (20.0, 15.0)):
        corners = turned([(-25, -25), (25, -25), (25, 25), (-25, 25)], tilt)
        assert abs(gap_of_block(height, tilt) - (corners[:, 1].min() + 25 + height)) < 1e-9
    for inside in (5.0, 10.0, 20.0):
        path = first_half_second(-inside)
        speed = (path[1] - path[0]) / 2.0  # mm in 2 ms = m/s
        assert abs(speed - inside / 8.0) < 0.002 * 9.81 and path.max() < 1000 * speed**2 / (2 * 9.81)
    drop = first_half_second(10.0)
    assert np.argmax(drop < 0) * 0.002 - math.sqrt(2 * 0.010 / 9.81) < 0.003 and drop.max() == 10.0


@app.function
def test_numbers_that_the_text_quotes():
    m = measured()
    pose, rest = m["pose"], m["rest"]
    assert all(sum(r[2]) == r[0] for r in pose.values()) and sum(m["pairs"].values()) == 120
    assert pose["ours"][0] == 99 + 9 and pose["ours, 1 photo"][0] == 99 + 4
    assert pose["ours"][1][0] < pose["ours, 1 photo"][1][1] and pose["ours, choose before refine"][1][1] < pose["ours"][1][0]
    assert min(pose, key=lambda k: pose[k][3]) == "ours, outline only"
    model, scan = outline(0.3), scan_of(outline(0.3))
    assert round(point_cost(model, scan), 2) == 0.14 and round(point_cost(turned(model, 180), scan), 2) == 0.17
    assert round(point_cost(turned(model, 90), scan), 1) == 3.7
    color = [round(float(cost_terms(picture(0, a), photo())[1]), 2) for a in (0, 180)]
    assert color == [0.02, 0.54]
    assert round(twin_table(20.0, 0.4, 1.0)[0, 0].sum(), 2) == 0.81 and round(twin_table(0.0, 0.4, 1.0)[1, 0].sum(), 2) == 0.63
    assert round(gap_of_block(0, 10), 1) == -4.0 and round(first_half_second(-10.0).max()) == 71
    assert [v[4] for v in verdicts(0, 10)] == [False, False, True, True] and [v[4] for v in verdicts(12, 0)] == [False, True, False, True]
    assert round(math.sqrt(2 * 9.81 * 0.010), 2) == 0.44 and round(math.sqrt(2) * 25, 1) == 35.4 and round(0.2**4, 4) == 0.0016
    assert round(verdicts(0, 10)[1][3] - 0.5, 1) == 6.2 and round(1.25**2 / (2 * 9.81), 2) == 0.08
    assert abs(round(box_face(wedge(10.0, -6.0)))) == 29 and round((6 + 10) / 3, 2) == 5.33
    assert 400 - rest["rest, hull face, gap rule"][2] == 100 - rest["rest, hull face, gap rule"][0] == m["one_thing"]


@app.function
def test_quiz_answers():
    assert 6 / 8 == 0.75 and 0.2 * 50 < 15 < 0.2 * 120
    assert hull_face(wedge(11.0))[1] == 0 and hull_face(wedge(13.0))[1] == 1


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    return ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Which way round, and down on the table

    You scan a remote control on a table, and a program gives you a 3D model of it. Now the model needs a pose: a place and a direction.
    Two errors are hard to see. The model lies turned by half a turn, so the red button is on the wrong end.
    Or it floats a few millimetres above the table, or sticks in it.
    A robot then reaches for the wrong end, and the simulator throws the thing away before the robot moves.
    This notebook shows how the project chooses the direction with photos, and how it puts the thing down.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The cost of a pose, the choice of the twin, the rest on the table | [`core/placement.py`](../../real2sim2real/core/placement.py) |
    | The step of the pipeline | [`plugins/assets_rest.py`](../../real2sim2real/plugins/assets_rest.py) |
    | The reasons, and what came from OpenReal2Sim | [`openreal2sim/README.md`](../../real2sim2real/openreal2sim/README.md) |
    | The numbers of this notebook | [`openreal2sim_tricks.json`](../../real2sim2real/results/openreal2sim_tricks.json) |

    The ideas and the default numbers come from [OpenReal2Sim](https://github.com/PointsCoder/OpenReal2Sim) (MIT license).
    The code is our own. Where we changed a rule, the tables show both versions. The large networks of OpenReal2Sim did not run here.

    All measurements ran in the simulator MuJoCo, with synthetic things on a synthetic table. So the true pose is known exactly.
    They cover 120 starts for the direction and 100 disturbed scenes for the rest. They do not show how a real scan behaves.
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
    ## 1. The points fit twice

    The depth photos give scanned points of the thing. One way to place the model is ICP, the iterative closest point method.
    It pairs each model point with the nearest scanned point, moves the model to these pairs, and repeats.
    The lesson [ICP](../../mobile_robotics/sheet10_icp/README.md) builds it and measures from which starts it finds the goal.

    What ICP makes small is the point cost, the root mean square distance to the nearest scanned point:

    $$c(a) = \sqrt{\frac{1}{N}\sum_{i=1}^{N} d_i(a)^2}\ .$$

    $d_i(a)$ is the distance of model point $i$ in cm, and $N$ is the number of points. The turn of the model is $a$.
    For example, four points with the distances 0, 0, 0 and 2 cm give $c = \sqrt{4/4} = 1$ cm.

    Below is a toy remote control, 16 x 4.4 cm, seen from above. The scanned points have a noise of 0.1 cm.
    The number $b$ makes one end stick out, so the outline is no longer the same after half a turn.
    Predict before you drag: where does ICP end if the start is 135 degrees off?
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    turned_start = mo.ui.anywidget(
        TangleLatex(
            latex=r"a = \note{aa}{\tangle{a}}^{\circ},\qquad b = \note{bb}{\tangle{b}}\ \text{cm}",
            parameters={
                "a": {"value": 135, "min_value": 0, "max_value": 355, "step": 5, "digits": 0, "color": STATE},
                "b": {"value": 0.3, "min_value": 0.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={"aa": "turn of the start", "bb": "bump at one end"},
            theme="light",
        )
    )
    return (turned_start,)


@app.cell
def _():
    # The color term of section 2 for the same remote control: it does not depend on the bump.
    color_valley = [{"a": a, "c": float(cost_terms(picture(0, a), photo())[1])} for a in range(0, 361, 10)]
    return (color_valley,)


@app.cell(hide_code=True)
def _(ObservablePlot, color_valley, mo, turned_start):
    _a, _b = int(turned_start.values["a"]), round(turned_start.values["b"], 1)
    _model = outline(_b)
    _scan, _start = scan_of(_model), turned(_model, _a)
    _turn, _end, _costs = icp(_start, _scan)
    _final = (_a + _turn) % 360
    _curve = [{"a": a, "c": point_cost(turned(_model, a), _scan)} for a in range(0, 361, 5)]
    _loop = lambda p, who: [{"x": float(x), "y": float(y), "who": who} for x, y in np.vstack([p, p[:1]])]
    _button = np.array([[5.5, 0.0]])
    icp_picture = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 30, marginBottom: 36, aspectRatio: 1,
            x: { domain: [-10.5, 10.5], label: "cm", ticks: 5 }, y: { domain: [-10.5, 10.5], label: null, ticks: 5 },
            color: { legend: true, domain: ["scan", "start", "end of ICP"], range: ["#147a68", "#246bce", "#6f5cbd"] },
            marks: [
                Plot.line(lines, { x: "x", y: "y", stroke: "who", strokeWidth: 2 }),
                Plot.dot(scan, { x: "x", y: "y", fill: "#147a68", r: 1.6 }),
                Plot.dot(buttons, { x: "x", y: "y", fill: "who", r: 6 }),
            ],
        })
        """,
        variables={"lines": _loop(_start, "start") + _loop(_end, "end of ICP"),
                   "scan": [{"x": float(x), "y": float(y)} for x, y in _scan],
                   "buttons": [{"x": float(p[0, 0]), "y": float(p[0, 1]), "who": w} for w, p in
                               (("scan", _button), ("start", turned(_button, _a)), ("end of ICP", turned(_button, _final)))]},
        width=235,
        height=265,
    )
    _spec = """
        Plot.plot({
            width, height, marginLeft: 42, marginBottom: 36,
            x: { domain: [0, 360], label: "turn, degrees", ticks: [0, 90, 180, 270, 360] }, y: { domain: [0, TOP], label: "LABEL", grid: true },
            marks: [
                Plot.line(rows, { x: "a", y: "c", stroke: "COLOR", strokeWidth: 2 }),
                Plot.ruleX([start], { stroke: "#246bce", strokeDasharray: "4,4" }), Plot.ruleX([end], { stroke: "#6f5cbd", strokeWidth: 2 }),
            ],
        })
        """
    _where = {"start": _a, "end": _final}
    point_valley = ObservablePlot(_spec.replace("TOP", "4.4").replace("LABEL", "point cost, cm").replace("COLOR", "#147a68"),
                                  variables={"rows": _curve, **_where}, width=235, height=230)
    color_plot = ObservablePlot(_spec.replace("TOP", "0.8").replace("LABEL", "color cost, 0 to 1").replace("COLOR", "#a23b78"),
                                variables={"rows": color_valley, **_where}, width=235, height=230)
    _off = abs((_final + 180) % 360 - 180)
    _word = "the right way round" if _off < 90 else "the wrong way round"
    mo.vstack(
        [
            turned_start,
            mo.hstack([icp_picture, point_valley, color_plot], justify="start", align="end", gap=0.6),
            mo.md(rf"""
            The large dot is the button. ICP starts at {_a} degrees and ends at {_final:.0f} degrees, **{_word}**.
            Its cost fell from {_costs[0]:.2f} to {_costs[-1]:.2f} cm. The cost at the right pose is {point_cost(_model, _scan):.3f} cm,
            and at the half turn {point_cost(turned(_model, 180), _scan):.3f} cm.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _p, _k = measured()["pose"], measured()["kept"]
    _model = outline(0.3)
    _scan = scan_of(_model)
    _wide = outline(2.0)
    mo.md(rf"""
    **Analogy.** A ball rolls into the valley next to it. It never looks over the hill for a deeper one.

    **Do.** Predict first, then drag to check:

    1. Set $b = 0$ and drag $a$ from 0 to 180. At which angle does the end jump from the right pose to the half turn?
    2. Go back to $a = 135$ and drag $b$ to 2 cm. Does the clear bump help ICP?
    3. Compare the last two plots at 0 and at 180 degrees. Which cost tells the two poses apart?

    **Observe.** Up to 85 degrees ICP ends at the right pose. From 100 to 260 degrees it ends at the half turn, for every bump.
    With $b = 0.3$ cm the point cost is {point_cost(_model, _scan):.2f} cm at the right pose and {point_cost(turned(_model, 180), _scan):.2f} cm at the half turn.
    At 90 degrees it is {point_cost(turned(_model, 90), _scan):.1f} cm, a hill that ICP cannot cross (T1).
    A bump of 2 cm lifts the second valley to {point_cost(turned(_wide, 180), scan_of(_wide)):.2f} cm, and it is still a valley.
    The color cost has a dip at 180 degrees too, but the dip is not deep. It is {cost_terms(picture(0, 180), photo())[1]:.2f} there and {cost_terms(picture(0, 0), photo())[1]:.2f} at the right pose.

    That is the toy. The measurement used three things: a remote control, a mug and a stapler, with 40 starts each.
    One start in four had the right direction. The others were a half turn off or upside down.
    Before ICP, {_p["start"][0]} of 120 were the right way round, and after ICP {_p["ICP on depth points"][0]} of 120.
    The rows of the file show more: ICP kept the way round of the start in {_k} of 120 cases.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_valley = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_valley])
    return (check_valley,)


@app.cell(hide_code=True)
def _(check_valley, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_valley.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Draw every twin and compare it with the photo

    A twin is a wrong pose that looks almost right. The project lists them: the start, its half turn, and both of them upside down.
    If the footprint is nearly square, it adds the quarter turns.
    Then it draws each twin as the camera would see it, and compares the drawing with the photo. The field calls this render-and-compare.

    $$C = (1 - \text{IoU}) + w\,\frac{1 - r}{2} + \frac{\tilde d}{D/4}.$$

    - IoU compares the outlines (T2).
    - $r$ is the correlation of the colors in the common pixels. It is 1 for the same pattern, and a darker photo does not change it.
    - $\tilde d$ is the median depth error, and $D$ is the diagonal of the thing, both in cm. The term stops at 1.
    - $w$ is the weight of the color. The code uses 1.

    For example, an IoU of 0.8, $r = 0.5$, $\tilde d = 0.42$ cm and $D = 16.8$ cm give $C = 0.2 + 0.25 + 0.1 = 0.55$.

    The start is never exact. Below it is turned by $e$ and lifted by $h$, and all four twins inherit this error.
    The toy uses the sizes and colors of the test remote control. Predict before you drag: which twin costs least without the color?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    twins = mo.ui.anywidget(
        TangleLatex(
            latex=r"e = \note{ee}{\tangle{e}}^{\circ},\qquad h = \note{hh}{\tangle{h}}\ \text{cm},\qquad w = \note{ww}{\tangle{w}}",
            parameters={
                "e": {"value": 12, "min_value": 0, "max_value": 30, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "h": {"value": 0.4, "min_value": 0.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "w": {"value": 1.0, "min_value": 0.0, "max_value": 1.0, "step": 0.1, "digits": 1, "color": WEIGHT},
            },
            notes={"ee": "turn error", "hh": "height error", "ww": "weight of the color"},
            theme="light",
        )
    )
    return (twins,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, twins):
    _e, _h, _w = twins.values["e"], twins.values["h"], twins.values["w"]
    _names = ["right way round", "half turn", "upside down", "upside down, half turn"]
    _table = twin_table(_e, _h, _w)

    def _parts(name, degrees, flipped):
        blocks = [("body", 0.0, 8.0, 2.2, "#32343c")]
        if not flipped:
            blocks += [("button", 5.5, 1.2, 1.4, "#cd2d23"), ("label", -3.0, 3.0, 1.4, "#bebeb9")]
        for part, middle, long, wide, color in blocks:
            box = turned([(middle - long, -wide), (middle + long, -wide), (middle + long, wide), (middle - long, wide)], degrees)
            yield from ({"panel": name, "part": part, "x": float(x), "y": float(y), "color": color} for x, y in box)

    twin_pictures = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 5, marginRight: 5, marginBottom: 5, marginTop: 24,
            x: { domain: [-9.5, 9.5], axis: null }, y: { domain: [-7, 7], axis: null },
            fx: { domain: names, label: null, padding: 0.05, axis: "top" },
            marks: [
                Plot.frame({ stroke: "#cccccc" }),
                Plot.line(rows, { fx: "panel", x: "x", y: "y", z: "part", fill: "color", stroke: "none", curve: "linear-closed" }),
            ],
        })
        """,
        variables={"names": ["photo", *_names], "rows": [r for name, d, f in zip(["photo", *_names], (0, _e, _e + 180, _e, _e + 180), (0, 0, 0, 1, 1))
                                                         for r in _parts(name, d, f)]},
        width=720,
        height=125,
    )
    _rows = [{"twin": _names[i], "stage": s, "term": t, "c": float(_table[i, j, k])}
             for i in range(4) for j, s in enumerate(("as it stands", "after small moves")) for k, t in enumerate(("outline", "color", "depth"))]
    twin_bars = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 140, marginBottom: 38, marginRight: 20,
            x: { domain: [0, 2], label: "cost C", grid: true }, y: { domain: names, label: null },
            fx: { domain: ["as it stands", "after small moves"], label: null, padding: 0.08 },
            color: { legend: true, domain: ["outline", "color", "depth"], range: ["#147a68", "#a23b78", "#6f5cbd"] },
            marks: [Plot.barX(rows, { fx: "stage", y: "twin", x: "c", fill: "term", order: ["outline", "color", "depth"] }), Plot.ruleX([0])],
        })
        """,
        variables={"rows": _rows, "names": _names},
        width=720,
        height=190,
    )
    _sum = _table.sum(-1)
    _best, _next = np.argsort(_sum[:, 1])[:2]
    _gap = _sum[_next, 1] - _sum[_best, 1]
    _verdict = f"The cheapest one is **{_names[_best]}**, by {_gap:.2f}." if _gap > 0.05 else f"All four lie within {np.ptp(_sum[:, 1]):.2f}. **The cost cannot decide.**"
    mo.vstack(
        [
            twins,
            twin_pictures,
            twin_bars,
            mo.md(rf"""
            As it stands, the right twin costs {_sum[0, 0]:.2f} and its half turn {_sum[1, 0]:.2f}. After small moves they cost {_sum[0, 1]:.2f} and {_sum[1, 1]:.2f}.
            {_verdict}
            """),
        ],
        gap=0.5,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _far, _exact = twin_table(20, 0.4, 1.0).sum(-1), twin_table(0, 0.4, 1.0).sum(-1)
    _blind = twin_table(12, 0.4, 0.0).sum(-1)[:, 1]
    mo.md(rf"""
    **Analogy.** You put a jigsaw piece back. The shape fits in two directions, and the printed picture fits only in one.

    **Do.** Predict first, then drag to check:

    1. Drag $w$ to 0. What do the bars on the right do?
    2. Set $w = 1$ and drag $e$ from 0 to 20. Which bars on the left grow, and which bars on the right?

    **Observe.** Without the color all four twins end between {_blind.min():.2f} and {_blind.max():.2f}. With it, the right twin ends at {_far[0, 1]:.2f} and the half turn at {_far[1, 1]:.2f}.
    A turn error of 20 degrees lifts the right twin to {_far[0, 0]:.2f}. A half turn that sits exactly costs only {_exact[1, 0]:.2f}.
    So a cost can be lower for a wrong twin, only because the right one sits badly.
    For this reason the code first refines the three cheapest twins a little, and then chooses.
    A refinement that turns by more than 45 degrees would be a new guess, so the code stops there.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _m = measured()
    _label = {"start": "the start itself", "ICP on depth points": "ICP on the depth points", "ours, outline only": "outline only, five photos",
              "ours, 1 photo": "full cost, one photo", "ours": "full cost, five photos", "ours, choose before refine": "five photos, choose first, then refine",
              "ours, colour per channel": "five photos, color mean per channel", "upstream rules": "five photos, all rules of OpenReal2Sim"}
    pose_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 235, marginBottom: 38, marginRight: 30,
            x: { domain: [0, 1], label: "share of 120 starts that end the right way round, with 95 % interval", grid: true },
            y: { domain: rows.map(d => d.name), label: null },
            marks: [
                Plot.ruleX([0.25], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleY(rows, { y: "name", x1: "lo", x2: "hi", stroke: "#6f5cbd", strokeWidth: 3 }),
                Plot.dot(rows, { y: "name", x: "p", fill: "#6f5cbd", r: 5 }),
            ],
        })
        """,
        variables={"rows": [{"name": _label[k], "p": v[0] / 120, "lo": v[1][0], "hi": v[1][1]} for k, v in _m["pose"].items()]},
        width=700,
        height=260,
    )
    _table = "\n".join(f"            | {_label[k]} | {n} of 120 | {lo:.3f} to {hi:.3f} | {o[0]}, {o[1]}, {o[2]} | {mm:.1f} | {'0' if s == 0 else f'{s:.2g}'} |"
                       for k, (n, (lo, hi), o, mm, s) in _m["pose"].items())
    _p, _pairs = _m["pose"], _m["pairs"]
    mo.vstack(
        [
            mo.md(r"""
            ### The measurement: 120 starts in the simulator

            Each start has a turn error of 3 to 12 degrees and a small shift. MuJoCo drew the photos with light and shadow.
            The depth has noise and is 2 % too long, as from an imperfect depth network.
            The dashed line marks one in four, the share of right starts.
            """),
            pose_plot,
            mo.md(rf"""
            | Method | Right way round | 95 % interval | Remote control, mug, stapler, of 40 each | Median shift, mm | Seconds on one core |
            |:---|---:|:---|:---|---:|---:|
{_table}

            Render-and-compare with five photos finds the right way round in {_p["ours"][0]} of 120 cases, and with one photo in {_p["ours, 1 photo"][0]}.
            The same 120 starts ran with both. {_pairs[True, True]} were right with both, {_pairs[True, False]} only with five photos, and {_pairs[False, True]} only with one.
            That is too little to prove that five photos are better. Five photos cost five times as much time.

            Read three more rows:

            - Without color and depth the count falls to {_p["ours, outline only"][0]}. The remote control drops from 40 to {_p["ours, outline only"][2][0]} of 40.
            - If the code chooses first and refines later, {_p["ours, choose before refine"][0]} are right instead of {_p["ours"][0]}.
            - A color mean for each channel gives {_p["ours, colour per channel"][0]}, no clear difference. All upstream rules together, with another turning point too, give {_p["upstream rules"][0]}.

            The outline alone finds the best place, with a median shift of {_p["ours, outline only"][3]:.1f} mm. The depth term follows the 2 % error of the depth.
            If your depth has a wrong scale, correct the scale first.
            The stapler stays the hardest thing, with {_p["ours"][2][2]} of 40. It is long, and both ends look alike.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    check_twins = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_twins])
    return (check_twins,)


@app.cell(hide_code=True)
def _(check_twins, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_twins.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Which side carries it?

    The direction is right now, but the thing still leans by a few degrees. In a photo you hardly see it.
    To put it down flat, the code needs the side it should stand on. That side must carry the centre of mass (T3).
    [Mass and settling](08_physics_mass_settle.py), section 3, computes when a thing tips over an edge.

    OpenReal2Sim uses a quick rule. It takes the smallest box around the thing and finds the side of the box that looks down most.
    It turns the thing until this side is level. Our rule looks at the hull, the tightest shape around the thing without dents
    ([convex hulls](41_convex_hull_decomposition.py)). It takes the hull side that looks down most, if the centre of mass lies above it.

    The toy is a wedge in side view with the corners $(0, 0)$, $(6, 0)$ and $(x, 7)$ cm. The scan placed it 6 degrees too far to the right.
    The centre of mass of a triangle lies at the mean of its corners, here at $(6 + x)/3$ along the bottom.
    For $x = 10$ that is 5.33 cm, still left of the edge at 6 cm. Predict before you drag: at which $x$ does the bottom fail?
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    tip = mo.ui.anywidget(
        TangleLatex(
            latex=r"x = \note{xx}{\tangle{x}}\ \text{cm},\qquad \text{the bottom carries it if}\ \frac{6 + x}{3} < 6",
            parameters={"x": {"value": 10.0, "min_value": 6.5, "max_value": 15.0, "step": 0.1, "digits": 1, "color": STATE}},
            notes={"xx": "tip of the wedge"},
            theme="light",
        )
    )
    return (tip,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tip):
    _x = tip.values["x"]
    _start = wedge(_x, -6.0)
    _hull, _side = hull_face(_start)
    _box = box_face(_start)
    _poses = {"scan": _start, "box rule": put_down(_start, _box), "hull rule": put_down(_start, _hull)}
    _middle = {k: p - [p[:, 0].mean(), 0.0] for k, p in _poses.items()}
    wedge_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 35, marginBottom: 30, marginTop: 26, aspectRatio: 1,
            x: { domain: [-9.5, 9.5], axis: null }, y: { domain: [-0.8, 11], label: "cm", ticks: 5 },
            fx: { domain: ["scan", "box rule", "hull rule"], label: null, padding: 0.05 },
            marks: [
                Plot.rectY([{ a: -9.5, b: 9.5 }], { x1: "a", x2: "b", y1: -0.8, y2: 0, fill: "#b9a27f", fillOpacity: 0.6 }),
                Plot.line(rows, { fx: "pose", x: "x", y: "y", fill: "#246bce", fillOpacity: 0.25, stroke: "#246bce", curve: "linear-closed" }),
                Plot.ruleX(centre, { fx: "pose", x: "x", y1: 0, y2: "y", stroke: "#a23b78", strokeDasharray: "4,3" }),
                Plot.dot(centre, { fx: "pose", x: "x", y: "y", fill: "#a23b78", r: 5 }),
            ],
        })
        """,
        variables={"rows": [{"pose": k, "x": float(x), "y": float(y)} for k, p in _middle.items() for x, y in p],
                   "centre": [{"pose": k, "x": float(p[:, 0].mean()), "y": float(p[:, 1].mean())} for k, p in _middle.items()]},
        width=700,
        height=200,
    )
    _names = ("its bottom", "its right side")
    mo.vstack(
        [
            tip,
            wedge_plot,
            mo.md(rf"""
            The dot is the centre of mass, and the dashed line is its plumb line. The centre lies at {(6 + _x) / 3:.2f} cm, and the edge at 6 cm.
            The hull rule turns the wedge by {abs(_hull):.0f} degrees onto **{_names[_side]}**, and it {'stands' if stands(_poses['hull rule']) else 'falls'}.
            The box rule turns it by {abs(_box):.0f} degrees onto a corner, and it {'stands' if stands(_poses['box rule']) else 'falls'}.
            """),
        ],
        gap=0.5,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _ten = wedge(10.0, -6.0)
    mo.md(rf"""
    **Analogy.** A ladder stands while your weight is between its feet. Lean out past one foot, and it tips.

    **Do.** Predict first, then drag to check:

    1. Drag $x$ from 10 to 13. When does the hull rule change the side?
    2. Look at the box rule in the middle for any $x$. Which side of the box did it make level?

    **Observe.** Below $x = 12$ cm the plumb line hits the bottom, and the hull rule undoes the 6 degrees. Above 12 cm the bottom cannot carry it.
    The hull rule then lays the wedge on its right side. The smallest box follows the long upper side of the wedge.
    So at $x = 10$ the box rule turns by {abs(box_face(_ten)):.0f} degrees and leaves the wedge on a corner.

    On a box or a can both rules agree, because these stand on a side of their smallest box.
    The code ignores hull sides with less than 3 % of the surface. If the turn would be above 45 degrees, it only moves the thing to contact.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_side = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_side])
    return (check_side,)


@app.cell(hide_code=True)
def _(check_side, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_side.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Down to contact, before the clock starts

    The gap $g$ is the height of the lowest point above the table. A positive gap means air, a negative one means overlap.
    Take a block of 5 cm. The scan puts its centre $z$ too high and tilts it by $\theta$. The lowest corner then gives

    $$g = z + c\,(1 - \cos\theta) - c\,\sin\theta .$$

    Here $c = 25$ mm is half of its side. With $z = 0$ and $\theta = 10$ degrees, $g = 0.38 - 4.34 = -3.96$ mm.
    So the tilt alone pushes a corner into the table.

    In the air the block falls (T4). Inside the table the simulator pushes back like a stiff spring with a damper.
    [Soft contact](40_mujoco_soft_contact.py) derives this spring. We use the settings of our exporter.
    Then a point that starts $p$ mm deep has the speed $v = p/(8\ \text{ms})$ after one time step of 2 ms. For $p = 10$ mm that is 1.25 m/s.
    A throw with 1.25 m/s rises by $v^2/(2 \cdot 9.81) = 0.08$ m (T4).

    The plot shows the height of the lowest point in a toy: one point mass, one contact, no rotation.
    One block starts 10 mm in the table, another 10 mm in the air. Predict before you drag: which one moves further?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    block = mo.ui.anywidget(
        TangleLatex(
            latex=r"z = \note{zz}{\tangle{z}}\ \text{mm},\qquad \theta = \note{tt}{\tangle{t}}^{\circ}",
            parameters={
                "z": {"value": -10, "min_value": -20, "max_value": 20, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "t": {"value": 0, "min_value": 0, "max_value": 15, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={"zz": "height error", "tt": "tilt"},
            theme="light",
        )
    )
    return (block,)


@app.cell(hide_code=True)
def _(ObservablePlot, block, mo):
    _z, _t = block.values["z"], block.values["t"]
    _gap = gap_of_block(_z, _t)
    _path = first_half_second(_gap)
    _corners = turned([(-25, -25), (25, -25), (25, 25), (-25, 25)], -_t) + [0, 25 + _z]
    block_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginBottom: 36, aspectRatio: 1,
            x: { domain: [-45, 45], label: "mm", ticks: 5 }, y: { domain: [-30, 80], label: "start, side view, mm", ticks: 5 },
            marks: [
                Plot.line(rows, { x: "x", y: "y", fill: "#246bce", fillOpacity: 0.3, stroke: "#246bce", curve: "linear-closed" }),
                Plot.rectY([{ a: -45, b: 45 }], { x1: "a", x2: "b", y1: -30, y2: 0, fill: "#b9a27f", fillOpacity: 0.6 }),
            ],
        })
        """,
        variables={"rows": [{"x": float(x), "y": float(y)} for x, y in _corners]},
        width=250,
        height=280,
    )
    jump_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 38,
            x: { domain: [0, 0.5], label: "seconds" }, y: { domain: [-30, top], label: "height of the lowest point, mm", grid: true },
            marks: [
                Plot.rectY([{ a: 0, b: 0.5 }], { x1: "a", x2: "b", y1: -30, y2: 0, fill: "#b9a27f", fillOpacity: 0.6 }),
                Plot.line(rows, { x: "s", y: "h", stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": [{"s": i * 0.002, "h": float(v)} for i, v in enumerate(_path)], "top": float(max(40.0, 1.1 * _path.max()))},
        width=430,
        height=280,
    )
    _cell = lambda r: f"| {r[0]} | {r[1]:.1f} | " + ("the table throws it | " if r[2] is None else f"{r[2]:.0f} degrees, {r[3]:.1f} mm | ") + ("yes |" if r[4] else "no |")
    _rows = "\n".join("            " + _cell(r) for r in verdicts(_z, _t))
    _what = (f"The table pushes the block out, and it jumps {_path.max():.0f} mm high." if _gap < -0.5 and _path.max() > 0.5 else
             f"The block falls and lands with {math.sqrt(2 * 9.81 * _gap / 1000):.2f} m/s." if _gap > 0.5 else "The block almost touches the table.")
    mo.vstack(
        [
            block,
            mo.hstack([block_plot, jump_plot], justify="start", gap=1),
            mo.md(rf"""
            The gap is {_gap:.1f} mm. {_what} Four repairs, applied to this toy block before the start:

            | Repair | Gap at the start, mm | Then it moves by | Holds still? |
            |:---|---:|:---|:---|
{_rows}
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _up = first_half_second(-10.0).max()
    mo.md(rf"""
    **Analogy.** Hold a cork under water and let go. It does not stay where you held it, it shoots up.

    **Do.** Predict first, then drag to check:

    1. Drag $z$ from $-10$ to 10 with $\theta = 0$. Compare the two paths.
    2. Set $z = 0$ and drag $\theta$ to 10. Why does "move to contact, no turn" fail now?
    3. Set $\theta = 0$ and drag $z$ from 9 to 12. Which repair gives up, and at which gap?

    **Observe.** From 10 mm inside, the block jumps {_up:.0f} mm high. From 10 mm in the air it only falls by 10 mm, with 0.44 m/s at the end.
    At $\theta = 10$ the shift to contact is not enough. The block still leans on one corner and rocks back by 10 degrees.
    Above 10 mm the gap rule leaves the block in the air. That gap is a fifth of its height.

    "Holds still" uses the limits of the [settle test](43_settle_test.py), five seconds of physics without a robot.
    A thing may start at most 2 mm inside another. It may shift by 5 mm and turn by 3 degrees.
    The lesson [drop test](../../physical_ai/lesson04_drop_test/README.md) uses a fall in the same way, to check a stage before a robot enters it.

    What is the gap rule for? A book on a box floats above the table, and it belongs there. So a large gap can be right.
    The upstream rule leaves everything that floats by more than a fifth of its height. For a flat thing that is only a few millimetres.
    Our plugin asks a second question: does another thing lie below? If not, the thing drops by up to 5 cm.
    Both rules leave a gap of 0.5 mm, so nothing starts inside the table.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_block = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_block])
    return (check_block,)


@app.cell(hide_code=True)
def _(check_block, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_block.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _r = measured()["rest"]
    _label = {"no repair": "none", "lift out of the table only": "move to contact, no turn",
              "rest, box face, gap rule (upstream)": "turn and drop, box side, gap rule (upstream)",
              "rest, hull face, gap rule": "turn and drop, hull side, gap rule", "rest, hull face, neighbour rule": "turn and drop, hull side, neighbour rule"}
    _table = "\n".join(f"    | {_label[k]} | {n} of 100 | {lo:.3f} to {hi:.3f} | {things} of 400 | {mm:.1f} |" for k, (n, (lo, hi), things, mm) in _r.items())
    _touch, _gap_rule = _r["lift out of the table only"], _r["rest, hull face, gap rule"]
    mo.md(rf"""
    ## 5. The measurement: 100 disturbed scenes

    The script takes a synthetic table with a tea tin, a mug, a box and a block, all in their true poses.
    It tilts each thing by up to 15 degrees, moves its height by up to 20 mm, and shifts it by up to 5 mm. Then MuJoCo runs for 5 seconds.
    A scene holds still if all four things do.

    | Repair | Scenes that hold still | 95 % interval | Things that hold still | Median of the largest shift, mm |
    |:---|---:|:---|---:|---:|
{_table}

    Without a repair no scene survives, and in half of them something moves by more than {math.floor(_r["no repair"][3])} mm.
    The shift to contact stops the throwing, but the tilt stays. It saves {_touch[2]} of 400 things and no whole scene.
    We can explain that. The tilt is equally likely everywhere from 0 to 15 degrees, and the limit is 3 degrees.
    So about one thing in five passes at best. For all four things of a scene the chance is then about $0.2^4 = 0.0016$.

    With the turn, {_gap_rule[0]} of 100 scenes hold still. In each of the other {100 - _gap_rule[0]} exactly one thing failed.
    The gap rule leaves a thing in the air if its gap is above a fifth of its height. The neighbour rule brings all 400 down.
    The box side and the hull side give the same counts, because a box and a can stand on a side of their smallest box.

    100 of 100 does not mean that the rule never fails. The 95 % interval starts at {_r["rest, hull face, neighbour rule"][1][0]:.3f} ([intervals](../learning/04_success_rate_intervals.py)).
    The limits of this result:

    - All tables are flat and level. A bowl or a sloped shelf is no table for this code.
    - A thing on top of another thing keeps its pose if its gap is large. The code does not level stacks.
    - All scenes come from one synthetic table with four things, and the errors are random numbers from us.
    - Holding still is no proof of the right pose. A thing can rest perfectly in the wrong place.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why ICP never climbs": mo.md(r"""
            One round has two parts. First, each point gets the nearest scanned point as its partner. No other partner is closer, so the sum of the squared distances cannot rise.
            Second, the model makes the move that gives the smallest sum for these pairs. Not moving is one of the choices, so again the sum cannot rise.

            Between the two valleys lies a hill at 90 degrees. To cross it, a round would have to raise the cost.
            `test_icp_ends_in_the_valley_of_its_start` checks this for six noise seeds, three bumps and nine starts.
            """),
            "Derivation: the speed after one step in the table": mo.md(r"""
            MuJoCo gives a contact the acceleration of a spring with the stiffness $k = d/(d_w \tau)^2$, times the impedance $d$.
            Our exporter sets $\tau = 4$ ms, and both $d$ and $d_w$ are 0.95 below a depth of 1 mm.
            So at the depth $p$ the push is $d\,k\,p = p\,\frac{0.95^2}{0.95^2\,\tau^2} = p/\tau^2$.
            One step lasts $\Delta t = 2$ ms, half of $\tau$. The speed after it is $\Delta t\,p/\tau^2 = p/(2\tau) = p/(8\ \text{ms})$.

            Gravity takes a small part of it. `test_gap_and_throw` compares the formula with the step-by-step path of the toy.
            """),
            "Derivation: how far the block rocks": mo.md(r"""
            The tilted block touches the table with one corner. It turns about this corner until its bottom lies flat.
            The centre is $\sqrt{2} \cdot 25 = 35.4$ mm away from the corner. A turn by $\theta$ moves it by $2 \cdot 35.4 \cdot \sin(\theta/2)$ mm.
            For 10 degrees that is 6.2 mm, above the limit of 5 mm. The table in section 4 adds the 0.5 mm of clearance. The turn limit of 3 degrees is stricter here.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. For your own scan

    | Your model comes from | What to switch on | Reason |
    |:---|:---|:---|
    | A mesh network or a CAD library with a guessed pose | `twins: true` in `assets.rest` | The direction is a guess, and the photos can check it |
    | A tool that knows the direction and errs by a few degrees | `assets.rest` as it is | Only the tilt and the gap need a repair |
    | A gray mesh without colors | Look at each thing yourself | Only outline and depth are left, and they cannot see the button |
    | Carving from masks, down to the table | Nothing | The bottom is already flat at the height of the table |

    The step writes `rest_report.json` with the gap, the turn and the action for each thing.
    Read it if a thing has the action `left`: the code did not move it, and you decide.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 7. Teach back

            **Teach back.** Your scanned stapler fits the depth points with an error of one millimetre. In the simulator it jumps off the table.
            Explain to a friend why the small error proves neither the direction nor the rest. Which two checks do you add?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The points of the half turn fit almost as well, so the error does not see the direction. Draw both twins and compare their colors with the photo.
            One millimetre is also an average. A small tilt can push one corner several millimetres into the table, and the contact throws the stapler.
            Turn the side that carries it flat, and move it to contact before the clock starts. Then run the settle test.
            """)}),
            mo.md(r"""
            **Gap check.** If you cannot say why ICP stays at the half turn, reread section 1 or [ICP](../robotics/12_icp_procrustes.py).
            If the jump did not come to mind, reread section 4. The next step after the rest is the [settle test](43_settle_test.py).
            For the drawing of a mesh with depth, see [Which surface is in front?](../perception/03_visibility_z_buffer.py).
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
