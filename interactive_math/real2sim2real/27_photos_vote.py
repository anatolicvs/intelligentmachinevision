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
    import itertools
    import math

    import numpy as np


@app.function
def measured_votes():
    """Two tables that went through segment.florence_sam2 and assets.hull_visible: photos, names, things, depth errors, points.

    Source: real2sim2real/results/mipnerf360_counter_scene.json (the scene "counter" of Mip-NeRF 360, a public set of real photos)
    Source: real2sim2real/results/openarm_video_synthetic.json (rendered film of a table)
    depth: median error against the points of COLMAP, |log(depth / COLMAP depth)|: (depth from the 3D Gaussians, depth from the network).
    points: name -> (points from all masks, points after the vote and the filters behind it). At most 200,000 points are drawn for the vote.
    """
    return {
        "counter": {"photos": 240, "names": 6, "fewest": 240, "things": 4, "left_out": 2, "depth": (0.0183, 0.0561),
                    "points": {"kitchen counter": (11768135, 95141), "fruit bowl": (4019242, 76732),
                               "tin can": (990302, 22455), "white candle": (796782, 104926)}},
        "film": {"photos": 60, "names": 5, "fewest": 60, "things": 5, "left_out": 0, "depth": (0.0136, 0.0261)},
    }


@app.function
def arc_cameras(n, arc=200, distance=0.8):
    """n cameras on an arc in front of the table, all looking at the middle: places (n, 2) in metres, directions (n,)."""
    a = np.radians(-90 + np.linspace(-arc / 2, arc / 2, n))
    places = distance * np.stack([np.cos(a), np.sin(a)], -1)
    return places, a + math.pi


@app.function
def pixel_and_depth(points, places, directions, focal=300.0):
    """For points (p, 2) and cameras (n,): sideways pixel from the middle of the photo and depth along the view, both (p, n)."""
    way = points[:, None] - places[None]
    c, s = np.cos(directions), np.sin(directions)
    z = way[..., 0] * c + way[..., 1] * s
    right = way[..., 0] * s - way[..., 1] * c
    return focal * right / np.where(z > 1e-9, z, np.inf), z


@app.function
def boxes_in_photos(n, wrong, seed=0, noise_px=2.0):
    """The toy of section 1: the left and right edge of one box for each photo, (n, 2) in pixels, and which boxes are wrong.

    The cup stands at (0, 0). A wrong box holds the other cup at (0.22, 0.10). Both have a radius of 4 cm.
    """
    places, directions = arc_cameras(n)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    bad = np.zeros(n, bool)
    bad[order[: min(wrong, n)]] = True
    u, z = pixel_and_depth(np.array([[0.0, 0.0], [0.22, 0.10]]), places, directions)
    k = bad.astype(int)
    middle, half = u[k, np.arange(n)], 300 * 0.04 / z[k, np.arange(n)]
    return np.stack([middle - half, middle + half], -1) + noise_px * rng.standard_normal((n, 2)), bad


@app.function
def sight_directions(boxes, directions, focal=300.0):
    """The direction of the line of sight through the middle of each box, as unit vectors (n, 2)."""
    a = directions - np.arctan(boxes.mean(1) / focal)
    return np.stack([np.cos(a), np.sin(a)], -1)


@app.function
def meeting_point(places, sights):
    """The point with the smallest sum of squared distances to the lines (least squares)."""
    m = np.eye(2) - sights[:, :, None] * sights[:, None, :]
    return np.linalg.solve(m.sum(0), (m @ places[:, :, None]).sum(0))[:, 0]


@app.function
def place_by_agreement(places, directions, boxes):
    """Try every pair of boxes, keep the meeting point that lies in the middle half of the most boxes, then use these boxes.

    Returns the place and the boxes that agree.
    """
    sights, best = sight_directions(boxes, directions), np.zeros(len(boxes), bool)
    pairs = np.array(list(itertools.combinations(range(len(boxes)), 2)))
    p = np.array([meeting_point(places[q], sights[q]) for q in pairs])
    u, z = pixel_and_depth(p, places, directions)
    fits = (z > 0) & (np.abs(2 * u - boxes.sum(1)) < 0.5 * (boxes[:, 1] - boxes[:, 0]))
    best = fits[fits.sum(1).argmax()]
    return meeting_point(places[best], sights[best]), best


@app.function
def table_photos(n, clutter=True, seed=0):
    """The toy of section 2: n photos of a cup from above, 321 pixels each. Depth (n, 321) in metres, and what each pixel shows.

    0: the room, 1: the cup (a circle of 4 cm radius at the origin), 2: a box of 24 x 7 cm that stands 2 cm in front of the cup.
    The depth has a noise of 6 mm. A pixel on an edge mixes the depths of both sides.
    """
    places, directions = arc_cameras(n)
    slope = (np.arange(321) - 160) / 300
    angle = directions[:, None] - np.arctan(slope)
    dx, dy = np.cos(angle), np.sin(angle)
    ox, oy = places[:, :1], places[:, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.minimum((np.copysign(1.5, dx) - ox) / dx, (np.copysign(1.5, dy) - oy) / dy)
        x1, x2, y1, y2 = (-0.12 - ox) / dx, (0.12 - ox) / dx, (-0.13 - oy) / dy, (-0.06 - oy) / dy
    label = np.zeros(t.shape, int)
    b = ox * dx + oy * dy
    q = b * b - (ox**2 + oy**2 - 0.04**2)
    cup = np.where(q > 0, -b - np.sqrt(np.maximum(q, 0)), np.inf)
    label[cup < t], t = 1, np.minimum(t, cup)
    if clutter:
        near = np.maximum(np.minimum(x1, x2), np.minimum(y1, y2))
        far = np.minimum(np.maximum(x1, x2), np.maximum(y1, y2))
        box = np.where((near < far) & (near > 0), near, np.inf)
        label[box < t], t = 2, np.minimum(t, box)
    z = t * np.cos(np.arctan(slope))
    rng = np.random.default_rng(seed)
    depth = z + 0.006 * rng.standard_normal(z.shape)
    mix = rng.uniform(0, 0.5, z.shape)
    right = np.zeros(z.shape, bool)
    right[:, :-1] = label[:, 1:] != label[:, :-1]
    left = np.roll(right, 1, 1) & ~right
    depth = np.where(right, z + mix * (np.roll(z, -1, 1) - z), np.where(left, z + mix * (np.roll(z, 1, 1) - z), depth))
    return depth, label


@app.function
def cup_candidates(depth, label):
    """Each cup pixel of each photo becomes a point, by its depth. (points (p, 2), which of them lie within 1.5 cm of the real cup)."""
    places, directions = arc_cameras(len(depth))
    v, k = np.nonzero(label == 1)
    z, c, s = depth[v, k], np.cos(directions[v]), np.sin(directions[v])
    side = z * (k - 160) / 300
    points = places[v] + np.stack([c * z + s * side, s * z - c * side], -1)
    return points, np.abs(np.hypot(points[:, 0], points[:, 1]) - 0.04) < 0.015


@app.function
def look_up(points, depth, label):
    """For each point and photo: z - D in metres (the point's depth minus the depth of the photo there), what the photo shows, inside the photo."""
    places, directions = arc_cameras(len(depth))
    u, z = pixel_and_depth(points, places, directions)
    k = np.round(u + 160).astype(int)
    ok = (z > 1e-3) & (k >= 0) & (k < 321)
    k, v = np.clip(k, 0, 320), np.arange(len(depth))
    return z - depth[v, k], label[v, k], ok


@app.function
def votes_of(gap, shown, ok, tol_m=None):
    """The vote of each photo on each point: 1 in, -1 out, 0 no vote. tol_m None: every photo votes, else only photos that see the point."""
    if tol_m is None:
        return np.where(ok, np.where(shown == 1, 1, -1), 0)
    surface = np.abs(gap) <= tol_m
    return np.where(ok & surface & (shown == 1), 1, np.where(ok & (surface | (gap < -tol_m)), -1, 0))


@app.function
def kept(votes, share):
    """A point stays if at least 3 photos vote on it and at least `share` of the votes say "in"."""
    return ((votes != 0).sum(1) >= 3) & ((votes > 0).sum(1) >= share * (votes != 0).sum(1))


@app.function
def vote_counts(n, tol_cm=3.0, share=0.5, clutter=True, seed=0):
    """(points on the cup, points beside it, kept on and beside by every photo, kept on and beside by photos that see the point)."""
    depth, label = table_photos(n, clutter, seed)
    points, right = cup_candidates(depth, label)
    look = look_up(points, depth, label)
    a, b = kept(votes_of(*look), share), kept(votes_of(*look, tol_cm / 100), share)
    return tuple(int(v.sum()) for v in (right, ~right, a & right, a & ~right, b & right, b & ~right))


@app.function
def hollow_floor(x, width, depth, angle_deg):
    """How deep you see into a cup at the place x (0 is the middle), with cameras on both sides at this height angle. All in cm."""
    return np.minimum(depth, math.tan(math.radians(angle_deg)) * (width / 2 + np.abs(x)))


@app.function
def hollow_seen(width, depth, angle_deg):
    """The share of the hollow, in the cut through the middle, that some camera looks into. Closed form."""
    t, half = math.tan(math.radians(angle_deg)), width / 2
    if t == 0:
        return 0.0
    full = min(max(depth / t - half, 0.0), half)  # from this |x| on, you see the bottom
    return float(2 * (t * (half * full + full**2 / 2) + depth * (half - full)) / (width * depth))


@app.function
def piece_table(merged, cup, photos=12, saucer=120, box=90):
    """The toy of section 4: L[cell, photo] is the number of the piece that covers the cell. In `merged` photos cup and saucer are one piece."""
    thing = np.repeat([0, 1, 2], (cup, saucer, box))
    pieces, photo_of = np.zeros((len(thing), photos), int), []
    for v in range(photos):
        for group in ([(0, 1), (2,)] if v < merged else [(0,), (1,), (2,)]):
            photo_of.append(v)
            pieces[np.isin(thing, group), v] = len(photo_of)
    return thing, pieces, np.array(photo_of)


@app.function
def lies_inside(pieces, photo_of):
    """I[p, q] is 1 if at least 75 % of the cells of piece p, that the photo of q sees, are in piece q."""
    cell_in = np.stack([(pieces == p + 1).any(1) for p in range(len(photo_of))], 1).astype(float)
    size, seen = cell_in.sum(0), (cell_in.T @ (pieces != 0).astype(float))[:, photo_of]
    both = cell_in.T @ cell_in
    return cell_in, ((both > 0) & (both >= 0.75 * seen) & (seen >= np.maximum(15, 0.3 * size[:, None]))).astype(float)


@app.function
def join_pieces(pieces, photo_of, consensus=0.8):
    """Join the pieces of all photos into things, by the rules of `agree` in real2sim2real/scan_assets.py. The thing of each cell, -1: none."""
    cell_in, inside = lies_inside(pieces, photo_of)
    has = np.eye(pieces.shape[1])[photo_of]
    group, ask = np.arange(len(photo_of)), (inside @ has > 0).astype(float)
    for witnesses in (20, 12, 8, 5, 3, 2):
        photos, together = ask @ ask.T, inside @ inside.T
        link = (photos >= witnesses) & (together >= consensus * photos)
        new, old = np.arange(len(link)), None
        while old is None or (new != old).any():
            old, new = new, np.where(link | np.eye(len(link), dtype=bool), new, len(link)).min(1)
        _, new = np.unique(new, return_inverse=True)
        g = np.eye(new.max() + 1)[new].T
        inside, group = (g @ inside > 0).astype(float), new[group]
        ask = (inside @ has > 0).astype(float)
    vote = cell_in @ np.eye(group.max() + 1)[group]
    return np.where(vote.max(1) >= 0.4 * cell_in.sum(1), vote.argmax(1), -1)


@app.function
def things_found(merged, cup):
    """(number of things, cup and saucer are one thing) for a table of the toy."""
    thing, pieces, photo_of = piece_table(merged, cup)
    own = join_pieces(pieces, photo_of)
    return len(set(own[own >= 0].tolist())), bool(own[0] == own[thing == 1][0])


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does one box in one photo tell about the place of a thing?",
         "Its direction, and no distance. A second photo from another side gives a second line, and the lines meet at the thing."),
        ("A few boxes hold the wrong thing. How do you still find the right place?",
         "Try pairs of lines. Keep the point that lies in the middle of the most boxes, and use only these boxes."),
        ("Why does the rule \"inside the mask in most photos\" fail on a crowded table?",
         "Photos that cannot see the point vote too. Their mask shows the thing in front, so they say no."),
        ("A photo has the depth D where a point has the depth z. When does the photo get no vote?",
         "If z is larger than D plus the tolerance. The point is then hidden behind the surface."),
        ("What can outlines never show, from no side?",
         "The hollow of a cup. Its wall or its bottom fills the outline there. Only a depth from above looks in."),
        ("Pieces from many photos have no names. When are two of them the same thing?",
         "If at least 80 % of the photos that see both put both into one piece."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A pixel is a direction",
         "A pixel fixes the direction of its line of sight, and no distance."),
        ("T2", "Sight ends at a surface",
         "A line of sight ends at the first opaque surface that it meets."),
        ("T3", "Two lines meet once",
         "Two lines in a plane that are not parallel meet in exactly one point."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "Lines meet at the thing", ["T1", "T3"]),
        ("V", "Only photos that see vote", ["M", "T2"]),
        ("H", "Outlines hide a hollow", ["V", "T2"]),
        ("J", "Pieces that agree are joined", ["V"]),
        ("G", "From photos to separate things", ["H", "J"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "What does a mask of a cup in one photo hold?",
         "All pixels that show the cup", ["All pixels inside a box", "The depth of the cup"],
         "A mask marks single pixels, and a box marks a rectangle. If this was new, read [Segmentation](06_segmentation_masks.py), sections 1 and 2."),
        ("footing", "You know a pixel and its depth, and where the camera stood. What do you get?",
         "One point in the room", ["A line in the room", "The size of the thing"],
         "The pixel gives the direction, and the depth gives the distance. If this was new, read [Rays and depth](../perception/02_rays_and_depth.py)."),
        (1, "One photo has a box around a bottle. What do you know about the place of the bottle?",
         "It is somewhere in a cone", ["It is at one single point", "It is 1 m from the camera"],
         "The box fixes the direction and no distance (T1). A small bottle nearby fills the same box as a large one far away."),
        (1, "16 boxes, and 4 of them hold another cup. You take the point nearest to all 16 lines. Where is it?",
         "Between the two cups", ["At the right cup", "At the other cup"],
         "Every line pulls, the wrong ones too. In the toy the result is 6.6 cm away from the right cup."),
        (2, "A box hides the cup in a photo. What does the rule \"every photo votes\" count there, for a point on the cup?",
         "A vote against the point", ["A vote for the point", "No vote on the point"],
         "The pixel shows the box in front, so the point is outside the mask of the cup."),
        (2, "A photo has a depth of 1.20 m at a pixel. A point lies there at 0.90 m. What does the photo say?",
         "The place is empty", ["The point is hidden", "Nothing about it"],
         "The camera looks 30 cm past the point. So nothing opaque can be there (T2), and the vote is \"out\"."),
        (3, "You take outlines of a cup from every side, from above too. What do they say about the hollow?",
         "It looks filled", ["It looks empty", "It looks half filled"],
         "Every line of sight through the hollow ends at the wall or at the bottom. So its pixel shows the cup."),
        (4, "Photo 1 cuts out piece 3, photo 2 cuts out piece 7. How do you see that both are the same cup?",
         "They cover the same points", ["They have equal colors", "They have equal numbers"],
         "The numbers start anew in each photo. The 3D points under the pieces are the common ground."),
        (4, "Cup and saucer are one piece in 1 of 12 photos, and two pieces in the others. What does the rule give?",
         "Two separate things", ["One joined thing", "Three separate things"],
         "One photo is no evidence: the rule asks for at least 2 photos. The other 11 separate them."),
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
def test_numbers_that_the_text_quotes():
    m = measured_votes()
    assert all(k["fewest"] == k["photos"] and k["things"] + k["left_out"] == k["names"] for k in m.values())
    # Depth of the 3D Gaussians below the tolerance of 4 %, depth of the network above it (counter).
    assert m["counter"]["depth"][0] < 0.04 < m["counter"]["depth"][1]
    assert max(m["film"]["depth"]) < 0.04
    share = {k: b / min(a, 200_000) for k, (a, b) in m["counter"]["points"].items()}
    assert [round(100 * v) for v in share.values()] == [48, 38, 11, 52]
    # The toys.
    places, directions = arc_cameras(16)
    boxes, _ = boxes_in_photos(16, 4)
    assert round(100 * float(np.hypot(*meeting_point(places, sight_directions(boxes, directions)))), 1) == 6.6
    assert things_found(1, 80) == (3, False) and things_found(1, 40) == (3, False)


@app.function
def test_meeting_point_against_a_search():
    # Second way: a fine grid around the answer has no point with a smaller sum of squared distances.
    for seed in range(5):
        places, directions = arc_cameras(10)
        boxes, _ = boxes_in_photos(10, 3, seed)
        d = sight_directions(boxes, directions)
        p = meeting_point(places, d)

        def cost(q):
            way = q - places
            return np.sum((way[:, 0] * d[:, 1] - way[:, 1] * d[:, 0]) ** 2)

        best = min(cost(p + [x, y]) for x in np.linspace(-0.05, 0.05, 21) for y in np.linspace(-0.05, 0.05, 21))
        assert cost(p) <= best + 1e-15
    # The worked example of the text: a camera below and a camera on the left meet at (0, 0).
    assert np.allclose(meeting_point(np.array([[0.0, -1.0], [-1.0, 0.0]]), np.array([[0.0, 1.0], [1.0, 0.0]])), 0)


@app.function
def test_agreement_survives_wrong_boxes():
    places, directions = arc_cameras(16)
    for seed in range(8):
        for wrong in range(7):
            boxes, bad = boxes_in_photos(16, wrong, seed)
            place, used = place_by_agreement(places, directions, boxes)
            assert np.hypot(*place) < 0.01 and (~bad & used).sum() >= 9
        for wrong in (10, 12):  # now the other cup has the majority
            place, _ = place_by_agreement(places, directions, boxes_in_photos(16, wrong, seed)[0])
            assert np.hypot(*(place - [0.22, 0.10])) < 0.01


@app.function
def test_photos_against_walking_along_the_rays():
    # Second way: walk along each ray in steps of 1 mm until a step lies inside something.
    places, directions = arc_cameras(6)
    for clutter in (True, False):
        depth, label = table_photos(6, clutter)
        for v in range(6):
            for k in range(3, 321, 37):
                slope = (k - 160) / 300
                a = directions[v] - math.atan(slope)
                walk = places[v] + np.arange(0, 4, 0.001)[:, None] * [math.cos(a), math.sin(a)]
                cup = np.hypot(walk[:, 0], walk[:, 1]) < 0.04
                box = clutter & (np.abs(walk[:, 0]) < 0.12) & (np.abs(walk[:, 1] + 0.095) < 0.035)
                room = np.abs(walk).max(1) > 1.5
                first = int(np.argmax(cup | box | room))
                shown = 1 if cup[first] else 2 if box[first] else 0
                if (label[v, max(k - 1, 0) : k + 2] == shown).all():  # not on an edge
                    assert abs(first * 0.001 * math.cos(math.atan(slope)) - depth[v, k]) < 0.04
                else:
                    assert shown in label[v, max(k - 1, 0) : k + 2]


@app.function
def test_votes_against_a_slow_loop():
    depth, label = table_photos(12)
    points, _ = cup_candidates(depth, label)
    look = look_up(points, depth, label)
    fast, every = kept(votes_of(*look, 0.03), 0.5), kept(votes_of(*look), 0.5)
    for p in range(0, len(points), 5):
        yes = no = plain_yes = plain_no = 0
        for v in range(12):
            gap, shown, ok = look[0][p, v], look[1][p, v], look[2][p, v]
            if not ok:
                continue
            plain_yes, plain_no = plain_yes + (shown == 1), plain_no + (shown != 1)
            if gap > 0.03:
                continue  # hidden
            if gap < -0.03 or shown != 1:
                no += 1
            else:
                yes += 1
        assert fast[p] == (yes + no >= 3 and yes >= 0.5 * (yes + no))
        assert every[p] == (plain_yes + plain_no >= 3 and plain_yes >= 0.5 * (plain_yes + plain_no))


@app.function
def test_the_two_rules():
    for seed in range(5):
        right, _, plain, _, seeing, _ = vote_counts(24, seed=seed)
        assert plain < 0.05 * right and seeing > 0.9 * right
        right, _, plain, _, seeing, _ = vote_counts(24, clutter=False, seed=seed)
        assert min(plain, seeing) > 0.9 * right
        right, _, _, _, small, _ = vote_counts(24, tol_cm=0.5, seed=seed)
        large = vote_counts(24, tol_cm=30, seed=seed)[4]
        assert small < 0.75 * right and large < 0.05 * right


@app.function
def test_hollow_against_rays():
    # Second way: from many places in the hollow, is the line to the camera above the rim? Parallel lines, cameras on both sides.
    rng = np.random.default_rng(0)
    for width, depth, angle in ((7, 10, 45), (7, 10, 20), (12, 4, 60), (3, 14, 70)):
        x, z = rng.uniform(-width / 2, width / 2, 40_000), rng.uniform(0, depth, 40_000)
        rise = math.tan(math.radians(angle))
        seen = (rise * (width / 2 + x) >= z) | (rise * (width / 2 - x) >= z)  # height gained up to the rim
        assert abs(seen.mean() - hollow_seen(width, depth, angle)) < 0.012  # 4 standard errors are 0.010
        assert np.array_equal(seen, z <= hollow_floor(x, width, depth, angle))
    assert abs(hollow_seen(7, 10, 45) - 0.525) < 1e-12 and hollow_seen(7, 10, 0) == 0
    # A line through a place in the hollow goes down on one side, so it hits the wall or the bottom: the outline covers it.
    assert abs(hollow_seen(12, 4, 80) - 1) < 1e-12
    # The whole bottom is in view from tan(angle) = 2 h / w on.
    assert round(math.degrees(math.atan(2 * 10 / 7))) == 71 and hollow_seen(7, 10, 70) < 1 and abs(hollow_seen(7, 10, 71) - 1) < 1e-12


@app.function
def test_joining_pieces():
    # The cell sets of the pieces, compared one by one, give the same "lies inside" as the matrix product.
    for merged, cup in ((0, 40), (3, 40), (3, 80)):
        _, pieces, photo_of = piece_table(merged, cup)
        _, inside = lies_inside(pieces, photo_of)
        cells = [set(np.nonzero(pieces[:, v] == p + 1)[0].tolist()) for p, v in enumerate(photo_of)]
        for p, q in itertools.product(range(len(cells)), repeat=2):
            assert inside[p, q] == (len(cells[p] & cells[q]) >= 0.75 * len(cells[p]))
    # A small cup holds until half of the photos merge it. A cup of 50 cells or more is lost from two merged photos on.
    for merged in range(13):
        for cup in range(40, 121, 10):
            count, one = things_found(merged, cup)
            assert one == (merged >= (6 if cup <= 40 else 2)) and count == 3 - one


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
    WEIGHT = {"light": "#a23b78", "dark": "#ff8fc8"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Photos vote on what belongs to a thing

    You filmed a table, and now you have it as many 3D Gaussians. Each one is a soft colored spot with a place and a size.
    On the screen you see a cup, a tin and a box. The robot sees only spots, and none of them says "I belong to the cup".
    To pick the cup, the robot needs it as a separate thing.

    Photos have the opposite problem. A network can cut the cup out of a photo, but a photo has no depth.
    So the 3D Gaussians know the places, and the photos know the things. This notebook brings both together: the photos vote.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The vote of the photos that see a point | [`assets_visible.py`](../../real2sim2real/plugins/assets_visible.py) |
    | The older rule, where every photo votes | [`segment_assets.py`](../../real2sim2real/plugins/segment_assets.py) |
    | Pieces without names become things | [`scan_assets.py`](../../real2sim2real/scan_assets.py) |
    | Numbers of two tables | [`mipnerf360_counter_scene.json`](../../real2sim2real/results/mipnerf360_counter_scene.json), [`openarm_video_synthetic.json`](../../real2sim2real/results/openarm_video_synthetic.json) |

    | Term | Meaning |
    |:---|:---|
    | mask | All pixels of a photo that show one thing |
    | line of sight | The straight line from the camera through a pixel into the room |
    | depth | The distance from the camera to what a pixel shows, measured along the viewing direction |

    Sources: Yan et al., MaskClustering, CVPR 2024, [arXiv 2401.07745](https://arxiv.org/abs/2401.07745), for section 4.
    The rules of the vote follow Kutulakos and Seitz (IJCV 2000), and Curless and Levoy (SIGGRAPH 1996).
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
    ## 1. Lines of sight meet at the thing

    A network such as Florence-2 reads the word "cup" and draws a box around the cup in a photo.
    The middle of the box is a pixel, so it gives a line of sight and no distance (T1).
    A second photo from another side gives a second line. In a plane, the two lines meet in one point (T3).
    Real lines miss each other by a little. So we take the point $p$ with the smallest squared distances to all lines:

    $$\Big(\sum_k M_k\Big)\,p = \sum_k M_k\,c_k,\qquad M_k = I - d_k d_k^\top.$$

    Here $c_k$ is the place of camera $k$ in metres. The direction of its line is $d_k$, with length 1.
    The matrix $M_k$ removes the part along the line, so only the sideways distance counts.
    An example: one camera at $(0, -1)$ looks up, and one at $(-1, 0)$ looks right. The sum of both $M_k$ is $I$, and $p = (0, 0)$.

    Now the network makes a mistake: in some photos its box holds another cup. These lines pull $p$ away.
    So the toy first asks which boxes agree. It takes two boxes, computes where their lines meet, and looks at this point in all photos.
    A photo agrees if the point lands in the middle half of its box. The pair with the most agreeing photos wins, and only their lines count.
    Predict before you drag: how many of 16 boxes may be wrong?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    sights = mo.ui.anywidget(
        TangleLatex(
            latex=r"\text{photos } n = \note{nn}{\tangle{n}},\qquad \text{wrong boxes } w = \note{ww}{\tangle{w}}",
            parameters={
                "n": {"value": 16, "min_value": 6, "max_value": 20, "step": 1, "digits": 0, "color": DATA},
                "w": {"value": 4, "min_value": 0, "max_value": 14, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={"nn": "one box in each", "ww": "hold the other cup"},
            theme="light",
        )
    )
    return (sights,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sights):
    _n = int(sights.values["n"])
    _w = min(int(sights.values["w"]), _n)
    _places, _directions = arc_cameras(_n)
    _boxes, _bad = boxes_in_photos(_n, _w)
    _d = sight_directions(_boxes, _directions)
    _all = meeting_point(_places, _d)
    _some, _used = place_by_agreement(_places, _directions, _boxes)
    _kinds = ["line that agrees", "line that is left out", "place from all lines", "place from the lines that agree"]
    _circle = np.radians(np.arange(0, 361, 10))
    sight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, aspectRatio: 1, marginLeft: 45, marginBottom: 40, marginTop: 10,
            x: { domain: [-0.9, 0.9], label: "metres", ticks: 7 }, y: { domain: [-0.88, 0.42], label: null, ticks: 5 },
            color: { legend: true, domain: kinds, range: ["#246bce", "#b45b1b", "#a23b78", "#147a68"] },
            marks: [
                Plot.line(cup, { x: "0", y: "1", z: "2", stroke: "#444444", strokeWidth: 1.5, fill: "#dddddd" }),
                Plot.link(lines, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "kind", strokeOpacity: 0.65, clip: true }),
                Plot.dot(lines, { x: "x1", y: "y1", fill: "kind", r: 4 }),
                Plot.dot(found, { x: "x", y: "y", fill: "kind", stroke: "white", r: 7 }),
                Plot.text([[0, 0.09], [0.22, 0.19]], { text: ["the cup", "another cup"], fill: "currentColor" }),
            ],
        })
        """,
        variables={
            "kinds": _kinds,
            "cup": [[x + 0.04 * float(np.cos(a)), y + 0.04 * float(np.sin(a)), i] for i, (x, y) in enumerate(((0, 0), (0.22, 0.10))) for a in _circle],
            "lines": [{"x1": float(c[0]), "y1": float(c[1]), "x2": float(c[0] + 1.4 * d[0]), "y2": float(c[1] + 1.4 * d[1]), "kind": _kinds[0 if g else 1]}
                      for c, d, g in zip(_places, _d, _used)],
            "found": [{"x": float(_all[0]), "y": float(_all[1]), "kind": _kinds[2]}, {"x": float(_some[0]), "y": float(_some[1]), "kind": _kinds[3]}],
        },
        width=640,
        height=480,
    )
    mo.vstack(
        [
            sights,
            sight_plot,
            mo.md(rf"""
            The table from above, a toy with two equal cups. Each dot on the arc is a camera.

            All {_n} lines together miss the right cup by **{100 * np.hypot(*_all):.1f} cm**.
            {int(_used.sum())} boxes agree on one place. It is **{100 * np.hypot(*_some):.1f} cm** away from the right cup.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _places, _directions = arc_cameras(16)

    def _errors(wrong):
        _boxes, _ = boxes_in_photos(16, wrong)
        _p, _used = place_by_agreement(_places, _directions, _boxes)
        return 100 * float(np.hypot(*meeting_point(_places, sight_directions(_boxes, _directions)))), 100 * float(np.hypot(*_p)), int(_used.sum())

    _none, _four, _twelve = _errors(0), _errors(4), _errors(12)
    mo.md(rf"""
    **Analogy.** Ten witnesses point at the thief, and three point at somebody else. The average direction points at an empty spot between the two.
    So you ask first who points at the same person.

    **Do.** Predict first, then drag to check:

    1. Lower the wrong boxes to 0. How far apart are the two results?
    2. Raise them to 4. Which result moves?
    3. Raise them to 12. What does the rule find now?

    **Observe.** Without wrong boxes both results are {_none[0]:.1f} cm from the middle of the cup. With 4 wrong boxes all lines together miss by {_four[0]:.1f} cm.
    The agreeing boxes miss by {_four[1]:.1f} cm. With 12 wrong boxes the rule finds the other cup, {_twelve[1]:.1f} cm away, and {_twelve[2]} boxes agree on it.
    So the rule finds the place that most boxes mean. It cannot know which cup you meant.

    If too few boxes agree on any place, throw the name away. Then a thing that is not on the table gets no place.
    Trying small random groups and counting who agrees is called RANSAC. [Motion from stereo points](../robotics/25_ransac_pnp.py) computes how many tries it needs.
    [Text to box](23_florence2_grounding.py) shows how the network finds a box.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_sights = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_sights])
    return (check_sights,)


@app.cell(hide_code=True)
def _(check_sights, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_sights.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Only photos that see a point may vote

    The place is known. Now we need every point that belongs to the cup. SAM 2 turns each box into a mask.
    With the depth of each pixel, all pixels of all masks become points in the room. Some of them are wrong, because masks and depths have errors at the edges.

    The older rule lets every photo vote on every point: does it land inside your mask? A point stays if a share $s$ of the photos says "in".
    [Segmentation](06_segmentation_masks.py), section 3, shows this rule on a thing that stands alone.
    On a full table it breaks. A box in front hides the cup in many photos. These photos vote "out", although they see nothing of the cup.

    The depth tells who may vote (T2). The point has the depth $z$ in a photo. The photo itself has the depth $D$ at this pixel. The tolerance is $e$:

    | Case | Meaning | Vote |
    |:---|:---|:---|
    | $z > D + e$ | The point is hidden behind what the photo shows | none |
    | $z < D - e$ | The photo looks past the point at something farther away | out |
    | otherwise | The point lies on the surface that the photo shows | the mask decides |

    An example with $e = 3$ cm: a point has $z = 0.80$ m, and the photo has $D = 0.72$ m there. The point is hidden, so there is no vote.
    The toy is a table from above. A wide box stands 2 cm in front of the cup.
    Predict before you drag: what happens to the cup if every photo votes?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    ballot = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{keep the point} &\iff \frac{\text{votes ``in''}}{\text{all votes}} \ge s = \note{ss}{\tangle{s}} \\[6pt]"
                r"\text{tolerance } e &= \note{ee}{\tangle{e}}\ \text{cm},\qquad n = \note{nn}{\tangle{n}}\ \text{photos}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 0.5, "min_value": 0.2, "max_value": 0.95, "step": 0.05, "digits": 2, "color": WEIGHT},
                "e": {"value": 3.0, "min_value": 0.5, "max_value": 30.0, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
                "n": {"value": 24, "min_value": 6, "max_value": 40, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"ss": "least share", "ee": "of the depth", "nn": "on the arc"},
            theme="light",
        )
    )
    clutter = mo.ui.switch(value=True, label="a box stands in front of the cup")
    voters = mo.ui.radio(options=["only photos that see the point", "every photo"], value="only photos that see the point", label="Who votes in the left picture?", inline=True)
    return ballot, clutter, voters


@app.cell(hide_code=True)
def _(ObservablePlot, ballot, clutter, mo, voters):
    _s, _e, _n = ballot.values["s"], ballot.values["e"], int(ballot.values["n"])
    _depth, _label = table_photos(_n, clutter.value)
    _points, _right = cup_candidates(_depth, _label)
    _look = look_up(_points, _depth, _label)
    _a = kept(votes_of(*_look), _s)
    _tols = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 17, 20, 25, 30]
    _share = [100 * (kept(votes_of(*_look, t / 100), _s) & _right).sum() / _right.sum() for t in _tols]
    _b = kept(votes_of(*_look, _e / 100), _s)
    _one = np.array([[0.04 * math.cos(math.radians(-20)), 0.04 * math.sin(math.radians(-20))]])
    _ask = look_up(_one, _depth, _label)
    _plain, _seeing = votes_of(*_ask)[0], votes_of(*_ask, _e / 100)[0]
    _shown = _plain if voters.value == "every photo" else _seeing
    _names = {1: "in", -1: "out", 0: "no vote"}
    _places, _ = arc_cameras(_n)
    _circle = np.radians(np.arange(0, 361, 10))
    ballot_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, aspectRatio: 1, marginLeft: 15, marginBottom: 15, marginTop: 10,
            x: { domain: [-0.88, 0.88], axis: null }, y: { domain: [-0.86, 0.3], axis: null },
            color: { legend: true, domain: ["in", "out", "no vote"], range: ["#246bce", "#b45b1b", "#9aa5b1"] },
            marks: [
                Plot.link(cams, { x1: "x", y1: "y", x2: "px", y2: "py", stroke: "vote", strokeOpacity: 0.5 }),
                Plot.line(cup, { x: "0", y: "1", stroke: "#444444", fill: "#dddddd" }),
                Plot.rect(box, { x1: "0", y1: "1", x2: "2", y2: "3", stroke: "#444444", fill: "#e8d9c3" }),
                Plot.dot(cams, { x: "x", y: "y", fill: "vote", r: 4.5 }),
                Plot.dot([one], { x: "0", y: "1", fill: "#a23b78", stroke: "white", r: 5 }),
            ],
        })
        """,
        variables={
            "cams": [{"x": float(p[0]), "y": float(p[1]), "px": float(_one[0, 0]), "py": float(_one[0, 1]), "vote": _names[int(v)]} for p, v in zip(_places, _shown)],
            "cup": [[0.04 * float(np.cos(a)), 0.04 * float(np.sin(a))] for a in _circle],
            "box": [[-0.12, -0.13, 0.12, -0.06]] if clutter.value else [],
            "one": _one[0].tolist(),
        },
        width=400,
        height=290,
    )
    _who = ["photos that see the point", "every photo"]
    _plain_share = 100 * (_a & _right).sum() / _right.sum()
    tolerance_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 40, marginTop: 28,
            x: { type: "log", domain: [0.5, 30], ticks: [0.5, 1, 2, 5, 10, 30], tickFormat: d => String(d), label: "tolerance e, cm" },
            y: { domain: [0, 100], grid: true, label: "points of the cup that stay, %" },
            color: { legend: true, domain: who, range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.ruleX([e], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "e", y: "p", stroke: "who", strokeWidth: 2 }),
                Plot.dot(now, { x: "e", y: "p", fill: "who", r: 5 }),
            ],
        })
        """,
        variables={"rows": [{"e": t, "p": float(p), "who": _who[0]} for t, p in zip(_tols, _share)] + [{"e": t, "p": float(_plain_share), "who": _who[1]} for t in (0.5, 30)],
                   "who": _who, "e": _e, "now": [{"e": _e, "p": float(100 * (_b & _right).sum() / _right.sum()), "who": _who[0]}, {"e": _e, "p": float(_plain_share), "who": _who[1]}]},
        width=340,
        height=310,
    )
    mo.vstack(
        [
            ballot,
            mo.hstack([clutter, voters], justify="start", gap=2),
            mo.hstack([ballot_plot, tolerance_plot], justify="start", align="center", gap=1),
            mo.md(rf"""
            Left: the votes on one point of the cup (pink). Right: how much of the cup stays, for every tolerance.
            For the pink point, every photo votes: {int((_plain > 0).sum())} in, {int((_plain < 0).sum())} out.
            Only photos that see it: {int((_seeing > 0).sum())} in, {int((_seeing < 0).sum())} out, {int((_seeing == 0).sum())} without a vote.

            | Who votes | Points on the cup that stay | Wrong points that stay |
            |:---|:---:|:---:|
            | every photo | **{int((_a & _right).sum())}** of {int(_right.sum())} | {int((_a & ~_right).sum())} of {int((~_right).sum())} |
            | photos that see the point | **{int((_b & _right).sum())}** of {int(_right.sum())} | {int((_b & ~_right).sum())} of {int((~_right).sum())} |

            A point counts as wrong if it lies more than 1.5 cm away from the side of the cup. This is the toy, not a measurement.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _r, _, _plain, _, _seeing, _ = vote_counts(24)
    _r0, _, _plain0, _, _seeing0, _ = vote_counts(24, clutter=False)
    _small, _large = vote_counts(24, tol_cm=0.5)[4], vote_counts(24, tol_cm=30)[4]
    _low, _strict = vote_counts(24, share=0.25), vote_counts(24, share=0.8, clutter=False)
    mo.md(rf"""
    **Analogy.** A town votes on a new playground. People who never saw the place should not vote "no" only for that reason. They stay at home.

    **Do.** Predict first, then try it:

    1. Compare both rows of the table. Then switch the left picture to "every photo".
    2. Remove the box with the switch. Do both rules agree now?
    3. Put the box back. Drag the tolerance to 0.5 cm, then to 30 cm. Why do both ends fail?
    4. Set the tolerance to 3 cm and lower the share to 0.25. What does the older rule do now?

    **Observe.** With the box in front, {_plain} of {_r} points stay if every photo votes. If only seeing photos vote, {_seeing} stay.
    Without the box the two rules keep {_plain0} and {_seeing0} of {_r0}.
    A tolerance of 0.5 cm keeps {_small} of {_r}. The depth has a noise of 6 mm, so photos that see the point often miss it.
    A tolerance of 30 cm keeps {_large}. The box is less than 30 cm in front of the cup, so no photo counts as blocked any more.

    At a share of 0.25 the older rule keeps {_low[2]} of {_low[0]}, so it can work. But the right share depends on how many photos are blocked.
    That number differs from point to point and from table to table. The depth rule needs no such guess.
    The depth rule has a price. Without the box and at a share of 0.80 it keeps {_strict[4]} of {_strict[0]} points. The older rule keeps {_strict[2]}.
    Photos from the far side show the cup too, and their "in" no longer counts.

    The code takes 3 cm or 4 % of the distance as tolerance, whichever is larger. So a thing less than 3 cm behind another one does not count as hidden.
    Afterwards it keeps only the largest connected group of points. [Visibility](../perception/03_visibility_z_buffer.py) shows how a photo keeps the nearest surface.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ballot = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_ballot])
    return (check_ballot,)


@app.cell(hide_code=True)
def _(check_ballot, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_ballot.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. What outlines never show

    Each mask is an outline, and behind it lies a cone of lines of sight. The thing is somewhere inside this cone.
    What lies inside the cones of all photos is called the visual hull.
    More photos make the visual hull tighter, but one part never goes away: the hollow of a cup.
    Every line of sight through the hollow ends at the wall or at the bottom (T2). So each photo shows cup there, and each outline votes "in".

    A depth can do more. A camera above the rim looks into the cup, and its depth says how far the place is empty.
    Two numbers decide how far it sees. The opening of the cup is $w$, and the angle of the camera above the table is $\alpha$.

    $$d = w\,\tan\alpha.$$

    Here $d$ is the depth below the rim, in cm, at the wall across from the camera. For $w = 7$ cm and $\alpha = 45^\circ$ it is 7 cm.
    The toy is a cut through the middle of a cup of depth $h$, with far cameras on both sides.
    Predict before you drag: from which angle on do you see the whole bottom?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    mug = mo.ui.anywidget(
        TangleLatex(
            latex=r"d = w\,\tan\alpha,\qquad w = \note{ww}{\tangle{w}}\ \text{cm},\quad h = \note{hh}{\tangle{h}}\ \text{cm},\quad \alpha = \note{aa}{\tangle{a}}^\circ",
            parameters={
                "w": {"value": 7.0, "min_value": 3.0, "max_value": 12.0, "step": 0.5, "digits": 1, "color": MODEL},
                "h": {"value": 10.0, "min_value": 5.0, "max_value": 15.0, "step": 0.5, "digits": 1, "color": MODEL},
                "a": {"value": 45, "min_value": 0, "max_value": 75, "step": 5, "digits": 0, "color": STATE},
            },
            notes={"ww": "opening", "hh": "depth of the cup", "aa": "camera"},
            theme="light",
        )
    )
    return (mug,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, mug):
    _w, _h, _a = mug.values["w"], mug.values["h"], mug.values["a"]
    _x = np.linspace(-_w / 2, _w / 2, 81)
    _floor = hollow_floor(_x, _w, _h, _a)
    _seen = hollow_seen(_w, _h, _a)
    _t = math.tan(math.radians(_a))
    _far = min(_w, _h / _t) if _t > 0 else _w
    mug_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, aspectRatio: 1, marginLeft: 45, marginBottom: 40, marginTop: 28,
            x: { domain: [-13, 13], label: "cm", ticks: 7 }, y: { domain: [-16.5, 5], label: "height above the rim, cm", ticks: 5 },
            color: { legend: true, domain: ["a camera looks in here", "no camera sees this part", "cup"], range: ["#9fd8cc", "#a23b78", "#777777"] },
            marks: [
                Plot.areaY(rows, { x: "x", y1: 0, y2: "z", fill: () => "a camera looks in here" }),
                Plot.areaY(rows, { x: "x", y1: "z", y2: () => -h, fill: () => "no camera sees this part" }),
                Plot.rect(walls, { x1: "0", y1: "1", x2: "2", y2: "3", fill: () => "cup" }),
                Plot.link(rays, { x1: "0", y1: "1", x2: "2", y2: "3", stroke: "#246bce", strokeWidth: 1.5, clip: true }),
            ],
        })
        """,
        variables={
            "h": _h, "rows": [{"x": float(x), "z": -float(z)} for x, z in zip(_x, _floor)],
            "walls": [[-_w / 2 - 0.5, -_h - 0.5, -_w / 2, 0], [_w / 2, -_h - 0.5, _w / 2 + 0.5, 0], [-_w / 2, -_h - 0.5, _w / 2, -_h]],
            "rays": [[s * (_w / 2 + 9), 9 * _t, s * (_w / 2 - _far), -_far * _t] for s in (-1, 1)],
        },
        width=560,
        height=480,
    )
    mo.vstack(
        [
            mug,
            mug_plot,
            mo.md(rf"""
            The blue lines are the last lines of sight that pass the rim. They reach {min(_w * _t, _h):.1f} cm below it.

            | Who judges the hollow | Part of the hollow that is known to be empty |
            |:---|:---:|
            | outlines, from any side | **0 %** |
            | depth, with cameras up to {_a:.0f} degrees | **{100 * _seen:.1f} %** |

            This is the toy, not a measurement.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _flat, _mid, _steep = (100 * hollow_seen(7, 10, a) for a in (0, 45, 65))
    mo.md(rf"""
    **Analogy.** The shadow of a cup on a wall never shows whether the cup is empty. You must look in from above.

    **Do.** Predict first, then drag to check:

    1. Lower the camera to 0 degrees. What does the depth know about the hollow now?
    2. Raise it to 65 degrees. Which part is still unknown? Then go on to 75 degrees.
    3. Set the angle back to 45 degrees and make the cup wider. Does it get easier or harder?

    **Observe.** The first cup is 7 cm wide and 10 cm deep. The depth clears {_flat:.1f} % of its hollow at 0 degrees and {_mid:.1f} % at 45 degrees.
    At 65 degrees it clears {_steep:.1f} %. Only places near the bottom, in the middle, are left.
    From $\tan\alpha = 2h/w$ on, both cameras together see the whole bottom. Here this is at 71 degrees.
    A wider cup is easier, because the far wall is farther away from the rim that blocks the view.

    A place that no camera sees is not empty, it is unknown. [Mapping with depth](../../fundamentals/tsdf_mapping/README.md) shows what goes wrong if a robot mixes them up.

    Our export fills the hollow anyway. `assets.hull_visible` wraps the points of each thing in one convex hull, the smallest solid without dents.
    So the cup is solid in the simulation, even where the depth looked in. A gripper that closes from outside touches the same walls.
    A spoon that should stand in the cup needs more. [Assets](07_assets_convex.py) shows the filled notch, and [Convex parts](41_convex_hull_decomposition.py) shows the way out.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_mug = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_mug])
    return (check_mug,)


@app.cell(hide_code=True)
def _(check_mug, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_mug.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Pieces without names

    So far you gave the names. A scan of a whole room has too many things for a list.
    Then SAM 2 cuts each photo into pieces, without names. The numbers of the pieces start anew in every photo.
    Piece 3 of one photo and piece 7 of the next can be the same cup. The points in the room show it, because both pieces cover the same ones.

    Sometimes SAM 2 takes two things as one piece, for example a cup and its saucer. So one photo must not decide alone. For two pieces the code asks:

    - Which photos see both? In these photos, each piece must lie inside a single piece, with at least 75 % of its visible points.
    - In which of them do both lie inside the same piece?

    Both pieces belong to one thing if this holds for at least 80 % of these photos. The code asks for two photos or more.
    An example: 10 photos see both pieces, and 3 of them put both into one piece. That is 30 %, so they stay apart.
    The idea is the view consensus of MaskClustering.

    The toy is a table with a cup, a saucer and a box, in 12 photos. In $m$ photos, cup and saucer are one piece.
    The saucer has 120 points, and the cup has $c$ points. Predict before you drag: how many merged photos does the rule survive?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    merge = mo.ui.anywidget(
        TangleLatex(
            latex=r"\text{merged: } m = \note{mm}{\tangle{m}}\ \text{of 12 photos},\qquad \text{cup: } c = \note{cc}{\tangle{c}}\ \text{points}",
            parameters={
                "m": {"value": 1, "min_value": 0, "max_value": 12, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "c": {"value": 80, "min_value": 40, "max_value": 120, "step": 10, "digits": 0, "color": DATA},
            },
            notes={"mm": "cup and saucer in one piece", "cc": "saucer: 120"},
            theme="light",
        )
    )
    return (merge,)


@app.cell(hide_code=True)
def _(ObservablePlot, merge, mo):
    _m, _c = int(merge.values["m"]), int(merge.values["c"])
    _thing, _pieces, _photo_of = piece_table(_m, _c)
    _own = join_pieces(_pieces, _photo_of)
    _count, _one = things_found(_m, _c)
    _names = ["cup", "saucer", "box"]
    _first = [int(np.argmax(_thing == k)) for k in range(3)]
    _start = [int(np.flatnonzero(_photo_of == v)[0]) for v in range(12)]
    _cells = [{"photo": v + 1, "thing": _names[k], "piece": str(int(_pieces[_first[k], v]) - _start[v]),
               "kind": "cup and saucer in one piece" if v < _m and k < 2 else "own piece"} for v in range(12) for k in range(3)]
    piece_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 60, marginBottom: 40, marginTop: 10,
            x: { type: "band", domain: d3.range(1, 13), label: "photo" }, y: { domain: ["cup", "saucer", "box"], label: null },
            color: { legend: true, domain: ["own piece", "cup and saucer in one piece"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.cell(cells, { x: "photo", y: "thing", fill: "kind", inset: 1.5 }),
                Plot.text(cells, { x: "photo", y: "thing", text: "piece", fill: "white", fontSize: 13 }),
            ],
        })
        """,
        variables={"cells": _cells},
        width=640,
        height=190,
    )
    _result = "cup and saucer together, and the box" if _one else "the cup, the saucer and the box"
    mo.vstack(
        [
            merge,
            piece_plot,
            mo.md(rf"""
            Each column is a photo, and the number is the number of the piece in this photo.

            {len(_photo_of)} pieces become **{_count} things**: {_result}.
            In a merged piece, the saucer has {12000 / (120 + _c):.0f} % of the points. The limit for "lies inside" is 75 %. This is the toy, not a measurement.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _big, _small = next(m for m in range(13) if things_found(m, 80)[1]), next(m for m in range(13) if things_found(m, 40)[1])
    mo.md(rf"""
    **Analogy.** Two children in a class photo stand arm in arm. One photo does not make them twins. You look at the other photos of the year.

    **Do.** Predict first, then drag to check:

    1. Keep 80 points and raise the merged photos from 1 to 2. What happens?
    2. Keep 2 merged photos and lower the cup to 40 points. Why does the cup come back?
    3. Keep 40 points and raise the merged photos. When does the rule lose the cup again?

    **Observe.** One merged photo does no harm: the table keeps 3 things. With a cup of 80 points, {_big} merged photos of 12 are enough to join cup and saucer.
    With a cup of 40 points it takes {_small} photos.

    The size decides, because of the 75 %. A saucer of 120 points fills 60 % of a piece that also holds 80 points of cup.
    So this piece lies inside no piece of a normal photo, and only merged photos are asked. Two of them agree with each other, and the join is made.
    With 40 points the saucer fills 75 %. Now the merged piece lies inside the saucer in all photos, and the normal photos outvote it.
    The cup is lost when half of the photos merge it. Each point goes to the group with the most pieces.

    So this step can join things of similar size that touch. We have no measured count for it. No result file says how many things it split or joined in a real scan.
    [SAM 2](24_sam2_masks.py) explains how the network cuts a photo.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_merge = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_merge])
    return (check_merge,)


@app.cell(hide_code=True)
def _(check_merge, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_merge.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the point nearest to many lines": mo.md(r"""
            The way from camera $k$ to the point is $p - c_k$. The part along the line is $d_k d_k^\top (p - c_k)$, and the rest is $M_k (p - c_k)$.
            The squared distance to the line is $(p - c_k)^\top M_k (p - c_k)$, because $M_k M_k = M_k$.
            We add this over all lines and set the derivative to zero. That gives $\sum_k M_k (p - c_k) = 0$, the formula of section 1.
            Two lines are enough if they are not parallel (T3). `test_meeting_point_against_a_search` compares the result with a fine grid of points.
            """),
            "Derivation: how many random pairs are enough": mo.md(r"""
            A share $q$ of the boxes is right. A random pair has two right boxes with a chance of about $q^2$.
            The chance that $N$ random pairs all contain a wrong box is about $(1 - q^2)^N$.
            Take $N = 300$. For $q = 0.25$ this is $(1 - 0.0625)^{300} \approx 4 \cdot 10^{-9}$.
            The toy tries every pair, so no luck is needed.
            """),
            "Derivation: the seen part of the hollow": mo.md(r"""
            A place in the cup has the distance $x$ from the middle and the depth $z$ below the rim.
            The line to a far camera on the right climbs with $\tan\alpha$. It must climb $z$ before it reaches the wall, which is $w/2 - x$ away.
            For the camera on the left, the way is $w/2 + x$. The longer way wins, so you see the place if

            $$z \le \tan\alpha\,\Big(\frac{w}{2} + \lvert x\rvert\Big).$$

            For $w = 7$ cm, $h = 10$ cm and $\alpha = 45^\circ$ the seen area is $24.5 + 12.25 = 36.75$ cm² of 70 cm², so 52.5 %.
            `test_hollow_against_rays` throws 40,000 random places into the cup and gets the same share.
            The cup is round. So this holds for the cut through the middle, and other cuts see less.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured_votes()
    _c, _f = _m["counter"], _m["film"]
    _rows = "\n".join(f"    | {k} | {a:,} | {b:,} | {100 * b / min(a, 200_000):.0f} % |" for k, (a, b) in _c["points"].items())
    mo.md(rf"""
    ## 5. When to trust the vote

    Two tables of the project went through the chain of section 2. The counter is the scene "counter" of Mip-NeRF 360, a public set of real photos.
    The film shows a table that a computer drew.

    | | Counter, photos | Drawn table, film |
    |:---|:---:|:---:|
    | Photos | {_c["photos"]} | {_f["photos"]} |
    | Names that we asked for | {_c["names"]} | {_f["names"]} |
    | Photos with a box, for each name | {_c["fewest"]} of {_c["photos"]} | {_f["fewest"]} of {_f["photos"]} |
    | Things in the simulation | {_c["things"]} of {_c["names"]} | {_f["things"]} of {_f["names"]} |
    | Depth error of the 3D Gaussians, median | {100 * _c["depth"][0]:.1f} % | {100 * _f["depth"][0]:.1f} % |
    | Depth error of the network for one photo, median | {100 * _c["depth"][1]:.1f} % | {100 * _f["depth"][1]:.1f} % |

    Read the third row with care. The network found a box for every name in every photo of the counter. The row does not say if a box held the right thing.
    A person left out {_c["left_out"]} of the {_c["names"]} things by hand, and the file does not say why.
    Section 1 shows a check for wrong boxes: do they agree on one place? This chain does not use it.

    The last two rows tell which depth to take. On the counter, half of the errors of the network are above {100 * _c["depth"][1]:.1f} %.
    The rule allows 4 % from 75 cm on, so this depth is too rough.
    Half of the errors of the 3D Gaussians are below {100 * _c["depth"][0]:.1f} %, and the chain uses this depth.
    Both errors compare with points of COLMAP, not with a ruler. The test leaves out points that differ by more than 25 %.

    | Thing on the counter | Points from all masks | Left at the end | Share of the drawn points |
    |:---|:---:|:---:|:---:|
{_rows}

    The code draws at most 200,000 points for the vote. The last column also contains two smaller filters behind the vote.
    We did not measure why the tin can keeps so few. The file holds no truth for the counter, so it does not say which points were right.

    For your own table:

    - Leave more than 3 cm between things, or one hides the other without the rule noticing.
    - Film from all sides. A point needs at least 3 votes.
    - Look at the boxes of each name in a few photos. A box on the wrong thing looks as sure as a right one.
    - Do not trust the inside of a cup.

    These are two tables and one run of each. No robot touched them outside the simulation.
    [From a few photos to a robot pick](73_photos_to_pick.py) shows what happens next, with counts of the picks.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 6. Teach back

            **Teach back.** A colleague cuts a mug out of a film of a full desk. Every photo votes, the share is 0.80, and not one point is left.
            They lower the share until the mug appears. "Now it works," they say. What do you answer?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The share now fits this mug on this desk. It hides the reason: photos that cannot see the mug vote against it.
            The next mug stands behind more things, and the share is wrong again.
            Let only the photos vote whose depth agrees with the point. Then check that the depth error is smaller than the tolerance.
            """)}),
            mo.md(r"""
            **Gap check.** If hidden points did not come to mind, reread section 2. If you forgot the tolerance, drag it to both ends once more.
            The cameras must be right before any vote makes sense: see [A camera for every video frame](26_poses_from_video.py).
            To see how the 3D Gaussians themselves are made, read [Gaussian splatting](30_gaussian_splatting.py).
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 7. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
