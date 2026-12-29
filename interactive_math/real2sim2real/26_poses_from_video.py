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
def measured_paths():
    """The 49 game scenes, one row each: (frames placed by COLMAP of 100, path error in % of the path length for COLMAP,
    for the network alone and for the output of poses.lingbot, refinement accepted, good in the second run of COLMAP).

    Source: real2sim2real/results/omniworld_lingbot.json (per_scene, in the order of the file).
    The last column: real2sim2real/results/omniworld_geometry.json (colmap_repeat).
    """
    return [
        (100, 0.1547, 0.349, 0.1543, 1, 1), (100, 14.6187, 2.4951, 0.0842, 1, 1), (100, 0.069, 0.9435, 0.0694, 1, 1),
        (100, 20.3232, 0.4174, 1.3856, 1, 0), (100, 0.0953, 1.1589, 0.0741, 1, 1), (100, 0.153, 0.7207, 0.143, 1, 1),
        (100, 0.1291, 0.355, 0.1088, 1, 1), (100, 0.0746, 0.7019, 0.0715, 1, 1), (100, 16.9487, 0.4507, 0.069, 1, 0),
        (100, 0.7294, 0.4484, 0.3333, 1, 1), (100, 4.553, 0.5243, 0.1903, 1, 0), (100, 0.2976, 0.4591, 0.2898, 1, 1),
        (100, 0.2467, 1.562, 0.2485, 1, 1), (13, 0.122, 0.4561, 0.1425, 1, 1), (100, 0.0564, 0.6641, 0.0551, 1, 1),
        (100, 0.3142, 0.6238, 0.3168, 1, 1), (11, 9.9089, 0.4593, 0.2908, 1, 0), (100, 0.155, 0.5262, 0.1592, 1, 1),
        (100, 0.2388, 0.6148, 0.2348, 1, 1), (87, 8.597, 1.2073, 1.2073, 0, 0), (100, 0.4201, 0.8351, 0.4924, 1, 1),
        (100, 0.1474, 0.4697, 0.1536, 1, 1), (100, 21.9398, 1.425, 0.1933, 1, 0), (100, 4.1619, 0.6671, 0.4126, 1, 0),
        (100, 0.5877, 0.3126, 2.1768, 1, 1), (99, 29.5896, 0.5775, 0.0548, 1, 1), (100, 0.0853, 0.714, 0.0854, 1, 1),
        (100, 0.1116, 0.2237, 0.1017, 1, 1), (100, 0.2825, 1.1629, 0.2904, 1, 1), (100, 0.0971, 0.6028, 0.0451, 1, 1),
        (100, 0.0538, 0.491, 0.0453, 1, 0), (100, 0.2185, 0.4384, 0.2209, 1, 1), (100, 11.8658, 0.7194, 0.2128, 1, 0),
        (87, 3.5988, 0.4257, 3.2084, 1, 0), (100, 0.1159, 0.6721, 0.1284, 1, 1), (100, 0.3606, 0.6046, 0.4393, 1, 1),
        (100, 0.1386, 0.3952, 0.057, 1, 0), (100, 6.7623, 0.2698, 0.055, 1, 0), (100, 0.1011, 0.6465, 0.1007, 1, 0),
        (100, 15.4841, 1.6726, 0.1388, 1, 0), (100, 21.9429, 0.4913, 0.1853, 1, 0), (100, 0.6624, 0.544, 0.6712, 1, 1),
        (100, 0.0746, 0.4263, 0.0744, 1, 0), (100, 0.8096, 1.5853, 1.122, 1, 1), (100, 0.0875, 0.4179, 0.0859, 1, 1),
        (100, 0.2745, 1.3002, 0.1794, 1, 1), (100, 0.1133, 0.6071, 0.1142, 1, 1), (100, 24.3698, 0.9102, 0.1383, 1, 1),
        (100, 0.3843, 0.261, 0.449, 1, 1),
    ]


@app.function
def measured_summary():
    """Means with 95 % intervals and costs that the rows above do not hold.

    Source: real2sim2real/results/omniworld_lingbot.json (summary, seconds, peak_gpu_gib); crashed: omniworld_geometry.json (colmap_repeat).
    Path errors in % of the path length, times in seconds for one scene of 100 frames.
    """
    return {
        "COLMAP": (4.54, 2.50, 6.75), "network alone": (0.71, 0.60, 0.84), "network, then matches": (0.35, 0.21, 0.53),
        "network_s": 15.8, "stage_s": 239, "colmap_s": 647, "gpu_gib": 11.2, "crashed": 8,
    }


@app.function
def good_scenes(limit, frames=95):
    """How many of the 49 scenes have enough frames and a path error below the limit (%): COLMAP, network, network and matches."""
    rows = measured_paths()
    return [sum(r[0] >= frames and r[1] < limit for r in rows), sum(r[2] < limit for r in rows), sum(r[3] < limit for r in rows)]


@app.function
def refinement_counts():
    """What the refinement did to the path of the network: accepted, better, worse, and good paths that it spoiled."""
    took = [r for r in measured_paths() if r[4]]
    worse = [r for r in took if r[3] > r[2]]
    return {"accepted": len(took), "better": sum(r[3] < r[2] for r in took), "worse": len(worse),
            "spoiled": sum(r[2] < 1 <= r[3] for r in worse), "repaired": sum(r[3] < 1 <= r[2] for r in took)}


@app.function
def two_runs():
    """The good scenes in two runs of COLMAP: in both, only in the first, only in the second, in neither."""
    first = [(r[0] >= 95 and r[1] < 1, bool(r[5])) for r in measured_paths()]
    return [first.count(k) for k in ((True, True), (True, False), (False, True), (False, False))]


@app.function
def path_error(found, true):
    """ATE of a path in the plane: turn, scale and shift `found` until it lies best on `true`, then the RMS distance.

    The points are complex numbers x + iy. One complex factor turns and scales. Least squares gives it in closed form.
    """
    f, t = found - found.mean(), true - true.mean()
    return float(np.sqrt(np.mean(np.abs(t - np.vdot(f, t) / np.vdot(f, f) * f) ** 2)))


@app.function
def round_walk(n, step=0.1):
    """n steps on a circle, back to the start: n + 1 places as complex numbers, in metres."""
    k = np.arange(n + 1)
    return n * step / (2 * math.pi) * np.exp(2j * math.pi * k / n)


@app.function
def chain(n, constant_mm, random_mm, seed=0, step=0.1):
    """The round walk, put together from its single steps. Each step has a constant error to the right and a random error."""
    rng = np.random.default_rng(seed)
    error = constant_mm + random_mm * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return round_walk(n, step) + np.r_[0, np.cumsum(error)] / 1000


@app.function
def drift(n, constant_mm, random_mm):
    """Typical (RMS) error at the end of the chain in mm: the constant part, the random part, both together."""
    a, b = n * constant_mm, random_mm * np.sqrt(2 * n)
    return a, b, np.hypot(a, b)


@app.function
def flat_walls():
    """The walls of a small flat from above, x1 y1 x2 y2 in metres: a room of 8 x 6 m with a block in the middle."""
    corners = [(0, 0), (8, 0), (8, 6), (0, 6), (0, 0)]
    block = [(2, 2.6), (6, 2.6), (6, 3.4), (2, 3.4), (2, 2.6)]
    return np.array([(*a, *b) for line in (corners, block) for a, b in zip(line[:-1], line[1:])], float)


@app.function
def flat_walk(n=54, rounds=1.5):
    """n frames on a walk around the block, 1.5 rounds: places (n, 2) and viewing directions (n,)."""
    corners = np.array([(1.2, 1.3), (6.8, 1.3), (6.8, 4.7), (1.2, 4.7), (1.2, 1.3)])
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]

    def at(s):
        return np.stack([np.interp(s % length[-1], length, corners[:, k]) for k in (0, 1)], -1)

    s = rounds * length[-1] * np.arange(n) / n
    ahead = at(s + 0.6) - at(s)
    return at(s), np.arctan2(ahead[:, 1], ahead[:, 0])


@app.function
def depth_rows(places, directions, rays=32, half=0.7):
    """What each camera sees: one row of depths, `rays` numbers from left to right. half: tan of half the field of view."""
    walls = flat_walls()
    u = half * ((np.arange(rays) + 0.5) / rays * 2 - 1)
    angle = directions[:, None] - np.arctan(u)
    d = np.stack([np.cos(angle), np.sin(angle)], -1)[:, :, None]
    a, b = walls[:, :2], walls[:, 2:] - walls[:, :2]
    q = a - places[:, None, None]
    cross = d[..., 0] * b[:, 1] - d[..., 1] * b[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (q[..., 0] * b[:, 1] - q[..., 1] * b[:, 0]) / cross
        s = (q[..., 0] * d[..., 1] - q[..., 1] * d[..., 0]) / cross
    hit = (np.abs(cross) > 1e-12) & (t > 1e-6) & (s >= -1e-9) & (s <= 1 + 1e-9)
    return np.where(hit, t, np.inf).min(-1) * np.cos(np.arctan(u)), u


@app.function
def covisibility(places, directions, depth, u, half=0.7, tol=0.1):
    """(n, n): the share of the depth samples of frame i that frame j sees too. The rule of plugins/poses_lingbot.py, in the plane.

    A sample counts if it lands inside frame j and its depth there differs by less than `tol` from what frame j sees.
    """
    c, s, rays = np.cos(directions), np.sin(directions), len(u)
    side = u * depth
    point = np.stack([places[:, None, 0] + c[:, None] * depth + s[:, None] * side,
                      places[:, None, 1] + s[:, None] * depth - c[:, None] * side], -1)
    way = point[:, None] - places[None, :, None]
    front = way[..., 0] * c[None, :, None] + way[..., 1] * s[None, :, None]
    right = way[..., 0] * s[None, :, None] - way[..., 1] * c[None, :, None]
    v = np.where(front > 1e-9, right / np.where(front > 1e-9, front, 1) / half, 9)
    k = np.clip(np.floor((v + 1) / 2 * rays).astype(int), 0, rays - 1)
    seen = depth[np.arange(len(depth))[None, :, None], k]
    return ((np.abs(v) < 1) & (np.abs(front - seen) < tol * seen)).mean(-1)


@app.function
def walk_covisibility(drift_cm=0.0, seed=0):
    """Covisibility of the 54 frames if the places of the cameras drift by a random step of `drift_cm` for each frame."""
    places, directions = flat_walk()
    depth, u = depth_rows(places, directions)
    wrong = np.cumsum(np.random.default_rng(seed).standard_normal(places.shape), 0) * drift_cm / 100
    return covisibility(places + wrong, directions, depth, u)


@app.function
def pairs_to_match(share, least=0.15, partners=20, neighbours=3):
    """The pairs that are matched: the best partners of each frame, and always its next frames in time."""
    s = np.minimum(share, share.T).copy()
    np.fill_diagonal(s, 0.0)
    n = len(s)
    pairs = {(i, j) for i in range(n) for j in range(i + 1, min(n, i + 1 + neighbours))}
    for i in range(n):
        pairs |= {(min(i, int(j)), max(i, int(j))) for j in np.argsort(-s[i], kind="stable")[:partners] if s[i, j] >= least}
    return pairs


@app.function
def true_pairs(least=0.15):
    """The pairs that really share at least this part of their view, computed with the exact cameras."""
    share = walk_covisibility()
    i, j = np.nonzero(np.triu(np.minimum(share, share.T) >= least, 1))
    return {(int(a), int(b)) for a, b in zip(i, j)}


@app.function
def window_marks(distance, place=0.6, noise_px=0.5):
    """The toy of section 4: a camera looks straight at a wall with equal windows. Pixels of the windows that it sees."""
    x = np.arange(-20, 21) * distance
    x = x[np.abs(x - place) < 1.92]
    return 500 / 3 * (x - place) + noise_px * np.random.default_rng(1).standard_normal(41)[: len(x)]


@app.function
def window_fit(guess, distance):
    """Each mark goes to the window that the guess puts nearest to it. (median pixel error at the guess, best place for these matches)."""
    seen = window_marks(distance) * 3 / 500
    window = np.round((guess + seen) / distance) * distance
    return float(np.median(np.abs(window - guess - seen))) * 500 / 3, float(np.mean(window - seen))


@app.function
def adjust(start, distance, rounds=10):
    """Match, move the camera, match again, until nothing changes: (place in metres, median error in pixels)."""
    place = start
    for _ in range(rounds):
        place = window_fit(place, distance)[1]
    return place, window_fit(place, distance)[0]


@app.function
def accept(frames, well_observed, error_px):
    """The check of plugins/poses_lingbot.py: 90 % of the frames with enough observations, and a median error of at most 2 pixels."""
    return well_observed >= 0.9 * frames and error_px <= 2.0


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does a path error (ATE over path length) of 1 % mean for a path of 10 m?",
         "After the best turn, shift and scale, the cameras lie 10 cm from their true places (RMS)."),
        ("How do the errors of n single steps add up along a chain?",
         "A constant part grows with n. A random part grows with the square root of n."),
        ("COLMAP placed all frames of a video. Why is the path still in doubt?",
         "Placed does not mean right. In our test 12 of the 16 bad paths had at least 95 of 100 frames."),
        ("How does poses.lingbot choose the pairs of frames to match?",
         "Depth and poses of the network tell which frames see the same surface. Only those pairs and the next three frames are matched."),
        ("Why must the start of a bundle adjustment be close to the truth?",
         "It walks to the nearest valley of the error. If the scene repeats, other valleys are just as deep."),
        ("What does a small reprojection error prove about a camera path?",
         "The path fits its own points. It can still be wrong: 5 of 48 accepted refinements were worse than the path before."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Photos leave the size open",
         "Photos alone do not fix the size, the starting point and the axes of a camera path."),
        ("T2", "Variances add up",
         "The variance of a sum of independent errors is the sum of their variances."),
        ("T3", "Counting pairs",
         "A set of n frames has n(n - 1)/2 different pairs."),
        ("T4", "The pinhole camera",
         "A point at depth Z and sideways distance X lands at the pixel f X / Z from the middle of the picture."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("E", "Path error after a fit", ["T1"]),
        ("D", "Small step errors add up", ["E", "T2"]),
        ("P", "Match only overlapping pairs", ["D", "T3", "T4"]),
        ("R", "Refine, then check", ["P", "T4"]),
        ("G", "When to trust a path", ["E", "R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "COLMAP finds the camera path of a video. What does it look for in the frames?",
         "The same small details", ["The names of the things", "The depth of each pixel"],
         "It matches small image details between frames. If this was new, read [COLMAP](21_colmap_sfm.py)."),
        ("footing", "You film a doll house and a real house with the same design, both from the matching places. What differs in the photos?",
         "Nothing at all", ["All angles", "The focal length"],
         "The shapes are the same, so the photos are too (T1). If this was new, read [Poses from photos](03_poses_sfm.py), section 3."),
        (1, "A camera path is 20 m long, and its path error is 0.5 %. How far from the truth is a typical camera?",
         "10 cm", ["1 cm", "50 cm"],
         "0.5 % of 20 m is 0.10 m. This holds after the best turn, shift and scale."),
        (1, "COLMAP found a place for all 100 frames. What do you know about the path?",
         "It can still be wrong", ["It is right within 1 %", "It is right within 5 %"],
         "In our test 12 paths had at least 95 frames and an error above 1 %. The worst of them was off by 29.6 %."),
        (2, "Every step has a random error, and no constant one. The film gets four times as long. What happens to the error at the end?",
         "It doubles", ["It grows four times", "It stays the same"],
         "The random part grows with the square root of the number of steps (T2). The square root of 4 is 2."),
        (2, "Each step is wrong by 2 mm, always in the same direction. How far off is the place after 100 steps?",
         "200 mm", ["20 mm", "2 mm"],
         "A constant part adds up in full: 100 times 2 mm. A random part of 2 mm along one axis would give 20 mm."),
        (3, "How many pairs do 100 frames have?",
         "4,950", ["9,900", "10,000"],
         "100 x 99 / 2 = 4,950 (T3). The pair (3, 8) is the same as (8, 3), so we divide by 2."),
        (3, "You film a room in two rounds and match each frame with its next three frames only. Which pairs are missing?",
         "Pairs from two rounds", ["Pairs from one second", "Pairs at the corners"],
         "Frame 5 and frame 41 can show the same wall. Only such pairs tie the second round to the first."),
        (4, "Equal windows stand 1 m apart. The start is 0.7 m off. Where does the adjustment end?",
         "1 m too far", ["At the right place", "0.5 m too far"],
         "0.7 m is more than half of the window distance. The nearest valley is the one of the next window."),
        (4, "A refinement passed the check. What is certain now?",
         "It fits its own points", ["It is right within 1 %", "It beats the network"],
         "The check knows only the matches. Of 48 refinements that passed, 5 were worse than the path of the network."),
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
    rows, m = measured_paths(), measured_summary()
    assert len(rows) == 49 and good_scenes(1.0) == [33, 40, 44]
    bad = [r for r in rows if not (r[0] >= 95 and r[1] < 1)]
    assert len(bad) == 16 and sum(r[0] >= 95 for r in bad) == 12 and sum(r[0] < 95 for r in rows) == 4
    assert good_scenes(0.3) == [25, 3, 37] and good_scenes(3.0) == [33, 49, 48]
    assert refinement_counts() == {"accepted": 48, "better": 43, "worse": 5, "spoiled": 3, "repaired": 7}
    assert two_runs() == [29, 4, 4, 12]
    # The means of the summary, computed again from the rows.
    for k, name in enumerate(("COLMAP", "network alone", "network, then matches"), start=1):
        mean, low, high = m[name]
        assert abs(np.mean([r[k] for r in rows]) - mean) < 0.006 and low < mean < high
    assert [round(float(np.median([r[k] for r in rows])), 2) for k in (1, 2, 3)] == [0.28, 0.60, 0.15]
    good = [r for r in rows if r[0] >= 95 and r[1] < 1]
    assert [round(float(np.median([r[k] for r in good])), 2) for k in (1, 3)] == [0.15, 0.15]
    # COLMAP first, and the network only if COLMAP lost frames.
    assert sum((r[1] if r[0] >= 95 else r[3]) < 1 for r in rows) == 35


@app.function
def test_the_fit_against_a_search():
    # Second way: least squares with the four real unknowns of a turn, a scale and a shift.
    for seed in range(5):
        true, found = round_walk(60), chain(60, 3, 15, seed) * 1.7 * np.exp(0.8j) + 2 - 1j
        a = np.block([[found.real[:, None], -found.imag[:, None], np.ones((61, 1)), np.zeros((61, 1))],
                      [found.imag[:, None], found.real[:, None], np.zeros((61, 1)), np.ones((61, 1))]])
        b = np.r_[true.real, true.imag]
        rest = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
        assert abs(path_error(found, true) - np.sqrt(np.sum(rest**2) / 61)) < 1e-9
    assert path_error(true * 3j + 5, true) < 1e-12


@app.function
def test_drift_against_many_walks():
    # 4,000 walks: the standard error of the RMS is about 1 %, the tolerance is 4 %.
    for n, constant, random in ((100, 0, 10), (100, 2, 10), (300, 1, 5)):
        end = [abs(chain(n, constant, random, seed)[-1] - round_walk(n)[-1]) * 1000 for seed in range(4000)]
        assert abs(np.sqrt(np.mean(np.square(end))) / drift(n, constant, random)[2] - 1) < 0.04
    assert drift(100, 2, 0)[2] == 200 and abs(drift(400, 0, 7)[1] / drift(100, 0, 7)[1] - 2) < 1e-12
    a, b, _ = drift(50, 2, 10)
    assert a == 100 and abs(b - 100) < 1e-9


@app.function
def test_covisibility_against_walking_along_the_rays():
    # Second way: walk from camera j to each sample of frame i in small steps and look for a wall in between.
    places, directions = flat_walk()
    depth, u = depth_rows(places, directions)
    share = covisibility(places, directions, depth, u)
    for i, j in ((0, 2), (0, 20), (3, 35), (10, 12), (5, 30), (40, 9)):
        c, s = math.cos(directions[i]), math.sin(directions[i])
        count = 0
        for z, uu in zip(depth[i], u):
            p = places[i] + z * np.array([c + uu * s, s - uu * c])
            way = p - places[j]
            front = way @ [math.cos(directions[j]), math.sin(directions[j])]
            right = way @ [math.sin(directions[j]), -math.cos(directions[j])]
            if front <= 0 or abs(right / front) >= 0.7:
                continue
            walk = places[j] + np.linspace(0, 0.97, 400)[:, None] * way
            blocked = np.any((np.abs(walk[:, 0] - 4) < 2) & (np.abs(walk[:, 1] - 3) < 0.4))
            count += not blocked
        assert abs(share[i, j] - count / len(u)) <= 0.1, (i, j)


@app.function
def test_pairs():
    true = true_pairs()
    chosen = pairs_to_match(walk_covisibility())
    assert (len(true), len(chosen), len(true & chosen), 54 * 53 // 2) == (423, 444, 417, 1431)
    far = {p for p in true if p[1] - p[0] > 18}
    next_only = {(i, j) for i in range(54) for j in range(i + 1, min(54, i + 4))}
    assert len(far) == 180 and len(next_only) == 156 and not far & next_only
    # A drifting path loses the pairs of the two rounds first, for each of ten random walks.
    for seed in range(10):
        got = pairs_to_match(walk_covisibility(10, seed))
        assert len(got & far) / len(far) < len(got & (true - far)) / len(true - far)
    # The largest number of pairs that the rule gives for 100 frames.
    assert 100 * 20 + sum(100 - k for k in (1, 2, 3)) == 2294


@app.function
def test_the_nearest_valley():
    # Second way: the place after the adjustment is the truth plus a whole number of window distances.
    for distance in (0.4, 0.7, 1.0, 1.5):
        for off in np.arange(-1.5, 1.51, 0.1):
            if abs(abs(off / distance) % 1 - 0.5) < 0.03:
                continue  # exactly between two windows the noise decides
            place, error = adjust(0.6 + off, distance)
            assert abs(place - 0.6 - distance * round(off / distance)) < 0.01 and error < 1
    assert abs(adjust(0.6 + 0.7, 1.0)[0] - 1.6) < 0.01


@app.function
def test_the_check():
    assert accept(100, 90, 2.0) and not accept(100, 87, 0.5) and not accept(100, 100, 2.1)
    assert not accept(100, 0, float("inf"))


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
    # A camera for every video frame

    You walk through a room with a phone and film. Before a robot can practice there in simulation, one question comes first.
    Where was the camera in each frame? The program COLMAP answers it. It looks for the same small details in many frames.
    A plain white wall has no details, and a fast turn leaves few frames that show the same place.
    Then COLMAP can lose frames, or the path breaks into pieces.

    So the project has a second way. A neural network, LingBot-Map, reads the frames in their order and gives a camera for each one.
    Its answer is complete but less exact, so COLMAP's tools refine it afterwards.
    This notebook shows why both parts are needed, and how far you can trust the result.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The network and its refinement, as one stage | [`poses_lingbot.py`](../../real2sim2real/plugins/poses_lingbot.py) |
    | The test on 49 game scenes | [`benchmarks/omniworld/`](../../real2sim2real/benchmarks/omniworld/README.md) |
    | The numbers of the network, and of COLMAP | [`omniworld_lingbot.json`](../../real2sim2real/results/omniworld_lingbot.json), [`omniworld_geometry.json`](../../real2sim2real/results/omniworld_geometry.json) |

    | Term | Meaning |
    |:---|:---|
    | pose | The place of the camera and the direction in which it looks |
    | reprojection error | The distance in pixels between a detail in the photo and the place where the model puts it |
    | bundle adjustment | It moves cameras and points together until the reprojection errors are as small as possible |

    Sources: Chen et al., LingBot-Map: Geometric Context Transformer for Streaming 3D Reconstruction, 2026, [arXiv 2604.14141](https://arxiv.org/abs/2604.14141).
    The test scenes: Zhou et al., OmniWorld, 2025, [arXiv 2509.12201](https://arxiv.org/abs/2509.12201).
    Photos without details, lost frames and split models: the [COLMAP tutorial](https://colmap.github.io/tutorial.html).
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
    ## 1. How good is a camera path?

    We need a number for "wrong". Photos do not fix the size, the starting point and the axes of a path (T1).
    So we first turn, shift and scale the found path until it lies best on the true one. Then we measure the distances that are left.
    Their root mean square is the absolute trajectory error, ATE. We divide it by the length $L$ of the path:

    $$\text{path error} = \frac{\text{ATE}}{L},\qquad \text{ATE} = \sqrt{\frac{1}{n}\sum_{k=1}^{n} \lVert \hat p_k - p_k\rVert^2}.$$

    Here $n$ is the number of frames, and $p_k$ is the true place of camera $k$ in metres. The found place after the fit is $\hat p_k$.
    On a path of 10 m, an ATE of 5 cm is a path error of 0.5 %.

    The reference must come from somewhere. We took 49 scenes from computer games, 100 frames each. The game gives the depth of each pixel.
    The authors of the data set estimated the cameras, so the reference is an estimate too. Below, "true" means this reference.
    A path is good if it has enough frames and a path error below a limit $t$. The project uses 95 frames and 1 %.
    Predict before you drag: which method wins if the limit gets strict?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    rule = mo.ui.anywidget(
        TangleLatex(
            latex=r"\text{good}\iff \text{frames placed}\ \ge \note{ff}{\tangle{f}}\quad\text{and}\quad \frac{\text{ATE}}{L} < \note{tt}{\tangle{t}}\ \%",
            parameters={
                "f": {"value": 95, "min_value": 10, "max_value": 100, "step": 1, "digits": 0, "color": DATA},
                "t": {"value": 1.0, "min_value": 0.05, "max_value": 5.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={"ff": "of 100", "tt": "limit"},
            theme="light",
        )
    )
    return (rule,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, rule):
    _f, _t = int(rule.values["f"]), rule.values["t"]
    _names = ["COLMAP", "network alone", "network, then matches"]
    _grid = np.geomspace(0.04, 31, 90)
    _rows = [{"t": float(g), "n": n, "m": m} for g in _grid for m, n in zip(_names, good_scenes(g, _f))]
    _now = good_scenes(_t, _f)
    rule_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 42, marginRight: 20,
            x: { type: "log", domain: [0.04, 31], ticks: [0.05, 0.1, 0.3, 1, 3, 10, 30], tickFormat: d => String(d), label: "limit for the path error, % of the path" },
            y: { domain: [0, 50], grid: true, label: "good scenes of 49" },
            color: { legend: true, domain: names, range: ["#b45b1b", "#6f5cbd", "#246bce"] },
            marks: [
                Plot.ruleX([t], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "n", stroke: "m", strokeWidth: 2, curve: "step-after" }),
                Plot.dot(now, { x: "t", y: "n", fill: "m", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "names": _names, "t": _t, "now": [{"t": _t, "n": n, "m": m} for m, n in zip(_names, _now)]},
        width=640,
        height=290,
    )
    mo.vstack(
        [
            rule,
            rule_plot,
            mo.md(rf"""
            Each line counts the good scenes for every limit. The dashed line is your limit. At {_t:.2f} % and {_f} frames:
            COLMAP **{_now[0]}**, the network alone **{_now[1]}**, the network with matches **{_now[2]}** of 49.
            The network places every frame, so the frame count matters for COLMAP only.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _strict, _loose, _usual = good_scenes(0.3), good_scenes(3.0), good_scenes(1.0)
    mo.md(rf"""
    **Analogy.** One archer hits the middle or misses the target. The other one always hits the target and seldom the middle.
    How strict you count decides who is better.

    **Do.** Predict first, then drag to check:

    1. Set the limit to 0.30 %. Which method is last?
    2. Set the limit to 3.00 %. Which method is last now?
    3. Go back to 1.00 % and lower the frames to 10. How many scenes does COLMAP gain?

    **Observe.** At 0.30 % the counts are {_strict[0]}, {_strict[1]} and {_strict[2]}: the network alone is far behind.
    At 3.00 % they are {_loose[0]}, {_loose[1]} and {_loose[2]}: now COLMAP is last. The network is never far off, and seldom close.
    Lower the frame count to 10, and COLMAP gains {good_scenes(1.0, 10)[0] - _usual[0]} scene.
    So lost frames are not its main problem. In 12 of its 16 bad scenes it placed at least 95 frames and still got the path wrong.
    The result file does not say why a scene failed.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_rule = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_rule])
    return (check_rule,)


@app.cell(hide_code=True)
def _(check_rule, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_rule.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Small steps add up

    Why is a network that sees every frame not exact? Think of the simplest way to build a path: put the steps from frame to frame together.
    Each step has a small error, and every later camera carries it along. This is called drift.

    Split the error of one step into two parts. A constant part $b$ always points the same way. A random part has the spread $\sigma$ in each direction.
    After $n$ steps the constant part has grown to $n\,b$. Random errors partly cancel. Their variances add (T2), so their sum grows like $\sqrt{n}$.
    Both errors are in millimetres. The 2 in the formula stands for the two directions of the floor.

    The toy is a walk in a circle, with 10 cm for each step. So the last frame stands where the first one stood.
    LingBot-Map is no pure chain, because it keeps a memory of earlier frames. The toy shows what such a memory has to fight.
    Predict before you drag: from how many steps on is the constant part the larger one?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    steps = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{error at the end} &= \sqrt{(n\,b)^2 + 2n\,\sigma^2},\qquad n = \note{nn}{\tangle{n}} \\[6pt]"
                r"b &= \note{bb}{\tangle{b}}\ \text{mm},\qquad \sigma = \note{ss}{\tangle{s}}\ \text{mm}"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 100, "min_value": 10, "max_value": 400, "step": 10, "digits": 0, "color": DATA},
                "b": {"value": 2.0, "min_value": 0.0, "max_value": 6.0, "step": 0.1, "digits": 1, "color": STATE},
                "s": {"value": 10.0, "min_value": 0.0, "max_value": 30.0, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
            },
            notes={"nn": "steps", "bb": "constant part", "ss": "random part"},
            theme="light",
        )
    )
    return (steps,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, steps):
    _n, _b, _s = int(steps.values["n"]), steps.values["b"], steps.values["s"]
    _parts = ["constant part", "random part", "together"]
    _rows = [{"n": int(k), "e": float(e) / 10, "part": p} for k in range(0, 401, 10) for p, e in zip(_parts, drift(k, _b, _s))]
    _end = drift(_n, _b, _s)
    grow_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40,
            x: { domain: [0, 400], label: "steps" }, y: { label: "error, cm", grid: true },
            color: { legend: true, domain: parts, range: ["#246bce", "#b45b1b", "#444444"] },
            marks: [
                Plot.ruleX([n], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "n", y: "e", stroke: "part", strokeWidth: 2 }),
                Plot.dot(now, { x: "n", y: "e", fill: "part", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "parts": _parts, "n": _n, "now": [{"n": _n, "e": float(e) / 10, "part": p} for p, e in zip(_parts, _end)]},
        width=330,
        height=300,
    )
    _true, _found = round_walk(_n), chain(_n, _b, _s)
    walk_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, aspectRatio: 1, marginLeft: 40, marginBottom: 40,
            x: { label: "metres", nice: true, ticks: 5 }, y: { label: null, nice: true, ticks: 5 },
            color: { legend: true, domain: ["true walk", "chain of steps"], range: ["#9aa5b1", "#a23b78"] },
            marks: [
                Plot.line(rows, { x: "x", y: "y", stroke: "path", strokeWidth: 2 }),
                Plot.dot(ends, { x: "x", y: "y", fill: "path", r: 5 }),
            ],
        })
        """,
        variables={"rows": [{"x": float(p.real), "y": float(p.imag), "path": w} for w, q in (("true walk", _true), ("chain of steps", _found)) for p in q],
                   "ends": [{"x": float(_true[-1].real), "y": float(_true[-1].imag), "path": "true walk"},
                            {"x": float(_found[-1].real), "y": float(_found[-1].imag), "path": "chain of steps"}]},
        width=310,
        height=300,
    )
    _many = np.mean([path_error(chain(_n, _b, _s, k), _true) for k in range(60)]) / (_n * 0.1) * 100
    mo.vstack(
        [
            steps,
            mo.hstack([grow_plot, walk_plot], justify="start", gap=1),
            mo.md(rf"""
            Left: the typical error at the end. Right: one random walk, seen from above. The dots are the last frames, and the true one closes the circle.

            The walk is {_n * 0.1:.0f} m long. Constant part {_end[0] / 10:.1f} cm, random part {_end[1] / 10:.1f} cm, together **{_end[2] / 10:.1f} cm**.
            The path error of section 1, mean of 60 such walks: **{_many:.2f} %**. This is the toy, not a measurement.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _a, _b, _c = (float(v) / 10 for v in drift(100, 2, 10))
    _long = [float(v) / 10 for v in drift(400, 2, 10)]
    _pct = {n: np.mean([path_error(chain(n, 0, 10, k), round_walk(n)) for k in range(60)]) / (n * 0.1) * 100 for n in (100, 400)}
    mo.md(rf"""
    **Analogy.** You cross a lake at night and count your strokes. The wind pushes you to one side, a little with each stroke.
    The waves push you left and right, and much of that cancels.

    **Do.** Predict first, then drag to check:

    1. Go from 100 to 400 steps. By which factor does each part grow?
    2. Go back to 100 steps and find $n$ where the two parts are equal.
    3. Set $b = 0$ and compare the path error at 100 and at 400 steps. Does a longer walk look worse?

    **Observe.** At 100 steps the parts are {_a:.1f} cm and {_b:.1f} cm, together {_c:.1f} cm. At 400 steps they are {_long[0]:.1f} cm and {_long[1]:.1f} cm.
    So the constant part grew by 4 and the random part by 2. They are equal at $n = 2\,(\sigma/b)^2 = 50$.
    With $b = 0$ the path error falls from {_pct[100]:.2f} % to {_pct[400]:.2f} %, although the error in centimetres grew.
    So a percentage needs its path length beside it. The fit also removes a part of the drift, which makes the number smaller than the gap at the end.

    A real camera also turns, and a wrong turn bends all later steps. Such errors grow even faster: see [Measuring a visual odometry](../robotics/27_vo_metrics.py), section 1.
    In [LiDAR-inertial odometry](../../fundamentals/lidar_inertial_odometry/README.md) you can watch a chain of laser scans drift along a bare corridor.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_steps = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_steps])
    return (check_steps,)


@app.cell(hide_code=True)
def _(check_steps, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_steps.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Which frames see the same wall?

    To remove drift, you need frames that show the same place, best of all from different times. Matches between them tie the path together.
    [Graph SLAM](../../mobile_robotics/lecture16_graph_slam/README.md) calls such a tie a loop closure and solves for the path.

    You could match every frame with every other one. For 100 frames these are 4,950 pairs (T3). Frames that show different walls have nothing to match.
    Here the rough answer of the network helps. It gives a pose and a depth for each pixel, so each pixel becomes a point in the room.
    Put the points of frame $i$ into frame $j$ (T4). A point counts if it lands inside the picture and at the depth that frame $j$ sees there.
    The share of points that count is the covisibility $c_{ij}$. A wall in between fails the depth test.

    The toy is a flat from above with a block in the middle. A camera walks around it one and a half times and takes 54 frames.
    For each frame the plugin keeps the best $k$ partners with a share of at least $m$. It also keeps the next three frames.
    The third number lets the found path drift, by a random step for each frame.
    Predict before you drag: which pairs get lost first when the path drifts?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    choose = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{match} &\iff \text{best } k = \note{kk}{\tangle{k}},\quad \min(c_{ij}, c_{ji}) \ge m = \note{mm}{\tangle{m}} \\[6pt]"
                r"\text{drift} &= \note{dd}{\tangle{d}}\ \text{cm for each frame}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 0.15, "min_value": 0.05, "max_value": 0.85, "step": 0.1, "digits": 2, "color": WEIGHT},
                "k": {"value": 20, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": DATA},
                "d": {"value": 0.0, "min_value": 0.0, "max_value": 10.0, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
            },
            notes={"mm": "least share", "kk": "partners of a frame", "dd": "error of the path"},
            theme="light",
        )
    )
    return (choose,)


@app.cell(hide_code=True)
def _(ObservablePlot, choose, mo):
    _m, _k, _d = choose.values["m"], int(choose.values["k"]), choose.values["d"]
    _share = walk_covisibility(_d)
    _pairs, _true = pairs_to_match(_share, _m, _k), true_pairs()
    _places, _ = flat_walk()
    _far = {p for p in _true if p[1] - p[0] > 18}
    _mine = sorted(j if i == 6 else i for i, j in _pairs if 6 in (i, j))
    flat_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, aspectRatio: 1, marginLeft: 20, marginBottom: 25, x: { axis: null, domain: [-0.1, 8.1] }, y: { axis: null, domain: [-0.1, 6.1] },
            marks: [
                Plot.link(walls, { x1: "0", y1: "1", x2: "2", y2: "3", stroke: "#444444", strokeWidth: 2 }),
                Plot.link(links, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeOpacity: 0.5 }),
                Plot.dot(cams, { x: "x", y: "y", fill: d => d.round == 1 ? "#6f5cbd" : "#147a68", r: 3 }),
                Plot.dot([me], { x: "x", y: "y", fill: "#b45b1b", r: 6 }),
            ],
        })
        """,
        variables={
            "walls": flat_walls().tolist(),
            "cams": [{"x": float(x), "y": float(y) + (0.09 if i >= 36 else -0.09), "round": 1 + (i >= 36)} for i, (x, y) in enumerate(_places)],
            "links": [{"x1": float(_places[6, 0]), "y1": float(_places[6, 1]) - 0.09, "x2": float(_places[j, 0]),
                       "y2": float(_places[j, 1]) + (0.09 if j >= 36 else -0.09)} for j in _mine],
            "me": {"x": float(_places[6, 0]), "y": float(_places[6, 1]) - 0.09}},
        width=330,
        height=270,
    )
    _marks = np.zeros((54, 54))
    for _i, _j in _pairs:
        _marks[_i, _j] = 1
    share_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 40, aspectRatio: 1,
            x: { domain: [0, 54], label: "frame j" }, y: { domain: [54, 0], label: "frame i" },
            color: { type: "linear", scheme: "blues", domain: [0, 1], legend: true, label: "share c", ticks: [0.2, 0.4, 0.6, 0.8] },
            marks: [
                Plot.raster(z, { width: 54, height: 54, x1: 0, x2: 54, y1: 0, y2: 54, imageRendering: "pixelated" }),
                Plot.dot(pairs, { x: "0", y: "1", r: 1.6, fill: "#b45b1b" }),
                Plot.frame({ stroke: "#888888" }),
            ],
        })
        """,
        variables={"z": [round(float(v), 2) for v in np.minimum(_share, _share.T).ravel()], "pairs": [[j + 0.5, i + 0.5] for i, j in sorted(_pairs)]},
        width=310,
        height=330,
    )
    mo.vstack(
        [
            choose,
            mo.hstack([flat_plot, share_plot], justify="start", align="center", gap=1),
            mo.md(rf"""
            Left: the flat, with the first round in purple and the second in green. The lines join one frame of the first round (orange) with its partners.
            Right: the covisibility of all pairs. Each orange dot is a pair that gets matched.

            The rule matches **{len(_pairs)}** of 1,431 pairs. {len(_true)} pairs really share 15 % of their view or more, and **{len(_pairs & _true)}** of them are in.
            Of these, {len(_far)} tie the two rounds together, and **{len(_pairs & _far)}** of them are in.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _true = true_pairs()
    _far = {p for p in _true if p[1] - p[0] > 18}
    _near = _true - _far
    _all, _few = pairs_to_match(walk_covisibility()), pairs_to_match(walk_covisibility(), partners=5)
    _lost, _strict = pairs_to_match(walk_covisibility(10)), pairs_to_match(walk_covisibility(), 0.85)
    mo.md(rf"""
    **Analogy.** You want to know which guests of a party met. Nobody asks every pair. You ask who stood in the same room at the same time.

    **Do.** Predict first, then drag to check:

    1. Lower the partners from 20 to 5. Which dots disappear first?
    2. Set them back to 20 and raise the drift to 10 cm. What happens to the dots in the upper right corner?
    3. Set the drift to 0 and raise the least share to 0.85. What is left?

    **Observe.** Without drift the rule matches {len(_all)} of 1,431 pairs. It finds {len(_all & _true)} of the {len(_true)} pairs with a common view.
    With 5 partners, {len(_few & _far)} of the {len(_far)} pairs between the rounds are left. Frames that follow each other share more and take the places.
    With 10 cm of drift for each frame, {len(_lost & _near)} of the {len(_near)} pairs within a round are left. Between the rounds only {len(_lost & _far)} of {len(_far)} are left.
    Neighbours drift together, so they still agree. Frames from different rounds do not.
    So the path of the network must be roughly right, but it need not be exact.
    With a least share of 0.85, {len(_strict)} pairs are left. Only {len(_strict & _far)} of them tie the rounds together.

    For 100 frames the plugin matches at most 100 x 20 + 294 = 2,294 pairs, less than half of all 4,950. The result file does not count the real number.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_choose = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_choose])
    return (check_choose,)


@app.cell(hide_code=True)
def _(check_choose, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_choose.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Refine the path, then check it

    Now the matches make the path more exact. Bundle adjustment starts at the poses of the network and moves the cameras until the matched details fit.
    In our test the median path error fell from 0.60 % to 0.15 %. But the adjustment only walks downhill, to the nearest valley.

    This toy shows why the start matters. A camera looks straight at a wall 3 m away, and all windows are equal, $d$ metres apart.
    It stands at 0.60 m, and the start is wrong by $e$. Each window in the photo is matched with the window that the start puts nearest to it.
    Then the camera moves to the place that fits best, and we match again.

    Afterwards the plugin checks the result. At least 90 % of the frames need enough matched points. The median reprojection error must be 2 pixels or less.
    If a condition fails, the path of the network stays.
    Predict before you drag: how far may the start be off, for windows 1 m apart?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    valley = mo.ui.anywidget(
        TangleLatex(
            latex=r"\text{right valley}\iff \lvert e\rvert < \frac{d}{2},\qquad e = \note{ee}{\tangle{e}}\ \text{m},\qquad d = \note{dd}{\tangle{d}}\ \text{m}",
            parameters={
                "e": {"value": 0.3, "min_value": -1.5, "max_value": 1.5, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "d": {"value": 1.0, "min_value": 0.4, "max_value": 1.5, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={"ee": "error of the start", "dd": "window distance"},
            theme="light",
        )
    )
    return (valley,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, valley):
    _e, _d = valley.values["e"], valley.values["d"]
    _place, _px = adjust(0.6 + _e, _d)
    _grid = np.arange(-1.0, 2.2001, 0.01)
    valley_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginRight: 20, marginTop: 30,
            x: { domain: [-1, 2.2], label: "place of the camera along the wall, m" }, y: { label: "median error, pixels", grid: true, domain: [0, 130] },
            marks: [
                Plot.ruleX([0.6], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.text([[0.6, 130]], { text: ["true place"], dy: -8, fill: "#147a68" }),
                Plot.line(rows, { x: "x", y: "y", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.ruleY([2], { stroke: "#a23b78", strokeDasharray: "4,4" }),
                Plot.dot([start], { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2, fill: "white", r: 6 }),
                Plot.dot([end], { x: "x", y: "y", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"rows": [{"x": float(g), "y": window_fit(float(g), _d)[0]} for g in _grid],
                   "start": {"x": 0.6 + _e, "y": window_fit(0.6 + _e, _d)[0]}, "end": {"x": _place, "y": _px}},
        width=640,
        height=260,
    )
    mo.vstack(
        [
            valley,
            valley_plot,
            mo.md(rf"""
            The curve shows how badly the windows fit at each place. White dot: the start. Blue dot: the end. Dashed: the limit of 2 pixels.

            The adjustment ends at {_place:.2f} m with a median error of {_px:.2f} pixels, so the check says **{"accepted" if accept(100, 100, _px) else "refused"}**.
            The true place is 0.60 m. The camera is off by **{abs(_place - 0.6):.2f} m**. This is the toy, not a measurement.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _right, _wrong = adjust(0.9, 1.0), adjust(1.3, 1.0)
    mo.md(rf"""
    **Analogy.** You look for your seat in a dark cinema and count the rows. If you start one row off, the seat still fits, and your ticket is for another row.

    **Do.** Predict first, then drag to check:

    1. Keep $d = 1.00$ and raise $e$ from 0.30 to 0.70. What happens to the blue dot?
    2. Compare the median error of both cases. Can the check tell them apart?
    3. Keep $e = 0.70$ and raise $d$ to 1.50. Why is the result right again?

    **Observe.** From $e = 0.30$ the camera ends at {_right[0]:.2f} m, with {_right[1]:.2f} pixels. From $e = 0.70$ it ends at {_wrong[0]:.2f} m, with {_wrong[1]:.2f} pixels.
    The second result is one window too far, and it fits equally well. All valleys have the same depth, and the check sees only the depth.
    With $d = 1.50$ half the distance is 0.75 m, so the start lies in the right valley again.
    Real rooms have such rows too: tiles, shelves, chairs around a table.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _c = refinement_counts()
    _rows = [{"a": r[2], "b": r[3], "c": "refused" if not r[4] else "better" if r[3] < r[2] else "worse"} for r in measured_paths()]
    refine_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 55, marginBottom: 42, marginRight: 20,
            x: { type: "log", domain: [0.18, 4], ticks: [0.2, 0.5, 1, 2, 4], tickFormat: d => String(d), label: "path error of the network, %" },
            y: { type: "log", domain: [0.035, 4], ticks: [0.05, 0.1, 0.2, 0.5, 1, 2, 4], tickFormat: d => String(d), label: "path error of the result, %", grid: true },
            color: { legend: true, domain: ["better", "worse", "refused"], range: ["#246bce", "#b45b1b", "#777777"] },
            marks: [
                Plot.line([[0.18, 0.18], [4, 4]], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleY([1], { stroke: "#147a68" }),
                Plot.text([[0.19, 1]], { text: ["limit 1 %"], dy: -7, textAnchor: "start", fill: "#147a68" }),
                Plot.dot(rows, { x: "a", y: "b", fill: "c", r: 4.5, fillOpacity: 0.85 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=560,
        height=360,
    )
    mo.vstack(
        [
            mo.md(r"""
            ### What the check did on the 49 scenes

            Here a reference path exists, so we can check the check.
            """),
            refine_plot,
            mo.md(rf"""
            Each dot is one scene. Below the dashed line the refinement helped, above it the refinement did harm.

            The check accepted {_c["accepted"]} of 49 refinements. **{_c["better"]}** of them were really better than the network, and **{_c["worse"]}** were worse.
            {_c["repaired"]} paths crossed the limit of 1 % in the right direction. {_c["spoiled"]} good paths became bad.
            The one refused scene had enough points in only 87 of 100 frames. It kept the path of the network, with an error of 1.21 %.

            So the check is useful and not perfect. The file does not tell what went wrong in the {_c["worse"]} scenes.
            The report of the plugin also lists sudden turns of the camera above 30 degrees. It listed none in any of the 49 scenes, so it gave no warning here.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    check_valley = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_valley])
    return (check_valley,)


@app.cell(hide_code=True)
def _(check_valley, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_valley.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: how the errors of a chain grow": mo.md(r"""
            The error of step $k$ is $b + r_k$. The part $r_k$ is random, with mean 0 and the spread $\sigma$ in each of two directions.
            After $n$ steps the sum is $n\,b + r_1 + \dots + r_n$. The random parts are independent, so their variances add (T2).
            In each direction the variance is $n\,\sigma^2$, and for both directions together $2n\,\sigma^2$.
            The mean of the squared distance is the square of the constant part plus this variance:

            $$(n\,b)^2 + 2n\,\sigma^2.$$

            Its root is the formula of section 2. For $n = 100$, $b = 2$ mm and $\sigma = 10$ mm it is $\sqrt{40000 + 20000} \approx 245$ mm.
            Both parts are equal for $n\,b = \sigma\sqrt{2n}$, which gives $n = 2(\sigma/b)^2$. `test_drift_against_many_walks` takes 4,000 random walks.
            """),
            "Derivation: turn, scale and shift in one number": mo.md(r"""
            Write a place on the floor as a complex number $x + iy$. Multiplying by a complex number $a$ turns and scales the path at once.
            The shift disappears if both paths have their mean at zero. Now minimize $\sum_k \lvert t_k - a f_k\rvert^2$ over $a$.
            This is a parabola, and its lowest point is

            $$a = \frac{\sum_k \bar f_k\, t_k}{\sum_k \lvert f_k\rvert^2}.$$

            Here $f_k$ is the found and $t_k$ the true place, and the bar flips the sign of the imaginary part.
            The benchmark does the same in 3D with the method of Umeyama. `test_the_fit_against_a_search` solves it with four real unknowns.
            """),
            "Why the valleys have equal depth": mo.md(r"""
            Move the camera by exactly one window distance $d$. Every window now lands where its neighbour was (T4), and the windows look the same.
            So the new place explains the photo as well as the old one. The valleys lie $d$ apart, and the ridge lies in the middle, at $d/2$.
            One window that looks different would break the tie. `test_the_nearest_valley` tries starts for four window distances.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured_summary()
    _both, _first, _second, _none = two_runs()
    _rows = "\n".join(
        f"    | {name} | {n} | {_m[name][0]:.2f} % ({_m[name][1]:.2f} to {_m[name][2]:.2f}) | {np.median([r[k] for r in measured_paths()]):.2f} % | {max(r[k] for r in measured_paths()):.1f} % |"
        for k, (name, n) in enumerate(zip(("COLMAP", "network alone", "network, then matches"), good_scenes(1.0)), start=1))
    mo.md(rf"""
    ## 5. When to trust a path

    | Method | Good scenes of 49 | Mean path error (95 % interval) | Median | Worst scene |
    |:---|:---:|:---:|:---:|:---:|
{_rows}

    Why not run COLMAP first, and the network only if COLMAP loses frames? That gives 35 good scenes, not 44.
    In 12 of its 16 bad scenes COLMAP placed 95 frames or more, so nothing asked for the network.

    Its answer can also change from one run to the next. We ran it twice on the same scenes.
    {_both} scenes were good in both runs, {_first} only in the first, {_second} only in the second and {_none} in neither.
    The second run is no clean repeat: it had no limit on threads, and {_m["crashed"]} of its processes crashed.
    COLMAP also draws random samples: see RANSAC in [COLMAP](21_colmap_sfm.py). Two runs cannot tell how much each cause did. We ran the network stage only once.

    | Your video | Try first | What the 49 scenes say |
    |:---|:---|:---|
    | Many details, slow walk | COLMAP | In its 33 good scenes the median error is 0.15 %, the same as for the network with matches. It needs no GPU |
    | COLMAP loses frames, or its path looks wrong | `poses.lingbot` | 44 good scenes instead of 33 |
    | Photos without an order in time | not this network | It reads frames in order. For a few photos see [VGGT](25_vggt_few_photos.py) |

    For 100 frames the network took {_m["network_s"]:.0f} s and the whole stage {_m["stage_s"]} s on average, on one GPU with {_m["gpu_gib"]} GiB in use.
    COLMAP took {_m["colmap_s"]} s on processors without a GPU, so the two times do not compare.

    All scenes come from computer games. The test holds no phone film, and no robot drove along these paths.
    The reference cameras are estimates too, so a part of each path error can come from the reference.
    The authors of the network trained it on game videos too, and some games can be in both sets.
    Before you trust your own path, look at it from above. Film the start again at the end, and check that the path closes.
    The size is still open (T1). [The metric world](04_metric_world.py) shows where the metres come from.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 6. Teach back

            **Teach back.** A colleague filmed a long corridor with equal doors. They say: "The reprojection error is 0.4 pixels, so the path is right."
            What does this number show? What can still be wrong, and how would you find it?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            It shows that the cameras fit the matched details. If the matches are shifted by one door, they fit as well.
            Then the corridor is too short or too long by one door distance, and the error stays small.
            Measure the length of the corridor, or count the doors in the film and in the model.
            """)}),
            mo.md(r"""
            **Gap check.** If the equal doors did not come to mind, reread section 4. If you would trust 100 placed frames, reread section 1.
            For the solver behind the refinement, see [bundle adjustment in a sliding window](../robotics/26_sliding_window_ba.py).
            For the next step, from cameras and masks to separate things, see [Photos vote on what belongs to a thing](27_photos_vote.py).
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
