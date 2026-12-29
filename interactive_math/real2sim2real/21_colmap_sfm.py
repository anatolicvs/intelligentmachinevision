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
    """Numbers of the kitchen scan, from real2sim2real/results/public_scan_kitchen.json (key in each comment)."""
    return {
        "width": 779,  # stages["capture.images"].result.width
        "height": 520,  # stages["capture.images"].result.height
        "frames": 25,  # stages["capture.images"].result.frames
        "registered": 24,  # stages["poses.colmap"].result.registered
        "points": 1905,  # stages["poses.colmap"].result.points
        "mean_error_px": 0.35934478819511245,  # stages["poses.colmap"].result.mean_reprojection_error_px
        "camera_model": "PINHOLE",  # stages["poses.colmap"].result.camera_model
        "focal_px": 808.8805256953618,  # stages["poses.colmap"].result.focal_px
        "seconds": 3.2,  # stages["poses.colmap"].seconds
    }


@app.function
def pycolmap_defaults():
    """Option defaults of pycolmap 3.12.6 that the plugin leaves as they are (option class and name in each comment)."""
    return {
        "max_ratio": 0.8,  # SiftMatchingOptions().max_ratio
        "max_distance": 0.7,  # SiftMatchingOptions().max_distance (an angle between unit descriptors, radians)
        "cross_check": True,  # SiftMatchingOptions().cross_check
        "max_num_features": 8192,  # SiftExtractionOptions().max_num_features; plugins.yaml max_features is also 8192
        "two_view_min_inliers": 15,  # TwoViewGeometryOptions().min_num_inliers
        "two_view_max_error_px": 4.0,  # TwoViewGeometryOptions().ransac.max_error
        "default_focal_length_factor": 1.2,  # ImageReaderOptions().default_focal_length_factor
        "init_min_num_inliers": 100,  # IncrementalPipelineOptions().mapper.init_min_num_inliers
        "init_min_tri_angle_deg": 16.0,  # IncrementalPipelineOptions().mapper.init_min_tri_angle
        "abs_pose_min_num_inliers": 30,  # IncrementalPipelineOptions().mapper.abs_pose_min_num_inliers
        "filter_max_reproj_error_px": 4.0,  # IncrementalPipelineOptions().mapper.filter_max_reproj_error
        "filter_min_tri_angle_deg": 1.5,  # IncrementalPipelineOptions().mapper.filter_min_tri_angle
        "ba_refine_focal_length": True,  # IncrementalPipelineOptions().ba_refine_focal_length
        "ba_refine_principal_point": False,  # IncrementalPipelineOptions().ba_refine_principal_point
    }


@app.function
def lowe_2004():
    """Lowe, "Distinctive image features from scale-invariant keypoints", IJCV 60(2), 2004, section 7.1."""
    return {"ratio": 0.8, "false_removed": 0.90, "correct_lost": 0.05}


@app.function
def unit_rows(a):
    """Rows scaled to length 1."""
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


@app.function
def toy_descriptors(n_db=300, n_query=200, rank=12, seed=0):
    """A seeded toy descriptor space: 128 numbers, spread along `rank` hidden directions around one mean.

    Returns the database of photo 2, the noise directions of the true queries, and queries without a partner.
    """
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(rank, 128)) / math.sqrt(128 * rank)
    base = unit_rows(np.abs(rng.normal(size=128)))

    def draw(k):
        return unit_rows(base + rng.normal(size=(k, rank)) @ A)

    db = draw(n_db)
    noise = rng.normal(size=(n_query, 128)) / math.sqrt(128)
    return db, noise, draw(n_query)


@app.function
def best_two(q, db):
    """For each query: index of the nearest database row, its angle and the second-best angle (radians)."""
    ang = np.arccos(np.clip(q @ db.T, -1.0, 1.0))
    order = np.argsort(ang, axis=1)[:, :2]
    rows = np.arange(len(q))
    return order[:, 0], ang[rows, order[:, 0]], ang[rows, order[:, 1]]


@app.function
def match_one_way(q, db, max_ratio, max_distance):
    """COLMAP's one-way rule (src/colmap/feature/sift.cc, lines 734 to 788): -1 where the match fails.

    A match fails when its angle exceeds max_distance, or when best >= max_ratio x second best.
    """
    idx, d1, d2 = best_two(q, db)
    ok = (d1 <= max_distance) & (d1 < max_ratio * d2)
    return np.where(ok, idx, -1)


@app.function
def match_cross_checked(q, db, max_ratio, max_distance):
    """Keep a match only when each side picks the other (sift.cc, lines 790 to 826)."""
    fwd = match_one_way(q, db, max_ratio, max_distance)
    back = match_one_way(db, q, max_ratio, max_distance)
    keep = (fwd >= 0) & (back[np.maximum(fwd, 0)] == np.arange(len(q)))
    return np.where(keep, fwd, -1)


@app.function
def ratio_toy(sigma, max_ratio, max_distance):
    """Ratio test on the toy: true queries are noisy copies of database rows 0 ... n-1; false queries have no partner."""
    db, noise, false_q = toy_descriptors()
    n = len(noise)
    true_q = unit_rows(db[:n] + sigma * noise)
    q = np.vstack([true_q, false_q])
    idx, d1, d2 = best_two(q, db)
    m = match_cross_checked(q, db, max_ratio, max_distance)
    one = match_one_way(q, db, max_ratio, max_distance)
    right = np.arange(n)
    return {
        "ratio_true": d1[:n] / d2[:n], "ratio_false": d1[n:] / d2[n:], "d1_true": d1[:n], "d1_false": d1[n:],
        "kept_true": float(np.mean(one[:n] == right)), "kept_false": float(np.mean(one[n:] >= 0)),
        "kept_true_cc": float(np.mean(m[:n] == right)), "kept_false_cc": float(np.mean(m[n:] >= 0)),
    }


@app.function
def sci(x):
    """LaTeX text of a number in scientific form, for example 1.24 \\times 10^{-3}."""
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    return f"{x / 10 ** e:.2f} \\times 10^{{{e}}}"


@app.function
def skew(t):
    """Cross-product matrix: skew(t) @ v = t x v."""
    return np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])


@app.function
def rot_y(deg):
    """Turn about the camera y axis (the vertical of an upright OpenCV camera)."""
    a = math.radians(deg)
    return np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])


@app.function
def kitchen_K():
    """K of the kitchen photos: the COLMAP focal length and the middle of the picture as principal point."""
    m = measured()
    f = m["focal_px"]
    return np.array([[f, 0.0, (m["width"] - 1) / 2], [0.0, f, (m["height"] - 1) / 2], [0.0, 0.0, 1.0]])


@app.function
def two_view(b, psi_deg):
    """Camera 2 sits b metres right of camera 1 and turns by psi about the vertical.

    Returns R and t of cam2_from_cam1 (X2 = R X1 + t), E = [t]x R, F = K^-T E K^-1, and six scene points.
    """
    R12 = rot_y(psi_deg)  # columns: the axes of camera 2 in camera 1
    C2 = np.array([b, 0.0, 0.0])
    R, t = R12.T, -R12.T @ C2
    E = skew(t) @ R
    Ki = np.linalg.inv(kitchen_K())
    F = Ki.T @ E @ Ki
    rng = np.random.default_rng(3)
    X = np.column_stack([rng.uniform(-0.6, 0.9, 6), rng.uniform(-0.4, 0.4, 6), rng.uniform(2.5, 4.0, 6)])
    return {"R": R, "t": t, "E": E, "F": F, "X": X}


@app.function
def pixels(K, R, t, X):
    """Homogeneous pixels (N, 3) of points X (N, 3) in the camera X_c = R X + t."""
    p = X @ R.T + t
    h = p @ K.T
    return h / h[:, 2:3]


@app.function
def line_distance(F, x1, x2):
    """Pixel distance of x2 (homogeneous) from the epipolar line F x1 in image 2."""
    l = F @ x1
    return abs(float(l @ x2)) / math.hypot(l[0], l[1])


@app.function
def shifted_match(F, x1, x2, along, across):
    """Move the true match x2 by `along` pixels along its epipolar line and `across` pixels across it."""
    l = F @ x1
    nrm = np.array([l[0], l[1]]) / math.hypot(l[0], l[1])
    d = np.array([nrm[1], -nrm[0]])
    xy = x2[:2] + along * d + across * nrm
    return np.array([xy[0], xy[1], 1.0])


@app.function
def ba_count(n_images, n_points, track, n_cameras, focal_per_camera=2):
    """Unknowns and equations of bundle adjustment: 6 per pose, 3 per point, the refined intrinsics, minus 7 free numbers."""
    unknowns = 6 * n_images + 3 * n_points + focal_per_camera * n_cameras - 7
    equations = 2 * n_points * track
    return {"poses": 6 * n_images, "points": 3 * n_points, "intrinsics": focal_per_camera * n_cameras,
            "unknowns": unknowns, "equations": equations}


@app.function
def rotvec(w):
    """Rotation matrix of a rotation vector w (Rodrigues)."""
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    return rot_axis(w / th, th)


@app.function
def rot_axis(k, th):
    """Rotation by th radians about the unit axis k."""
    K = skew(k)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * K @ K


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("State Lowe's ratio test and COLMAP's default threshold.",
         "Keep a match only when best distance < 0.8 x second-best distance (pycolmap max_ratio 0.8)."),
        ("Why does the ratio test beat a fixed distance threshold?",
         "Some descriptors are more distinctive than others. The second best measures how crowded that region is."),
        ("Write the epipolar constraint and the essential matrix.",
         "${x_{2}}^{\\top}$ E x1 = 0 for normalized coordinates, with E = [t]x R of cam2_from_cam1."),
        ("Which match errors can the epipolar constraint not see?",
         "Errors along the epipolar line. Only the distance across the line shows."),
        ("How does incremental mapping grow a model?",
         "Start from a wide two-view pair, register each new photo by PnP, triangulate new points, run bundle adjustment, filter."),
        ("Why does the plugin use one shared pinhole camera?",
         "All photos come from one camera, and later stages need a pinhole without distortion. "
         "BA then refines one focal length, or one focal pair with PINHOLE."),
        ("What did COLMAP return on the kitchen photos?",
         "24 of 25 photos, 1905 points, mean error 0.359 px, focal 808.9 px from a start of 1.2 x 779 = 934.8 px."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Pinhole: divide by depth",
         "The pinhole model maps a camera point (X, Y, Z) with Z > 0 to the pixel (f X/Z + cx, f Y/Z + cy)."),
        ("T2", "Three points lie in a plane",
         "Any three points in space lie in one plane."),
        ("T3", "Cross product is perpendicular",
         "The cross product t x v is perpendicular to both t and v."),
        ("T4", "Ratio test: best against second",
         "Lowe's ratio test keeps a match only when the best distance is below a fixed share of the second-best distance."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "Unique matches pass the ratio", ["T4"]),
        ("E", "Epipolar residual of one match", ["T1", "T2", "T3"]),
        ("V", "Pair check counts inliers", ["M", "E"]),
        ("I", "Grow the model photo by photo", ["V"]),
        ("G", "Read the plugin's COLMAP report", ["I"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two camera centres and one scene point are not on one line. How many planes contain all three?",
         "Exactly one", ["None", "Two", "Infinitely many"],
         "Three points not on one line fix exactly one plane (T2). Infinitely many holds only when they are on one line. "
         "If this was new, read [Poses from photos](03_poses_sfm.py), section 2."),
        ("footing", "What does COLMAP's mean reprojection error measure?",
         "The pixel gap between predicted and seen features",
         ["The distance between 3D points in metres", "The share of photos that failed",
          "The gap between neighbouring camera centres"],
         "It is the mean length of r = pi(K, T, X) - x in pixels. SfM has no metres at all. "
         "If this was new, read [Poses from photos](03_poses_sfm.py), section 1."),
        (1, "The best candidate lies at angle 0.30 and the second best at 0.33. What does COLMAP do with max_ratio 0.8?",
         "It rejects the match", ["It keeps the match", "It keeps both candidates", "It keeps the second candidate"],
         "0.30 / 0.33 = 0.91, and COLMAP rejects best >= 0.8 x second best (T4). "
         "A small best distance alone does not save a match that has a close rival."),
        (1, "Descriptor noise grows until true matches lie as far away as false ones. Can the ratio test still tell them apart?",
         "Yes, while the second best stays far", ["No, never at that noise", "Only with a lower max_distance",
                                                  "Only with more features"],
         "The ratio compares each match with its own rival, not with a global scale. A fixed distance limit "
         "cannot separate the groups at that noise; the ratio can, while the rival stays far."),
        (2, "You shift the match along its epipolar line by 20 px. What does the epipolar residual show?",
         "Zero", ["20 px", "10 px", "4 px"],
         "Every point of the line satisfies ${x_{2}}^{\\top}$ E x1 = 0. Only a shift across the line shows. "
         "The two-view check cannot catch a wrong match that lies on the line."),
        (2, "The second camera only turns; its centre stays. What is E?",
         "The zero matrix", ["The rotation R", "The identity", "The cross matrix of R"],
         "E = [t]x R and t = 0, so E = 0: the constraint says nothing. A pure turn gives no epipolar geometry and no depth."),
        (3, "The kitchen run used one shared PINHOLE camera for 24 photos. How many focal unknowns did bundle adjustment refine?",
         "2", ["48", "1", "96"],
         "One camera with fx and fy; COLMAP keeps the principal point (ba_refine_principal_point is False). "
         "The answer 48 would hold with one camera per photo."),
        (3, "The photos carry no EXIF focal length. Where does COLMAP start the focal length?",
         "At 1.2 times the long side", ["At the image width", "At half the long side", "At 1000 px for every photo"],
         "image_reader.cc sets f = default_focal_length_factor x max(width, height): 1.2 x 779 = 934.8 px. "
         "Bundle adjustment then moves it, here to 808.9 px."),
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
def test_epipolar_residual_is_zero_for_true_matches():
    # Project six points into both cameras for several poses: x2^T F x1 = 0 and the line distance is 0.
    K = kitchen_K()
    for b, psi in [(0.3, -5.0), (0.8, -12.0), (0.1, 20.0)]:
        v = two_view(b, psi)
        x1 = pixels(K, np.eye(3), np.zeros(3), v["X"])
        x2 = pixels(K, v["R"], v["t"], v["X"])
        for a, c in zip(x1, x2):
            assert abs(float(c @ v["F"] @ a)) < 1e-9 and line_distance(v["F"], a, c) < 1e-6


@app.function
def test_essential_matrix_has_two_equal_singular_values():
    # Textbook property of E = [t]x R: singular values (|t|, |t|, 0). Seeded random poses: deterministic.
    rng = np.random.default_rng(12)
    for _ in range(20):
        t = rng.normal(size=3)
        R = rot_axis(unit_rows(rng.normal(size=3)), rng.uniform(0, math.pi))
        s = np.linalg.svd(skew(t) @ R, compute_uv=False)
        assert np.allclose(s, [np.linalg.norm(t), np.linalg.norm(t), 0.0], atol=1e-12)


@app.function
def test_shift_along_the_line_keeps_the_residual():
    # Independent route: the distance from the line through two points of the line, computed by a 2D cross product.
    v = two_view(0.5, -9.0)
    K = kitchen_K()
    a = pixels(K, np.eye(3), np.zeros(3), v["X"])[0]
    c = pixels(K, v["R"], v["t"], v["X"])[0]
    p, q = shifted_match(v["F"], a, c, -100.0, 0.0)[:2], shifted_match(v["F"], a, c, 100.0, 0.0)[:2]
    for along, across in [(20.0, 0.0), (-35.0, 3.0), (0.0, -7.5)]:
        x = shifted_match(v["F"], a, c, along, across)
        d = abs((q - p)[0] * (x[:2] - p)[1] - (q - p)[1] * (x[:2] - p)[0]) / np.linalg.norm(q - p)
        assert abs(line_distance(v["F"], a, x) - abs(across)) < 1e-6 and abs(d - abs(across)) < 1e-6


@app.function
def test_ratio_test_matches_a_direct_loop():
    # Independent route: a plain Python loop over every query and every database row, as in sift.cc.
    db, noise, false_q = toy_descriptors(n_db=60, n_query=40)
    q = np.vstack([unit_rows(db[:40] + 0.5 * noise), false_q])
    got = match_one_way(q, db, 0.8, 0.7)
    for i, row in enumerate(q):
        dots = [float(row @ d) for d in db]
        best = max(range(len(db)), key=lambda j: dots[j])
        second = max(dots[j] for j in range(len(db)) if j != best)
        a1, a2 = math.acos(min(dots[best], 1.0)), math.acos(min(second, 1.0))
        assert got[i] == (best if (a1 <= 0.7 and a1 < 0.8 * a2) else -1)
    # A tie is never a match: best == second fails best < ratio x second for any ratio <= 1.
    twin = np.vstack([db[:1], db[:1]])
    assert match_one_way(db[:1], twin, 1.0, 3.0)[0] == -1


@app.function
def test_cross_check_keeps_only_mutual_pairs():
    # Every kept pair must be the one-way choice in both directions; dropped pairs fail one direction.
    db, noise, false_q = toy_descriptors()
    q = np.vstack([unit_rows(db[:200] + 0.6 * noise), false_q])
    fwd, back = match_one_way(q, db, 0.8, 0.7), match_one_way(db, q, 0.8, 0.7)
    m = match_cross_checked(q, db, 0.8, 0.7)
    for i, j in enumerate(m):
        if j >= 0:
            assert fwd[i] == j and back[j] == i
        elif fwd[i] >= 0:
            assert back[fwd[i]] != i


@app.function
def test_bundle_adjustment_has_seven_free_numbers():
    # Independent route: the numeric Jacobian of the reprojection residuals of 3 cameras, 8 points and one shared
    # focal length. Its rank must be (unknowns) - 7. Central differences; the 7 gauge singular values sit near
    # 1e-11 of the largest, the smallest true one near 3e-4: the 1e-7 cut lies far from both.
    rng = np.random.default_rng(0)
    n, P = 3, 8
    x0 = np.concatenate([np.concatenate([rng.normal(0, 0.1, 3), [rng.normal(0, 0.3), rng.normal(0, 0.3), 0.0]])
                         for _ in range(n)]
                        + [np.column_stack([rng.uniform(-1, 1, P), rng.uniform(-1, 1, P), rng.uniform(3, 5, P)]).ravel(),
                           [1.0]])

    def res(x):
        pts = x[6 * n:6 * n + 3 * P].reshape(P, 3)
        out = []
        for i in range(n):
            pc = pts @ rotvec(x[6 * i:6 * i + 3]).T + x[6 * i + 3:6 * i + 6]
            out.append(x[-1] * pc[:, :2] / pc[:, 2:3])
        return np.concatenate(out).ravel()

    J = np.zeros((2 * n * P, x0.size))
    for j in range(x0.size):
        e = np.zeros(x0.size)
        e[j] = 1e-6
        J[:, j] = (res(x0 + e) - res(x0 - e)) / 2e-6
    s = np.linalg.svd(J, compute_uv=False)
    rank = int(np.sum(s > 1e-7 * s[0]))
    assert rank == ba_count(n, P, n, 1, focal_per_camera=1)["unknowns"] == x0.size - 7


@app.function
def test_measured_numbers_agree():
    # Relations of the results file and the options: registered photos are a subset of the frames; the kept points
    # have errors below filter_max_reproj_error; the model is the forced PINHOLE.
    m, d = measured(), pycolmap_defaults()
    assert 2 <= m["registered"] <= m["frames"] and m["points"] > 0
    assert 0.0 < m["mean_error_px"] < d["filter_max_reproj_error_px"]
    assert m["camera_model"] == "PINHOLE"
    assert abs(d["default_focal_length_factor"] * max(m["width"], m["height"]) - 934.8) < 1e-9


@app.function
def test_quiz_answers():
    # Section 1: 0.30 / 0.33 = 0.909 >= 0.8: rejected.
    assert 0.30 >= 0.8 * 0.33
    # Section 1: at high noise the absolute angles of true and false best matches overlap, but the ratio test still
    # keeps far more true than false matches in the toy.
    toy = ratio_toy(0.6, 0.8, math.pi)
    assert float(np.median(toy["d1_true"])) > float(np.percentile(toy["d1_false"], 25))
    assert toy["kept_true"] > 4 * toy["kept_false"]
    # Section 2: a shift along the line gives 0; a pure turn gives E = 0.
    v = two_view(0.5, -9.0)
    K = kitchen_K()
    a, c = pixels(K, np.eye(3), np.zeros(3), v["X"])[0], pixels(K, v["R"], v["t"], v["X"])[0]
    assert line_distance(v["F"], a, shifted_match(v["F"], a, c, 20.0, 0.0)) < 1e-6
    assert np.allclose(skew(np.zeros(3)) @ rot_y(10.0), 0.0)
    # Section 3: one PINHOLE camera refines fx and fy; per photo it would be 2 x 24 = 48. Start 1.2 x 779 = 934.8 px.
    assert ba_count(24, 1905, 3, 1)["intrinsics"] == 2 and ba_count(24, 1905, 3, 24)["intrinsics"] == 48
    assert abs(1.2 * 779 - 934.8) < 1e-9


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
    mo.md(r"""
    # COLMAP structure from motion: matches, the epipolar constraint, incremental mapping

    The poses stage of a public scan runs COLMAP through its Python package pycolmap.
    COLMAP finds the same corner in many photos and checks each photo pair with geometry.
    Then it grows a model one photo at a time.
    This notebook opens each step. Then it shows how the plugin calls COLMAP and what it returned on the kitchen photos.

    | Where this idea lives in the repository | File |
    |---|---|
    | COLMAP poses plugin | [`real2sim2real/plugins/poses_colmap.py`](../../real2sim2real/plugins/poses_colmap.py) |
    | Plugin defaults (`poses.colmap`: SIMPLE_PINHOLE, 8192 features) | [`real2sim2real/plugins.yaml`](../../real2sim2real/plugins.yaml) |
    | Photo import with the size and intrinsics guess | [`real2sim2real/plugins/capture.py`](../../real2sim2real/plugins/capture.py) |
    | Kitchen scan numbers | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json) |

    COLMAP source lines below refer to [COLMAP 3.12.6](https://github.com/colmap/colmap/tree/3.12.6), the release of the installed pycolmap.
    What the poses mean for the chain is the topic of [Poses from photos](03_poses_sfm.py).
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
    _d, _l = pycolmap_defaults(), lowe_2004()
    mo.md(rf"""
    ## 1. Matching: the ratio test

    SfM needs the same scene point in several photos. SIFT gives each corner a descriptor of 128 numbers (Lowe 2004, section 6).
    A match pairs a corner with the most similar descriptor in the other photo.
    But a corner on clutter has no true partner. Its nearest descriptor is only the least wrong one.
    A fixed distance limit fails here: some descriptors are far more distinctive than others (Lowe 2004, section 7.1).
    Lowe compared each match with its own rival instead. The ratio test (T4) keeps a match when $d_1 / d_2 < {_d["max_ratio"]}$.
    On his data that removed {100 * _l["false_removed"]:.0f} % of the false matches and lost under {100 * _l["correct_lost"]:.0f} % of the correct ones.
    COLMAP measures $d$ as the angle between unit descriptors and also rejects $d_1 > {_d["max_distance"]}$ (src/colmap/feature/sift.cc, lines 765 to 781).
    With `cross_check` it keeps a pair only when each corner picks the other (lines 790 to 826).

    The widget uses a toy: seeded random descriptors, true partners with noise $\sigma$, and corners without a partner.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    ratio = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{keep} \iff \frac{d_1}{d_2} &< \note{rr}{\tangle{r}} \\[4pt]"
                r"q_\text{true} &= p + \note{sg}{\tangle{sigma}}\cdot \varepsilon"
                r"\end{aligned}"
            ),
            parameters={
                "r": {"value": 0.80, "min_value": 0.3, "max_value": 1.0, "step": 0.01, "digits": 2, "color": MODEL},
                "sigma": {"value": 0.40, "min_value": 0.05, "max_value": 1.2, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "rr": "ratio threshold, max_ratio",
                "sg": "descriptor noise of a true partner",
            },
            theme="light",
        )
    )
    return (ratio,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ratio):
    _v = ratio.values
    _d = pycolmap_defaults()
    toy = ratio_toy(_v["sigma"], _v["r"], _d["max_distance"])
    _rows = ([{"v": float(x), "group": "true partner"} for x in toy["ratio_true"]]
             + [{"v": float(x), "group": "no partner"} for x in toy["ratio_false"]])
    ratio_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 1.05], label: "ratio d1 / d2" },
            y: { grid: true, label: "corners" },
            color: { legend: true, domain: ["true partner", "no partner"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.rectY(rows, Plot.binX({ y: "count" }, { x: { value: "v", thresholds: 42, domain: [0, 1.05] },
                                                           fill: "group", mixBlendMode: "multiply", fillOpacity: 0.6 })),
                Plot.ruleX([r], { stroke: "#6f5cbd", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={"rows": _rows, "r": _v["r"]},
        width=340,
        height=270,
    )
    _rows2 = ([{"v": float(x), "group": "true partner"} for x in toy["d1_true"]]
              + [{"v": float(x), "group": "no partner"} for x in toy["d1_false"]])
    dist_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 1.2], label: "best angle d1 (radians)" },
            y: { grid: true, label: "corners" },
            color: { legend: true, domain: ["true partner", "no partner"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.rectY(rows, Plot.binX({ y: "count" }, { x: { value: "v", thresholds: 40, domain: [0, 1.2] },
                                                           fill: "group", mixBlendMode: "multiply", fillOpacity: 0.6 })),
                Plot.ruleX([maxd], { stroke: "#444444", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"rows": _rows2, "maxd": _d["max_distance"]},
        width=330,
        height=270,
    )
    mo.vstack(
        [
            ratio,
            mo.hstack([ratio_plot, dist_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the ratio $d_1/d_2$ of 200 corners with a true partner (teal) and 200 without (orange). Purple line: the threshold.
                Right: the best angle $d_1$ alone. Dashed: COLMAP's max_distance of {_d["max_distance"]} rad.
                One way, the test keeps {100 * toy["kept_true"]:.0f} % of the true matches and {100 * toy["kept_false"]:.1f} % of the corners without a partner.
                With the cross check: {100 * toy["kept_true_cc"]:.0f} % and {100 * toy["kept_false_cc"]:.1f} %.
                """
            ),
        ],
        gap=0.6,
    )
    return (toy,)


@app.cell(hide_code=True)
def _(mo, ratio, toy):
    _v = ratio.values
    _l = lowe_2004()
    mo.md(rf"""
    **Analogy.** You look for a friend in a crowd. One face that fits much better than all others is a safe pick.
    Two faces that fit almost equally well are a coin toss, so you skip both.

    **Do.** Predict first, then drag to check:

    1. Raise $\sigma$ to 0.6. Do the teal and orange groups overlap more on the right plot or on the left one?
    2. Drag $r$ down to 0.5. Which share falls faster: true or false matches?
    3. Push $r$ to 1.00. How many corners without a partner get through now?

    **Observe.** At $r = {_v["r"]:.2f}$ the toy keeps {100 * toy["kept_true"]:.0f} % of true and {100 * toy["kept_false"]:.1f} % of false matches.
    On real photos Lowe's 0.8 kept {100 * (1 - _l["false_removed"]):.0f} % of the false matches (section 7.1).
    At high noise the best angles of the two groups overlap on the right plot. No single distance limit can then split them.
    The ratio still can, because each corner meets its own rival.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ratio = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_ratio])
    return (check_ratio,)


@app.cell(hide_code=True)
def _(check_ratio, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_ratio.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _d = pycolmap_defaults()
    mo.md(rf"""
    ## 2. The epipolar constraint: geometry checks each pair

    The ratio test still lets wrong matches through. Geometry can catch many of them.
    The two camera centres and the scene point lie in one plane (T2). So the match in photo 2 must lie on one line: the epipolar line.
    In formulas: write $X_2 = R\,X_1 + t$ for camera 2 from camera 1, and $x_1$, $x_2$ for the normalized rays $K^{{-1}}(u, v, 1)$.
    The vector $t \times R\,x_1$ is perpendicular to that plane (T3), so $x_2^\top E\,x_1 = 0$ with $E = [t]_\times R$.
    COLMAP builds $E$ the same way (src/colmap/geometry/essential_matrix.cc, lines 96 to 99).
    For each pair, a RANSAC fit of the two-view geometry keeps the matches within {_d["two_view_max_error_px"]:.0f} px.
    The pair counts as verified with at least {_d["two_view_min_inliers"]} inliers (pycolmap `TwoViewGeometryOptions`).
    Schönberger and Frahm (CVPR 2016, section 2.1) name the models: $E$ for calibrated cameras, the fundamental matrix $F$ otherwise.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    epi = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_2^\top E\,x_1 &= 0,\quad E = [t]_\times R \\[4pt]"
                r"b &= \note{bb}{\tangle{b}}\ \text{m},\quad \psi = \note{ps}{\tangle{psi}}^\circ \\[4pt]"
                r"\text{match error} &= (\note{ea}{\tangle{ea}},\ \note{ec}{\tangle{ec}})\ \text{px}"
                r"\end{aligned}"
            ),
            parameters={
                "b": {"value": 0.50, "min_value": 0.05, "max_value": 1.5, "step": 0.01, "digits": 2, "color": MODEL},
                "psi": {"value": -9.0, "min_value": -30, "max_value": 30, "step": 0.5, "digits": 1, "color": STATE},
                "ea": {"value": 30.0, "min_value": -150, "max_value": 150, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "ec": {"value": 2.0, "min_value": -20, "max_value": 20, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
            },
            notes={
                "bb": "baseline between the centres",
                "ps": "turn of camera 2",
                "ea": "along the line",
                "ec": "across the line",
            },
            theme="light",
        )
    )
    return (epi,)


@app.cell(hide_code=True)
def _(ObservablePlot, epi, mo):
    _v = epi.values
    _m, _d = measured(), pycolmap_defaults()
    _K = kitchen_K()
    view = two_view(_v["b"], _v["psi"])
    _x1 = pixels(_K, np.eye(3), np.zeros(3), view["X"])
    _x2 = pixels(_K, view["R"], view["t"], view["X"])
    _w, _h = _m["width"], _m["height"]
    _lines = []
    for _k, (_a, _c) in enumerate(zip(_x1, _x2)):
        _l = view["F"] @ _a
        if abs(_l[1]) > 1e-12:
            _lines.append({"x1": -0.5, "y1": float(-(_l[2] + _l[0] * -0.5) / _l[1]),
                           "x2": _w - 0.5, "y2": float(-(_l[2] + _l[0] * (_w - 0.5)) / _l[1]),
                           "k": "this match" if _k == 0 else "other points"})
    moved = shifted_match(view["F"], _x1[0], _x2[0], _v["ea"], _v["ec"])
    dist = line_distance(view["F"], _x1[0], moved)
    _n1 = np.linalg.inv(_K) @ _x1[0]
    _n2 = np.linalg.inv(_K) @ moved
    algebraic = float(_n2 @ view["E"] @ _n1)
    image_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-0.5, w - 0.5], label: "u (px)" },
            y: { domain: [h - 0.5, -0.5], label: "v (px)" },
            color: { legend: true, domain: ["this match", "other points"], range: ["#147a68", "#bbbbbb"] },
            marks: [
                Plot.frame({ stroke: "#444444" }),
                Plot.link(lines, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "k", strokeWidth: 1.5, clip: true }),
                Plot.dot(truth, { x: "u", y: "v", fill: "#222222", r: 3.5, clip: true }),
                Plot.dot(moved, { x: "u", y: "v", fill: "#b45b1b", r: 6, clip: true }),
            ],
        })
        """,
        variables={"lines": _lines, "w": _w, "h": _h,
                   "truth": [{"u": float(p[0]), "v": float(p[1])} for p in _x2],
                   "moved": [{"u": float(moved[0]), "v": float(moved[1])}]},
        width=560,
        height=400,
    )
    _verdict = "inlier" if dist <= _d["two_view_max_error_px"] else "outlier"
    mo.vstack(
        [
            epi,
            image_plot,
            mo.md(
                rf"""
                Photo 2 of a seeded two-view scene in the kitchen camera ({_w} by {_h} px). Black dots: the true matches of six points.
                Lines: their epipolar lines from photo 1. Orange: the match of the first point, moved by the error.
                Its distance from its line is {dist:.2f} px, so the two-view check calls it an {_verdict}.
                In normalized coordinates $x_2^\top E\,x_1 = {sci(algebraic)}$.
                """
            ),
        ],
        gap=0.6,
    )
    return (dist,)


@app.cell(hide_code=True)
def _(dist, epi, mo):
    _v = epi.values
    mo.md(rf"""
    **Analogy.** A friend sees a bird from her window and tells you its direction. From your window the bird must lie on one line of your view.
    Where on that line it sits, her direction alone cannot say.

    **Do.** Predict first, then drag to check:

    1. Drag the error along the line to 150 px. What does the distance show?
    2. Drag the error across the line past 4 px. When does the match turn into an outlier?
    3. Turn camera 2 to 0 degrees. How do the lines change?

    **Observe.** The match sits {abs(_v["ea"]):.0f} px along and {abs(_v["ec"]):.1f} px across its line; the check sees {dist:.2f} px.
    A wrong match that lands on its epipolar line passes the check.
    That is one reason COLMAP needs many inliers per pair and more photos later.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_epi = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_epi])
    return (check_epi,)


@app.cell(hide_code=True)
def _(check_epi, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_epi.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _d, _m = pycolmap_defaults(), measured()
    _f0 = _d["default_focal_length_factor"] * max(_m["width"], _m["height"])
    mo.md(rf"""
    ## 3. Incremental mapping, and how the plugin calls it

    Verified pairs say which photos overlap. Now COLMAP builds one model from them (Schönberger and Frahm, CVPR 2016, section 2.2).
    It starts from one pair with at least {_d["init_min_num_inliers"]} inliers and a triangulation angle of at least {_d["init_min_tri_angle_deg"]:.0f} degrees.
    A wide angle gives a good depth ([Poses from photos](03_poses_sfm.py), section 2).
    It then registers one new photo at a time from its 2D-3D matches (PnP), with at least {_d["abs_pose_min_num_inliers"]} inliers.
    [Motion from stereo points](../robotics/25_ransac_pnp.py) shows RANSAC and PnP in detail.
    It triangulates new points and runs bundle adjustment.
    It drops observations above {_d["filter_max_reproj_error_px"]:.0f} px and points whose rays meet under {_d["filter_min_tri_angle_deg"]} degrees.
    These numbers are pycolmap 3.12.6 defaults of `IncrementalPipelineOptions`; the plugin keeps them.

    | Step | Call in `plugins/poses_colmap.py` | Setting |
    |---|---|---|
    | Features | `extract_features` | SIFT, up to {_d["max_num_features"]} per photo, one camera for all photos, model SIMPLE_PINHOLE |
    | Matching | `match_exhaustive` | every pair, ratio {_d["max_ratio"]}, cross check, two-view check |
    | Mapping | `incremental_mapping` | the defaults above |
    | Output | the end of `run` | the model with the most photos, `cameras.json`, `points.npz` |

    Why one shared pinhole camera? All photos of a scan come from one camera. Later stages need a pinhole without distortion.
    The plugin stops with an error on a model with distortion (function `opencv_cameras`).
    The default model is SIMPLE_PINHOLE: one focal length for square pixels. The kitchen run used PINHOLE, with $f_x$ and $f_y$.
    The imported photos carry no EXIF focal length (core/capture.py, `write`).
    So COLMAP starts at {_d["default_focal_length_factor"]} times the long side, $f_0 = {_f0:.1f}$ px (src/colmap/controllers/image_reader.cc, lines 264 to 273).
    Bundle adjustment refines the focal length and keeps the principal point. The widget counts what it solves.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    count = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"U &= 6\,n + 3\,P + 2\cdot\note{kk}{\tangle{k}} - 7 \\[4pt]"
                r"E &= 2\,P\cdot\note{ll}{\tangle{L}}"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 1, "min_value": 1, "max_value": 24, "step": 1, "digits": 0, "color": MODEL},
                "L": {"value": 3.0, "min_value": 2, "max_value": 12, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={
                "kk": "cameras with their own focal pair",
                "ll": "mean photos per point (track length)",
            },
            theme="light",
        )
    )
    return (count,)


@app.cell(hide_code=True)
def _(ObservablePlot, count, mo):
    _v = count.values
    _m = measured()
    counts = ba_count(_m["registered"], _m["points"], _v["L"], int(_v["k"]))
    _rows = [
        {"bar": "unknowns U", "part": "poses: 6 n", "value": counts["poses"]},
        {"bar": "unknowns U", "part": "points: 3 P", "value": counts["points"]},
        {"bar": "unknowns U", "part": "focal pairs: 2 k", "value": counts["intrinsics"]},
        {"bar": "unknowns U", "part": "free: -7", "value": -7},
        {"bar": "equations E", "part": "residuals: 2 P L", "value": counts["equations"]},
    ]
    count_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 90,
            x: { grid: true, label: "count" },
            y: { label: null },
            color: { legend: true, domain: ["poses: 6 n", "points: 3 P", "focal pairs: 2 k", "free: -7", "residuals: 2 P L"],
                     range: ["#246bce", "#6f5cbd", "#a23b78", "#444444", "#147a68"] },
            marks: [
                Plot.barX(rows, { x: "value", y: "bar", fill: "part" }),
                Plot.ruleX([0]),
            ],
        })
        """,
        variables={"rows": _rows},
        width=600,
        height=200,
    )
    mo.vstack(
        [
            count,
            count_plot,
            mo.md(
                rf"""
                Kitchen: $n = {_m["registered"]}$ registered photos and $P = {_m["points"]}$ points.
                The results file does not store the track length $L$, so drag it.
                Bundle adjustment solves $U = {counts["unknowns"]}$ unknowns from $E = {counts["equations"]:.0f}$ residuals: {counts["equations"] / counts["unknowns"]:.2f} residuals for each unknown.
                """
            ),
        ],
        gap=0.6,
    )
    return (counts,)


@app.cell(hide_code=True)
def _(count, counts, mo):
    _v = count.values
    _m, _d = measured(), pycolmap_defaults()
    _f0 = _d["default_focal_length_factor"] * max(_m["width"], _m["height"])
    mo.md(rf"""
    **Analogy.** A jigsaw puzzle: start with two pieces that fit well, then add the piece that touches the most finished area.
    Every few pieces you push the whole picture straight again.

    **Do.** Predict first, then drag to check:

    1. Give every photo its own camera ($k = 24$). How many unknowns does that add?
    2. Drop $L$ to 2. Are there still more residuals than unknowns?
    3. Why is the $-7$ there? Recall section 3 of [Poses from photos](03_poses_sfm.py).

    **Observe.** With $k = {int(_v["k"])}$ the focal unknowns are {counts["intrinsics"]}, and the ratio is {counts["equations"] / counts["unknowns"]:.2f}.
    One shared PINHOLE camera ($k = 1$) adds only 2 unknowns to the {counts["poses"] + counts["points"]} of poses and points.
    On the kitchen, the stage took {_m["seconds"]} s and registered {_m["registered"]} of {_m["frames"]} photos.
    It kept {_m["points"]} points with a mean error of {_m["mean_error_px"]:.3f} px.
    The focal length moved from {_f0:.1f} px to {_m["focal_px"]:.1f} px, {100 * _m["focal_px"] / _f0:.1f} % of the start.
    The world of this result still has no metres: `cameras.json` says `metric: false` ([The metric world](04_metric_world.py)).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_count = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_count])
    return (check_count,)


@app.cell(hide_code=True)
def _(check_count, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_count.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the epipolar constraint": mo.md(r"""
            Why a product that must vanish? The rays $x_1$ and $x_2$ meet at the scene point (T1).
            In the frame of camera 2 the point is $\lambda_2 x_2 = \lambda_1 R\,x_1 + t$ for two depths $\lambda_1$, $\lambda_2$.
            Why the cross product? Take $t \times$ on both sides: $\lambda_2\,t \times x_2 = \lambda_1\,t \times R\,x_1$, since $t \times t = 0$.
            Why the dot product? $t \times x_2$ is perpendicular to $x_2$ (T3), so the dot product of $x_2$ with the left side is zero.
            Then the right side gives $x_2^\top (t \times R\,x_1) = x_2^\top [t]_\times R\,x_1 = 0$.
            All three vectors lie in the plane of the two centres and the point (T2).
            The test `test_epipolar_residual_is_zero_for_true_matches` projects six points and checks the product.
            """),
            "Derivation: why a shift along the line stays unseen": mo.md(r"""
            Why only the distance across? The constraint is one equation, $l^\top x_2 = 0$ with $l = F x_1$ in pixels.
            It fixes one number of the match: its signed distance from the line, $l^\top x_2 / \sqrt{l_1^2 + l_2^2}$.
            A move along the line keeps $l^\top x_2 = 0$, so the check cannot tell where on the line the match lies.
            A third photo can: its line crosses the first line at one point.
            The test `test_shift_along_the_line_keeps_the_residual` checks the distance for moves along and across.
            """),
            "Derivation: the seven free numbers of bundle adjustment": mo.md(r"""
            Why subtract 7? Section 3 of [Poses from photos](03_poses_sfm.py) showed that a similarity keeps every pixel.
            A similarity has 1 + 3 + 3 = 7 numbers, so the residuals cannot fix them.
            Bundle adjustment fixes them by convention.
            The test `test_bundle_adjustment_has_seven_free_numbers` builds the Jacobian of 3 cameras, 8 points and one focal length.
            Its rank equals the number of unknowns minus 7.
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

            **Teach back.** A wall of tiles fills a photo pair. COLMAP finds few matches there, and some wrong ones survive.
            Which step drops most tile corners, and why can a wrong tile match still pass the two-view check?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The ratio test drops them: every tile corner has a near twin, so $d_1/d_2$ lies close to 1.
            A wrong match on a neighbouring tile can lie on the epipolar line. The check sees only the distance across the line.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and the second derivation.
            Then read the plugin itself: [`plugins/poses_colmap.py`](../../real2sim2real/plugins/poses_colmap.py).
            For the least-squares view of many poses, read [Pose-graph SLAM as least squares](../robotics/11_pose_graph.py).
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
