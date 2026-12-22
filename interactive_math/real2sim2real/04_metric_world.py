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
        "scale": 0.18582759873337015,  # stages["metric.mono_depth"].result.scale
        "ratio_mad_rel": 0.09631348528721945,  # stages["metric.mono_depth"].result.ratio_mad_rel
        "floor_source": "table_height_prior",  # stages["metric.mono_depth"].result.floor_source
        "support_height_m": 0.75,  # stages["metric.mono_depth"].result.support_heights_m[0]
        "up_correction_deg": 7.2864268189891455,  # stages["metric.mono_depth"].result.up_correction_deg
        "table_extent_x_m": 1.3960070296519336,  # assets[0].extent_m[0] (wooden_table)
    }


@app.function
def code_settings():
    """Settings of the metric stage that this notebook names (file and line in each comment)."""
    return {
        "ransac_iters": 1500,  # plugins/metric.py line 75 (core/geometry.py default 2000, line 159)
        "max_tilt_deg": 10.0,  # plugins/metric.py line 75
        "plane_thresh_m": 0.02,  # plugins/metric_mono.py lines 139 and 148
        "floor_below_camera_m": 0.9,  # plugins.yaml metric.gravity_floor defaults; plugins/metric.py line 142
        "floor_below_support_m": 0.4,  # plugins/metric_mono.py line 150
        "table_height_m": 0.75,  # plugins.yaml metric.mono_depth defaults; plugins/metric_mono.py line 156
    }


@app.function
def axis_angle(axis, deg):
    """Rotation matrix of a turn by `deg` degrees about `axis` (Rodrigues)."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    a = math.radians(deg)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * K @ K


@app.function
def rotation_angle_deg(R):
    """Angle of a rotation matrix in degrees: cos(angle) = (trace - 1) / 2."""
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))


@app.function
def umeyama(src, dst):
    """Least-squares similarity dst ~ s R src + t (Umeyama 1991, eq. 40 to 42; core/geometry.py, lines 73 to 98)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = (xs ** 2).sum() / len(src)
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / var_s)
    return s, R, mu_d - s * R @ mu_s


@app.function
def demo_truth():
    """The true rotation and shift of the Umeyama demo: from the SfM world into the metric world."""
    return axis_angle([1.0, 2.0, 3.0], 40.0), np.array([0.5, -0.3, 1.2])


@app.function
def camera_centres(n, seed=0):
    """n camera centres of an object-centred capture in SfM units: a circle with seeded height jitter."""
    rng = np.random.default_rng(seed)
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([np.cos(a), np.sin(a), rng.uniform(-0.15, 0.15, n)])


@app.function
def umeyama_demo(s_true, sigma, n, seed=0):
    """Fit the similarity from n SfM centres to their metric matches, which carry noise sigma (metres)."""
    R_true, t_true = demo_truth()
    src = camera_centres(n, seed)
    rng = np.random.default_rng(seed + 100)
    dst = s_true * src @ R_true.T + t_true + rng.normal(0.0, sigma, src.shape)
    s, R, t = umeyama(src, dst)
    aligned = s * src @ R.T + t
    return {"src": src, "dst": dst, "aligned": aligned, "s": s, "R": R, "t": t,
            "rmse": float(np.sqrt(np.mean(np.sum((aligned - dst) ** 2, axis=1)))),
            "rot_err_deg": rotation_angle_deg(R.T @ R_true)}


@app.function
def scale_spread(s_true, sigma, n, runs=200, seed=1):
    """Recovered Umeyama scales of `runs` repetitions with fresh seeded noise on the same cameras (batched SVD)."""
    R_true, t_true = demo_truth()
    src = camera_centres(n)
    noise = np.random.default_rng(seed).normal(0.0, sigma, (runs, n, 3))
    dst = s_true * src @ R_true.T + t_true + noise
    xs = src - src.mean(0)
    xd = dst - dst.mean(axis=1, keepdims=True)
    U, S, Vt = np.linalg.svd(np.einsum("rni,nj->rij", xd, xs) / n)
    sign = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    return (S[:, 0] + S[:, 1] + sign * S[:, 2]) / ((xs ** 2).sum() / n)


@app.function
def ransac_draws(w, p):
    """Draws N that give at least one all-inlier triple with probability p: N = log(1 - p) / log(1 - w^3)."""
    return math.log(1.0 - p) / math.log(1.0 - w ** 3)


@app.function
def p_clean(w, N):
    """Probability that at least one of N independent triples has all three points on the plane."""
    return 1.0 - (1.0 - w ** 3) ** N


@app.function
def plane_scene(w, n=400, seed=2):
    """n points: a share w on the floor z = 0 (5 mm noise), the rest in a cabinet-sized box on one side."""
    rng = np.random.default_rng(seed)
    k = int(round(w * n))
    floor = np.column_stack([rng.uniform(-1, 1, k), rng.uniform(-1, 1, k), rng.normal(0, 0.005, k)])
    m = n - k
    box = np.column_stack([rng.uniform(0.2, 1.0, m), rng.uniform(-1, 1, m), rng.uniform(0.0, 0.8, m)])
    return np.vstack([floor, box])


@app.function
def fit_plane(P):
    """Least-squares plane n . x + d = 0 through points P, unit normal from the SVD (core/geometry.py, lines 151 to 156)."""
    c = P.mean(axis=0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][-1]
    if n[2] < 0:
        n = -n
    return n, -float(n @ c)


@app.function
def ransac_plane(points, thresh, iters, max_tilt_deg, seed=0):
    """Plane with the most inliers among planes within max_tilt_deg of horizontal (core/geometry.py, lines 159 to 194).

    Vectorized over the draws. Returns (normal, offset, inlier mask) of the least-squares refit on the inliers.
    """
    rng = np.random.default_rng(seed)
    idx = np.array([rng.choice(len(points), 3, replace=False) for _ in range(iters)])
    a, b, c = points[idx[:, 0]], points[idx[:, 1]], points[idx[:, 2]]
    nrm = np.cross(b - a, c - a)
    length = np.linalg.norm(nrm, axis=1)
    ok = length > 1e-12
    nrm[ok] /= length[ok, None]
    nrm[nrm[:, 2] < 0] *= -1.0
    ok &= nrm[:, 2] >= math.cos(math.radians(max_tilt_deg))
    dist = np.abs(points @ nrm.T - np.sum(nrm * a, axis=1))
    counts = np.where(ok, (dist < thresh).sum(axis=0), -1)
    best = int(np.argmax(counts))
    inl = dist[:, best] < thresh
    n, d = fit_plane(points[inl])
    return n, d, inl


@app.function
def tilt_deg(n):
    """Angle between a plane normal and +z, in degrees."""
    return math.degrees(math.acos(min(1.0, abs(float(n[2])) / float(np.linalg.norm(n)))))


@app.function
def rotation_between(a, b):
    """Smallest rotation that turns direction a into direction b (core/geometry.py, lines 131 to 143)."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


@app.function
def floor_height(support_height, lower_planes, prior):
    """Floor rule of plugins/metric_mono.py, lines 150 to 156: the lowest plane at least 0.4 m under the support,
    else the support height minus the table-height prior."""
    lower = [h for h in lower_planes if h < support_height - code_settings()["floor_below_support_m"]]
    return (min(lower), "plane") if lower else (support_height - prior, "table_height_prior")


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the Umeyama scale for dst ~ s R src + t.",
         "s = tr(S D) / var(src), with S the singular values of the cross-covariance and D the reflection guard."),
        ("Why can SfM camera centres be aligned to ARKit centres by one similarity?",
         "SfM is right up to scale, rotation and shift (03). ARKit centres are metric and gravity-aligned."),
        ("How many RANSAC draws give a clean triple with confidence p when a share w lies on the plane?",
         "N = log(1 - p) / log(1 - $w^{3}$). Halving w multiplies N by about 8."),
        ("How does the plugin pick the floor of an ARKit capture?",
         "The lowest large horizontal plane at least 0.9 m under the lowest camera (plugins/metric.py, lines 141 to 143)."),
        ("What does the kitchen scan use instead of a floor plane, and why?",
         "The table-height prior: floor 0.75 m under the table top. The photos show no plane 0.4 m below the table."),
        ("How does a plane give gravity?",
         "Its normal is up. The smallest rotation that turns the normal into +z corrects the up guess (7.29 degrees on the kitchen)."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "SVD: rotate, stretch, rotate",
         "Every real matrix M equals U S $V^{\\top}$ with orthogonal U and V and a diagonal S of non-negative numbers."),
        ("T2", "Plane: unit normal and offset",
         "A plane is the set of points x with n . x + d = 0 for one unit normal n and one offset d."),
        ("T3", "Independent draws multiply",
         "If each of k independent draws succeeds with probability w, all k succeed with probability $w^{k}$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("U", "Rotation from the SVD", ["T1"]),
        ("S", "Scale from the spread ratio", ["U"]),
        ("P", "Three points fix a plane", ["T2"]),
        ("N", "RANSAC needs one clean draw", ["P", "T3"]),
        ("F", "Floor or table sets height", ["N"]),
        ("G", "One similarity into the testbed", ["S", "F"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Every real matrix has an SVD, M = U S $V^{\\top}$. What holds for U and V?",
         "They are orthogonal", ["They are diagonal", "They are equal", "They hold the singular values"],
         "U and V are orthogonal, $U^{\\top}$ U = I; the singular values sit in the diagonal S (T1). "
         "If this was new, read [ICP and the SVD alignment](../robotics/12_icp_procrustes.py), section 1."),
        ("footing", "An SVD alignment of two point sets returns a mirror, det R = -1. What should the fit do?",
         "Flip the sign of the last singular direction",
         ["Accept the mirror as the rotation", "Swap the two point sets", "Drop the point with the largest error"],
         "A mirror is no motion. The guard D = diag(1, 1, -1) turns it into the best rotation. "
         "If this was new, read [ICP and the SVD alignment](../robotics/12_icp_procrustes.py), section 2."),
        (1, "Each SfM centre is twice as far from the centroid as its ARKit match, without noise. "
            "Which scale maps SfM onto ARKit?",
         "0.5", ["2", "1", "0.25"],
         "The scale maps SfM lengths to ARKit lengths: half as long, s = 0.5. "
         "The answer 2 is the map from ARKit to SfM."),
        (1, "You use 4 times as many cameras with the same noise. How does the spread of the recovered scale change?",
         "It halves", ["It drops to a quarter", "It stays the same", "It doubles"],
         "The scale averages over all cameras, and an average of n noisy terms spreads like 1/sqrt(n). "
         "A quarter would need a spread like 1/n."),
        (2, "Half of the points lie on the floor (w = 0.5). How many draws give a clean triple with 99 % confidence?",
         "35", ["7", "200", "3"],
         "N = log(0.01) / log(1 - $0.5^{3}$) = 34.5, so 35 draws (T3). "
         "The answer 7 uses w instead of $w^{3}$: one clean point is not a clean triple."),
        (2, "The floor share drops from 0.5 to 0.25. How many times as many draws does the same confidence need?",
         "About 8 times", ["About 2 times", "About 4 times", "About 64 times"],
         "The chance of a clean triple falls with $w^{3}$: from 0.125 to 0.0156, a factor of 8. "
         "Twice would hold for single points, not triples."),
        (3, "A tabletop scan shows one large plane and no plane 0.4 m below it. Where does the plugin put the floor?",
         "0.75 m below the table top",
         ["At the table top", "0.4 m below the table top", "At the lowest camera"],
         "Without a lower plane the plugin uses the table-height prior of 0.75 m (plugins/metric_mono.py, line 156). "
         "The 0.4 m is only the search distance for a lower plane."),
        (3, "The up guess is off by 7.3 degrees. A table point lies 0.7 m from the turn axis. "
            "How far does its height move when the plugin corrects up?",
         "About 9 cm", ["About 1 cm", "About 50 cm", "Not at all"],
         "The height changes by r sin(theta) = 0.7 x sin(7.3 degrees) = 0.089 m. "
         "A turn keeps distances, but it does move heights away from the axis."),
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
def test_umeyama_recovers_an_exact_similarity():
    # Textbook value: without noise dst = s R src + t holds exactly, so the fit returns s, R and t.
    run = umeyama_demo(0.37, 0.0, 12)
    R_true, t_true = demo_truth()
    assert abs(run["s"] - 0.37) < 1e-12 and np.allclose(run["R"], R_true) and np.allclose(run["t"], t_true)


@app.function
def test_umeyama_is_a_least_squares_minimum():
    # Finite steps from the answer in s, in each rotation axis and in t never lower the sum of squares.
    run = umeyama_demo(0.5, 0.05, 20, seed=3)
    src, dst = run["src"], run["dst"]

    def cost(s, R, t):
        return float(np.sum((s * src @ R.T + t - dst) ** 2))

    best = cost(run["s"], run["R"], run["t"])
    for h in (1e-3, -1e-3):
        assert cost(run["s"] + h, run["R"], run["t"]) > best
        for axis in np.eye(3):
            assert cost(run["s"], axis_angle(axis, math.degrees(h)) @ run["R"], run["t"]) > best
            assert cost(run["s"], run["R"], run["t"] + h * axis) > best


@app.function
def test_ransac_count_matches_monte_carlo():
    # 200,000 seeded experiments of N = 35 triples at w = 0.5, each point an inlier with probability w.
    # The success share has a standard error of about 0.0002; a 0.002 tolerance fails a correct
    # formula with a probability below 1e-20.
    rng = np.random.default_rng(9)
    w, N, runs = 0.5, 35, 200_000
    clean = (rng.random((runs, N, 3)) < w).all(axis=2).any(axis=1)
    assert abs(float(clean.mean()) - p_clean(w, N)) < 0.002
    assert abs(p_clean(w, ransac_draws(w, 0.99)) - 0.99) < 1e-12


@app.function
def test_fit_plane_on_a_noisy_plane():
    # Seeded points on the plane z = 0.3 x + 0.1 with 2 mm noise: the normal must match within 0.5 degrees.
    rng = np.random.default_rng(10)
    xy = rng.uniform(-1, 1, (500, 2))
    P = np.column_stack([xy, 0.3 * xy[:, 0] + 0.1 + rng.normal(0, 0.002, 500)])
    n, d = fit_plane(P)
    true = np.array([-0.3, 0.0, 1.0]) / math.hypot(0.3, 1.0)
    assert math.degrees(math.acos(min(1.0, abs(float(n @ true))))) < 0.5
    assert abs(d / n[2] + 0.1) < 0.01


@app.function
def test_ransac_finds_the_floor_where_least_squares_tilts():
    # Seeded scene: 40 % floor, 60 % box on one side. RANSAC with the plugin settings stays within 1 degree;
    # the least-squares plane through all points tilts by more than 10 degrees.
    pts = plane_scene(0.4)
    c = code_settings()
    n, _, _ = ransac_plane(pts, c["plane_thresh_m"], c["ransac_iters"], c["max_tilt_deg"])
    assert tilt_deg(n) < 1.0 and tilt_deg(fit_plane(pts)[0]) > 10.0


@app.function
def test_batched_scale_matches_single_fits():
    # Independent route: the plain umeyama() on each repetition, with the same noise draws as the batch.
    R_true, t_true = demo_truth()
    src = camera_centres(9)
    noise = np.random.default_rng(5).normal(0.0, 0.03, (20, 9, 3))
    single = [umeyama(src, 0.7 * src @ R_true.T + t_true + e)[0] for e in noise]
    assert np.allclose(scale_spread(0.7, 0.03, 9, runs=20, seed=5), single, atol=1e-12)


@app.function
def test_rotation_between_is_the_smallest_turn():
    # The turn maps a to b, keeps the axis a x b fixed, and its angle equals the angle between a and b.
    rng = np.random.default_rng(11)
    for _ in range(20):
        a, b = rng.normal(size=3), rng.normal(size=3)
        R = rotation_between(a, b)
        au, bu = a / np.linalg.norm(a), b / np.linalg.norm(b)
        assert np.allclose(R @ au, bu) and np.allclose(R @ np.cross(a, b), np.cross(a, b))
        assert abs(rotation_angle_deg(R) - math.degrees(math.acos(float(au @ bu)))) < 1e-6


@app.function
def test_measured_numbers_agree():
    # Relation inside the results file: with floor_source "table_height_prior" the plugin sets the floor at
    # support - 0.75 m, so the support height above the floor equals the prior (plugins/metric_mono.py, lines 156 and 172).
    m, c = measured(), code_settings()
    assert m["floor_source"] == "table_height_prior"
    assert abs(m["support_height_m"] - c["table_height_m"]) < 1e-12
    assert floor_height(1.2, [], c["table_height_m"]) == (1.2 - 0.75, "table_height_prior")
    assert 0.0 < m["ratio_mad_rel"] < 1.0 and m["scale"] > 0.0


@app.function
def test_quiz_answers():
    # Section 1: twice as far in SfM gives s = 0.5; four times the cameras halve the spread.
    src = camera_centres(10)
    assert abs(umeyama(src, 0.5 * src)[0] - 0.5) < 1e-12
    # Monte Carlo of the spread, 400 runs each: the ratio of two sample standard deviations has a relative
    # standard error of about 5 %; the window 1.6 to 2.5 around 2 fails a correct claim with p below 1e-4.
    ratio = float(np.std(scale_spread(0.2, 0.05, 10, runs=400)) / np.std(scale_spread(0.2, 0.05, 40, runs=400)))
    assert 1.6 < ratio < 2.5
    # Section 2: 35 draws at w = 0.5; about 8 times more at w = 0.25.
    assert math.ceil(ransac_draws(0.5, 0.99)) == 35 and math.ceil(math.log(0.01) / math.log(0.5)) == 7
    assert 7.5 < ransac_draws(0.25, 0.99) / ransac_draws(0.5, 0.99) < 9.0
    # Section 3: the prior puts the floor 0.75 m down; 0.7 sin(7.3 degrees) = 0.089 m.
    assert floor_height(0.75, [0.5], 0.75) == (0.0, "table_height_prior")
    assert abs(0.7 * math.sin(math.radians(7.3)) - 0.089) < 0.001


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The metric world: Umeyama scale, RANSAC floor, gravity

    COLMAP returns a world without metres and without a known up direction ([Poses from photos](03_poses_sfm.py), section 3).
    The robot needs metres, +z up and the floor at $z = 0$. The metric stage finds one similarity that does all three.
    This notebook opens its three tools: the Umeyama fit, RANSAC for a plane, and the floor rule.

    | Where this idea lives in the repository | File |
    |---|---|
    | Similarity, Umeyama, plane fit, RANSAC | [`real2sim2real/core/geometry.py`](../../real2sim2real/core/geometry.py) |
    | Metric stage with an ARKit trajectory | [`real2sim2real/plugins/metric.py`](../../real2sim2real/plugins/metric.py) |
    | Metric stage from a depth network (kitchen) | [`real2sim2real/plugins/metric_mono.py`](../../real2sim2real/plugins/metric_mono.py) |
    | Tests | [`real2sim2real/tests/test_frames_geometry.py`](../../real2sim2real/tests/test_frames_geometry.py) |
    | Kitchen scan numbers | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json) |

    How the depth network finds metres is the topic of [Depth Anything 3 metric depth](22_depth_anything_metric.py).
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
    _m = measured()
    mo.md(rf"""
    ## 1. Umeyama: scale, rotation and shift from matched points

    A phone capture with ARKit has two sets of camera centres: COLMAP's, without metres, and ARKit's, in metres.
    They show the same cameras, so one similarity $y = s R x + t$ maps one set onto the other (core/geometry.py, lines 19 to 57).
    The plugins fit it in two places (plugins/poses_colmap.py, lines 65 to 70; plugins/metric.py, lines 124 to 127).
    Which $s$, $R$, $t$ fit best in least squares? Umeyama (1991) gives the answer in closed form.
    Centre both sets and take the SVD of their cross-covariance, $\Sigma_{{yx}} = U S V^\top$ (T1).
    Then $R = U D V^\top$, $s = \operatorname{{tr}}(S D)/\sigma_x^2$ and $t = \mu_y - s R \mu_x$ (core/geometry.py, lines 73 to 98).
    $D$ guards against a mirror, as in [ICP and the SVD alignment](../robotics/12_icp_procrustes.py). New here is the scale.
    The kitchen scan has no trajectory. There the plugin takes the scale from a depth network instead.
    It found $s = {_m["scale"]:.4f}$ (plugins/metric_mono.py, lines 84 to 102).
    The median absolute deviation of its depth ratios is {100 * _m["ratio_mad_rel"]:.1f} % of $s$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    sim3 = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"y_i &= \note{ss}{\tangle{s}}\cdot R\,x_i + t + \varepsilon_i \\[4pt]"
                r"\sigma_\varepsilon &= \note{sg}{\tangle{sig}}\ \text{m},\quad n = \note{nn}{\tangle{n}}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 0.40, "min_value": 0.05, "max_value": 3, "step": 0.01, "digits": 2, "color": DATA},
                "sig": {"value": 0.020, "min_value": 0.0, "max_value": 0.2, "step": 0.002, "digits": 3, "color": UNCERTAINTY},
                "n": {"value": 12, "min_value": 3, "max_value": 60, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "ss": "true metres per SfM unit",
                "sg": "noise of the metric centres",
                "nn": "number of cameras",
            },
            theme="light",
        )
    )
    return (sim3,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sim3):
    _v = sim3.values
    fit = umeyama_demo(_v["s"], _v["sig"], int(_v["n"]))
    spread = scale_spread(_v["s"], _v["sig"], int(_v["n"]), runs=150)

    def _rows(arr, tag):
        return [{"x": float(p[0]), "y": float(p[1]), "set": tag} for p in arr]

    align_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { grid: true, label: "x (m)" },
            y: { grid: true, label: "y (m)" },
            color: { legend: true, domain: ["SfM centres", "metric centres", "SfM after the fit"],
                     range: ["#999999", "#147a68", "#246bce"] },
            marks: [
                Plot.dot(rows, { x: "x", y: "y", stroke: "set", fill: "set", r: 4, fillOpacity: 0.3 }),
                Plot.dot(fitted, { x: "x", y: "y", stroke: "set", r: 7, strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={"rows": _rows(fit["src"], "SfM centres") + _rows(fit["dst"], "metric centres"),
                   "fitted": _rows(fit["aligned"], "SfM after the fit")},
        width=340,
        height=320,
    )
    _sd = float(np.std(spread))
    hist_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "recovered scale over 150 noise draws", domain: [lo, hi] },
            y: { grid: true, label: "count" },
            marks: [
                Plot.rectY(s, Plot.binX({ y: "count" }, { x: "s", thresholds: 30, fill: "#246bce", fillOpacity: 0.5 })),
                Plot.ruleX([truth], { stroke: "#147a68", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"s": [{"s": float(x)} for x in spread], "truth": _v["s"],
                   "lo": _v["s"] - max(5 * _sd, 0.01 * _v["s"]), "hi": _v["s"] + max(5 * _sd, 0.01 * _v["s"])},
        width=320,
        height=320,
    )
    mo.vstack(
        [
            sim3,
            mo.hstack([align_plot, hist_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: top view. Gray: SfM centres. Teal: metric centres. Blue rings: SfM centres after the fit.
                This draw: $\hat s = {fit["s"]:.4f}$ for the true {_v["s"]:.2f}, rotation error {fit["rot_err_deg"]:.3f} degrees, rmse {100 * fit["rmse"]:.2f} cm.
                Right: the recovered scale over 150 fresh noise draws. Spread: {_sd:.4f}, the teal line is the truth.
                """
            ),
        ],
        gap=0.6,
    )
    return fit, spread


@app.cell(hide_code=True)
def _(fit, mo, sim3, spread):
    _v = sim3.values
    mo.md(rf"""
    **Analogy.** Two maps of one town, drawn at different scales and turned differently. Pin the same crossings on both.
    One stretch, one turn and one shift lay the first map over the second.

    **Do.** Predict first, then drag to check:

    1. Set the noise to 0. How far is $\hat s$ from the truth?
    2. Raise $n$ from 12 to 48. By what factor does the spread change?
    3. Drop $n$ to 3. Does the fit still work?

    **Observe.** With $n = {int(_v["n"])}$ cameras and {1000 * _v["sig"]:.0f} mm noise, $\hat s$ spreads by {float(np.std(spread)):.4f}.
    That is {100 * float(np.std(spread)) / _v["s"]:.2f} % of the scale. This draw lands at {fit["s"]:.4f}.
    The scale averages over all cameras, so more cameras give a tighter scale.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_sim3 = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_sim3])
    return (check_sim3,)


@app.cell(hide_code=True)
def _(check_sim3, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_sim3.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_settings()
    mo.md(rf"""
    ## 2. RANSAC: a plane among clutter

    Metres alone do not say where the floor is. The floor and the table tops are planes (T2).
    Depth points also hit cabinets, chairs and objects. A least-squares plane through all points tilts toward that clutter.
    RANSAC (Fischler and Bolles, 1981) draws 3 points, builds the plane through them, and counts the points within a threshold.
    It keeps the plane with the most inliers and refits it on those inliers (core/geometry.py, lines 159 to 194).
    [Motion from stereo points](../robotics/25_ransac_pnp.py) uses the same clean-sample count for pose estimation.
    A draw is clean when all 3 points lie on the plane: probability $w^3$ (T3). After $N$ draws, no clean draw has probability $(1 - w^3)^N$.
    The metric plugins run {_c["ransac_iters"]} draws and accept planes within {_c["max_tilt_deg"]:.0f} degrees of level (plugins/metric.py, line 75).
    The depth-network plugin counts inliers within {100 * _c["plane_thresh_m"]:.0f} cm (plugins/metric_mono.py, line 139).
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, WEIGHT, mo):
    ransac = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"N = \frac{\log(1 - \note{pp}{\tangle{p}})}{\log(1 - \note{ww}{\tangle{w}}^3)}"
            ),
            parameters={
                "p": {"value": 0.99, "min_value": 0.5, "max_value": 0.9999, "step": 0.0001, "digits": 4, "color": WEIGHT},
                "w": {"value": 0.40, "min_value": 0.05, "max_value": 0.95, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={
                "pp": "wanted chance of one clean draw",
                "ww": "share of points on the floor",
            },
            theme="light",
        )
    )
    return (ransac,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ransac):
    _v = ransac.values
    _c = code_settings()
    n_needed = ransac_draws(_v["w"], _v["p"])
    _pts = plane_scene(_v["w"])
    _n, _d, _inl = ransac_plane(_pts, _c["plane_thresh_m"], _c["ransac_iters"], _c["max_tilt_deg"])
    _nl, _dl = fit_plane(_pts)
    ransac_tilt, lsq_tilt = tilt_deg(_n), tilt_deg(_nl)
    _xs = np.array([-1.0, 1.0])

    def _line(n, d, tag):
        # Side view at y = 0: n_x x + n_z z + d = 0.
        return [{"x": float(x), "z": float(-(d + n[0] * x) / n[2]), "fit": tag} for x in _xs]

    _side = [{"x": float(p[0]), "z": float(p[2]), "kind": "inlier" if k else "other"} for p, k in zip(_pts, _inl)]
    scene_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-1, 1], grid: true, label: "x (m)" },
            y: { domain: [-0.3, 0.9], grid: true, label: "height (m)" },
            color: { legend: true, domain: ["RANSAC plane", "least squares, all points"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.dot(side, { x: "x", y: "z", fill: (d) => d.kind === "inlier" ? "#147a68" : "#bbbbbb", r: 2 }),
                Plot.line(lines, { x: "x", y: "z", z: "fit", stroke: "fit", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={"side": _side, "lines": _line(_n, _d, "RANSAC plane") + _line(_nl, _dl, "least squares, all points")},
        width=340,
        height=300,
    )
    _ns = np.unique(np.round(np.geomspace(1, 20000, 120)))
    _curve = [{"N": float(k), "P": p_clean(_v["w"], k)} for k in _ns]
    prob_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", label: "number of draws N", domain: [1, 20000] },
            y: { domain: [0, 1], grid: true, label: "chance of a clean draw" },
            marks: [
                Plot.line(curve, { x: "N", y: "P", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.ruleX([code], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.ruleX([need], { stroke: "#a23b78" }),
                Plot.ruleY([p], { stroke: "#a23b78", strokeDasharray: "2,3" }),
            ],
        })
        """,
        variables={"curve": _curve, "code": _c["ransac_iters"], "need": min(max(n_needed, 1.0), 20000.0), "p": _v["p"]},
        width=320,
        height=300,
    )
    mo.vstack(
        [
            ransac,
            mo.hstack([scene_plot, prob_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: side view of a seeded scene. A share $w = {_v["w"]:.2f}$ lies on the floor, the rest in a box on the right.
                Teal dots: RANSAC inliers. RANSAC tilts by {ransac_tilt:.2f} degrees, the least-squares plane by {lsq_tilt:.1f} degrees.
                Right: the chance of at least one clean draw. Solid line: the needed $N = {n_needed:.0f}$. Dashed: the plugin's {_c["ransac_iters"]}.
                """
            ),
        ],
        gap=0.6,
    )
    return lsq_tilt, n_needed, ransac_tilt


@app.cell(hide_code=True)
def _(lsq_tilt, mo, n_needed, ransac, ransac_tilt):
    _v = ransac.values
    _c = code_settings()
    mo.md(rf"""
    **Analogy.** You look for three friends in a crowd by picking three random faces. With many friends in the crowd, a few tries suffice.
    With few friends, each pick of three rarely hits all three.

    **Do.** Predict first, then drag to check:

    1. Halve $w$ from 0.40 to 0.20. By what factor does $N$ grow?
    2. Find the smallest $w$ that the plugin's {_c["ransac_iters"]} draws still cover at $p = 0.99$.
    3. Push $p$ to 0.9999. How many draws does that cost?

    **Observe.** Now $N = {n_needed:.0f}$ draws for a {100 * _v["p"]:.2f} % chance.
    The plugin's {_c["ransac_iters"]} draws give {100 * p_clean(_v["w"], _c["ransac_iters"]):.2f} % at this $w$.
    In the scene, RANSAC tilts {ransac_tilt:.2f} degrees against {lsq_tilt:.1f} degrees for least squares.
    The clutter pulls the least-squares plane; RANSAC ignores it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ransac = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_ransac])
    return (check_ransac,)


@app.cell(hide_code=True)
def _(check_ransac, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_ransac.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_settings(), measured()
    mo.md(rf"""
    ## 3. Floor, table and gravity

    RANSAC returns several level planes. Which one is the floor?
    With ARKit poses the plugin takes the lowest large plane under the lowest camera (plugins/metric.py, lines 141 to 143).
    That plane must lie at least {_c["floor_below_camera_m"]:.1f} m under the camera.
    The rule assumes that the phone stays at least that high.
    A tabletop scan often misses the floor. Then plugins/metric_mono.py looks for a plane {_c["floor_below_support_m"]:.1f} m or more under the largest plane.
    If none exists, the floor goes {_c["table_height_m"]:.2f} m under the table top: the table-height prior (line 156).
    The kitchen took that route: its report says `{_m["floor_source"]}`.
    Without a gravity-aligned trajectory, the plane also gives gravity: its normal points up (plugins/metric_mono.py, line 144).
    The smallest rotation that turns the normal into +z is a Rodrigues turn (core/geometry.py, lines 131 to 148).
    On the kitchen that turn corrected the first up guess by {_m["up_correction_deg"]:.2f} degrees.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    _m = measured()
    gravity = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\Delta z &= \note{rr}{\tangle{r}}\cdot\sin \note{th}{\tangle{theta}}^\circ \\[4pt]"
                r"z_\text{table} &= \note{hh}{\tangle{h}}\ \text{m above the floor}"
                r"\end{aligned}"
            ),
            parameters={
                "r": {"value": round(_m["table_extent_x_m"] / 2, 2), "min_value": 0.05, "max_value": 2, "step": 0.01,
                      "digits": 2, "color": MODEL},
                "theta": {"value": round(_m["up_correction_deg"], 1), "min_value": 0, "max_value": 30, "step": 0.1,
                          "digits": 1, "color": UNCERTAINTY},
                "h": {"value": 0.75, "min_value": 0.3, "max_value": 1.2, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={
                "rr": "distance from the turn axis (m)",
                "th": "error of the up guess",
                "hh": "table-height prior",
            },
            theme="light",
        )
    )
    return (gravity,)


@app.cell(hide_code=True)
def _(ObservablePlot, gravity, mo):
    _v = gravity.values
    _a = math.radians(_v["theta"])
    dz = _v["r"] * math.sin(_a)
    _before = [{"x": -_v["r"] * math.cos(_a), "z": _v["h"] - dz, "s": "table top, up guess off"},
               {"x": _v["r"] * math.cos(_a), "z": _v["h"] + dz, "s": "table top, up guess off"}]
    _after = [{"x": -_v["r"], "z": _v["h"], "s": "table top, after the turn"},
              {"x": _v["r"], "z": _v["h"], "s": "table top, after the turn"}]
    side_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-2.2, 2.2], grid: true, label: "x (m)" },
            y: { domain: [-0.1, 2.0], grid: true, label: "height above the floor (m)" },
            color: { legend: true, domain: ["table top, up guess off", "table top, after the turn"],
                     range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.ruleY([0], { stroke: "#222222", strokeWidth: 3 }),
                Plot.line(before, { x: "x", y: "z", stroke: "s", strokeWidth: 3, strokeDasharray: "6,4" }),
                Plot.line(after, { x: "x", y: "z", stroke: "s", strokeWidth: 4 }),
                Plot.link(legs, { x1: "x", y1: 0, x2: "x", y2: "z", stroke: "#999999" }),
                Plot.text([{x: -2.1, y: 0.1}], { x: "x", y: "y", text: () => "floor", fill: "#222222", textAnchor: "start" }),
            ],
        })
        """,
        variables={"before": _before, "after": _after,
                   "legs": [{"x": -0.8 * _v["r"], "z": _v["h"]}, {"x": 0.8 * _v["r"], "z": _v["h"]}]},
        width=560,
        height=280,
    )
    mo.vstack(
        [
            gravity,
            side_plot,
            mo.md(
                rf"""
                Side view. Dashed orange: the table top with the up guess off by {_v["theta"]:.1f} degrees. Blue: the same top after the turn.
                Black: the floor, {_v["h"]:.2f} m under the table top. Gray: two table legs.
                """
            ),
        ],
        gap=0.6,
    )
    return (dz,)


@app.cell(hide_code=True)
def _(dz, gravity, mo):
    _v = gravity.values
    _m = measured()
    mo.md(rf"""
    **Analogy.** A photo of a table, taken with a tilted phone, shows a sloped top. Turn the photo until the top is level, and you have found gravity.

    **Do.** Predict first, then drag to check:

    1. Set the up error to 0. Where do the two table tops lie?
    2. Double $r$. How does $\Delta z$ change?
    3. Drag the prior from 0.75 m to 0.72 m. Which line of the plot moves?

    **Observe.** A point {_v["r"]:.2f} m from the axis moves by {100 * dz:.1f} cm in height when the turn corrects {_v["theta"]:.1f} degrees.
    Take a point half a kitchen table length ({_m["table_extent_x_m"] / 2:.2f} m) from the axis.
    The kitchen correction of {_m["up_correction_deg"]:.2f} degrees moves it {100 * _m["table_extent_x_m"] / 2 * math.sin(math.radians(_m["up_correction_deg"])):.1f} cm in height.
    Uncorrected, the simulator would get a table top that slopes by that angle.
    The prior sets the gap between floor and table top. The testbed keeps the floor at $z = 0$, so the prior lifts or lowers the table.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gravity = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_gravity])
    return (check_gravity,)


@app.cell(hide_code=True)
def _(check_gravity, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_gravity.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the Umeyama scale": mo.md(r"""
            Why a ratio of spreads? Fix $R$ and $t$ first. The best $t$ puts the centroids on each other, so centre both sets.
            The cost is then $\sum \lVert y_i - s R x_i \rVert^2 = \sum \lVert y_i \rVert^2 - 2 s \sum y_i^\top R x_i + s^2 \sum \lVert x_i \rVert^2$.
            Why the trace? $\sum y_i^\top R x_i = n \operatorname{tr}(R^\top \Sigma_{yx})$. With the SVD (T1), $R = U D V^\top$ makes it $n \operatorname{tr}(S D)$, its largest value.
            Set the slope in $s$ to zero: $s = \operatorname{tr}(S D) / \sigma_x^2$, with $\sigma_x^2 = \frac{1}{n}\sum \lVert x_i \rVert^2$.
            The test `test_umeyama_is_a_least_squares_minimum` steps away from the answer in every direction and finds a higher cost.
            """),
            "Derivation: the RANSAC draw count": mo.md(r"""
            Why the cube? A plane needs 3 points (T2), and all 3 must be inliers.
            The draws are independent (T3): a draw is clean with probability $w^3$, and $N$ draws all fail with probability $(1 - w^3)^N$.
            Set that failure to $1 - p$ and take logarithms: $N = \log(1 - p) / \log(1 - w^3)$.
            The code draws 3 distinct points from a finite set, so its true chance is a little lower.
            For hundreds of points the gap is small.
            The test `test_ransac_count_matches_monte_carlo` checks the formula on 200,000 seeded experiments.
            """),
            "Derivation: the smallest turn onto +z": mo.md(r"""
            Why Rodrigues? The turn must move the normal $a$ onto $b = +z$ and nothing else.
            Its axis is $v = a \times b$, normal to both, and its cosine is $c = a \cdot b$.
            Rodrigues gives $R = I + [v]_\times + [v]_\times^2 / (1 + c)$ (core/geometry.py, lines 142 to 143).
            A turn about $a \times b$ adds no spin about the vertical, so the heading of the scene stays.
            The test `test_rotation_between_is_the_smallest_turn` checks the map, the fixed axis and the angle.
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

            **Teach back.** A phone scan of a desk has ARKit poses, but its depth shows no floor. Which parts of this notebook does the metric stage use, and in which order?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            ARKit poses are metric and gravity-aligned, so the scale comes from them (Umeyama only aligns other pose sources to ARKit).
            RANSAC finds the level planes in the depth points. No plane lies 0.9 m under the lowest camera.
            Then `plugins/metric.py` takes its lowest plane as the floor (line 143). `plugins/metric_mono.py` would use the 0.75 m prior instead.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and the floor rules in [`plugins/metric.py`](../../real2sim2real/plugins/metric.py).
            For the rotation part of the fit, read [ICP and the SVD alignment](../robotics/12_icp_procrustes.py).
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
