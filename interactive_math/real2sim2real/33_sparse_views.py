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
def scene():
    """The top view of the toy room: a round wall, a round table in the middle, a ring for the cameras.

    Lengths in metres, angles in degrees. `rays` is the number of pixel columns of the novel camera.
    """
    return {"wall": 4.0, "ring": 2.5, "table": 0.8, "fov": 70.0, "rays": 160, "wall_pts": 360, "table_pts": 120}


@app.function
def camera_angles(n, span):
    """Angles (degrees) of n training cameras spread evenly over an arc of `span` degrees around 0."""
    n = int(n)
    if n == 1:
        return np.array([0.0])
    return np.linspace(-span / 2.0, span / 2.0, n)


@app.function
def ring_points(angles_deg, radius):
    """Points at the given angles (degrees) on a circle of the given radius around the origin, shape (n, 2)."""
    a = np.radians(np.asarray(angles_deg, dtype=float))
    return radius * np.stack([np.cos(a), np.sin(a)], axis=-1)


@app.function
def in_view(cams, pts, fov):
    """(cameras, points) booleans: the point lies inside the field of view of a camera that looks at the origin."""
    axis = -cams / np.linalg.norm(cams, axis=1, keepdims=True)
    rel = pts[None, :, :] - cams[:, None, :]
    cos_angle = np.einsum("cpk,ck->cp", rel, axis) / np.linalg.norm(rel, axis=2)
    return cos_angle >= math.cos(math.radians(fov / 2.0))


@app.function
def segment_misses_disc(cams, pts, radius):
    """(cameras, points) booleans: the straight segment from the camera to the point stays outside the table disc."""
    d = pts[None, :, :] - cams[:, None, :]
    s = -np.einsum("cpk,ck->cp", d, cams) / np.einsum("cpk,cpk->cp", d, d)
    closest = cams[:, None, :] + np.clip(s, 0.0, 1.0)[..., None] * d
    return np.linalg.norm(closest, axis=2) >= radius


@app.function
def sees(cams, pts, on_table, sc):
    """(cameras, points) booleans: the camera sees the surface point.

    A table point must face the camera: (c - p) . p > 0, since the disc is convex. A wall point must not hide
    behind the table. Both must lie in the field of view.
    """
    front = np.einsum("cpk,pk->cp", cams[:, None, :] - pts[None, :, :], pts) > 0.0
    clear = segment_misses_disc(cams, pts, sc["table"])
    return in_view(cams, pts, sc["fov"]) & np.where(on_table[None, :], front, clear)


@app.function
def surface_points(sc):
    """Sample points of the wall and of the table edge, and a flag that marks the table points."""
    wall = ring_points(np.linspace(-180.0, 180.0, sc["wall_pts"], endpoint=False), sc["wall"])
    table = ring_points(np.linspace(-180.0, 180.0, sc["table_pts"], endpoint=False), sc["table"])
    return np.vstack([wall, table]), np.r_[np.zeros(len(wall), bool), np.ones(len(table), bool)]


@app.function
def novel_hits(psi, sc):
    """First surface hit of each pixel ray of a camera at angle psi on the ring that looks at the origin.

    Ray o + s u: the table disc gives s^2 + 2 s (o . u) + |o|^2 - r^2 = 0, the smaller root if it is real.
    Otherwise the ray reaches the wall. Returns the hit points and a flag for table hits.
    """
    o = ring_points([psi], sc["ring"])[0]
    look = math.atan2(-o[1], -o[0])
    ang = look + np.radians(np.linspace(-sc["fov"] / 2.0, sc["fov"] / 2.0, sc["rays"]))
    u = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    b = u @ o
    disc = b * b - (o @ o - sc["table"] ** 2)
    s_table = -b - np.sqrt(np.maximum(disc, 0.0))
    on_table = (disc >= 0.0) & (s_table > 0.0)
    s_wall = -b + np.sqrt(b * b - (o @ o - sc["wall"] ** 2))
    return o + np.where(on_table, s_table, s_wall)[:, None] * u, on_table


@app.function
def novel_view(n, span, psi, sc):
    """Opacity of the novel view: the share of its pixels whose surface point at least two training cameras see.

    Returns (opacity, number of training cameras that see the hit point of each pixel column).
    """
    cams = ring_points(camera_angles(n, span), sc["ring"])
    pts, on_table = novel_hits(psi, sc)
    counts = sees(cams, pts, on_table, sc).sum(axis=0)
    return float(np.mean(counts >= 2)), counts


@app.function
def opacity_curve(n, span, psis, sc):
    """Opacity of novel views at many angles psi, in one vectorized pass."""
    cams = ring_points(camera_angles(n, span), sc["ring"])
    hits = [novel_hits(p, sc) for p in psis]
    pts = np.vstack([h[0] for h in hits])
    on_table = np.concatenate([h[1] for h in hits])
    counts = sees(cams, pts, on_table, sc).sum(axis=0).reshape(len(psis), -1)
    return (counts >= 2).mean(axis=1)


@app.function
def depth_from_disparity(f, baseline, d):
    """Rectified stereo: depth z = f B / d (f and d in pixels, B in metres)."""
    return f * baseline / d


@app.function
def depth_error_linear(z, f, baseline, e):
    """First-order depth error of a disparity error e: |dz/dd| e = z^2 e / (f B)."""
    return z * z * e / (f * baseline)


@app.function
def depth_error_exact(z, f, baseline, e):
    """Exact depth error when the disparity reads e pixels too large: z - f B / (d + e) = z^2 e / (f B + z e)."""
    return z - depth_from_disparity(f, baseline, f * baseline / z + e)


@app.function
def gp_std(train_deg, query_deg, ell, noise, ring):
    """Posterior standard deviation of a GP over camera centres on the ring (Rasmussen and Williams 2006, eq. 2.26).

    Kernel k(a, b) = exp(-|c_a - c_b|^2 / (2 ell^2)) on the camera centres c, prior variance 1, noise variance noise^2.
    """
    a = ring_points(train_deg, ring)
    b = ring_points(query_deg, ring)

    def kern(x, y):
        return np.exp(-((x[:, None, :] - y[None, :, :]) ** 2).sum(axis=-1) / (2.0 * ell * ell))

    k_train = kern(a, a) + noise * noise * np.eye(len(a))
    k_query = kern(a, b)
    var = 1.0 - np.einsum("ij,ij->j", k_query, np.linalg.solve(k_train, k_query))
    return np.sqrt(np.maximum(var, 0.0))


@app.function
def gp_noise():
    """Noise standard deviation of the GP error model (relative to the prior spread 1)."""
    return 0.05


@app.function
def pose_distance(angles_deg, ring):
    """Pose distance of ArtiFixer's camera sampling (paper Sec. G, p. 15): |R_i - R_j|_F + |t_i - t_j|_2.

    The cameras stand on the ring and look at the origin, so a 2D rotation by the camera angle gives R.
    """
    a = np.radians(np.asarray(angles_deg, dtype=float))
    rot = np.stack([np.stack([np.cos(a), -np.sin(a)], -1), np.stack([np.sin(a), np.cos(a)], -1)], -2)
    t = ring_points(angles_deg, ring)
    d_rot = np.sqrt(((rot[:, None] - rot[None, :]) ** 2).sum(axis=(-1, -2)))
    return d_rot + np.linalg.norm(t[:, None] - t[None, :], axis=-1)


@app.function
def camera_sampling(dist, k):
    """Algorithm 1 of the ArtiFixer paper (p. 15) on a distance matrix. Returns the kept indices of both groups.

    1. Seed two groups with the farthest pair. 2. Give every camera to its nearer seed. 3. In each group, start at
    the seed and add the camera farthest from the kept ones until the group keeps k cameras.
    """
    n = len(dist)
    i, j = (int(v) for v in np.unravel_index(np.argmax(dist), dist.shape))
    first = [p for p in range(n) if dist[p, i] <= dist[p, j]]
    groups = [(i, first), (j, [p for p in range(n) if p not in first])]
    kept = []
    for seed, group in groups:
        chosen = [seed]
        while len(chosen) < k and len(chosen) < len(group):
            rest = [p for p in group if p not in chosen]
            chosen.append(max(rest, key=lambda p: min(dist[p, q] for q in chosen)))
        kept.append(sorted(chosen))
    return kept


@app.function
def chain_facts():
    """Facts of the real2sim2real chain and of the ArtiFixer paper that the text names.

    recon.gsplat: real2sim2real/plugins.yaml line 67 (test_every 8) and plugins/recon_gsplat.py, function run.
    Eyeful Tower kitchen benchmark split of real2sim2real (train cameras, every 10th shot, test camera 17).
    ArtiFixer paper, Sec. 4.1 p. 5 and Sec. G p. 15: 2 to 12 cameras per group.
    """
    return {"test_every": 8, "rig_cameras": 19, "shots": 318, "train_cameras": (16, 18, 19, 20, 21),
            "shot_step": 10, "train_photos": 160, "test_camera": 17, "k_min": 2, "k_max": 12}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why does a surface point need at least two cameras before a splat can place it?",
         "One camera fixes only the ray direction. A second ray from another centre fixes where on the ray the point is."),
        ("What is the 'opacity' of a novel view in this notebook?",
         "The share of its pixels whose surface point at least two training cameras see. ArtiFixer reads the rendered opacity map."),
        ("How does the stereo depth error grow with depth z and baseline B?",
         "delta z = $z^{2}$ e / (f B): four times larger at twice the depth, half as large at twice the baseline."),
        ("What is the GP posterior variance at a training input, and far from all inputs?",
         "Near the noise variance at a training input; the prior variance k(x, x) far away, since $k_{x}$ goes to 0."),
        ("Why do more cameras on the same arc not fix a view from the other side?",
         "They see the same parts of the room. The back of the table and the wall behind them stay unseen."),
        ("How does ArtiFixer's Algorithm 1 make sparse training captures?",
         "Seed two groups with the farthest camera pair, assign the rest to the nearer seed, keep 2 to 12 per group by farthest point sampling."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Two rays fix a point",
         "One camera ray fixes the direction of a point, not its depth. Two rays from different centres that do not lie "
         "on one line meet in at most one point."),
        ("T2", "Stereo depth from disparity",
         "A rectified stereo pair with focal length f and baseline B sees a point at depth z with disparity d = f B / z."),
        ("T3", "Gaussian process variance",
         "The posterior variance of a Gaussian process at x is k(x, x) - $k_{x}^{\\top}$ (K + $\\sigma_{n}^{2}$ I)${}^{-1}$ $k_{x}$ "
         "(Rasmussen and Williams 2006, eq. 2.26)."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Coverage sets the novel opacity", ["T1"]),
        ("D", "Short baselines give poor depth", ["T2"]),
        ("G", "Doubt grows away from cameras", ["T3"]),
        ("X", "Extrapolated views need generated content", ["C", "D", "G"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "One camera sees a point at one pixel. What does this image fix about the point?",
         "The direction of the ray to the point",
         ["The 3D position of the point", "The distance to the point", "Nothing without a second image"],
         "A pinhole camera maps every point of a ray to the same pixel, so one image gives the direction only. "
         "If this was new, read [Focal length from motion](../robotics/22_focal_from_motion.py), section 1."),
        ("footing", "y = g(x), and x has a small error e. About how large is the error of y?",
         "The slope g'(x) times e", ["g(e)", "g(x) times e", "The slope g'(x) divided by e"],
         "Near x the curve is close to its tangent line, so a small step e moves y by g'(x) e. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 1."),
        ("footing", "x and y are jointly Gaussian. You learn x exactly. What happens to the variance of y?",
         "It drops by Cov(x, y)² / Var(x)",
         ["It stays the same", "It grows by Cov(x, y)² / Var(x)", "It drops to zero"],
         "Conditioning subtracts a Schur complement term. It never adds doubt, and it removes all of it only "
         "if x and y are perfectly correlated. "
         "If this was new, read [The Schur complement](../math_for_robotics/05_schur_complement.py), section 2."),
        (1, "Eight cameras cover an arc of 90 degrees. A novel camera stands opposite the arc. What share of its image has a depth?",
         "None of it", ["All of it", "About half of it", "The table part only"],
         "It sees the wall behind the training cameras and the back of the table. No training camera faces "
         "those parts, so no pixel has two views (T1). The trap is the table: its front is well seen, its back is not."),
        (1, "You add cameras on the same arc, from 4 to 12. How does the opacity of a view from the far side change?",
         "It stays almost the same", ["It grows in step with the number of cameras", "It reaches 1", "It drops to 0"],
         "New cameras on the same arc see the same parts of the room. Only a wider arc reaches new parts."),
        (2, "The depth doubles from 2 m to 4 m. Baseline and disparity error stay. How does the depth error change?",
         "It grows 4 times", ["It doubles", "It stays the same", "It halves"],
         "delta z = $z^{2}$ e / (f B) grows with the square of the depth. The answer 'it doubles' forgets that the "
         "disparity itself shrinks as 1/z."),
        (2, "Two cameras 10 cm apart, f = 500 px, a wall 4 m away, disparity error 0.5 px. How large is the depth error?",
         "About 16 cm", ["About 4 cm", "About 1.6 cm", "About 64 cm"],
         "delta z = $4^{2}$ * 0.5 / (500 * 0.1) = 0.16 m. The answer 4 cm uses z instead of $z^{2}$."),
        (3, "Two training cameras stand 2 kernel lengths apart. How does the GP spread midway compare with the spread far away?",
         "About 0.6 against 1", ["About 1 against 1", "About 0 against 1", "About 1 against 0.6"],
         "Midway each camera has the kernel value exp(-1/2). Together they remove part of the prior variance 1. "
         "Far away $k_{x}$ is 0 and the full prior stays (T3)."),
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
def test_visibility_matches_ray_marching():
    # Brute force: walk 4,000 steps along each camera-to-point segment and look for a step inside the table disc.
    # The walk stops 0.1 % short of the point itself. The field of view comes from atan2 angles, not from the dot
    # product of in_view. Pairs within 1e-4 m of a tangent or 1e-3 rad of the view border are left out: there the
    # step size decides. A step of 7e-4 m misses a chord of the disc only if it dips less than 1e-6 m. Deterministic.
    sc = scene()
    cams = ring_points(camera_angles(5, 140), sc["ring"])
    pts, on_table = surface_points(sc)
    fast = sees(cams, pts, on_table, sc)
    s = np.linspace(0.0, 0.999, 4001)[1:]
    checked = 0
    for ci, c in enumerate(cams):
        look = math.atan2(-c[1], -c[0])
        for pi, p in enumerate(pts):
            off = (math.atan2(p[1] - c[1], p[0] - c[0]) - look + math.pi) % (2.0 * math.pi) - math.pi
            if abs(abs(off) - math.radians(sc["fov"] / 2.0)) < 1e-3:
                continue
            path = c[None, :] + s[:, None] * (p - c)[None, :]
            depth_inside = sc["table"] - np.linalg.norm(path, axis=1).min()
            if abs(depth_inside) < 1e-4:
                continue
            slow = abs(off) <= math.radians(sc["fov"] / 2.0) and depth_inside < 0.0
            assert slow == bool(fast[ci, pi])
            checked += 1
    assert checked > 0.95 * fast.size


@app.function
def test_novel_hits_lie_on_the_surface():
    # Each hit point lies on the table circle or on the wall circle, and no table hit hides behind the wall.
    sc = scene()
    for psi in (-170.0, -40.0, 0.0, 95.0):
        pts, on_table = novel_hits(psi, sc)
        radius = np.linalg.norm(pts, axis=1)
        assert np.allclose(radius[on_table], sc["table"]) and np.allclose(radius[~on_table], sc["wall"])
        assert on_table.any() and (~on_table).any()


@app.function
def test_stereo_error_matches_a_finite_difference():
    # Central difference of z(d) = f B / d with step 1e-6 px against the closed form z^2 / (f B) times e.
    # The exact error z^2 e / (f B + z e) approaches the linear one as e -> 0.
    for f, baseline, z in [(500.0, 0.1, 4.0), (1200.0, 0.3, 1.5), (300.0, 0.05, 8.0)]:
        d, h = f * baseline / z, 1e-6
        slope = (depth_from_disparity(f, baseline, d - h) - depth_from_disparity(f, baseline, d + h)) / (2.0 * h)
        assert abs(slope - depth_error_linear(z, f, baseline, 1.0)) < 1e-6 * slope
        assert abs(depth_error_exact(z, f, baseline, 1e-4) / depth_error_linear(z, f, baseline, 1e-4) - 1.0) < 1e-3
        exact = depth_error_exact(z, f, baseline, 0.7)
        assert abs(exact - z * z * 0.7 / (f * baseline + z * 0.7)) < 1e-12


@app.function
def test_gp_variance_limits_and_cholesky():
    # (1) Tiny noise: the spread at a training camera is near 0. (2) Far from all cameras: the prior spread 1.
    # (3) Independent route: the conditional variance of the last entry of a Gaussian vector is the squared last
    # diagonal entry of the Cholesky factor of its covariance (Schur complement). Deterministic.
    train = camera_angles(4, 60)
    assert gp_std(train, train, 0.6, 1e-6, 2.5).max() < 1e-4
    assert abs(gp_std(train, np.array([180.0]), 0.3, 0.05, 2.5)[0] - 1.0) < 1e-9
    ell, noise, query = 0.9, 0.2, 75.0
    pts = ring_points(np.r_[train, query], 2.5)
    cov = np.exp(-((pts[:, None] - pts[None, :]) ** 2).sum(-1) / (2.0 * ell * ell))
    cov[:-1, :-1] += noise * noise * np.eye(len(train))
    last = np.linalg.cholesky(cov)[-1, -1]
    assert abs(gp_std(train, np.array([query]), ell, noise, 2.5)[0] - last) < 1e-10


@app.function
def test_camera_sampling_on_a_line():
    # 1D toy: ten cameras at 0, 1, ..., 9. The farthest pair is (0, 9). Points 0..4 go to seed 0, points 5..9 to 9.
    # Farthest point sampling from 0 takes 4 (distance 4), then 2 (min distance 2); from 9 it takes 5, then 7.
    x = np.arange(10.0)
    assert camera_sampling(np.abs(x[:, None] - x[None, :]), 3) == [[0, 2, 4], [5, 7, 9]]
    # A group smaller than k keeps all its cameras.
    assert camera_sampling(np.abs(x[:4, None] - x[None, :4]), 5) == [[0, 1], [2, 3]]


@app.function
def test_quiz_answers():
    sc = scene()
    # Section 1: opposite an arc of 90 degrees with 8 cameras, no pixel has two views.
    assert novel_view(8, 90, 180.0, sc)[0] == 0.0
    # Section 1: 4 against 12 cameras on the same arc change the far-side opacity by less than 0.1.
    assert abs(novel_view(12, 90, 150.0, sc)[0] - novel_view(4, 90, 150.0, sc)[0]) < 0.1
    # Section 2: the error ratio for depths 4 m and 2 m is 4; the example gives 0.16 m.
    assert abs(depth_error_linear(4.0, 500.0, 0.1, 0.5) / depth_error_linear(2.0, 500.0, 0.1, 0.5) - 4.0) < 1e-12
    assert abs(depth_error_linear(4.0, 500.0, 0.1, 0.5) - 0.16) < 1e-12
    # Section 3: cameras at chord distance 2 ell, query midway on the chord. 1 - 2 k^2 / (1 + exp(-2)), k = exp(-1/2).
    a = np.array([[-1.0, 0.0], [1.0, 0.0]])
    k_mid = math.exp(-0.5)
    var_mid = 1.0 - 2.0 * k_mid * k_mid / (1.0 + math.exp(-2.0))
    assert abs(math.sqrt(var_mid) - 0.59) < 0.01
    kk = np.exp(-((a[:, None] - a[None, :]) ** 2).sum(-1) / 2.0)
    kq = np.exp(-(a ** 2).sum(-1) / 2.0)
    assert abs(1.0 - kq @ np.linalg.solve(kk, kq) - var_mid) < 1e-12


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
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Why sparse captures fail on extrapolated views

    A phone or a camera rig photographs a room from a few positions. A Gaussian splat trained on these photos
    looks right from those positions. From a new viewpoint, for example the robot's own camera, it shows holes and blur.
    This notebook finds where the holes come from, in the top view of a small room.

    | Where this idea lives in the repository | File |
    |---|---|
    | The real2sim2real chain: capture, poses, splat, simulation | [`real2sim2real/README.md`](../../real2sim2real/README.md) |
    | Splat training that holds out every 8th frame | [`real2sim2real/plugins/recon_gsplat.py`](../../real2sim2real/plugins/recon_gsplat.py) |
    | COLMAP scene folders for 3DGRUT and ArtiFixer | [`real2sim2real/plugins/artifixer_scene.py`](../../real2sim2real/plugins/artifixer_scene.py) |
    | COLMAP binary files: cameras, images, points | [`real2sim2real/plugins/colmap_bin.py`](../../real2sim2real/plugins/colmap_bin.py) |

    Notation: $N$ training cameras stand on a ring around the table. $\psi$ is the angle of a novel camera on the same ring.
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
    ## 1. Coverage: which parts of the room have two views

    A splat places each surface point at a depth. Where does that depth come from?
    One photo gives only the ray direction of a point (T1). A second ray from another camera centre fixes the point.
    So a surface point gets a depth only where at least two training cameras see it.
    Count those cameras, $n(p)$, for every surface point $p$ of the room.
    A novel camera then looks at the room. Its opacity $O$ is the share of its pixels with $n(p) \ge 2$.
    ArtiFixer reads the rendered opacity map of the splat (ArtiFixer paper, Sec. 4.1, p. 4).
    [`30_gaussian_splatting.py`](30_gaussian_splatting.py), section 2, derives that map. The share $O$ here is a toy stand-in for it.

    The room is a top view with a round wall and a round table. The cameras stand on a ring and look at the table.
    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    coverage = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"N &= \note{nn}{\tangle{n}}\ \text{cameras on an arc of } \note{ss}{\tangle{span}}^\circ \\"
                r"O(\psi) &= \tfrac{1}{M}\textstyle\sum_{m} \mathbf{1}\big[n(p_m) \ge 2\big],"
                r"\ \ \psi = \note{pp}{\tangle{psi}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 6, "min_value": 2, "max_value": 12, "step": 1, "digits": 0, "color": DATA},
                "span": {"value": 90, "min_value": 10, "max_value": 340, "step": 5, "digits": 0, "color": MODEL},
                "psi": {"value": 120, "min_value": -180, "max_value": 180, "step": 5, "digits": 0, "color": STATE},
            },
            notes={
                "nn": "training cameras of the capture",
                "ss": "angle that the cameras cover",
                "pp": "angle of the novel camera",
            },
            theme="light",
        )
    )
    return (coverage,)


@app.cell(hide_code=True)
def _(ObservablePlot, coverage, mo):
    _sc = scene()
    _v, _v0 = coverage.values, coverage.committed_values
    _angles = camera_angles(_v["n"], _v["span"])
    _cams = ring_points(_angles, _sc["ring"])
    _pts, _on_table = surface_points(_sc)
    _count = sees(_cams, _pts, _on_table, _sc).sum(axis=0)
    _names = ["no camera", "one camera", "two or more"]
    _surface = [{"x": float(p[0]), "y": float(p[1]), "seen": _names[min(int(c), 2)]} for p, c in zip(_pts, _count)]
    _axis = [{"x1": float(c[0]), "y1": float(c[1]), "x2": float(0.7 * c[0]), "y2": float(0.7 * c[1])} for c in _cams]
    _o = ring_points([_v["psi"]], _sc["ring"])[0]
    _look = math.atan2(-_o[1], -_o[0])
    _wedge = [{"x1": float(_o[0]), "y1": float(_o[1]),
               "x2": float(_o[0] + 1.6 * math.cos(_look + _s * math.radians(_sc["fov"] / 2))),
               "y2": float(_o[1] + 1.6 * math.sin(_look + _s * math.radians(_sc["fov"] / 2)))} for _s in (-1, 1)]
    novel_opacity, _counts = novel_view(_v["n"], _v["span"], _v["psi"], _sc)
    _, _counts0 = novel_view(_v0["n"], _v0["span"], _v0["psi"], _sc)
    _profile = [{"px": i, "n": int(c), "seen": int(c) if c >= 2 else 0} for i, c in enumerate(_counts)]
    _before = [{"px": i, "n": int(c)} for i, c in enumerate(_counts0)]
    room_plot = ObservablePlot(
        """
        Plot.plot({
            width, aspectRatio: 1,
            x: { domain: [-4.4, 4.4], label: "x [m]" },
            y: { domain: [-4.4, 4.4], label: "y [m]" },
            color: { legend: true, domain: ["no camera", "one camera", "two or more"],
                     range: ["#bbbbbb", "#b45b1b", "#147a68"] },
            marks: [
                Plot.frame({ stroke: "#dddddd" }),
                Plot.dot(surface, { x: "x", y: "y", fill: "seen", r: 2.2 }),
                Plot.link(axis, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#147a68", strokeWidth: 1.5 }),
                Plot.dot(axis, { x: "x1", y: "y1", fill: "#147a68", r: 4.5 }),
                Plot.link(wedge, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 1.5 }),
                Plot.dot([novel], { x: "x", y: "y", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"surface": _surface, "axis": _axis, "wedge": _wedge,
                   "novel": {"x": float(_o[0]), "y": float(_o[1])}},
        width=360,
        height=360,
    )
    profile_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "pixel column of the novel camera" },
            y: { domain: [0, nmax], grid: true, label: "training cameras that see the pixel" },
            marks: [
                Plot.areaY(rows, { x: "px", y: "seen", fill: "#147a68", fillOpacity: 0.25, curve: "step" }),
                Plot.line(before, { x: "px", y: "n", stroke: "#888888", strokeDasharray: "4,4", curve: "step" }),
                Plot.line(rows, { x: "px", y: "n", stroke: "#246bce", strokeWidth: 2, curve: "step" }),
                Plot.ruleY([2], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"rows": _profile, "before": _before, "nmax": int(max(_v["n"], _v0["n"], 3))},
        width=330,
        height=330,
    )
    mo.vstack(
        [
            coverage,
            mo.hstack([room_plot, profile_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: training cameras (teal dots, axis toward the table) and the novel camera (blue, with its field of view).
                Each surface point shows how many training cameras see it. Right: the count for each pixel of the novel image.
                The shaded part has two views or more; the dashed gray line is the count before your last drag.
                The novel view has the opacity $O = {novel_opacity:.2f}$.
                """
            ),
        ],
        gap=0.6,
    )
    return (novel_opacity,)


@app.cell(hide_code=True)
def _(coverage, mo, novel_opacity):
    _sc = scene()
    _v = coverage.values
    _o_inside = novel_view(_v["n"], _v["span"], 0.0, _sc)[0]
    _o_back = novel_view(_v["n"], _v["span"], 180.0, _sc)[0]
    _pts, _on_table = surface_points(_sc)
    _count = sees(ring_points(camera_angles(_v["n"], _v["span"]), _sc["ring"]), _pts, _on_table, _sc).sum(axis=0)
    mo.md(rf"""
    **Analogy.** Two friends stand side by side and look at a statue. They can judge how far its front is.
    Nobody can judge the back of the statue from there.

    **Do.** Predict first, then drag to check:

    1. Put the novel camera at $\psi = 180^\circ$, opposite the arc. What opacity do you expect?
    2. Keep $\psi$ and double $N$. Does the opacity change?
    3. Widen the arc until the novel camera stands inside it. What happens to the holes?

    **Observe.** Now $O = {novel_opacity:.2f}$ at $\psi = {_v["psi"]:.0f}^\circ$.
    The same cameras give $O = {_o_inside:.2f}$ at the centre of the arc and $O = {_o_back:.2f}$ opposite it.
    {int(np.sum(_count >= 2))} of {len(_count)} surface points have two views or more; {int(np.sum(_count == 0))} have none.
    More cameras on the same arc only add views of parts that other cameras see already.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_coverage = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_coverage])
    return (check_coverage,)


@app.cell(hide_code=True)
def _(check_coverage, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_coverage.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Two views are not enough when they stand close

    Section 1 counted views. But how good is a depth from two views?
    Take the simplest pair: two cameras side by side, a baseline $B$ apart, both looking the same way.
    A point at depth $z$ shifts by the disparity $d = f B / z$ pixels between the two images (T2).
    A matching error of $e$ pixels moves the depth. The derivative of $z = f B / d$ gives the size of that move:
    $\delta z \approx |dz/dd|\, e = z^2 e / (f B)$.
    Two close cameras that look at a far wall form such a pair. The depth they give for the wall is poor.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    stereo = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"z &= \frac{f \cdot B}{d},\quad f = \note{ff}{\tangle{f}}\,\text{px},\ "
                r"B = \note{bb}{\tangle{b}}\,\text{m} \\[4pt]"
                r"\delta z &\approx \frac{z^2}{f \cdot B}\, e,\quad z = \note{zz}{\tangle{z}}\,\text{m},\ "
                r"e = \note{ee}{\tangle{e}}\,\text{px}"
                r"\end{aligned}"
            ),
            parameters={
                "f": {"value": 500, "min_value": 100, "max_value": 2000, "step": 10, "digits": 0, "color": MODEL},
                "b": {"value": 0.10, "min_value": 0.02, "max_value": 1.0, "step": 0.01, "digits": 2, "color": MODEL},
                "z": {"value": 4.0, "min_value": 0.5, "max_value": 10.0, "step": 0.1, "digits": 1, "color": STATE},
                "e": {"value": 0.5, "min_value": 0.1, "max_value": 3.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={
                "ff": "focal length in pixels",
                "bb": "baseline: distance of the two cameras",
                "zz": "depth of the point",
                "ee": "matching error of the disparity",
            },
            theme="light",
        )
    )
    return (stereo,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, stereo):
    _v, _v0 = stereo.values, stereo.committed_values
    _zs = np.linspace(0.5, 10.0, 96)
    _rows = []
    for _name, _b in [("baseline B", _v["b"]), ("baseline 2B", 2.0 * _v["b"])]:
        _rows += [{"z": float(z), "err": float(depth_error_linear(z, _v["f"], _b, _v["e"])), "curve": _name} for z in _zs]
    _exact = [{"z": float(z), "err": float(depth_error_exact(z, _v["f"], _v["b"], _v["e"]))} for z in _zs[::6]]
    _before = [{"z": float(z), "err": float(depth_error_linear(z, _v0["f"], _v0["b"], _v0["e"]))} for z in _zs]
    dz_linear = depth_error_linear(_v["z"], _v["f"], _v["b"], _v["e"])
    dz_exact = depth_error_exact(_v["z"], _v["f"], _v["b"], _v["e"])
    error_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "depth z [m]" },
            y: { type: "log", grid: true, ticks: 4, tickFormat: "~g", label: "depth error [m]" },
            color: { legend: true, domain: ["baseline B", "baseline 2B"], range: ["#b45b1b", "#e0a070"] },
            marks: [
                Plot.line(before, { x: "z", y: "err", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "z", y: "err", stroke: "curve", strokeWidth: 2 }),
                Plot.dot(exact, { x: "z", y: "err", stroke: "#222222", r: 3 }),
                Plot.dot([now], { x: "z", y: "err", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "exact": _exact, "before": _before,
                   "now": {"z": float(_v["z"]), "err": float(dz_linear)}},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            stereo,
            error_plot,
            mo.md(
                rf"""
                At $z = {_v["z"]:.1f}$ m the disparity is $d = {_v["f"] * _v["b"] / _v["z"]:.2f}$ px.
                The linear formula gives $\delta z = {dz_linear:.3f}$ m.
                The exact error for a disparity read $e$ too large is ${dz_exact:.3f}$ m (black circles). Orange: baseline $B$; light orange: baseline $2B$. Blue: your point.
                The dashed gray line is the curve before your last drag. The y axis is logarithmic.
                """
            ),
        ],
        gap=0.6,
    )
    return dz_exact, dz_linear


@app.cell(hide_code=True)
def _(dz_exact, dz_linear, mo, stereo):
    _v = stereo.values
    _double_z = depth_error_linear(2.0 * _v["z"], _v["f"], _v["b"], _v["e"])
    _double_b = depth_error_linear(_v["z"], _v["f"], 2.0 * _v["b"], _v["e"])
    mo.md(rf"""
    **Analogy.** Judge a distance with one eye closed, then with both eyes. Your eyes are a short baseline.
    They judge a cup on the desk well and a far building badly.

    **Do.** Predict first, then drag to check:

    1. Double $z$. By what factor does $\delta z$ grow?
    2. Double $B$. What happens to $\delta z$?
    3. Make $e$ large at a far depth. When does the linear formula start to overstate the exact error?

    **Observe.** Now $\delta z = {dz_linear:.3f}$ m (exact ${dz_exact:.3f}$ m).
    Twice the depth gives ${_double_z:.3f}$ m, {_double_z / dz_linear:.1f} times more.
    Twice the baseline gives ${_double_b:.3f}$ m, {dz_linear / _double_b:.1f} times less.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_stereo = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_stereo])
    return (check_stereo,)


@app.cell(hide_code=True)
def _(check_stereo, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_stereo.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Interpolation against extrapolation: doubt grows away from the cameras

    Sections 1 and 2 explain holes and poor depth. Can one number predict how bad a novel view gets?
    A Gaussian process (GP) over the camera position is a simple error model.
    The training cameras are its inputs. Its posterior variance (T3) is small near a training camera.
    Far from all of them, $k_\psi \to 0$, so the variance returns to the prior value 1.
    The kernel length $\ell$ says how far one camera's knowledge reaches.
    The cameras of section 1 are the inputs here. Drag $N$ and the arc above to change them.

    ArtiFixer creates such gaps on purpose for its training data (ArtiFixer paper, Sec. G and Algorithm 1, p. 15).
    Algorithm 1 seeds two groups with the farthest camera pair and gives each camera to the nearer seed.
    In each group it keeps $K$ cameras by farthest point sampling.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    gp = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\sigma^2(\psi) &= 1 - k_\psi^\top \big(\mathbf{K} + \sigma_n^2 I\big)^{-1} k_\psi \\[4pt]"
                r"k(a, b) &= \exp\!\big(-\lVert c_a - c_b \rVert^2 / (2 \cdot \note{ll}{\tangle{ell}}^2)\big) \\[4pt]"
                r"\psi &= \note{pp}{\tangle{psi}}^\circ,\quad K = \note{kk}{\tangle{k}}\ \text{per group}"
                r"\end{aligned}"
            ),
            parameters={
                "ell": {"value": 0.8, "min_value": 0.2, "max_value": 3.0, "step": 0.05, "digits": 2, "color": MODEL},
                "psi": {"value": 60, "min_value": -180, "max_value": 180, "step": 5, "digits": 0, "color": STATE},
                "k": {"value": 2, "min_value": 1, "max_value": 6, "step": 1, "digits": 0, "color": DATA},
            },
            notes={
                "ll": "kernel length: reach of one camera",
                "pp": "angle of the novel camera",
                "kk": "cameras that Algorithm 1 keeps",
            },
            theme="light",
        )
    )
    return (gp,)


@app.cell(hide_code=True)
def _(ObservablePlot, coverage, gp, mo):
    _sc = scene()
    _c, _g, _g0 = coverage.values, gp.values, gp.committed_values
    _train = camera_angles(_c["n"], _c["span"])
    _kept = sorted(sum(camera_sampling(pose_distance(_train, _sc["ring"]), int(_g["k"])), []))
    _grid = np.linspace(-180.0, 180.0, 145)
    _std_all = gp_std(_train, _grid, _g["ell"], gp_noise(), _sc["ring"])
    _std_kept = gp_std(_train[_kept], _grid, _g["ell"], gp_noise(), _sc["ring"])
    _std_before = gp_std(_train, _grid, _g0["ell"], gp_noise(), _sc["ring"])
    _holes = 1.0 - opacity_curve(_c["n"], _c["span"], _grid[::4], _sc)
    _rows = [{"a": float(a), "s": float(s), "curve": "GP spread, all cameras"} for a, s in zip(_grid, _std_all)]
    _rows += [{"a": float(a), "s": float(s), "curve": "GP spread, Algorithm 1"} for a, s in zip(_grid, _std_kept)]
    _rows += [{"a": float(a), "s": float(h), "curve": "1 - opacity (section 1)"} for a, h in zip(_grid[::4], _holes)]
    spread_now = float(gp_std(_train, np.array([_g["psi"]]), _g["ell"], gp_noise(), _sc["ring"])[0])
    spread_kept = float(gp_std(_train[_kept], np.array([_g["psi"]]), _g["ell"], gp_noise(), _sc["ring"])[0])
    gp_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-180, 180], label: "camera angle ψ [degrees]" },
            y: { domain: [0, 1.05], grid: true, label: "spread / share" },
            color: { legend: true, domain: ["GP spread, all cameras", "GP spread, Algorithm 1", "1 - opacity (section 1)"],
                     range: ["#b45b1b", "#e0a070", "#444444"] },
            marks: [
                Plot.line(before, { x: "a", y: "s", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "a", y: "s", stroke: "curve", strokeWidth: 2 }),
                Plot.ruleX(train, { x: "a", y1: 0, y2: 0.1, stroke: "#147a68", strokeWidth: 2 }),
                Plot.dot(kept, { x: "a", y: 0.03, fill: "#147a68", r: 4.5 }),
                Plot.ruleX([psi], { stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={
            "rows": _rows,
            "before": [{"a": float(a), "s": float(s)} for a, s in zip(_grid, _std_before)],
            "train": [{"a": float(a)} for a in _train],
            "kept": [{"a": float(_train[i])} for i in _kept],
            "psi": float(_g["psi"]),
        },
        width=620,
        height=320,
    )
    mo.vstack(
        [
            gp,
            gp_plot,
            mo.md(
                rf"""
                Teal ticks: the {len(_train)} training cameras of section 1. Teal dots: the {len(_kept)} that Algorithm 1 keeps.
                Blue line: the novel camera. At $\psi = {_g["psi"]:.0f}^\circ$ the GP spread is ${spread_now:.2f}$
                with all cameras and ${spread_kept:.2f}$ with the kept ones. The noise is $\sigma_n = {gp_noise():.2f}$.
                Gray: the share of the novel image without two views, from section 1.
                """
            ),
        ],
        gap=0.6,
    )
    return spread_kept, spread_now


@app.cell(hide_code=True)
def _(coverage, gp, mo, spread_kept, spread_now):
    _sc = scene()
    _c, _g = coverage.values, gp.values
    _train = camera_angles(_c["n"], _c["span"])
    _gap = float(np.diff(_train).max()) if len(_train) > 1 else 0.0
    _mid = float(gp_std(_train, np.array([0.5 * (_train[0] + _train[1])]), _g["ell"], gp_noise(), _sc["ring"])[0])
    _facts = chain_facts()
    mo.md(rf"""
    **Analogy.** A weather station knows the weather at its own place. Between two stations a guess is fair.
    Far outside the network every guess falls back to the climate average.

    **Do.** Predict first, then drag to check:

    1. Move $\psi$ from the middle of the arc to the opposite side. Where does the spread reach 1?
    2. Make $\ell$ small. What happens between two neighbouring cameras?
    3. Set $K$ to 1. Which cameras does Algorithm 1 keep, and how do the gaps change?

    **Observe.** Now the spread is ${spread_now:.2f}$ at $\psi = {_g["psi"]:.0f}^\circ$ (${spread_kept:.2f}$ with Algorithm 1).
    Midway between the first two cameras, {_gap:.0f} degrees apart, it is ${_mid:.2f}$: interpolation.
    The gray curve and the GP spread rise together outside the arc: extrapolation.
    The Eyeful kitchen benchmark of real2sim2real tests camera {_facts["test_camera"]} between its rig neighbours: interpolation.
    A robot that walks around the room asks for extrapolation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gp = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_gp])
    return (check_gp,)


@app.cell(hide_code=True)
def _(check_gp, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_gp.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: which camera sees which surface point": mo.md(r"""
            Why two tests? The table is convex, the wall surrounds everything.
            A point $p$ on the table edge has the outward normal $p / r$.
            The camera at $c$ sees it only from the front: $(c - p) \cdot p > 0$.
            From the front, the straight line to $p$ leaves the convex disc at once, so nothing else hides $p$.
            A wall point hides only behind the table. The segment from $c$ to $p$ misses the disc
            when its closest point lies $r$ or more from the centre. That closest point has $s = -c \cdot (p - c) / \lVert p - c \rVert^2$,
            clipped to $[0, 1]$.
            Both points must also lie in the field of view. Their angle to the camera axis is at most half of it.
            The test `test_visibility_matches_ray_marching` checks all of this by walking along each segment.
            """),
            "Derivation: the depth error of a stereo pair": mo.md(r"""
            Why a derivative? A small error $e$ in the disparity moves the depth along the tangent of $z(d)$.
            From $z = f B / d$ (T2): $\dfrac{dz}{dd} = -\dfrac{f B}{d^2}$.
            Replace $d$ by $f B / z$: $\dfrac{dz}{dd} = -\dfrac{z^2}{f B}$.
            So $\delta z \approx z^2 e / (f B)$.
            The exact error for a disparity read $e$ too large is $z - \dfrac{f B}{d + e} = \dfrac{z^2 e}{f B + z e}$.
            It is smaller than the linear value, and the two agree when $z e \ll f B$.
            The test `test_stereo_error_matches_a_finite_difference` checks the slope with a central difference.
            """),
            "Derivation: the GP spread at a camera and far away": mo.md(r"""
            Why these two limits? They fix the two ends of the error model.
            At a training input $x_i$ with $\sigma_n \to 0$, $k_x$ is column $i$ of $\mathbf{K}$.
            Then $\mathbf{K}^{-1} k_x = e_i$ and $k_x^\top \mathbf{K}^{-1} k_x = k(x_i, x_i)$, so the variance (T3) is 0.
            Far from all inputs every entry of $k_x$ goes to 0, so the variance returns to $k(x, x) = 1$.
            In between, the variance is a Schur complement of the joint covariance of the training values and $f(x)$.
            The test `test_gp_variance_limits_and_cholesky` checks both limits and compares with a Cholesky factor.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _f = chain_facts()
    _train = ", ".join(str(c) for c in _f["train_cameras"])
    mo.md(rf"""
    ## 4. In real2sim2real

    The chain tests its splats in three ways. Each one sits at a different place between interpolation and extrapolation.

    | Test | Held-out views | Kind |
    |:---|:---|:---|
    | `recon.gsplat`, parameter `test_every: {_f["test_every"]}` | every {_f["test_every"]}th frame of the capture path | interpolation in time |
    | Eyeful Tower kitchen benchmark | camera {_f["test_camera"]} of the {_f["rig_cameras"]}-camera rig, all {_f["shots"]} shots | interpolation in angle |
    | ArtiFixer training split (paper Algorithm 1) | views far from both groups of kept cameras | extrapolation |

    The plugin `recon.gsplat` marks frame $i$ as a test frame when $i \bmod {_f["test_every"]} = 0$
    ([`real2sim2real/plugins/recon_gsplat.py`](../../real2sim2real/plugins/recon_gsplat.py), function `run`).
    A test frame inside the path lies between two training frames. Frame 0 is a test frame at the start of the path.
    The Eyeful benchmark trains on cameras {_train} at every {_f["shot_step"]}th shot ({_f["train_photos"]} photos).
    These cameras are the rig neighbours of camera {_f["test_camera"]}, so its views lie between seen views.
    The dataset comes from VR-NeRF ([Eyeful Tower](https://github.com/facebookresearch/EyefulTower), Xu et al. 2023).
    ArtiFixer trains on reconstructions from {_f["k_min"]} to {_f["k_max"]} cameras per group (ArtiFixer paper, Sec. 4.1, p. 5).
    Its novel views look into the gaps, and the model learns to fill them.
    The next notebook, [`34_artifixer_opacity_mixing.py`](34_artifixer_opacity_mixing.py), shows how the opacity map tells the model where to fill.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Teach back

            **Teach back.** A phone films a kitchen from the doorway only. A robot will drive behind the kitchen island.
            Which parts of its camera images will the splat render well? Why do more photos from the doorway not help?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The robot sees the back of the island and the wall behind the doorway. No doorway photo shows them.
            So those pixels have fewer than two views and no reliable depth (T1). In the toy, their opacity is 0.
            More doorway photos add views of the same front faces only. They shorten no gap in angle, so the
            GP spread at the robot's position stays near the prior (T3). Only photos from new positions, or a
            generator such as ArtiFixer, fill the holes.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation, then section 3.
            For the GP formula, read Rasmussen and Williams (2006), chapter 2.2.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 6. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
