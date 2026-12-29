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
def tracer_constants():
    """Constants of the 3DGRT and 3DGUT configs in 3DGRUT-ArtiFixer at 6e913637.

    configs/render/3dgrt.yaml: kernel degree 4 (line 5), min alpha 1/255 (line 8), max alpha 0.99 (line 9),
    min kernel response 0.0113 (line 7), min transmittance 0.001 (line 12).
    configs/render/3dgut.yaml: kernel degree 2 (line 8), min transmittance 0.0001 (line 10).
    threedgrt_tracer/include/3dgrt/pipelineParameters.h line 53: 16 hits per trace call.
    """
    return {"degree_3dgrt": 4, "degree_3dgut": 2, "min_alpha": 1.0 / 255.0, "max_alpha": 0.99,
            "min_response": 0.0113, "min_transmittance_3dgrt": 0.001, "min_transmittance_3dgut": 0.0001,
            "hits_per_trace": 16}


@app.function
def plugin_settings():
    """Settings of the plugin recon.3dgrut of real2sim2real: the upstream app config and its training steps."""
    return {"app": "apps/colmap_3dgut_sparse_mcmc", "steps": 10_000}


@app.function
def rotation_z(phi_deg):
    """Rotation by phi degrees about the z axis (the top view turns in the x-y plane)."""
    c, s = math.cos(math.radians(phi_deg)), math.sin(math.radians(phi_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@app.function
def particle_frame(o, d, mu, R, S):
    """The ray in the canonical frame of a particle: o' = S^-1 R^T (o - mu), d' = S^-1 R^T d normalized.

    3DGRT processHit (threedgrt_tracer/include/3dgrt/kernels/cuda/gaussianParticles.cuh lines 352-358);
    3DGUT cannonicalRay (threedgut_tracer/include/3dgut/kernels/slang/models/gaussianParticles.slang lines 96-110).
    """
    R, S = np.asarray(R, dtype=float), np.asarray(S, dtype=float)
    o_c = (R.T @ (np.asarray(o, dtype=float) - np.asarray(mu, dtype=float))) / S
    d_u = (R.T @ np.asarray(d, dtype=float)) / S
    return o_c, d_u / np.linalg.norm(d_u)


@app.function
def kernel_response(g, degree=2):
    """Generalized Gaussian of degree n at the squared canonical distance g: exp(-(4.5 / 3^n) g^(n / 2)).

    particleResponse (gaussianParticles.cuh lines 243-283) for n = 1 to 5; degree 2 is exp(-g / 2).
    Every degree gives exp(-4.5) at g = 9, three standard deviations.
    """
    return np.exp(-(4.5 / 3.0**degree) * np.power(np.asarray(g, dtype=float), degree / 2.0))


@app.function
def ray_hit(o, d, mu, R, S, density, degree=2, max_alpha=0.99):
    """Peak response of a particle along a ray, as in 3DGRT processHit (gaussianParticles.cuh lines 352-372).

    g = |d' x o'|^2 (squared distance of closest approach in the canonical frame), response = kernel(g),
    alpha = min(0.99, density * response), hit distance |S d' (-(d' . o'))| in world units.
    """
    o_c, d_c = particle_frame(o, d, mu, R, S)
    cross = np.cross(d_c, o_c)
    g = float(cross @ cross)
    response = float(kernel_response(g, degree))
    tp = -float(d_c @ o_c)
    step = np.asarray(S, dtype=float) * d_c * tp
    return {"g": g, "response": response, "alpha": min(max_alpha, density * response),
            "t_hit": float(np.linalg.norm(step)), "ahead": tp > 0.0,
            "point": np.asarray(o, dtype=float) + np.asarray(R, dtype=float) @ step}


@app.function
def mahalanobis2_along(o, d, mu, R, S, t):
    """Squared Mahalanobis distance of the ray points o + t d to the particle (T2), for each t."""
    pts = np.asarray(o, dtype=float)[None, :] + np.asarray(t, dtype=float)[:, None] * np.asarray(d, dtype=float)[None, :]
    w = (pts - np.asarray(mu, dtype=float)) @ np.asarray(R, dtype=float) / np.asarray(S, dtype=float)
    return np.sum(w * w, axis=1)


@app.function
def ellipse_slice(mu, R, S, radius, k=121):
    """k points of the top-view ellipse at Mahalanobis distance `radius` (the plane z = mu_z)."""
    t = np.linspace(0.0, 2.0 * math.pi, k)
    local = np.stack([radius * S[0] * np.cos(t), radius * S[1] * np.sin(t), np.zeros_like(t)])
    return (np.asarray(mu, dtype=float)[:, None] + np.asarray(R, dtype=float) @ local)[:2].T


@app.function
def ray_setup():
    """The scene of section 1 (ours): camera at the origin, particle centre, third scale, plot range of t."""
    return {"origin": np.zeros(3), "mu": np.array([0.5, 3.0, 0.0]), "s3": 0.5, "t_max": 6.0}


@app.function
def section1_case(theta_deg, s1, s2, phi_deg, density, degree):
    """Ray at angle theta from the forward axis (y), particle with scales (s1, s2, s3) turned by phi."""
    setup = ray_setup()
    d = np.array([math.sin(math.radians(theta_deg)), math.cos(math.radians(theta_deg)), 0.0])
    R, S = rotation_z(phi_deg), np.array([s1, s2, setup["s3"]])
    hit = ray_hit(setup["origin"], d, setup["mu"], R, S, density, degree)
    t = np.linspace(0.0, setup["t_max"], 601)
    m2 = mahalanobis2_along(setup["origin"], d, setup["mu"], R, S, t)
    curve = kernel_response(m2, degree)
    k = int(np.argmax(curve))
    return {"d": d, "R": R, "S": S, "hit": hit, "t": t, "curve": curve, "grid_max": float(curve[k]),
            "grid_argmax": float(t[k]), "mu": setup["mu"]}


@app.function
def trace_hits(hits, t_min):
    """Blend the hits of one ray front to back with the early stop of 3DGRT.

    hits: list of (distance, alpha, colour). The tracer sorts them by distance for this ray. Before each hit it
    checks T > t_min (threedgrt_tracer/src/kernels/cuda/referenceOptix.cu lines 128 and 138); a processed hit
    adds alpha T c and multiplies T by 1 - alpha (gaussianParticles.cuh lines 368-384).
    """
    order = sorted(range(len(hits)), key=lambda i: hits[i][0])
    T, color, used, weights, after = 1.0, np.zeros(3), [], [], []
    for i in order:
        if not T > t_min:
            break
        _, a, c = hits[i]
        weights.append(a * T)
        color = color + a * T * np.asarray(c, dtype=float)
        T *= 1.0 - a
        used.append(i)
        after.append(T)
    return {"order": order, "used": used, "weights": np.array(weights), "after": np.array(after), "T": T,
            "color": color}


@app.function
def hits_processed(alphas_in_order, t_min):
    """Number of hits the early stop lets through, from the cumulative products (no loop).

    Hit k (from 1) is processed when the light before it, prod_{j<k} (1 - alpha_j), is above t_min.
    """
    before = np.concatenate([[1.0], np.cumprod(1.0 - np.asarray(alphas_in_order, dtype=float))[:-1]])
    passed = before > t_min
    return int(np.argmin(passed)) if not passed.all() else len(passed)


@app.function
def particle_setup():
    """The three particles of section 2 (ours): names, RGB colours, hit distances of B and C in metres."""
    return {"names": ("A", "B", "C"), "colors": ((0.86, 0.24, 0.20), (0.18, 0.62, 0.32), (0.20, 0.36, 0.86)),
            "t_b": 2.0, "t_c": 3.0}


@app.function
def section2_case(t_a, o_a, o_b, o_c, t_min):
    """Three particles on one ray, the ray through each centre: alpha = min(0.99, density)."""
    setup = particle_setup()
    max_alpha = tracer_constants()["max_alpha"]
    dist = (t_a, setup["t_b"], setup["t_c"])
    hits = [(dist[i], min(max_alpha, o), setup["colors"][i]) for i, o in enumerate((o_a, o_b, o_c))]
    out = trace_hits(hits, t_min)
    out.update({"dist": dist, "alphas": [h[1] for h in hits], "names": setup["names"], "colors": setup["colors"]})
    return out


@app.function
def css_rgb(c):
    """An RGB colour in [0, 1] as a CSS string."""
    r, g, b = (int(round(255 * min(1.0, max(0.0, float(v))))) for v in c)
    return f"rgb({r}, {g}, {b})"


@app.function
def tex_sci(x):
    """x with three significant digits in LaTeX: 0.0123 stays, 0.000512 becomes 5.12 \\times 10^{-4}."""
    if x == 0.0:
        return "0"
    mantissa, exponent = f"{x:.2e}".split("e")
    exponent = int(exponent)
    if exponent >= -2:
        return f"{x:.{max(0, 2 - exponent)}f}"
    return rf"{mantissa} \times 10^{{{exponent}}}"


@app.function
def teach_back_case():
    """The particle of the teach-back question (ours): round, scale 0.5 m, density 0.9, kernel degree 2."""
    s, density = 0.5, 0.9
    out = {"s": s, "density": density, "misses": (1.0, 1.6)}
    for miss in out["misses"]:
        hit = ray_hit(np.array([miss, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 3.0, 0.0]),
                      np.eye(3), np.full(3, s), density)
        out[miss] = hit
    return out


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    c = tracer_constants()
    return [
        ("How does 3DGRT put a ray into the frame of a particle?",
         "o' = S⁻¹ Rᵀ (o − μ) and d' = S⁻¹ Rᵀ d, then d' is normalized. There the particle is a unit ball."),
        ("Where along a ray is the response of a particle largest, and how large is it?",
         "At the closest approach in the particle frame. Its squared distance is g = |d' × o'|²; "
         "the degree-2 response is exp(−g/2)."),
        ("How does a response become an alpha, and when does the tracer drop a hit?",
         f"α = min({c['max_alpha']}, density × response). It drops a hit with a response below "
         f"{c['min_response']} or α below 1/{round(1 / c['min_alpha'])}."),
        ("What is the hit distance of a particle on a ray?",
         "|S d' (−(d'·o'))|: the world distance from the ray origin to the point of peak response."),
        ("When does a 3DGRT ray stop, and with which threshold?",
         f"Before each hit it checks T > min_transmittance: {c['min_transmittance_3dgrt']} in 3dgrt.yaml, "
         f"{c['min_transmittance_3dgut']} in 3dgut.yaml. The last processed hit may push T below it."),
        ("What does a rasterizer sort by, and what does a ray tracer sort by?",
         "The rasterizer sorts the particles once, by tile and centre depth. The tracer sorts hits by hit distance, "
         f"per ray, {c['hits_per_trace']} hits per trace call."),
        ("Where do the kernels of degree 2 and 4 give the same response?",
         "At the centre (1) and at three standard deviations (exp(−4.5)): the constant is 4.5 / 3ⁿ."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A ray is origin plus distance",
         r"A ray from the origin $o$ in the direction $d$ is the set of points $o + t\,d$ with $t \ge 0$."),
        ("T2", "Whitening turns ellipsoids into balls",
         r"For $\Sigma = R S^2 R^\top$, $R$ a rotation and $S$ diagonal, "
         r"$(x - \mu)^\top \Sigma^{-1} (x - \mu) = \lVert S^{-1} R^\top (x - \mu) \rVert^2$."),
        ("T3", "Closest point of a line",
         r"For a unit vector $u$, the point of the line $p + t\,u$ closest to the origin has $t = -u \cdot p$. "
         r"Its squared distance to the origin is $\lVert u \times p \rVert^2$."),
        ("T4", "Light passes layers by product",
         r"Light that passes layers with opacities $\alpha_1, \dots, \alpha_n$ keeps the fraction "
         r"$(1 - \alpha_1)(1 - \alpha_2)\cdots(1 - \alpha_n)$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("W", "Ray in the particle frame", ["T1", "T2"]),
        ("M", "Peak response at closest approach", ["W", "T3"]),
        ("H", "Alpha and hit distance", ["M"]),
        ("B", "Sorted blend with early stop", ["H", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A 2D Gaussian has the standard deviations 2 m along x and 0.5 m along y. "
         "A point lies 1 m from the centre, along y. What is its Mahalanobis distance?",
         "2", ["1", "0.5", "4"],
         "Divide the offset by the spread along its own axis: 1 / 0.5 = 2. The answer 1 is the plain distance, "
         "and 0.5 divides by the spread along x. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 2."),
        ("footing", "R is a rotation matrix. Which matrix undoes it?",
         "Rᵀ", ["−R", "R²", "R itself"],
         "A rotation keeps lengths and angles, so its inverse is its transpose. −R also flips every vector. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "Two layers with α = 0.5 and α = 0.8 lie on a ray. What share of the light passes both?",
         "0.1", ["0.4", "0.3", "0.65"],
         "The kept shares multiply (T4): 0.5 · 0.2 = 0.1. The answer 0.4 multiplies the alphas instead. "
         "If this was new, read [Gaussian splatting](30_gaussian_splatting.py), section 2."),
        (1, "A ray misses the centre of a particle. You double the particle scale across the ray. "
         "What happens to the peak response along the ray?",
         "It grows", ["It falls", "It stays the same", "It doubles exactly"],
         "The miss in the particle frame halves, so g falls to a quarter and exp(−g/2) grows. "
         "It does not double: the response is not linear in the scale."),
        (1, "The kernel degree changes from 2 to 4. Where do the two responses agree?",
         "At the centre and at three σ", ["At the centre only", "At the centre and at one σ", "At no point"],
         "Both use the constant 4.5 / 3ⁿ, so both give exp(−4.5) at three standard deviations and 1 at the centre. "
         "Degree 4 is flatter inside and steeper outside."),
        (2, "Four hits with α = 0.95 each lie on a ray. The ray stops when T falls to 0.001 or below. "
         "How many hits does it process?",
         "3", ["2", "4", "1"],
         "The light before the hits is 1, 0.05, 0.0025 and 0.000125. The third hit still sees T above 0.001. "
         "The answer 2 checks T after the hit, as gsplat does."),
        (2, "A rasterizer (notebook 30) and the 3DGRT tracer both blend front to back. What do they sort by?",
         "Centre depth, then hit distance", ["Hit distance, then centre depth", "Hit distance in both",
                                            "Nothing: the blend ignores order"],
         "The rasterizer sorts the particles once, by tile and centre depth. The tracer sorts the hits of each ray by distance. "
         "Order matters whenever colours differ (notebook 30, section 2)."),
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
def random_particles_and_rays(n, seed):
    """n random 3D particles (rotation from a QR step, scales 0.2 to 1.5 m) and unit rays that pass them ahead."""
    rng = np.random.default_rng(seed)
    cases = []
    while len(cases) < n:
        q, r = np.linalg.qr(rng.standard_normal((3, 3)))
        R = q * np.sign(np.diag(r))
        S = rng.uniform(0.2, 1.5, 3)
        mu = rng.uniform(-1.0, 1.0, 3) + np.array([0.0, 0.0, 6.0])
        target = mu + rng.uniform(-1.5, 1.5, 3) * S
        d = target / np.linalg.norm(target)
        if ray_hit(np.zeros(3), d, mu, R, S, 1.0)["ahead"]:
            cases.append((R, S, mu, d))
    return cases


@app.function
def test_peak_response_matches_a_grid_search():
    # The brute force evaluates the kernel at 200,001 ray points from t = 0 to 14 m (spacing 7e-5 m).
    t = np.linspace(0.0, 14.0, 200_001)
    for R, S, mu, d in random_particles_and_rays(25, seed=3):
        for degree in (2, 4):
            grid = kernel_response(mahalanobis2_along(np.zeros(3), d, mu, R, S, t), degree).max()
            assert abs(grid - ray_hit(np.zeros(3), d, mu, R, S, 1.0, degree)["response"]) < 1e-6


@app.function
def test_hit_distance_is_the_argmax():
    # For a unit direction the hit distance is the ray parameter of the peak; the grid finds it to half a step.
    t = np.linspace(0.0, 14.0, 200_001)
    for R, S, mu, d in random_particles_and_rays(25, seed=4):
        m2 = mahalanobis2_along(np.zeros(3), d, mu, R, S, t)
        assert abs(t[int(np.argmin(m2))] - ray_hit(np.zeros(3), d, mu, R, S, 1.0)["t_hit"]) < 1e-4


@app.function
def test_cross_product_gives_the_minimum_mahalanobis_distance():
    # m^2(t) = |a + t b|^2 with a = S^-1 R^T (o - mu), b = S^-1 R^T d. Its minimum over all t is |a|^2 - (a.b)^2 / |b|^2.
    for R, S, mu, d in random_particles_and_rays(25, seed=5):
        a, b = (R.T @ (-mu)) / S, (R.T @ d) / S
        assert abs(ray_hit(np.zeros(3), d, mu, R, S, 1.0)["g"] - (a @ a - (a @ b) ** 2 / (b @ b))) < 1e-9


@app.function
def test_alpha_never_exceeds_the_clamp():
    rng = np.random.default_rng(6)
    c = tracer_constants()
    for R, S, mu, d in random_particles_and_rays(25, seed=6):
        hit = ray_hit(np.zeros(3), d, mu, R, S, float(rng.uniform(0.0, 10.0)))
        assert 0.0 <= hit["alpha"] <= c["max_alpha"]
    assert ray_hit(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 3.0]), np.eye(3), np.ones(3), 5.0)[
        "alpha"] == c["max_alpha"]


@app.function
def test_kernel_constants_match_the_code():
    # The constants s of particleResponse (gaussianParticles.cuh lines 243-283) against -4.5 / 3^n, and exp(-4.5) at 3 sigma.
    code = {1: -1.5, 2: -0.5, 3: -0.166666666667, 4: -0.0555555555556, 5: -0.0185185185185, 8: -0.000685871056241}
    for n, s in code.items():
        assert abs(s - (-4.5 / 3.0**n)) < 1e-11
        assert abs(float(kernel_response(9.0, n)) - math.exp(-4.5)) < 1e-12


@app.function
def test_early_stop_matches_the_closed_count():
    # Equal alphas: hit k is processed when (1 - alpha)^(k-1) > t_min, so the count is ceil(ln t_min / ln(1 - alpha))
    # when that ratio is no whole number (a whole number is a tie that rounding decides).
    for alpha, t_min in [(0.95, 0.001), (0.5, 0.001), (0.7, 0.0001), (0.99, 0.0003)]:
        n = 12
        hits = [(float(k + 1), alpha, (1.0, 1.0, 1.0)) for k in range(n)]
        closed = min(n, math.ceil(math.log(t_min) / math.log(1.0 - alpha)))
        assert len(trace_hits(hits, t_min)["used"]) == closed == hits_processed([alpha] * n, t_min)


@app.function
def test_processed_weights_sum_to_one_minus_transmittance():
    rng = np.random.default_rng(9)
    for _ in range(20):
        n = int(rng.integers(1, 15))
        hits = [(float(t), float(a), rng.uniform(0.0, 1.0, 3)) for t, a in zip(rng.uniform(0.0, 10.0, n), rng.uniform(0.0, 0.99, n))]
        out = trace_hits(hits, 0.001)
        assert abs(out["weights"].sum() - (1.0 - out["T"])) < 1e-12
        alphas = [hits[i][1] for i in out["order"]]
        assert len(out["used"]) == hits_processed(alphas, 0.001)


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(): Mahalanobis 2, the share 0.1, three hits, the growing response.
    m2 = mahalanobis2_along(np.zeros(3), np.array([0.0, 1.0, 0.0]), np.zeros(3), np.eye(3), np.array([2.0, 0.5, 1.0]),
                            np.array([1.0]))
    assert abs(math.sqrt(m2[0]) - 2.0) < 1e-12
    assert abs((1.0 - 0.5) * (1.0 - 0.8) - 0.1) < 1e-12
    assert len(trace_hits([(float(k), 0.95, (1, 1, 1)) for k in range(1, 5)], 0.001)["used"]) == 3
    assert hits_processed([0.95] * 4, 0.001) == 3
    d, mu = np.array([0.0, 1.0, 0.0]), np.array([1.0, 3.0, 0.0])
    narrow = ray_hit(np.zeros(3), d, mu, np.eye(3), np.array([0.5, 0.5, 0.5]), 1.0)["response"]
    wide = ray_hit(np.zeros(3), d, mu, np.eye(3), np.array([1.0, 0.5, 0.5]), 1.0)["response"]
    assert wide > narrow and abs(wide / narrow - 2.0) > 0.1
    q = teach_back_case()
    c = tracer_constants()
    near, far = q[q["misses"][0]], q[q["misses"][1]]
    assert near["response"] > c["min_response"] and near["alpha"] > c["min_alpha"]
    assert far["response"] < c["min_response"]
    R = rotation_z(30.0)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-15)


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Ray tracing Gaussian particles (3DGRT): hits, hit order, transmittance

    A rasterizer projects each particle onto the image with one linear map. A ray tracer sends one ray for each pixel instead.
    Rays fit any camera model, and they also serve reflections and shadows.
    For each ray the tracer must answer three questions. Which particles does the ray hit? How much does each one count?
    In which order do they count?
    This notebook answers them with the formulas of 3DGRT (Moenne-Loccoz et al., SIGGRAPH Asia 2024).

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The real2sim2real chain | [`real2sim2real/README.md`](../../real2sim2real/README.md) |
    | Scene folders for 3DGRUT and ArtiFixer | [`real2sim2real/plugins/artifixer_scene.py`](../../real2sim2real/plugins/artifixer_scene.py) |
    | Projection and blend of a rasterizer | [Gaussian splatting](30_gaussian_splatting.py) |
    | Projection with sigma points (3DGUT) | [3DGUT unscented transform](32_3dgut_unscented.py) |

    Notation: a particle has the centre $\mu$, the rotation $R$, the scales $S = \operatorname{diag}(s_1, s_2, s_3)$
    and the density $o$. Its covariance is $\Sigma = R S^2 R^\top$.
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
    ## 1. The peak response of a particle along a ray

    A ray (T1) passes a Gaussian particle. The particle density changes along the ray.
    Which single number should the tracer take? 3DGRT takes the peak of the response along the ray.
    The peak lies where the ray comes closest to the centre, measured in Mahalanobis distance.
    To find that point, map the ray into the frame where the particle is a unit ball (T2):

    $$o' = S^{-1} R^\top (o - \mu),\qquad d' = \frac{S^{-1} R^\top d}{\lVert S^{-1} R^\top d \rVert}.$$

    In that frame the closest approach is a plain closest point of a line (T3):

    $$g = \lVert d' \times o' \rVert^2,\qquad \rho = e^{-\frac{4.5}{3^n} g^{n/2}},\qquad
      \alpha = \min(0.99,\ o\,\rho),\qquad t_{hit} = \lVert S\,d'\,(-d' \cdot o') \rVert.$$

    For the kernel degree $n = 2$, $\rho = e^{-g/2}$: the Gaussian itself.
    3DGRT runs these lines in
    [`processHit`](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgrt_tracer/include/3dgrt/kernels/cuda/gaussianParticles.cuh#L352-L372).
    The kernel of degree $n$ is in
    [`particleResponse`](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgrt_tracer/include/3dgrt/kernels/cuda/gaussianParticles.cuh#L243-L283).
    The plot shows the top view, in the plane of the ray. The curve on the right checks $\rho$ point by point along the ray.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    ray = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"s_1 &= \note{sa}{\tangle{s1}},\quad s_2 = \note{sb}{\tangle{s2}},\quad"
                r" \varphi = \note{ph}{\tangle{phi}}^\circ \\[4pt]"
                r"d &= (\sin\theta,\ \cos\theta,\ 0),\quad R = R_z(\varphi) \\[4pt]"
                r"\theta &= \note{th}{\tangle{theta}}^\circ,\quad o = \note{de}{\tangle{dens}},\quad n = \note{nn}{\tangle{n}}"
                r"\end{aligned}"
            ),
            parameters={
                "theta": {"value": 5.0, "min_value": -20.0, "max_value": 30.0, "step": 0.5, "digits": 1, "color": STATE},
                "s1": {"value": 0.8, "min_value": 0.1, "max_value": 1.2, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "s2": {"value": 0.25, "min_value": 0.1, "max_value": 1.2, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "phi": {"value": 30.0, "min_value": -90.0, "max_value": 90.0, "step": 1.0, "digits": 0, "color": MODEL},
                "dens": {"value": 0.8, "min_value": 0.05, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "n": {"value": 2, "min_value": 1, "max_value": 5, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "th": "ray angle from the forward axis",
                "sa": "scale along its own x",
                "sb": "scale along its own y",
                "ph": "turn of the particle about z",
                "de": "density: peak opacity",
                "nn": "kernel degree",
            },
            theme="light",
        )
    )
    return (ray,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ray):
    _v, _v0 = ray.values, ray.committed_values
    case = section1_case(_v["theta"], _v["s1"], _v["s2"], _v["phi"], _v["dens"], int(_v["n"]))
    _before = section1_case(_v0["theta"], _v0["s1"], _v0["s2"], _v0["phi"], _v0["dens"], int(_v0["n"]))
    _hit = case["hit"]
    _point = _hit["point"]
    _t_max = ray_setup()["t_max"]

    def _xy(points):
        return [{"x": float(a), "y": float(b)} for a, b in points]

    _rings = []
    for _r in (1.0, 2.0, 3.0):
        _rings += [{"x": float(a), "y": float(b), "ring": f"{_r:.0f}"} for a, b in ellipse_slice(case["mu"], case["R"], case["S"], _r)]
    top_plot = ObservablePlot(
        """
        Plot.plot({
            width, aspectRatio: 1,
            x: { domain: [-1.8, 3.0], label: "x [m]" },
            y: { domain: [-0.2, 4.6], grid: true, label: "forward [m]" },
            marks: [
                Plot.frame({ stroke: "#dddddd" }),
                Plot.line(rings, { x: "x", y: "y", z: "ring", stroke: "#b45b1b", strokeOpacity: 0.75, clip: true }),
                Plot.line(touch, { x: "x", y: "y", stroke: "#222222", strokeDasharray: "3,3", clip: true }),
                Plot.line(rayline, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2.5, clip: true }),
                Plot.dot([centre], { x: "x", y: "y", r: 4, fill: "#b45b1b" }),
                Plot.dot([hit], { x: "x", y: "y", r: 5, fill: "#222222", clip: true }),
                Plot.dot([{ x: 0, y: 0 }], { x: "x", y: "y", r: 5, fill: "#246bce", symbol: "triangle" }),
            ],
        })
        """,
        variables={
            "rings": _rings,
            "touch": _xy(ellipse_slice(case["mu"], case["R"], case["S"], math.sqrt(_hit["g"]))),
            "rayline": [{"x": 0.0, "y": 0.0}, {"x": float(case["d"][0] * _t_max), "y": float(case["d"][1] * _t_max)}],
            "centre": {"x": float(case["mu"][0]), "y": float(case["mu"][1])},
            "hit": {"x": float(_point[0]), "y": float(_point[1])},
        },
        width=340,
        height=340,
    )
    response_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, tmax], label: "distance t along the ray [m]" },
            y: { domain: [0, 1], grid: true, label: "response ρ" },
            marks: [
                Plot.ruleY([cut], { stroke: "#6f5cbd", strokeDasharray: "2,3" }),
                Plot.ruleX([thit], { stroke: "#246bce", strokeDasharray: "5,3" }),
                Plot.ruleY([peak], { stroke: "#a23b78", strokeDasharray: "5,3" }),
                Plot.line(before, { x: "t", y: "r", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "t", y: "r", stroke: "#222222", strokeWidth: 2 }),
            ],
        })
        """,
        variables={
            "curve": [{"t": float(a), "r": float(b)} for a, b in zip(case["t"], case["curve"])],
            "before": [{"t": float(a), "r": float(b)} for a, b in zip(_before["t"], _before["curve"])],
            "thit": _hit["t_hit"],
            "peak": _hit["response"],
            "cut": tracer_constants()["min_response"],
            "tmax": _t_max,
        },
        width=390,
        height=300,
    )
    mo.vstack(
        [
            ray,
            mo.hstack([top_plot, response_plot], justify="start", gap=1),
            mo.md(
                rf"""
                The particle sits at $\mu$ = ({case["mu"][0]:.1f}, {case["mu"][1]:.1f}, {case["mu"][2]:.1f}) m.
                Its third scale is $s_3$ = {ray_setup()["s3"]} m, and $\varphi$ turns it about the vertical axis.
                Left, top view: the camera (triangle), the ray (blue), the particle at 1, 2 and 3 standard deviations (orange).
                The dashed ellipse has the radius $\sqrt{{g}}$; the ray touches it at the black dot, the peak.
                Right: the response along the ray (black), point by point. The dashed gray curve is the response before your last drag.
                Blue dashed: $t_{{hit}} = {_hit["t_hit"]:.3f}$ m. Pink dashed: $\rho = {_hit["response"]:.4f}$.
                Purple dotted: the cut {tracer_constants()["min_response"]} below which the tracer drops a hit.
                """
            ),
        ],
        gap=0.6,
    )
    return (case,)


@app.cell(hide_code=True)
def _(case, mo):
    _hit = case["hit"]
    _c = tracer_constants()
    _kept = _hit["response"] > _c["min_response"] and _hit["alpha"] > _c["min_alpha"]
    mo.md(rf"""
    **Analogy.** A torch beam passes a cloud of fog. It meets the thickest fog where it passes closest to the core.
    The fog's own shape sets what "close" means.

    **Do.** Predict first, then drag to check:

    1. Turn the ray with $\theta$ until it passes the centre. What are $g$ and $\rho$ there?
    2. Make the scale $s_1$ larger. Does the peak response rise or fall?
    3. Change the degree $n$ from 2 to 4. Where does the curve get flatter, and where steeper?

    **Observe.** Now $g = {_hit["g"]:.4f}$, so $\rho = {_hit["response"]:.5f}$ and $\alpha = {_hit["alpha"]:.5f}$.
    The point-by-point search finds the peak {case["grid_max"]:.5f} at $t$ = {case["grid_argmax"]:.3f} m.
    The closed form says $t_{{hit}}$ = {_hit["t_hit"]:.3f} m.
    The tracer {"keeps" if _kept else "drops"} this hit: it keeps a hit with $\rho$ above {_c["min_response"]} and $\alpha$ above 1/{round(1 / _c["min_alpha"])}.
    Every kernel degree gives $\rho = e^{{-4.5}}$ = {math.exp(-4.5):.4f} at three standard deviations, close to that cut.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_response = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_response])
    return (check_response,)


@app.cell(hide_code=True)
def _(check_response, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_response.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Order and early stop along one ray

    A ray meets many particles. Section 1 gives each hit an $\alpha$ and a hit distance.
    Light from a hit reaches the camera only through the hits in front of it (T4).
    So the tracer sorts the hits of each ray by hit distance. Then it blends them front to back, as in notebook 30.
    Behind an opaque wall, $T$ is near 0, so more hits add almost nothing to the pixel.
    So 3DGRT stops the ray when the light still passing, $T$, is no longer above a threshold $T_{min}$:

    $$C = \sum_{i \le k} \alpha_i\,c_i\,T_i,\qquad T_i = \prod_{j<i} (1 - \alpha_j),\qquad
      k = \text{last } i \text{ with } T_i > T_{min}.$$

    The loop is in
    [`referenceOptix.cu`](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgrt_tracer/src/kernels/cuda/referenceOptix.cu#L128-L170).
    Each trace call collects the closest hits in a small sorted buffer
    ([lines 222 to 247](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgrt_tracer/src/kernels/cuda/referenceOptix.cu#L222-L247)).
    Below, the ray passes through the centres of three particles, so $\alpha = \min(0.99, o)$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, WEIGHT, mo):
    _s = particle_setup()
    _c = tracer_constants()
    order_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"o_A &= \note{oa}{\tangle{oa}},\quad o_B = \note{ob}{\tangle{ob}},\quad o_C = \note{oc}{\tangle{oc}} \\[4pt]"
                rf"t_B &= {_s['t_b']:.1f}\ \text{{m}},\quad t_C = {_s['t_c']:.1f}\ \text{{m}} \\[4pt]"
                r"t_A &= \note{ta}{\tangle{ta}}\ \text{m},\quad T_{min} = \note{tm}{\tangle{tmin}}"
                r"\end{aligned}"
            ),
            parameters={
                "oa": {"value": 0.95, "min_value": 0.0, "max_value": _c["max_alpha"], "step": 0.01, "digits": 2, "color": WEIGHT},
                "ob": {"value": 0.9, "min_value": 0.0, "max_value": _c["max_alpha"], "step": 0.01, "digits": 2, "color": WEIGHT},
                "oc": {"value": 0.9, "min_value": 0.0, "max_value": _c["max_alpha"], "step": 0.01, "digits": 2, "color": WEIGHT},
                "ta": {"value": 1.0, "min_value": 0.5, "max_value": 3.5, "step": 0.05, "digits": 2, "color": STATE},
                "tmin": {"value": _c["min_transmittance_3dgrt"], "min_value": 0.0001, "max_value": 0.02, "step": 0.0001,
                         "digits": 4, "color": MODEL},
            },
            notes={
                "oa": "density of A",
                "ob": "density of B",
                "oc": "density of C",
                "ta": "hit distance of A",
                "tm": "stop threshold of the ray",
            },
            theme="light",
        )
    )
    return (order_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, order_widget):
    _v, _v0 = order_widget.values, order_widget.committed_values
    trace = section2_case(_v["ta"], _v["oa"], _v["ob"], _v["oc"], _v["tmin"])
    _prev = section2_case(_v0["ta"], _v0["oa"], _v0["ob"], _v0["oc"], _v0["tmin"])
    _floor = 1e-6

    def _path(out):
        rows, T = [{"t": 0.0, "T": 1.0}], 1.0
        for i, after in zip(out["used"], out["after"]):
            rows.append({"t": float(out["dist"][i]), "T": max(_floor, float(after))})
            T = after
        rows.append({"t": 4.0, "T": max(_floor, float(T))})
        return rows

    _done = [{"t": float(trace["dist"][i]), "T": max(_floor, float(a)), "fill": css_rgb(trace["colors"][i]),
              "name": trace["names"][i]} for i, a in zip(trace["used"], trace["after"])]
    _skipped = [{"t": float(trace["dist"][i]), "T": max(_floor, float(trace["T"])), "stroke": css_rgb(trace["colors"][i]),
                 "name": trace["names"][i]} for i in trace["order"] if i not in trace["used"]]
    stop_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 4], label: "hit distance t [m]" },
            y: { type: "log", domain: [1e-6, 1], grid: true, label: "light still passing T",
                 ticks: [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1], tickFormat: "~e" },
            marks: [
                Plot.ruleY([tmin], { stroke: "#6f5cbd", strokeDasharray: "5,3", strokeWidth: 1.5 }),
                Plot.line(prev, { x: "t", y: "T", stroke: "#888888", strokeDasharray: "4,4", curve: "step-after" }),
                Plot.line(path, { x: "t", y: "T", stroke: "#222222", strokeWidth: 2, curve: "step-after" }),
                Plot.dot(done, { x: "t", y: "T", r: 7, fill: "fill" }),
                Plot.dot(skipped, { x: "t", y: "T", r: 7, stroke: "stroke", strokeWidth: 2.5, fill: "white" }),
                Plot.text(done, { x: "t", y: "T", text: "name", dx: 13, dy: -9 }),
                Plot.text(skipped, { x: "t", y: "T", text: "name", dx: 13, dy: -9 }),
            ],
        })
        """,
        variables={"path": _path(trace), "prev": _path(_prev), "done": _done, "skipped": _skipped,
                   "tmin": float(_v["tmin"])},
        width=480,
        height=320,
    )

    def _swatch(c):
        return (f'<span style="display:inline-block;width:2.4em;height:1.3em;background:{css_rgb(c)};'
                'border:1px solid #888888;vertical-align:middle"></span>')

    mo.vstack(
        [
            order_widget,
            mo.hstack(
                [
                    stop_plot,
                    mo.md(
                        rf"""
                        Order along the ray: {", ".join(trace["names"][i] for i in trace["order"])}.
                        Processed: {", ".join(trace["names"][i] for i in trace["used"])}.
                        Alphas: {", ".join(f"{n} {a:.2f}" for n, a in zip(trace["names"], trace["alphas"]))}.

                        Pixel colour {_swatch(trace["color"])}. Before your last drag: {_swatch(_prev["color"])}

                        $T = {tex_sci(trace["T"])}$ at the stop, so the ray opacity is $1 - T = {1.0 - trace["T"]:.5f}$.

                        Filled dots: processed hits, in their colour. Open dots: hits behind the stop.
                        Purple dashed: $T_{{min}}$. The black steps show $T$ after each processed hit, on a log scale.
                        """
                    ),
                ],
                justify="start",
                gap=1,
                widths=[1, 1],
            ),
        ],
        gap=0.6,
    )
    return (trace,)


@app.cell(hide_code=True)
def _(mo, trace):
    _c = tracer_constants()
    mo.md(rf"""
    **Analogy.** A stack of slides held up to a lamp. Once almost no light gets through, one more slide changes nothing you can see.

    **Do.** Predict first, then drag to check:

    1. Raise $o_B$ to 0.99. Does the ray still reach C?
    2. Drag $t_A$ behind B, to 2.5 m. Which colour leads the pixel now?
    3. Raise $T_{{min}}$ step by step. When does the ray stop after the first hit?

    **Observe.** The ray processed {len(trace["used"])} of {len(trace["order"])} hits.
    Their weights sum to {trace["weights"].sum():.5f} $= 1 - T$, as in notebook 30.
    The tracer processes a hit when $T$ before it is above $T_{{min}}$. So the last processed hit may push $T$ below the line.
    A rasterizer sorts the particles once, by tile and centre depth (Kerbl et al. 2023, Sec. 6). The tracer sorts the hits of each ray.
    3DGRT stops at $T_{{min}}$ = {_c["min_transmittance_3dgrt"]} (`3dgrt.yaml`, line 12).
    3DGUT stops at {_c["min_transmittance_3dgut"]} (`3dgut.yaml`, line 10).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_order = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_order])
    return (check_order,)


@app.cell(hide_code=True)
def _(check_order, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_order.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the closest approach is a cross product": mo.md(r"""
            Why change the frame? In world coordinates the particle is an ellipsoid, and "close" depends on the direction.
            T2 turns the squared Mahalanobis distance into a plain squared length:
            the ray point $o + t\,d$ goes to $o' + t\,\lVert S^{-1} R^\top d \rVert\, d'$.
            So in the canonical frame the ray is a line through $o'$ with the unit direction $d'$.
            Why a cross product? T3 gives its closest point to the origin at the parameter $\tau = -d' \cdot o'$.
            The squared distance there is $g = \lVert o' \rVert^2 - (d' \cdot o')^2 = \lVert d' \times o' \rVert^2$.
            The kernel falls with the distance, so its peak along the ray sits at that point.
            `test_cross_product_gives_the_minimum_mahalanobis_distance` checks $g$ against the minimum of a quadratic.
            `test_peak_response_matches_a_grid_search` checks the peak point by point.
            """),
            "Derivation: the hit distance in world units": mo.md(r"""
            Why scale back? The parameter $\tau$ counts lengths in the canonical frame, not in metres.
            The step from $o'$ to the closest point is $\tau\,d'$. Undo the whitening: multiply by $S$, then by $R$.
            $R$ keeps lengths, so the world length of that step is $\lVert S\,d'\,\tau \rVert$.
            For a unit ray direction $d$, that length is the ray parameter of the peak.
            3DGRT writes the same line in `processHit` (line 371), and 3DGUT in `canonicalRayDistance`.
            `test_hit_distance_is_the_argmax` checks it point by point.
            """),
            "Derivation: how many hits a ray needs": mo.md(r"""
            Why count? The stop rule decides the cost of a ray. Before hit $k$ the light still passing is
            $T_k = \prod_{j<k} (1 - \alpha_j)$ (T4). The ray processes hit $k$ when $T_k > T_{min}$.
            With equal alphas, $T_k = (1 - \alpha)^{k-1}$. So the ray processes
            $\lceil \ln T_{min} / \ln(1 - \alpha) \rceil$ hits, unless it runs out of hits first.
            A whole-number ratio is a tie, and rounding decides it.
            For $\alpha = 0.95$ and $T_{min} = 0.001$ that is 3 hits.
            The weights of the processed hits telescope to $1 - T$, as in notebook 30.
            `test_early_stop_matches_the_closed_count` and `test_processed_weights_sum_to_one_minus_transmittance` check both.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _p = tracer_constants(), plugin_settings()
    mo.md(rf"""
    ## 3. In real2sim2real

    The plugin `recon.3dgrut` trains the splat of a scene with 3DGUT, the rasterizer of the 3DGRUT repository.
    It runs the upstream app config `{_p["app"]}` for {_p["steps"]:,} steps.
    3DGUT projects each particle with sigma points (notebook 32), only to find the image tiles it covers.
    The value of each pixel then comes from the ray response of section 1.
    The renderer calls `densityHit` for the pixel ray and each particle of its tile
    ([`gutKBufferRenderer.cuh`, lines 263 to 279](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgut_tracer/include/3dgut/kernels/cuda/renderers/gutKBufferRenderer.cuh#L263-L279)).
    That call runs the canonical ray, the peak response, $\alpha$ and the hit distance
    ([`gaussianParticles.slang`, lines 96 to 222](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgut_tracer/include/3dgut/kernels/slang/models/gaussianParticles.slang#L96-L222)).

    | Setting | 3DGUT, used by `recon.3dgrut` | 3DGRT tracer |
    |:---|:---|:---|
    | Kernel degree $n$ | {_c["degree_3dgut"]} ([`3dgut.yaml`, line 8](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/render/3dgut.yaml#L8)) | {_c["degree_3dgrt"]} ([`3dgrt.yaml`, line 5](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/render/3dgrt.yaml#L5)) |
    | Largest $\alpha$ | {_c["max_alpha"]} (inherited) | {_c["max_alpha"]} ([`3dgrt.yaml`, line 9](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/render/3dgrt.yaml#L9)) |
    | Smallest response of a hit | {_c["min_response"]} ([`3dgut.yaml`, line 9](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/render/3dgut.yaml#L9)) | {_c["min_response"]} ([`3dgrt.yaml`, line 7](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/render/3dgrt.yaml#L7)) |
    | Stop threshold $T_{{min}}$ | {_c["min_transmittance_3dgut"]} ([`3dgut.yaml`, line 10](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/render/3dgut.yaml#L10)) | {_c["min_transmittance_3dgrt"]} ([`3dgrt.yaml`, line 12](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/render/3dgrt.yaml#L12)) |
    | Order of the hits | particle centres by depth, no buffer per ray ([`3dgut.yaml`, lines 25 to 26](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/render/3dgut.yaml#L25-L26)) | hit distance per ray, {_c["hits_per_trace"]} hits per trace call |

    The app config chain is `colmap_3dgut_sparse_mcmc`, then `colmap_3dgut_mcmc` (line 8 sets `/render: 3dgut`),
    then `3dgut.yaml`, which starts from `3dgrt.yaml` (line 3).
    So the 3DGUT splat of `recon.3dgrut` blends its hits in the order of the particle centres, like notebook 30.
    It evaluates each hit with the ray formulas of section 1.
    Source of the config chain: [`configs/apps/colmap_3dgut_mcmc.yaml`](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/apps/colmap_3dgut_mcmc.yaml#L4-L9).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _q = teach_back_case()
    _c = tracer_constants()
    _near, _far = _q[_q["misses"][0]], _q[_q["misses"][1]]
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A round particle has the scale {_q["s"]} m and the density {_q["density"]}, kernel degree 2.
            One camera ray passes its centre at {_q["misses"][0]} m, another at {_q["misses"][1]} m.
            What $\alpha$ does each hit get, and does the tracer keep it? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            In the particle frame the misses are {_q["misses"][0] / _q["s"]:.1f} and {_q["misses"][1] / _q["s"]:.1f} (T2).
            So $g$ = {_near["g"]:.2f} and {_far["g"]:.2f}.
            The responses are $e^{{-g/2}}$ = {_near["response"]:.4f} and {_far["response"]:.4f}.
            The first hit gets $\alpha$ = {_near["alpha"]:.4f}; the tracer keeps it.
            The second response lies below {_c["min_response"]}, so the tracer drops that hit.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read Moenne-Loccoz et al., 3D Gaussian Ray Tracing, SIGGRAPH Asia 2024, on the particle response.
            For the order of the hits, reread section 2 and notebook 30, section 2.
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
