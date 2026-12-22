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
def ut_defaults():
    """UT parameters of 3DGUT: alpha 1, beta 2, kappa 0 (3DGRUT-ArtiFixer at 6e913637, configs/render/3dgut.yaml
    lines 19-21) and the dimension D = 3 (threedgut_tracer/setup_3dgut.py line 43)."""
    return {"alpha": 1.0, "beta": 2.0, "kappa": 0.0, "D": 3}


@app.function
def ut_weights(alpha, beta, kappa, D=3):
    """Scaled unscented transform weights, as in 3DGUT (gutProjector.cuh lines 150-163 and 201).

    lambda = alpha^2 (D + kappa) - D, delta = sqrt(D + lambda) (setup_3dgut.py line 47),
    mean weights w0 = lambda / (D + lambda), wi = 1 / (2 (D + lambda)); spread weight of the centre w0 + (1 - alpha^2 + beta).
    Needs D + lambda > 0.
    """
    lam = alpha * alpha * (D + kappa) - D
    w0 = lam / (D + lam)
    return {"lam": lam, "delta": math.sqrt(D + lam), "w0_mean": w0, "w0_cov": w0 + (1.0 - alpha * alpha + beta),
            "wi": 1.0 / (2.0 * (D + lam))}


@app.function
def sigma_points(mu, R, S, alpha, kappa):
    """The 2 D + 1 sigma points mu, mu + delta s_i r_i, mu - delta s_i r_i, with r_i column i of R.

    Same order as 3DGUT unscentedParticleProjection (gutProjector.cuh lines 150-185).
    """
    mu = np.asarray(mu, dtype=float)
    columns = np.asarray(R, dtype=float) * np.asarray(S, dtype=float)[None, :]
    delta = ut_weights(alpha, 0.0, kappa, mu.size)["delta"]
    return np.vstack([mu, mu + delta * columns.T, mu - delta * columns.T])


@app.function
def unscented_transform(g, mu, R, S, alpha, beta, kappa):
    """Push the sigma points through g. Returns (image mean, image covariance, images of the points, mean weights)."""
    w = ut_weights(alpha, beta, kappa, np.asarray(mu).size)
    points = sigma_points(mu, R, S, alpha, kappa)
    images = np.asarray(g(points), dtype=float)
    wm = np.full(len(points), w["wi"])
    wm[0] = w["w0_mean"]
    wc = wm.copy()
    wc[0] = w["w0_cov"]
    mean = wm @ images
    d = images - mean
    return mean, (wc[:, None] * d).T @ d, images, wm


@app.function
def fisheye(points, f, k1):
    """OpenCV fisheye lens with one coefficient: theta = atan2(rho, z), r = f theta (1 + k1 theta^2), (u, v) = r (x, y) / rho.

    3DGUT projectPoint for OpenCVFisheyeProjectionParameters (cameraProjections.cuh lines 112-127), principal point at 0.
    """
    p = np.atleast_2d(np.asarray(points, dtype=float))
    rho = np.maximum(np.hypot(p[:, 0], p[:, 1]), np.finfo(float).eps)
    theta = np.arctan2(rho, p[:, 2])
    return p[:, :2] * (f * theta * (1.0 + k1 * theta * theta) / rho)[:, None]


@app.function
def central_difference_jacobian(g, p, h=1e-6):
    """Jacobian of g (rows: outputs) at p by central differences."""
    p = np.asarray(p, dtype=float)
    cols = []
    for i in range(p.size):
        e = np.zeros_like(p)
        e[i] = h
        cols.append((g(p + e)[0] - g(p - e)[0]) / (2.0 * h))
    return np.stack(cols, axis=1)


@app.function
def ewa_image(g, mu, cov):
    """EWA: the image of the centre and J Sigma J^T, with J from central differences of the exact lens model."""
    J = central_difference_jacobian(g, mu)
    return np.asarray(g(mu), dtype=float)[0], J @ np.asarray(cov, dtype=float) @ J.T


@app.function
def cubature_image(g, mu, R, S, n=12):
    """Image mean and covariance of N(mu, R S^2 R^T) by a Gauss-Hermite rule with n nodes per axis (n^3 points)."""
    t, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    grid = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)
    weight = np.einsum("i,j,k->ijk", w, w, w).ravel()
    points = np.asarray(mu, dtype=float) + (grid * np.asarray(S, dtype=float)) @ np.asarray(R, dtype=float).T
    images = np.asarray(g(points), dtype=float)
    mean = weight @ images
    d = images - mean
    return mean, (weight[:, None] * d).T @ d


@app.function
def sample_images(g, mu, R, S, n, seed):
    """Images of n samples of N(mu, R S^2 R^T). Seeded."""
    w = np.random.default_rng(seed).standard_normal((n, 3))
    return np.asarray(g(np.asarray(mu, dtype=float) + (w * np.asarray(S, dtype=float)) @ np.asarray(R, dtype=float).T))


@app.function
def ellipse_points(center, cov, d, k=97):
    """k points of the 2D ellipse at Mahalanobis distance d around center."""
    vals, vecs = np.linalg.eigh(np.asarray(cov, dtype=float))
    t = np.linspace(0.0, 2.0 * math.pi, k)
    circle = np.stack([np.cos(t), np.sin(t)])
    return (np.asarray(center, dtype=float)[:, None] + d * vecs @ (np.sqrt(np.clip(vals, 0.0, None))[:, None] * circle)).T


@app.function
def rotation_y(phi_deg):
    """Rotation by phi degrees about the y axis: it turns the x-z plane, the plane of the top view."""
    c, s = math.cos(math.radians(phi_deg)), math.sin(math.radians(phi_deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@app.function
def demo_gaussian():
    """The Gaussian of section 1 (ours): centre, rotation about y, scales in metres."""
    return {"mu": np.array([0.0, 0.0, 2.0]), "R": rotation_y(30.0), "S": np.array([0.4, 0.2, 0.15])}


@app.function
def moment_errors(alpha, kappa):
    """Largest error of the weighted mean and covariance of the sigma points of demo_gaussian() (T3)."""
    g = demo_gaussian()
    w = ut_weights(alpha, 0.0, kappa)
    points = sigma_points(g["mu"], g["R"], g["S"], alpha, kappa)
    wm = np.full(len(points), w["wi"])
    wm[0] = w["w0_mean"]
    mean = wm @ points
    d = points - mean
    cov = (wm[:, None] * d).T @ d
    target = g["R"] @ np.diag(g["S"] ** 2) @ g["R"].T
    return float(np.abs(mean - g["mu"]).max()), float(np.abs(cov - target).max())


@app.function
def lens_setup():
    """The fisheye camera of section 2 (ours): focal length in px, distance of the Gaussian, samples, seed, nodes."""
    return {"f": 300.0, "distance": 1.0, "samples": 1500, "seed": 7, "nodes": 12}


@app.function
def lens_case(theta_deg, s, k1, alpha, beta, kappa):
    """A round Gaussian of size s at the angle theta from the optical axis: reference, EWA and UT image moments."""
    setup = lens_setup()
    t = math.radians(theta_deg)
    mu = setup["distance"] * np.array([math.sin(t), 0.0, math.cos(t)])
    R, S = np.eye(3), np.full(3, s)

    def g(p):
        return fisheye(p, setup["f"], k1)

    ref = cubature_image(g, mu, R, S, setup["nodes"])
    ewa = ewa_image(g, mu, s * s * np.eye(3))
    ut_mean, ut_cov, images, _ = unscented_transform(g, mu, R, S, alpha, beta, kappa)

    def spread_error(cov):
        return float(np.linalg.norm(cov - ref[1]) / np.linalg.norm(ref[1]))

    return {"ref": ref, "ewa": ewa, "ut": (ut_mean, ut_cov), "images": images,
            "cloud": sample_images(g, mu, R, S, setup["samples"], setup["seed"]),
            "centre_err": {"ewa": float(np.linalg.norm(ewa[0] - ref[0])), "ut": float(np.linalg.norm(ut_mean - ref[0]))},
            "spread_err": {"ewa": spread_error(ewa[1]), "ut": spread_error(ut_cov)}}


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
def plugin_settings():
    """Settings of the plugin recon.3dgrut of real2sim2real: the upstream app config and its training steps."""
    return {"app": "apps/colmap_3dgut_sparse_mcmc", "steps": 10_000}


@app.function
def projector_constants():
    """Constants of the 3DGUT projector at 6e913637 (threedgut_tracer/include/3dgut/threedgut.cuh lines 49-50,
    gutProjector.cuh line 108, configs/render/3dgut.yaml line 18)."""
    return {"min_sensor_z": 0.2, "dilation": 0.3, "max_extent": 3.33, "shutter_iterations": 5}


@app.function
def teach_back_case():
    """The teach-back question (ours): alpha 0.5 against the default 1 for a large Gaussian far off-axis."""
    d = ut_defaults()
    theta, s, k1 = 80.0, 0.3, 0.0
    half = lens_case(theta, s, k1, 0.5, d["beta"], d["kappa"])
    one = lens_case(theta, s, k1, d["alpha"], d["beta"], d["kappa"])
    return {"theta": theta, "s": s, "w": ut_weights(0.5, d["beta"], d["kappa"]), "half": half, "one": one}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    d = ut_defaults()
    w = ut_weights(d["alpha"], d["beta"], d["kappa"])
    c = projector_constants()
    return [
        ("Which sigma points does 3DGUT use for a 3D Gaussian?",
         "Seven: the centre μ and μ ± δ s_i r_i for the three axes, with δ = sqrt(α² (D + κ)) and r_i column i of R."),
        ("Write the weights of the scaled unscented transform.",
         "λ = α² (D + κ) − D. Mean: w₀ = λ / (D + λ), w_i = 1 / (2 (D + λ)). "
         "Spread: the centre gets w₀ + (1 − α² + β)."),
        ("What are λ, δ and the centre weights with the 3DGUT defaults α = 1, β = 2, κ = 0?",
         f"λ = {w['lam']:g}, δ = sqrt(3) = {w['delta']:.3f}, mean weight {w['w0_mean']:g}, spread weight {w['w0_cov']:g}, "
         f"each other point {w['wi']:.4f}."),
        ("Why is the unscented transform exact for a linear map?",
         "The points have the exact mean and covariance, and a linear map carries both exactly. "
         "The centre image is then the mean, so β drops out."),
        ("Why does the UT centre beat the EWA centre for a large Gaussian?",
         "The UT centre is right to second order: it contains ½ tr(H Σ). EWA takes g(μ) and misses that term."),
        ("Write the OpenCV fisheye model with one coefficient.",
         "θ = atan2(ρ, z), r = f θ (1 + k₁ θ²), and the pixel is r (x, y) / ρ from the principal point."),
        ("What does 3DGUT use the projected covariance for?",
         f"For the tile bounds of a particle: at most {c['max_extent']} standard deviations. "
         "The pixel value comes from the ray response of notebook 31."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Gaussian: mean and covariance", "A Gaussian is fixed by its mean and its covariance."),
        ("T2", "Linear maps carry moments exactly",
         r"For $y = A x + b$ and any random $x$ with mean $\mu$ and covariance $\Sigma$, "
         r"$y$ has the mean $A\mu + b$ and the covariance $A \Sigma A^\top$."),
        ("T3", "Moments of weighted points",
         r"Points $x_j$ with weights $w_j$ that sum to 1 have the weighted mean $m = \sum_j w_j x_j$ "
         r"and the weighted covariance $\sum_j w_j (x_j - m)(x_j - m)^\top$."),
        ("T4", "Fisheye radius grows with angle",
         r"An OpenCV fisheye lens shows a ray at the angle $\theta$ from the optical axis "
         r"at the image radius $f\,\theta\,(1 + k_1 \theta^2 + k_2 \theta^4 + k_3 \theta^6 + k_4 \theta^8)$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Seven sigma points and weights", ["T1", "T3"]),
        ("E", "Exact for any linear map", ["P", "T2"]),
        ("J", "EWA: tangent of the lens", ["T2", "T4"]),
        ("U", "UT: points through the lens", ["E", "T4"]),
        ("G", "UT against EWA off-axis", ["J", "U"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "x has the mean 1 and the variance 4. What are the mean and the variance of y = 3x + 2?",
         "5 and 36", ["5 and 12", "3 and 36", "5 and 38"],
         "The mean maps along: 3 · 1 + 2 = 5. The variance picks up the factor twice: 3² · 4 = 36 (T2). "
         "The answer 12 multiplies the variance by 3 only once. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "What does the EWA ellipse of notebook 30 take from the camera model?",
         "Its Jacobian at the centre", ["Its values at many points", "Its inverse at the centre",
                                        "Nothing but the depth"],
         "EWA replaces the projection by its tangent at the centre, so it needs the Jacobian there. "
         "If this was new, read [Gaussian splatting](30_gaussian_splatting.py), section 1."),
        ("footing", "The points 0, 2 and 4 have the weights 0.25, 0.5 and 0.25. What is their weighted mean?",
         "2", ["6", "3", "1.5"],
         "0.25 · 0 + 0.5 · 2 + 0.25 · 4 = 2 (T3). The answer 6 adds the points and forgets the weights. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        (1, "With the 3DGUT defaults α = 1, β = 2, κ = 0, which mean weight does the centre point get?",
         "0", ["1/7", "1/3", "2"],
         "λ = α² (D + κ) − D = 0, so w₀ = λ / (D + λ) = 0. The 2 is its weight for the spread, not for the mean. "
         "1/7 is an equal split of seven points."),
        (1, "You lower α. What happens to the sigma points?",
         "They move closer to the centre", ["They move away from the centre", "They stay where they are",
                                            "They turn about the centre"],
         "δ = α sqrt(D + κ) shrinks with α. The weights change with it, so mean and covariance stay exact "
         "(first derivation)."),
        (2, "A large Gaussian sits far off-axis in a fisheye image. Whose centre lies closer to the true image centre?",
         "The UT centre", ["The EWA centre", "Both equally close", "Both exactly on it"],
         "The UT centre is right to second order. The EWA centre misses the term ½ tr(H Σ) (third derivation)."),
        (2, "The 3D Gaussian shrinks to half its size. By about what factor does the EWA centre error shrink?",
         "4", ["2", "16", "1"],
         "The missed term ½ tr(H Σ) grows with s². Half the size gives a quarter of the error. "
         "The UT centre error falls faster, like s⁴."),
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
def random_gaussian(rng):
    """A random 3D Gaussian: centre, rotation from a QR step, scales from 0.1 to 1."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    return rng.standard_normal(3), q * np.sign(np.diag(r)), rng.uniform(0.1, 1.0, 3)


@app.function
def test_sigma_points_keep_mean_and_covariance():
    rng = np.random.default_rng(1)
    for _ in range(20):
        mu, R, S = random_gaussian(rng)
        alpha, kappa = float(rng.uniform(0.1, 2.0)), float(rng.uniform(-2.5, 4.0))
        w = ut_weights(alpha, 0.0, kappa)
        points = sigma_points(mu, R, S, alpha, kappa)
        wm = np.full(7, w["wi"])
        wm[0] = w["w0_mean"]
        mean = wm @ points
        cov = (wm[:, None] * (points - mean)).T @ (points - mean)
        assert np.allclose(mean, mu, atol=1e-9)
        assert np.allclose(cov, R @ np.diag(S**2) @ R.T, atol=1e-9)


@app.function
def test_mean_weights_sum_to_one():
    rng = np.random.default_rng(2)
    for _ in range(20):
        alpha, beta, kappa = float(rng.uniform(0.1, 2.0)), float(rng.uniform(0.0, 4.0)), float(rng.uniform(-2.5, 4.0))
        w = ut_weights(alpha, beta, kappa)
        assert abs(w["w0_mean"] + 6.0 * w["wi"] - 1.0) < 1e-9
        assert abs(w["w0_cov"] + 6.0 * w["wi"] - (2.0 - alpha * alpha + beta)) < 1e-9


@app.function
def test_weights_match_the_3dgut_defaults():
    # setup_3dgut.py line 47: ut_delta = sqrt(alpha^2 (3 + kappa)); gutProjector.cuh lines 150, 163 and 201.
    d = ut_defaults()
    w = ut_weights(d["alpha"], d["beta"], d["kappa"])
    assert w["lam"] == 0.0 and w["w0_mean"] == 0.0 and w["w0_cov"] == 2.0
    assert abs(w["wi"] - 1.0 / 6.0) < 1e-15 and abs(w["delta"] - math.sqrt(3.0)) < 1e-15


@app.function
def test_ut_is_exact_for_a_linear_map():
    rng = np.random.default_rng(3)
    for _ in range(10):
        mu, R, S = random_gaussian(rng)
        A, b = rng.standard_normal((2, 3)), rng.standard_normal(2)
        alpha, beta, kappa = float(rng.uniform(0.2, 2.0)), float(rng.uniform(0.0, 4.0)), float(rng.uniform(-2.0, 3.0))
        mean, cov, _, _ = unscented_transform(lambda p: p @ A.T + b, mu, R, S, alpha, beta, kappa)
        assert np.allclose(mean, A @ mu + b, atol=1e-9)
        assert np.allclose(cov, A @ R @ np.diag(S**2) @ R.T @ A.T, atol=1e-9)


@app.function
def test_cubature_matches_monte_carlo():
    # 400,000 samples: the relative standard error of a variance is sqrt(2 / n) = 0.22 %, a 2 % tolerance is 9 of them;
    # the mean gets 6 standard errors. A correct claim fails with a probability below 1e-8.
    f, n = lens_setup()["f"], 400_000
    for theta, s, k1 in [(80.0, 0.3, 0.0), (30.0, 0.3, 0.33)]:
        t = math.radians(theta)
        mu, R, S = np.array([math.sin(t), 0.0, math.cos(t)]), np.eye(3), np.full(3, s)
        def g(p):
            return fisheye(p, f, k1)
        ref_mean, ref_cov = cubature_image(g, mu, R, S, 12)
        y = sample_images(g, mu, R, S, n, seed=11)
        assert np.all(np.abs(np.var(y, axis=0, ddof=1) / np.diag(ref_cov) - 1.0) < 0.02)
        assert np.all(np.abs(y.mean(axis=0) - ref_mean) < 6.0 * np.sqrt(np.diag(ref_cov) / n))


@app.function
def test_ut_centre_beats_ewa_for_a_curved_case():
    # Far off-axis and large: against 400,000 samples (standard error of the mean below 0.2 px per axis, so 6 of them
    # stay below 1.2 px). The UT centre must lie within a quarter of the EWA centre error; p of a false failure < 1e-9.
    f, n = lens_setup()["f"], 400_000
    t = math.radians(80.0)
    mu, R, S = np.array([math.sin(t), 0.0, math.cos(t)]), np.eye(3), np.full(3, 0.3)
    def g(p):
        return fisheye(p, f, 0.0)
    truth = sample_images(g, mu, R, S, n, seed=12).mean(axis=0)
    d = ut_defaults()
    ut_mean = unscented_transform(g, mu, R, S, d["alpha"], d["beta"], d["kappa"])[0]
    ewa_mean = ewa_image(g, mu, 0.09 * np.eye(3))[0]
    assert np.linalg.norm(ut_mean - truth) < 0.25 * np.linalg.norm(ewa_mean - truth)


@app.function
def test_centre_errors_are_second_and_fourth_order():
    # Half the size: the EWA centre error falls by about 4 (order s^2), the UT error by more than 10 (order s^4).
    d = ut_defaults()
    big = lens_case(80.0, 0.12, 0.0, d["alpha"], d["beta"], d["kappa"])["centre_err"]
    small = lens_case(80.0, 0.06, 0.0, d["alpha"], d["beta"], d["kappa"])["centre_err"]
    assert 3.6 < big["ewa"] / small["ewa"] < 4.4
    assert big["ut"] / small["ut"] > 10.0


@app.function
def test_all_three_agree_for_a_small_gaussian():
    d = ut_defaults()
    case = lens_case(60.0, 0.005, 0.2, d["alpha"], d["beta"], d["kappa"])
    assert case["spread_err"]["ewa"] < 1e-3 and case["spread_err"]["ut"] < 1e-3
    assert case["centre_err"]["ewa"] < 0.01 and case["centre_err"]["ut"] < 0.01


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(): 5 and 36, the weighted mean 2, the centre weight 0, the factor 4.
    mean, cov, _, _ = unscented_transform(lambda p: 3.0 * p[:, :1] + 2.0, np.array([1.0, 0.0, 0.0]), np.eye(3),
                                          np.array([2.0, 1.0, 1.0]), 1.0, 2.0, 0.0)
    assert abs(mean[0] - 5.0) < 1e-12 and abs(cov[0, 0] - 36.0) < 1e-12
    assert abs(np.dot([0.25, 0.5, 0.25], [0.0, 2.0, 4.0]) - 2.0) < 1e-15
    assert ut_weights(1.0, 2.0, 0.0)["w0_mean"] == 0.0
    big = lens_case(80.0, 0.12, 0.0, 1.0, 2.0, 0.0)["centre_err"]
    small = lens_case(80.0, 0.06, 0.0, 1.0, 2.0, 0.0)["centre_err"]
    assert round(big["ewa"] / small["ewa"]) == 4 and small["ut"] < small["ewa"]
    q = teach_back_case()
    ewa = q["one"]["spread_err"]["ewa"]
    assert abs(q["half"]["spread_err"]["ut"] - ewa) < abs(q["one"]["spread_err"]["ut"] - ewa)
    assert sigma_points(np.zeros(3), np.eye(3), np.ones(3), 0.5, 0.0)[1, 0] < sigma_points(
        np.zeros(3), np.eye(3), np.ones(3), 1.0, 0.0)[1, 0]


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The unscented transform of 3DGUT for a distorted camera

    Many robot cameras have wide-angle or fisheye lenses.
    EWA (notebook 30) needs the Jacobian of the lens model at the centre of each Gaussian.
    For a fisheye with a distortion polynomial and a rolling shutter, that Jacobian is long to derive.
    3DGUT (Wu et al., CVPR 2025) pushes 7 sigma points through the exact lens model instead.
    This notebook builds the 7 points and compares the result with EWA and with the true image of the Gaussian.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The real2sim2real chain | [`real2sim2real/README.md`](../../real2sim2real/README.md) |
    | Scene folders for 3DGRUT and ArtiFixer | [`real2sim2real/plugins/artifixer_scene.py`](../../real2sim2real/plugins/artifixer_scene.py) |
    | Projection with a Jacobian (EWA) | [Gaussian splatting](30_gaussian_splatting.py) |
    | The pixel value from a ray | [3DGRT ray tracing](31_3dgrt_ray_tracing.py) |

    Notation: $D = 3$ is the dimension. A Gaussian has the centre $\mu$, the rotation $R$ with columns $r_i$,
    and the scales $s_i$. Its covariance is $\Sigma = R S^2 R^\top$.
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
    ## 1. Seven points that carry a Gaussian

    We need the mean and the covariance of the image of a Gaussian, through a lens with no easy Jacobian.
    Its mean and covariance fix a Gaussian (T1). So a point set with the same weighted mean and covariance (T3)
    carries everything that fixes the Gaussian. Push each point through the exact lens, then read the moments of the images.
    The unscented transform (Julier and Uhlmann, Proc. IEEE 2004) picks $2D + 1 = 7$ points:

    $$x_0 = \mu,\qquad x_{\pm i} = \mu \pm \delta\, s_i\, r_i,\qquad
      \lambda = \alpha^2 (D + \kappa) - D,\qquad \delta = \sqrt{D + \lambda}.$$

    $$w_0 = \frac{\lambda}{D + \lambda},\qquad w_{\pm i} = \frac{1}{2 (D + \lambda)},\qquad
      w_0^{(c)} = w_0 + (1 - \alpha^2 + \beta).$$

    The weights $w$ give the mean. For the covariance, the centre gets $w_0^{(c)}$ instead of $w_0$.
    This scaled form with $\alpha$, $\beta$ and $\kappa$ is the one of Wan and van der Merwe (2000).
    3DGUT runs it in
    [`unscentedParticleProjection`](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgut_tracer/include/3dgut/kernels/cuda/renderers/gutProjector.cuh#L118-L215).
    The plot shows a Gaussian from the top, with the points in the $x$-$z$ plane.
    The pair along $r_2$ points up and down, so the top view puts it on the centre.

    Drag the colored numbers sideways. Click a number to type a value. Section 2 uses the same three numbers.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    _d = ut_defaults()
    ut = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\alpha &= \note{al}{\tangle{alpha}},\quad \beta = \note{be}{\tangle{beta}},\quad"
                r" \kappa = \note{ka}{\tangle{kappa}} \\[4pt]"
                r"\lambda &= \alpha^2 (3 + \kappa) - 3,\quad \delta = \sqrt{3 + \lambda}"
                r"\end{aligned}"
            ),
            parameters={
                "alpha": {"value": _d["alpha"], "min_value": 0.1, "max_value": 2.0, "step": 0.05, "digits": 2,
                          "color": UNCERTAINTY},
                "beta": {"value": _d["beta"], "min_value": 0.0, "max_value": 4.0, "step": 0.1, "digits": 1,
                         "color": WEIGHT},
                "kappa": {"value": _d["kappa"], "min_value": -2.0, "max_value": 4.0, "step": 0.1, "digits": 1,
                          "color": MODEL},
            },
            notes={"al": "spread of the points", "be": "extra spread weight of the centre", "ka": "extra spread"},
            theme="light",
        )
    )
    return (ut,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ut):
    _v, _v0 = ut.values, ut.committed_values
    weights = ut_weights(_v["alpha"], _v["beta"], _v["kappa"])
    _g = demo_gaussian()
    _pts = sigma_points(_g["mu"], _g["R"], _g["S"], _v["alpha"], _v["kappa"])
    _pts0 = sigma_points(_g["mu"], _g["R"], _g["S"], _v0["alpha"], _v0["kappa"])
    _cov_xz = (_g["R"] @ np.diag(_g["S"] ** 2) @ _g["R"].T)[np.ix_([0, 2], [0, 2])]
    _centre = _g["mu"][[0, 2]]

    def _xy(points):
        return [{"x": float(a), "y": float(b)} for a, b in points]

    points_plot = ObservablePlot(
        """
        Plot.plot({
            width, aspectRatio: 1,
            x: { domain: [-1.4, 1.4], label: "x [m]" },
            y: { domain: [0.6, 3.4], grid: true, label: "z [m]" },
            marks: [
                Plot.frame({ stroke: "#dddddd" }),
                Plot.line(one, { x: "x", y: "y", stroke: "#b45b1b", strokeOpacity: 0.6 }),
                Plot.line(ring, { x: "x", y: "y", stroke: "#b45b1b", strokeDasharray: "4,3" }),
                Plot.dot(before, { x: "x", y: "y", r: 6, stroke: "#888888", strokeDasharray: "2,2" }),
                Plot.dot(points, { x: "x", y: "y", r: 6, fill: "#6f5cbd" }),
            ],
        })
        """,
        variables={
            "one": _xy(ellipse_points(_centre, _cov_xz, 1.0)),
            "ring": _xy(ellipse_points(_centre, _cov_xz, weights["delta"])),
            "points": _xy(_pts[:, [0, 2]]),
            "before": _xy(_pts0[:, [0, 2]]),
        },
        width=320,
        height=320,
    )
    _bars = [
        {"name": "w0, mean", "w": weights["w0_mean"]},
        {"name": "w0, spread", "w": weights["w0_cov"]},
        {"name": "each other point", "w": weights["wi"]},
    ]
    weight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { domain: names, label: null, padding: 0.35 },
            y: { grid: true, label: "weight" },
            marks: [
                Plot.barY(bars, { x: "name", y: "w", fill: "#a23b78" }),
                Plot.ruleY([0]),
                Plot.text(bars, { x: "name", y: "w", text: d => d.w.toFixed(3), dy: -8 }),
            ],
        })
        """,
        variables={"bars": _bars, "names": [b["name"] for b in _bars]},
        width=360,
        height=300,
    )
    _err_mean, _err_cov = moment_errors(_v["alpha"], _v["kappa"])
    mo.vstack(
        [
            ut,
            mo.hstack([points_plot, weight_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the Gaussian at one standard deviation (orange), the points (purple) on the dashed ellipse of radius $\delta$.
                Dashed gray circles: the points before your last drag. Right: the weights.
                Now $\lambda = {weights["lam"]:.3f}$ and $\delta = {weights["delta"]:.3f}$.
                The mean weights sum to $w_0 + 6\,w_i = {weights["w0_mean"] + 6 * weights["wi"]:.6f}$.
                The spread weights sum to {weights["w0_cov"] + 6 * weights["wi"]:.3f}.
                The weighted moments of the 7 points miss $\mu$ by ${tex_sci(_err_mean)}$ m and $\Sigma$ by ${tex_sci(_err_cov)}$ m².
                """
            ),
        ],
        gap=0.6,
    )
    return (weights,)


@app.cell(hide_code=True)
def _(mo, weights):
    mo.md(rf"""
    **Analogy.** A survey that asks seven people chosen with care. With the right weights, their answers have the same average and the same spread as the whole town.

    **Do.** Predict first, then drag to check:

    1. Lower $\alpha$ to 0.3. Where do the points go, and what happens to $w_0$?
    2. Change $\beta$. Which weight moves, and does the mean change?
    3. Raise $\kappa$. Do the moments of the 7 points still match?

    **Observe.** Now the centre has the mean weight {weights["w0_mean"]:.3f} and the spread weight {weights["w0_cov"]:.3f}.
    Each of the other six points has {weights["wi"]:.4f}.
    $w_0$ may be negative: the weights still sum to 1, and the moments stay exact (first derivation).
    $\beta$ never moves a point or the mean. It only changes how much the centre counts for the spread.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_points = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_points])
    return (check_points,)


@app.cell(hide_code=True)
def _(check_points, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_points.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _l = lens_setup()
    mo.md(rf"""
    ## 2. Through a fisheye lens: the UT against EWA

    A fisheye lens maps the angle to the optical axis, not the slope (T4).
    3DGUT projects a camera point $(x, y, z)$ with the OpenCV fisheye model:

    $$\rho = \sqrt{{x^2 + y^2}},\qquad \theta = \operatorname{{atan2}}(\rho, z),\qquad
      (u, v) = f\,\theta\,(1 + k_1 \theta^2)\,\frac{{(x, y)}}{{\rho}}.$$

    The code is in
    [`cameraProjections.cuh`](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgut_tracer/include/3dgut/kernels/cuda/sensors/cameraProjections.cuh#L107-L130)
    (it also clamps $\theta$ at the largest angle of the lens).
    With $k_1 = 0$ the lens is an equidistant fisheye. Near the axis, $\tan\theta = \theta + \theta^3/3 + \dots$
    So with $k_1$ near $1/3$ the lens bends like a pinhole there.
    Three estimates of the image of one round Gaussian, {_l["distance"]:g} m from the camera:

    - EWA: the image of the centre and $J \Sigma J^\top$, with $J$ from central differences of the lens model (notebook 30, T2);
    - UT: the 7 points of section 1 through the lens, with your $\alpha$, $\beta$ and $\kappa$;
    - the reference: the exact image moments, from a Gauss-Hermite rule with ${_l["nodes"]}^3$ points.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    _dist = lens_setup()["distance"]
    lens = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\theta_0 &= \note{th}{\tangle{theta}}^\circ,\quad s = \note{ss}{\tangle{s}}\ \text{m},\quad"
                r" k_1 = \note{kk}{\tangle{k1}} \\[4pt]"
                rf"\mu &= {_dist:g}\,\text{{m}}\cdot(\sin\theta_0,\ 0,\ \cos\theta_0),\quad \Sigma = s^2 I_3"
                r"\end{aligned}"
            ),
            parameters={
                "theta": {"value": 75.0, "min_value": 0.0, "max_value": 100.0, "step": 1.0, "digits": 0, "color": STATE},
                "s": {"value": 0.25, "min_value": 0.02, "max_value": 0.3, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "k1": {"value": 0.0, "min_value": 0.0, "max_value": 0.33, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={"th": "angle of the centre off the axis", "ss": "size of the Gaussian", "kk": "lens bend term"},
            theme="light",
        )
    )
    return (lens,)


@app.cell(hide_code=True)
def _(ObservablePlot, lens, mo, ut):
    _v, _u = lens.values, ut.values
    lcase = lens_case(_v["theta"], _v["s"], _v["k1"], _u["alpha"], _u["beta"], _u["kappa"])
    _v0, _u0 = lens.committed_values, ut.committed_values
    _prev = lens_case(_v0["theta"], _v0["s"], _v0["k1"], _u0["alpha"], _u0["beta"], _u0["kappa"])
    _ref_mean, _ref_cov = lcase["ref"]
    _half = 3.3 * float(np.sqrt(np.diag(_ref_cov)).max())

    def _xy(points):
        return [{"x": float(a), "y": float(b)} for a, b in points]

    lens_plot = ObservablePlot(
        """
        Plot.plot({
            width, aspectRatio: 1,
            x: { domain: [cx - half, cx + half], label: "u [px]" },
            y: { domain: [cy - half, cy + half], grid: true, label: "v [px]" },
            marks: [
                Plot.frame({ stroke: "#dddddd" }),
                Plot.dot(cloud, { x: "x", y: "y", r: 1.4, fill: "#9a9a9a", fillOpacity: 0.5, clip: true }),
                Plot.line(prev, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(ref, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, clip: true }),
                Plot.line(ewa, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2.2, clip: true }),
                Plot.line(utl, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 2.2, strokeDasharray: "7,3", clip: true }),
                Plot.dot(images, { x: "x", y: "y", r: 4, fill: "#6f5cbd", symbol: "diamond", clip: true }),
                Plot.dot([refc], { x: "x", y: "y", r: 5, fill: "#222222" }),
                Plot.dot([ewac], { x: "x", y: "y", r: 5, fill: "#b45b1b", clip: true }),
                Plot.dot([utc], { x: "x", y: "y", r: 4, fill: "#6f5cbd", clip: true }),
            ],
        })
        """,
        variables={
            "cloud": _xy(lcase["cloud"]),
            "prev": _xy(ellipse_points(_prev["ut"][0], _prev["ut"][1], 2.0)),
            "ref": _xy(ellipse_points(_ref_mean, _ref_cov, 2.0)),
            "ewa": _xy(ellipse_points(lcase["ewa"][0], lcase["ewa"][1], 2.0)),
            "utl": _xy(ellipse_points(lcase["ut"][0], lcase["ut"][1], 2.0)),
            "images": _xy(lcase["images"]),
            "refc": {"x": float(_ref_mean[0]), "y": float(_ref_mean[1])},
            "ewac": {"x": float(lcase["ewa"][0][0]), "y": float(lcase["ewa"][0][1])},
            "utc": {"x": float(lcase["ut"][0][0]), "y": float(lcase["ut"][0][1])},
            "cx": float(_ref_mean[0]),
            "cy": float(_ref_mean[1]),
            "half": _half,
        },
        width=440,
        height=440,
    )
    _ce, _se = lcase["centre_err"], lcase["spread_err"]
    mo.vstack(
        [
            lens,
            mo.hstack(
                [
                    lens_plot,
                    mo.md(
                        rf"""
                        | Estimate | Centre error, px | Spread error |
                        |:---|:---|:---|
                        | EWA (orange) | {_ce["ewa"]:.2f} | {100 * _se["ewa"]:.1f} % |
                        | UT (purple, dashed) | {_ce["ut"]:.2f} | {100 * _se["ut"]:.1f} % |

                        The reference ellipse is black. All ellipses show two standard deviations.
                        Gray dots: exact images of random points. Purple diamonds: the images of the 7 sigma points.
                        Dashed gray: the UT ellipse before your last drag.
                        The spread error is the size of the covariance gap over the size of the reference covariance (Frobenius norms).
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
    return (lcase,)


@app.cell(hide_code=True)
def _(lcase, lens, mo):
    _ce, _se = lcase["centre_err"], lcase["spread_err"]
    _centre_line = (
        f"The UT centre lies {_ce['ut']:.2f} px from the reference centre, the EWA centre {_ce['ewa']:.2f} px."
        if _ce["ewa"] > 0.05 else
        "On the axis both centres sit on the reference centre: the lens is symmetric there."
    )
    mo.md(rf"""
    **Analogy.** A tailor fits a sleeve on a bent arm. The tangent is one straight ruler at the elbow.
    The seven points are seven pins along the arm.

    **Do.** Predict first, then drag to check:

    1. Drag $\theta_0$ from 0 to 100°. Which centre drifts from the black dot?
    2. Shrink $s$ to 0.05 m. Do the three ellipses still differ?
    3. In section 1, lower $\alpha$ to 0.3. Does the UT spread move towards EWA's?

    **Observe.** {_centre_line}
    The spread errors are {100 * _se["ewa"]:.1f} % for EWA and {100 * _se["ut"]:.1f} % for the UT, at $s$ = {lens.values["s"]:.2f} m.
    Neither spread is exact: both are right to second order only (third derivation).
    The seven points see the lens only along three lines, so they miss the mixed terms of higher order.
    The UT needs no Jacobian. It only calls the lens model seven times.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_lens = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_lens])
    return (check_lens,)


@app.cell(hide_code=True)
def _(check_lens, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_lens.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the sigma points keep the mean and the covariance": mo.md(r"""
            Why check? Section 1 claims that 7 points can stand in for the Gaussian (T1).
            First the weights: $w_0 + 6\,w_{\pm i} = \frac{\lambda}{D + \lambda} + \frac{D}{D + \lambda} = 1$.
            Then the weighted mean (T3). The pair $\pm i$ cancels, so the mean is $\mu$.
            Then the covariance. The centre adds nothing, because $x_0 - \mu = 0$.
            Each pair adds $2 \cdot \frac{1}{2 (D + \lambda)}\,\delta^2 s_i^2\, r_i r_i^\top = s_i^2\, r_i r_i^\top$, because $\delta^2 = D + \lambda$.
            The sum over $i$ is $R S^2 R^\top = \Sigma$. This holds for every $\alpha$ and $\kappa$ with $D + \lambda > 0$.
            $\beta$ never enters, because the centre term is zero.
            `test_sigma_points_keep_mean_and_covariance` checks it for random Gaussians and parameters.
            """),
            "Derivation: exact for any linear map": mo.md(r"""
            Why linear first? If a method fails on a linear map, nobody can trust it on a lens.
            Let $y_j = A x_j + b$. The weights sum to 1, so the weighted mean of the images is $A \mu + b$.
            The centre image $A \mu + b$ equals that mean, so the $\beta$ term vanishes again.
            The covariance of the images is $A \Sigma A^\top$, from the first derivation.
            Both agree with T2, so the UT is exact for every linear map.
            `test_ut_is_exact_for_a_linear_map` checks it.
            """),
            "Derivation: the UT centre is right to second order": mo.md(r"""
            Why does the UT centre beat the EWA centre? Expand the lens $g$ along the axis $r_i$ (second-order Taylor):

            $$g(\mu + \delta s_i r_i) + g(\mu - \delta s_i r_i) = 2\,g(\mu) + \delta^2 s_i^2\; r_i^\top H\, r_i + O(\delta^4 s_i^4),$$

            with $H$ the Hessian of $g$ at $\mu$, one for each image coordinate.
            Weight and add, with $w_{\pm i}\,\delta^2 = \frac12$:

            $$\bar y_{UT} = g(\mu) + \tfrac12 \sum_i s_i^2\, r_i^\top H\, r_i + O(s^4) = g(\mu) + \tfrac12 \operatorname{tr}(H \Sigma) + O(s^4).$$

            The exact mean of $g(x)$ has the same two first terms. EWA takes the image of the centre, $g(\mu)$.
            So EWA misses $\tfrac12 \operatorname{tr}(H \Sigma)$, which grows with $s^2$.
            Why is the spread only second-order right? Its next terms hold mixed moments such as $E[w_1^2 w_3^2]$.
            Points on three lines through the centre cannot see them.
            `test_centre_errors_are_second_and_fourth_order` and `test_ut_centre_beats_ewa_for_a_curved_case` check the centres.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _d, _p, _c = ut_defaults(), plugin_settings(), projector_constants()
    _w = ut_weights(_d["alpha"], _d["beta"], _d["kappa"])
    mo.md(rf"""
    ## 3. In real2sim2real

    The plugin `recon.3dgrut` trains the splat of a scene with 3DGUT.
    It runs the upstream app config `{_p["app"]}` for {_p["steps"]:,} steps.
    That config uses the render settings of `3dgut.yaml`, so every particle goes through the UT of this notebook:

    | Step | Setting | Code in 3DGRUT-ArtiFixer at commit 6e91363 |
    |:---|:---|:---|
    | UT parameters | $\alpha$ = {_d["alpha"]:g}, $\beta$ = {_d["beta"]:g}, $\kappa$ = {_d["kappa"]:g} | [`3dgut.yaml`, lines 19 to 21](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/render/3dgut.yaml#L19-L21) |
    | $D$ and $\delta$ | $D$ = {_d["D"]}, $\delta$ = {_w["delta"]:.4f} | [`setup_3dgut.py`, lines 43 to 47](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgut_tracer/setup_3dgut.py#L43-L47) |
    | Points, weights, image mean and covariance | mean weight of the centre {_w["w0_mean"]:g}, spread weight {_w["w0_cov"]:g} | [`gutProjector.cuh`, lines 118 to 215](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgut_tracer/include/3dgut/kernels/cuda/renderers/gutProjector.cuh#L118-L215) |
    | Skip a particle close to the camera | centre less than {_c["min_sensor_z"]} m in front | [`gutProjector.cuh`, lines 137 to 140](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgut_tracer/include/3dgut/kernels/cuda/renderers/gutProjector.cuh#L137-L140) |
    | Tile bounds from the image covariance | {_c["dilation"]} px² added, at most {_c["max_extent"]} standard deviations | [`gutProjector.cuh`, lines 81 to 116](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgut_tracer/include/3dgut/kernels/cuda/renderers/gutProjector.cuh#L81-L116) |
    | Rolling shutter | {_c["shutter_iterations"]} iterations for each point | [`3dgut.yaml`, line 18](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/render/3dgut.yaml#L18) |

    3DGUT uses the image covariance only to find the tiles that a particle touches.
    The value of each pixel comes from the ray response of notebook 31.
    So a spread error of the UT moves the tile bounds of a particle.
    Inside the bounds, the pixel value does not depend on the UT covariance.
    The scene folders that 3DGUT reads come from
    [`artifixer_scene.py`](../../real2sim2real/plugins/artifixer_scene.py): one shared pinhole camera for all images.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _q = teach_back_case()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A colleague sets $\alpha$ = 0.5 instead of 1 for a fisheye camera with large Gaussians.
            Where do the sigma points go? What happens to the weights, and to the UT centre?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The points move in to $\delta$ = {_q["w"]["delta"]:.3f} scales from the centre (section 1).
            Then $\lambda$ = {_q["w"]["lam"]:.2f}: the centre gets the mean weight {_q["w"]["w0_mean"]:.2f}, each other point {_q["w"]["wi"]:.3f}.
            The moments of the points stay exact (first derivation). The UT centre stays right to second order (third derivation).
            Take a Gaussian of size {_q["s"]} m at {_q["theta"]:.0f}° off the axis.
            Its UT centre error is {_q["half"]["centre_err"]["ut"]:.2f} px with $\alpha$ = 0.5 and {_q["one"]["centre_err"]["ut"]:.2f} px with $\alpha$ = 1.
            The spread error is {100 * _q["half"]["spread_err"]["ut"]:.1f} % against {100 * _q["one"]["spread_err"]["ut"]:.1f} %.
            EWA has {100 * _q["one"]["spread_err"]["ewa"]:.1f} %: a smaller $\alpha$ moves the UT spread towards EWA.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first and third derivations.
            Then read Julier and Uhlmann, Unscented filtering and nonlinear estimation, Proc. IEEE 2004.
            For the camera models, read Wu et al., 3DGUT, CVPR 2025.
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
