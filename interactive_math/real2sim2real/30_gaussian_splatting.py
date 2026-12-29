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
def camera_setup():
    """The camera of section 1 (ours): focal length in pixels, Monte Carlo sample count and seed."""
    return {"f": 500.0, "samples": 20_000, "seed": 4}


@app.function
def pinhole(points, f):
    """Pixel offsets (u, v) from the image centre of camera points (x, y, z), z > 0: u = f x / z, v = f y / z (T2)."""
    p = np.atleast_2d(np.asarray(points, dtype=float))
    return np.stack([f * p[:, 0] / p[:, 2], f * p[:, 1] / p[:, 2]], axis=1)


@app.function
def pinhole_jacobian(mean, f):
    """Jacobian of the pinhole at the camera point mean = (x, y, z): [[f/z, 0, -f x/z^2], [0, f/z, -f y/z^2]].

    Kerbl et al., 3D Gaussian Splatting, SIGGRAPH 2023, Sec. 4, Eq. 5. gsplat builds the same matrix in
    persp_proj (gsplat/cuda/include/Utils.cuh lines 591-605 at 512d366).
    """
    x, y, z = (float(c) for c in mean)
    return np.array([[f / z, 0.0, -f * x / z**2], [0.0, f / z, -f * y / z**2]])


@app.function
def central_difference_jacobian(g, p, h=1e-6):
    """Jacobian of g (rows: outputs) at p by central differences: (g(p + h e_i) - g(p - h e_i)) / (2 h)."""
    p = np.asarray(p, dtype=float)
    cols = []
    for i in range(p.size):
        e = np.zeros_like(p)
        e[i] = h
        cols.append((g(p + e) - g(p - e)) / (2.0 * h))
    return np.stack(cols, axis=1)


@app.function
def ewa_projection(mean, cov, f):
    """EWA splat of a 3D Gaussian in camera coordinates: centre (f x / z, f y / z) and covariance J Sigma J^T."""
    J = pinhole_jacobian(mean, f)
    return pinhole(mean, f)[0], J @ np.asarray(cov, dtype=float) @ J.T


@app.function
def projected_samples(mean, s, f, n, seed):
    """Exact images of n samples of N(mean, s^2 I): the projection that EWA approximates. Seeded."""
    w = np.random.default_rng(seed).standard_normal((n, 3))
    return pinhole(np.asarray(mean, dtype=float) + s * w, f)


@app.function
def sample_moments(points):
    """Mean and covariance (divisor n - 1) of the rows of points."""
    m = points.mean(axis=0)
    d = points - m
    return m, d.T @ d / (len(points) - 1)


@app.function
def pinhole_moments_cubature(mean, s, f, n=10):
    """Mean and covariance of the projection of N(mean, s^2 I) by a Gauss-Hermite rule with n nodes per axis.

    numpy hermegauss (weight exp(-t^2 / 2)); for n = 10 the nodes reach 4.86 standard deviations.
    Accurate when every node lies far in front of the camera: the tests use z / s >= 20.
    """
    t, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    grid = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)
    weight = np.einsum("i,j,k->ijk", w, w, w).ravel()
    uv = pinhole(np.asarray(mean, dtype=float) + s * grid, f)
    m = weight @ uv
    d = uv - m
    return m, (weight[:, None] * d).T @ d


@app.function
def ewa_error_series(x, z, s, f):
    """Second-order errors of EWA for N((x, 0, z), s^2 I), with r = s / z and t = x / z (our derivation).

    True centre: u = f x / z (1 + r^2). True variances over the EWA variances:
    Var[u] ratio 1 + r^2 (3 + 8 t^2) / (1 + t^2), Var[v] ratio 1 + 3 r^2. All up to O(r^4).
    """
    r, t = s / z, x / z
    return {"shift_u": f * t * r * r, "var_u_ratio": 1.0 + r * r * (3.0 + 8.0 * t * t) / (1.0 + t * t),
            "var_v_ratio": 1.0 + 3.0 * r * r}


@app.function
def ellipse_points(center, cov, d, k=97):
    """k points of the ellipse at Mahalanobis distance d around center: center + d V sqrt(Lambda) (cos, sin)."""
    vals, vecs = np.linalg.eigh(np.asarray(cov, dtype=float))
    t = np.linspace(0.0, 2.0 * math.pi, k)
    circle = np.stack([np.cos(t), np.sin(t)])
    return (np.asarray(center, dtype=float)[:, None] + d * vecs @ (np.sqrt(np.clip(vals, 0.0, None))[:, None] * circle)).T


@app.function
def splat_alpha(o, m, max_alpha=0.99):
    """Alpha of a splat at a pixel m standard deviations from its centre: min(0.99, o exp(-m^2 / 2)).

    gsplat eval_gaussian_weight (gsplat/cuda/csrc/RasterizeToPixels3DGSDevice.cuh lines 44-55 at 512d366).
    """
    return min(max_alpha, o * math.exp(-0.5 * m * m))


@app.function
def composite(alphas, colors):
    """Front-to-back blend of splats sorted by depth (ArtiFixer paper, Sec. 3, p. 3).

    C = sum_i alpha_i c_i T_i with T_i = prod_{k<i} (1 - alpha_k). Returns the pixel colour, the weights
    w_i = alpha_i T_i, the transmittance after each splat and the final transmittance T.
    """
    T, weights, after = 1.0, [], []
    for a in alphas:
        weights.append(a * T)
        T *= 1.0 - a
        after.append(T)
    w = np.array(weights, dtype=float)
    color = w @ np.asarray(colors, dtype=float) if len(w) else np.zeros(3)
    return color, w, np.array(after), T


@app.function
def splat_setup():
    """The three splats of section 2 (ours): names, RGB colours in [0, 1], depths of B and C in metres, largest opacity."""
    return {"names": ("A", "B", "C"), "colors": ((0.86, 0.24, 0.20), (0.18, 0.62, 0.32), (0.20, 0.36, 0.86)),
            "z_b": 2.0, "z_c": 3.0, "max_opacity": 0.95}


@app.function
def blend_three(o_a, o_b, o_c, z_a, m):
    """Sort the three splats by depth (z_a, z_b, z_c), then blend them at a pixel m standard deviations from each centre."""
    setup = splat_setup()
    depths = (z_a, setup["z_b"], setup["z_c"])
    order = sorted(range(3), key=lambda i: depths[i])
    opacities = (o_a, o_b, o_c)
    alphas = [splat_alpha(opacities[i], m) for i in order]
    color, w, after, T = composite(alphas, [setup["colors"][i] for i in order])
    return {"order": [setup["names"][i] for i in order], "depths": [depths[i] for i in order],
            "fills": [setup["colors"][i] for i in order], "alphas": alphas, "color": color, "weights": w,
            "after": after, "T": T}


@app.function
def css_rgb(c):
    """An RGB colour in [0, 1] as a CSS string."""
    r, g, b = (int(round(255 * min(1.0, max(0.0, float(v))))) for v in c)
    return f"rgb({r}, {g}, {b})"


@app.function
def gsplat_constants():
    """Constants of the gsplat rasterizer at 512d366.

    gsplat/cuda/include/Common.h lines 97-106: ALPHA_THRESHOLD 1/255, MAX_ALPHA 0.99, TRANSMITTANCE_THRESHOLD 1e-4.
    gsplat/cuda/include/Utils.cuh lines 586-589: x/z and y/z are clamped to the field of view plus 0.3 of its half width.
    """
    return {"min_alpha": 1.0 / 255.0, "max_alpha": 0.99, "stop_transmittance": 1e-4, "fov_margin": 0.3}


@app.function
def plugin_defaults():
    """Defaults of the plugin recon.gsplat (real2sim2real/plugins.yaml line 67) and its start opacity
    (init_from_depth in real2sim2real/plugins/recon_gsplat.py: logit of 0.1)."""
    return {"steps": 7000, "max_side": 960, "depth_weight": 0.1, "init_points": 300_000, "test_every": 8,
            "sh_degree": 3, "start_opacity": 0.1}


@app.function
def measured():
    """Splat quality of recon.gsplat on the synthetic tabletop, 4 seeds for each depth weight.

    Copied from real2sim2real/results/recon_synthetic.json (Slurm job 26304476, written by
    real2sim2real/experiments/recon_sweep.py): 48 frames of 640 x 480 px, 7000 steps, every 8th frame held out,
    one NVIDIA H200 NVL GPU. Metrics on the held-out frames.
    """
    return {
        "frames": 48, "image": (640, 480), "steps": 7000, "test_every": 8, "gpu": "NVIDIA H200 NVL",
        "runs": {
            0.0: {"psnr": [35.6620550245163, 35.5150150910215, 35.63377012064111, 34.991814402253695],
                  "ssim": [0.9281581739584605, 0.9280237754185995, 0.9282886385917664, 0.9275525510311127],
                  "absrel": [0.030700714016954105, 0.029793078390260536, 0.030466295778751373, 0.030799710502227146],
                  "fit_s": [81.05107177002355, 80.67519918084145, 80.97837842069566, 80.99328742921352],
                  "n_gaussians": [351295, 350796, 352746, 351205]},
            0.1: {"psnr": [35.25107672050993, 35.2233836136625, 35.41594423818926, 34.69937392224934],
                  "ssim": [0.9327647984027863, 0.9322005609671274, 0.9322061439355215, 0.9318796594937643],
                  "absrel": [0.016610548210640747, 0.01663013470048706, 0.017529782994339865, 0.0164567648122708],
                  "fit_s": [105.39340685866773, 104.79461846407503, 105.22771840170026, 105.05348816467449],
                  "n_gaussians": [360111, 360317, 361898, 360135]},
        },
    }


@app.function
def measured_summary(depth_weight, key):
    """Mean, minimum and maximum over the seeds of one metric of measured()."""
    v = np.asarray(measured()["runs"][depth_weight][key], dtype=float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


@app.function
def teach_back_case():
    """The Gaussian of the teach-back question (ours) and its EWA and Monte Carlo moments."""
    x, z, s = 1.0, 1.2, 0.15
    setup = camera_setup()
    mean = np.array([x, 0.0, z])
    c_ewa, cov_ewa = ewa_projection(mean, s * s * np.eye(3), setup["f"])
    c_mc, cov_mc = sample_moments(projected_samples(mean, s, setup["f"], setup["samples"], setup["seed"]))
    return {"x": x, "z": z, "s": s, "f": setup["f"],
            "spread_gap": 100.0 * (math.sqrt(cov_mc[0, 0] / cov_ewa[0, 0]) - 1.0),
            "shift": float(c_mc[0] - c_ewa[0])}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    no, yes = measured_summary(0.0, "absrel"), measured_summary(0.1, "absrel")
    return [
        ("What is the EWA covariance of a 3D Gaussian in camera coordinates?",
         "$\\Sigma_{2D}$ = J Σ Jᵀ with J = [[f/z, 0, −f x/z²], [0, f/z, −f y/z²]]: the Jacobian of the pinhole at the centre "
         "(Kerbl et al. 2023, Sec. 4, Eq. 5)."),
        ("Why is the image of a 3D Gaussian not exactly a Gaussian?",
         "The pinhole divides by the depth z. That map is not linear, and only a linear map keeps a Gaussian a Gaussian."),
        ("How large is the error of the EWA ellipse, and for which Gaussians does it matter?",
         "It is of second order in s/z. On the axis the true spread is larger by about (3/2)(s/z)². "
         "It matters for large Gaussians close to the camera."),
        ("Write the colour of a pixel as a front-to-back blend.",
         "C = $\\Sigma_{i}$ $\\alpha_{i}$ $c_{i}$ Π_{k<i} (1 − $\\alpha_{k}$), with $\\alpha_{i}$ = $o_{i}$ exp(−½ dᵀ $\\Sigma_{2D}$⁻¹ d) and the splats sorted by depth."),
        ("What do the blend weights sum to, and what is the opacity map?",
         "They sum to 1 − T, with T = Π (1 − $\\alpha_{k}$) the light that passes all splats. "
         "1 − T is the opacity map: gsplat returns it, and ArtiFixer reads it."),
        ("When does the order of two splats not matter?",
         "When they have the same colour: then C = c (1 − T), and the product T ignores the order."),
        ("What did the depth loss of recon.gsplat change on the synthetic tabletop?",
         f"Mean depth error (AbsRel) {no['mean']:.4f} without it and {yes['mean']:.4f} with it, "
         f"over {no['n']} seeds each (real2sim2real/results/recon_synthetic.json)."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Linear map of a Gaussian",
         r"A linear map $A$ sends a Gaussian with mean $\mu$ and covariance $\Sigma$ to a Gaussian "
         r"with mean $A\mu$ and covariance $A \Sigma A^\top$."),
        ("T2", "Pinhole camera projection",
         r"A pinhole camera with focal length $f$ shows the camera point $(x, y, z)$, $z > 0$, "
         r"at the pixel offset $(f x / z,\ f y / z)$ from the image centre."),
        ("T3", "Tangent of a smooth map",
         r"A smooth map $g$ and its tangent $g(m) + J\,(p - m)$ at $m$, with $J$ the Jacobian at $m$, "
         r"differ by a term of second order in $p - m$."),
        ("T4", "Light passes layers by product",
         r"Light that passes layers with opacities $\alpha_1, \dots, \alpha_n$ keeps the fraction "
         r"$(1 - \alpha_1)(1 - \alpha_2)\cdots(1 - \alpha_n)$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("J", "Jacobian of the pinhole", ["T2", "T3"]),
        ("E", "EWA ellipse of a Gaussian", ["T1", "J"]),
        ("A", "Splat alpha at a pixel", ["E"]),
        ("C", "Front-to-back blend and opacity map", ["A", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A linear map A acts on a Gaussian with covariance Σ. What is the covariance of the result?",
         "A Σ Aᵀ", ["A Σ", "Aᵀ Σ A", "A² Σ"],
         "Each output is a weighted sum of inputs, so the covariance picks up A on both sides: A Σ Aᵀ. "
         "Aᵀ Σ A is the form for the inverse direction. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "A pinhole camera has f = 500 px. A point lies 1 m to the side and 2 m deep. "
         "How far from the image centre is its pixel?",
         "250 px", ["1000 px", "500 px", "125 px"],
         "u = f x / z = 500 · 1 / 2 = 250 px. The answer 500 px forgets the division by the depth. "
         "If this was new, read [Focal length from motion](../robotics/22_focal_from_motion.py), section 1."),
        ("footing", "What is the derivative of u = f x / z with respect to the depth z?",
         "−f x / z²", ["f / z", "−f / z²", "f x / z"],
         "d(1/z)/dz = −1/z², so du/dz = −f x / z². The answer f / z is the derivative with respect to x. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 2."),
        (1, "A Gaussian on the optical axis moves from 2 m to 4 m depth. Its size stays the same. "
         "What happens to its spread $\\sigma_{u}$ on the image?",
         "It halves", ["It stays the same", "It falls to a quarter", "It doubles"],
         "To first order $\\sigma_{u}$ = f s / z (T1, T2), so twice the depth gives half the spread. "
         "A quarter is the factor of the variance, not of the standard deviation."),
        (1, "For which Gaussian is the EWA ellipse furthest from the exact image?",
         "A large one close to the camera", ["A small one far from the camera", "Any one on the optical axis",
                                             "A large one far from the camera"],
         "The error is of second order in s/z (T3, second derivation). On the axis the error stays: "
         "the depth spread still changes the division by z."),
        (2, "Three splats in a row each have α = 0.5. What is the opacity 1 − T of the pixel?",
         "0.875", ["1.5", "0.5", "0.125"],
         "T = 0.5³ = 0.125 (T4), so 1 − T = 0.875. Adding the alphas gives 1.5, more than full cover. "
         "0.125 is the light that passes, not the opacity."),
        (2, "Two splats of the same colour swap their depth order. What happens to the pixel colour?",
         "It stays the same", ["It gets brighter", "It gets darker", "It takes the front colour"],
         "With one colour c, C = c (1 − T), and T is a product that ignores the order (third derivation). "
         "Order matters only when the colours differ."),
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
def test_jacobian_matches_central_differences():
    f = camera_setup()["f"]
    for mean in ([1.5, -0.4, 2.0], [-2.0, 0.7, 1.2], [0.0, 0.0, 5.0]):
        numeric = central_difference_jacobian(lambda p: pinhole(p, f)[0], np.array(mean))
        assert np.allclose(numeric, pinhole_jacobian(mean, f), rtol=1e-7, atol=1e-6)


@app.function
def test_ewa_matches_monte_carlo_for_a_small_gaussian():
    # s / z = 0.0017: the EWA bias (about 3 (s/z)^2 = 1e-5) is far below the tolerance. A sample variance of
    # 200,000 draws has a relative standard error of sqrt(2 / n) = 0.32 %; a 2 % tolerance is 6.3 standard errors,
    # so a correct claim fails with a probability below 1e-9. The mean gets 6 standard errors of the sample mean.
    f, n, s = camera_setup()["f"], 200_000, 0.005
    mean = np.array([1.0, -0.5, 3.0])
    c_ewa, cov_ewa = ewa_projection(mean, s * s * np.eye(3), f)
    c_mc, cov_mc = sample_moments(projected_samples(mean, s, f, n, seed=21))
    assert np.all(np.abs(np.diag(cov_mc) / np.diag(cov_ewa) - 1.0) < 0.02)
    assert np.all(np.abs(c_mc - c_ewa) < 6.0 * np.sqrt(np.diag(cov_ewa) / n))
    rho = cov_mc[0, 1] / math.sqrt(cov_mc[0, 0] * cov_mc[1, 1])
    rho_ewa = cov_ewa[0, 1] / math.sqrt(cov_ewa[0, 0] * cov_ewa[1, 1])
    assert abs(rho - rho_ewa) < 6.0 / math.sqrt(n)


@app.function
def test_ewa_error_matches_the_series():
    # Gauss-Hermite moments at s / z = 0.025 against the second-order terms; the next terms are about r^2 smaller.
    f = camera_setup()["f"]
    for x in (0.0, 1.0, 2.5):
        mean, s = np.array([x, 0.0, 2.0]), 0.05
        c_ex, cov_ex = pinhole_moments_cubature(mean, s, f)
        c_ewa, cov_ewa = ewa_projection(mean, s * s * np.eye(3), f)
        series = ewa_error_series(x, 2.0, s, f)
        assert abs((cov_ex[1, 1] / cov_ewa[1, 1] - 1.0) / (series["var_v_ratio"] - 1.0) - 1.0) < 0.02
        assert abs((cov_ex[0, 0] / cov_ewa[0, 0] - 1.0) / (series["var_u_ratio"] - 1.0) - 1.0) < 0.05
        if x:
            assert abs((c_ex[0] - c_ewa[0]) / series["shift_u"] - 1.0) < 0.02


@app.function
def test_cubature_matches_monte_carlo():
    # z / s = 20. 200,000 draws: relative standard error of a variance 0.32 %, tolerance 2 % (p < 1e-9).
    f = camera_setup()["f"]
    mean, s = np.array([1.5, 0.3, 2.0]), 0.1
    c_ex, cov_ex = pinhole_moments_cubature(mean, s, f)
    c_mc, cov_mc = sample_moments(projected_samples(mean, s, f, 200_000, seed=5))
    assert np.all(np.abs(np.diag(cov_mc) / np.diag(cov_ex) - 1.0) < 0.02)
    assert np.all(np.abs(c_mc - c_ex) < 6.0 * np.sqrt(np.diag(cov_ex) / 200_000))


@app.function
def test_ewa_error_grows_with_the_size():
    # The gap between the exact and the EWA variance is of second order: half the size, a quarter of the gap.
    f = camera_setup()["f"]
    mean = np.array([1.0, 0.0, 3.0])
    gaps = []
    for s in (0.1, 0.05):
        cov_ex = pinhole_moments_cubature(mean, s, f)[1]
        cov_ewa = ewa_projection(mean, s * s * np.eye(3), f)[1]
        gaps.append(cov_ex[0, 0] / cov_ewa[0, 0] - 1.0)
    assert 3.8 < gaps[0] / gaps[1] < 4.2


@app.function
def test_weights_sum_to_one_minus_transmittance():
    rng = np.random.default_rng(8)
    for n in (1, 3, 12):
        alphas = rng.uniform(0.0, 0.99, n)
        _, w, after, T = composite(alphas, rng.uniform(0.0, 1.0, (n, 3)))
        assert abs(w.sum() - (1.0 - T)) < 1e-12
        assert abs(T - float(np.prod(1.0 - alphas))) < 1e-12 and abs(after[-1] - T) < 1e-15


@app.function
def test_equal_colours_are_order_free():
    import itertools
    alphas, c = [0.3, 0.8, 0.55], (0.4, 0.7, 0.1)
    colours = [composite([alphas[i] for i in p], [c] * 3)[0] for p in itertools.permutations(range(3))]
    assert all(np.allclose(col, colours[0], atol=1e-14) for col in colours)
    assert np.allclose(colours[0], np.array(c) * (1.0 - np.prod(1.0 - np.array(alphas))), atol=1e-14)


@app.function
def test_order_matters_for_different_colours():
    front = blend_three(0.8, 0.8, 0.8, 1.0, 0.0)
    behind = blend_three(0.8, 0.8, 0.8, 2.5, 0.0)
    assert front["order"] == ["A", "B", "C"] and behind["order"] == ["B", "A", "C"]
    assert np.linalg.norm(front["color"] - behind["color"]) > 0.1
    assert abs(front["T"] - behind["T"]) < 1e-15


@app.function
def test_measured_means_match_the_results_file():
    # by_depth_weight means of real2sim2real/results/recon_synthetic.json.
    assert abs(measured_summary(0.0, "psnr")["mean"] - 35.45066365960815) < 1e-12
    assert abs(measured_summary(0.1, "psnr")["mean"] - 35.14744462365276) < 1e-12
    assert abs(measured_summary(0.0, "absrel")["mean"] - 0.03043994967204829) < 1e-15
    assert abs(measured_summary(0.1, "absrel")["mean"] - 0.01680680767943462) < 1e-15
    assert abs(measured_summary(0.1, "fit_s")["mean"] - 105.11730797227938) < 1e-10
    # Every seed with the depth loss has a lower depth error than every seed without it.
    assert measured_summary(0.1, "absrel")["max"] < measured_summary(0.0, "absrel")["min"]


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(): 250 px, du/dz, the halved spread, the opacity 0.875.
    f = camera_setup()["f"]
    assert abs(pinhole([1.0, 0.0, 2.0], f)[0, 0] - 250.0) < 1e-12
    du_dz = central_difference_jacobian(lambda p: pinhole(p, f)[0], np.array([1.0, 0.0, 2.0]))[0, 2]
    assert abs(du_dz - (-f * 1.0 / 2.0**2)) < 1e-5
    near = ewa_projection([0.0, 0.0, 2.0], 0.01 * np.eye(3), f)[1]
    far = ewa_projection([0.0, 0.0, 4.0], 0.01 * np.eye(3), f)[1]
    assert abs(math.sqrt(far[0, 0] / near[0, 0]) - 0.5) < 1e-12
    assert abs(1.0 - composite([0.5, 0.5, 0.5], [(1, 1, 1)] * 3)[3] - 0.875) < 1e-12
    # A large, close Gaussian is further off than a small, far one (Gauss-Hermite moments).
    def gap(mean, s):
        cov_ex = pinhole_moments_cubature(np.array(mean), s, f, n=14)[1]
        return cov_ex[0, 0] / ewa_projection(mean, s * s * np.eye(3), f)[1][0, 0] - 1.0
    assert gap([1.0, 0.0, 1.5], 0.15) > 10.0 * gap([1.0, 0.0, 6.0], 0.15)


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
    # Gaussian splatting: project a 3D Gaussian, blend the splats

    A robot simulator can render camera images from a Gaussian splat of a real room.
    The splat is a cloud of 3D Gaussians, each with a colour and an opacity.
    For each image, the renderer projects every Gaussian to an ellipse on the image.
    Then it blends the ellipses at each pixel, front to back.
    This notebook lets you move the numbers of both steps. It shows where the ellipse is an approximation.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The real2sim2real chain | [`real2sim2real/README.md`](../../real2sim2real/README.md) |
    | Splat training with gsplat, plugin `recon.gsplat` | [`real2sim2real/plugins/recon_gsplat.py`](../../real2sim2real/plugins/recon_gsplat.py) |
    | Plugin defaults | [`real2sim2real/plugins.yaml`](../../real2sim2real/plugins.yaml) |
    | Measured splat quality | [`real2sim2real/results/recon_synthetic.json`](../../real2sim2real/results/recon_synthetic.json) |
    | Ray tracing the same particles | [3DGRT ray tracing](31_3dgrt_ray_tracing.py) |
    | Projection with sigma points | [3DGUT unscented transform](32_3dgut_unscented.py) |

    Notation: camera coordinates in metres, $x$ to the right, $y$ down, $z$ along the optical axis.
    $f$ is the focal length in pixels. $u$ and $v$ are pixel offsets from the image centre.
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
    ## 1. Project a 3D Gaussian: the EWA ellipse

    The rasterizer needs one ellipse on the image for each Gaussian. But the pinhole divides by the depth $z$ (T2).
    So the image of a Gaussian is no Gaussian, and no ellipse fits it exactly.
    EWA splatting (Zwicker et al., IEEE TVCG 2002) replaces the pinhole by its tangent at the centre (T3).
    The tangent is a linear map, so it keeps the Gaussian (T1):

    $$\Sigma_{2D} = J\,\Sigma\,J^\top,\qquad
      J = \begin{pmatrix} f/z & 0 & -f x/z^2 \\ 0 & f/z & -f y/z^2 \end{pmatrix}.$$

    This is Eq. 5 of Kerbl et al. 2023 (Sec. 4), in camera coordinates.
    gsplat builds the same $J$ in
    [`persp_proj`](https://github.com/nerfstudio-project/gsplat/blob/512d366b67073d77ca099ede742683c165dfc23b/gsplat/cuda/include/Utils.cuh#L591-L605).
    How good is the tangent? Compare it with the exact images of many random points of the Gaussian.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    gauss = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\mu &= \big(\note{xx}{\tangle{x}},\ 0,\ \note{zz}{\tangle{z}}\big)\ \text{m} \\[4pt]"
                r"\Sigma &= \big(\note{ss}{\tangle{s}}\ \text{m}\big)^2\, I_3"
                r"\end{aligned}"
            ),
            parameters={
                "x": {"value": 1.5, "min_value": -2.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": STATE},
                "z": {"value": 1.5, "min_value": 1.2, "max_value": 6.0, "step": 0.05, "digits": 2, "color": STATE},
                "s": {"value": 0.2, "min_value": 0.02, "max_value": 0.2, "step": 0.01, "digits": 2,
                      "color": UNCERTAINTY},
            },
            notes={"xx": "side offset of the centre", "zz": "depth of the centre", "ss": "size: spread along each axis"},
            theme="light",
        )
    )
    return (gauss,)


@app.cell(hide_code=True)
def _(ObservablePlot, gauss, mo):
    _v, _v0 = gauss.values, gauss.committed_values
    _setup = camera_setup()
    _f = _setup["f"]
    _mean = np.array([_v["x"], 0.0, _v["z"]])
    ewa_c, ewa_cov = ewa_projection(_mean, _v["s"] ** 2 * np.eye(3), _f)
    _ewa0 = ewa_projection(np.array([_v0["x"], 0.0, _v0["z"]]), _v0["s"] ** 2 * np.eye(3), _f)
    _uv = projected_samples(_mean, _v["s"], _f, _setup["samples"], _setup["seed"])
    mc_c, mc_cov = sample_moments(_uv)
    _J = pinhole_jacobian(_mean, _f)
    _half = 3.3 * float(max(np.sqrt(np.diag(mc_cov)).max(), np.sqrt(np.diag(ewa_cov)).max()))

    def _xy(points):
        return [{"x": float(a), "y": float(b)} for a, b in points]

    projection_plot = ObservablePlot(
        """
        Plot.plot({
            width, aspectRatio: 1,
            x: { domain: [cx - half, cx + half], label: "u [px]" },
            y: { domain: [-half, half], grid: true, label: "v [px]" },
            marks: [
                Plot.frame({ stroke: "#dddddd" }),
                Plot.dot(cloud, { x: "x", y: "y", r: 1.4, fill: "#9a9a9a", fillOpacity: 0.5, clip: true }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(exact, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, clip: true }),
                Plot.line(ewa, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2.5, clip: true }),
                Plot.dot([centre], { x: "x", y: "y", r: 5, fill: "#246bce" }),
                Plot.dot([mc], { x: "x", y: "y", r: 4, fill: "#222222" }),
            ],
        })
        """,
        variables={
            "cloud": _xy(_uv[:1500]),
            "before": _xy(ellipse_points(_ewa0[0], _ewa0[1], 2.0)),
            "exact": _xy(ellipse_points(mc_c, mc_cov, 2.0)),
            "ewa": _xy(ellipse_points(ewa_c, ewa_cov, 2.0)),
            "centre": {"x": float(ewa_c[0]), "y": float(ewa_c[1])},
            "mc": {"x": float(mc_c[0]), "y": float(mc_c[1])},
            "cx": float(ewa_c[0]),
            "half": _half,
        },
        width=430,
        height=430,
    )
    mo.vstack(
        [
            gauss,
            mo.hstack(
                [
                    projection_plot,
                    mo.md(
                        rf"""
                        The Jacobian at the centre, in px per m:

                        $$J = \begin{{pmatrix}} {_J[0, 0]:.1f} & {_J[0, 1] + 0.0:.0f} & {_J[0, 2] + 0.0:.1f} \\
                        {_J[1, 0] + 0.0:.0f} & {_J[1, 1]:.1f} & {_J[1, 2] + 0.0:.1f} \end{{pmatrix}}$$

                        EWA: $\sigma_u = {math.sqrt(ewa_cov[0, 0]):.1f}$ px, $\sigma_v = {math.sqrt(ewa_cov[1, 1]):.1f}$ px.

                        Samples: $\sigma_u = {math.sqrt(mc_cov[0, 0]):.1f}$ px, $\sigma_v = {math.sqrt(mc_cov[1, 1]):.1f}$ px.

                        Orange: the EWA ellipse at two standard deviations. Black: the same ellipse of the samples.
                        Gray dots: exact images of random points. Blue dot: the projected centre. Black dot: the sample mean.
                        The dashed gray ellipse is the EWA ellipse before your last drag.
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
    return ewa_c, ewa_cov, mc_c, mc_cov


@app.cell(hide_code=True)
def _(ewa_c, ewa_cov, gauss, mc_c, mc_cov, mo):
    _v = gauss.values
    _setup = camera_setup()
    _series = ewa_error_series(_v["x"], _v["z"], _v["s"], _setup["f"])
    _gap_u = 100.0 * (1.0 - math.sqrt(ewa_cov[0, 0] / mc_cov[0, 0]))
    _gap_v = 100.0 * (1.0 - math.sqrt(ewa_cov[1, 1] / mc_cov[1, 1]))
    _pred_u = 100.0 * (1.0 - 1.0 / math.sqrt(_series["var_u_ratio"]))
    _pred_v = 100.0 * (1.0 - 1.0 / math.sqrt(_series["var_v_ratio"]))
    _noise = 100.0 / math.sqrt(2.0 * _setup["samples"])
    mo.md(rf"""
    **Analogy.** A ruler laid against a curve at one point. Near the point it fits. Further away the curve bends away from the ruler.

    **Do.** Predict first, then drag to check:

    1. Drag the size $s$ down to its smallest value. Do the two ellipses still differ?
    2. Move the Gaussian far away, with $z$ near its largest value. What happens to the gap?
    3. Set $x$ to 0. Is the tangent exact on the optical axis?

    **Observe.** Now $s/z = {_v["s"] / _v["z"]:.3f}$. The EWA spread is {_gap_u:.1f} % too small along $u$
    and {_gap_v:.1f} % too small along $v$. The sample mean lies {mc_c[0] - ewa_c[0]:.1f} px further out than the projected centre.
    The second-order formulas of the second derivation give {_pred_u:.1f} %, {_pred_v:.1f} % and {_series["shift_u"]:.1f} px.
    Each sample spread itself carries about {_noise:.1f} % noise, from $1/\sqrt{{2n}}$ with $n$ = {_setup["samples"]:,} samples.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_projection = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_projection])
    return (check_projection,)


@app.cell(hide_code=True)
def _(check_projection, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_projection.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Blend the splats front to back

    Many splats cover one pixel. Which colour does the pixel get?
    Light from a splat reaches the camera only through the splats in front of it.
    So sort the splats by depth and follow the light from the front (T4).
    Splat $i$ takes the share $\alpha_i$ of the light that still arrives, the transmittance $T_i$:

    $$C = \sum_i \alpha_i\,c_i\,T_i,\qquad T_i = \prod_{k<i} (1 - \alpha_k),\qquad
      \alpha_i = o_i\,e^{-\frac{1}{2} d^\top \Sigma_{2D}^{-1} d}.$$

    Here $o_i$ is the peak opacity of splat $i$, and $d$ is the pixel offset from its centre.
    Section 1 gives $\Sigma_{2D}$. The ArtiFixer paper writes the same sum (Sec. 3, p. 3).
    gsplat runs it in
    [`RasterizeToPixels3DGSSerialBatchFwd.cu`](https://github.com/nerfstudio-project/gsplat/blob/512d366b67073d77ca099ede742683c165dfc23b/gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchFwd.cu#L246-L264).
    Below, the pixel lies $m$ standard deviations from all three centres, so $d^\top \Sigma_{2D}^{-1} d = m^2$.
    Nothing lies behind the three splats: the background is black.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    _s = splat_setup()
    blend = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"o_A &= \note{oa}{\tangle{oa}},\quad o_B = \note{ob}{\tangle{ob}},\quad o_C = \note{oc}{\tangle{oc}} \\[4pt]"
                r"\alpha_i &= o_i\, e^{-\frac{1}{2} m^2} \\[4pt]"
                rf"m &= \note{{mm}}{{\tangle{{m}}}},\quad z_A = \note{{za}}{{\tangle{{za}}}}\ \text{{m}},"
                rf"\quad z_B = {_s['z_b']:.1f}\ \text{{m}},\quad z_C = {_s['z_c']:.1f}\ \text{{m}}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 0.5, "min_value": 0.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
                "oa": {"value": 0.6, "min_value": 0.0, "max_value": _s["max_opacity"], "step": 0.01, "digits": 2, "color": WEIGHT},
                "ob": {"value": 0.5, "min_value": 0.0, "max_value": _s["max_opacity"], "step": 0.01, "digits": 2, "color": WEIGHT},
                "oc": {"value": 0.9, "min_value": 0.0, "max_value": _s["max_opacity"], "step": 0.01, "digits": 2, "color": WEIGHT},
                "za": {"value": 1.0, "min_value": 0.5, "max_value": 3.5, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={
                "mm": "pixel distance from the centres",
                "oa": "opacity of A",
                "ob": "opacity of B",
                "oc": "opacity of C",
                "za": "depth of splat A",
            },
            theme="light",
        )
    )
    return (blend,)


@app.cell(hide_code=True)
def _(ObservablePlot, blend, mo):
    _v, _v0 = blend.values, blend.committed_values
    pixel = blend_three(_v["oa"], _v["ob"], _v["oc"], _v["za"], _v["m"])
    _before = blend_three(_v0["oa"], _v0["ob"], _v0["oc"], _v0["za"], _v0["m"])
    _labels = ["in front"] + [f"{n} at {z:.2f} m" for n, z in zip(pixel["order"], pixel["depths"])]
    _bars = [{"label": lab, "w": float(w), "fill": css_rgb(c)}
             for lab, w, c in zip(_labels[1:], pixel["weights"], pixel["fills"])]
    _trans = [{"label": _labels[0], "T": 1.0}] + [{"label": lab, "T": float(t)} for lab, t in zip(_labels[1:], pixel["after"])]
    blend_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 40,
            x: { domain: labels, label: null, padding: 0.3 },
            y: { domain: [0, 1], grid: true, label: "weight (bars), light still passing (line)" },
            marks: [
                Plot.barY(bars, { x: "label", y: "w", fill: "fill" }),
                Plot.line(trans, { x: "label", y: "T", stroke: "#222222", strokeWidth: 2 }),
                Plot.dot(trans, { x: "label", y: "T", fill: "#222222", r: 4 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars, "trans": _trans, "labels": _labels},
        width=470,
        height=300,
    )

    def _swatch(c):
        return (f'<span style="display:inline-block;width:2.4em;height:1.3em;background:{css_rgb(c)};'
                'border:1px solid #888888;vertical-align:middle"></span>')

    mo.vstack(
        [
            blend,
            mo.hstack(
                [
                    blend_plot,
                    mo.md(
                        rf"""
                        Order from the front: {", ".join(pixel["order"])}.

                        Pixel colour {_swatch(pixel["color"])} RGB
                        ({pixel["color"][0]:.2f}, {pixel["color"][1]:.2f}, {pixel["color"][2]:.2f}).
                        Before your last drag: {_swatch(_before["color"])}

                        The weights $w_i = \alpha_i T_i$ sum to {pixel["weights"].sum():.4f}.
                        The light that passes all three is $T = {pixel["T"]:.4f}$.
                        So the opacity map of this pixel is $1 - T = {1.0 - pixel["T"]:.4f}$.

                        Bars: the weight of each splat, in its colour. Line: the light that still passes after each splat.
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
    return (pixel,)


@app.cell(hide_code=True)
def _(mo, pixel):
    _c, _s = gsplat_constants(), splat_setup()
    mo.md(rf"""
    **Analogy.** Three tinted glass panes in a row. The front pane takes its share of all the light. A back pane only colours what the front panes let through.

    **Do.** Predict first, then drag to check:

    1. Set all three opacities to 0.5 and $m$ to 0. What is $1 - T$?
    2. Drag $z_A$ from 1 m to 2.5 m. Which colour leads the pixel before and after?
    3. Drag $m$ up to 3. What happens to the opacity map?

    **Observe.** The weights sum to exactly $1 - T$, now {pixel["weights"].sum():.4f} (third derivation).
    The front splat {pixel["order"][0]} gets the weight {pixel["weights"][0]:.3f}, the back splat {pixel["order"][2]} only {pixel["weights"][2]:.3f}.
    Swap two splats of different colours, and the colour changes while $T$ stays.
    The value $1 - T$ is the opacity map. It is high where splats cover the pixel.
    It is near 0 where no camera saw the room.
    ArtiFixer reads this map to decide where to keep the render and where to start from noise (ArtiFixer paper, Sec. 4.1, p. 4).
    gsplat stops a pixel before $T$ falls to {_c["stop_transmittance"]:g}.
    With three splats of opacity at most {_s["max_opacity"]}, $T$ stays at or above {(1.0 - _s["max_opacity"]) ** 3:.2e}.
    So that stop never acts here.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_blend = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_blend])
    return (check_blend,)


@app.cell(hide_code=True)
def _(check_blend, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_blend.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the Jacobian and the EWA covariance": mo.md(r"""
            Why a tangent? The pinhole divides by $z$ (T2), and only a linear map keeps a Gaussian a Gaussian (T1).
            So replace the pinhole near the centre by its tangent (T3). The partial derivatives of $u = f x / z$ are

            $$\frac{\partial u}{\partial x} = \frac{f}{z},\qquad \frac{\partial u}{\partial y} = 0,\qquad
              \frac{\partial u}{\partial z} = -\frac{f x}{z^2}.$$

            The row of $v = f y / z$ follows the same way. These two rows are $J$.
            Why $J \Sigma J^\top$? Near the centre the image is $u_0 + J\,(p - \mu)$, a linear map of $p$.
            T1 then gives the covariance $J \Sigma J^\top$.
            A Gaussian in world coordinates first turns into camera coordinates with the rotation $W$.
            Then $\Sigma_{2D} = J W \Sigma W^\top J^\top$ (Kerbl et al. 2023, Sec. 4, Eq. 5).
            `test_jacobian_matches_central_differences` checks $J$ against central differences.
            """),
            "Derivation: the size of the EWA error": mo.md(r"""
            Why expand? The error of a tangent is of second order (T3). How large is it here?
            Write $p = \mu + s\,w$ with $w \sim \mathcal{N}(0, I)$, and set $r = s/z$ and $t = x/z$.
            Expand the division by the depth in powers of $r$:

            $$\frac{1}{z + s\,w_z} = \frac{1}{z}\left(1 - r\,w_z + r^2 w_z^2 - r^3 w_z^3 + \dots\right).$$

            Take expectations term by term, with $E[w_z^2] = 1$ and $E[w_z^4] = 3$:

            $$E[u] = \frac{f x}{z}\,(1 + r^2) + O(r^4),\qquad
              \frac{\operatorname{Var}[v]}{(J \Sigma J^\top)_{vv}} = 1 + 3 r^2 + O(r^4),$$

            $$\frac{\operatorname{Var}[u]}{(J \Sigma J^\top)_{uu}} = 1 + r^2\,\frac{3 + 8 t^2}{1 + t^2} + O(r^4).$$

            So the true centre lies further out by about $u_0\,r^2$, and the true spread is larger.
            The error grows with $(s/z)^2$: it matters for large Gaussians close to the camera.
            `test_ewa_error_matches_the_series` checks the three terms with a Gauss-Hermite rule.
            `test_ewa_matches_monte_carlo_for_a_small_gaussian` checks that the gap vanishes for a small Gaussian.
            """),
            "Derivation: the weights sum to 1 - T": mo.md(r"""
            Why look at the sum? If the weights summed to more than 1, a pixel could outshine its brightest splat.
            Start with $T_1 = 1$. Each splat keeps the share $1 - \alpha_i$ of the light (T4): $T_{i+1} = T_i\,(1 - \alpha_i)$.
            So each weight is a drop of the transmittance:

            $$w_i = \alpha_i\,T_i = T_i - T_{i+1}.$$

            The sum telescopes: $\sum_{i=1}^{n} w_i = T_1 - T_{n+1} = 1 - T$.
            Why does the order drop out for one colour? With one colour $c$, $C = c \sum_i w_i = c\,(1 - T)$.
            $T$ is a product, and a product ignores the order of its factors.
            With different colours the order changes the weights, and so the colour.
            `test_weights_sum_to_one_minus_transmittance` and `test_equal_colours_are_order_free` check both claims.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _p, _c, _m = plugin_defaults(), gsplat_constants(), measured()
    _no = {k: measured_summary(0.0, k) for k in ("psnr", "ssim", "absrel", "fit_s", "n_gaussians")}
    _yes = {k: measured_summary(0.1, k) for k in ("psnr", "ssim", "absrel", "fit_s", "n_gaussians")}
    _held = math.ceil(_m["frames"] / _m["test_every"])

    def _cell(d, fmt):
        return f"{d['mean']:{fmt}} ({d['min']:{fmt}} to {d['max']:{fmt}})"

    mo.md(rf"""
    ## 3. In real2sim2real

    The plugin `recon.gsplat` trains one splat for each captured scene, in metric world coordinates.
    Its `render` function calls the gsplat function `rasterization`
    ([`recon_gsplat.py`](../../real2sim2real/plugins/recon_gsplat.py)).
    That call runs both steps of this notebook on the GPU:

    | Step | Code in gsplat at commit 512d366 |
    |:---|:---|
    | Jacobian $J$ and $J \Sigma J^\top$ (section 1) | [`Utils.cuh`, lines 591 to 605](https://github.com/nerfstudio-project/gsplat/blob/512d366b67073d77ca099ede742683c165dfc23b/gsplat/cuda/include/Utils.cuh#L591-L605) |
    | Before $J$, gsplat clamps $x/z$ to the field of view plus {_c["fov_margin"]:.0%} of its half width | [`Utils.cuh`, lines 584 to 594](https://github.com/nerfstudio-project/gsplat/blob/512d366b67073d77ca099ede742683c165dfc23b/gsplat/cuda/include/Utils.cuh#L584-L594) |
    | $\alpha = \min({_c["max_alpha"]}, o\,e^{{-m^2/2}})$; gsplat skips a splat below $\alpha$ = 1/{round(1.0 / _c["min_alpha"])} | [`RasterizeToPixels3DGSDevice.cuh`, lines 44 to 55](https://github.com/nerfstudio-project/gsplat/blob/512d366b67073d77ca099ede742683c165dfc23b/gsplat/cuda/csrc/RasterizeToPixels3DGSDevice.cuh#L44-L55) |
    | Front-to-back blend (section 2); a pixel stops before $T$ falls to {_c["stop_transmittance"]:g} | [`RasterizeToPixels3DGSSerialBatchFwd.cu`, lines 246 to 264](https://github.com/nerfstudio-project/gsplat/blob/512d366b67073d77ca099ede742683c165dfc23b/gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchFwd.cu#L246-L264) |
    | Opacity map $1 - T$ | [same file, line 288](https://github.com/nerfstudio-project/gsplat/blob/512d366b67073d77ca099ede742683c165dfc23b/gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchFwd.cu#L288) |
    | Expected depth $\sum_i w_i z_i / (1 - T)$ | [`rendering.py`, lines 1066 to 1068](https://github.com/nerfstudio-project/gsplat/blob/512d366b67073d77ca099ede742683c165dfc23b/gsplat/rendering.py#L1066-L1068) |

    The defaults of the plugin are in [`plugins.yaml`](../../real2sim2real/plugins.yaml), line 67:

    | Parameter | Default | Meaning |
    |:---|:---|:---|
    | `steps` | {_p["steps"]:,} | Training steps, one random training image each |
    | `max_side` | {_p["max_side"]} | Longest image side in pixels |
    | `init_points` | {_p["init_points"]:,} | Start Gaussians, placed at sampled LiDAR depth pixels |
    | `depth_weight` | {_p["depth_weight"]} | Weight of the loss on the expected depth |
    | `test_every` | {_p["test_every"]} | Every {_p["test_every"]}th frame goes to the test set |
    | `sh_degree` | {_p["sh_degree"]} | Colour as spherical harmonics up to this degree |

    Each start Gaussian has the opacity {_p["start_opacity"]} (`init_from_depth` in [`recon_gsplat.py`](../../real2sim2real/plugins/recon_gsplat.py)).
    The depth loss compares the expected depth with the LiDAR depth (training loop of `run`).
    The expected depth uses the blend weights of section 2. So the depth loss trains the same weights as the colour.

    Measured on the synthetic tabletop: {_m["frames"]} frames of {_m["image"][0]} x {_m["image"][1]} px,
    {_m["steps"]:,} steps, {_held} held-out frames, one {_m["gpu"]}.
    Each cell gives the mean over {_no["psnr"]["n"]} seeds, with the lowest and the highest seed in brackets.

    | Metric on held-out frames | Depth weight {0.0:g} | Depth weight {_p["depth_weight"]:g} |
    |:---|:---|:---|
    | PSNR, dB | {_cell(_no["psnr"], ".2f")} | {_cell(_yes["psnr"], ".2f")} |
    | SSIM | {_cell(_no["ssim"], ".4f")} | {_cell(_yes["ssim"], ".4f")} |
    | Depth error, AbsRel | {_cell(_no["absrel"], ".4f")} | {_cell(_yes["absrel"], ".4f")} |
    | Training time, s | {_cell(_no["fit_s"], ".1f")} | {_cell(_yes["fit_s"], ".1f")} |
    | Gaussians at the end | {_no["n_gaussians"]["mean"]:,.0f} | {_yes["n_gaussians"]["mean"]:,.0f} |

    With the depth loss, the worst seed has the depth error {_yes["absrel"]["max"]:.4f}.
    Without it, the best seed has {_no["absrel"]["min"]:.4f}.
    The PSNR falls by {_no["psnr"]["mean"] - _yes["psnr"]["mean"]:.2f} dB on average.
    Source: [`recon_synthetic.json`](../../real2sim2real/results/recon_synthetic.json).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _q = teach_back_case()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A camera has $f$ = {_q["f"]:.0f} px. A Gaussian of size $s$ = {_q["s"]} m sits {_q["z"]} m deep and {_q["x"]} m to the side.
            A colleague says that the rasterizer draws its footprint exactly. What do you answer?
            Which way is the true centre off? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The rasterizer draws the EWA ellipse: the image of the tangent at the centre (T3, section 1).
            Here $s/z$ = {_q["s"] / _q["z"]:.3f}, so the error is of second order but visible.
            Monte Carlo puts the true spread along $u$ {_q["spread_gap"]:.1f} % above the EWA spread.
            The true centre lies {_q["shift"]:.1f} px further from the image centre.
            A small or far Gaussian has almost no gap.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first two derivations.
            Then read Kerbl et al., 3D Gaussian Splatting, SIGGRAPH 2023, Sec. 4.
            For the blend, reread section 2 and the third derivation.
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
