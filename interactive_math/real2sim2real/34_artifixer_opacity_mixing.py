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
def target():
    """The true value z_1 of one pixel: a mixture of two Gaussians, 'wall' at -1 and 'cupboard' at +1."""
    return {"mu": np.array([-1.0, 1.0]), "pi": np.array([0.6, 0.4]), "s": 0.25, "names": ("wall", "cupboard")}


@app.function
def target_mean():
    """Mean of the target mixture: sum of weight times mode."""
    tg = target()
    return float(tg["pi"] @ tg["mu"])


@app.function
def target_density(x):
    """Density of the target mixture at x."""
    tg = target()
    x = np.asarray(x, dtype=float)[..., None]
    comp = np.exp(-0.5 * ((x - tg["mu"]) / tg["s"]) ** 2) / (tg["s"] * math.sqrt(2.0 * math.pi))
    return (comp * tg["pi"]).sum(axis=-1)


@app.function
def joint_moments(o, e, seen):
    """Per mixture component k: means, variances and covariance of the pair (z_0, z_1).

    z_1 ~ N(mu_k, s^2). A seen pixel renders z_deg = z_1 + N(0, e^2); an empty pixel renders z_deg = 0.
    The source is z_0 = O z_deg + (1 - O) eps (ArtiFixer paper, Sec. A, eq. 3, p. 13).
    """
    tg = target()
    g = 1.0 if seen else 0.0
    s2 = tg["s"] ** 2
    ones = np.ones_like(tg["mu"])
    m0 = o * g * tg["mu"]
    v0 = ((o * g) ** 2 * (s2 + e * e) + (1.0 - o) ** 2) * ones
    return m0, tg["mu"].copy(), v0, s2 * ones, o * g * s2 * ones


@app.function
def velocity(z, t, o, e, seen):
    """The exact flow-matching field v(z, t) = E[z_1 - z_0 given z_t = z] of the toy.

    Inside component k, (z_t, z_1 - z_0) is a linear map of (z_0, z_1), so it is jointly Gaussian and its
    conditional mean is linear in z. Bayes rule weighs the components. A floor of 1e-12 on Var(z_t) keeps the
    case O = 1 with an empty render (z_0 = 0 for every sample) finite.
    """
    tg = target()
    m0, m1, v0, v1, c = joint_moments(o, e, seen)
    m_t = (1.0 - t) * m0 + t * m1
    var_t = (1.0 - t) ** 2 * v0 + t * t * v1 + 2.0 * t * (1.0 - t) * c + 1e-12
    cov_tu = (1.0 - t) * (c - v0) + t * (v1 - c)
    z = np.asarray(z, dtype=float)[..., None]
    logw = np.log(tg["pi"]) - 0.5 * np.log(var_t) - 0.5 * (z - m_t) ** 2 / var_t
    w = np.exp(logw - logw.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    return (w * ((m1 - m0) + cov_tu / var_t * (z - m_t))).sum(axis=-1)


@app.function
def draw(n, o, e, seen, seed):
    """n seeded pixels: true value z_1, render z_deg and the opacity-mixed source z_0."""
    tg = target()
    rng = np.random.default_rng(seed)
    k = rng.choice(2, size=n, p=tg["pi"])
    z1 = tg["mu"][k] + tg["s"] * rng.standard_normal(n)
    zdeg = z1 + e * rng.standard_normal(n) if seen else np.zeros(n)
    return z1, zdeg, o * zdeg + (1.0 - o) * rng.standard_normal(n)


@app.function
def euler(z0, o, e, seen, steps):
    """Integrate dz/dt = v(z, t) from t = 0 to 1 with `steps` Euler steps."""
    z, dt = np.array(z0, dtype=float), 1.0 / steps
    for i in range(steps):
        z = z + dt * velocity(z, i * dt, o, e, seen)
    return z


@app.function
def step_sigmas(n, shift=5.0, train_steps=1000):
    """Noise levels sigma = 1 - t of ArtiFixer's few-step sampler.

    create_denoising_step_list (pipeline_base.py lines 81-95) takes the indices of linspace(1000, 0, n + 1)[:-1]
    into the scheduler grid sigma_raw = 1 - j / 1000; the scheduler shifts them, sigma = s r / (1 + (s - 1) r)
    (schedulers/flow_match.py lines 54 and 68). The Wan pipelines use shift 5 (model_profiles.py line 10).
    """
    index = train_steps - np.linspace(train_steps, 0, int(n) + 1)[:-1].astype(np.int64)
    raw = 1.0 - index / train_steps
    return shift * raw / (1.0 + (shift - 1.0) * raw)


@app.function
def few_step(zdeg, o, e, seen, n, shift, seed):
    """ArtiFixer's few-step loop (pipeline_base.py lines 132-175) with the exact field of the toy.

    At each step: the clean estimate z_hat = z_t + sigma v(z_t, t). Before the last step, re-noise toward a fresh
    opacity-mixed draw: z = (1 - sigma') z_hat + sigma' (O z_deg + (1 - O) eps').
    """
    rng = np.random.default_rng(seed)
    sig = step_sigmas(n, shift)
    z = o * zdeg + (1.0 - o) * rng.standard_normal(len(zdeg))
    z_hat = z
    for i, s in enumerate(sig):
        z_hat = z + s * velocity(z, 1.0 - s, o, e, seen)
        if i + 1 < len(sig):
            fresh = o * zdeg + (1.0 - o) * rng.standard_normal(len(zdeg))
            z = (1.0 - sig[i + 1]) * z_hat + sig[i + 1] * fresh
    return z_hat


@app.function
def near_mode_share(z):
    """Share of samples within 2 spreads of a mode: a sharpness score of the generated pixel values."""
    tg = target()
    return float(np.mean(np.min(np.abs(np.asarray(z)[:, None] - tg["mu"]), axis=1) < 2.0 * tg["s"]))


@app.function
def target_quantiles(u):
    """Quantiles of the target mixture: its CDF on a fine grid (trapezoid sums), inverted by interpolation."""
    x = np.linspace(-4.0, 4.0, 80001)
    pdf = target_density(x)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(x))])
    return np.interp(u, cdf / cdf[-1], x)


@app.function
def w1_to_target(z):
    """Wasserstein-1 distance of a sample to the target: mean gap between sorted samples and target quantiles."""
    z = np.sort(np.asarray(z, dtype=float))
    return float(np.mean(np.abs(z - target_quantiles((np.arange(len(z)) + 0.5) / len(z)))))


@app.function
def histogram(z, lo=-2.5, hi=2.5, bins=40):
    """Rows for a density histogram (x1, x2, density)."""
    counts, edges = np.histogram(np.clip(z, lo, hi), bins=bins, range=(lo, hi))
    dens = counts / (len(z) * (edges[1] - edges[0]))
    return [{"x1": float(a), "x2": float(b), "d": float(d)} for a, b, d in zip(edges[:-1], edges[1:], dens)]


@app.function
def refine_defaults():
    """Settings of the real2sim2real plugin refine.artifixer and the upstream lines that hold them.

    Upstream: nv-tlabs/ArtiFixer at 753543c2b39090c54517b8ed59f7f7c72fffbd6d, model_eval/inference_args.py
    line 109 (num_inference_steps 4); model_training/model_profiles.py line 10 (flow shift 5).
    """
    return {"steps": 4, "shift": 5.0, "references": 12, "seed": 42, "frames_per_block": 7,
            "local_attn_size": 21, "sink_size": 7}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is ArtiFixer's opacity-mixed source $z_{0}$?",
         "$z_{0}$ = O $z_{\\mathrm{deg}}$ + (1 - O) eps: the latent of the render where the opacity O is high, Gaussian noise where it is low."),
        ("Why does starting from the render alone (O = 1 everywhere) fail in empty regions?",
         "The empty render is 0 for every sample, a Dirac mass. A deterministic flow maps it to one value: no variety."),
        ("Why does starting from pure noise (O = 0) lose consistency in seen regions?",
         "The source then carries no trace of the render, so the generated value is a fresh draw of the target."),
        ("What does a flow-matching network learn, in one formula?",
         "v(z, t) = E[$z_{1}$ - $z_{0}$ given $z_{t}$ = z]: the mean straight-line velocity of all pairs that pass through z at time t."),
        ("What does one step of ArtiFixer's few-step sampler do?",
         "Predict the clean value $z_{\\mathrm{hat}}$ = $z_{t}$ + sigma v($z_{t}$, t), then re-noise it toward a fresh opacity-mixed draw at the next sigma."),
        ("What does the max pool of the opacity map do before the mixing?",
         "It brings the map to the size of the latent grid. Each latent cell gets the largest opacity of its pixels."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Straight path, constant velocity",
         "The path $z_{t}$ = (1 - t) $z_{0}$ + t $z_{1}$ moves with the constant velocity $z_{1}$ - $z_{0}$."),
        ("T2", "Conditional mean minimizes squared error",
         "Among all functions of $z_{t}$ and t, the conditional mean of $z_{1}$ - $z_{0}$ given $z_{t}$ and t has the smallest "
         "expected squared error to $z_{1}$ - $z_{0}$."),
        ("T3", "Mixed source mean and variance",
         "For eps ~ N(0, 1), a fixed number a and a fixed o in [0, 1], o a + (1 - o) eps has mean o a and variance (1 - o)${}^{2}$."),
        ("T4", "Gaussian conditioning is linear",
         "For a jointly Gaussian pair (X, Y) with Var(X) > 0, the mean of Y given X = x is E[Y] + Cov(X, Y) / Var(X) (x - E[X])."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("V", "Closed-form velocity of the toy", ["T1", "T2", "T4"]),
        ("M", "Opacity mixing keeps and invents", ["T3", "V"]),
        ("F", "Few steps blur empty pixels", ["V"]),
        ("G", "Render where seen, generate elsewhere", ["M", "F"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "On the path $z_{t}$ = (1 - t) $z_{0}$ + t $z_{1}$, what is the velocity dz_t / dt?",
         "z₁ - z₀", ["z₁", "(1 - t) z₀", "zₜ / t"],
         "Differentiate in t: -$z_{0}$ + $z_{1}$. It does not depend on t, so every point of the path moves at the same speed. "
         "If this was new, read [Diffusion and flow matching](../learning/03_diffusion_flow.py), section 3. "
         "That notebook names the noise $x_{1}$ and the data $x_{0}$, the other way round."),
        ("footing", "A network predicts y from x and trains on squared error. What does it learn for one x?",
         "The mean of y at that x",
         ["The most frequent y at that x", "The median of y at that x", "One random y at that x"],
         "The mean minimizes the expected squared error; the median minimizes the absolute error. "
         "If this was new, read [Diffusion and flow matching](../learning/03_diffusion_flow.py), section 3."),
        ("footing", "X and Y are jointly Gaussian, Var(X) = 4, Cov(X, Y) = 2. How far does the mean of Y move per unit of X?",
         "0.5", ["2", "0.25", "1"],
         "Cov(X, Y) / Var(X) = 2 / 4 = 0.5. The answer 2 forgets to divide by the variance. "
         "If this was new, read [The Schur complement](../math_for_robotics/05_schur_complement.py), section 2."),
        (1, "An empty pixel (render 0) gets O = 1. What do the generated samples look like?",
         "All the same value", ["A spread like the target", "Half wall, half cupboard", "All exactly 0"],
         "The source is 0 for every sample (T3 with variance 0). A deterministic flow maps one start to one end. "
         "The toy lands on the target mean, not on 0, since the flow still moves the start."),
        (1, "A seen pixel has a good render. You lower its O from 0.9 to 0. What happens to its error against the truth?",
         "It grows about tenfold", ["It stays the same", "It halves", "It drops to 0"],
         "With O = 0 the source forgets the render, so the flow draws a fresh value from the target. "
         "The error grows to the gap between two random draws."),
        (2, "One step from t = 0 on an empty pixel with O < 1. Where do all samples land?",
         "On the mean of the target", ["On the nearest mode", "Spread over both modes", "On the render value 0"],
         "One step returns $z_{\\mathrm{hat}}$ = E[$z_{1}$ given $z_{0}$]. In an empty pixel $z_{0}$ says nothing about $z_{1}$, so $z_{\\mathrm{hat}}$ is the target mean (T2)."),
        (2, "The code default is 4 steps with shift 5. At which time t does the last step start?",
         "t = 0.375", ["t = 0.75", "t = 0.25", "t = 0.9375"],
         "The raw levels are 1, 0.75, 0.5, 0.25. The shift maps 0.25 to 5 * 0.25 / (1 + 4 * 0.25) = 0.625, "
         "so t = 1 - 0.625. The answer 0.75 forgets the shift."),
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
def test_velocity_matches_a_binned_regression():
    # What a network trained with squared error converges to (T2): the mean of z_1 - z_0 among pairs with nearly
    # the same z_t. 400,000 seeded pairs, 30 bins of z_t between its 2 % and 98 % quantiles (about 12,800 per bin).
    # In each bin the mean of (z_1 - z_0) - v(z_t) must be 0. The tolerance is 6 standard errors of that mean:
    # a correct field fails one of the 60 bins with a probability below 60 * 2e-9 = 1.2e-7 (normal tail, union bound).
    for seen, o, e, t in [(False, 0.3, 0.1, 0.5), (True, 0.7, 0.2, 0.3)]:
        z1, _, z0 = draw(400_000, o, e, seen, seed=5)
        zt, u = (1.0 - t) * z0 + t * z1, z1 - z0
        rest = u - velocity(zt, t, o, e, seen)
        edges = np.quantile(zt, np.linspace(0.02, 0.98, 31))
        index = np.digitize(zt, edges) - 1
        for b in range(30):
            r = rest[index == b]
            assert abs(r.mean()) < 6.0 * r.std() / math.sqrt(len(r))


@app.function
def test_euler_transports_the_source_to_the_target():
    # In one dimension the flow keeps the order of the samples, so source quantile u lands on target quantile u.
    # Deterministic: 400 even normal quantiles of (1 - O) eps, from a grid CDF. 1,600 Euler steps leave a largest
    # quantile error of about 0.005; 400 steps leave about 0.02. Euler has order 1: the ratio is near 4.
    u = (np.arange(400) + 0.5) / 400
    x = np.linspace(-8.0, 8.0, 160001)
    pdf = np.exp(-0.5 * x * x)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(x))])
    z0 = 0.6 * np.interp(u, cdf / cdf[-1], x)
    err_fine = np.abs(euler(z0, 0.4, 0.0, False, 1600) - target_quantiles(u)).max()
    err_coarse = np.abs(euler(z0, 0.4, 0.0, False, 400) - target_quantiles(u)).max()
    assert err_fine < 0.01
    assert 3.0 < err_coarse / err_fine < 5.0


@app.function
def test_full_opacity_limits():
    # O = 1 with an exact render: z_0 = z_1, so v = 0 and the flow is the identity.
    z1, zdeg, z0 = draw(1000, 1.0, 0.0, True, seed=3)
    assert np.array_equal(z0, z1) and np.abs(euler(z0, 1.0, 0.0, True, 50) - z1).max() < 1e-12
    # O = 1 with an empty render: every sample starts at 0 and ends on the target mean. Euler is exact here:
    # the path z_t = t * mean has the constant field mean.
    out = euler(np.zeros(500), 1.0, 0.1, False, 20)
    assert np.abs(out - target_mean()).max() < 1e-7  # the variance floor 1e-12 of velocity() leaves about 3e-9


@app.function
def test_mixed_source_moments():
    # T3 by Monte Carlo: 400,000 seeded draws of o a + (1 - o) eps for o = 0.3, a = 1.5. The standard error of the
    # mean is 0.7 / 632 = 0.0011, of the variance about 0.49 * sqrt(2 / 400,000) = 0.0011. Tolerances of 0.006 are
    # more than 5 standard errors: a false failure has a probability below 1e-6.
    rng = np.random.default_rng(9)
    o, a = 0.3, 1.5
    z = o * a + (1.0 - o) * rng.standard_normal(400_000)
    assert abs(z.mean() - o * a) < 0.006 and abs(z.var() - (1.0 - o) ** 2) < 0.006


@app.function
def test_step_list_matches_the_closed_form():
    # 4 steps: raw levels 1, 3/4, 1/2, 1/4; shift 5 gives 5 r / (1 + 4 r) = 1, 15/16, 5/6, 5/8 (exact fractions).
    assert np.allclose(step_sigmas(4, 5.0), [1.0, 15.0 / 16.0, 5.0 / 6.0, 5.0 / 8.0], atol=1e-15)
    assert np.allclose(step_sigmas(1, 5.0), [1.0]) and np.allclose(step_sigmas(2, 1.0), [1.0, 0.5])


@app.function
def test_one_step_returns_the_posterior_mean():
    # One step from t = 0 gives z_hat = z_0 + v(z_0, 0) = E[z_1 given z_0]. For an empty pixel z_0 is independent
    # of z_1, so every sample lands on the target mean. Deterministic up to rounding.
    _, zdeg, _ = draw(2000, 0.3, 0.1, False, seed=4)
    assert np.abs(few_step(zdeg, 0.3, 0.1, False, 1, 5.0, seed=6) - target_mean()).max() < 1e-9


@app.function
def test_quiz_answers():
    # Footing: Cov / Var = 2 / 4. Section 2: the last of 4 steps starts at t = 1 - 0.625 = 0.375.
    assert abs(2.0 / 4.0 - 0.5) < 1e-15
    assert abs(1.0 - step_sigmas(4, 5.0)[-1] - 0.375) < 1e-12
    # Section 1: O = 1 on an empty pixel gives one value; a seen pixel at O = 0 has about ten times the error of O = 0.9.
    out = euler(draw(2000, 1.0, 0.1, False, seed=1)[2], 1.0, 0.1, False, 60)
    assert out.std() < 1e-9
    errs = []
    for o in (0.9, 0.0):
        z1, _, z0 = draw(2000, o, 0.1, True, seed=1)
        errs.append(float(np.mean(np.abs(euler(z0, o, 0.1, True, 60) - z1))))
    assert 7.0 < errs[1] / errs[0] < 14.0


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
    # Flow matching from an opacity-mixed source: keep the seen, fill the empty

    A splat renders a room well where the capture saw it, and renders nothing elsewhere.
    A generator should keep the good pixels and invent plausible content only in the empty parts.
    ArtiFixer starts the generation from the render where the opacity is high.
    Where the opacity is low, it starts from noise.
    [`33_sparse_views.py`](33_sparse_views.py) shows where the opacity map has holes.
    [`30_gaussian_splatting.py`](30_gaussian_splatting.py), section 2, shows how a splat renders it.

    | Where this idea lives in the repository | File |
    |---|---|
    | The real2sim2real chain: capture, poses, splat, simulation | [`real2sim2real/README.md`](../../real2sim2real/README.md) |
    | COLMAP scene folders for 3DGRUT and ArtiFixer | [`real2sim2real/plugins/artifixer_scene.py`](../../real2sim2real/plugins/artifixer_scene.py) |
    | Flow matching lesson with a trained model | [`fundamentals/flow_matching/README.md`](../../fundamentals/flow_matching/README.md) |

    Notation: $z_1$ is the true value of one latent pixel and $z_{\text{deg}}$ its render.
    $O$ is the opacity and $z_0$ the start of the generation. This follows the ArtiFixer paper, Sec. A.
    The paper: de Lutio et al., "ArtiFixer", SIGGRAPH 2026,
    [PDF](https://research.nvidia.com/labs/sil/projects/artifixer/assets/paper.pdf).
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
    ## 1. The mixed source: keep the render, invent the rest

    Flow matching moves a start value $z_0$ along a straight path to a target $z_1$ (T1).
    A network learns the mean velocity of all paths through a point, $v(z, t) = E[z_1 - z_0 \text{ given } z_t = z]$ (T2).
    Most generators start from pure noise. Then the start knows nothing about the render.
    Starting from the render alone fails too: an empty render is the same 0 for every sample.
    ArtiFixer mixes the two by the rendered opacity $O$ (ArtiFixer paper, Sec. 4.1, p. 4, and Sec. A, eq. 3 and 4, p. 13):

    $$z_0 = O\, z_{\text{deg}} + (1 - O)\,\epsilon, \qquad z_t = (1 - t)\, z_0 + t\, z_1.$$

    In code this is one line, `latents = condition * opacity_for_mixing + noise * (1 - opacity_for_mixing)`
    ([`pipeline_base.py` line 741](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/pipeline/pipeline_base.py#L704-L748)).
    The network never sees the render as a separate input. The render reaches it only through $z_0$
    ([`wan_kv_cache_pipeline.py` lines 318 to 347](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/pipeline/wan_kv_cache_pipeline.py#L318-L347)).

    The toy has one latent pixel. Its true value is "wall" near $-1$ or "cupboard" near $+1$.
    A seen pixel renders $z_1$ plus a small error. An empty pixel renders 0.
    For this toy, $v$ has a closed form (T4 inside each mode, Bayes rule across modes). It stands in for a perfectly trained network.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    mixing = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{seen pixel:}\ \ O &= \note{os}{\tangle{os}},\ \ "
                r"z_{\text{deg}} = z_1 + \mathcal{N}(0,\ \note{ee}{\tangle{e}}^2) \\[4pt]"
                r"\text{empty pixel:}\ \ O &= \note{oe}{\tangle{oe}},\ \ z_{\text{deg}} = 0"
                r"\end{aligned}"
            ),
            parameters={
                "os": {"value": 0.9, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "e": {"value": 0.10, "min_value": 0.0, "max_value": 1.0, "step": 0.02, "digits": 2, "color": UNCERTAINTY},
                "oe": {"value": 0.1, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "os": "opacity where the capture saw the room",
                "ee": "error of the render",
                "oe": "opacity where the render is empty",
            },
            theme="light",
        )
    )
    return (mixing,)


@app.function
def flow_steps():
    """Euler steps of the many-step reference solution in the UI."""
    return 60


@app.cell(hide_code=True)
def _(ObservablePlot, mixing, mo):
    _v, _v0 = mixing.values, mixing.committed_values
    _z1, _, _z0 = draw(1500, _v["os"], _v["e"], True, seed=1)
    seen_out = euler(_z0, _v["os"], _v["e"], True, flow_steps())
    _, _, _e0 = draw(1500, _v["oe"], 0.0, False, seed=2)
    empty_out = euler(_e0, _v["oe"], 0.0, False, flow_steps())
    _, _, _b0 = draw(1500, _v0["oe"], 0.0, False, seed=2)
    _empty_before = euler(_b0, _v0["oe"], 0.0, False, flow_steps())
    seen_err = float(np.mean(np.abs(seen_out - _z1)))
    _xs = np.linspace(-2.5, 2.5, 201)
    scatter_plot = ObservablePlot(
        """
        Plot.plot({
            width, aspectRatio: 1,
            x: { domain: [-2.2, 2.2], label: "true value z₁" },
            y: { domain: [-2.2, 2.2], grid: true, label: "generated value" },
            marks: [
                Plot.frame({ stroke: "#dddddd" }),
                Plot.line([{x: -2.2, y: -2.2}, {x: 2.2, y: 2.2}], { x: "x", y: "y", stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.dot(pts, { x: "x", y: "y", r: 2, fill: "#246bce", fillOpacity: 0.5, clip: true }),
            ],
        })
        """,
        variables={"pts": [{"x": float(a), "y": float(b)} for a, b in zip(_z1[:400], seen_out[:400])]},
        width=320,
        height=320,
    )
    hist_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-2.5, 2.5], label: "generated value of the empty pixel" },
            y: { grid: true, label: "density" },
            marks: [
                Plot.rectY(bins, { x1: "x1", x2: "x2", y: "d", fill: "#246bce", fillOpacity: 0.45 }),
                Plot.line(before, { x: "x", y: "d", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(dens, { x: "x", y: "d", stroke: "#147a68", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "bins": histogram(empty_out),
            "before": [{"x": (r["x1"] + r["x2"]) / 2, "d": r["d"]} for r in histogram(_empty_before)],
            "dens": [{"x": float(a), "d": float(b)} for a, b in zip(_xs, target_density(_xs))],
        },
        width=360,
        height=320,
    )
    mo.vstack(
        [
            mixing,
            mo.hstack([scatter_plot, hist_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left, seen pixel: each dot is one true value and its generated value. Dots on the dashed diagonal keep the truth.
                The mean error is ${seen_err:.3f}$. Right, empty pixel: blue bars are the generated values,
                the teal curve is the target density. The dashed gray line shows the bars before your last drag.
                {flow_steps()} Euler steps integrate the exact field.
                """
            ),
        ],
        gap=0.6,
    )
    return empty_out, seen_err


@app.cell(hide_code=True)
def _(empty_out, mixing, mo, seen_err):
    _v = mixing.values
    _z1, _, _z0 = draw(1500, 0.0, _v["e"], True, seed=1)
    _err_noise = float(np.mean(np.abs(euler(_z0, 0.0, _v["e"], True, flow_steps()) - _z1)))
    mo.md(rf"""
    **Analogy.** A restorer fills the holes of a torn photo. Where the photo survives, she copies it.
    Where it is gone, she paints something that fits. She never paints over the parts that survived.

    **Do.** Predict first, then drag to check:

    1. Set the empty pixel to $O = 1$. What do the bars do?
    2. Set the seen pixel to $O = 0$. Do the dots stay on the diagonal?
    3. Raise the render error $e$ with the seen pixel at $O = 0.9$. When do the dots leave the diagonal?

    **Observe.** The seen pixel keeps its truth with mean error ${seen_err:.3f}$; from pure noise ($O = 0$) the error is ${_err_noise:.3f}$.
    The empty pixel has the spread ${float(np.std(empty_out)):.2f}$ (target ${float(np.sqrt(target()["pi"] @ (target()["mu"] ** 2 + target()["s"] ** 2) - target_mean() ** 2)):.2f}$).
    {near_mode_share(empty_out) * 100:.0f} % of its samples lie near a mode.
    At $O = 1$ the empty source is a single point, the paper's "Dirac mass at zero" (Sec. 4.1, p. 4).
    The flow then sends every sample to one value, the target mean ${target_mean():.2f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_mixing = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_mixing])
    return (check_mixing,)


@app.cell(hide_code=True)
def _(check_mixing, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_mixing.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Few steps: fast, but blurry where nothing was seen

    Section 1 used many small steps. ArtiFixer takes only a few.
    How does it jump far in one step? From $z_t$ it predicts the clean value at once.
    Along a straight path (T1), $z_1 = z_t + (1 - t)(z_1 - z_0)$. So the best guess is $\hat z_1 = z_t + (1 - t)\, v(z_t, t)$.
    Before the next step it re-noises $\hat z_1$ toward a fresh opacity-mixed draw $z_0'$, with $\sigma = 1 - t$:

    $$\hat z_1 = z_t + (1 - t)\, v(z_t, t), \qquad z_{t'} = (1 - \sigma')\, \hat z_1 + \sigma' z_0'.$$

    This is the loop `run_chunk_denoise_loop`
    ([`pipeline_base.py` lines 132 to 175](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/pipeline/pipeline_base.py#L132-L175)).
    The noise levels $\sigma = 1 - t$ come from `create_denoising_step_list`
    ([lines 81 to 95](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/pipeline/pipeline_base.py#L81-L95))
    and the shift of the scheduler
    ([`flow_match.py` line 68](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/schedulers/flow_match.py#L68)).
    The raw levels $r$ step evenly down from 1. The shift $s$ moves them toward 1, the noisy end.

    The toy uses the exact field of section 1, a perfect teacher. ArtiFixer's own few-step model is a student.
    Distribution matching distillation trains it to match the teacher's distribution in 4 steps (ArtiFixer paper, Sec. 4.2, p. 5).
    So the toy shows the blur that the distillation must remove.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    steps = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\sigma &= \frac{s\, r}{1 + (s - 1)\, r},\quad s = \note{ss}{\tangle{shift}} \\[4pt]"
                r"K &= \note{kk}{\tangle{k}}\ \text{steps},\quad O_{\text{empty}} = \note{oo}{\tangle{oe}}"
                r"\end{aligned}"
            ),
            parameters={
                "shift": {"value": 5.0, "min_value": 1.0, "max_value": 10.0, "step": 0.5, "digits": 1, "color": MODEL},
                "k": {"value": 4, "min_value": 1, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
                "oe": {"value": 0.1, "min_value": 0.0, "max_value": 0.95, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "ss": "shift: pushes steps toward high noise",
                "kk": "number of network calls",
                "oo": "opacity where the render is empty",
            },
            theme="light",
        )
    )
    return (steps,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, steps):
    _v, _v0 = steps.values, steps.committed_values
    _k, _shift, _oe = int(_v["k"]), _v["shift"], _v["oe"]
    _, _zdeg_e, _ = draw(1500, _oe, 0.0, False, seed=2)
    _z1_s, _zdeg_s, _ = draw(1500, 0.9, 0.1, True, seed=1)
    _curve = []
    for _n in range(1, 9):
        _out_e = few_step(_zdeg_e, _oe, 0.0, False, _n, _shift, seed=7)
        _out_s = few_step(_zdeg_s, 0.9, 0.1, True, _n, _shift, seed=7)
        _curve.append({"k": _n, "empty": w1_to_target(_out_e), "seen": float(np.mean(np.abs(_out_s - _z1_s)))})
    few_out = few_step(_zdeg_e, _oe, 0.0, False, _k, _shift, seed=7)
    _many = euler(draw(1500, _oe, 0.0, False, seed=2)[2], _oe, 0.0, False, flow_steps())
    _rows = [{"k": r["k"], "d": r["empty"], "curve": "empty pixel: distance to target"} for r in _curve]
    _rows += [{"k": r["k"], "d": r["seen"], "curve": "seen pixel: error to truth"} for r in _curve]
    sigmas_now = step_sigmas(_k, _shift)
    _xs = np.linspace(-2.5, 2.5, 201)
    few_hist = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-2.5, 2.5], label: "generated value of the empty pixel" },
            y: { grid: true, label: "density" },
            marks: [
                Plot.rectY(bins, { x1: "x1", x2: "x2", y: "d", fill: "#246bce", fillOpacity: 0.45 }),
                Plot.line(many, { x: "x", y: "d", stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.line(dens, { x: "x", y: "d", stroke: "#147a68", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "bins": histogram(few_out),
            "many": [{"x": (r["x1"] + r["x2"]) / 2, "d": r["d"]} for r in histogram(_many)],
            "dens": [{"x": float(a), "d": float(b)} for a, b in zip(_xs, target_density(_xs))],
        },
        width=340,
        height=300,
    )
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "steps K", ticks: 8 },
            y: { grid: true, label: "distance [latent units]" },
            color: { legend: true, domain: ["empty pixel: distance to target", "seen pixel: error to truth"],
                     range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.line(rows, { x: "k", y: "d", stroke: "curve", strokeWidth: 2 }),
                Plot.dot(rows, { x: "k", y: "d", fill: "curve", r: 3 }),
                Plot.ruleX([k], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"rows": _rows, "k": _k},
        width=340,
        height=300,
    )
    few_w1 = w1_to_target(few_out)
    mo.vstack(
        [
            steps,
            mo.hstack([few_hist, curve_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the empty pixel after {_k} steps (blue bars), the {flow_steps()}-step Euler solution (dashed) and the target (teal).
                Right: two scores for 1 to 8 steps. Orange is the distance of the empty pixel's samples to the target (Wasserstein-1).
                Blue is the mean error of a seen pixel ($O = 0.9$) to its truth. The noise levels now are
                $\sigma = {", ".join(f"{s:.3f}" for s in sigmas_now)}$.
                """
            ),
        ],
        gap=0.6,
    )
    return few_out, few_w1, sigmas_now


@app.cell(hide_code=True)
def _(few_out, few_w1, mo, sigmas_now, steps):
    _v = steps.values
    _, _zdeg, _ = draw(1500, _v["oe"], 0.0, False, seed=2)
    _one = few_step(_zdeg, _v["oe"], 0.0, False, 1, _v["shift"], seed=7)
    mo.md(rf"""
    **Analogy.** Sketch a face in four quick strokes. The outline is right at once.
    The fine features need more strokes, and in one stroke you draw an average face.

    **Do.** Predict first, then drag to check:

    1. Set $K = 1$. Where do all empty-pixel samples land?
    2. Raise $K$ step by step. Which curve moves, and which stays flat?
    3. Set the shift to 1. Do the noise levels spread more evenly? What happens to the blur?

    **Observe.** With $K = {int(_v["k"])}$ the last step starts at $t = {1.0 - sigmas_now[-1]:.3f}$.
    The empty pixel has the spread ${float(np.std(few_out)):.2f}$, distance ${few_w1:.3f}$ to the target,
    and {near_mode_share(few_out) * 100:.0f} % of its samples near a mode.
    With one step every sample lands on ${float(_one.mean()):.2f}$, the target mean.
    That is the clean estimate of a pixel whose start says nothing.
    The seen pixel stays close to its truth for every $K$. The paper reports the same pattern: fewer steps cost
    sharpness mostly in empty areas (Sec. B, p. 13; Fig. 11, p. 14). Its Table 7 (p. 13) lists the frame rates for 1 to 4 steps.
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
    mo.accordion(
        {
            "Derivation: the velocity field of the toy": mo.md(r"""
            Why a closed form? It replaces a trained network, so the toy shows the method and not a training error.
            Fix one mode $k$ of the target. Then $z_1 \sim \mathcal{N}(\mu_k, s^2)$, and the render adds independent noise.
            So $(z_0, z_1)$ is jointly Gaussian, with $\operatorname{Cov}(z_0, z_1) = O\, g\, s^2$ ($g = 1$ seen, $g = 0$ empty).
            Why look at $(z_t, u)$ with $u = z_1 - z_0$? Both are linear in $(z_0, z_1)$, so they are jointly Gaussian too.
            T4 gives $E[u \text{ given } z_t, k] = E[u] + \dfrac{\operatorname{Cov}(z_t, u)}{\operatorname{Var}(z_t)}\,(z_t - E[z_t])$.
            Across modes, Bayes rule weighs each mode by $\pi_k\, \mathcal{N}(z_t;\, E[z_t], \operatorname{Var}(z_t))$.
            The sum of weight times conditional mean is $v(z_t, t)$ (T2).
            The test `test_velocity_matches_a_binned_regression` compares it with 400,000 sampled pairs.
            """),
            "Derivation: why $O = 1$ on an empty pixel gives one value": mo.md(r"""
            Why does variety vanish? With $O = 1$ and $z_{\text{deg}} = 0$, T3 gives a source with mean 0 and variance 0.
            Every sample starts at the same point. The flow is an ordinary differential equation, so one start has one end.
            Which end? At $t = 0$ the start says nothing about $z_1$, so $v = E[z_1] - 0$.
            Then $z_t = t\, z_1$ exactly, and $v = z_t / t$ keeps the path on the line $t\, E[z_1]$.
            The end is the target mean. The test `test_full_opacity_limits` checks it.
            """),
            "Derivation: the clean estimate of one step": mo.md(r"""
            Why can one step jump to the end? On a straight path (T1), $z_1 = z_t + (1 - t)(z_1 - z_0)$ holds exactly.
            Take the conditional mean given $z_t$ on both sides:
            $E[z_1 \text{ given } z_t] = z_t + (1 - t)\, v(z_t, t)$.
            So $\hat z_1$ is the posterior mean of the clean value. Where $z_t$ says little, this mean is an average of the modes.
            The code writes the same step as `sample + model_output * (sigma_ - sigma)` with `sigma_ = 0`
            ([`flow_match.py` lines 86 to 96](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/schedulers/flow_match.py#L86-L96)).
            Its model output is the velocity of noise minus sample, the opposite sign of $v$.
            The test `test_one_step_returns_the_posterior_mean` checks the case $t = 0$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _d = refine_defaults()
    mo.md(rf"""
    ## 3. In real2sim2real

    The stage after the splat is the plugin `refine.artifixer`. It runs ArtiFixer on renders of the splat.
    It uses the published 1.3B checkpoint `artifixer-1.3b.pt` with the base model `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`.

    | Setting | Value | Upstream source at commit 753543c |
    |---|---|---|
    | denoising steps $K$ | {_d["steps"]} | [`model_eval/inference_args.py` line 109](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_eval/inference_args.py#L109) |
    | shift $s$ of the noise levels | {_d["shift"]:.0f} | [`model_training/model_profiles.py` line 10](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/model_profiles.py#L10) |
    | opacity mixing of the source | $z_0 = O z_{{\text{{deg}}}} + (1 - O)\epsilon$ | [`pipeline_base.py` lines 704 to 748](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/pipeline/pipeline_base.py#L704-L748) |
    | reference views | {_d["references"]} | paper Sec. 4.1, p. 5: 0 to 12 in training |
    | seed of the noise | {_d["seed"]} | plugin setting |

    Before the mixing, the code max-pools the opacity map to the latent grid
    ([lines 721 to 728](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/pipeline/pipeline_base.py#L721-L728)).
    The opacity of a latent cell is the largest opacity of its pixels. A cell with one fully opaque pixel gets no noise.
    The plugin keeps $K$ = {_d["steps"]}. Section 2 shows why fewer steps would blur the empty parts of the image.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A colleague wants to start ArtiFixer from the render everywhere, without noise.
            "The render is our best guess, why add noise?" What happens in the parts of the room that nobody filmed?
            And what goes wrong if you start from pure noise instead? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Without noise, an empty part of the render is the same 0 for every sample (T3 with $O = 1$).
            The flow maps one start to one end, so every unseen wall gets the same average value: no plausible detail.
            From pure noise ($O = 0$), the start forgets the render. The generated room then looks plausible
            but no longer matches what the capture saw. Opacity mixing keeps the render where $O$ is high.
            Where $O$ is low, it gives the generator noise to shape.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the second derivation.
            Then read the ArtiFixer paper, Sec. 4.1 "Opacity mixing" (p. 4) and Sec. A (p. 13).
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
