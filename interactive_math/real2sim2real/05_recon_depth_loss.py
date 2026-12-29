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
    """Measured numbers of the benchmark. The comment beside each value names its results file and key."""
    return {
        "frames": 48,  # results/recon_synthetic.json frames
        "width": 640,  # results/recon_synthetic.json image[0]
        "height": 480,  # results/recon_synthetic.json image[1]
        "steps": 7000,  # results/recon_synthetic.json steps
        "test_every": 8,  # results/recon_synthetic.json test_rule "every 8th frame held out"
        "psnr": {0.0: 35.4507, 0.1: 35.1474},  # by_depth_weight["0"|"0.1"].psnr_mean.mean
        "psnr_ci": {0.0: 0.3062, 0.1: 0.3044},  # by_depth_weight[...].psnr_mean.ci95_half
        "ssim": {0.0: 0.92801, 0.1: 0.93226},  # by_depth_weight[...].ssim_mean.mean
        "absrel": {0.0: 0.030440, 0.1: 0.016807},  # by_depth_weight[...].depth_absrel_mean.mean
        "absrel_ci": {0.0: 0.000444, 0.1: 0.000478},  # by_depth_weight[...].depth_absrel_mean.ci95_half
        "fit_s": {0.0: 80.92, 0.1: 105.12},  # by_depth_weight[...].fit_seconds.mean
        "psnr_seeds": {0.0: [35.6621, 35.5150, 35.6338, 34.9918],  # by_depth_weight["0"].psnr_mean.values
                       0.1: [35.2511, 35.2234, 35.4159, 34.6994]},  # by_depth_weight["0.1"].psnr_mean.values
        "absrel_seeds": {0.0: [0.030701, 0.029793, 0.030466, 0.030800],  # ["0"].depth_absrel_mean.values
                         0.1: [0.016611, 0.016630, 0.017530, 0.016457]},  # ["0.1"].depth_absrel_mean.values
        "kitchen_psnr": 19.003,  # results/public_scan_kitchen.json stages["recon.gsplat"].result.psnr_mean
        "kitchen_ssim": 0.6741,  # results/public_scan_kitchen.json stages["recon.gsplat"].result.ssim_mean
        "kitchen_absrel": 0.0808,  # results/public_scan_kitchen.json stages["recon.gsplat"].result.depth_absrel_mean
        "kitchen_gaussians": 886_298,  # results/public_scan_kitchen.json stages["recon.gsplat"].result.n_gaussians
        "kitchen_registered": 24,  # results/public_scan_kitchen.json stages["poses.colmap"].result.registered
    }


@app.function
def settings():
    """Settings in the code (not measurements), each with its place."""
    return {
        "l1_weight": 0.8,  # plugins/recon_gsplat.py, run
        "ssim_weight": 0.2,  # plugins/recon_gsplat.py, run
        "depth_weight": 0.1,  # plugins.yaml, recon.gsplat defaults
        "kitchen_depth_weight": 0.05,  # experiments/public_scan.py, main
        "sh_degree": 3,  # plugins/recon_gsplat.py, run
        "mse_floor": 1e-12,  # plugins/recon_gsplat.py, run
        "z95": 1.96,  # experiments/recon_sweep.py, ci95
    }


@app.function
def psnr_from_mse(mse):
    """PSNR in dB for colours in [0, 1], as run in recon_gsplat.py computes it (MSE floored at 1e-12)."""
    return -10.0 * math.log10(max(float(mse), settings()["mse_floor"]))


@app.function
def psnr_of_noise(sigma):
    """PSNR of a picture whose pixels carry noise with standard deviation sigma: MSE = sigma^2."""
    return psnr_from_mse(sigma * sigma)


@app.function
def rmse_from_psnr(psnr):
    """The RMSE that gives this PSNR: 10^(-PSNR / 20)."""
    return 10.0 ** (-psnr / 20.0)


@app.function
def simulated_psnr(sigma, n=20_000, seed=0):
    """PSNR of a seeded random picture plus noise sigma, clamped to [0, 1] as the plugin clamps (test loop of run in recon_gsplat.py)."""
    rng = np.random.default_rng(seed)
    photo = rng.uniform(0.1, 0.9, n)
    render = np.clip(photo + rng.normal(0.0, sigma, n), 0.0, 1.0)
    return psnr_from_mse(np.mean((render - photo) ** 2))


@app.function
def absrel(d_hat, d):
    """Depth AbsRel over valid pixels (d > 0): mean |d_hat - d| / d, as run in recon_gsplat.py."""
    d_hat, d = np.asarray(d_hat, float), np.asarray(d, float)
    ok = d > 0
    return float(np.mean(np.abs(d_hat[ok] - d[ok]) / d[ok]))


@app.function
def toy_minimizer(p, q, w, a=1.0, b=1.0):
    """Minimizer of a (x - p)^2 + w b (x - q)^2: the weighted mean (a p + w b q) / (a + w b)."""
    return (a * p + w * b * q) / (a + w * b)


@app.function
def toy_errors(p, q, w):
    """(photo error, depth error) at the minimizer, with a = b = 1: (x* - p)^2 and (x* - q)^2."""
    x = toy_minimizer(p, q, w)
    return (x - p) ** 2, (x - q) ** 2


@app.function
def split_counts(n, every):
    """(test frames, train frames) of the rule `test = arange(n) % every == 0` (run in recon_gsplat.py)."""
    test = int(np.sum(np.arange(n) % every == 0)) if every else 0
    return test, n - test


@app.function
def ci95_half(values):
    """Half width 1.96 s / sqrt(n) of the sweep (experiments/recon_sweep.py, ci95)."""
    x = np.asarray(values, float)
    return settings()["z95"] * float(x.std(ddof=1)) / math.sqrt(len(x))


@app.function
def view_angles(n, seed=4):
    """Angles of n views around an orbit, evenly spaced with a seeded hand-held jitter."""
    rng = np.random.default_rng(seed)
    return (2.0 * np.pi * np.arange(n) / n + rng.uniform(-0.4, 0.4, n) * 2.0 * np.pi / n) % (2.0 * np.pi)


@app.function
def true_colour(theta):
    """Colour of one surface point seen from the view angle theta: a smooth curve of degree 3."""
    theta = np.asarray(theta, float)
    return 0.5 + 0.2 * np.cos(theta) + 0.1 * np.sin(2.0 * theta) + 0.05 * np.cos(3.0 * theta)


@app.function
def fourier_design(theta, degree):
    """Columns 1, cos(l theta), sin(l theta) for l = 1 ... degree: 2 degree + 1 numbers."""
    theta = np.asarray(theta, float)
    cols = [np.ones_like(theta)]
    for l in range(1, degree + 1):
        cols += [np.cos(l * theta), np.sin(l * theta)]
    return np.stack(cols, axis=1)


@app.function
def toy_setup():
    """The toy orbit of section 3: as many views as the synthetic sweep has frames, colour noise 0.02, seed 4."""
    return {"n": measured()["frames"], "noise": 0.02, "seed": 4}


@app.function
def held_out_experiment(degree, every, n=None, noise=None, seed=None):
    """Fit view colour of degree `degree` on the training views; PSNR on training and on held-out views."""
    setup = toy_setup()
    n = setup["n"] if n is None else n
    noise = setup["noise"] if noise is None else noise
    seed = setup["seed"] if seed is None else seed
    theta = view_angles(n, seed)
    seen = true_colour(theta) + np.random.default_rng(seed + 1).normal(0.0, noise, n)
    test = np.arange(n) % every == 0
    coef = np.linalg.lstsq(fourier_design(theta[~test], degree), seen[~test], rcond=None)[0]
    fit = fourier_design(theta, degree) @ coef
    return {
        "theta": theta, "seen": seen, "test": test, "coef": coef,
        "train_psnr": psnr_from_mse(np.mean((fit[~test] - seen[~test]) ** 2)),
        "test_psnr": psnr_from_mse(np.mean((fit[test] - seen[test]) ** 2)),
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    m = measured()
    return [
        ("What does PSNR measure, and how does it change with ten times less pixel noise?",
         "PSNR = 10 log10(1 / MSE) for colours in [0, 1]. Ten times less noise gives 20 dB more."),
        ("What is depth AbsRel?",
         "The mean of the absolute depth error divided by the true depth, over the pixels with a valid depth."),
        ("Which loss does recon.gsplat minimize?",
         "0.8 L1 + 0.2 (1 - SSIM) on colour, plus depth_weight times the relative depth L1 on valid pixels."),
        ("Why does a small depth weight cost so little colour quality?",
         "At the colour optimum the colour error has slope zero, so it grows like w squared. The depth error falls linearly."),
        ("What did the depth loss change on the synthetic sweep?",
         f"AbsRel {m['absrel'][0.0]:.4f} to {m['absrel'][0.1]:.4f}, PSNR {m['psnr'][0.0]:.2f} to {m['psnr'][0.1]:.2f} dB, "
         f"fit time {m['fit_s'][0.0]:.0f} s to {m['fit_s'][0.1]:.0f} s ({len(m['psnr_seeds'][0.0])} seeds each)."),
        ("Which frames give the PSNR of the stage?",
         f"Only the held-out frames: every {m['test_every']}th frame never enters the loss."),
        ("Why can a training frame not grade a splat?",
         "A model with enough numbers passes through every training view. Its training PSNR says nothing about new views."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "PSNR from the mean squared error",
         "For colours in [0, 1], the PSNR in decibels is 10 log10(1 / MSE), with MSE the mean squared pixel error."),
        ("T2", "AbsRel: relative depth error",
         r"Depth AbsRel is the mean of $\lvert \hat d - d \rvert / d$ over the pixels with a valid true depth $d > 0$; $\hat d$ is the rendered depth."),
        ("T3", "Two quadratics: weighted mean",
         "For a, b, w > 0 the function a (x - p)${}^{2}$ + w b (x - q)${}^{2}$ has its minimum at x = (a p + w b q) / (a + w b)."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("N", "Noise sets the PSNR", ["T1"]),
        ("D", "Depth weight trades two errors", ["T2", "T3"]),
        ("H", "Grade on held-out frames", ["N"]),
        ("G", "Read the recon numbers", ["D", "H"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Pixel noise has the standard deviation 0.1. What is its variance?",
         "0.01", ["0.1", "0.316", "0.2"],
         "The variance is the square of the standard deviation: $0.1^{2}$ = 0.01. The value 0.316 takes the square root. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 1."),
        ("footing", "What is log10 of 1/100?",
         "-2", ["2", "-100", "0.01"],
         "1/100 = $10^{-2}$, so log10 gives -2. A logarithm counts powers of ten, so tenfold steps add equal steps. "
         "If this was new, read [Entropy and KL](../foundations/08_entropy_kl.py), section 1."),
        ("footing", "You fit x to two readings p = 0 and q = 1 with equal weight. Where is the least-squares x?",
         "0.5", ["0", "1", "0.25"],
         "The minimum of (x - p)${}^{2}$ + (x - q)${}^{2}$ is the mean of p and q. Picking one reading ignores the other. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        (1, "Rendered colours carry noise with sigma = 0.01. What PSNR does the stage report?",
         "40 dB", ["20 dB", "80 dB"],
         "MSE = $0.01^{2}$ = 1e-4 and 10 log10(1e4) = 40 dB. The answer 20 dB forgets that MSE squares the noise."),
        (1, "The depth loss costs 0.30 dB on average over the seeds. How much larger is the RMSE?",
         "About 3.5 % larger", ["About 30 % larger", "About 0.3 % larger", "About 7 % larger"],
         "RMSE scales as $10^{-PSNR/20}$, so 0.30 dB is a factor $10^{0.015}$ = 1.035. "
         "The answer 7 % divides by 10: that rule holds for powers, not for amplitudes."),
        (2, "In the toy, w rises from 0 to a small value. How does the photo error start to grow?",
         "Like w squared: almost flat", ["Linearly, as fast as the depth error falls", "Not at all until w reaches 1"],
         "The photo error is (w / (1 + w))${}^{2}$ (q - p)${}^{2}$. At w = 0 its slope is zero (T3, second derivation). "
         "The depth error falls with slope -2 (q - p)${}^{2}$, so the first small weights buy depth almost for free."),
        (2, "Toy with p = 0, q = 1. You double w from 0.1 to 0.2. Where does x* move?",
         "From 9 % to 17 % of the way to q", ["From 9 % to 18 % of the way to q",
                                             "From 9 % to 50 % of the way to q"],
         "x* = w / (1 + w): 0.1 / 1.1 = 0.091 and 0.2 / 1.2 = 0.167. The weighted mean does not double with w. "
         "The 18 % option doubles 9 %."),
        (3, "48 frames, every 8th one held out. How many frames train the splat?",
         "42", ["40", "6", "48"],
         "Frames 0, 8, 16, 24, 32 and 40 are held out: 6 frames. The other 42 enter the loss. "
         "The answer 48 forgets the held-out frames."),
        (3, "With degree 21 the toy has 43 numbers for its 42 training views. What does the training PSNR show?",
         "The cap of 120 dB", ["About 35 dB, as on new views", "0 dB"],
         "With more numbers than views the fit passes through every training view: MSE 0, floored at 1e-12 (`run` in recon_gsplat.py). "
         "The held-out PSNR at the same time falls to about 21 dB."),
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
def test_psnr_of_noise_matches_monte_carlo():
    # 200,000 seeded pixels with sigma = 0.02 around colours in [0.1, 0.9]: the clamp never acts (4 sigma margin
    # is 0.08 < 0.1 for all but about 6e-5 of the pixels). The sample MSE has a relative standard error of
    # sqrt(2 / 200,000) = 0.32 %, so 0.014 dB; a 0.1 dB tolerance is 7 standard errors (false failure below 1e-11).
    assert abs(simulated_psnr(0.02, n=200_000, seed=5) - psnr_of_noise(0.02)) < 0.1
    # Textbook values: sigma = 0.1 gives 20 dB, sigma = 0.01 gives 40 dB.
    assert abs(psnr_of_noise(0.1) - 20.0) < 1e-12 and abs(psnr_of_noise(0.01) - 40.0) < 1e-12


@app.function
def test_minimizer_matches_a_grid_search():
    # Brute force over 2,000,001 points: no derivative used. The grid step is 1e-5.
    for p, q, w, a, b in [(0.0, 1.0, 0.1, 1.0, 1.0), (2.0, -1.0, 3.0, 0.5, 2.0), (1.0, 1.5, 0.01, 4.0, 1.0)]:
        x = np.linspace(-10.0, 10.0, 2_000_001)
        loss = a * (x - p) ** 2 + w * b * (x - q) ** 2
        assert abs(x[np.argmin(loss)] - toy_minimizer(p, q, w, a, b)) < 2e-5


@app.function
def test_small_weight_slopes_by_finite_differences():
    # Central differences at w = 0 (one-sided, since w >= 0): photo slope 0, depth slope -2 (q - p)^2.
    p, q, h = 0.3, 1.8, 1e-6
    photo_0, depth_0 = toy_errors(p, q, 0.0)
    photo_h, depth_h = toy_errors(p, q, h)
    assert abs((photo_h - photo_0) / h) < 1e-4
    assert abs((depth_h - depth_0) / h + 2.0 * (q - p) ** 2) < 1e-4


@app.function
def test_absrel_of_a_known_depth_error():
    # A rendered depth 5 % too long everywhere has AbsRel 0.05; invalid pixels (0) do not count.
    d = np.array([1.0, 2.0, 0.0, 4.0])
    assert abs(absrel(1.05 * d, d) - 0.05) < 1e-12


@app.function
def test_fit_with_enough_numbers_interpolates():
    # 2 L + 1 >= 42 training views: the least-squares fit passes through every view, PSNR hits the cap.
    run = held_out_experiment(21, 8)
    assert len(run["coef"]) == 43 and abs(run["train_psnr"] - 120.0) < 1e-9
    # The degree of the true colour (3) gives held-out PSNR near the noise level -20 log10(0.02) = 34 dB.
    assert abs(held_out_experiment(3, 8)["test_psnr"] - psnr_of_noise(0.02)) < 2.0


@app.function
def test_measured_numbers_are_consistent():
    m = measured()
    for w in (0.0, 0.1):
        # The means and half widths of the results file follow from the four seed values (recon_sweep.py, ci95).
        assert abs(np.mean(m["psnr_seeds"][w]) - m["psnr"][w]) < 1e-3
        assert abs(ci95_half(m["psnr_seeds"][w]) - m["psnr_ci"][w]) < 1e-3
        assert abs(np.mean(m["absrel_seeds"][w]) - m["absrel"][w]) < 1e-5
        assert abs(ci95_half(m["absrel_seeds"][w]) - m["absrel_ci"][w]) < 1e-5
    # The depth loss lowers PSNR and AbsRel in each of the four seeds.
    assert all(a > b for a, b in zip(m["psnr_seeds"][0.0], m["psnr_seeds"][0.1]))
    assert all(a > b for a, b in zip(m["absrel_seeds"][0.0], m["absrel_seeds"][0.1]))
    # 48 frames, every 8th held out: 6 test and 42 train frames; the kitchen: 3 of 24.
    assert split_counts(m["frames"], m["test_every"]) == (6, 42)
    assert split_counts(m["kitchen_registered"], m["test_every"]) == (3, 21)


@app.function
def test_quiz_answers():
    assert abs(0.1 ** 2 - 0.01) < 1e-15 and abs(math.log10(1 / 100) + 2.0) < 1e-12
    assert abs(toy_minimizer(0.0, 1.0, 1.0) - 0.5) < 1e-12
    assert abs(psnr_of_noise(0.01) - 40.0) < 1e-12
    ratio = rmse_from_psnr(35.15) / rmse_from_psnr(35.45)
    assert abs(ratio - 1.035) < 0.001 and abs(10 ** 0.03 - 1.0715) < 0.001
    assert round(100 * toy_minimizer(0.0, 1.0, 0.1)) == 9 and round(100 * toy_minimizer(0.0, 1.0, 0.2)) == 17
    assert split_counts(48, 8) == (6, 42)
    run = held_out_experiment(21, 8)
    assert len(run["coef"]) == 43 and run["train_psnr"] == 120.0 and 20.0 < run["test_psnr"] < 22.0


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
    _m = measured()
    mo.md(rf"""
    # Reconstruction in the chain: PSNR, depth AbsRel and the dense depth loss

    The reconstruction stage turns the photos of a scan into a 3D Gaussian splat in the metric world.
    The splat gives the simulated scene its photo look. How do we know that a splat is good?
    The stage grades the splat on frames it never trained on: PSNR and SSIM for colour, AbsRel for depth.
    One loss weight trades the two, and the benchmark measured that trade on {_m["frames"]} synthetic frames.

    | Where this idea lives in the repository | File |
    |---|---|
    | Reconstruction plugin: loss, split, PSNR, AbsRel | [`real2sim2real/plugins/recon_gsplat.py`](../../real2sim2real/plugins/recon_gsplat.py) |
    | Sweep over the depth weight and four seeds | [`real2sim2real/experiments/recon_sweep.py`](../../real2sim2real/experiments/recon_sweep.py) |
    | Sweep results | [`real2sim2real/results/recon_synthetic.json`](../../real2sim2real/results/recon_synthetic.json) |
    | The chain on the public kitchen photos | [`real2sim2real/experiments/public_scan.py`](../../real2sim2real/experiments/public_scan.py) |
    | Kitchen results | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json) |

    Notation: $\sigma$ is the standard deviation of the pixel error, $w$ is the depth weight (`depth_weight`).
    [Notebook 30](30_gaussian_splatting.py) shows how a splat renders a picture.
    [Notebook 33](33_sparse_views.py) shows why few photos fail on new views.
    [Notebook 36](36_artifixer3d_distillation.py) puts generated views back into a splat.
    [Notebook 14](14_splat_to_usd.py) takes the splat into a USD stage.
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
    ## 1. PSNR: one number for the colour error

    A rendered view and the photo of the same camera never agree pixel by pixel. We need one number for the gap.
    The plugin squares each colour error, averages over all pixels and channels, and takes a logarithm (T1).
    The result is the peak signal-to-noise ratio, PSNR, in decibels (test loop of `run` in `recon_gsplat.py`).
    If every pixel is off by noise with standard deviation $\sigma$, the mean squared error is $\sigma^2$.
    So $\text{PSNR} = -20\log_{10}\sigma$: ten times less noise gives 20 dB more.
    The logarithm turns a ratio of two errors into a difference of two PSNR values.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    noise = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{PSNR} &= 10\log_{10}\frac{1}{\sigma^2},\quad \sigma = \note{s}{\tangle{sigma}} \\[4pt]"
                r"\frac{\text{RMSE}_b}{\text{RMSE}_a} &= 10^{\,\note{g}{\tangle{gap}}/20}"
                r"\end{aligned}"
            ),
            parameters={
                "sigma": {"value": 0.017, "min_value": 0.002, "max_value": 0.25, "step": 0.001, "digits": 3,
                          "color": UNCERTAINTY},
                "gap": {"value": 0.30, "min_value": 0.0, "max_value": 20.0, "step": 0.05, "digits": 2,
                        "color": UNCERTAINTY},
            },
            notes={"s": "pixel error, colours in [0, 1]", "g": "PSNR of a minus PSNR of b, dB"},
            theme="light",
        )
    )
    return (noise,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, noise):
    _v, _v0 = noise.values, noise.committed_values
    _m = measured()
    psnr_now = psnr_of_noise(_v["sigma"])
    psnr_sim = simulated_psnr(_v["sigma"])
    rmse_ratio = 10.0 ** (_v["gap"] / 20.0)
    _sig = np.geomspace(0.002, 0.25, 121)
    _curve = [{"s": float(s), "p": psnr_of_noise(s)} for s in _sig]
    _dots = [{"s": float(s), "p": simulated_psnr(s, n=8000, seed=k)} for k, s in enumerate(np.geomspace(0.003, 0.25, 12))]
    _marks = [
        {"p": _m["psnr"][0.0], "above": True, "label": f"synthetic, w = 0: {_m['psnr'][0.0]:.2f} dB"},
        {"p": _m["psnr"][0.1], "above": False, "label": f"synthetic, w = 0.1: {_m['psnr'][0.1]:.2f} dB"},
        {"p": _m["kitchen_psnr"], "above": True, "label": f"kitchen photos: {_m['kitchen_psnr']:.2f} dB"},
    ]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { type: "log", domain: [0.002, 0.25], label: "pixel error sigma (log scale)", grid: true,
                 ticks: [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2], tickFormat: (d) => String(d) },
            y: { domain: [8, 56], label: "PSNR in dB", grid: true },
            marks: [
                Plot.ruleY(marks, { y: "p", stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.text(marks.filter((d) => d.above), { x: 0.0022, y: "p", text: "label", textAnchor: "start", dy: -7,
                                   fill: "#444444", fontSize: 11 }),
                Plot.text(marks.filter((d) => !d.above), { x: 0.0022, y: "p", text: "label", textAnchor: "start", dy: 9,
                                   fill: "#444444", fontSize: 11 }),
                Plot.line(curve, { x: "s", y: "p", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(dots, { x: "s", y: "p", fill: "#222222", r: 2.5 }),
                Plot.dot([before], { x: "s", y: "p", stroke: "#888888", r: 6, strokeDasharray: "2,2" }),
                Plot.dot([now], { x: "s", y: "p", fill: "#b45b1b", r: 6 }),
            ],
        })
        """,
        variables={"curve": _curve, "dots": _dots, "marks": _marks,
                   "now": {"s": _v["sigma"], "p": psnr_now},
                   "before": {"s": _v0["sigma"], "p": psnr_of_noise(_v0["sigma"])}},
        width=640,
        height=300,
    )
    mo.vstack(
        [
            noise,
            _plot,
            mo.md(
                rf"""
                Now $\sigma = {_v["sigma"]:.3f}$, so $\text{{PSNR}} = {psnr_now:.2f}$ dB. A seeded picture with this noise,
                clamped to $[0, 1]$ like the render (test loop of `run`), measures {psnr_sim:.2f} dB.
                A gap of {_v["gap"]:.2f} dB means an RMSE ratio of ${rmse_ratio:.4f}$.
                Orange: the formula. Black dots: seeded pictures. Dashed circle: the point before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return psnr_now, psnr_sim, rmse_ratio


@app.cell(hide_code=True)
def _(mo, psnr_now, psnr_sim, rmse_ratio):
    _m = measured()
    _r0, _r1 = rmse_from_psnr(_m["psnr"][0.0]), rmse_from_psnr(_m["psnr"][0.1])
    _rk = rmse_from_psnr(_m["kitchen_psnr"])
    mo.md(rf"""
    **Analogy.** A decibel scale works like the stops of a camera lens. Each step multiplies, so equal steps feel equal.

    **Do.** Predict first, then drag to check:

    1. Drag $\sigma$ from 0.017 to 0.170. How many dB does the PSNR lose?
    2. Drag $\sigma$ to 0.25. Do the black dots stay on the orange line?
    3. Set the gap to 20 dB. What RMSE ratio do you expect?

    **Observe.** Now the formula gives {psnr_now:.2f} dB and the seeded picture {psnr_sim:.2f} dB, with the ratio {rmse_ratio:.3f}.
    At large $\sigma$ the clamp to $[0, 1]$ cuts the largest errors, so the dots rise above the line.
    The sweep reports {_m["psnr"][0.0]:.2f} dB without and {_m["psnr"][0.1]:.2f} dB with the depth loss.
    In RMSE these are {_r0:.4f} and {_r1:.4f}: the second is {100 * (_r1 / _r0 - 1):.1f} % larger.
    The kitchen photos reach {_m["kitchen_psnr"]:.2f} dB, an RMSE of {_rk:.3f}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_psnr = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_psnr])
    return (check_psnr,)


@app.cell(hide_code=True)
def _(check_psnr, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_psnr.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = settings()
    mo.md(rf"""
    ## 2. The dense depth loss: one weight, two errors

    Colour alone can fit the training photos with Gaussians at a wrong depth. The phone gives a depth map per frame.
    So the plugin adds a dense depth loss: the relative depth error AbsRel (T2) on every valid pixel.
    The full loss is ${_s["l1_weight"]}\,L_1 + {_s["ssim_weight"]}\,(1 - \text{{SSIM}}) + w \cdot \text{{AbsRel}}$
    (training loop of `run` in `recon_gsplat.py`; 3DGS, Kerbl et al. 2023, eq. 7, for the colour part).
    What does the weight $w$ buy, and what does it cost? A toy with one number shows the shape of the answer.
    Take $x$, the depth of one Gaussian on a pixel ray. Colour pulls $x$ to $p$, the depth map pulls it to $q$.
    The loss $(x - p)^2 + w\,(x - q)^2$ has its minimum at a weighted mean (T3).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, WEIGHT, mo):
    tradeoff = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x^* &= \frac{p + w\,q}{1 + w},\quad p = \note{pp}{\tangle{p}} \\[4pt]"
                r"q &= \note{qq}{\tangle{q}},\quad w = \note{ww}{\tangle{w}}"
                r"\end{aligned}"
            ),
            parameters={
                "p": {"value": 1.00, "min_value": 0.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
                "q": {"value": 2.00, "min_value": 0.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": DATA},
                "w": {"value": 0.10, "min_value": 0.0, "max_value": 10.0, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={"pp": "depth that colour prefers", "qq": "depth from the depth map", "ww": "depth weight"},
            theme="light",
        )
    )
    return (tradeoff,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tradeoff):
    _v, _v0 = tradeoff.values, tradeoff.committed_values
    x_star = toy_minimizer(_v["p"], _v["q"], _v["w"])
    photo_err, depth_err = toy_errors(_v["p"], _v["q"], _v["w"])
    _gap2 = (_v["q"] - _v["p"]) ** 2
    _lo, _hi = min(_v["p"], _v["q"]) - 1.0, max(_v["p"], _v["q"]) + 1.0
    _xs = np.linspace(_lo, _hi, 161)
    _rows = []
    for _name, _ys in [("colour term", (_xs - _v["p"]) ** 2), ("w times depth term", _v["w"] * (_xs - _v["q"]) ** 2),
                       ("sum", (_xs - _v["p"]) ** 2 + _v["w"] * (_xs - _v["q"]) ** 2)]:
        _rows += [{"x": float(a), "y": float(b), "curve": _name} for a, b in zip(_xs, _ys)]
    _loss_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["colour term", "w times depth term", "sum"],
                     range: ["#246bce", "#147a68", "#222222"] },
            x: { label: "depth x of the Gaussian" },
            y: { domain: [0, 2.5], grid: true, label: "loss" },
            marks: [
                Plot.line(rows, { x: "x", y: "y", stroke: "curve", strokeWidth: 2, clip: true }),
                Plot.ruleX([before], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX([xs], { stroke: "#a23b78", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "xs": x_star, "before": toy_minimizer(_v0["p"], _v0["q"], _v0["w"])},
        width=330,
        height=270,
    )
    _ws = np.concatenate([[0.0], np.geomspace(0.01, 100.0, 120)])
    _front = []
    for _w in _ws:
        _pe, _de = toy_errors(_v["p"], _v["q"], float(_w))
        _front.append({"d": _de / max(_gap2, 1e-12), "c": _pe / max(_gap2, 1e-12)})
    _tags = [{"d": 1.0, "c": 0.0, "t": "w = 0", "a": "end"}, {"d": 0.0, "c": 1.0, "t": "w large", "a": "start"}]
    _trade_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 1.05], label: "depth error / (q - p)^2", grid: true },
            y: { domain: [0, 1.05], label: "colour error / (q - p)^2", grid: true },
            marks: [
                Plot.line(front, { x: "d", y: "c", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.text(tags.filter((d) => d.a === "end"), { x: "d", y: "c", text: "t", dy: -12, textAnchor: "end", fill: "#444444" }),
                Plot.text(tags.filter((d) => d.a === "start"), { x: "d", y: "c", text: "t", dx: 8, dy: 4, textAnchor: "start", fill: "#444444" }),
                Plot.dot([now], { x: "d", y: "c", fill: "#a23b78", r: 6 }),
            ],
        })
        """,
        variables={"front": _front, "tags": _tags,
                   "now": {"d": depth_err / max(_gap2, 1e-12), "c": photo_err / max(_gap2, 1e-12)}},
        width=330,
        height=270,
    )
    mo.vstack(
        [
            tradeoff,
            mo.hstack([_loss_plot, _trade_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the two terms and their sum; the magenta line marks $x^* = {x_star:.3f}$ (dashed: before your last drag).
                Right: every weight from 0 to 100 on one curve; the dot is your $w = {_v["w"]:.2f}$.
                Colour error {photo_err:.4f}, depth error {depth_err:.4f}, with $(q - p)^2 = {_gap2:.3f}$.
                """
            ),
        ],
        gap=0.6,
    )
    return depth_err, photo_err, x_star


@app.cell(hide_code=True)
def _(depth_err, mo, photo_err, tradeoff, x_star):
    _m = measured()
    _v = tradeoff.values
    _gap2 = max((_v["q"] - _v["p"]) ** 2, 1e-12)
    _drop = [a - b for a, b in zip(_m["psnr_seeds"][0.0], _m["psnr_seeds"][0.1])]
    _ratio = [b / a for a, b in zip(_m["absrel_seeds"][0.0], _m["absrel_seeds"][0.1])]
    mo.md(rf"""
    **Analogy.** Two friends pull a box on a rope. The stronger pull wins more ground, but the box always ends between them.

    **Do.** Predict first, then drag to check:

    1. Set $w = 0$. Where does $x^*$ sit, and how large is the colour error?
    2. Drag $w$ from 0 to 0.2. Which error moves first?
    3. Set $w = 1$. Where between $p$ and $q$ is $x^*$?

    **Observe.** At $w = {_v["w"]:.2f}$ the minimum sits at $x^* = {x_star:.3f}$.
    The colour error is {100 * photo_err / _gap2:.2f} % of $(q - p)^2$, the depth error {100 * depth_err / _gap2:.1f} %.
    Near $w = 0$ the curve leaves the corner horizontally: depth improves before colour pays.
    The toy shows the shape of the trade, not its size in the real loss.

    | Synthetic sweep, 4 seeds | $w = 0$ | $w = 0.1$ |
    |---|---|---|
    | PSNR, held-out, dB | {_m["psnr"][0.0]:.2f} ± {_m["psnr_ci"][0.0]:.2f} | {_m["psnr"][0.1]:.2f} ± {_m["psnr_ci"][0.1]:.2f} |
    | SSIM, held-out | {_m["ssim"][0.0]:.4f} | {_m["ssim"][0.1]:.4f} |
    | Depth AbsRel, held-out | {_m["absrel"][0.0]:.4f} ± {_m["absrel_ci"][0.0]:.4f} | {_m["absrel"][0.1]:.4f} ± {_m["absrel_ci"][0.1]:.4f} |
    | Fit time, s | {_m["fit_s"][0.0]:.1f} | {_m["fit_s"][0.1]:.1f} |

    The ± values are $1.96\,s/\sqrt{{4}}$ over the four seeds (`ci95` in `recon_sweep.py`).
    With four seeds a 95 % interval needs the factor 3.18, so these values are too narrow.
    Seed by seed, the depth loss costs {min(_drop):.2f} to {max(_drop):.2f} dB of PSNR.
    It cuts AbsRel to {100 * min(_ratio):.0f} to {100 * max(_ratio):.0f} % of its value, in every seed.
    SSIM rises from {_m["ssim"][0.0]:.4f} to {_m["ssim"][0.1]:.4f}, so the colour cost shows in PSNR only.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_weight = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_weight])
    return (check_weight,)


@app.cell(hide_code=True)
def _(check_weight, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_weight.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _m, _s = measured(), settings()
    _test, _train = split_counts(_m["frames"], _m["test_every"])
    mo.md(rf"""
    ## 3. Held-out frames: grade on views the splat never saw

    A splat trains on its photos for {_m["steps"]:,} steps. On those photos it can score well by memory alone.
    The robot needs new viewpoints, so the stage grades on frames outside the loss.
    The plugin holds out every {_m["test_every"]}th frame (`run` in `recon_gsplat.py`).
    Of {_m["frames"]} frames, {_test} test and {_train} train. PSNR (section 1) and AbsRel come from the test frames only.
    How much can a training frame overstate? A toy with the colour of one point along the orbit answers it.
    A splat stores such view-dependent colour in spherical harmonics up to degree {_s["sh_degree"]} (`sh_degree` in `run`).
    The toy uses the circle version: a sum of cosines and sines up to degree $L$, with $2L + 1$ numbers.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    heldout = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"c(\theta) &\approx \sum_{l=0}^{L} \big(a_l \cos l\theta + b_l \sin l\theta\big) \\[4pt]"
                r"L &= \note{ll}{\tangle{L}},\quad \text{test} = \{\, i : i \bmod \note{kk}{\tangle{every}} = 0 \,\}"
                r"\end{aligned}"
            ),
            parameters={
                "L": {"value": 3, "min_value": 0, "max_value": 24, "step": 1, "digits": 0, "color": MODEL},
                "every": {"value": 8, "min_value": 2, "max_value": 16, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"ll": "degree of the view colour", "kk": "hold out every k-th view"},
            theme="light",
        )
    )
    return (heldout,)


@app.cell(hide_code=True)
def _(ObservablePlot, heldout, mo):
    _L, _k = int(heldout.values["L"]), int(heldout.values["every"])
    run = held_out_experiment(_L, _k)
    _theta = np.linspace(0.0, 2.0 * np.pi, 361)
    _fit = fourier_design(_theta, _L) @ run["coef"]
    _curves = [{"t": float(np.degrees(a)), "c": float(b), "curve": "true colour"} for a, b in zip(_theta, true_colour(_theta))]
    _curves += [{"t": float(np.degrees(a)), "c": float(b), "curve": "fit"} for a, b in zip(_theta, _fit)]
    _views = [{"t": float(np.degrees(a)), "c": float(b), "kind": "held out" if h else "train"}
              for a, b, h in zip(run["theta"], run["seen"], run["test"])]
    _view_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["true colour", "fit"], range: ["#888888", "#246bce"] },
            x: { domain: [0, 360], label: "view angle on the orbit, degrees" },
            y: { domain: [0, 1], grid: true, label: "colour" },
            marks: [
                Plot.line(curves, { x: "t", y: "c", stroke: "curve", strokeWidth: 2, clip: true }),
                Plot.dot(views.filter((d) => d.kind === "train"), { x: "t", y: "c", fill: "#147a68", r: 2.5 }),
                Plot.dot(views.filter((d) => d.kind === "held out"), { x: "t", y: "c", stroke: "#222222", strokeWidth: 2, r: 5 }),
            ],
        })
        """,
        variables={"curves": _curves, "views": _views},
        width=360,
        height=270,
    )
    _sweep = []
    for _d in range(0, 25):
        _r = held_out_experiment(_d, _k)
        _sweep += [{"L": _d, "p": _r["train_psnr"], "set": "train views"},
                   {"L": _d, "p": _r["test_psnr"], "set": "held-out views"}]
    _psnr_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["train views", "held-out views"], range: ["#147a68", "#222222"] },
            x: { domain: [0, 24], label: "degree L" },
            y: { domain: [0, 60], grid: true, label: "PSNR in dB" },
            marks: [
                Plot.line(sweep, { x: "L", y: "p", stroke: "set", strokeWidth: 2, clip: true }),
                Plot.ruleX([now], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"sweep": _sweep, "now": _L},
        width=320,
        height=270,
    )
    _toy = toy_setup()
    _test, _train = split_counts(_toy["n"], _k)
    mo.vstack(
        [
            heldout,
            mo.hstack([_view_plot, _psnr_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: {_toy["n"]} views with colour noise {_toy["noise"]}; teal views train the fit.
                Black circles mark the {_test} held-out views. Right: PSNR against the degree.
                The training curve leaves the plot where it reaches the cap of {psnr_from_mse(0.0):.0f} dB.
                Degree {_L} uses {2 * _L + 1} numbers for {_train} training views:
                training PSNR {run["train_psnr"]:.1f} dB, held-out PSNR {run["test_psnr"]:.1f} dB.
                """
            ),
        ],
        gap=0.6,
    )
    return (run,)


@app.cell(hide_code=True)
def _(heldout, mo, run):
    _m = measured()
    _test, _train = split_counts(_m["kitchen_registered"], _m["test_every"])
    mo.md(rf"""
    **Analogy.** A student who learned the answer sheet by heart scores 100 % on it. Only new questions show what the student knows.

    **Do.** Predict first, then drag to check:

    1. Raise $L$ from 3 to 12. Which PSNR rises, and which falls?
    2. Set $L = 21$. Why does the training curve leave the plot?
    3. With $L = 16$, hold out every 2nd view. What happens to the held-out PSNR?

    **Observe.** Now the gap between training and held-out PSNR is {run["train_psnr"] - run["test_psnr"]:.1f} dB
    at degree {int(heldout.values["L"])}. A training score rewards memory; only the held-out score grades new views.
    The kitchen run holds out {_test} of its {_m["kitchen_registered"]} registered photos and reaches {_m["kitchen_psnr"]:.2f} dB, SSIM {_m["kitchen_ssim"]:.3f}.
    Its AbsRel of {_m["kitchen_absrel"]:.4f} compares with the network depth of the metric stage, not with a true depth.
    The kitchen photos carry no phone depth, so this number measures agreement with Depth Anything 3.
    The kitchen run trains with $w = {settings()["kitchen_depth_weight"]}$ (`main` in `experiments/public_scan.py`).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_split = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_split])
    return (check_split,)


@app.cell(hide_code=True)
def _(check_split, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_split.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: PSNR of pixel noise": mo.md(r"""
            Why square the errors? Positive and negative errors must not cancel. The mean of squares counts both.
            A render $r = c + n$ with noise $n$ of mean 0 and variance $\sigma^2$ has $\mathbb{E}[(r - c)^2] = \sigma^2$.
            Why the logarithm? Errors span several powers of ten; a logarithm turns ratios into differences (T1):

            $$\text{PSNR} = 10\log_{10}\frac{1}{\sigma^2} = -20\log_{10}\sigma.$$

            Why 20 for RMSE ratios? RMSE is $\sigma$, an amplitude: $\text{RMSE}_b / \text{RMSE}_a = 10^{(\text{PSNR}_a - \text{PSNR}_b)/20}$.
            The test `test_psnr_of_noise_matches_monte_carlo` checks this on 200,000 seeded pixels.
            """),
            "Derivation: the weighted mean and its slopes": mo.md(r"""
            Why set a derivative to zero? A smooth convex function has its minimum where its slope vanishes (T3).
            The slope of $(x - p)^2 + w\,(x - q)^2$ is $2(x - p) + 2w(x - q)$. It is zero at $x^* = (p + wq)/(1 + w)$.
            Why look at the errors at $x^*$? They are the two scores the stage reports, in toy form:

            $$E_c = \Big(\frac{w}{1 + w}\Big)^2 (q - p)^2, \qquad E_d = \Big(\frac{1}{1 + w}\Big)^2 (q - p)^2.$$

            Why does a small weight cost so little? At $w = 0$: $dE_c/dw = 0$ and $dE_d/dw = -2(q - p)^2$.
            The tests `test_minimizer_matches_a_grid_search` and `test_small_weight_slopes_by_finite_differences` check both.
            """),
            "Derivation: the held-out split": mo.md(r"""
            Why every $k$-th frame? It spreads the test views along the whole path, between training views.
            The plugin header calls it the LLFF rule of the 3DGS papers (`recon_gsplat.py`).
            The rule `arange(n) % k == 0` marks $\lceil n/k \rceil$ frames: 6 of 48 for $k = 8$, and 3 of the 24 kitchen photos.
            Why does a fit with $2L + 1 \ge$ training views reach the cap? The linear system then has an exact solution.
            Least squares finds it, the training MSE is 0, and the plugin floors it at $10^{-12}$: 120 dB.
            The test `test_fit_with_enough_numbers_interpolates` checks it.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    _drop = _m["psnr"][0.0] - _m["psnr"][0.1]
    _ratio = rmse_from_psnr(_m["psnr"][0.1]) / rmse_from_psnr(_m["psnr"][0.0])
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A colleague says: "The depth loss makes the splat worse, PSNR drops by {_drop:.1f} dB."
            Explain what the sweep shows instead, with the size of each change. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The colour error grows a little: {_drop:.2f} dB is an RMSE {100 * (_ratio - 1):.1f} % larger, and SSIM even rises.
            The depth error falls a lot: AbsRel from {_m["absrel"][0.0]:.4f} to {_m["absrel"][0.1]:.4f}, in every seed.
            The toy explains the shape: at the colour optimum the colour error has slope zero, so small weights cost little.
            The price in time is {_m["fit_s"][0.0]:.0f} s against {_m["fit_s"][0.1]:.0f} s per fit. All scores come from held-out frames.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and its derivation.
            For the colour loss, read Kerbl et al. 2023, 3D Gaussian Splatting, eq. 7 (cited in the plugin header).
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
