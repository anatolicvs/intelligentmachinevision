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
def texture(x):
    """The true scene along one line of sight (periodic on [0, 1)): two smooth waves and one sharp step."""
    x = np.asarray(x, dtype=float) % 1.0
    smooth = 0.25 * np.sin(2 * math.pi * x) + 0.12 * np.sin(2 * math.pi * 5 * x + 0.7)
    step = np.where((x > 0.55) & (x < 0.75), 0.35, 0.0)
    return 0.5 + smooth + step


@app.function
def generated_views(m, sigma, shift_sd, n=400, seed=0):
    """m generated views of texture(): each one shifted by its own delta_k ~ N(0, shift_sd^2) and with pixel noise
    N(0, sigma^2). Rows are views, columns the n pixels on [0, 1). Seeded."""
    rng = np.random.default_rng(seed)
    x = (np.arange(n) + 0.5) / n
    deltas = rng.normal(0.0, shift_sd, m)
    views = np.stack([texture(x + d) for d in deltas]) + rng.normal(0.0, sigma, (m, n))
    return x, views


@app.function
def distill(views):
    """The one texture u that minimizes sum_k ||u - view_k||^2 over all views: the per-pixel mean (T1)."""
    return np.asarray(views, dtype=float).mean(axis=0)


@app.function
def psnr(a, b, peak=1.0):
    """PSNR in dB of two signals with the value range `peak`: 10 log10(peak^2 / MSE)."""
    mse = float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))
    return 10.0 * math.log10(peak * peak / max(mse, 1e-12))


@app.function
def sharpness(u, x):
    """Energy of the slope: mean of (du/dx)^2 by periodic central differences. A blur lowers it."""
    h = float(x[1] - x[0])
    du = (np.roll(u, -1) - np.roll(u, 1)) / (2 * h)
    return float(np.mean(du * du))


@app.function
def distill_report(m, sigma, shift_sd, seed=0):
    """PSNR of one generated view and of the distilled texture against the truth, and the kept sharpness.

    Noise adds slope energy of its own, so the sharpness is measured on the same views without noise
    (the same shifts: generated_views draws the shifts first).
    """
    x, views = generated_views(m, sigma, shift_sd, seed=seed)
    u = distill(views)
    t = texture(x)
    clean = distill(generated_views(m, 0.0, shift_sd, seed=seed)[1])
    return {"x": x, "views": views, "u": u, "truth": t, "psnr_view": psnr(views[0], t), "psnr_fit": psnr(u, t),
            "sharp_keep": sharpness(clean, x) / sharpness(t, x)}


@app.function
def edge(x, c, w):
    """A soft step at c with width w: 1 / (1 + exp(-(x - c) / w)), written as (1 + tanh(z / 2)) / 2 so that a tiny w
    does not overflow. w -> 0 gives a sharp edge."""
    return 0.5 * (1.0 + np.tanh((np.asarray(x, dtype=float) - c) / (2.0 * w)))


@app.function
def fit_edge(x, copies, tolerance, widths=None, centres=None):
    """Best (centre, width) of one soft step for several shifted copies of a sharp step.

    Pixel loss (tolerance 0): sum_k ||edge - copy_k||^2. Shift-tolerant loss: each copy may move by up to
    `tolerance` before the comparison (min over a grid of shifts). Grid search, so the answer is exact on the grid.
    """
    widths = np.geomspace(0.002, 0.2, 60) if widths is None else widths
    centres = np.linspace(0.3, 0.7, 161) if centres is None else centres
    h = float(x[1] - x[0])
    k = int(round(tolerance / h))
    shifts = h * np.arange(-k, k + 1)
    best = (math.inf, None, None)
    for w in widths:
        for c in centres:
            # The soft step moved by every allowed shift s: rows are shifts, columns pixels.
            moved = edge(x[None, :], c + shifts[:, None], w)
            loss = sum(float(np.min(np.sum((moved - y[None, :]) ** 2, axis=1))) for y in copies)
            if loss < best[0]:
                best = (loss, float(c), float(w))
    return {"loss": best[0], "centre": best[1], "width": best[2]}


@app.function
def two_shifted_edges(gap, n=200):
    """Two copies of a sharp step at 0.5 - gap / 2 and 0.5 + gap / 2: two views that place the same edge apart."""
    x = (np.arange(n) + 0.5) / n
    return x, [edge(x, 0.5 - gap / 2, 1e-4), edge(x, 0.5 + gap / 2, 1e-4)]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does ArtiFixer3D train, and on which images?",
         "A new 3DGUT splat, on the real anchor photos and on the ArtiFixer images of the target cameras."),
        ("Many generated views disagree by independent noise. What does one fitted texture do with the noise?",
         "It averages it: the error variance falls as $\\sigma^{2}$ / m, a PSNR gain of 10 log10(m) dB."),
        ("Many generated views place the same edge at slightly different spots. What does a pixel loss do?",
         "It averages the shifted copies, which is a convolution with the shift spread: the edge gets blurred."),
        ("Which loss does the upstream ArtiFixer3D config put on generated views?",
         "0.1 LPIPS and 0 times (0.8 L1 + 0.2 SSIM); real photos keep the pixel loss (colmap_3dgut_sparse_mcmc_lpips.yaml)."),
        ("Why does ArtiFixer3D+ exist?",
         "The distilled splat is consistent but a little blurred; ArtiFixer on its renders restores sharpness."),
        ("Does a distilled splat give better physics geometry?",
         "Not by design: the generated views carry an image loss only, so depth accuracy is no training goal."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Least squares gives the mean",
         "The number that minimizes the sum of squared differences to $y_{1}$, ..., $y_{m}$ is their mean."),
        ("T2", "Averaging divides variance by m",
         "The mean of m independent errors, each with variance $\\sigma^{2}$, has variance $\\sigma^{2}$ / m."),
        ("T3", "One splat renders every camera",
         "A splat renders each camera from the same set of Gaussians."),
        ("T4", "Averaged shifts are a convolution",
         "The average of shifted copies of a signal is the signal convolved with the list of shifts."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("A", "One texture fits all views", ["T1", "T3"]),
        ("B", "Noise falls as 1 / m", ["A", "T2"]),
        ("C", "Misplaced views blur the fit", ["A", "T4"]),
        ("D", "Shift-tolerant loss keeps edges", ["C"]),
        ("G", "Distilled splat: consistent, softer", ["B", "D"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Which number minimizes (u - 2)${}^{2}$ + (u - 4)${}^{2}$ + (u - 9)${}^{2}$?",
         "5", ["4", "2", "9"],
         "The mean (2 + 4 + 9) / 3 = 5 minimizes a sum of squares. The median 4 minimizes a sum of absolute values. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        ("footing", "Four independent errors each have variance 1. What is the variance of their mean?",
         "0.25", ["1.00", "0.50", "4.00"],
         "Var(mean) = $\\sigma^{2}$ / m = 1 / 4. The answer 0.5 divides the standard deviation instead of the variance. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "What does ArtiFixer write for a target camera?",
         "A new image", ["A new set of Gaussians", "A new depth map", "A new camera pose"],
         "ArtiFixer is a video model: it outputs images. A new splat only appears after ArtiFixer3D trains one. "
         "If this was new, read [Opacity mixing](34_artifixer_opacity_mixing.py)."),
        (1, "Sixteen generated views carry independent pixel noise and no shift. How much PSNR does the fit gain?",
         "About 12 dB", ["About 16 dB", "About 4 dB", "Nothing"],
         "The error variance falls by 16, and 10 log10(16) = 12.0 dB (T2). The answer 4 dB divides the standard "
         "deviation in decibels the wrong way; 16 dB takes the count as decibels."),
        (1, "The views are noise-free but each one is shifted a little. What does the fitted texture show?",
         "A blurred copy of the truth", ["The exact truth", "A sharper copy of the truth", "Random noise"],
         "The mean of shifted copies is a convolution with the shifts (T4): edges spread. More views do not remove it."),
        (2, "Two views place the same edge 0.06 apart. The fit uses a pixel loss. What width does the fit choose?",
         "A wide ramp that spans the gap", ["A sharp edge at one of the two", "A sharp edge in the middle"],
         "A pixel loss is a sum of squares, so the fit lands near the average of the two steps: a ramp (T1, section 1)."),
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
def test_mean_minimizes_the_sum_of_squares():
    y = np.array([0.3, 1.7, 2.2, 5.0])
    grid = np.linspace(-1.0, 7.0, 80_001)
    loss = ((grid[:, None] - y[None, :]) ** 2).sum(axis=1)
    assert abs(grid[np.argmin(loss)] - y.mean()) < 1e-4
    views = np.random.default_rng(1).normal(size=(5, 7))
    assert np.allclose(distill(views), views.mean(axis=0))


@app.function
def test_noise_variance_falls_as_one_over_m():
    # 400 pixels x 40 seeds = 16,000 residuals per m. The sample variance has a relative standard error of
    # sqrt(2 / 16,000) = 1.1 %; a 6 % tolerance fails a correct claim with a probability far below 1e-6.
    sigma = 0.1
    for m in (1, 4, 16):
        res = np.concatenate([distill(generated_views(m, sigma, 0.0, seed=s)[1]) - texture(
            generated_views(m, sigma, 0.0, seed=s)[0]) for s in range(40)])
        assert abs(float(np.var(res)) / (sigma * sigma / m) - 1.0) < 0.06


@app.function
def test_average_of_shifts_is_a_convolution():
    n = 256
    x = np.arange(n) / n
    sig = texture(x)
    shifts = [-3, 0, 2, 5]
    avg = np.mean([np.roll(sig, -s) for s in shifts], axis=0)
    kernel = np.zeros(n)
    for s in shifts:
        kernel[(-s) % n] += 1.0 / len(shifts)
    conv = np.real(np.fft.ifft(np.fft.fft(sig) * np.fft.fft(kernel)))
    assert np.allclose(avg, conv, atol=1e-12)


@app.function
def test_shifts_lower_the_sharpness_and_noise_free_views_are_exact():
    exact = distill_report(8, 0.0, 0.0)
    assert exact["psnr_fit"] > 100 and abs(exact["sharp_keep"] - 1.0) < 1e-12
    blurred = distill_report(32, 0.0, 0.02)
    assert blurred["sharp_keep"] < 0.9 and blurred["psnr_fit"] < 40


@app.function
def test_pixel_loss_widens_the_edge_and_tolerance_keeps_it():
    x, copies = two_shifted_edges(0.06)
    pixel = fit_edge(x, copies, 0.0)
    tolerant = fit_edge(x, copies, 0.04)
    assert pixel["width"] > 4 * tolerant["width"]
    assert abs(pixel["centre"] - 0.5) < 0.01 and abs(tolerant["centre"] - 0.5) < 0.035


@app.function
def test_quiz_answers():
    assert abs(float(np.mean([2.0, 4.0, 9.0])) - 5.0) < 1e-12
    assert abs(1.0 / 4.0 - 0.25) < 1e-12
    assert abs(10 * math.log10(16) - 12.04) < 0.01
    x, copies = two_shifted_edges(0.06)
    assert fit_edge(x, copies, 0.0)["width"] > 0.01  # a ramp, not a sharp edge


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
    # ArtiFixer3D distillation: generated views back into one splat

    ArtiFixer writes one image for each target camera. A robot simulator needs one
    3D scene that renders any camera quickly and the same way twice. ArtiFixer3D trains a new splat on the real
    photos and the generated images. This notebook shows what that fit keeps and what it loses.

    | Where this idea lives in the repository | File |
    |---|---|
    | Refine plugin: ArtiFixer, ArtiFixer3D, ArtiFixer3D+ | [`real2sim2real/plugins/refine_artifixer.py`](../../real2sim2real/plugins/refine_artifixer.py) |
    | Recon plugin: the 3DGUT splat that ArtiFixer reads | [`real2sim2real/plugins/recon_3dgrut.py`](../../real2sim2real/plugins/recon_3dgrut.py) |
    | Benchmark: base splat against the three ArtiFixer variants | [`real2sim2real/experiments/artifixer_bench.py`](../../real2sim2real/experiments/artifixer_bench.py) |
    | What ArtiFixer generates | [34: opacity mixing](34_artifixer_opacity_mixing.py), [35: chunks and drift](35_artifixer_autoregressive.py) |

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
    ## 1. One texture for many views: noise falls, shifts blur

    ArtiFixer's images agree less with each other than renders of a splat (paper, Table 11, p. 15).
    Which one should the new splat follow?
    A splat renders every camera from one set of Gaussians (T3), so it cannot follow each image.
    It follows all of them at once. A squared pixel loss then picks the per-pixel mean (T1).
    The toy below looks at one line of the scene, a texture $t(x)$. View $k$ shows
    $t(x + \delta_k) + \varepsilon_k(x)$: a small misplacement $\delta_k$ and pixel noise $\varepsilon_k$.

    $$u(x) = \frac{1}{m}\sum_{k=1}^{m} \big(t(x + \delta_k) + \varepsilon_k(x)\big)$$

    The noise part shrinks with $m$ (T2). The shift part is an average of shifted copies, so it is a blur (T4).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    views_w = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"m &= \note{mm}{\tangle{m}} \text{ views} \\"
                r"\varepsilon_k &\sim \mathcal{N}(0,\ \note{ss}{\tangle{sigma}}^2), \quad"
                r"\delta_k \sim \mathcal{N}(0,\ \note{dd}{\tangle{shift}}^2)"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 8, "min_value": 1, "max_value": 64, "step": 1, "digits": 0, "color": DATA},
                "sigma": {"value": 0.08, "min_value": 0.0, "max_value": 0.3, "step": 0.01, "digits": 2,
                          "color": UNCERTAINTY},
                "shift": {"value": 0.010, "min_value": 0.0, "max_value": 0.05, "step": 0.001, "digits": 3,
                          "color": UNCERTAINTY},
            },
            notes={"mm": "generated views of the line", "ss": "pixel noise of one view",
                   "dd": "misplacement of one view"},
            theme="light",
        )
    )
    return (views_w,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, views_w):
    _v, _v0 = views_w.values, views_w.committed_values
    rep = distill_report(int(_v["m"]), _v["sigma"], _v["shift"])
    _before = distill_report(int(_v0["m"]), _v0["sigma"], _v0["shift"])
    _x = rep["x"]
    _rows = []
    for _name, _y in (("truth", rep["truth"]), ("one generated view", rep["views"][0]), ("distilled", rep["u"])):
        _rows += [{"x": float(a), "y": float(b), "curve": _name} for a, b in zip(_x[::2], _y[::2])]
    _prev = [{"x": float(a), "y": float(b)} for a, b in zip(_x[::2], _before["u"][::2])]
    distill_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["truth", "one generated view", "distilled"],
                     range: ["#444444", "#147a68", "#246bce"] },
            y: { grid: true, label: "brightness" },
            x: { label: "position along the line" },
            marks: [
                Plot.line(prev, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "x", y: "y", stroke: "curve", strokeWidth: 1.6 }),
            ],
        })
        """,
        variables={"rows": _rows, "prev": _prev},
        width=640,
        height=290,
    )
    mo.vstack(
        [
            views_w,
            distill_plot,
            mo.md(
                rf"""
                One generated view: PSNR {rep["psnr_view"]:.1f} dB. The distilled texture: PSNR {rep["psnr_fit"]:.1f} dB.
                Without the noise, the fit keeps {rep["sharp_keep"] * 100:.0f} % of the slope energy of the truth.
                The dashed gray curve is the distilled texture before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (rep,)


@app.cell(hide_code=True)
def _(mo, rep, views_w):
    _m = int(views_w.values["m"])
    mo.md(rf"""
    **Analogy.** Ask {_m} people to trace the same drawing through tracing paper, then stack the sheets.
    Random wobbles cancel out. If each person slid the paper a little, the stacked lines get thick.

    **Do.** Predict first, then drag to check:

    1. Set the misplacement to 0 and raise $m$ from 1 to 16. How many decibels does the fit gain?
    2. Set the noise to 0 and the misplacement to 0.02. Does a larger $m$ bring the sharp step back?
    3. Find a setting where one view beats the fit.

    **Observe.** Now the fit gains {rep["psnr_fit"] - rep["psnr_view"]:.1f} dB over one view.
    Pure noise gives $10 \log_{{10}} m$ = {10 * math.log10(max(_m, 1)):.1f} dB.
    Misplacement costs sharpness: the noise-free fit keeps {rep["sharp_keep"] * 100:.0f} % of the slope energy.
    The ArtiFixer paper sees the same pattern (Table 1, p. 6).
    ArtiFixer3D has a higher PSNR and SSIM than ArtiFixer, and a slightly worse LPIPS.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_noise = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_noise])
    return (check_noise,)


@app.cell(hide_code=True)
def _(check_noise, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_noise.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The generated views get no pixel loss

    Section 1 showed the cost of a pixel loss: misplaced views blur the fit (T4).
    The upstream config of ArtiFixer3D treats the two kinds of images differently.
    A real photo keeps the usual $0.8\,L_1 + 0.2\,(1 - \text{SSIM})$. A generated view gets only
    $0.1\,\text{LPIPS}$, a comparison of deep image features (Zhang et al. 2018); its pixel weight is $0$
    ([config lines 11 to 16](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/configs/apps/colmap_3dgut_sparse_mcmc_lpips.yaml#L11-L16),
    [trainer lines 458 to 477](https://github.com/nv-tlabs/3DGRUT-ArtiFixer/blob/6e913637ac3c1430f42619377db5dd0bb996e0a7/threedgrut/trainer.py#L458-L477)).
    The toy below does not compute LPIPS. It replaces it with a loss that forgives a shift of up to $\tau$.
    Two views place the same sharp edge a gap $g$ apart. We fit one soft step $\sigma((x - c)/w)$ to both:

    $$\min_{c,\,w}\ \sum_{k=1}^{2}\ \min_{|s| \le \tau} \big\lVert \sigma\big(\tfrac{x - s - c}{w}\big) - y_k(x) \big\rVert^2$$
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    edge_w = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"g = \note{gg}{\tangle{gap}}, \quad \tau = \note{tt}{\tangle{tau}}"
            ),
            parameters={
                "gap": {"value": 0.06, "min_value": 0.0, "max_value": 0.12, "step": 0.01, "digits": 2,
                        "color": UNCERTAINTY},
                "tau": {"value": 0.0, "min_value": 0.0, "max_value": 0.08, "step": 0.01, "digits": 2,
                        "color": MODEL},
            },
            notes={"gg": "distance between the two edges", "tt": "shift the loss forgives"},
            theme="light",
        )
    )
    return (edge_w,)


@app.cell(hide_code=True)
def _(ObservablePlot, edge_w, mo):
    _g, _tau = edge_w.values["gap"], edge_w.values["tau"]
    _x, _copies = two_shifted_edges(_g)
    fit = fit_edge(_x, _copies, _tau)
    _pixel = fit_edge(_x, _copies, 0.0)
    _rows = []
    for _k, _y in enumerate(_copies):
        _rows += [{"x": float(a), "y": float(b), "curve": f"view {_k + 1}"} for a, b in zip(_x, _y)]
    _rows += [{"x": float(a), "y": float(b), "curve": "fit"} for a, b in zip(_x, edge(_x, fit["centre"], fit["width"]))]
    edge_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["view 1", "view 2", "fit"], range: ["#147a68", "#5ed5bd", "#246bce"] },
            y: { grid: true, label: "brightness" },
            x: { label: "position", domain: [0.3, 0.7] },
            marks: [Plot.line(rows, { x: "x", y: "y", stroke: "curve", strokeWidth: 2 })],
        })
        """,
        variables={"rows": _rows},
        width=560,
        height=260,
    )
    mo.vstack(
        [
            edge_w,
            edge_plot,
            mo.md(
                rf"""
                Fitted width $w$ = {fit["width"]:.4f} at the centre $c$ = {fit["centre"]:.3f}.
                With a pure pixel loss ($\tau = 0$) the width is {_pixel["width"]:.4f}.
                """
            ),
        ],
        gap=0.6,
    )
    return (fit,)


@app.cell(hide_code=True)
def _(edge_w, fit, mo):
    _x, _copies = two_shifted_edges(edge_w.values["gap"])
    _pixel = fit_edge(_x, _copies, 0.0)
    mo.md(rf"""
    **Analogy.** Two friends describe where a door is, one step apart. A strict listener draws a blurry door
    between them. A listener who forgives one step draws one sharp door.

    **Do.** Predict first, then drag to check:

    1. Keep $\tau = 0$ and raise the gap. What happens to the width?
    2. Set $\tau$ larger than half the gap. Does the edge become sharp?
    3. Set the gap to 0. Does $\tau$ still matter?

    **Observe.** The fit uses width {fit["width"]:.4f}; the pixel loss alone uses {_pixel["width"]:.4f}.
    A forgiving loss keeps the edge sharp but cannot say which of the two places is right.
    The real photos decide that: they keep the pixel loss in ArtiFixer3D.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_loss = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_loss])
    return (check_loss,)


@app.cell(hide_code=True)
def _(check_loss, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_loss.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. In real2sim2real

    The plugin `refine.artifixer` runs the three variants of the paper on the splat of `recon.3dgrut`
    (defaults in `real2sim2real/plugins.yaml`).

    | Step | Upstream call | Setting |
    |---|---|---|
    | ArtiFixer | `model_eval.run_inference` | 1.3B model, 4 steps, chunks 7 / window 21 / sink 7, seed 42 |
    | ArtiFixer3D | `data_processing.run_artifixer3d` | a fresh 3DGUT splat, 30,000 steps ([lines 70 to 80](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/data_processing/run_artifixer3d.py#L70-L80)) |
    | Loss | config `apps/colmap_3dgut_sparse_mcmc_lpips` | photos: 0.8 L1 + 0.2 SSIM; generated views: 0.1 LPIPS |
    | ArtiFixer3D+ | `model_eval.run_inference` on the new renders | same model and settings |

    The distilled splat is what later stages can read (`ckpt_last.pt` in the plugin folder).
    It repairs images. Later stages build masses, hulls and contacts from depth and masks.
    So the fixer does not make the physics more exact.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: least squares over views gives the mean": mo.md(r"""
            Why a sum of squares? The real pixel loss of ArtiFixer3D mixes L1 and SSIM.
            The toy uses squares because they give a closed form. Take one pixel with values $y_1, \dots, y_m$ in $m$ views.
            The loss $L(u) = \sum_k (u - y_k)^2$ has the slope $L'(u) = 2 \sum_k (u - y_k)$.
            Why set it to zero? $L$ is a parabola that opens upwards, so its only flat point is the minimum:
            $u^\* = \frac{1}{m} \sum_k y_k$ (T1). The test `test_mean_minimizes_the_sum_of_squares` checks it on a grid.
            """),
            "Derivation: error of the distilled texture": mo.md(r"""
            Why split the error? The two parts behave differently with $m$.
            Write view $k$ as $t(x + \delta_k) + \varepsilon_k$. The mean is
            $u = \frac{1}{m}\sum_k t(x + \delta_k) + \frac{1}{m}\sum_k \varepsilon_k$.
            The second term is a mean of independent noise: variance $\sigma^2 / m$ (T2),
            checked by `test_noise_variance_falls_as_one_over_m`.
            The first term is the texture convolved with the list of shifts (T4), checked by
            `test_average_of_shifts_is_a_convolution`. More views make that list longer, not narrower,
            so the blur stays.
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

            **Teach back.** A friend says: "ArtiFixer3D trains on generated images, so it can only be worse than
            ArtiFixer." Explain in two sentences what the distillation adds and what it costs.
            """),
            mo.accordion({"Answer": mo.md(
                "It adds consistency and speed: one splat renders every camera from the same Gaussians. "
                "Independent errors of the views average out. It costs sharpness where the views disagree "
                "about where things are. ArtiFixer3D+ repairs that by running ArtiFixer on the new renders."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the second derivation.
            Then read the ArtiFixer paper, Sec. 4.2 "3D distillation" (p. 5) and Table 1 (p. 6).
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
