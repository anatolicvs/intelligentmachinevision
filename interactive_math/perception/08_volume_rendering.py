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
def ray_scene():
    """The ray of section 2 (ours): depth range 0 to 5 m, one soft surface with its middle at 2.4 m."""
    return {"far": 5.0, "middle": 2.4}


@app.function
def transmittance(density, distance):
    """Share of the light that passes a uniform medium (Beer-Lambert): exp(-density * distance)."""
    return np.exp(-density * np.asarray(distance, dtype=float))


@app.function
def surface_density(t, peak, width):
    """Density along the ray in 1/m: a Gaussian bump around the middle of the surface."""
    return peak * np.exp(-0.5 * ((np.asarray(t, dtype=float) - ray_scene()["middle"]) / width) ** 2)


@app.function
def exact_transmittance(t, peak, width):
    """exp(-integral of the density from 0 to t), with the error function for the Gaussian bump."""
    def area(x):
        z = (x - ray_scene()["middle"]) / (width * math.sqrt(2.0))
        return peak * width * math.sqrt(math.pi / 2.0) * math.erf(z)
    return np.array([math.exp(-(area(float(x)) - area(0.0))) for x in np.atleast_1d(t)])


@app.function
def march(peak, width, n, rule="exp"):
    """Ray marching with n equal steps, one density sample in the middle of each step.

    rule "exp": alpha = 1 - exp(-density * step). rule "linear": alpha = min(1, density * step).
    The weights are w_i = T_i alpha_i, with T_i the product of (1 - alpha) over the steps before i.
    """
    step = ray_scene()["far"] / n
    t = (np.arange(n) + 0.5) * step
    od = surface_density(t, peak, width) * step
    alpha = 1.0 - np.exp(-od) if rule == "exp" else np.minimum(1.0, od)
    before = np.concatenate([[1.0], np.cumprod(1.0 - alpha)[:-1]])
    w = before * alpha
    total = float(w.sum())
    return {"t": t, "w": w, "step": step, "opacity": total, "depth": float(w @ t) / total if total > 1e-9 else float("nan")}


@app.function
def exact_opacity(peak, width):
    """1 - T at the end of the ray."""
    return 1.0 - float(exact_transmittance(ray_scene()["far"], peak, width)[0])


@app.function
def two_surfaces(alpha_front, z_front, z_back, alpha_back=1.0):
    """A pixel on an object edge: a front layer with alpha_front, a back layer behind it.

    Returns the weights, the expected depth (weighted mean) and the median depth (where half of the weight is reached).
    """
    w = np.array([alpha_front, (1.0 - alpha_front) * alpha_back])
    z = np.array([z_front, z_back])
    total = float(w.sum())
    return {"w": w, "expected": float(w @ z) / total, "median": z_front if w[0] >= 0.5 * total else z_back,
            "opacity": total}


@app.function
def measured_depth():
    """real2sim2real/results/mipnerf360_counter_scene.json, report of recon.splat_depth.

    Median of |log(depth / depth of the structure-from-motion points)| for two depth sources of one scene.
    """
    return {"splat": 0.018299314313083674, "network": 0.05606163221305023, "min_alpha": 0.5}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does the Beer-Lambert law say about light in fog of density sigma?",
         "Every meter takes the same share, so the light that is left after d meters is exp(-sigma d)."),
        ("Name the three numbers of one ray marching step.",
         "Opacity alpha = 1 - exp(-sigma * step), the light T that still arrives, and the weight w = T * alpha."),
        ("What do the weights of a ray sum to?",
         "To 1 - T, the opacity of the pixel. The rest of the light comes from the background."),
        ("Why use alpha = 1 - exp(-sigma * step) and not sigma * step?",
         "The first is exact for a constant density at any step length. The second can exceed 1."),
        ("What happens if the step is longer than an object is thick?",
         "The samples can jump over it. The object is missing or flickers, and no weight shows the error."),
        ("Why can an expected depth lie in empty air?",
         "It is a mean. At an object edge it mixes front and back depth, and no surface lies between them."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A thin layer takes a share",
         "In a medium with density $\\sigma$, the light $T$ falls at the rate $dT/dt = -\\sigma\\,T$."),
        ("T2", "Shares multiply",
         "The share of light that passes two layers is the product of the shares of the single layers."),
        ("T3", "A mean lies between",
         "A weighted mean with positive weights lies between the smallest and the largest value."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("E", "Uniform fog: exponential decay", ["T1"]),
        ("M", "Ray marching: weights per step", ["E", "T2"]),
        ("D", "Expected depth, and its trap", ["M", "T3"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A quantity loses 10 % of its present value in each step. How much is left after two steps?",
         "81 %", ["80 %", "90 %", "20 %"],
         "0.9 x 0.9 = 0.81. The second step takes 10 % of what is left, not of the start value."),
        ("footing", "Two depths of 1 m and 3 m have the weights 0.25 and 0.75. What is the weighted mean?",
         "2.5 m", ["2.0 m", "3.0 m", "4.0 m"],
         "0.25 x 1 + 0.75 x 3 = 2.5. The plain mean 2 ignores the weights. "
         "If this was new, read [Kalman filter](../robotics/06_kalman_1d.py), section 1."),
        (1, "One meter of fog lets half of the light pass. How much light passes three meters?",
         "12.5 %", ["0 %", "16.7 %", "50 %"],
         "Shares multiply (T2): 0.5 x 0.5 x 0.5 = 0.125. The answer 0 % subtracts the same amount for each meter."),
        (1, "You double the density and halve the distance. What happens to the light that passes?",
         "It stays the same", ["It falls to half", "It doubles"],
         "Only the product of density and distance counts."),
        (2, "The weights of a ray sum to 0.7. What does the other 0.3 mean?",
         "Light from behind still arrives", ["The step was too long", "The surface has an albedo of 0.3"],
         "The weights sum to 1 - T. So 30 % of the pixel comes from the background."),
        (2, "A cable is 1 cm thick. The ray takes steps of 10 cm. What can happen?",
         "The ray can miss the cable", ["The cable looks 10 cm thick in every image", "The weights sum to more than 1"],
         "A sample only sees the density at its own place. Between two samples the ray is blind. "
         "Weights of ray marching never sum to more than 1."),
        (3, "At the edge of a cup, half of the weight lies on the cup at 1 m, half on the wall at 3 m. What is the expected depth?",
         "2 m", ["1 m", "3 m", "4 m"],
         "The mean of 1 and 3 is 2. No surface lies there. A gripper that trusts it closes in empty air."),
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
def test_decay_solves_the_layer_rule():
    # Independent path: 200,000 thin layers, each takes the share density * dt (T1). The error is about
    # density^2 * distance * dt / 2 = 2e-5 relative.
    passed = 1.0
    for _ in range(200_000):
        passed *= 1.0 - 1.3 * (2.0 / 200_000)
    assert abs(passed / float(transmittance(1.3, 2.0)) - 1.0) < 1e-4


@app.function
def test_photons_follow_the_decay():
    # Photon paths end at an exponential distance. 400,000 seeded photons: the standard error of the share is
    # below 0.0008; a tolerance of 0.006 is more than 7 of them (false failure below 1e-11).
    paths = np.random.default_rng(6).exponential(1.0 / 0.8, 400_000)
    for d in (0.5, 1.5, 3.0):
        assert abs(np.mean(paths > d) - float(transmittance(0.8, d))) < 0.006


@app.function
def test_exact_transmittance_against_a_fine_integral():
    t = np.linspace(0.0, 5.0, 200_001)
    for peak, width in [(3.0, 0.4), (30.0, 0.05), (200.0, 0.02)]:
        od = np.trapezoid(surface_density(t, peak, width), t)
        assert abs(math.exp(-od) - (1.0 - exact_opacity(peak, width))) < 1e-6


@app.function
def test_weights_sum_to_the_opacity():
    for rule in ("exp", "linear"):
        for n in (4, 16, 200):
            r = march(8.0, 0.2, n, rule)
            od = surface_density(r["t"], 8.0, 0.2) * r["step"]
            a = 1.0 - np.exp(-od) if rule == "exp" else np.minimum(1.0, od)
            assert abs(r["w"].sum() - (1.0 - np.prod(1.0 - a))) < 1e-12 and 0.0 <= r["opacity"] <= 1.0


@app.function
def test_exp_rule_is_exact_for_constant_density():
    # Constant density 2 over 1.5 m, split into 1, 3 and 50 steps: always 1 - exp(-3). The linear rule is not exact.
    for n in (1, 3, 50):
        alpha = np.full(n, 1.0 - math.exp(-2.0 * 1.5 / n))
        assert abs(1.0 - np.prod(1.0 - alpha) - (1.0 - math.exp(-3.0))) < 1e-12
    assert abs((1.0 - 2.0 * 1.5 / 50) ** 50 - math.exp(-3.0)) > 1e-3


@app.function
def test_marching_converges_and_linear_is_first_order():
    exact = exact_opacity(4.0, 0.25)
    err = {(rule, n): abs(march(4.0, 0.25, n, rule)["opacity"] - exact) for rule in ("exp", "linear") for n in (100, 200)}
    assert err["exp", 100] < 1e-6 and 1.8 < err["linear", 100] / err["linear", 200] < 2.2


@app.function
def test_expected_depth_against_a_fine_ray():
    t = np.linspace(0.0, 5.0, 100_001)
    w = exact_transmittance(t, 6.0, 0.2) * surface_density(t, 6.0, 0.2)
    fine = np.trapezoid(w * t, t) / np.trapezoid(w, t)
    assert abs(march(6.0, 0.2, 400)["depth"] - fine) < 1e-3
    # The camera sees the front of a dense surface: the expected depth lies before its middle.
    assert march(60.0, 0.2, 2000)["depth"] < ray_scene()["middle"] - 0.2


@app.function
def test_a_long_step_misses_a_thin_surface():
    assert exact_opacity(400.0, 0.01) > 0.99 and march(400.0, 0.01, 25)["opacity"] < 0.05


@app.function
def test_two_surfaces_match_ray_blending():
    r = two_surfaces(0.3, 1.0, 3.0, 0.8)
    assert np.allclose(r["w"], [0.3, 0.56]) and abs(r["opacity"] - (1 - 0.7 * 0.2)) < 1e-12
    for a in np.linspace(0.01, 0.99, 50):
        q = two_surfaces(a, 1.0, 3.0)
        assert 1.0 <= q["expected"] <= 3.0 and q["median"] in (1.0, 3.0)


@app.function
def test_quiz_answers():
    assert abs(0.9 * 0.9 - 0.81) < 1e-12 and abs(0.25 * 1 + 0.75 * 3 - 2.5) < 1e-12
    half = math.log(2.0)
    assert abs(float(transmittance(half, 3.0)) - 0.125) < 1e-12
    assert abs(float(transmittance(2.0, 1.0)) - float(transmittance(1.0, 2.0))) < 1e-12
    assert two_surfaces(0.5, 1.0, 3.0)["expected"] == 2.0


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
    # Volume rendering: from fog to the depth of a scene

    A robot films a table and rebuilds it as a cloud of soft, colored density. From that cloud it must render images and, above all, depth.
    The rule for both comes from light in fog. It explains how a pixel gets its color and why thin cables vanish. It also shows why a depth can point into empty air.

    | Where this idea lives in the repository | File |
    |---|---|
    | Depth maps from the splat of a scene | [`splat_depth.py`](../../real2sim2real/plugins/splat_depth.py) |
    | Training with a loss on the rendered depth | [`recon_gsplat.py`](../../real2sim2real/plugins/recon_gsplat.py) |
    | The testbed that uses both | [`real2sim2real/`](../../real2sim2real/README.md) |

    Notation: $\sigma$ is the density in 1/m. $T$ is the transmittance, the share of light that still passes.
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
    ## 1. Light in fog

    You look at a lamp through fog. How much of its light arrives? Cut the fog into thin layers.
    Every layer takes the same share of what reaches it, not the same amount (T1). After many layers little light is left, so each new layer takes little.
    This gives an exponential decay, the Beer-Lambert law. The light that is left after the distance $d$ is $T = e^{-\sigma d}$.
    The number $\sigma$ is the density. At the distance $1/\sigma$ about 37 % of the light is left.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    fog = mo.ui.anywidget(
        TangleLatex(
            latex=r"T = e^{-\sigma d},\qquad \sigma = \note{ss}{\tangle{s}}\ \text{m}^{-1},\qquad d = \note{dd}{\tangle{d}}\ \text{m}",
            parameters={
                "s": {"value": 0.5, "min_value": 0.05, "max_value": 4.0, "step": 0.05, "digits": 2, "color": MODEL},
                "d": {"value": 2.0, "min_value": 0.0, "max_value": 10.0, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={"ss": "density of the fog", "dd": "distance through the fog"},
            theme="light",
        )
    )
    return (fog,)


@app.cell(hide_code=True)
def _(ObservablePlot, fog, mo):
    _v, _v0 = fog.values, fog.committed_values
    passed = float(transmittance(_v["s"], _v["d"]))
    _x = np.linspace(0, 10, 201)
    fog_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, x: { label: "distance, m" }, y: { label: "light that passes, T", domain: [0, 1], grid: true },
            marks: [
                Plot.areaY(rows.filter(r => r.x <= d), { x: "x", y: "y", fill: "#246bce", fillOpacity: 0.12 }),
                Plot.line(old, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "x", y: "y", stroke: "#444444", strokeWidth: 2 }),
                Plot.dot(now, { x: "x", y: "y", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"rows": [{"x": float(a), "y": float(b)} for a, b in zip(_x, transmittance(_v["s"], _x))],
                   "old": [{"x": float(a), "y": float(b)} for a, b in zip(_x, transmittance(_v0["s"], _x))],
                   "now": [{"x": _v["d"], "y": passed}], "d": _v["d"]},
        width=560, height=250,
    )
    mo.vstack(
        [
            fog,
            fog_plot,
            mo.md(rf"""
            After {_v["d"]:.1f} m the lamp still sends {passed * 100:.1f} % of its light to you. The fog took {100 - passed * 100:.1f} %.
            Dashed: the curve before your last drag.
            """),
        ],
        gap=0.6,
    )
    return (passed,)


@app.cell(hide_code=True)
def _(fog, mo, passed):
    _s, _d = fog.values["s"], fog.values["d"]
    mo.md(rf"""
    **Analogy.** A rumor passes from person to person, and each one forgets a tenth of it. The first person loses many words, the last one only a few.

    **Do.** Predict first, then drag to check:

    1. Note $T$, then double $d$. Is the new $T$ the half or the square of the old one?
    2. Double $\sigma$ and halve $d$. What happens to $T$?
    3. Find the distance where half of the light is left.

    **Observe.** Half of the light is left after $\ln 2 / \sigma = {math.log(2) / _s:.2f}$ m, and a quarter after twice that distance.
    At $2d$ the share is $T^2 = {passed**2:.3f}$ (T2). A distance sensor in this fog has to cross it twice, there and back.
    So a target at {_d:.1f} m returns at most this share, even if it is a perfect mirror.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_fog = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_fog])
    return (check_fog,)


@app.cell(hide_code=True)
def _(check_fog, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_fog.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. March along the ray

    A real scene is no uniform fog. Air is empty, a table is dense, and the surface between them is a steep rise of $\sigma$.
    How does one ray turn that into a pixel? Cut it into $N$ short steps of the length $\delta$ and treat each step as uniform fog.
    Section 1 gives the share that step $i$ takes: $\alpha_i = 1 - e^{-\sigma_i \delta}$.
    Only the light $T_i$ that passes all steps before it takes part (T2). So step $i$ gets the weight $w_i$:

    $$\alpha_i = 1 - e^{-\sigma_i\delta},\qquad T_i = \prod_{k<i} (1 - \alpha_k),\qquad w_i = T_i\,\alpha_i.$$

    The pixel color is the sum of $w_i c_i$. N. Max set out this model for graphics (*IEEE TVCG* 1(2), 1995).
    Neural radiance fields use the same sum (Mildenhall et al. 2020, Eq. 3).
    [Gaussian splatting](../real2sim2real/30_gaussian_splatting.py) keeps the blend and replaces the steps by sorted Gaussians.

    The ray below runs 5 m. One surface sits at 2.4 m, with the peak density $\sigma_p$ and the half thickness $q$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, WEIGHT, mo):
    ray = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\sigma(t) = \note{pp}{\tangle{p}}\ e^{-\frac{1}{2}\left((t - 2.4)/q\right)^2},\quad"
                r" q = \note{qq}{\tangle{q}}\ \text{m},\quad \delta = \frac{5\ \text{m}}{\note{nn}{\tangle{n}}}"
            ),
            parameters={
                "p": {"value": 6.0, "min_value": 0.5, "max_value": 100, "step": 0.5, "digits": 1, "color": STATE},
                "q": {"value": 0.25, "min_value": 0.01, "max_value": 0.6, "step": 0.01, "digits": 2, "color": MODEL},
                "n": {"value": 24, "min_value": 3, "max_value": 120, "step": 1, "digits": 0, "color": WEIGHT},
            },
            notes={"pp": "peak density, 1/m", "qq": "half thickness", "nn": "number of steps"},
            theme="light",
        )
    )
    return (ray,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ray):
    _p, _q, _n = ray.values["p"], ray.values["q"], int(ray.values["n"])
    _r = march(_p, _q, _n)
    _lin = march(_p, _q, _n, "linear")
    _t = np.linspace(0, 5, 501)
    ray_result = {"opacity": _r["opacity"], "exact": exact_opacity(_p, _q), "linear": _lin["opacity"], "step": _r["step"],
                  "depth": _r["depth"], "best": march(_p, _q, 4000)["depth"], "largest": float(_r["w"].max())}
    ray_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 24,
            x: { label: "distance along the ray, m", domain: [0, 5] }, y: { label: "share", domain: [0, 1.02], grid: true },
            color: { legend: true, domain: ["density / peak", "light T that arrives", "weight w of a step"], range: ["#6f5cbd", "#222222", "#a23b78"] },
            marks: [
                Plot.areaY(rows, { x: "t", y: "d", fill: "#6f5cbd", fillOpacity: 0.18 }),
                Plot.rect(bars, { x1: "a", x2: "b", y1: 0, y2: "w", fill: "#a23b78", fillOpacity: 0.75, inset: 0.5 }),
                Plot.line(rows, { x: "t", y: "T", stroke: "#222222", strokeWidth: 2 }),
                Plot.ruleX(depth, { stroke: "#246bce", strokeWidth: 2, strokeDasharray: "5,4" }),
            ],
        })
        """,
        variables={
            "rows": [{"t": float(a), "d": float(b), "T": float(c)} for a, b, c in
                     zip(_t, surface_density(_t, 1.0, _q), exact_transmittance(_t, _p, _q))],
            "bars": [{"a": float(c - _r["step"] / 2), "b": float(c + _r["step"] / 2), "w": float(w)} for c, w in zip(_r["t"], _r["w"])],
            "depth": [_r["depth"]] if math.isfinite(_r["depth"]) else [],
        },
        width=400, height=290,
    )
    _err = [{"n": int(k), "e": max(1e-6, abs(march(_p, _q, int(k), rule)["opacity"] - ray_result["exact"])), "k": name}
            for rule, name in (("exp", "1 - exp(-σδ)"), ("linear", "σδ, at most 1"))
            for k in np.unique(np.geomspace(3, 400, 45).astype(int))]
    err_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 24, marginLeft: 48,
            x: { type: "log", label: "number of steps N", ticks: [3, 10, 30, 100, 400], tickFormat: d => String(d) },
            y: { type: "log", label: "opacity error", domain: [1e-6, 1], ticks: 6, tickFormat: ".0e", grid: true },
            color: { legend: true, domain: ["1 - exp(-σδ)", "σδ, at most 1"], range: ["#a23b78", "#b45b1b"] },
            marks: [
                Plot.line(err, { x: "n", y: "e", stroke: "k", strokeWidth: 2 }),
                Plot.ruleX([n], { stroke: "#888888", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"err": _err, "n": _n},
        width=310, height=290,
    )
    _depth = f"{ray_result['depth']:.3f} m" if ray_result["opacity"] > 1e-9 else "not defined"
    mo.vstack(
        [
            ray,
            mo.hstack([ray_plot, err_plot], justify="start", gap=1),
            mo.md(rf"""
            Opacity of the pixel: {ray_result["opacity"]:.4f} by marching, {ray_result["exact"]:.4f} exact, {ray_result["linear"]:.4f} with the shortcut $\alpha = \sigma\delta$.
            Blue dashes: the mean depth of the weights, {_depth}. Right: the error for other step numbers. Errors below $10^{{-6}}$ show as $10^{{-6}}$.
            """),
        ],
        gap=0.6,
    )
    return (ray_result,)


@app.cell(hide_code=True)
def _(mo, ray, ray_result):
    _q = ray.values["q"]
    mo.md(rf"""
    **Analogy.** You check a dark hallway for a rope and touch the air once at each step. A thick curtain stops you, but a thin rope can hang between two touches.

    **Do.** Predict first, then drag to check:

    1. Raise the peak density to 100. Where does the weight go: to the middle of the surface, or to its front?
    2. Set $q$ to 0.01 and the peak to 100. Drag $N$ slowly. What does the opacity do?
    3. Compare the two error curves at the start values. Which one falls faster?

    **Observe.** The step is {ray_result["step"] * 100:.0f} cm long and the surface about {4 * _q * 100:.0f} cm thick (four times $q$).
    With steps shorter than $q$ the error is tiny. With longer steps the result depends on luck: a sample hits the surface or not.
    The largest single weight is {ray_result["largest"]:.2f}. The mean depth is {ray_result["best"]:.3f} m with 4,000 steps, before the middle at 2.4 m.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ray = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_ray])
    return (check_ray,)


@app.cell(hide_code=True)
def _(check_ray, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_ray.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A depth from weights, and its trap

    The weights say where the light of a pixel comes from. So they also give a depth, the weighted mean:

    $$\hat z = \frac{\sum_i w_i\,t_i}{\sum_i w_i}.$$

    This is the expected depth. It is smooth, so a training loss can use it. On one solid surface it is right.
    What happens at the edge of a cup? There one pixel sees a part of the cup and a part of the wall behind it.
    A mean lies between its values (T3), and between cup and wall there is only air.
    The median depth takes the place where half of the weight is reached. It always lands on one of the two surfaces.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    edge = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"w_\text{cup} &= \alpha = \note{aa}{\tangle{a}},\qquad w_\text{wall} = 1 - \alpha \\[4pt]"
                r"z_\text{cup} &= \note{zf}{\tangle{zf}}\ \text{m},\qquad z_\text{wall} = \note{zb}{\tangle{zb}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "a": {"value": 0.4, "min_value": 0.0, "max_value": 1.0, "step": 0.02, "digits": 2, "color": WEIGHT},
                "zf": {"value": 0.8, "min_value": 0.3, "max_value": 1.5, "step": 0.05, "digits": 2, "color": STATE},
                "zb": {"value": 2.0, "min_value": 1.6, "max_value": 4.0, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={"aa": "share of the cup in the pixel", "zf": "depth of the cup", "zb": "depth of the wall"},
            theme="light",
        )
    )
    return (edge,)


@app.cell(hide_code=True)
def _(ObservablePlot, edge, mo):
    _v = edge.values
    edge_result = two_surfaces(_v["a"], _v["zf"], _v["zb"])
    _shares = np.linspace(1.0, 0.0, 41)
    _scan = [two_surfaces(float(a), _v["zf"], _v["zb"]) for a in _shares]
    _rows = [{"x": float(1 - a), "z": r["expected"], "k": "expected depth"} for a, r in zip(_shares, _scan)]
    _rows += [{"x": float(1 - a), "z": r["median"], "k": "median depth"} for a, r in zip(_shares, _scan)]
    edge_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 24, marginRight: 60,
            x: { label: "way across the soft edge: cup (0) to wall (1)", domain: [0, 1] },
            y: { label: "depth, m", domain: [0, zb * 1.15], grid: true },
            color: { legend: true, domain: ["expected depth", "median depth"], range: ["#246bce", "#147a68"] },
            marks: [
                Plot.ruleY([zf, zb], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.text([{ z: zf, t: "cup" }, { z: zb, t: "wall" }], { x: 1, y: "z", text: "t", dx: 22, fill: "#222222" }),
                Plot.line(rows, { x: "x", y: "z", stroke: "k", strokeWidth: 2, curve: "step-before", filter: d => d.k == "median depth" }),
                Plot.line(rows, { x: "x", y: "z", stroke: "k", strokeWidth: 2, filter: d => d.k == "expected depth" }),
                Plot.dot(now, { x: "x", y: "z", fill: "k", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "zf": _v["zf"], "zb": _v["zb"],
                   "now": [{"x": 1 - _v["a"], "z": edge_result["expected"], "k": "expected depth"},
                           {"x": 1 - _v["a"], "z": edge_result["median"], "k": "median depth"}]},
        width=580, height=280,
    )
    edge_gap = min(abs(edge_result["expected"] - _v["zf"]), abs(edge_result["expected"] - _v["zb"]))
    mo.vstack(
        [
            edge,
            edge_plot,
            mo.md(rf"""
            Expected depth {edge_result["expected"]:.2f} m, median depth {edge_result["median"]:.2f} m.
            The expected depth lies {edge_gap * 100:.0f} cm away from the nearest surface.
            """),
        ],
        gap=0.6,
    )
    return edge_gap, edge_result


@app.cell(hide_code=True)
def _(edge, edge_gap, edge_result, mo):
    _v = edge.values
    mo.md(rf"""
    **Analogy.** One half of a class lives in the north of the city, one half in the south. The mean address is the river.

    **Do.** Predict first, then drag to check:

    1. Drag $\alpha$ from 1 to 0. Where does each of the two depths go?
    2. Bring the wall close to the cup. How far off is the mean now?
    3. Find the $\alpha$ where the expected depth is worst.

    **Observe.** The worst case is $\alpha = 0.5$, with an error of {abs(_v["zb"] - _v["zf"]) / 2 * 100:.0f} cm for this wall. Now it is {edge_gap * 100:.0f} cm.
    A point cloud from such a depth map has a veil of points between cup and wall.
    The median jumps and has no useful slope, so training keeps the mean, here {edge_result["expected"]:.2f} m.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_edge = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_edge])
    return (check_edge,)


@app.cell(hide_code=True)
def _(check_edge, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_edge.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: from thin layers to the exponential": mo.md(r"""
            Why an exponential? T1 says that the loss is in proportion to the light itself: $dT/dt = -\sigma T$.
            Divide by $T$ and integrate from 0 to $d$: $\ln T(d) - \ln T(0) = -\int_0^d \sigma\,dt$. At the start $T(0) = 1$, so

            $$T(d) = \exp\Big(-\int_0^d \sigma(t)\,dt\Big).$$

            For a uniform fog the integral is $\sigma d$. The general form also holds if the density changes along the ray.
            `test_decay_solves_the_layer_rule` multiplies 200,000 thin layers. `test_photons_follow_the_decay` counts random photons.
            """),
            "Derivation: the size of the step error": mo.md(r"""
            Why is $1 - e^{-\sigma\delta}$ better than $\sigma\delta$? For a constant density the product of all steps is

            $$\prod_{i=1}^{N} e^{-\sigma\delta} = e^{-\sigma N\delta} = e^{-\sigma d}.$$

            That is exact for every $N$. The only error left comes from the change of $\sigma$ inside a step.
            The exponential is a series, $e^{-\sigma\delta} = 1 - \sigma\delta + \tfrac{1}{2}(\sigma\delta)^2 - \dots$, and the shortcut stops after $\sigma\delta$.
            Each step loses about $\tfrac{1}{2}(\sigma\delta)^2$, and there are $N = d/\delta$ steps. So the total error shrinks only with $\delta$.
            `test_marching_converges_and_linear_is_first_order` finds a factor near 2 for twice the steps.
            """),
            "Derivation: the weights sum to 1 - T": mo.md(r"""
            Why is this worth a check? The sum is the opacity map, and it divides the expected depth.
            Each weight is a drop of the light: $w_i = T_i\,\alpha_i = T_i - T_{i+1}$.
            The sum of all drops is the total drop, $T_1 - T_{N+1} = 1 - T$.
            `test_weights_sum_to_the_opacity` checks it for both rules of $\alpha$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured_depth()
    mo.md(rf"""
    ## 4. On a robot

    The testbed [`real2sim2real/`](../../real2sim2real/README.md) turns photos of a table into a scene for a simulator.
    One step carves each object out of depth maps. The depth must therefore agree between all views.
    The plugin [`splat_depth.py`](../../real2sim2real/plugins/splat_depth.py) renders the expected depth of section 3 from the scene splat.
    A pixel with an opacity below {_m["min_alpha"]} gets no depth: too little of its light comes from the splat.

    On one public photo scene the report compares two depth sources with the triangulated points:

    | Depth source | Median depth error |
    |:---|---:|
    | A network that looks at one photo at a time | {(math.exp(_m["network"]) - 1) * 100:.1f} % |
    | Expected depth of the splat, fitted to many photos together | {(math.exp(_m["splat"]) - 1) * 100:.1f} % |

    Source: [`mipnerf360_counter_scene.json`](../../real2sim2real/results/mipnerf360_counter_scene.json). One scene, so take it as an example.
    The points come from the same photos, and they are not a laser measurement.

    The next notebooks go deeper into each part:

    | Question | Notebook |
    |:---|:---|
    | How does a splat replace the steps of a ray? | [Gaussian splatting](../real2sim2real/30_gaussian_splatting.py) |
    | What if rays hit Gaussians in the order of each ray? | [Ray tracing Gaussian particles](../real2sim2real/31_3dgrt_ray_tracing.py) |
    | What does a loss on the depth change? | [Reconstruction in the chain](../real2sim2real/05_recon_depth_loss.py) |
    | What fills the places that no photo saw? | [Opacity-mixed flow matching](../real2sim2real/34_artifixer_opacity_mixing.py) |

    A robot in such a scene runs in your browser in the
    [Real2Sim2Real playground](https://huggingface.co/spaces/anatolicvs/real2sim2real-playground).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Teach back

            **Teach back.** A ray crosses two layers with $\alpha_1 = 0.5$ at 1 m and $\alpha_2 = 0.5$ at 2 m. Behind them is nothing.
            What are the weights, the opacity and the expected depth? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The first layer takes 0.5. Half of the light is left, and the second layer takes half of it: 0.25.
            The opacity is 0.75. The expected depth is $(0.5 \cdot 1 + 0.25 \cdot 2) / 0.75 = {two_surfaces(0.5, 1.0, 2.0, 0.5)["expected"]:.2f}$ m.
            """)}),
            mo.md(r"""
            **Gap check.** If the weight 0.25 did not come, reread section 2. If you forgot to divide by 0.75, reread section 3.
            The next notebook gives the camera a shutter and a lens: [Motion and focus](09_motion_and_focus.py).
            Splats continue the idea of this one: [Gaussian splatting](../real2sim2real/30_gaussian_splatting.py).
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
