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
def gaussian_pdf(x, mu, var):
    """Density of N(mu, var) at x (x can be an array)."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * (x - mu) ** 2 / var) / math.sqrt(2.0 * math.pi * var)


@app.function
def kalman_update(mu, var, z, r):
    """Measurement update in 1D. Returns (posterior mean, posterior variance, gain K)."""
    k = var / (var + r)
    return mu + k * (z - mu), (1.0 - k) * var, k


@app.function
def kalman_predict(mu, var, u, q):
    """Prediction for x' = x + u + w with w ~ N(0, q). Returns (predicted mean, predicted variance)."""
    return mu + u, var + q


@app.function
def steady_state(q, r):
    """Fixed point of predict + update for a random walk measured at every step.

    The predicted variance solves P^2 - q P - q r = 0, so P = (q + sqrt(q^2 + 4 q r)) / 2.
    """
    p_bar = (q + math.sqrt(q * q + 4.0 * q * r)) / 2.0
    k = p_bar / (p_bar + r)
    return {"p_bar": p_bar, "k": k, "p": (1.0 - k) * p_bar}


@app.function
def gain_sequence(q, r, var0, n):
    """The gains K_1 ... K_n of a filter that starts with variance var0."""
    gains, var = [], var0
    for _ in range(n):
        var = var + q
        k = var / (var + r)
        gains.append(k)
        var = (1.0 - k) * var
    return np.array(gains)


@app.function
def simulate(q, r, n, seed, mu0=0.0, var0=10.0):
    """A random walk x' = x + w, measured with noise r, and the filter estimate. Seeded."""
    rng = np.random.default_rng(seed)
    truth = np.cumsum(rng.normal(0.0, math.sqrt(q), n))
    z = truth + rng.normal(0.0, math.sqrt(r), n)
    mu, var = mu0, var0
    means, variances = [], []
    for zt in z:
        mu, var = kalman_predict(mu, var, 0.0, q)
        mu, var, _ = kalman_update(mu, var, zt, r)
        means.append(mu)
        variances.append(var)
    return {"truth": truth, "z": z, "mu": np.array(means), "var": np.array(variances)}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("In 1D, what does the Kalman gain K tell you?",
         "The share of the gap z - mu that the update takes: K = $\\sigma^{2}$ / ($\\sigma^{2}$ + r), between 0 and 1."),
        ("Why is the posterior variance smaller than the prior variance and smaller than r?",
         "Information adds: 1/$\\sigma'^{2}$ = 1/$\\sigma^{2}$ + 1/r. Each term is positive."),
        ("A random walk is measured at every step. What does the steady-state gain depend on?",
         "Only on the ratio q/r. Scale q and r by the same factor, and K stays the same."),
        ("Write the prediction step for x' = x + u + w, w ~ N(0, q).",
         "$\\mu_{\\mathrm{bar}}$ = mu + u, $\\sigma_{\\mathrm{bar}}^{2}$ = $\\sigma^{2}$ + q. Prediction moves the mean and adds doubt."),
        ("Which noise is Q and which is R in the Freiburg SS23 slides, and in Thrun's book?",
         "SS23 slides: Q motion noise, R measurement noise. Thrun's book: R motion, Q measurement."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Gaussian: mean and variance",
         "A Gaussian density is fixed by two numbers: its mean and its variance."),
        ("T2", "Bayes: multiply the evidence",
         "Bayes rule: the updated density is the prior density times the likelihood, scaled to area 1."),
        ("T3", "Independent variances add",
         "The variance of a sum of two independent random variables is the sum of their variances."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("U", "Update: a weighted mean", ["T1", "T2"]),
        ("P", "Prediction adds q", ["T1", "T3"]),
        ("S", "Gain settles, set by q/r", ["U", "P"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A sensor reading is modeled as N(z, r). What does r describe?",
         "The spread of the readings around the truth",
         ["The average offset of the readings from the truth", "The spread of the robot's motion between readings"],
         "r is the variance of the sensor noise. A constant offset is a bias, and the spread of the motion is q. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 1."),
        ("footing", "A prior belief meets a measurement. Up to scale, what is the updated density?",
         "The prior times the likelihood",
         ["The prior plus the likelihood", "The likelihood alone", "The mean of prior and likelihood"],
         "Bayes rule multiplies the two. With a sum, either source could win alone. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 1."),
        ("footing", "x and w are independent, with variances 4 and 1. What is the variance of x + w?",
         "5", ["3", "4", "2.5"],
         "Variances of independent terms add: 4 + 1 = 5. Standard deviations do not add, so 2 + 1 = 3 is the trap. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        (1, "The belief has variance 4 and the sensor has variance 1. Where does the updated mean land?",
         "80 % of the way from the belief to the reading",
         ["20 % of the way from the belief to the reading", "50 % of the way from the belief to the reading",
          "Right at the reading"],
         "K = 4 / (4 + 1) = 0.8. The mean moves towards the source with less doubt, here the sensor. "
         "The answer 20 % swaps the roles of the two variances; 50 % ignores them."),
        (1, "You drag z far away from the belief. What happens to the updated variance?",
         "It stays the same", ["It grows with the distance", "It shrinks with the distance"],
         "The updated variance is (1 - K) times the prior variance. K uses only the two variances (T1, T2), never z."),
        (2, "You double both q and r. What happens to the steady gain?",
         "It stays the same", ["It doubles as well", "It falls to half"],
         "The steady gain depends only on q/r (second derivation). Doubling both keeps the ratio."),
        (2, "A belief with variance 2 goes through one prediction with q = 0.5. What is the predicted variance?",
         "2.5", ["1.5", "2", "1"],
         "Prediction adds the motion noise: 2 + 0.5 = 2.5 (T3). Doubt only grows between two measurements."),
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
def test_update_is_a_weighted_average():
    for mu, var, z, r in [(0.0, 1.0, 2.0, 1.0), (5.0, 0.1, -3.0, 4.0), (-1.0, 9.0, 1.0, 0.01)]:
        post, _, k = kalman_update(mu, var, z, r)
        assert 0.0 < k < 1.0
        assert min(mu, z) <= post <= max(mu, z)


@app.function
def test_information_adds():
    _, post_var, _ = kalman_update(0.0, 2.0, 1.0, 3.0)
    assert abs(1.0 / post_var - (1.0 / 2.0 + 1.0 / 3.0)) < 1e-12


@app.function
def test_update_equals_the_product_of_two_gaussians():
    mu, var, z, r = 1.0, 2.0, 4.0, 0.5
    x = np.linspace(-15.0, 20.0, 200_001)
    product = gaussian_pdf(x, mu, var) * gaussian_pdf(x, z, r)
    product /= np.trapezoid(product, x)
    mean = np.trapezoid(x * product, x)
    variance = np.trapezoid((x - mean) ** 2 * product, x)
    post, post_var, _ = kalman_update(mu, var, z, r)
    assert abs(mean - post) < 1e-6 and abs(variance - post_var) < 1e-6


@app.function
def test_gain_sequence_reaches_the_closed_form():
    q, r = 0.3, 2.0
    assert abs(gain_sequence(q, r, 10.0, 500)[-1] - steady_state(q, r)["k"]) < 1e-12


@app.function
def test_steady_state_depends_only_on_the_ratio():
    assert abs(steady_state(0.2, 1.0)["k"] - steady_state(2.0, 10.0)["k"]) < 1e-12


@app.function
def test_simulated_error_matches_the_steady_state_variance():
    # Errors of a consistent filter have variance P. 50,000 steps estimate it to about 1 %;
    # a 10 % tolerance fails a correct filter with a probability far below 1e-6.
    q, r = 0.5, 2.0
    run = simulate(q, r, 50_000, seed=3)
    mse = float(np.mean((run["mu"][1000:] - run["truth"][1000:]) ** 2))
    assert abs(mse / steady_state(q, r)["p"] - 1.0) < 0.10


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(): gain 0.8, predicted variance 2.5, the ratio rule, the variance of a sum.
    assert abs(kalman_update(0.0, 4.0, 3.0, 1.0)[2] - 0.8) < 1e-12
    assert abs(kalman_predict(0.0, 2.0, 0.0, 0.5)[1] - 2.5) < 1e-12
    assert abs(steady_state(1.0, 2.0)["k"] - steady_state(2.0, 4.0)["k"]) < 1e-12
    # Variance of x + w with variances 4 and 1 from 400,000 seeded draws. The sample variance has a relative
    # standard error of about sqrt(2 / 400,000) = 0.22 %; a 2 % tolerance fails a correct claim with p < 1e-12.
    rng = np.random.default_rng(11)
    total = rng.normal(0.0, 2.0, 400_000) + rng.normal(0.0, 1.0, 400_000)
    assert abs(float(np.var(total)) / 5.0 - 1.0) < 0.02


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
    return DATA, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Kalman filter in one dimension

    A robot holds a belief about its position, with some doubt. A sensor reads the position, with its own doubt.
    The Kalman filter blends the two into one belief. This notebook lets you move every number of that blend.

    | Where this idea lives in the repository | File |
    |---|---|
    | EKF lesson, Freiburg sheet 07 | [`mobile_robotics/sheet07_ekf/`](../../mobile_robotics/sheet07_ekf/README.md) |
    | PoRA chapter 12 notes | [`pora_solutions/_notes/ch12-kalman-filter.md`](../../pora_solutions/_notes/ch12-kalman-filter.md) |
    | Kalman filter in the control lesson | [`fundamentals/closed_loop/kalman.py`](../../fundamentals/closed_loop/kalman.py) |

    Notation: $q$ is the motion noise variance and $r$ is the measurement noise variance.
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
    ## 1. The update: two opinions become one

    The robot holds two opinions about one position: its belief and a sensor reading. Which one should it keep?
    Both carry information, so dropping one wastes it. Bayes rule (T2) says what to do: multiply the two densities.
    The belief is a Gaussian with mean $\mu$ and variance $\sigma^2$ (T1). The reading $z$ is a Gaussian with variance $r$.
    Their product is again a Gaussian. Its mean lies between $\mu$ and $z$, closer to the one with less doubt.
    The gain $K$ says how far the mean moves towards $z$.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    belief = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{belief}\quad & \mathcal{N}\big(\note{m}{\tangle{mu}},\ \note{v}{\tangle{s2}}\big) \\"
                r"\text{measurement}\quad & z = \note{zz}{\tangle{z}},\quad r = \note{rr}{\tangle{r}}"
                r"\end{aligned}"
            ),
            parameters={
                "mu": {"value": 0.0, "min_value": -10, "max_value": 10, "step": 0.1, "digits": 1, "color": STATE},
                "s2": {"value": 4.0, "min_value": 0.1, "max_value": 25, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "z": {"value": 3.0, "min_value": -10, "max_value": 10, "step": 0.1, "digits": 1, "color": DATA},
                "r": {"value": 1.0, "min_value": 0.05, "max_value": 25, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "m": "where the robot thinks it is",
                "v": "how unsure it is: the variance",
                "zz": "what the sensor reads",
                "rr": "how noisy the sensor is",
            },
            theme="light",
        )
    )
    return (belief,)


@app.cell(hide_code=True)
def _(ObservablePlot, belief, mo):
    _v, _v0 = belief.values, belief.committed_values
    post_mu, post_var, gain = kalman_update(_v["mu"], _v["s2"], _v["z"], _v["r"])
    _post0 = kalman_update(_v0["mu"], _v0["s2"], _v0["z"], _v0["r"])
    _spread = 4.0 * max(_v["s2"], _v["r"]) ** 0.5
    _xs = np.linspace(min(_v["mu"], _v["z"]) - _spread, max(_v["mu"], _v["z"]) + _spread, 241)
    _rows = []
    for _name, _m, _var in [("belief", _v["mu"], _v["s2"]), ("measurement", _v["z"], _v["r"]),
                             ("updated belief", post_mu, post_var)]:
        _rows += [{"x": float(_x), "y": float(_y), "curve": _name} for _x, _y in zip(_xs, gaussian_pdf(_xs, _m, _var))]
    _before = [{"x": float(_x), "y": float(_y)} for _x, _y in zip(_xs, gaussian_pdf(_xs, _post0[0], _post0[1]))]
    update_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["belief", "measurement", "updated belief"],
                     range: ["#246bce", "#147a68", "#222222"] },
            y: { grid: true, label: "density" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "x", y: "y", stroke: "curve", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            belief,
            update_plot,
            mo.md(
                rf"""
                $K = \dfrac{{\sigma^2}}{{\sigma^2 + r}} = \dfrac{{{_v["s2"]:.2f}}}{{{_v["s2"]:.2f} + {_v["r"]:.2f}}} = {gain:.3f}$,
                so the mean moves {gain * 100:.0f} % of the way from {_v["mu"]:.1f} to {_v["z"]:.1f}: $\mu' = {post_mu:.2f}$.
                The new variance is ${post_var:.3f}$. Blue: belief. Teal: measurement. Black: updated belief.
                The dashed gray curve is the updated belief before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return gain, post_mu, post_var


@app.cell(hide_code=True)
def _(belief, gain, mo, post_var):
    _v = belief.values
    mo.md(rf"""
    **Analogy.** Two friends guess the length of a room. You trust the friend who guesses more consistently.
    The gain $K$ is the share of your trust that goes to the sensor.

    **Do.** Predict first, then drag to check:

    1. Drag $r$ close to 0.05. Where does the updated belief go?
    2. Make $\sigma^2$ equal to $r$. Where does $\mu'$ land?
    3. Drag $z$ far away. Does the updated variance change?

    **Observe.** Now $K = {gain:.3f}$. Information adds:
    $1/\sigma'^2 = 1/{_v["s2"]:.2f} + 1/{_v["r"]:.2f} = {1 / post_var:.3f}$.
    The updated variance never depends on $z$. Only the mean does.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_update = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_update])
    return (check_update,)


@app.cell(hide_code=True)
def _(check_update, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_update.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Predict, then update: the gain settles

    Updates alone would make the robot more and more certain. But the robot moves between two readings.
    Each move adds independent noise to the position. Independent variances add (T3), so the variance grows by $q$.
    Each update then removes doubt again. Does this tug of war settle, and where?
    At a balance, one prediction and one update return the same variance.
    That predicted variance $\bar P_\infty$ solves $\bar P^2 - q\,\bar P - q\,r = 0$.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    noise = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\bar P_\infty &= \frac{\note{qq}{\tangle{q}} + \sqrt{\tangle{q}^2 + 4 \cdot \tangle{q} \cdot \note{rr}{\tangle{r}}}}{2} \\[6pt]"
                r"K_\infty &= \frac{\bar P_\infty}{\bar P_\infty + \tangle{r}}"
                r"\end{aligned}"
            ),
            parameters={
                "q": {"value": 0.5, "min_value": 0.01, "max_value": 10, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "r": {"value": 2.0, "min_value": 0.05, "max_value": 20, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={"qq": "motion noise: doubt added by each move", "rr": "measurement noise"},
            theme="light",
        )
    )
    return (noise,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, noise):
    _q, _r = noise.values["q"], noise.values["r"]
    fixed = steady_state(_q, _r)
    _gains = gain_sequence(_q, _r, 10.0, 25)
    gain_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { domain: [0, 1], grid: true, label: "gain K" },
            x: { label: "step" },
            marks: [
                Plot.ruleY([kinf], { stroke: "#a23b78", strokeDasharray: "4,4" }),
                Plot.line(gains, { x: "t", y: "k", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(gains, { x: "t", y: "k", fill: "#a23b78", r: 2.5 }),
            ],
        })
        """,
        variables={"gains": [{"t": i + 1, "k": float(k)} for i, k in enumerate(_gains)], "kinf": fixed["k"]},
        width=300,
        height=260,
    )
    _run = simulate(_q, _r, 80, seed=7)
    _rows = [{"t": t, "truth": float(a), "z": float(b), "mu": float(m), "lo": float(m - 2 * s ** 0.5), "hi": float(m + 2 * s ** 0.5)}
             for t, (a, b, m, s) in enumerate(zip(_run["truth"], _run["z"], _run["mu"], _run["var"]))]
    track_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { grid: true, label: "position" },
            x: { label: "step" },
            marks: [
                Plot.areaY(rows, { x: "t", y1: "lo", y2: "hi", fill: "#246bce", fillOpacity: 0.15 }),
                Plot.dot(rows, { x: "t", y: "z", fill: "#147a68", r: 2 }),
                Plot.line(rows, { x: "t", y: "truth", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "t", y: "mu", stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=420,
        height=260,
    )
    mo.vstack(
        [
            noise,
            mo.hstack([gain_plot, track_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the gain $K_t$ of a filter that starts unsure ($\sigma_0^2 = 10$) settles at
                $K_\infty = {fixed["k"]:.3f}$ (dashed). Right: truth (gray), measurements (teal), estimate with $\pm 2\sigma$ (blue).
                Here $q/r = {_q / _r:.3f}$, $\bar P_\infty = {fixed["p_bar"]:.3f}$ and $P_\infty = {fixed["p"]:.3f}$.
                """
            ),
        ],
        gap=0.6,
    )
    return (fixed,)


@app.cell(hide_code=True)
def _(fixed, mo, noise):
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Double $q$ and double $r$. Does $K_\infty$ change?
    2. Make $q$ tiny. What does the filter do with new measurements after many steps?
    3. Make $r$ tiny. How closely does the blue line follow the teal dots?

    **Observe.** The steady gain depends only on $q/r$, now ${noise.values["q"] / noise.values["r"]:.3f}$.
    With $K_\infty = {fixed["k"]:.3f}$ the estimate keeps ${(1 - fixed["k"]) * 100:.0f}$ % of its old value at each step.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_steady = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_steady])
    return (check_steady,)


@app.cell(hide_code=True)
def _(check_steady, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_steady.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the product of two Gaussians": mo.md(r"""
            Why multiply? Bayes rule (T2): the updated density is the prior times the likelihood.
            Multiply the two densities and keep only the exponent:

            $$-\frac{1}{2}\left(\frac{(x-\mu)^2}{\sigma^2} + \frac{(x-z)^2}{r}\right)
              = -\frac{1}{2}\left(\frac{1}{\sigma^2} + \frac{1}{r}\right)x^2 + \left(\frac{\mu}{\sigma^2} + \frac{z}{r}\right)x + c.$$

            Why compare with a Gaussian? The exponent is a quadratic in $x$, and so is the exponent of a Gaussian (T1).
            So the product is a Gaussian, and its coefficients give its mean and variance.
            A Gaussian with mean $\mu'$ and variance $\sigma'^2$ has the exponent $-\tfrac{1}{2}x^2/\sigma'^2 + x\,\mu'/\sigma'^2 + c'$.
            Compare the two lines term by term:

            $$\frac{1}{\sigma'^2} = \frac{1}{\sigma^2} + \frac{1}{r}, \qquad \mu' = \sigma'^2\left(\frac{\mu}{\sigma^2} + \frac{z}{r}\right).$$

            Rewrite with $K = \sigma^2/(\sigma^2 + r)$: $\sigma'^2 = (1-K)\,\sigma^2$ and $\mu' = \mu + K\,(z-\mu)$.
            The test `test_update_equals_the_product_of_two_gaussians` checks this on a fine grid.
            """),
            "Derivation: the steady state": mo.md(r"""
            Why look for a balance? When the variance stops changing, the gain stops changing too.
            The filter then becomes a fixed blend of old estimate and new reading.
            At the balance, one predict and one update return the same predicted variance:
            $\bar P = \dfrac{\bar P\,r}{\bar P + r} + q$. Multiply by $\bar P + r$: $\bar P^2 - q\,\bar P - q\,r = 0$.
            The positive root is $\bar P_\infty = \tfrac{1}{2}\big(q + \sqrt{q^2 + 4qr}\big)$.
            Divide by $r$: $\bar P_\infty / r$ depends only on $q/r$, so $K_\infty$ does too.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 3. Teach back

            **Teach back.** Your GPS has noise $r = 4\,\text{m}^2$. Your prediction has $\bar\sigma^2 = 1\,\text{m}^2$.
            Which source do you trust more, and what is $K$? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"You trust the prediction more. $K = 1/(1+4) = 0.2$: the mean moves 20 % towards the GPS.")}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read deck `10-kalman` pages 12 to 14 of the Freiburg course (private copy) or Thrun's book, chapter 3.2.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 4. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
