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
def bayes_rule(prior, hit, false_alarm):
    """Bayes rule for a binary state x after one reading z. Works on an array of priors, too.

    prior = P(x), hit = P(z | x), false_alarm = P(z | not x).
    Returns P(z), eta = 1 / P(z), the posterior P(x | z) = eta * P(z | x) * P(x)
    and the likelihood ratio P(z | x) / P(z | not x).
    """
    evidence = hit * prior + false_alarm * (1.0 - prior)
    eta = 1.0 / evidence
    return {"evidence": evidence, "eta": eta, "posterior": eta * hit * prior, "ratio": hit / false_alarm}


@app.function
def natural_frequencies(prior, hit, false_alarm, total=10_000):
    """Expected counts among `total` cases (Gigerenzer and Hoffrage 1995).

    x: cases with the state x. hits: cases with x and the reading z. false_alarms: cases without x, with z.
    The share of hits among all readings z is P(x | z).
    """
    n_x = total * prior
    hits = n_x * hit
    false_alarms = (total - n_x) * false_alarm
    return {"x": n_x, "not_x": total - n_x, "hits": hits, "false_alarms": false_alarms,
            "share": hits / (hits + false_alarms)}


@app.function
def simulate_doors(prior, hit, false_alarm, n, seed):
    """Draw n doors and one reading per door, then count. Seeded.

    Returns the number m of readings "open", the share s of open doors among them,
    and the standard error sqrt(s (1 - s) / m) of that share.
    """
    rng = np.random.default_rng(seed)
    is_open = rng.random(n) < prior
    reads_open = rng.random(n) < np.where(is_open, hit, false_alarm)
    m = int(reads_open.sum())
    share = float(is_open[reads_open].mean())
    return {"readings": m, "share": share, "se": math.sqrt(share * (1.0 - share) / m)}


@app.function
def odds(p):
    """Odds of a probability: O = p / (1 - p)."""
    return p / (1.0 - p)


@app.function
def probability(o):
    """Probability of the odds o: p = o / (1 + o)."""
    return o / (1.0 + o)


@app.function
def posterior_odds(prior, ratio, n):
    """Odds form of Bayes rule after n independent readings with the same likelihood ratio.

    posterior odds = ratio**n * prior odds, with ratio = P(z | x) / P(z | not x).
    """
    return ratio**n * odds(prior)


@app.function
def log_odds_track(prior, ratio, n_max):
    """Log odds after k = 0, 1, ..., n_max readings: log O_k = log O_0 + k log(ratio)."""
    k = np.arange(n_max + 1)
    return math.log(odds(prior)) + k * math.log(ratio)


@app.function
def readings_to_flip(prior, ratio):
    """The fewest readings that put P(x | z_1:k) strictly on the side of 0.5 that the readings favor.

    Returns 0 if the prior already lies on that side, and None for ratio == 1: no reading moves the belief.
    The belief sits at exactly 0.5 after r = -log O_0 / log(ratio) readings, so the answer is floor(r) + 1.
    The 1e-9 guard keeps an exact tie at 0.5 a tie in spite of round-off.
    """
    step = math.log(ratio)
    if step == 0.0:
        return None
    r = -math.log(odds(prior)) / step
    if r < -1e-9:
        return 0
    return math.floor(r + 1e-9) + 1


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does the normalizer eta in P(x | z) = eta P(z | x) P(x) stand for?",
         "The factor eta equals 1 / P(z), with P(z) = P(z | x) P(x) + P(z | not x) P(not x). It makes the posterior sum to 1."),
        ("A detector fires for 90 % of the real events. Why can an alarm still mean that no event is likely?",
         "When the base rate is small, the false alarms of the many negatives outnumber the hits of the few positives."),
        ("Write Bayes rule in odds form.",
         "Posterior odds = likelihood ratio x prior odds. The likelihood ratio is P(z | x) / P(z | not x). The factor eta cancels."),
        ("Why do occupancy grids store log odds?",
         "Independent readings multiply the odds. The logarithm turns the product into a sum: one addition per reading and cell."),
        ("When does a reading leave the belief unchanged?",
         "When P(z | x) = P(z | not x). The likelihood ratio is 1, so the posterior odds equal the prior odds."),
        ("Which assumption lets you multiply the likelihood ratios of several readings?",
         "The readings are independent given the state (Markov assumption). One reading used twice breaks it and overcounts."),
    ]


@app.function
def test_posterior_matches_a_monte_carlo_count():
    # 400,000 doors at P(x) = 0.3, P(z | x) = 0.7, P(z | not x) = 0.2 give about 140,000 readings "open".
    # The share of open doors among them has a standard error of about 0.0013; P(z) has one of about 0.0008.
    # The tolerance 0.01 is more than 7 standard errors: a correct formula fails with a probability below 1e-12.
    prior, hit, false_alarm = 0.3, 0.7, 0.2
    run = simulate_doors(prior, hit, false_alarm, 400_000, seed=5)
    exact = bayes_rule(prior, hit, false_alarm)
    assert abs(run["share"] - exact["posterior"]) < 0.01
    assert abs(run["readings"] / 400_000 - exact["evidence"]) < 0.01
    assert abs(natural_frequencies(prior, hit, false_alarm)["share"] - exact["posterior"]) < 1e-12


@app.function
def test_simulation_spread_matches_its_standard_error():
    # 400 seeded runs of 4000 doors each. Their spread estimates the true standard error with a relative
    # error of about 1 / sqrt(2 * 399) = 3.5 %. The tolerance 20 % is more than 5 such errors:
    # a correct formula fails with a probability below 1e-7.
    runs = [simulate_doors(0.3, 0.7, 0.2, 4000, seed) for seed in range(400)]
    spread = float(np.std([r["share"] for r in runs], ddof=1))
    reported = float(np.mean([r["se"] for r in runs]))
    assert abs(spread / reported - 1.0) < 0.2


@app.function
def test_cab_problem_textbook_value():
    # Kahneman (2011), chapter 16, after Tversky and Kahneman (1982): 15 % of the cabs are blue,
    # the witness is right in 80 % of the cases, and Bayes rule gives 41 %.
    assert round(bayes_rule(0.15, 0.80, 0.20)["posterior"], 2) == 0.41


@app.function
def test_mammography_textbook_value():
    # Gigerenzer and Hoffrage (1995), the mammography problem: base rate 1 %, hit rate 80 %,
    # false alarm rate 9.6 %. Their answer is 7.8 %.
    assert round(100 * bayes_rule(0.01, 0.80, 0.096)["posterior"], 1) == 7.8


@app.function
def test_only_the_likelihood_ratio_matters():
    base = bayes_rule(0.15, 0.8, 0.2)["posterior"]
    for scale in (0.1, 0.5, 1.2):
        assert abs(bayes_rule(0.15, 0.8 * scale, 0.2 * scale)["posterior"] - base) < 1e-12
    # Equal rates carry no information: the posterior equals the prior.
    assert abs(bayes_rule(0.37, 0.6, 0.6)["posterior"] - 0.37) < 1e-12


@app.function
def test_odds_form_equals_repeated_bayes_rule():
    # Independent path: the probability form of Bayes rule, applied once per reading.
    prior, hit, false_alarm = 0.15, 0.8, 0.2
    belief = prior
    for n in range(1, 13):
        belief = bayes_rule(belief, hit, false_alarm)["posterior"]
        assert abs(belief - probability(posterior_odds(prior, hit / false_alarm, n))) < 1e-12


@app.function
def test_order_of_readings_does_not_matter():
    readings = [(0.9, 0.2), (0.3, 0.6), (0.7, 0.1), (0.5, 0.45)]  # (P(z_k | x), P(z_k | not x))
    results = []
    for order in (readings, readings[::-1], readings[1:] + readings[:1]):
        belief = 0.2
        for hit, false_alarm in order:
            belief = bayes_rule(belief, hit, false_alarm)["posterior"]
        results.append(belief)
    product = probability(odds(0.2) * math.prod(h / f for h, f in readings))
    assert max(results) - min(results) < 1e-12
    assert abs(results[0] - product) < 1e-12


@app.function
def test_log_odds_grow_by_a_constant_step():
    track = log_odds_track(0.3, 2.5, 20)
    assert np.allclose(np.diff(track), math.log(2.5), rtol=0.0, atol=1e-12)
    for k in (0, 7, 20):
        assert abs(math.exp(track[k]) / posterior_odds(0.3, 2.5, k) - 1.0) < 1e-12


@app.function
def test_readings_to_flip_matches_brute_force():
    # Brute force: multiply the odds by the ratio, one reading after the other, until they pass 1.
    for prior in (0.01, 0.07, 0.3, 0.62, 0.93):
        for ratio in (0.3, 0.7, 1.3, 2.9, 7.1):
            o, k = odds(prior), 0
            while (o <= 1.0) if ratio > 1.0 else (o >= 1.0):
                o *= ratio
                k += 1
            assert readings_to_flip(prior, ratio) == k
    assert readings_to_flip(0.2, 4.0) == 2  # odds 0.25 * 4 = 1 is a tie at 0.5, not a pass
    assert readings_to_flip(0.4, 1.0) is None


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Bayes rule and base rates

    A robot drives along a corridor, and its door detector reports "open". How sure should the robot be?
    The answer needs the error rates of the detector. It also needs the base rate: the share of doors that stand open.
    Bayes rule combines these numbers. This notebook lets you move each of them.

    | Where this idea lives in the repository | File |
    |---|---|
    | Bayes rule lesson, Freiburg sheet 03: `bayes_rule`, `natural_frequencies`, `repeated_measurements` | [`mobile_robotics/sheet03_bayes/`](../../mobile_robotics/sheet03_bayes/README.md) |
    | Bayes rule over two places, sheet 05 Ex 1c: `posterior` | [`mobile_robotics/sheet05_sensor_models/solution.py`](../../mobile_robotics/sheet05_sensor_models/solution.py) |
    | Odds and log odds of one map cell, sheet 08 Ex 2 | [`mobile_robotics/sheet08_mapping/README.md`](../../mobile_robotics/sheet08_mapping/README.md) |

    Notation: $x$ means "the door stands open", and $\neg x$ means "the door stands closed". The reading $z$ is the report "open".
    All logarithms here are natural logarithms.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Bayes rule: weigh each cause by how often it occurs

    The report "open" has two possible causes. Either the door stands open and the detector works.
    Or the door stands closed and the detector errs. Bayes rule weighs each cause by its prior:

    $$P(x \mid z) = \eta\, P(z \mid x)\, P(x), \qquad \eta^{-1} = P(z \mid x)\, P(x) + P(z \mid \neg x)\, P(\neg x).$$

    The normalizer $\eta$ makes the two weights sum to one. The prior $P(x)$ is the base rate.
    Source: Thrun, Burgard and Fox, *Probabilistic Robotics* (2005), section 2.2, and Freiburg deck `05-prob-intro` p14-15.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    sensor = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"P(x \mid z) &= \eta\, P(z \mid x)\, P(x) = \eta \cdot \note{h}{\tangle{hit}} \cdot \note{p}{\tangle{prior}} \\"
                r"\eta^{-1} &= \tangle{hit} \cdot \tangle{prior} + \note{f}{\tangle{fa}} \cdot (1 - \tangle{prior})"
                r"\end{aligned}"
            ),
            parameters={
                "hit": {"value": 0.80, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": DATA},
                "prior": {"value": 0.15, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "fa": {"value": 0.20, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "h": {"text": "hit rate: reads open at open doors", "side": "top"},
                "p": {"text": "base rate: share of open doors", "side": "top"},
                "f": {"text": "false alarms: reads open at closed doors", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (sensor,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sensor):
    _v, _v0 = sensor.values, sensor.committed_values
    bayes = bayes_rule(_v["prior"], _v["hit"], _v["fa"])
    counts = natural_frequencies(_v["prior"], _v["hit"], _v["fa"], total=10_000)
    simulated = simulate_doors(_v["prior"], _v["hit"], _v["fa"], 20_000, seed=4)
    _parts = [
        ("all 10,000 doors", "open door", 0.0, counts["x"], "white"),
        ("all 10,000 doors", "closed door", counts["x"], 10_000.0, "dark"),
        ("doors that read open", "hit", 0.0, counts["hits"], "white"),
        ("doors that read open", "false alarm", counts["hits"], counts["hits"] + counts["false_alarms"], "white"),
    ]
    _bars = [{"row": r, "part": p, "x1": float(a), "x2": float(b), "mid": float((a + b) / 2),
              "label": f"{b - a:.0f}" if b - a >= 900 else "", "ink": ink} for r, p, a, b, ink in _parts]
    doors_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 140,
            x: { domain: [0, 10000], grid: true, label: "number of doors" },
            y: { domain: ["all 10,000 doors", "doors that read open"], label: null },
            color: { legend: true, domain: ["open door", "closed door", "hit", "false alarm"],
                     range: ["#a23b78", "#cfcfcf", "#147a68", "#b45b1b"] },
            marks: [
                Plot.barX(bars, { y: "row", x1: "x1", x2: "x2", fill: "part", inset: 1 }),
                Plot.text(bars.filter(d => d.ink === "white"),
                          { y: "row", x: "mid", text: "label", fill: "white", fontSize: 12, fontWeight: 600 }),
                Plot.text(bars.filter(d => d.ink !== "white"),
                          { y: "row", x: "mid", text: "label", fill: "#222222", fontSize: 12, fontWeight: 600 }),
            ],
        })
        """,
        variables={"bars": _bars},
        width=520,
        height=200,
    )
    _grid = np.linspace(0.0, 1.0, 101)
    _now = bayes_rule(_grid, _v["hit"], _v["fa"])["posterior"]
    _then = bayes_rule(_grid, _v0["hit"], _v0["fa"])["posterior"]
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 1], grid: true, label: "base rate P(x)" },
            y: { domain: [0, 1], grid: true, label: "P(x | z)" },
            marks: [
                Plot.line(diagonal, { x: "p", y: "q", stroke: "#888888", strokeDasharray: "1,4" }),
                Plot.line(before, { x: "p", y: "q", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "p", y: "q", stroke: "#222222", strokeWidth: 2 }),
                Plot.ruleX(point, { x: "p", y1: 0, y2: "q", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(beforePoint, { x: "p", y: "q", stroke: "#888888", strokeWidth: 1.5, r: 7 }),
                Plot.dot(point, { x: "p", y: "q", fill: "#222222", r: 5 }),
            ],
        })
        """,
        variables={
            "curve": [{"p": float(p), "q": float(q)} for p, q in zip(_grid, _now)],
            "before": [{"p": float(p), "q": float(q)} for p, q in zip(_grid, _then)],
            "diagonal": [{"p": 0.0, "q": 0.0}, {"p": 1.0, "q": 1.0}],
            "point": [{"p": float(_v["prior"]), "q": float(bayes["posterior"])}],
            "beforePoint": [{"p": float(_v0["prior"]),
                             "q": float(bayes_rule(_v0["prior"], _v0["hit"], _v0["fa"])["posterior"])}],
        },
        width=380,
        height=260,
    )
    mo.vstack(
        [
            sensor,
            mo.hstack([doors_plot, curve_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Of 10,000 doors, {counts["x"]:.0f} stand open and {counts["not_x"]:.0f} stand closed.
                The detector reads "open" at {counts["hits"]:.0f} open doors and at {counts["false_alarms"]:.0f} closed doors.
                So $P(x \mid z) = {counts["hits"]:.0f} / ({counts["hits"]:.0f} + {counts["false_alarms"]:.0f}) = {counts["share"]:.3f}$.
                The formula agrees: $\eta = 1 / {bayes["evidence"]:.4f} = {bayes["eta"]:.3f}$ and $\eta \cdot {_v["hit"]:.2f} \cdot {_v["prior"]:.2f} = {bayes["posterior"]:.3f}$.
                A seeded simulation of 20,000 doors gives {simulated["readings"]} readings "open".
                Of these, a share of {simulated["share"]:.3f} comes from open doors, with a standard error of {simulated["se"]:.3f}.

                Left: open doors (magenta), closed doors (gray), hits (teal) and false alarms (orange).
                Right: $P(x \mid z)$ for every base rate (black). The dotted diagonal means "no information".
                The dashed gray curve and the gray ring show the state before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (bayes,)


@app.cell(hide_code=True)
def _(bayes, mo, sensor):
    _v = sensor.values
    _half = bayes_rule(_v["prior"], _v["hit"] / 2, _v["fa"] / 2)["posterior"]
    mo.md(rf"""
    **Analogy.** A metal detector on a beach beeps. Most beeps come from bottle caps, not from rings, because caps are far more common.
    A better detector helps, but a rare find stays rare.

    **Do.** Predict first, then drag to check:

    1. Drag the base rate $P(x)$ down to 0.01. Does the report "open" still make an open door likely?
    2. Halve both detector rates. Does $P(x \mid z)$ change?
    3. Set the false alarm rate equal to the hit rate. What does the report tell the robot now?

    **Observe.** The report multiplies the odds of an open door by $\lambda = P(z \mid x) / P(z \mid \neg x) = {bayes["ratio"]:.2f}$.
    It moves the belief from the base rate ${_v["prior"]:.2f}$ to ${bayes["posterior"]:.3f}$.
    With both rates halved, $P(x \mid z)$ stays ${_half:.3f}$: only their ratio counts.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Odds: each reading multiplies the odds

    Odds compare the two causes directly: $O(x) = P(x) / P(\neg x)$. Divide Bayes rule for $x$ by Bayes rule for $\neg x$.
    The normalizer $\eta$ cancels, and the odds form remains:

    $$\text{posterior odds} = \text{likelihood ratio} \times \text{prior odds}, \qquad \lambda = \frac{P(z \mid x)}{P(z \mid \neg x)}.$$

    Now the robot takes $n$ readings $z_{1:n} = z_1, \dots, z_n$, independent given the state. Their ratios multiply.
    The logarithm turns the product into a sum: $\log O_n = \log O_0 + n \log \lambda$. Occupancy grids use this sum in every cell.
    One reading used twice is no second reading: sheet 03 shows this trap.
    Sources: Jaynes, *Probability Theory* (2003), chapter 4; Thrun et al. (2005), section 4.2; Freiburg deck `12-occupancy-mapping` p26-30.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    repeat = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\underbrace{O(x \mid z_{1:n})}_{\text{posterior odds}} &= "
                r"\underbrace{\note{lr}{\tangle{lam}}^{\,n}}_{\text{likelihood ratio}^{\,n}} \cdot "
                r"\underbrace{\frac{\note{p}{\tangle{p0}}}{1 - \tangle{p0}}}_{\text{prior odds}} \\"
                r"\log O(x \mid z_{1:n}) &= \log \frac{\tangle{p0}}{1 - \tangle{p0}} + \note{nn}{\tangle{n}} \cdot \log \tangle{lam}"
                r"\end{aligned}"
            ),
            parameters={
                "lam": {"value": 4.0, "min_value": 0.1, "max_value": 10.0, "step": 0.1, "digits": 1, "color": DATA},
                "p0": {"value": 0.15, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "n": {"value": 3, "min_value": 0, "max_value": 30, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "lr": {"text": "likelihood ratio: hit rate over false alarms", "side": "top"},
                "p": {"text": "base rate before any reading", "side": "top"},
                "nn": {"text": "number of independent readings", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (repeat,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, repeat):
    _v, _v0 = repeat.values, repeat.committed_values
    n_read = int(round(_v["n"]))
    flip = readings_to_flip(_v["p0"], _v["lam"])
    # Show the readings up to n and up to the flip, with a margin of two, and at least 10.
    _k_max = min(30, max(10, n_read + 2, (flip or 0) + 2))
    track = log_odds_track(_v["p0"], _v["lam"], _k_max)
    _then = log_odds_track(_v0["p0"], _v0["lam"], _k_max)
    odds_n = posterior_odds(_v["p0"], _v["lam"], n_read)
    _rows = [{"k": k, "l": float(l), "p": float(probability(math.exp(l))), "taken": k <= n_read}
             for k, l in enumerate(track)]
    _before = [{"k": k, "l": float(l), "p": float(probability(math.exp(l)))} for k, l in enumerate(_then)]
    _steps = [{"k": k, "lo": float(track[k - 1]), "hi": float(track[k])} for k in range(1, n_read + 1)]
    _shared = {"rows": _rows, "before": _before, "steps": _steps, "n": n_read, "kmax": _k_max}
    log_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, kmax], label: "readings k" },
            y: { grid: true, label: "log odds" },
            marks: [
                Plot.ruleX([n], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.ruleY([0], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "k", y: "l", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "k", y: "l", stroke: "#bbbbbb" }),
                Plot.ruleX(steps, { x: "k", y1: "lo", y2: "hi", stroke: "#147a68", strokeWidth: 3 }),
                Plot.dot(rows.filter(d => d.taken), { x: "k", y: "l", fill: "#222222", r: 3 }),
                Plot.dot(rows.filter(d => !d.taken), { x: "k", y: "l", fill: "#bbbbbb", r: 2.5 }),
                Plot.dot(rows.slice(0, 1), { x: "k", y: "l", fill: "#a23b78", r: 6 }),
            ],
        })
        """,
        variables=_shared,
        width=450,
        height=260,
    )
    prob_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, kmax], label: "readings k" },
            y: { domain: [0, 1], grid: true, label: "P(x | z_1:k)" },
            marks: [
                Plot.ruleX([n], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.ruleY([0.5], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "k", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "k", y: "p", stroke: "#bbbbbb" }),
                Plot.line(rows.filter(d => d.taken), { x: "k", y: "p", stroke: "#222222", strokeWidth: 2 }),
                Plot.dot(rows.filter(d => d.taken), { x: "k", y: "p", fill: "#222222", r: 3 }),
                Plot.dot(rows.slice(0, 1), { x: "k", y: "p", fill: "#a23b78", r: 6 }),
            ],
        })
        """,
        variables=_shared,
        width=450,
        height=260,
    )

    def _num(v):
        """A number as LaTeX: fixed point in a middle range, else a power of ten."""
        if 1e-3 <= abs(v) < 1e4:
            return f"{v:.3f}"
        e = math.floor(math.log10(abs(v)))
        return rf"{v / 10**e:.2f} \times 10^{{{e}}}"

    mo.vstack(
        [
            repeat,
            mo.hstack([log_plot, prob_plot], justify="start", gap=1),
            mo.md(
                rf"""
                After $n = {n_read}$ readings the odds are ${_v["lam"]:.1f}^{{{n_read}}} \cdot {_num(odds(_v["p0"]))} = {_num(odds_n)}$.
                So $P(x \mid z_{{1:n}}) = {probability(odds_n):.4f}$.
                In log odds: ${track[0]:.3f} + {n_read} \cdot {track[1] - track[0]:.3f} = {track[n_read]:.3f}$.

                Left: log odds after $k$ readings. Right: $P(x \mid z_{{1:k}})$.
                The dotted lines mark log odds 0, which is $P = 0.5$.
                Magenta: the base rate. Teal: the step $\log \lambda$ of each reading so far. Purple: reading $n$.
                Gray: later readings. The dashed gray line shows the state before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return flip, track


@app.cell(hide_code=True)
def _(flip, mo, repeat, track):
    _v = repeat.values
    if flip is None:
        _passes = r"With $\lambda = 1$ no reading moves the belief. The dots stay flat."
    elif flip == 0:
        _passes = "The base rate already lies on the side that the readings favor."
    else:
        _passes = f"From the base rate {_v['p0']:.2f}, the belief passes 0.5 after {flip} readings."
    mo.md(rf"""
    **Analogy.** Log odds work like a bank balance. The base rate sets the opening balance.
    Each reading pays in the same amount $\log \lambda$. A ratio below 1 turns each payment into a withdrawal.
    The belief flips when the balance crosses zero.

    **Do.** Predict first, then drag to check:

    1. Set $n = 1$ and keep $\lambda = 4.0$ and $P(x) = 0.15$. Predict $P(x \mid z_{{1:1}})$, then compare it with section 1.
    2. Drag the base rate $P(x)$ down to 0.01. How many readings does the robot need now?
    3. Drag $\lambda$ below 1. Which way do the teal steps point now?

    **Observe.** Each reading adds $\log \lambda = {track[1] - track[0]:.3f}$ to the log odds.
    Equal steps put the black dots on a straight line. {_passes}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: Bayes rule and the normalizer": mo.md(r"""
            The product rule writes the joint probability in two ways:

            $$P(x, z) = P(z \mid x)\, P(x) = P(x \mid z)\, P(z).$$

            Divide by $P(z)$: $P(x \mid z) = P(z \mid x)\, P(x) / P(z)$.
            The law of total probability gives $P(z) = P(z \mid x)\, P(x) + P(z \mid \neg x)\, P(\neg x)$.
            The value $\eta = 1/P(z)$ is the same for $x$ and $\neg x$, so it only rescales the two weights.
            The test `test_posterior_matches_a_monte_carlo_count` counts simulated doors.
            The test `test_cab_problem_textbook_value` reproduces the cab problem of Kahneman (2011): the start values of section 1.
            The test `test_mammography_textbook_value` reproduces 7.8 % from Gigerenzer and Hoffrage (1995).
            """),
            "Derivation: the odds form and log odds": mo.md(r"""
            Write Bayes rule for $x$ and for $\neg x$, then divide the two lines:

            $$\frac{P(x \mid z)}{P(\neg x \mid z)} = \frac{\eta\, P(z \mid x)\, P(x)}{\eta\, P(z \mid \neg x)\, P(\neg x)} = \lambda\, O(x).$$

            The factor $\eta$ appears above and below the fraction bar, so it cancels.
            Assume that the readings are independent given the state (deck `05-prob-intro` p22).
            Then $P(z_{1:n} \mid x) = \prod_k P(z_k \mid x)$, and so $O(x \mid z_{1:n}) = O(x) \prod_k \lambda_k$.
            A product ignores the order of its factors, so the order of the readings does not matter.
            The logarithm turns the product into the sum $\log O_n = \log O_0 + \sum_k \log \lambda_k$.
            The belief sits at 0.5 when $\log O_n = 0$, so at $n = -\log O_0 / \log \lambda$. The next whole number passes 0.5.
            Tests: `test_odds_form_equals_repeated_bayes_rule`, `test_order_of_readings_does_not_matter`, `test_log_odds_grow_by_a_constant_step`, `test_readings_to_flip_matches_brute_force`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _p, _h, _f = 0.02, 0.90, 0.05
    _c = natural_frequencies(_p, _h, _f, total=1000)
    _b = bayes_rule(_p, _h, _f)
    mo.vstack(
        [
            mo.md(rf"""
            ## 3. Teach back

            **Teach back.** A robot in a hall checks floor cells for people. On its map, {100 * _p:.0f} % of the cells hold a person.
            Its person detector fires at {100 * _h:.0f} % of the people and at {100 * _f:.0f} % of the empty cells. It fires once.
            Is a person now likely? Explain it to a friend with counts. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            No. Picture 1000 cells: {_c["x"]:.0f} hold a person, and the detector fires at {_c["hits"]:.0f} of them.
            It also fires at {_c["false_alarms"]:.0f} of the {_c["not_x"]:.0f} empty cells.
            So only {_c["hits"]:.0f} of {_c["hits"] + _c["false_alarms"]:.0f} alarms come from people: $P = {_b["posterior"]:.2f}$.
            In odds: $\lambda \cdot O(x) = {_b["ratio"]:.0f} \cdot {odds(_p):.4f} = {posterior_odds(_p, _b["ratio"], 1):.3f}$,
            which is the probability ${probability(posterior_odds(_p, _b["ratio"], 1)):.2f}$ again.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read deck `05-prob-intro` pages 14 to 24 of the Freiburg course (private copy), or Thrun et al. (2005), section 2.2.
            Kahneman (2011), chapter 16, and Gigerenzer and Hoffrage (1995) show how often people ignore base rates.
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
