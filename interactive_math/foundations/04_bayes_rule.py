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
    """Expected counts among `total` cases. Gigerenzer and Hoffrage (1995) show that counts make Bayes rule easier.

    x: cases with the state x. hits: cases with x and the reading z. false_alarms: cases without x, with z.
    The share of hits among all readings z is P(x | z).
    """
    n_x = total * prior
    hits = n_x * hit
    false_alarms = (total - n_x) * false_alarm
    return {"x": n_x, "not_x": total - n_x, "hits": hits, "false_alarms": false_alarms,
            "share": hits / (hits + false_alarms)}


@app.function
def share_standard_error(q, m):
    """Standard error sqrt(q (1 - q) / m) of the share of m independent yes/no draws with probability q.

    This is sigma / sqrt(m) of sheet 00, Ex 3 (mobile_robotics/sheet00_setup/README.md),
    with the variance sigma^2 = q (1 - q) of one yes/no draw.
    """
    return math.sqrt(q * (1.0 - q) / m)


@app.function
def simulate_doors(prior, hit, false_alarm, n, seed):
    """Draw n doors and one reading per door, then count. Seeded.

    Returns the number m of readings "open", the number k of open doors among them, their share s = k / m,
    and the plug-in standard error sqrt(s (1 - s) / m) of that share. The plug-in value is 0 for s = 0 or s = 1,
    so the live text of section 1 uses the standard error at the exact posterior instead.
    """
    rng = np.random.default_rng(seed)
    is_open = rng.random(n) < prior
    reads_open = rng.random(n) < np.where(is_open, hit, false_alarm)
    m = int(reads_open.sum())
    k = int(is_open[reads_open].sum())
    return {"readings": m, "open": k, "share": k / m, "se": share_standard_error(k / m, m)}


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
    """Odds form of Bayes rule after n readings with the same likelihood ratio, independent given the state.

    posterior odds = ratio**n * prior odds. For n reports "open" of one detector, ratio = P(z | x) / P(z | not x).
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
def sig_latex(v, digits):
    r"""The number v as LaTeX with `digits` significant digits.

    Fixed point for 1e-3 <= |v| < 1e4, else m \times 10^{e}. The exponent e comes from the e format
    after the rounding, so the mantissa m always lies in [1, 10): 99,997 gives 1.000 \times 10^{5}.
    """
    mantissa, exponent = f"{v:.{digits - 1}e}".split("e")
    e = int(exponent)
    if -3 <= e < 4:
        return f"{v:.{max(digits - 1 - e, 0)}f}"
    return rf"{mantissa} \times 10^{{{e}}}"


@app.function
def odds_line_numbers(prior, ratio, n):
    """The numbers of the live equations of section 2 as LaTeX strings.

    O_0 gets 5 significant digits and O_n gets 4. Then ratio**n times the shown O_0 lies within one unit
    of the last digit of the shown O_n. log O_0 and log O_n get 3 decimals, log(ratio) gets 5. For n <= 30
    the shown log O_0 + n log(ratio) then rounds to the shown log O_n within one unit of the last digit.
    "step_term" is the step in parentheses when it is negative, for the product n * step.
    """
    track = log_odds_track(prior, ratio, n)
    o_n = posterior_odds(prior, ratio, n)
    step = f"{math.log(ratio):.5f}"
    return {
        "o0": sig_latex(odds(prior), 5),
        "on": sig_latex(o_n, 4),
        "p": sig_latex(probability(o_n), 4),
        "l0": f"{track[0]:.3f}",
        "step": step,
        "step_term": f"({step})" if step.startswith("-") else step,
        "ln": f"{track[n]:.3f}",
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does the normalizer eta in P(x | z) = eta P(z | x) P(x) stand for?",
         "The factor eta equals 1 / P(z), with P(z) = P(z | x) P(x) + P(z | not x) P(not x). It makes the posterior sum to 1."),
        ("A detector fires for 90 % of the real events. Why can an alarm still mean that no event is likely?",
         "When the base rate is small, the false alarms of the many negatives outnumber the hits of the few positives."),
        ("Write Bayes rule in odds form.",
         "Posterior odds = likelihood ratio times prior odds. The likelihood ratio is P(z | x) / P(z | not x). The factor eta cancels."),
        ("Why do occupancy grids store log odds?",
         "Independent readings multiply the odds. The logarithm turns the product into a sum: one addition per reading and cell. "
         "Log odds also avoid round-off for probabilities near 0 or 1."),
        ("When does a reading leave the belief unchanged?",
         "When P(z | x) = P(z | not x). The likelihood ratio is 1, so the posterior odds equal the prior odds. "
         "A prior of exactly 0 or 1 also stays, for every reading that can occur."),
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
    assert run["open"] / run["readings"] == run["share"]
    assert abs(run["share"] - exact["posterior"]) < 0.01
    assert abs(run["readings"] / 400_000 - exact["evidence"]) < 0.01
    assert abs(natural_frequencies(prior, hit, false_alarm)["share"] - exact["posterior"]) < 1e-12


@app.function
def test_simulation_spread_matches_its_standard_error():
    # 400 seeded runs of 4000 doors each. For normal draws, a sample standard deviation has a relative error of
    # about 1 / sqrt(2 (N - 1)) (Ahn and Fessler 2003, "Standard errors of mean, variance, and standard deviation
    # estimators"). Here that is 1 / sqrt(2 * 399) = 3.5 %. The tolerance 20 % is more than 5 such errors:
    # a correct formula fails with a probability below 1e-7.
    prior, hit, false_alarm = 0.3, 0.7, 0.2
    runs = [simulate_doors(prior, hit, false_alarm, 4000, seed) for seed in range(400)]
    spread = float(np.std([r["share"] for r in runs], ddof=1))
    reported = float(np.mean([r["se"] for r in runs]))
    assert abs(spread / reported - 1.0) < 0.2
    # The standard error at the exact posterior, as in the live text of section 1, matches the spread, too.
    at_exact = share_standard_error(bayes_rule(prior, hit, false_alarm)["posterior"], np.mean([r["readings"] for r in runs]))
    assert abs(spread / at_exact - 1.0) < 0.2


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
def test_likelihood_ratio_turns_prior_odds_into_posterior_odds():
    # Independent path: the odds of the posterior of the probability form against ratio * prior odds.
    for prior, hit, false_alarm in [(0.15, 0.8, 0.2), (0.01, 0.9, 0.05), (0.62, 0.3, 0.7), (0.5, 1.0, 0.01), (0.97, 0.2, 0.9)]:
        b = bayes_rule(prior, hit, false_alarm)
        assert abs(odds(b["posterior"]) / (b["ratio"] * odds(prior)) - 1.0) < 1e-12
    # The cab problem of Kahneman (2011), chapter 16: the start values of section 1 give lambda = 0.8 / 0.2 = 4.
    assert abs(bayes_rule(0.15, 0.80, 0.20)["ratio"] - 4.0) < 1e-12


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
    # Exact brute force with integers on every slider state of section 2: P(x) = a / 100 and lambda = b / 10.
    # After k readings the odds are a b^k / ((100 - a) 10^k). Integers have no round-off, so a tie at 0.5 stays a tie.
    for a in range(1, 100):
        for b in range(1, 101):
            if b == 10:
                assert readings_to_flip(a / 100, b / 10) is None
                continue
            k, num, den = 0, a, 100 - a
            while (num <= den) if b > 10 else (num >= den):
                num, den, k = num * b, den * 10, k + 1
            assert readings_to_flip(a / 100, b / 10) == k
    # Ties that need the 1e-9 guard: there the float r falls just below a whole number, for example 0.9999999999999998.
    assert readings_to_flip(0.1, 9.0) == 2 and readings_to_flip(0.4, 1.5) == 2 and readings_to_flip(0.1, 3.0) == 3
    # P(x) = 0.5 is a tie before any reading: one reading is needed in either direction.
    assert readings_to_flip(0.5, 4.0) == 1 and readings_to_flip(0.5, 0.5) == 1


@app.function
def test_live_equations_hold_for_the_shown_numbers():
    # Recompute the live equations of section 2 from their shown, rounded numbers on a grid of slider states.
    def value(text):
        if r"\times" in text:
            mantissa, power = text.split(r" \times 10^")
            assert 1.0 <= float(mantissa) < 10.0  # normalized: never 10.00 x 10^4
            return float(mantissa) * 10.0 ** int(power.strip("{}"))
        return float(text.strip("()"))

    for a in sorted(set(range(1, 100, 6)) | {24, 50, 99}):
        for b in range(1, 101):
            for n in range(0, 31):
                shown = odds_line_numbers(a / 100, b / 10, n)
                o_n = value(shown["on"])
                unit = 10.0 ** (int(f"{o_n:e}".split("e")[1]) - 3)  # last digit of 4 significant digits
                assert abs((b / 10) ** n * value(shown["o0"]) - o_n) <= unit
                assert value(shown["p"]) <= o_n  # P = O / (1 + O) is below O
                assert abs(value(shown["l0"]) + n * value(shown["step_term"]) - value(shown["ln"])) < 0.0015
                assert value(shown["step_term"]) == value(shown["step"])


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
    Bayes rule answers from the error rates of the detector and the base rate, the share of open doors.

    | Where this idea lives in the repository | File |
    |---|---|
    | Bayes rule lesson, Freiburg sheet 03: `bayes_rule`, `natural_frequencies`, `repeated_measurements` | [`mobile_robotics/sheet03_bayes/`](../../mobile_robotics/sheet03_bayes/README.md), [`exercise.py`](../../mobile_robotics/sheet03_bayes/exercise.py) |
    | Bayes rule over two places, sheet 05 Ex 1c: `posterior` | [`mobile_robotics/sheet05_sensor_models/`](../../mobile_robotics/sheet05_sensor_models/README.md), [`exercise.py`](../../mobile_robotics/sheet05_sensor_models/exercise.py) |
    | Odds and log odds of one map cell, sheet 08 Ex 2: `prob_to_logodds`, `logodds_to_prob` | [`mobile_robotics/sheet08_mapping/`](../../mobile_robotics/sheet08_mapping/README.md), [`exercise.py`](../../mobile_robotics/sheet08_mapping/exercise.py) |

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
    # The standard error at the exact posterior. The plug-in value of the simulation is 0 for a share of 0 or 1.
    _se = share_standard_error(bayes["posterior"], simulated["readings"])
    _gap = abs(simulated["share"] - bayes["posterior"]) / _se
    # Each reading "open" sits under its door: the hits under the open doors, the false alarms under the closed doors.
    _parts = [
        ("all 10,000 doors", "open door", 0.0, counts["x"]),
        ("all 10,000 doors", "closed door", counts["x"], 10_000.0),
        ("doors that read open", "hit", 0.0, counts["hits"]),
        ("doors that read open", "false alarm", counts["x"], counts["x"] + counts["false_alarms"]),
    ]
    # The legend names carry the counts, so a bar too narrow for its label still shows its number.
    _names = [f"{p}: {b - a:.0f}" for _, p, a, b in _parts]
    _bars = [{"row": r, "part": name, "x1": float(a), "x2": float(b), "mid": float((a + b) / 2),
              "label": f"{b - a:.0f}" if b - a >= 900 else "", "dark": p == "closed door"}
             for (r, p, a, b), name in zip(_parts, _names)]
    doors_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 140,
            x: { domain: [0, 10000], grid: true, label: "number of doors" },
            y: { domain: ["all 10,000 doors", "doors that read open"], label: null },
            color: { legend: true, domain: names, range: ["#a23b78", "#cfcfcf", "#147a68", "#b45b1b"] },
            marks: [
                Plot.barX(bars, { y: "row", x1: "x1", x2: "x2", fill: "part", inset: 1 }),
                Plot.text(bars.filter(d => !d.dark),
                          { y: "row", x: "mid", text: "label", fill: "white", fontSize: 12, fontWeight: 600 }),
                Plot.text(bars.filter(d => d.dark),
                          { y: "row", x: "mid", text: "label", fill: "#222222", fontSize: 12, fontWeight: 600 }),
            ],
        })
        """,
        variables={"bars": _bars, "names": _names},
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
                So $P(x \mid z) = {counts["hits"]:.0f} / ({counts["hits"]:.0f} + {counts["false_alarms"]:.0f}) = {sig_latex(counts["share"], 3)}$.
                Gigerenzer and Hoffrage (1995) show that such counts make Bayes rule easier.
                The formula agrees: $\eta = 1 / {bayes["evidence"]:.4f} = {bayes["eta"]:.3f}$ and $\eta \cdot {_v["hit"]:.2f} \cdot {_v["prior"]:.2f} = {sig_latex(bayes["posterior"], 3)}$.
                A seeded simulation of 20,000 doors gives $m = {simulated["readings"]}$ readings "open".
                Of these, {simulated["open"]} come from open doors: a share of ${sig_latex(simulated["share"], 3)}$.
                At the exact value $q = P(x \mid z)$, that share has the standard error $\sqrt{{q (1 - q) / m}} = {sig_latex(_se, 2)}$.
                So the count lies {_gap:.1f} standard errors from the formula.
                The notebook `06_sampling_monte_carlo.py` shows that most random counts stay within 2 standard errors.

                Left: open doors (magenta), closed doors (gray), hits (teal) and false alarms (orange).
                Each reading "open" sits under its door. Right: $P(x \mid z)$ for every base rate (black).
                The dotted diagonal means "no information".
                While you drag, the dashed gray curve and the gray ring keep the state from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (bayes,)


@app.cell(hide_code=True)
def _(bayes, mo, sensor):
    _v = sensor.values
    mo.md(rf"""
    **Analogy.** Most beeps of a beach metal detector come from bottle caps, because caps are far more common than rings.
    A detector that seldom beeps at caps changes this, but a more sensitive detector barely does.

    **Do.** Predict first, then drag to check:

    1. Drag the base rate $P(x)$ down to 0.01. Is $P(x \mid z)$ then closer to the hit rate or to the base rate?
    2. Halve both detector rates. Does $P(x \mid z)$ change?
    3. Set the false alarm rate equal to the hit rate. What does the report tell the robot now?

    **Observe.** The report multiplies the odds $P(x) / P(\neg x)$ by $\lambda = P(z \mid x) / P(z \mid \neg x) = {sig_latex(bayes["ratio"], 3)}$.
    Section 2 explains odds. Here the report moves the belief from the base rate ${_v["prior"]:.2f}$ to ${sig_latex(bayes["posterior"], 3)}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Odds: each reading multiplies the odds

    Odds compare the two causes directly: $O(x) = P(x) / P(\neg x)$. The way back is $P(x) = O / (1 + O)$.
    Divide Bayes rule for $x$ by Bayes rule for $\neg x$. The normalizer $\eta$ cancels, and the odds form remains:

    $$\text{posterior odds} = \text{likelihood ratio} \times \text{prior odds}, \qquad \lambda = \frac{P(z \mid x)}{P(z \mid \neg x)}.$$

    Now the robot gets $n$ readings $z_{1:n}$, each one the report "open", independent given the state.
    Each one multiplies the odds by the same $\lambda$. After $n$ readings the odds are $O_n = \lambda^n O_0$, from the prior odds $O_0$.
    The logarithm turns the product into a sum: $\log O_n = \log O_0 + n \log \lambda$. Occupancy grids use this sum in every cell.
    A reading "closed" has its own ratio $(1 - P(z \mid x)) / (1 - P(z \mid \neg x))$, below 1 when $\lambda > 1$.
    Mixed readings add their own log ratios. One reading used twice is no second reading: sheet 03 shows this trap.
    Sources: Jaynes, *Probability Theory* (2003), chapter 4; Thrun et al. (2005), section 4.2; Freiburg deck `12-occupancy-mapping` p26-30.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    n_max = 30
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
                "n": {"value": 3, "min_value": 0, "max_value": n_max, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "lr": {"text": "likelihood ratio: hit rate over false alarms", "side": "top"},
                "p": {"text": "base rate before any reading", "side": "top"},
                "nn": {"text": "readings \"open\", independent given x", "side": "bottom"},
            },
            theme="light",
        )
    )
    return n_max, repeat


@app.cell(hide_code=True)
def _(ObservablePlot, mo, repeat):
    _v, _v0 = repeat.values, repeat.committed_values
    n_read = int(round(_v["n"]))
    flip = readings_to_flip(_v["p0"], _v["lam"])
    # Show the readings up to n and up to the flip, with a margin of two, and at least 10.
    _k_max = max(10, n_read + 2, (flip or 0) + 2)
    track = log_odds_track(_v["p0"], _v["lam"], _k_max)
    _then = log_odds_track(_v0["p0"], _v0["lam"], _k_max)
    shown = odds_line_numbers(_v["p0"], _v["lam"], n_read)
    _rows =[{"k": k, "l": float(l), "p": float(probability(math.exp(l))), "taken": k <= n_read}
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
    _readings = "reading" if n_read == 1 else "readings"
    mo.vstack(
        [
            repeat,
            mo.hstack([log_plot, prob_plot], justify="start", gap=1),
            mo.md(
                rf"""
                After $n = {n_read}$ {_readings} "open" the odds are $O_n = \lambda^n O_0 = {_v["lam"]:.1f}^{{{n_read}}} \cdot {shown["o0"]} = {shown["on"]}$.
                So $P(x \mid z_{{1:n}}) = O_n / (1 + O_n) = {shown["p"]}$.
                In log odds: $\log O_n = \log O_0 + n \log \lambda = {shown["l0"]} + {n_read} \cdot {shown["step_term"]} = {shown["ln"]}$.

                Left: log odds after $k$ readings. Right: $P(x \mid z_{{1:k}})$.
                The dotted lines mark log odds 0, which is $P = 0.5$.
                Magenta: the base rate. Teal: the step $\log \lambda$ of each reading so far. Purple: reading $n$.
                Gray: later readings. While you drag, the dashed gray lines keep the state from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return flip, shown


@app.cell(hide_code=True)
def _(flip, mo, n_max, repeat, shown):
    _v = repeat.values
    if flip is None:
        _passes = r"With $\lambda = 1$ no reading moves the belief. The dots stay flat."
    elif flip == 0:
        _passes = "The base rate already lies on the side that the readings favor."
    else:
        _readings = "reading" if flip == 1 else "readings"
        _passes = f'From the base rate {_v["p0"]:.2f}, the belief passes 0.5 after {flip} {_readings} "open".'
        if flip > n_max:
            _passes += f" The slider for $n$ stops at {n_max}, but the gray part of each plot reaches the crossing."
    mo.md(rf"""
    **Analogy.** Log odds work like a bank balance: the base rate opens it, and each reading "open" pays in $\log \lambda$.
    A ratio below 1 makes each payment a withdrawal, and the belief flips when the balance crosses zero.

    **Do.** Predict first, then drag to check:

    1. Set $n = 1$ and keep $\lambda = 4.0$ and $P(x) = 0.15$. Predict $P(x \mid z_{{1:1}})$. Then press Reset in section 1 and compare.
    2. Drag the base rate $P(x)$ down to 0.01. How many readings "open" does the robot need before $P(x \mid z_{{1:n}})$ passes 0.5?
    3. Drag $\lambda$ below 1, as for a reading "closed". Which way do the teal steps point now?

    **Observe.** Each reading "open" adds $\log \lambda = {shown["step"]}$ to the log odds.
    Equal steps put the black dots of the left plot on a straight line. {_passes}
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
            Scale both detector rates by the same factor $c$. Then $\eta^{-1}$ scales by $c$, too, and $c$ cancels: only their ratio counts.
            In the simulation, each reading "open" comes from an open door with the probability $q = P(x \mid z)$.
            The share of $m$ such independent yes/no draws has the standard error $\sqrt{q(1-q)/m}$.
            This is $\sigma/\sqrt{m}$ of sheet 00, Ex 3, with the variance $\sigma^2 = q(1-q)$ of one draw.
            The test `test_posterior_matches_a_monte_carlo_count` counts simulated doors.
            The test `test_simulation_spread_matches_its_standard_error` checks the standard error over 400 seeds.
            The test `test_only_the_likelihood_ratio_matters` scales both rates.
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
            If each reading is the report "open", every $\lambda_k$ equals $\lambda$, and the sum is $n \log \lambda$.
            For $\lambda \neq 1$ the belief sits at 0.5 when $\log O_n = 0$, so at $n = -\log O_0 / \log \lambda$.
            The next whole number above it passes 0.5. A negative $n$ means zero readings: the prior already lies on that side.
            Tests: `test_likelihood_ratio_turns_prior_odds_into_posterior_odds`, `test_odds_form_equals_repeated_bayes_rule`, `test_order_of_readings_does_not_matter`.
            More tests: `test_log_odds_grow_by_a_constant_step`, `test_readings_to_flip_matches_brute_force`, `test_live_equations_hold_for_the_shown_numbers`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _p, _h, _f = 0.02, 0.90, 0.05
    _c = natural_frequencies(_p, _h, _f, total=1000)
    _b = bayes_rule(_p, _h, _f)
    _k = readings_to_flip(_p, _b["ratio"])
    _o1, _ok = posterior_odds(_p, _b["ratio"], 1), posterior_odds(_p, _b["ratio"], _k)
    mo.vstack(
        [
            mo.md(rf"""
            ## 3. Teach back

            **Teach back.** A robot in a hall checks floor cells for people. On its map, {100 * _p:.0f} % of the cells hold a person.
            Its person detector fires at {100 * _h:.0f} % of the people and at {100 * _f:.0f} % of the empty cells. It fires once at a cell.
            Is a person there now likely? How many firings at that cell, independent given the state, make a person more likely than not?
            Explain both to a friend, the first with counts. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            No. Picture 1000 cells: {_c["x"]:.0f} hold a person, and the detector fires at {_c["hits"]:.0f} of them.
            It also fires at {_c["false_alarms"]:.0f} of the {_c["not_x"]:.0f} empty cells.
            So only {_c["hits"]:.0f} of {_c["hits"] + _c["false_alarms"]:.0f} alarms come from people: $P = {_b["posterior"]:.2f}$.
            In odds: $\lambda \cdot O(x) = {_b["ratio"]:.0f} \cdot {odds(_p):.4f} = {_o1:.3f}$,
            which is the probability ${probability(_o1):.2f}$ again.
            Each further firing multiplies the odds by $\lambda = {_b["ratio"]:.0f}$ again.
            After {_k} firings the odds are ${_ok:.2f}$ and $P = {probability(_ok):.2f}$: a person is more likely than not.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and the two derivations.
            Then do Ex 1a and 1b of [sheet 03](../../mobile_robotics/sheet03_bayes/README.md): the same count table, for taxis.
            Read deck `05-prob-intro` pages 14 to 24 of the Freiburg course, in the private copy `third_party/_web/freiburg_ss23/files/slides/`.
            Thrun et al. (2005), section 2.2, explains the same rule.
            Kahneman (2011), chapter 16, shows how often people ignore base rates.
            Gigerenzer and Hoffrage (1995) show that counts make Bayes rule easier.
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
