# SPDX-License-Identifier: Apache-2.0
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
    """Measured counts and seed values of the benchmark. Each value names its results file and key."""
    return {
        # Counts (k, n): wins or falls k in n episodes.
        "tidy_recorded": (50, 50),    # results/tidybot_expert_synthetic.json recorded_seeds_0_49.successes, .episodes
        "tidy_heldout": (200, 200),   # results/tidybot_expert_synthetic.json heldout_seeds_1000_1199.successes, .episodes
        "g1_falls": (0, 100),         # results/g1_loco.json runs[seed3].eval.conditions.no_payload.falls, .episodes
        "g1_fall_high": 0.037,        # results/g1_loco.json runs[seed3].eval.conditions.no_payload.fall_rate_ci95[1]
        "g1_lift_mu002": (0, 20),     # results/g1_expert_tabletop_r2s.json friction_ablation["0.02"].successes, .episodes
        "pilot": (0, 8),              # results/pilot/pi05_droid_tidybot_pilot.json successes, episodes
        "pilot_high": 0.3244156195108769,  # results/pilot/pi05_droid_tidybot_pilot.json wilson95[1]
        # Four seeds of the reconstruction sweep (values rounded to 4 decimals, or 6 for AbsRel).
        "psnr_dw0": [35.6621, 35.5150, 35.6338, 34.9918],      # results/recon_synthetic.json by_depth_weight["0"].psnr_mean.values
        "psnr_dw0_half": 0.3062,                               # ... by_depth_weight["0"].psnr_mean.ci95_half
        "psnr_dw01": [35.2511, 35.2234, 35.4159, 34.6994],     # ... by_depth_weight["0.1"].psnr_mean.values
        "psnr_dw01_half": 0.3044,                              # ... by_depth_weight["0.1"].psnr_mean.ci95_half
        "absrel_dw0": [0.030701, 0.029793, 0.030466, 0.030800],   # ... by_depth_weight["0"].depth_absrel_mean.values
        "absrel_dw0_half": 0.000444,                              # ... by_depth_weight["0"].depth_absrel_mean.ci95_half
        "absrel_dw01": [0.016611, 0.016630, 0.017530, 0.016457],  # ... by_depth_weight["0.1"].depth_absrel_mean.values
        "absrel_dw01_half": 0.000478,                             # ... by_depth_weight["0.1"].depth_absrel_mean.ci95_half
    }


@app.function
def binom_pmf(k, n, p):
    """Chance of exactly k wins in n independent tries with the win chance p: C(n, k) p^k (1 - p)^(n - k)."""
    return math.comb(n, k) * p ** k * (1.0 - p) ** (n - k)


@app.function
def wilson(k, n, z=1.96):
    """Wilson interval for k wins in n tries, as policy/rollout.py (wilson) and robots/g1_loco/evaluate.py (_wilson)."""
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


@app.function
def z_for(confidence):
    """The normal threshold z with P(|Z| <= z) = confidence: bisection on erf(z / sqrt 2)."""
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if math.erf(mid / math.sqrt(2.0)) < confidence else (lo, mid)
    return 0.5 * (lo + hi)


@app.function
def t_coverage(t, nu):
    """P(|T| <= t) for Student's t with nu degrees of freedom, by the finite series of Abramowitz and Stegun,
    section 26.7. theta = atan(t / sqrt(nu)).
    Odd nu: (2/pi) (theta + sin(theta) (cos + 2/3 cos^3 + ...)), nu = 1: 2 theta / pi.
    Even nu: sin(theta) (1 + 1/2 cos^2 + 1*3/(2*4) cos^4 + ...)."""
    theta = math.atan(t / math.sqrt(nu))
    s, c = math.sin(theta), math.cos(theta)
    if nu == 1:
        return 2.0 * theta / math.pi
    if nu % 2 == 1:
        term = acc = c
        for j in range(1, (nu - 3) // 2 + 1):
            term *= (2.0 * j) / (2.0 * j + 1.0) * c * c
            acc += term
        return 2.0 / math.pi * (theta + s * acc)
    term = acc = 1.0
    for j in range(1, (nu - 2) // 2 + 1):
        term *= (2.0 * j - 1.0) / (2.0 * j) * c * c
        acc += term
    return s * acc


@app.function
def t_quantile(confidence, nu):
    """The two-sided t value: P(|T| <= t) = confidence for nu degrees of freedom. Bisection on t_coverage."""
    lo, hi = 0.0, 1.0e4
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if t_coverage(mid, nu) < confidence else (lo, mid)
    return 0.5 * (lo + hi)


@app.function
def t_pdf(x, nu):
    """Density of Student's t: Gamma((nu + 1)/2) / (sqrt(nu pi) Gamma(nu/2)) (1 + x^2/nu)^(-(nu + 1)/2)."""
    c = math.gamma((nu + 1) / 2.0) / (math.sqrt(nu * math.pi) * math.gamma(nu / 2.0))
    return c * (1.0 + np.asarray(x, dtype=float) ** 2 / nu) ** (-(nu + 1) / 2.0)


@app.function
def half_width(q, s, n):
    """Half-width of a mean interval: q s / sqrt(n), with q = 1.96 (normal) or the t value."""
    return q * s / math.sqrt(n)


@app.function
def sample_sd(values):
    """Sample standard deviation with n - 1 in the denominator (numpy ddof = 1), as experiments/recon_sweep.py."""
    return float(np.std(np.asarray(values, dtype=float), ddof=1))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the 95 % upper end of the Wilson interval for 0 wins in n tries?",
         "z²/(n + z²) with z = 1.96: 0.324 for n = 8 and 0.037 for n = 100."),
        ("Why do we test on held-out seeds?",
         "A seed fixes the layout. Recorded seeds made the demonstrations; held-out seeds give layouts the policy never saw."),
        ("Why use the t value, not 1.96, for a mean over 4 seeds?",
         "The spread s comes from the same 4 numbers. For 3 degrees of freedom the 95 % t value is 3.18, so the interval grows by 1.62."),
        ("How often does mean ± 1.96 s/√4 cover the true mean of normal data?",
         "About 86 % of the time, not 95 %."),
        ("How do you read a row of the Overview table?",
         "The question; the count k of n or the mean over seeds; recorded or held-out seeds; an interval; the results file."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Binomial: k wins in n",
         r"For $n$ independent tries with the win chance $p$, the chance of $k$ wins is "
         r"$\binom{n}{k} p^k (1-p)^{n-k}$."),
        ("T2", "Wilson: rates the test keeps",
         r"The Wilson interval holds every $p$ with $\lvert k/n - p \rvert \le z \sqrt{p(1-p)/n}$."),
        ("T3", "Held-out seeds are new layouts",
         "The held-out seeds (from 1000 on) differ from every seed of the recorded demonstrations (0 to 49)."),
        ("T4", "Few samples: Student's t",
         r"For $n$ normal samples, $(\bar x - \mu)/(s/\sqrt n)$ follows Student's t with $n - 1$ degrees of freedom."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("Z", "Zero wins still allow some", ["T1", "T2"]),
        ("H", "Held-out counts test new layouts", ["T3"]),
        ("Q", "Four seeds need t, not z", ["T4"]),
        ("G", "Read a row of the Overview", ["Z", "H", "Q"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A coin lands heads 6 times in 10 flips. Is the coin surely unfair?",
         "No, a fair coin does that often", ["Yes, 6 is more than 5", "Yes, a fair coin gives 5 of 10"],
         "A fair coin gives 6 or more heads in 10 flips with the chance 0.38. A count always scatters. "
         "If this was new, read [Success-rate intervals](../learning/04_success_rate_intervals.py), section 1."),
        ("footing", "You average 4 noisy readings, then 100 noisy readings. Which mean do you trust more?",
         "The mean of 100", ["The mean of 4", "Both the same"],
         "The spread of a mean shrinks like 1/sqrt(n): 100 readings give a 5 times smaller spread than 4. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        (1, "A policy wins 0 of 8. What is the upper end of its 95 % Wilson interval?",
         "0.32", ["0", "0.125", "0.05"],
         "z²/(n + z²) = 3.84 / 11.84 = 0.32. The answer 0 takes the count for the truth; 0.125 is one win in 8."),
        (1, "The expert wins 200 of 200 held-out tries. Which claim does the count support at 95 %?",
         "The true rate is at least 0.98", ["The true rate is exactly 1", "The true rate is at least 0.999"],
         "Wilson gives 0.981 to 1. Two hundred wins cannot rule out a rare failure, about 1 in 50."),
        (2, "Four seeds give a PSNR half-width of 0.31 dB with z = 1.96. What is it with the t value of 3 degrees of freedom?",
         "0.50 dB", ["0.31 dB", "0.19 dB", "0.62 dB"],
         "Multiply by 3.18 / 1.96 = 1.62: 0.31 x 1.62 = 0.50. 0.19 divides by 1.62 instead; 0.62 doubles."),
        (2, "Normal data, 4 samples. How often does mean ± 1.96 s/sqrt(4) cover the true mean?",
         "About 86 % of the time", ["About 95 % of the time", "About 99 % of the time"],
         "The chance is P(|T| <= 1.96) for 3 degrees of freedom: 0.86. "
         "The value 95 % holds only when the spread is known, not estimated from the same 4 numbers."),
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
def count_rows():
    """The counts of the benchmark as (label, k, n): wins, or falls for the walking test."""
    m = measured()
    return [
        ("TidyBot expert, recorded seeds", *m["tidy_recorded"]),
        ("TidyBot expert, held-out seeds", *m["tidy_heldout"]),
        ("G1 walking, falls", *m["g1_falls"]),
        ("G1 lift at hand friction 0.02", *m["g1_lift_mu002"]),
        ("pi05_droid pilot, zero-shot", *m["pilot"]),
    ]


@app.function
def test_wilson_is_the_score_test_set():
    # A grid of a million rates: keep each p with (k/n - p)^2 n <= z^2 p (1 - p) (T2). Its ends must match the
    # closed form to the grid step. No randomness.
    z = 1.96
    p = np.linspace(0.0, 1.0, 1_000_001)
    for k, n in [(0, 8), (3, 8), (200, 200), (0, 100), (37, 50)]:
        keep = p[(k / n - p) ** 2 * n <= z * z * p * (1.0 - p) + 1e-15]
        lo, hi = wilson(k, n, z)
        assert abs(keep.min() - lo) < 2e-6 and abs(keep.max() - hi) < 2e-6


@app.function
def test_upper_end_for_zero_wins():
    # For k = 0 the Wilson interval is [0, z^2 / (n + z^2)]: the closed form against the general formula.
    z = 1.96
    for n in (8, 20, 100, 200):
        assert abs(wilson(0, n, z)[1] - z * z / (n + z * z)) < 1e-12


@app.function
def test_binomial_sums_to_one_and_free_throws():
    # Brute force with math.comb: the chances of 0..n wins add up to 1; eight misses at p = 0.25 is 0.75^8.
    for n, p in [(8, 0.25), (20, 0.1), (100, 0.97)]:
        assert abs(sum(binom_pmf(k, n, p) for k in range(n + 1)) - 1.0) < 1e-12
    assert abs(binom_pmf(0, 8, 0.25) - 0.75 ** 8) < 1e-15


@app.function
def test_t_series_matches_the_density():
    # P(|T| <= t) from the series against a midpoint integral of the density on 400,000 cells. No randomness.
    for nu in (1, 2, 3, 4, 7, 10):
        for t in (0.5, 1.96, 3.0):
            n = 400_000
            x = (np.arange(n) + 0.5) * t / n
            grid = 2.0 * float(np.sum(t_pdf(x, nu))) * t / n
            assert abs(grid - t_coverage(t, nu)) < 1e-9


@app.function
def test_t_quantiles_match_textbook_values():
    # Two-sided 95 % values of a t table: 12.706 (1), 4.303 (2), 3.182 (3), 2.776 (4), 2.228 (10).
    # nu = 1 is the Cauchy law: tan(0.475 pi). Large nu tends to the normal 1.960.
    for nu, value in [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (10, 2.228)]:
        assert abs(t_quantile(0.95, nu) - value) < 5e-4
    assert abs(t_quantile(0.95, 1) - math.tan(0.475 * math.pi)) < 1e-9
    assert abs(t_quantile(0.95, 401) - 1.966) < 1e-3 and abs(z_for(0.95) - 1.95996) < 1e-5


@app.function
def test_z_rule_coverage_by_monte_carlo():
    # 400,000 seeded sets of 4 normal samples: the share whose mean +- 1.96 s / 2 covers the true mean.
    # The share has a standard error of about 0.00056; a tolerance of 0.004 is 7 of them, so a correct closed
    # form fails with a probability below 1e-11.
    rng = np.random.default_rng(3)
    x = rng.normal(0.0, 1.0, (400_000, 4))
    half = 1.96 * x.std(axis=1, ddof=1) / 2.0
    share = float(np.mean(np.abs(x.mean(axis=1)) <= half))
    assert abs(share - t_coverage(1.96, 3)) < 0.004


@app.function
def test_measured_numbers_agree():
    # The results files compute ci95_half = 1.96 sd / sqrt(4) from the four seed values (recon_sweep.py), and the
    # pilot and walking files store the Wilson ends. The values here are rounded, so the halves agree to 2e-4 (PSNR)
    # and 2e-6 (AbsRel).
    m = measured()
    for key, tol in [("psnr_dw0", 2e-4), ("psnr_dw01", 2e-4), ("absrel_dw0", 2e-6), ("absrel_dw01", 2e-6)]:
        assert abs(half_width(1.96, sample_sd(m[key]), 4) - m[key + "_half"]) < tol
    assert abs(wilson(*m["pilot"])[1] - m["pilot_high"]) < 1e-12
    assert round(wilson(*m["g1_falls"])[1], 3) == m["g1_fall_high"]


@app.function
def test_quiz_answers():
    # Section 1: 0 of 8 gives 0.32; 200 of 200 gives at least 0.98.
    assert round(wilson(0, 8)[1], 2) == 0.32 and 1 / 8 == 0.125
    assert 0.98 <= wilson(200, 200)[0] < 0.999
    # Section 2: 0.31 x t/1.96 = 0.50; coverage of the z rule with 4 samples is 0.86.
    ratio = t_quantile(0.95, 3) / 1.96
    assert round(0.31 * ratio, 2) == 0.50 and round(0.31 / ratio, 2) == 0.19
    assert round(t_coverage(1.96, 3), 2) == 0.86
    # Footing: P(6 or more heads in 10 fair flips) = 386 / 1024 = 0.38; the spread ratio of 4 and 100 readings is 5.
    assert round(sum(binom_pmf(k, 10, 0.5) for k in range(6, 11)), 2) == 0.38 and math.sqrt(100 / 4) == 5.0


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
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    return DATA, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Evaluation: success rates, Wilson intervals and held-out seeds

    **Analogy.** You throw 8 free throws and miss them all. Are you a 0 % shooter?
    Maybe. But a 25 % shooter also misses 8 in a row now and then.

    Every row of the Overview table in the real2sim2real README reports a number.
    Some are counts, such as 200 wins in 200 tries. Some are means over 4 seeds.
    How sure is each number? This notebook puts an interval on each one, and shows how to read the table.

    | Where this idea lives in the repository | File |
    |---|---|
    | Wilson interval of the policy test | [`real2sim2real/policy/rollout.py`](../../real2sim2real/policy/rollout.py) |
    | Wilson interval of the walking test | [`real2sim2real/robots/g1_loco/evaluate.py`](../../real2sim2real/robots/g1_loco/evaluate.py) |
    | Mean and interval over seeds | [`real2sim2real/experiments/recon_sweep.py`](../../real2sim2real/experiments/recon_sweep.py) |
    | Overview table | [`real2sim2real/README.md`](../../real2sim2real/README.md), section 1 |
    | Measured results | [`real2sim2real/results/`](../../real2sim2real/results/tidybot_expert_synthetic.json) |

    Notation: $k$ wins in $n$ tries, $z$ = 1.96 for 95 %, $s$ the spread of the seed values.
    [Success-rate intervals](../learning/04_success_rate_intervals.py) derives the Wilson interval in depth.
    This notebook applies it to the benchmark.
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
    _m = measured()
    mo.md(rf"""
    ## 1. A count of wins, and the rates it allows

    **Analogy.** Back to the free throws. A 25 % shooter misses 8 in a row with the chance
    $0.75^8$ = {binom_pmf(0, 8, 0.25):.2f} (T1). So 0 of 8 does not prove 0 %.

    A count $k$ of $n$ gives the guess $\hat p = k/n$. Which true rates $p$ fit the count?
    The Wilson interval keeps every $p$ that the count does not contradict (T2).
    The code uses $z$ = 1.96 for 95 % ([`rollout.py`](../../real2sim2real/policy/rollout.py), lines 119 to 125;
    [`evaluate.py`](../../real2sim2real/robots/g1_loco/evaluate.py), lines 73 to 80). The recipe:

    1. Count the wins $k$ and the tries $n$.
    2. Put both into the Wilson formula below.
    3. Read the lower and the upper end.

    For $k = 0$ the ends are 0 and $z^2/(n + z^2)$.
    The pilot of the policy stage won {_m["pilot"][0]} of {_m["pilot"][1]}, so its upper end is {wilson(*_m["pilot"])[1]:.3f}.

    Which tries count? A seed fixes where the objects stand. The demonstrations come from seeds 0 to 49.
    The held-out seeds start at 1000 (T3). A win on a recorded seed can come from memory.
    A win on a held-out seed shows the skill on a layout never seen.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    count = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\hat p &= \note{kk}{\tangle{k}} \,/\, \note{nn}{\tangle{n}} \\"
                r"p_\pm &= \frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n}"
                r" + \frac{z^2}{4n^2}}}{1 + z^2/n}"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 0, "min_value": 0, "max_value": 200, "step": 1, "digits": 0, "color": DATA},
                "n": {"value": 8, "min_value": 1, "max_value": 200, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"kk": "wins counted", "nn": "tries played"},
            theme="light",
        )
    )
    return (count,)


@app.cell(hide_code=True)
def _(ObservablePlot, count, mo):
    _n = int(count.values["n"])
    _k = min(int(count.values["k"]), _n)
    _lo, _hi = wilson(_k, _n)
    _rows = [{"label": f"{_lab}: {_kk} of {_nn}", "rate": _kk / _nn, "lo": wilson(_kk, _nn)[0],
              "hi": wilson(_kk, _nn)[1], "kind": "benchmark"} for _lab, _kk, _nn in count_rows()]
    _rows.append({"label": f"your count: {_k} of {_n}", "rate": _k / _n, "lo": _lo, "hi": _hi, "kind": "yours"})
    count_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 290,
            color: { domain: ["benchmark", "yours"], range: ["#444444", "#147a68"] },
            x: { label: "rate p", domain: [0, 1], grid: true },
            y: { label: null, domain: rows.map(d => d.label) },
            marks: [
                Plot.ruleY(rows, { y: "label", x1: "lo", x2: "hi", stroke: "kind", strokeWidth: 3 }),
                Plot.dot(rows, { y: "label", x: "rate", fill: "kind", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=640,
        height=240,
    )
    _capped = " (k is capped at n)" if int(count.values["k"]) > _n else ""
    mo.vstack(
        [
            count,
            count_plot,
            mo.md(
                rf"""
                Your count{_capped}: $\hat p$ = {_k / _n:.3f}, interval {_lo:.3f} to {_hi:.3f},
                width {_hi - _lo:.3f}. Each line is a 95 % Wilson interval; the dot is $k/n$.
                Gray: counts of the benchmark. Teal: your count.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(count, mo):
    _m = measured()
    _n = int(count.values["n"])
    _lo, _hi = wilson(min(int(count.values["k"]), _n), _n)
    _rows = "\n".join(
        f"| {_lab} | {_kk} of {_nn} | {wilson(_kk, _nn)[0]:.3f} to {wilson(_kk, _nn)[1]:.3f} |"
        for _lab, _kk, _nn in count_rows()
    )
    mo.vstack(
        [
            mo.md(rf"""
            **Do.** Predict first, then drag to check:

            1. Keep $k$ = 0 and raise $n$ from 8 to 100. Where does the upper end go?
            2. Set $k = n$. Does the interval reach 1? Where is its lower end?
            3. Set $k$ to half of $n$. Is the interval wider or narrower than at $k$ = 0?

            **Observe.** With your numbers the interval is {_hi - _lo:.3f} wide.
            The counts of the benchmark give these intervals:
            """),
            mo.md("| Count | Result | 95 % Wilson interval |\n|---|---|---|\n" + _rows),
            mo.md(rf"""
            The walking file stores {_m["g1_fall_high"]} as the upper end for 0 falls in 100: the same number.
            Read a row of the Overview table in five steps:

            1. Read the question of the row.
            2. Find the count $k$ of $n$, or the mean over seeds.
            3. Check the seeds: recorded or held-out.
            4. Put an interval on the number: Wilson for a count, section 2 for a mean.
            5. Open the results file that the row names.

            **Gap check.** The interval covers only chance. It does not cover a flaw of the simulator, and every run here is in MuJoCo.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    check_count = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_count])
    return (check_count,)


@app.cell(hide_code=True)
def _(check_count, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_count.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    _s = sample_sd(_m["psnr_dw0"])
    mo.md(rf"""
    ## 2. Four seeds are few: $z$ against $t$

    **Analogy.** Four friends pace out a room. Their average is a good guess. How far off could it be?
    With only four friends, even their spread is a guess. So the margin must be wider.

    Some rows report a mean over 4 seeds, for example the image quality (PSNR) of the reconstruction.
    The sweep writes mean $\pm$ 1.96 $s/\sqrt n$
    ([`recon_sweep.py`](../../real2sim2real/experiments/recon_sweep.py), lines 36 to 39).
    The value 1.96 assumes we know the true spread. But $s$ comes from the same 4 numbers.
    Student's t accounts for that (T4). The recipe:

    1. Compute the mean and the spread $s$ of the $n$ seed values.
    2. Look up the t value for $n - 1$ degrees of freedom.
    3. The half-width is that t value times $s/\sqrt n$.

    For 3 degrees of freedom the 95 % t value is {t_quantile(0.95, 3):.2f}, not 1.96.
    The PSNR values without the depth loss have $s$ = {_s:.3f} dB.

    $$h_z = z_c \cdot \frac{{s}}{{\sqrt n}}, \qquad h_t = t_{{c,\,n-1}} \cdot \frac{{s}}{{\sqrt n}}$$

    Here $c$ is the confidence: the share of runs that the interval should cover.

    The t value comes from a finite series (Abramowitz and Stegun, section 26.7).
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    seeds = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"c = \note{cc}{\tangle{c}}, \qquad "
                r"h_z = z_c \cdot \note{ss}{\tangle{s}} \,/\, \sqrt{\note{nn}{\tangle{n}}}"
            ),
            parameters={
                "c": {"value": 0.95, "min_value": 0.8, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "s": {"value": 0.31, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "n": {"value": 4, "min_value": 2, "max_value": 30, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={"cc": "confidence: share of runs covered", "ss": "spread of the seeds", "nn": "number of seeds"},
            theme="light",
        )
    )
    return (seeds,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, seeds):
    _c, _s, _n = seeds.values["c"], seeds.values["s"], int(seeds.values["n"])
    _m = measured()
    _z = z_for(_c)
    _curve = [{"n": _k, "q": t_quantile(_c, _k - 1)} for _k in range(2, 31)]
    quantile_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "number of seeds n", domain: [2, 30] },
            y: { label: "multiplier", type: "log", domain: [1.2, 70], grid: true },
            marks: [
                Plot.ruleY([z], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "n", y: "q", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot([now], { x: "n", y: "q", fill: "#b45b1b", r: 6 }),
            ],
        })
        """,
        variables={"curve": _curve, "z": _z, "now": {"n": _n, "q": t_quantile(_c, _n - 1)}},
        width=300,
        height=260,
    )
    _t4 = t_quantile(_c, 3)
    _rows = []
    for _lab, _key in (("PSNR, depth weight 0", "psnr_dw0"), ("PSNR, depth weight 0.1", "psnr_dw01")):
        _mean, _sd = float(np.mean(_m[_key])), sample_sd(_m[_key])
        for _rule, _q in (("z", _z), ("t", _t4)):
            _h = half_width(_q, _sd, 4)
            _rows.append({"label": f"{_lab}, {_rule}", "mean": _mean, "lo": _mean - _h, "hi": _mean + _h, "rule": _rule})
    psnr_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 160,
            color: { legend: true, domain: ["z", "t"], range: ["#888888", "#246bce"] },
            x: { label: "PSNR (dB)", domain: [34.0, 36.4], grid: true },
            y: { label: null, domain: rows.map(d => d.label) },
            marks: [
                Plot.ruleY(rows, { y: "label", x1: "lo", x2: "hi", stroke: "rule", strokeWidth: 3 }),
                Plot.dot(rows, { y: "label", x: "mean", fill: "rule", r: 4 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=420,
        height=260,
    )
    _hz, _ht = half_width(_z, _s, _n), half_width(t_quantile(_c, _n - 1), _s, _n)
    mo.vstack(
        [
            seeds,
            mo.hstack([quantile_plot, psnr_plot], justify="start", gap=1),
            mo.md(
                rf"""
                With your numbers: $z$ = {_z:.3f} and $t$ = {t_quantile(_c, _n - 1):.3f}.
                So $h_z$ = {_hz:.3f} and $h_t$ = {_ht:.3f}, a factor of {_ht / _hz:.2f}.
                The rule with $z$ covers the true mean in {100 * t_coverage(_z, _n - 1):.1f} % of runs, not {100 * _c:.0f} %.
                Left: the t value (blue, log scale) against $z$ (dashed). Right: the measured PSNR of 4 seeds, with $z$ and with $t$.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    _t = t_quantile(0.95, 3)
    _f = _t / 1.96
    _a0, _a1 = float(np.mean(_m["absrel_dw0"])), float(np.mean(_m["absrel_dw01"]))
    _p0, _p1 = float(np.mean(_m["psnr_dw0"])), float(np.mean(_m["psnr_dw01"]))
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Raise $n$ from 4 to 30. How close does $t$ come to $z$?
    2. Lower $n$ to 2. How wide does the interval get?
    3. Raise the confidence to 0.99. Which grows faster, $t$ or $z$?

    **Observe.** For 4 seeds and 95 % the t interval is {_f:.2f} times wider.
    The PSNR half-width grows from {_m["psnr_dw0_half"]} to {_m["psnr_dw0_half"] * _f:.2f} dB.
    Then the two PSNR intervals overlap: {_p0 - _m["psnr_dw0_half"] * _f:.2f} to {_p0 + _m["psnr_dw0_half"] * _f:.2f}
    against {_p1 - _m["psnr_dw01_half"] * _f:.2f} to {_p1 + _m["psnr_dw01_half"] * _f:.2f} dB.
    Four seeds cannot separate them this way.
    The depth error (AbsRel) tells another story: {_a0:.4f} $\pm$ {_m["absrel_dw0_half"] * _f:.5f}
    against {_a1:.4f} $\pm$ {_m["absrel_dw01_half"] * _f:.5f}. These intervals lie far apart
    ([`recon_synthetic.json`](../../real2sim2real/results/recon_synthetic.json)).

    **Gap check.** The t value assumes the seed values scatter like a normal law. Four values cannot check that.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_seeds = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_seeds])
    return (check_seeds,)


@app.cell(hide_code=True)
def _(check_seeds, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_seeds.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the Wilson ends from the score test": mo.md(rf"""
            Why a test? We want every rate that the count does not contradict (T2).
            Square the condition: $(\hat p - p)^2 \le z^2\,p(1-p)/n$. Both sides are quadratic in $p$.
            The equality has two roots, and they are the Wilson ends $p_\pm$.
            For $k = 0$, $\hat p = 0$: the roots are 0 and $z^2/(n + z^2)$.
            For $n$ = 8 that is {wilson(0, 8)[1]:.3f}; for $n$ = 100 it is {wilson(0, 100)[1]:.3f}.
            The test `test_wilson_is_the_score_test_set` keeps the rates on a grid and compares the ends.
            """),
            "Derivation: why 4 seeds need t": mo.md(rf"""
            Why not 1.96? The ratio $(\bar x - \mu)/(s/\sqrt n)$ divides by a noisy $s$.
            A small $s$ by chance makes the ratio large, so its tails are heavier (T4).
            For 3 degrees of freedom the chance $P(\lvert T \rvert \le t)$ has a closed form:
            $\tfrac{{2}}{{\pi}}\big(\theta + \sin\theta\cos\theta\big)$ with $\theta = \arctan(t/\sqrt 3)$.
            Setting it to 0.95 gives $t$ = {t_quantile(0.95, 3):.3f}.
            Setting $t$ = 1.96 gives {t_coverage(1.96, 3):.3f}: the coverage of the rule with $z$.
            The tests `test_t_series_matches_the_density` and `test_z_rule_coverage_by_monte_carlo` check both.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    mo.vstack(
        [
            mo.md(rf"""
            ## 3. Teach back

            **Teach back.** A friend reads "0 falls in {_m["g1_falls"][1]} episodes" and says: "the walker never falls".
            What do you answer? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            It did not fall in those {_m["g1_falls"][1]} simulated episodes.
            The Wilson interval of 0 of {_m["g1_falls"][1]} is 0 to {wilson(*_m["g1_falls"])[1]:.3f}.
            So a rate of up to about 1 fall in {1 / wilson(*_m["g1_falls"])[1]:.0f} episodes still fits.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1.
            For coverage and the Wald interval, read [Success-rate intervals](../learning/04_success_rate_intervals.py).
            For where the counts come from, read [demonstrations to a policy](12_demos_to_policy.py)
            and [the G1 walking controller](11_g1_walking.py).
            [The benchmark map](01_benchmark_map.py) names the question of each stage.
            [The closed loop](64_closed_loop_rollout.py) shows how a rollout counts a success.
            [Sim2sim](59_sim2sim.py) shows how many test walks a fall rate needs.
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
