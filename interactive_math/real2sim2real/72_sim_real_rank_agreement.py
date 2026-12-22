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
def paper_points():
    """Figure 4 of arXiv 2511.04665 v1: (task, policy, iteration, sim successes, real successes, episodes).

    Decoded from the vector figure by real2sim2real/softbody_eval/paper_figure.py; every count is exact.
    """
    return [
        ("toy_packing", "DP", 1000, 2, 3, 20), ("toy_packing", "DP", 3000, 7, 7, 20),
        ("toy_packing", "DP", 5000, 15, 14, 20), ("toy_packing", "DP", 7000, 7, 8, 20),
        ("toy_packing", "DP", 16000, 9, 10, 20), ("toy_packing", "SmolVLA", 1000, 0, 0, 20),
        ("toy_packing", "SmolVLA", 3000, 1, 2, 20), ("toy_packing", "SmolVLA", 5000, 3, 7, 20),
        ("toy_packing", "SmolVLA", 10000, 6, 7, 20), ("toy_packing", "SmolVLA", 20000, 5, 6, 20),
        ("rope_routing", "ACT", 300, 5, 10, 27), ("rope_routing", "ACT", 500, 10, 12, 27),
        ("rope_routing", "ACT", 700, 15, 15, 27), ("rope_routing", "ACT", 1000, 19, 21, 27),
        ("rope_routing", "ACT", 4000, 20, 26, 27), ("rope_routing", "ACT", 7000, 22, 26, 27),
        ("rope_routing", "Pi-0", 10000, 17, 15, 27), ("rope_routing", "Pi-0", 20000, 26, 23, 27),
        ("rope_routing", "Pi-0", 29999, 24, 20, 27), ("t_block_pushing", "DP", 1000, 5, 5, 16),
        ("t_block_pushing", "DP", 3000, 12, 12, 16), ("t_block_pushing", "DP", 5000, 12, 13, 16),
        ("t_block_pushing", "DP", 7000, 14, 15, 16), ("t_block_pushing", "Pi-0", 10000, 9, 7, 16),
        ("t_block_pushing", "Pi-0", 20000, 12, 11, 16), ("t_block_pushing", "Pi-0", 29999, 15, 13, 16),
    ]


@app.function
def binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(0, k + 1))


@app.function
def wilson(k, n, z=1.959963984540054):
    """95 % Wilson score interval of the rate k / n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


@app.function
def clopper_pearson(k, n):
    """Exact 95 % interval (the paper's choice): solve the two binomial tail equations by bisection."""
    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        return 0.5 * (lo + hi)

    lo = 0.0 if k == 0 else solve(lambda p: 0.025 - (1 - binom_cdf(k - 1, n, p)))
    hi = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p) - 0.025)
    return lo, hi


@app.function
def pearson(a, b):
    """Pearson coefficient: the cosine of the angle between the two centred lists."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / den) if den > 0 else float("nan")


@app.function
def mmrv(sim, real):
    """Mean maximum rank variation (SIMPLER, arXiv 2405.05941): for each policy, the largest real-rate gap to a policy
    that the simulator orders the other way round; then the mean over the policies."""
    s, r = np.asarray(sim, dtype=float), np.asarray(real, dtype=float)
    worst = np.zeros(s.size)
    for i in range(s.size):
        for j in range(s.size):
            if (s[i] < s[j]) != (r[i] < r[j]):
                worst[i] = max(worst[i], abs(r[i] - r[j]))
    return float(worst.mean())


@app.function
def task_rates(task):
    """Simulated and real rates of all checkpoints of one task in Figure 4, and the episode count."""
    pts = [p for p in paper_points() if p[0] == task]
    n = pts[0][5]
    return np.array([p[3] / n for p in pts]), np.array([p[4] / n for p in pts]), n, pts


@app.function
def r_band(real_rates, n, draws=2000, bias=0.0, seed=0):
    """Spread of r when a simulator has the true rates (plus a bias) and each checkpoint runs n episodes.

    Every draw samples each simulated count from Binomial(n, clip(real + bias)) and each real count from
    Binomial(n, real). Returns the 2.5 %, 50 % and 97.5 % points of r.
    """
    rng = np.random.default_rng(seed)
    p = np.clip(np.asarray(real_rates) + bias, 0.0, 1.0)
    s = rng.binomial(n, p, size=(draws, p.size)) / n
    r = rng.binomial(n, np.asarray(real_rates), size=(draws, p.size)) / n
    vals = np.array([pearson(a, b) for a, b in zip(s, r) if a.std() > 0 and b.std() > 0])
    return [float(np.quantile(vals, q)) for q in (0.025, 0.5, 0.975)]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why is one success rate from 27 episodes uncertain?",
         "The count is binomial. Its spread is sqrt(p (1 - p) / n), so the 95 % interval is about plus or minus 0.15."),
        ("How many more episodes halve the width of the interval?",
         "Four times as many: the width shrinks with one over the square root of n."),
        ("What does Pearson r measure between simulated and real rates?",
         "Whether they rise and fall together along a straight line. Shifting or scaling one list does not change r."),
        ("What does MMRV measure?",
         "For each policy, the largest real gap to a policy that the simulator ranks the wrong way; then the mean. 0 means no flip."),
        ("Can a perfect simulator show r below 0.9 with 27 episodes per checkpoint?",
         "Yes. Binomial noise in both columns alone can pull r down, more so when the checkpoints have similar rates."),
        ("Which number would you report to decide which checkpoint to send to the robot?",
         "MMRV, with intervals on each rate: the choice depends on the ranking, not on a straight-line fit."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Counts of tries are binomial",
         "The success count of n independent tries with chance p follows the binomial distribution."),
        ("T2", "r is a cosine",
         "The Pearson coefficient of two lists is the cosine of the angle between the two centred lists."),
        ("T3", "Share spread shrinks with n",
         "For n independent 0-or-1 tries with chance p, the success share has variance p (1 - p) / n."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("I", "Interval of one success rate", ["T1", "T3"]),
        ("R", "Pearson r: rates line up", ["T2"]),
        ("M", "MMRV: the cost of rank flips", ["R"]),
        ("N", "Noise in r from few episodes", ["I", "R"]),
        ("G", "Trust a sim ranking or not", ["M", "N"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "A policy succeeds in 14 of 16 episodes. What is its success rate?",
         "0.875", ["0.14", "0.16"],
         "14 / 16 = 0.875. The other answers divide by 100. "
         "If this was new, read [Success rates and their error bars](../learning/04_success_rate_intervals.py)."),
        ("footing", "Two lists rise together on a perfect straight line. What is their Pearson coefficient?",
         "1", ["0", "-1"],
         "A rising straight line gives r = 1; a falling one gives -1. "
         "If this was new, read [Evaluation](13_evaluation.py)."),
        (1, "A checkpoint succeeds in 22 of 27 episodes. About how wide is its 95 % interval?",
         "About 0.3", ["About 0.03", "About 1.0"],
         "Wilson gives about 0.63 to 0.92, a width near 0.3. The answer 0.03 forgets that 27 tries are few."),
        (1, "You want an interval half as wide. How many episodes do you need?",
         "4 times as many", ["2 times as many", "8 times as many"],
         "The spread is sqrt(p (1 - p) / n) (T3): halving it needs n four times larger. "
         "The answer 2 times forgets the square root."),
        (2, "Sim says A 0.5 and B 0.6. Real says A 0.7 and B 0.6. What is the MMRV of these two policies?",
         "0.1", ["0.0", "0.2"],
         "The two orders disagree. Each policy gets the real gap 0.1, and the mean is 0.1. "
         "The answer 0.2 adds the two gaps instead of averaging them."),
        (2, "You add 0.1 to every simulated rate. What happens to r?",
         "It stays the same", ["It rises with them", "It falls by 0.1"],
         "r is a cosine of centred lists (T2). A shift disappears when you subtract the mean."),
        (3, "A simulator has exactly the real rates; every checkpoint runs 27 episodes. Can r fall below 0.9?",
         "Yes, by chance", ["No, never", "Only with a bias"],
         "Both columns carry binomial noise (T1). With checkpoints of similar rates the noise is large next to the true spread."),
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
def test_intervals_cover_as_promised():
    # Exact coverage by summing the binomial distribution: Clopper-Pearson never covers less than 95 %.
    for n in (16, 20, 27):
        for p in (0.1, 0.5, 0.8, 0.95):
            cover = sum(math.comb(n, k) * p**k * (1 - p) ** (n - k)
                        for k in range(n + 1) if clopper_pearson(k, n)[0] <= p <= clopper_pearson(k, n)[1])
            assert cover >= 0.95 - 1e-9
    # Wilson ends solve |k/n - p| = z sqrt(p (1 - p) / n).
    z = 1.959963984540054
    for k, n in [(5, 27), (22, 27), (14, 16)]:
        for p in wilson(k, n):
            assert abs(abs(k / n - p) - z * math.sqrt(p * (1 - p) / n)) < 1e-9


@app.function
def test_pearson_is_shift_and_scale_free_and_matches_numpy():
    rng = np.random.default_rng(0)  # exact identities; the seed picks the lists
    for _ in range(20):
        a, b = rng.random(8), rng.random(8)
        assert abs(pearson(a, b) - np.corrcoef(a, b)[0, 1]) < 1e-12
        assert abs(pearson(3 * a + 0.1, b) - pearson(a, b)) < 1e-12


@app.function
def test_mmrv_counts_only_flips():
    assert mmrv([0.1, 0.5, 0.9], [0.2, 0.6, 0.8]) == 0.0
    assert abs(mmrv([0.5, 0.6], [0.7, 0.6]) - 0.1) < 1e-12
    # A brute-force count over all ordered pairs, written out as a double loop with the definition.
    rng = np.random.default_rng(1)
    for _ in range(20):
        s, r = rng.random(6), rng.random(6)
        ref = np.mean([max([abs(r[i] - r[j]) for j in range(6) if (s[i] - s[j]) * (r[i] - r[j]) < 0] or [0.0])
                       for i in range(6)])
        assert abs(mmrv(s, r) - ref) < 1e-12


@app.function
def test_figure4_agreement_numbers():
    # The two policies of each task in Figure 4 only: the paper's Table 1 uses more checkpoints, so values differ.
    for task in ("toy_packing", "rope_routing", "t_block_pushing"):
        s, r, n, pts = task_rates(task)
        assert len(pts) in (9, 10, 7) and 0.8 < pearson(s, r) <= 1.0 and 0.0 <= mmrv(s, r) < 0.2


@app.function
def test_monte_carlo_band_shrinks_with_more_episodes():
    _, real, _, _ = task_rates("rope_routing")
    small, large = r_band(real, 27), r_band(real, 270)
    assert large[2] - large[0] < small[2] - small[0] and small[0] < 0.9  # 2000 draws: quantile error near 0.01


@app.function
def test_widget_edges_stay_finite():
    for k, n in [(0, 5), (5, 5), (0, 200), (200, 200)]:
        assert all(math.isfinite(x) for x in wilson(k, n) + clopper_pearson(k, n))
    for n in (5, 200):
        for bias in (-0.3, 0.3):
            assert all(math.isfinite(x) for x in r_band(task_rates("t_block_pushing")[1], n, draws=300, bias=bias))


@app.function
def test_quiz_answers():
    assert abs(14 / 16 - 0.875) < 1e-12 and abs(pearson([1, 2, 3], [2, 4, 6]) - 1.0) < 1e-12
    lo, hi = wilson(22, 27)
    assert 0.25 < hi - lo < 0.35
    w16, w64 = wilson(8, 16), wilson(32, 64)
    assert abs((w64[1] - w64[0]) / (w16[1] - w16[0]) - 0.5) < 0.05
    assert abs(mmrv([0.5, 0.6], [0.7, 0.6]) - 0.1) < 1e-12
    assert abs(pearson(np.array([0.2, 0.5, 0.9]) + 0.1, [0.3, 0.4, 0.8]) - pearson([0.2, 0.5, 0.9], [0.3, 0.4, 0.8])) < 1e-12
    assert r_band(task_rates("rope_routing")[1], 27)[0] < 0.9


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

    # Role palette of interactive_math/curriculum.json. Counts are data, episode counts are model, the bias of a
    # simulator is uncertainty.
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    UNC = {"light": "#b45b1b", "dark": "#ffad66"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNC, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Does the simulator rank policies like the robot? Intervals, Pearson r and MMRV

    A simulator for policy tests is worth its cost only if it says the same as the robot.
    Real2Sim-Eval runs each checkpoint in the twin and on the real arm, then compares the two success rates.
    This notebook explains the three numbers of that comparison and how much luck sits in them.
    It uses the exact counts of Figure 4 of the paper.

    | Where this idea lives in the repository | File |
    |---|---|
    | The statistics of the stage, with tests | [`real2sim2real/softbody_eval/metrics.py`](../../real2sim2real/softbody_eval/metrics.py) |
    | Our rerun against the paper's counts | [`real2sim2real/softbody_eval/report.py`](../../real2sim2real/softbody_eval/report.py) |
    | The counts of Figure 4, decoded | [`real2sim2real/softbody_eval/results/paper_figure4.json`](../../real2sim2real/softbody_eval/results/paper_figure4.json) |
    | Success rates and error bars in general | [`../learning/04_success_rate_intervals.py`](../learning/04_success_rate_intervals.py) |

    | Term | Meaning |
    |---|---|
    | checkpoint | The saved weights of a policy after some training steps |
    | success rate | Successes divided by episodes, for one checkpoint in one world |
    | interval | The range of rates that the count supports at 95 % |
    | rank flip | Two checkpoints in the opposite order in sim and on the robot |

    Sources: Zhang et al., [arXiv 2511.04665](https://arxiv.org/abs/2511.04665), section IV and Figure 4;
    Li et al., [arXiv 2405.05941](https://arxiv.org/abs/2405.05941) (SIMPLER) for MMRV.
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
    ## 1. One rate, and how sure it is

    Every point of the comparison is a count: $k$ successes in $n$ episodes. The count is binomial (T1).
    Its share has the spread $\sqrt{p(1-p)/n}$ (T3). With $n = 27$ that is about 0.08 at $p = 0.8$.
    The paper puts a Clopper-Pearson interval on each rate. The Wilson interval is a close and simpler cousin:

    $$p_\pm = \frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \qquad z = 1.96 .$$

    Drag the count and the number of episodes.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    rate_widget = mo.ui.anywidget(
        TangleLatex(
            latex=r"\hat p = \frac{\note{nk}{\tangle{k}}}{\note{nn}{\tangle{n}}}",
            parameters={
                "k": {"value": 22, "min_value": 0, "max_value": 200, "step": 1, "digits": 0, "color": DATA},
                "n": {"value": 27, "min_value": 5, "max_value": 200, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"nk": "successes", "nn": "episodes"},
            theme="light",
        )
    )
    return (rate_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, rate_widget):
    _n = int(rate_widget.values["n"])
    _k = min(int(rate_widget.values["k"]), _n)
    _ns = [10, 16, 20, 27, 50, 100, 200]
    _rows = []
    for _m in _ns:
        _kk = round(_k / _n * _m)
        for _name, _f in (("Wilson", wilson), ("Clopper-Pearson", clopper_pearson)):
            _lo, _hi = _f(_kk, _m)
            _rows.append({"n": _m, "lo": _lo, "hi": _hi, "m": _name, "p": _kk / _m})
    width_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 48,
            x: { type: "log", label: "episodes n" }, y: { domain: [0, 1], grid: true, label: "success rate" },
            color: { legend: true, domain: ["Wilson", "Clopper-Pearson"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.link(rows, { x1: (d) => d.n * (d.m === "Wilson" ? 0.97 : 1.03), x2: (d) => d.n * (d.m === "Wilson" ? 0.97 : 1.03),
                                  y1: "lo", y2: "hi", stroke: "m", strokeWidth: 3 }),
                Plot.dot(rows, { x: "n", y: "p", fill: "#147a68", r: 3 }),
                Plot.ruleX([now], { stroke: "#888888", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"rows": _rows, "now": _n},
        width=620,
        height=270,
    )
    mo.vstack(
        [
            rate_widget,
            width_plot,
            mo.md(
                r"""
                Each bar is the 95 % interval of the same rate measured with $n$ episodes. Blue is Wilson, orange is Clopper-Pearson.
                The dashed line marks your $n$. The teal dots are the rates.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, rate_widget):
    _n = int(rate_widget.values["n"])
    _k = min(int(rate_widget.values["k"]), _n)
    _w, _c = wilson(_k, _n), clopper_pearson(_k, _n)
    mo.md(rf"""
    **Analogy.** A coin that lands heads 22 times in 27 throws is probably biased. It could still be a 65 % coin or a 90 % coin.

    **Do.** Predict first, then drag to check:

    1. Keep the rate and raise $n$ from 27 to 108. How much narrower does the interval get?
    2. Set $k = n$. Does the interval reach 1? How far down does it go?
    3. Compare Wilson and Clopper-Pearson at $n = 16$. Which one is wider?

    **Observe.** {_k} of {_n} gives $\hat p = {_k / _n:.3f}$.
    Wilson: [{_w[0]:.3f}, {_w[1]:.3f}], width {_w[1] - _w[0]:.3f}. Clopper-Pearson: [{_c[0]:.3f}, {_c[1]:.3f}], width {_c[1] - _c[0]:.3f}.

    The paper evaluates 16 to 27 episodes for each checkpoint. So each point of its plots wobbles by about 0.15 either way.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_rate = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_rate])
    return (check_rate,)


@app.cell(hide_code=True)
def _(check_rate, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_rate.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Two scores for many checkpoints: Pearson r and MMRV

    One rate says nothing about the simulator. The question is whether sim and real agree over many checkpoints.
    Pearson $r$ asks whether the two lists rise together along a straight line (T2).
    MMRV asks a sharper question for checkpoint selection: does the simulator put any two checkpoints in the wrong order?

    $$\mathrm{MMRV} = \frac1N\sum_i \max_j\ |R_i - R_j|\ \mathbf 1\big[(S_i < S_j) \ne (R_i < R_j)\big].$$

    $S$ is the simulated rate, $R$ the real one. Below are the 9 rope-routing checkpoints of Figure 4. Drag one simulated count.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    flip_widget = mo.ui.anywidget(
        TangleLatex(
            latex=r"S_{\text{ACT, 7000}} = \note{nk}{\tangle{k}} / 27",
            parameters={"k": {"value": 22, "min_value": 0, "max_value": 27, "step": 1, "digits": 0, "color": DATA}},
            notes={"nk": "simulated successes of one checkpoint"},
            theme="light",
        )
    )
    return (flip_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, flip_widget, mo):
    _s, _r, _n, _pts = task_rates("rope_routing")
    _s = _s.copy()
    _i = [p[1:3] for p in _pts].index(("ACT", 7000))
    _s[_i] = int(flip_widget.values["k"]) / 27
    scatter = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 48, aspectRatio: 1,
            x: { domain: [0, 1], label: "real success rate" }, y: { domain: [0, 1], grid: true, label: "simulated success rate" },
            color: { legend: true, domain: ["ACT", "Pi-0"], range: ["#147a68", "#246bce"] },
            marks: [
                Plot.line([[0, 0], [1, 1]], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.dot(rows, { x: "r", y: "s", fill: "p", r: (d) => d.moved ? 8 : 5, stroke: "#222222" }),
            ],
        })
        """,
        variables={"rows": [{"r": float(a), "s": float(b), "p": p[1], "moved": i == _i} for i, (a, b, p) in enumerate(zip(_r, _s, _pts))]},
        width=360,
        height=340,
    )
    mo.vstack(
        [
            flip_widget,
            scatter,
            mo.md(
                r"""
                Each dot is one checkpoint of rope routing: real rate across, simulated rate up. The big dot is ACT at 7,000 steps.
                The dashed line is perfect agreement.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(flip_widget, mo):
    _s, _r, _n, _pts = task_rates("rope_routing")
    _s0 = _s.copy()
    _s = _s.copy()
    _i = [p[1:3] for p in _pts].index(("ACT", 7000))
    _s[_i] = int(flip_widget.values["k"]) / 27
    _rows = []
    for _t in ("toy_packing", "rope_routing", "t_block_pushing"):
        _a, _b, _, _q = task_rates(_t)
        _rows.append(f"| {_t.replace('_', ' ')} | {len(_q)} | {pearson(_a, _b):.3f} | {mmrv(_a, _b):.3f} |")
    _table = "\n    ".join(_rows)
    mo.md(rf"""
    **Analogy.** Two judges score the same dancers. A high r says their scores move together. A low MMRV says they agree on who beats whom.

    **Do.** Predict first, then drag to check:

    1. Lower the big dot to 10. Which score reacts more, r or MMRV?
    2. Raise it to 27. Does r go up even though the dot leaves the diagonal?
    3. Find the smallest count at which the big dot no longer flips with any other checkpoint.

    **Observe.** With the paper's count 22: r = {pearson(_s0, _r):.3f}, MMRV = {mmrv(_s0, _r):.3f}.
    With your count {int(flip_widget.values["k"])}: r = {pearson(_s, _r):.3f}, MMRV = {mmrv(_s, _r):.3f}.

    The same scores for the two policies of each task in Figure 4:

    | Task | Checkpoints | r | MMRV |
    |---|---|---|---|
    {_table}

    These differ from Table 1 of the paper (rope r 0.901, MMRV 0.174). Table 1 uses all policies of a task, Figure 4 only two.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_flip = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_flip])
    return (check_flip,)


@app.cell(hide_code=True)
def _(check_flip, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_flip.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. How much of r is luck?

    Section 1 showed that each rate wobbles. So $r$ wobbles too, even for a perfect simulator.
    To see how much, pretend the simulator has exactly the real rates of the rope checkpoints.
    Draw both columns again from the binomial (T1), many times, and compute $r$ each time.
    A bias shifts all simulated rates. Drag the number of episodes and the bias.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNC, mo):
    luck_widget = mo.ui.anywidget(
        TangleLatex(
            latex=r"S_i \sim \mathrm{Bin}\big(\note{nn}{\tangle{n}},\ R_i + \note{nb}{\tangle{bias}}\big)/n",
            parameters={
                "n": {"value": 27, "min_value": 5, "max_value": 200, "step": 1, "digits": 0, "color": MODEL},
                "bias": {"value": 0.0, "min_value": -0.3, "max_value": 0.3, "step": 0.05, "digits": 2, "color": UNC},
            },
            notes={"nn": "episodes for each checkpoint", "nb": "shift of all sim rates"},
            theme="light",
        )
    )
    return (luck_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, luck_widget, mo):
    _real = task_rates("rope_routing")[1]
    _b = float(luck_widget.values["bias"])
    _ns = [8, 16, 27, 50, 100, 200]
    _bands = [r_band(_real, m, draws=600, bias=_b) for m in _ns]
    _now = r_band(_real, int(luck_widget.values["n"]), draws=600, bias=_b)
    band_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 48,
            x: { type: "log", label: "episodes for each checkpoint" }, y: { domain: [0, 1], grid: true, label: "Pearson r" },
            marks: [
                Plot.areaY(rows, { x: "n", y1: "lo", y2: "hi", fill: "#b45b1b", fillOpacity: 0.2 }),
                Plot.line(rows, { x: "n", y: "mid", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.ruleY([0.9], { stroke: "#147a68", strokeDasharray: "4,4" }),
                Plot.dot([now], { x: "n", y: "mid", fill: "#6f5cbd", r: 6 }),
                Plot.link([now], { x1: "n", x2: "n", y1: "lo", y2: "hi", stroke: "#6f5cbd", strokeWidth: 3 }),
            ],
        })
        """,
        variables={"rows": [{"n": m, "lo": b[0], "mid": b[1], "hi": b[2]} for m, b in zip(_ns, _bands)],
                   "now": {"n": int(luck_widget.values["n"]), "lo": _now[0], "mid": _now[1], "hi": _now[2]}},
        width=620,
        height=270,
    )
    mo.vstack(
        [
            luck_widget,
            band_plot,
            mo.md(
                r"""
                The band holds 95 % of the values of $r$ for a simulator with the real rates plus the bias.
                The purple bar is your number of episodes. The dashed line marks $r = 0.9$, the paper's level.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(luck_widget, mo):
    _real = task_rates("rope_routing")[1]
    _n, _b = int(luck_widget.values["n"]), float(luck_widget.values["bias"])
    _lo, _mid, _hi = r_band(_real, _n, draws=600, bias=_b)
    mo.md(rf"""
    **Analogy.** Two honest thermometers in the same room never show quite the same numbers. Their readings still agree in trend.

    **Do.** Predict first, then drag to check:

    1. At 27 episodes and no bias, does the band reach below 0.9?
    2. Set the bias to 0.2. Does r drop, or only MMRV-type ranking?
    3. How many episodes keep the whole band above 0.9?

    **Observe.** With {_n} episodes and bias {_b:+.2f}, 95 % of the values of $r$ lie in [{_lo:.3f}, {_hi:.3f}], median {_mid:.3f}.
    A bias moves rates off the diagonal but leaves $r$ high, until rates hit 0 or 1 and get clipped.
    So a high $r$ does not mean the simulator gets the rates right. It means it gets the trend right.

    The appendix of the paper reruns the simulator with 200 random starts per checkpoint; the lowest $r$ is then 0.897.
    Our stage reruns the rope checkpoints of ACT: [`real2sim2real/softbody_eval/README.md`](../../real2sim2real/softbody_eval/README.md).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_luck = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_luck])
    return (check_luck,)


@app.cell(hide_code=True)
def _(check_luck, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_luck.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the width of the interval": mo.md(r"""
            Why a square root? The share $\hat p = k/n$ has variance $p(1-p)/n$ (T3), so its spread is $\sqrt{p(1-p)/n}$.
            The 95 % interval is about $\pm 1.96$ spreads wide. Four times $n$ halves it.
            The Wilson ends solve $|\hat p - p| = z\sqrt{p(1-p)/n}$ for $p$, a quadratic equation; the formula of section 1 is its two roots.
            Clopper-Pearson solves the two tail equations $P(X \ge k \mid p) = 0.025$ and $P(X \le k \mid p) = 0.025$ exactly.
            Test: `test_intervals_cover_as_promised` sums the binomial distribution and finds coverage of at least 95 %.
            """),
            "Derivation: why a shift does not change r": mo.md(r"""
            Why centre first? The definition of $r$ subtracts each mean (T2). A shift by $c$ adds $c$ to the mean too, so the centred list stays.
            A positive scale multiplies the centred list; the cosine of an angle does not depend on the lengths.
            Test: `test_pearson_is_shift_and_scale_free_and_matches_numpy`.
            """),
            "Derivation: MMRV in words": mo.md(r"""
            Why the maximum? A deployment picks one checkpoint. The worst flip of a checkpoint is the largest real loss you risk by trusting the sim order.
            Why the mean? It summarises that risk over all checkpoints. Flips between checkpoints with equal real rates cost 0.
            Test: `test_mmrv_counts_only_flips` compares with a direct double loop.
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

            **Teach back.** Your team reports "sim-real r = 0.95 on 6 checkpoints, 16 episodes each" and wants to drop real-robot tests.
            What would you ask before you agree?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(r"""
                    First, the intervals: with 16 episodes each rate wobbles by about 0.2, so show them on every point.
                    Second, the ranking: report MMRV. A high r with a few flips between the top checkpoints still picks the wrong one.
                    Third, the bias: r ignores a shift. Ask whether the absolute rates match, if the robot must reach a target rate.
                    Fourth, luck: simulate the band of r for 6 checkpoints and 16 episodes, as in section 3.
                    Keep a small real-robot check for the chosen checkpoint.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the intervals did not come, reread section 1. If MMRV did not come, rerun section 2.
            Then read the comparison of our rerun with the paper in [`real2sim2real/softbody_eval/README.md`](../../real2sim2real/softbody_eval/README.md).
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
