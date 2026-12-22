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
def batch_time(b, t0, t1):
    """Service time of one batch: T(b) = t0 + b t1 (vol2 ch 10, "Batching physics and efficiency curves")."""
    return t0 + b * t1


@app.function
def batch_throughput(b, t0, t1):
    """Requests per second of a replica that always serves full batches: b / T(b), with times in ms."""
    return 1000.0 * b / batch_time(b, t0, t1)


@app.function
def fit_line(x, y):
    """Least-squares fit y = a + c x. Returns (a, c)."""
    c, a = np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)
    return float(a), float(c)


@app.function
def mean_time_in_system(s, rho, cs2):
    """M/G/1 mean time in system: S + S rho (1 + cs^2) / (2 (1 - rho)) (Pollaczek-Khinchine).

    cs2 = 1 gives M/M/1, W = S / (1 - rho) (vol1 ch 13, "The utilization-latency relationship"); cs2 = 0 gives M/D/1.
    """
    return s + s * rho * (1.0 + cs2) / (2.0 * (1.0 - rho))


@app.function
def mm1_p99(s, rho):
    """99th percentile of the time in system of M/M/1: ln(100) S / (1 - rho) (vol1 ch 13, "Tail latency")."""
    return math.log(100.0) * s / (1.0 - rho)


@app.function
def lindley(arrivals, services):
    """Departure times of a first-come first-served single server (Lindley recursion)."""
    dep = np.empty(len(arrivals))
    free = 0.0
    for i, (a, s) in enumerate(zip(arrivals, services)):
        free = max(free, a) + s
        dep[i] = free
    return dep


@app.function
def occupancy(arrivals, departures):
    """Time average of the number in the system between the first arrival and the last departure."""
    t = np.concatenate([arrivals, departures])
    d = np.concatenate([np.ones(len(arrivals)), -np.ones(len(departures))])
    order = np.lexsort((d, t))
    t, d = t[order], d[order]
    count = np.cumsum(d)
    return float(np.sum(count[:-1] * np.diff(t)) / (t[-1] - t[0]))


@app.function
def measured_serving():
    """Batch latency and a real-time queue on one GPU.

    Source: integrations/mlsysbook/results/serving.json, job 26317654 (measure_gpu.py serving).
    policy_mlp, char_gpt: (batch, median ms of one call from pinned host memory to a host result).
    queue_b1: max batch 1, (target load, measured busy share, mean ms, p99 ms, time-average count, lambda times W).
    queue_b32: max batch 32, (load over 1/T(1), requests per second, mean ms, p99 ms, mean batch).
    service_ms: T(1) of the transformer, the service time of the queue runs.
    """
    return {'gpu': 'NVIDIA H100 NVL',
            'job': '26317654',
            'policy_mlp': [(1, 0.121),
                           (2, 0.1105),
                           (4, 0.1095),
                           (8, 0.1099),
                           (16, 0.1098),
                           (32, 0.1503),
                           (64, 0.1563),
                           (128, 0.1638),
                           (256, 0.1489),
                           (512, 0.1756),
                           (1024, 0.2369)],
            'char_gpt': [(1, 1.164),
                         (2, 1.164),
                         (4, 1.163),
                         (8, 1.424),
                         (16, 2.179),
                         (32, 3.445),
                         (64, 6.395),
                         (128, 13.134),
                         (256, 24.685),
                         (512, 50.268),
                         (1024, 99.711)],
            'service_ms': 1.164,
            'queue_b1': [(0.2, 0.164, 1.076, 2.252, 0.1838, 0.1838),
                         (0.4, 0.332, 1.19, 2.905, 0.4167, 0.4167),
                         (0.6, 0.498, 1.502, 4.542, 0.7629, 0.7629),
                         (0.8, 0.668, 1.953, 6.104, 1.3291, 1.3291),
                         (0.9, 0.726, 2.31, 6.927, 1.711, 1.711)],
            'queue_b32': [(0.5, 417.8, 1.175, 1.957, 1.08),
                          (1.0, 886.3, 1.34, 2.031, 1.29),
                          (2.0, 1719.8, 1.513, 2.172, 1.93),
                          (4.0, 3411.9, 1.773, 2.786, 3.9),
                          (8.0, 7076.6, 3.043, 5.323, 13.57)]}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the batch service time and the throughput of one replica.",
         "T(b) = t0 + b t1 and b / T(b). The fixed part t0 is shared by the batch; t1 is paid by every request."),
        ("What is the mean time in system of M/M/1?",
         "W = S / (1 - rho). At rho = 0.9 it is ten times the service time."),
        ("How does service-time variation change the wait?",
         "Pollaczek-Khinchine: $W_{q}$ = S rho (1 + ${c_s}^{2}$) / (2 (1 - rho)). Constant service halves the M/M/1 wait."),
        ("Estimate the p99 latency of M/M/1.",
         "ln(100) S / (1 - rho), about 4.6 S / (1 - rho)."),
        ("State Little's law.",
         "L = lambda W: mean number in the system = arrival rate times mean time in the system."),
        ("Why can dynamic batching serve more than 1/T(1) requests per second?",
         "The waiting requests share one fixed cost t0: the throughput b / (t0 + b t1) grows with b."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Time is wait plus service",
         "A request's time in the system is its waiting time plus its service time."),
        ("T2", "Load is rate times service",
         "The offered load is defined as rho = lambda S: arrivals per second times seconds of service each."),
        ("T3", "Little's law on a window",
         "On a window that starts and ends empty, the mean count equals arrival rate times mean time in system."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("B", "Batch time: fixed plus per item", ["T1"]),
        ("X", "Throughput grows with batch", ["B"]),
        ("Q", "Waiting explodes near full load", ["T1", "T2"]),
        ("P", "The tail grows with it", ["Q"]),
        ("L", "Count equals rate times time", ["T3"]),
        ("G", "Load and batch for a budget", ["X", "P", "L"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A request waits 3 ms and is then served in 2 ms. What is its time in the system?",
         "5 ms", ["3 ms", "2 ms", "6 ms"],
         "Wait plus service (T1). The answer 3 ms counts only the queue; 2 ms only the service. "
         "If this was new, read [Success-rate intervals](../learning/04_success_rate_intervals.py) for means of samples."),
        ("footing", "100 requests arrive each second, and each needs 4 ms of service. What is the load?",
         "0.4", ["25", "4", "0.04"],
         "rho = lambda S = 100 / s x 0.004 s = 0.4 (T2). The answer 25 divides the rate by the service time. "
         "If this was new, reread T2 and keep the units: requests per second times seconds."),
        (1, "T(b) = 1.3 + 0.2 b ms. What are the throughputs at batch 1 and at batch 32?",
         "667 and 4156 per second", ["667 and 667 per second", "769 and 24615 per second",
                                     "667 and 21333 per second"],
         "1000 / 1.5 = 667 and 32 000 / 7.7 = 4156 per second. The answer 769 and 24615 forgets the per-item part t1; "
         "21333 multiplies the batch-1 rate by 32."),
        (1, "Which part of T(b) does a batch share among its requests?",
         "The fixed part t0", ["The per-item part t1", "Both parts equally", "Neither part"],
         "t0 is paid once per call: launches, transfers, Python. Each request still pays its own t1."),
        (2, "M/M/1 with S = 2 ms and rho = 0.9. What is the mean time in the system?",
         "20 ms", ["2.2 ms", "18 ms", "11 ms"],
         "W = S / (1 - rho) = 2 / 0.1 = 20 ms. The answer 18 ms is the wait alone; 2.2 ms multiplies by 1.1."),
        (2, "Service becomes constant (${c_s}^{2}$ = 0) instead of exponential, at the same load. What happens to the wait?",
         "It halves", ["It doubles", "It stays the same", "It drops to zero"],
         "$W_{q}$ has the factor (1 + ${c_s}^{2}$) / 2: from 1 to 1/2. Arrivals still bunch, so the wait does not vanish."),
        (3, "lambda = 200 requests per second and W = 15 ms. How many requests are in the system on average?",
         "3", ["0.075", "13.3", "215"],
         "L = lambda W = 200 x 0.015 = 3 (T3). The answer 13.3 divides W by the rate instead of multiplying."),
        (3, "The load passes 1/T(1). What lets a dynamic-batching server keep up?",
         "Batches grow and share t0", ["The service time drops", "Requests are dropped", "The queue stays empty"],
         "Waiting requests join one call; b / (t0 + b t1) rises with b. The measured mean batch grows with the load."),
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
def test_mm1_mean_and_tail_against_a_simulation():
    # 300,000 customers at rho = 0.8: the mean has a relative standard error near 1.5 %, the p99 near 3 %.
    # Tolerances of 8 % and 12 % fail a correct formula with a probability below 1e-6.
    rng = np.random.default_rng(0)
    s, rho, n = 1.0, 0.8, 300_000
    arr = np.cumsum(rng.exponential(s / rho, n))
    w = (lindley(arr, rng.exponential(s, n)) - arr)[10_000:]
    assert abs(w.mean() / mean_time_in_system(s, rho, 1.0) - 1) < 0.08
    assert abs(np.percentile(w, 99) / mm1_p99(s, rho) - 1) < 0.12


@app.function
def test_md1_wait_is_half_of_mm1():
    rng = np.random.default_rng(1)
    s, rho, n = 1.0, 0.7, 300_000
    arr = np.cumsum(rng.exponential(s / rho, n))
    wq = (lindley(arr, np.full(n, s)) - arr - s)[10_000:]
    assert abs(wq.mean() / (mean_time_in_system(s, rho, 0.0) - s) - 1) < 0.06
    assert abs((mean_time_in_system(s, rho, 0.0) - s) / (mean_time_in_system(s, rho, 1.0) - s) - 0.5) < 1e-12


@app.function
def test_little_law_holds_on_any_path():
    rng = np.random.default_rng(2)
    arr = np.cumsum(rng.exponential(1.0, 3000))
    dep = lindley(arr, rng.uniform(0.1, 1.6, 3000))
    lam = len(arr) / (dep[-1] - arr[0])
    assert abs(occupancy(arr, dep) / (lam * np.mean(dep - arr)) - 1) < 1e-9


@app.function
def test_fit_recovers_a_line():
    b = np.array([1, 2, 4, 8, 16, 32, 64])
    a, c = fit_line(b, batch_time(b, 1.3, 0.2))
    assert abs(a - 1.3) < 1e-9 and abs(c - 0.2) < 1e-9


@app.function
def test_measured_queue_obeys_little_and_grows_with_load():
    # Measured data: the time-average count equals lambda W within 2 %, and the highest load waits longest.
    m = measured_serving()
    for _, _, _, _, count, lam_w in m["queue_b1"]:
        assert abs(count / lam_w - 1) < 0.02
    means = [row[2] for row in m["queue_b1"]]
    assert means[-1] == max(means) and means[-1] > means[0]
    batches = [row[4] for row in m["queue_b32"]]
    assert batches[-1] > batches[0]


@app.function
def test_quiz_answers():
    assert 3 + 2 == 5 and abs(100 * 0.004 - 0.4) < 1e-12
    assert round(batch_throughput(1, 1.3, 0.2)) == 667 and round(batch_throughput(32, 1.3, 0.2)) == 4156
    assert round(1000 / 1.3) == 769 and round(32000 / 1.3) == 24615 and round(32 * 1000 / 1.5) == 21333
    assert abs(mean_time_in_system(2.0, 0.9, 1.0) - 20.0) < 1e-9
    assert abs(200 * 0.015 - 3.0) < 1e-12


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo



@app.cell(hide_code=True)
def _(mo):
    _m = measured_serving()
    mo.md(rf"""
    # Serving: batching, queues and Little's law

    A policy server answers many robots, or many camera frames, at once. Each request waits, then gets served.
    When does the wait explode, and how much does batching buy? This notebook answers with three formulas.
    Each one is checked against a real-time queue on an {_m["gpu"]}.

    | Where this idea lives in the repository | File |
    |---|---|
    | Measurements behind this notebook (batch sweep, queue runs) | [`integrations/mlsysbook/`](../../integrations/mlsysbook/README.md) |
    | Dynamic batching and readiness of a policy server | [`integrations/serving_reliability/`](../../integrations/serving_reliability/README.md) |
    | Why batch 1 is memory bound | [Iron Law and roofline](01_iron_law_roofline.py) |

    Source of the formulas: *Machine Learning Systems* (V. Janapa Reddi), volume 1, chapter 13 "Queuing Theory" and
    "Throughput Optimization", and volume 2, chapter 10. This notebook copies no book text.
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
            A wrong answer names what to read first.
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
    ## 1. One call, many requests

    Why not serve each request alone? Every GPU call pays a fixed part $t_0$: launches, copies and Python.
    Each request adds its own arithmetic $t_1$. So a batch of $b$ takes $T(b) = t_0 + b\,t_1$ (T1).
    The throughput is $b / T(b)$: it rises with $b$ until $t_1$ dominates.
    The points are measured on the GPU for a 6-layer transformer and a small policy network.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    bat = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"T(\note{bb}{\tangle{b}}) = \note{t0}{\tangle{t0}} + \tangle{b} \cdot \note{t1}{\tangle{t1}}"
            ),
            parameters={
                "b": {"value": 8.0, "min_value": 1, "max_value": 1024, "step": 1, "digits": 0, "color": DATA},
                "t0": {"value": 1.3, "min_value": 0.01, "max_value": 20, "step": 0.01, "digits": 2, "color": MODEL},
                "t1": {"value": 0.2, "min_value": 0.0001, "max_value": 5, "step": 0.0001, "digits": 4, "color": MODEL},
            },
            notes={"bb": "batch size", "t0": "fixed ms per call", "t1": "ms per request"},
            theme="light",
        )
    )
    return (bat,)


@app.cell(hide_code=True)
def _(ObservablePlot, bat, mo):
    _v, _v0 = bat.values, bat.committed_values
    _m = measured_serving()
    t_b = batch_time(_v["b"], _v["t0"], _v["t1"])
    x_b = batch_throughput(_v["b"], _v["t0"], _v["t1"])
    _bs = np.geomspace(1, 1024, 80)
    _line = [{"b": float(x), "t": batch_time(x, _v["t0"], _v["t1"])} for x in _bs]
    _old = [{"b": float(x), "t": batch_time(x, _v0["t0"], _v0["t1"])} for x in _bs]
    _pts = [{"b": b, "t": t, "model": "transformer"} for b, t in _m["char_gpt"]]
    _pts += [{"b": b, "t": t, "model": "policy MLP"} for b, t in _m["policy_mlp"]]
    lat_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", tickFormat: "~g", label: "batch b", grid: true },
            y: { type: "log", tickFormat: "~g", label: "T(b) in ms", grid: true },
            color: { legend: true, domain: ["transformer", "policy MLP"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.line(old, { x: "b", y: "t", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(line, { x: "b", y: "t", stroke: "#6f5cbd", strokeWidth: 2.5 }),
                Plot.dot(pts, { x: "b", y: "t", fill: "model", r: 4 }),
                Plot.dot([{ b: bnow, t: tnow }], { x: "b", y: "t", stroke: "#246bce", strokeWidth: 3, r: 7 }),
            ],
        })
        """,
        variables={"line": _line, "old": _old, "pts": _pts, "bnow": _v["b"], "tnow": t_b},
        width=620,
        height=300,
    )
    _a, _c = fit_line([b for b, _ in _m["char_gpt"]], [t for _, t in _m["char_gpt"]])
    mo.vstack(
        [
            bat,
            lat_plot,
            mo.md(
                rf"""
                $T({_v["b"]:.0f}) = {t_b:.3f}$ ms, so one replica serves ${x_b:.0f}$ requests per second.
                A least-squares line through the transformer points gives $t_0 = {_a:.3f}$ ms and $t_1 = {_c:.4f}$ ms.
                Gray dashes: your line before the last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return t_b, x_b


@app.cell(hide_code=True)
def _(bat, mo, t_b, x_b):
    _v = bat.values
    _x1 = batch_throughput(1, _v["t0"], _v["t1"])
    _m = measured_serving()
    _p1, _p1k = _m["policy_mlp"][0][1], _m["policy_mlp"][-1][1]
    _pa, _pc = fit_line([b for b, _ in _m["policy_mlp"]], [t for _, t in _m["policy_mlp"]])
    _bstar = _pa / _pc if _pc > 0 else math.inf
    mo.md(rf"""
    **Analogy.** A bus costs the same fuel whether it carries one passenger or forty.
    Each passenger only adds a little boarding time.

    **Do.** Predict first, then drag to check:

    1. Set $b = 1$, then $b = 64$. By how much does the throughput grow?
    2. Lay the purple line on the teal points with $t_0$ and $t_1$.
    3. Make $t_1$ tiny. What limits the throughput then?

    **Observe.** Batch ${_v["b"]:.0f}$ gives ${x_b / _x1:.1f}$ times the throughput of batch 1, at a latency of
    ${t_b:.2f}$ ms. The policy MLP takes ${_p1:.3f}$ ms at batch 1 and ${_p1k:.3f}$ ms at batch
    {_m["policy_mlp"][-1][0]}. Its fitted fixed part outweighs the per-request part up to a batch of ${_bstar:.0f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bat = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_bat])
    return (check_bat,)


@app.cell(hide_code=True)
def _(check_bat, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_bat.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Waiting near full load

    Section 1 assumes the requests are ready. Real requests arrive at random times, so some wait.
    How long? At load $\rho = \lambda S$ (T2) the server is busy a share $\rho$ of the time.
    For random (Poisson) arrivals, the mean time in system is $W = S + S\,\rho\,(1+c_s^2) / (2(1-\rho))$ (T1).
    Here $c_s^2$ measures how much the service time varies: 1 for exponential, 0 for constant.
    The tail grows with it: for exponential service the p99 is $\ln(100)\,S/(1-\rho)$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    que = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"W &= \note{ss}{\tangle{S}} + \tangle{S} \cdot \frac{\note{rr}{\tangle{rho}} \cdot"
                r" (1 + \note{cc}{\tangle{cs2}})}{2\,(1 - \tangle{rho})}"
                r"\end{aligned}"
            ),
            parameters={
                "S": {"value": 2.0, "min_value": 0.1, "max_value": 50, "step": 0.1, "digits": 1, "color": MODEL},
                "rho": {"value": 0.8, "min_value": 0.0, "max_value": 0.98, "step": 0.01, "digits": 2, "color": WEIGHT},
                "cs2": {"value": 0.0, "min_value": 0.0, "max_value": 4.0, "step": 0.05, "digits": 2,
                        "color": UNCERTAINTY},
            },
            notes={"ss": "service ms", "rr": "load", "cc": "variation of service"},
            theme="light",
        )
    )
    return (que,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, que):
    _v, _v0 = que.values, que.committed_values
    _m = measured_serving()
    w_now = mean_time_in_system(_v["S"], _v["rho"], _v["cs2"])
    _rs = np.linspace(0.0, 0.97, 80)
    _cur = [{"rho": float(r), "w": mean_time_in_system(_v["S"], r, _v["cs2"]) / _v["S"], "c": "your setting"} for r in _rs]
    _cur += [{"rho": float(r), "w": mean_time_in_system(_v["S"], r, 1.0) / _v["S"], "c": "exponential service"} for r in _rs]
    _old = [{"rho": float(r), "w": mean_time_in_system(_v0["S"], r, _v0["cs2"]) / _v0["S"]} for r in _rs]
    _pts = [{"rho": u, "w": mean / _m["service_ms"]} for _, u, mean, _, _, _ in _m["queue_b1"]]
    que_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "load rho", grid: true, domain: [0, 1] },
            y: { type: "log", tickFormat: "~g", label: "W / S", grid: true },
            color: { legend: true, domain: ["your setting", "exponential service"], range: ["#246bce", "#888888"] },
            marks: [
                Plot.line(old, { x: "rho", y: "w", stroke: "#bbbbbb", strokeDasharray: "4,4" }),
                Plot.line(cur, { x: "rho", y: "w", stroke: "c", strokeWidth: 2.5 }),
                Plot.dot(pts, { x: "rho", y: "w", fill: "#147a68", r: 5 }),
            ],
        })
        """,
        variables={"cur": _cur, "old": _old, "pts": _pts},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            que,
            que_plot,
            mo.md(
                rf"""
                $W = {w_now:.2f}$ ms, ${w_now / _v["S"]:.1f}$ times the service time. For exponential service the p99
                would be ${mm1_p99(_v["S"], _v["rho"]):.1f}$ ms. Teal: the measured real-time queue on the GPU at batch 1.
                The x axis shows its measured busy share ($S = {_m["service_ms"]:.2f}$ ms).
                """
            ),
        ],
        gap=0.6,
    )
    return (w_now,)


@app.cell(hide_code=True)
def _(mo, que, w_now):
    _v = que.values
    _m = measured_serving()
    _last = _m["queue_b1"][-1]
    _s = _m["service_ms"]
    # W = S + S u (1 + c) / (2 (1 - u)), solved for c with the measured busy share u and mean W of each run.
    _cs2 = float(np.median([2 * (1 - u) * (w / _s - 1) / u - 1 for _, u, w, _, _, _ in _m["queue_b1"]]))
    mo.md(rf"""
    **Analogy.** A supermarket till at 50 % load rarely has a line. At 95 % one slow customer
    starts a line that takes ages to clear.

    **Do.** Predict first, then drag to check:

    1. Move $\rho$ from 0.5 to 0.9. How many times longer is $W$?
    2. Set $c_s^2$ from 0 to 1. Does the wait double?
    3. Which $c_s^2$ lays the blue line on the teal points?

    **Observe.** Your setting gives $W/S = {w_now / _v["S"]:.2f}$. Solved for $c_s^2$, the measured points give a median
    of ${_cs2:.2f}$. At a busy share of ${_last[1]:.2f}$ the measured mean was ${_last[2]:.2f}$ ms
    and the p99 ${_last[3]:.2f}$ ms.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_que = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_que])
    return (check_que,)


@app.cell(hide_code=True)
def _(check_que, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_que.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Little's law and dynamic batching

    How many requests sit in the server on average? Count them over a window that starts and ends empty.
    Each request adds its own time in system to the area under the count curve.
    So the mean count is $L = \lambda W$ (T3), whatever the order of service and whatever the batching.
    It turns a latency budget into a memory budget: $L$ requests need room at once.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    lit = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"L = \note{ll}{\tangle{lam}} \cdot \note{ww}{\tangle{W}}"
            ),
            parameters={
                "lam": {"value": 400.0, "min_value": 1, "max_value": 20000, "step": 1, "digits": 0, "color": DATA},
                "W": {"value": 5.0, "min_value": 0.1, "max_value": 200, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={"ll": "requests per second", "ww": "ms in the system"},
            theme="light",
        )
    )
    return (lit,)


@app.cell(hide_code=True)
def _(ObservablePlot, lit, mo):
    _v = lit.values
    _m = measured_serving()
    l_now = _v["lam"] * _v["W"] / 1000.0
    _pts = [{"x": lw, "y": count} for _, _, _, _, count, lw in _m["queue_b1"]]
    _top = max(max(p["x"] for p in _pts), l_now) * 1.1
    lit_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "lambda W (measured)", grid: true, domain: [0, top] },
            y: { label: "time-average count L (measured)", grid: true, domain: [0, top] },
            marks: [
                Plot.line([{ x: 0, y: 0 }, { x: top, y: top }], { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.dot(pts, { x: "x", y: "y", fill: "#147a68", r: 6 }),
                Plot.dot([{ x: lnow, y: lnow }], { x: "x", y: "y", stroke: "#246bce", strokeWidth: 3, r: 7 }),
            ],
        })
        """,
        variables={"pts": _pts, "top": _top, "lnow": l_now},
        width=300,
        height=280,
    )
    _bat = [{"load": load, "thr": thr} for load, thr, _, _, _ in _m["queue_b32"]]
    _cap = 1000.0 / _m["service_ms"]
    bat_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "offered load / (1/T(1))", grid: true },
            y: { label: "served per second", grid: true },
            marks: [
                Plot.ruleY([cap], { stroke: "#b45b1b", strokeDasharray: "4,4" }),
                Plot.line(bat, { x: "load", y: "thr", stroke: "#147a68", strokeWidth: 2 }),
                Plot.dot(bat, { x: "load", y: "thr", fill: "#147a68", r: 5 }),
            ],
        })
        """,
        variables={"bat": _bat, "cap": _cap},
        width=320,
        height=280,
    )
    mo.vstack(
        [
            lit,
            mo.hstack([lit_plot, bat_plot], justify="start", gap=1),
            mo.md(
                rf"""
                $L = {l_now:.2f}$ requests on average (blue ring on the diagonal). Left: every measured queue run lies on the
                diagonal. Right: with batches of up to 32 the server keeps up beyond $1/T(1) = {_cap:.0f}$ per second (dashed).
                """
            ),
        ],
        gap=0.6,
    )
    return (l_now,)


@app.cell(hide_code=True)
def _(l_now, lit, mo):
    _v = lit.values
    _m = measured_serving()
    _hi = _m["queue_b32"][-1]
    mo.md(rf"""
    **Analogy.** A cafe with 30 guests per hour, each staying two hours, holds 60 guests on average.
    It needs 60 chairs, whoever serves them.

    **Do.** Predict first, then drag to check:

    1. Double $\lambda$ at a fixed $W$. How many more requests sit in the server?
    2. Your budget allows 8 requests in memory at 400 per second. What $W$ fits?
    3. Read the right plot: does the served rate follow the offered load?

    **Observe.** You hold $L = {l_now:.1f}$ requests. At ${_hi[0]:.0f}$ times $1/T(1)$ the batching server served
    ${_hi[1]:.0f}$ per second. Its mean batch was ${_hi[4]:.1f}$, its mean latency ${_hi[2]:.2f}$ ms.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_lit = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_lit])
    return (check_lit,)


@app.cell(hide_code=True)
def _(check_lit, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_lit.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the waiting time": mo.md(r"""
            Why does the wait grow as $1/(1-\rho)$? A new request waits for the work that is already there.
            With Poisson arrivals it sees the time average: the residual service of the busy server plus the queue.
            The mean residual is $\rho\,E[S^2] / (2E[S])$, and the queue holds $\lambda W_q$ requests of mean $S$ (T3).
            So $W_q = \rho\,E[S^2]/(2E[S]) + \rho\,W_q$, which gives $W_q = S\rho(1+c_s^2)/(2(1-\rho))$ with
            $E[S^2] = S^2(1 + c_s^2)$. The tests `test_mm1_mean_and_tail_against_a_simulation` and
            `test_md1_wait_is_half_of_mm1` check $c_s^2 = 1$ and $c_s^2 = 0$ with a simulated queue.
            """),
            "Derivation: Little's law": mo.md(r"""
            Why does it hold for any service order? Draw the number in the system over time. The area under the
            curve adds up, request by request, the time each one spends inside: $\sum_i W_i$.
            Divide by the window length $T$: $L = \sum_i W_i / T = (n/T)(\sum_i W_i/n) = \lambda W$.
            Nothing in this step uses the order of service, so batching does not change the law.
            The test `test_little_law_holds_on_any_path` checks it on a simulated path to 1e-9.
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

            **Teach back.** A VLA server takes S = 40 ms per request at batch 1 and runs at 80 % load. Robots expect an
            answer within 250 ms for 99 % of requests. Does it meet the target with exponential service, and what
            would you change? Answer aloud first.
            """),
            mo.accordion({"Answer": mo.md(
                rf"The p99 estimate is $\ln(100) \cdot 40 / 0.2 = {mm1_p99(40.0, 0.8):.0f}$ ms: it misses. "
                rf"At 50 % load it is ${mm1_p99(40.0, 0.5):.0f}$ ms. Lower the load with a second replica, "
                r"or batch the waiting requests so that each call serves several."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the first derivation.
            Then read chapter 13 of volume 1, section "Queuing Theory", in the book's source.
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
