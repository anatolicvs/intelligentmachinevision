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
def ring_time_ms(n, size_mb, alpha_us, bw_gbs):
    """Ring AllReduce in ms: 2 (N-1) alpha + 2 (N-1)/N * S / B (vol2 ch 5, section "Ring AllReduce").

    S in MB (1e6 bytes), alpha in microseconds, B in GB/s (1e9 bytes/s).
    """
    if n <= 1:
        return 0.0
    return 2 * (n - 1) * alpha_us / 1000.0 + 2 * (n - 1) / n * size_mb / bw_gbs


@app.function
def tree_time_ms(n, size_mb, alpha_us, bw_gbs):
    """Simple tree AllReduce in ms: 2 log2(N) alpha + 2 log2(N) S / B (vol2 ch 5, section "Tree AllReduce")."""
    if n <= 1:
        return 0.0
    lg = math.log2(n)
    return 2 * lg * alpha_us / 1000.0 + 2 * lg * size_mb / bw_gbs


@app.function
def crossover_mb(n, alpha_us, bw_gbs):
    """Message size in MB where the ring and the tree take the same time (exact for the two linear models)."""
    lg = math.log2(n)
    denom = lg - (n - 1) / n
    if denom <= 0:
        return math.inf
    return alpha_us * 1e-6 * bw_gbs * 1e9 * (n - 1 - lg) / denom / 1e6


@app.function
def ring_allreduce_simulated(chunks):
    """Run reduce-scatter and all-gather on a ring with real arrays.

    chunks[i][j] is chunk j of device i. Returns (result of every device, bytes sent on each link, steps).
    """
    n = len(chunks)
    data = [[c.copy() for c in dev] for dev in chunks]
    sent = np.zeros(n)
    steps = 0
    for s in range(n - 1):  # reduce-scatter: after n-1 steps device i owns the full sum of chunk (i + 1) mod n
        steps += 1
        msgs = [(i, (i - s) % n, data[i][(i - s) % n].copy()) for i in range(n)]
        for i, j, payload in msgs:
            data[(i + 1) % n][j] += payload
            sent[i] += payload.nbytes
    for s in range(n - 1):  # all-gather: pass the finished chunks round the ring
        steps += 1
        msgs = [(i, (i + 1 - s) % n, data[i][(i + 1 - s) % n].copy()) for i in range(n)]
        for i, j, payload in msgs:
            data[(i + 1) % n][j] = payload
            sent[i] += payload.nbytes
    return data, sent, steps


@app.function
def step_time_ms(compute_ms, comm_ms, overlap, n):
    """Data-parallel step with a fixed batch per device: T_c + T_comm - T_overlap (vol2 ch 6).

    overlap is the share of the AllReduce that runs during the backward pass.
    """
    if n <= 1:
        return compute_ms
    return compute_ms + (1.0 - overlap) * comm_ms


@app.function
def measured_allreduce():
    """NCCL AllReduce and data-parallel steps on the GPUs of one node.

    Source: integrations/mlsysbook/results/allreduce.json, job 26317654 (measure_allreduce.py).
    sweep_ring, sweep_default: (bytes, ms) with NCCL_ALGO=Ring and with the default choice of NCCL.
    fit_*: alpha and B of the ring model, fitted to the messages of 1 MiB and more.
    ddp: (GPUs, step ms with the AllReduce after backward, step ms with DistributedDataParallel), the same batch
    on each GPU (weak scaling); grad_bytes: bytes of the gradient of the MLP.
    """
    return {'gpu': 'NVIDIA H100 NVL',
            'job': '26317654',
            'world': 2,
            'sweep_ring': [(1024, 0.0202),
                           (4096, 0.0201),
                           (16384, 0.0193),
                           (65536, 0.0196),
                           (262144, 0.0332),
                           (1048576, 0.0615),
                           (4194304, 0.1691),
                           (16777216, 0.5952),
                           (67108864, 2.3408),
                           (268435456, 9.2689),
                           (1073741824, 36.9742)],
            'fit_ring': {'alpha_us': 12.93, 'bandwidth_gb_s': 29.1},
            'sweep_default': [(1024, 0.021),
                              (4096, 0.02),
                              (16384, 0.0208),
                              (65536, 0.0211),
                              (262144, 0.0334),
                              (1048576, 0.0614),
                              (4194304, 0.1685),
                              (16777216, 0.5968),
                              (67108864, 2.3454),
                              (268435456, 9.3091),
                              (1073741824, 36.9806)],
            'fit_default': {'alpha_us': 16.54, 'bandwidth_gb_s': 29.1},
            'ddp': [(1, 16.85, 16.83), (2, 54.29, 45.58)],
            'grad_bytes': 1074003968}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why must data-parallel workers average their gradients?",
         "The mean of equal group means is the mean of the whole batch, so the average is the full-batch gradient."),
        ("Write the time of a ring AllReduce.",
         "2 (N-1) alpha + 2 (N-1)/N * S / B: 2 (N-1) steps, each sends a chunk of S/N bytes."),
        ("Why does the ring bandwidth term barely grow with N?",
         "2 (N-1)/N tends to 2: each device sends and receives about 2 S bytes, whatever N is."),
        ("When does a tree beat a ring?",
         "For small messages: its startup term grows with log2 N, the ring's with N."),
        ("Write the step time of data parallelism with a fixed batch per GPU.",
         "T(N) = $T_{\\mathrm{compute}}$ + $T_{\\mathrm{comm}}$(N) - $T_{\\mathrm{overlap}}$; efficiency T(1) / T(N)."),
        ("How does DistributedDataParallel raise the efficiency?",
         "It starts the AllReduce of finished gradient buckets during the backward pass, so part of $T_{\\mathrm{comm}}$ hides."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Mean of equal group means",
         "The mean of N group means, each over the same number of values, equals the mean of all the values."),
        ("T2", "Message: startup plus transfer",
         "In the alpha-beta model one message of S bytes costs a startup alpha plus S/B for bandwidth B."),
        ("T3", "Ring links work at once",
         "In a ring every device sends only to its next neighbor, and all N links carry data at the same time."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("A", "Gradients must be averaged", ["T1"]),
        ("R", "Ring: 2(N-1) steps of S/N", ["T2", "T3"]),
        ("C", "Ring against tree crossover", ["R", "T2"]),
        ("E", "Step time and scaling efficiency", ["A", "R"]),
        ("G", "When more GPUs pay off", ["C", "E"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two GPUs hold equal halves of a batch. Their mean gradients are 2 and 4. What is the full mean?",
         "3", ["6", "2", "4"],
         "Equal halves: the full mean is the mean of the two means (T1). The answer 6 adds the means instead. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        ("footing", "alpha = 5 us and B = 100 GB/s. How long does one message of 1 MB take?",
         "15 us", ["10 us", "5 us", "105 us"],
         "5 us + 1 MB / 100 GB/s = 5 + 10 us (T2). The answer 10 us forgets the startup. "
         "If this was new, read [Iron Law and roofline](01_iron_law_roofline.py), section 1."),
        (1, "Ring AllReduce of 1 GB on 4 GPUs at 100 GB/s per link, startup ignored. How long does it take?",
         "15 ms", ["10 ms", "40 ms", "7.5 ms"],
         "2 x 3/4 x 1 GB / 100 GB/s = 15 ms. The answer 40 ms sends the whole gradient once per neighbor step; "
         "7.5 ms counts only the reduce-scatter half."),
        (1, "From 4 to 64 GPUs, large messages: what happens to the bandwidth term?",
         "It grows by 31 %", ["It grows 16 times", "It stays the same", "It halves"],
         "2 (N-1)/N goes from 1.5 to 1.97: 31 % more. Each device still sends about 2 S bytes. "
         "The answer 16 times assumes that every device sends to every other one."),
        (2, "Small messages on many GPUs: which algorithm finishes first?", "The tree", ["The ring", "Both tie",
                                                                                     "Neither one"],
         "Small messages are startup bound: the tree pays 2 log2 N startups, the ring 2 (N-1)."),
        (2, "N = 64, alpha = 5 us, B = 25 GB/s. Where is the crossover by the book's form N alpha B / log2 N?",
         "1.3 MB", ["8 MB", "0.2 MB", "13 MB"],
         "64 x 5e-6 s x 25e9 B/s / 6 = 1.33 MB. The answer 8 MB forgets to divide by log2 N."),
        (3, "Compute 60 ms, AllReduce 15 ms, no overlap, the same batch per GPU. What is the scaling efficiency?",
         "80 %", ["75 %", "100 %", "60 %"],
         "T(1) / T(N) = 60 / (60 + 15) = 0.8. The answer 75 % divides 15 by 60 and subtracts that."),
        (3, "The same step, but the AllReduce hides fully behind the backward pass. What is the efficiency?",
         "100 %", ["80 %", "75 %", "125 %"],
         "T(N) = 60 + 15 - 15 = 60 ms, so T(1) / T(N) = 1. In this model the efficiency cannot exceed 100 %."),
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
def test_simulated_ring_sums_and_counts_bytes():
    rng = np.random.default_rng(0)
    for n in (2, 3, 4, 8):
        chunks = [[rng.normal(size=16) for _ in range(n)] for _ in range(n)]
        total = [sum(chunks[i][j] for i in range(n)) for j in range(n)]
        out, sent, steps = ring_allreduce_simulated(chunks)
        assert steps == 2 * (n - 1)
        for dev in out:
            assert all(np.allclose(dev[j], total[j]) for j in range(n))
        size = n * 16 * 8  # bytes of one full vector
        assert np.allclose(sent, 2 * (n - 1) / n * size)


@app.function
def test_group_means_give_the_full_mean():
    rng = np.random.default_rng(1)
    x = rng.normal(size=4096)
    for n in (2, 4, 8, 16):
        assert abs(np.mean([g.mean() for g in np.split(x, n)]) - x.mean()) < 1e-12


@app.function
def test_crossover_matches_a_search():
    for n, a, b in [(64, 5.0, 25.0), (16, 2.0, 100.0), (256, 8.0, 50.0)]:
        sizes = np.geomspace(1e-4, 1e4, 200_001)
        diff = np.array([ring_time_ms(n, s, a, b) for s in sizes]) - np.array([tree_time_ms(n, s, a, b) for s in sizes])
        found = sizes[np.argmax(diff < 0)]
        assert abs(found / crossover_mb(n, a, b) - 1) < 1e-3


@app.function
def test_efficiency_limits():
    assert step_time_ms(60.0, 15.0, 0.0, 1) == 60.0
    assert step_time_ms(60.0, 15.0, 1.0, 8) == 60.0
    assert abs(60.0 / step_time_ms(60.0, 15.0, 0.0, 4) - 0.8) < 1e-12


@app.function
def test_measured_ring_follows_its_fit():
    # Measured data: the ring times of messages from 256 MiB on lie within 15 % of the fitted alpha-beta model,
    # and the time grows with the message size from 1 MiB on.
    m = measured_allreduce()
    n, f = m["world"], m["fit_ring"]
    big = [(nbytes, ms) for nbytes, ms in m["sweep_ring"] if nbytes >= 1 << 20]
    assert all(t1 < t2 for (_, t1), (_, t2) in zip(big, big[1:]))
    for nbytes, ms in big:
        if nbytes >= 1 << 28:
            model = ring_time_ms(n, nbytes / 1e6, f["alpha_us"], f["bandwidth_gb_s"])
            assert abs(ms / model - 1) < 0.15


@app.function
def test_quiz_answers():
    assert np.mean([2.0, 4.0]) == 3.0
    assert abs(5.0 + 1e6 / 100e9 * 1e6 - 15.0) < 1e-9
    assert abs(ring_time_ms(4, 1000.0, 0.0, 100.0) - 15.0) < 1e-12
    assert abs((2 * 63 / 64) / (2 * 3 / 4) - 1.3125) < 1e-12
    assert tree_time_ms(64, 0.001, 5.0, 25.0) < ring_time_ms(64, 0.001, 5.0, 25.0)
    assert abs(64 * 5e-6 * 25e9 / 6 / 1e6 - 1.333) < 1e-3
    assert abs(60.0 / step_time_ms(60.0, 15.0, 0.0, 4) - 0.8) < 1e-12 and step_time_ms(60.0, 15.0, 1.0, 4) == 60.0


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
    _m = measured_allreduce()
    mo.md(rf"""
    # Data parallelism and the ring AllReduce

    In data-parallel training, several GPUs agree on one update after every step.
    Each GPU computes a gradient on its share of the batch; then all of them exchange and average.
    This notebook prices that exchange and checks the price on {_m["world"]} GPUs ({_m["gpu"]}).

    | Where this idea lives in the repository | File |
    |---|---|
    | Measurements behind this notebook (NCCL sweep, DDP steps) | [`integrations/mlsysbook/`](../../integrations/mlsysbook/README.md) |
    | Multi-GPU serving on four H200 | [`integrations/serving_reliability/`](../../integrations/serving_reliability/README.md) |
    | Memory of one training step | [Training memory](02_training_memory.py) |

    Source of the formulas: *Machine Learning Systems* (V. Janapa Reddi), volume 2, chapter 5
    "AllReduce Algorithms and Topologies" and chapter 6 "Why Distribution Is Necessary". This notebook copies no book text.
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
    ## 1. The ring AllReduce

    Each of $N$ GPUs holds a gradient of $S$ bytes. All of them need the average (T1). How should they exchange it?
    Sending everything to one GPU overloads its link. A ring splits the gradient into $N$ chunks.
    In each step every GPU passes one chunk of $S/N$ bytes to its neighbor, all links at once (T3).
    $N-1$ steps sum the chunks; $N-1$ more pass the sums round. Each step costs $\alpha + (S/N)/B$ (T2).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    ring = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"T &= 2(\note{nn}{\tangle{N}} - 1)\,\note{aa}{\tangle{alpha}} \\"
                r"&\quad + 2\,\frac{\tangle{N} - 1}{\tangle{N}} \cdot \frac{\note{ss}{\tangle{S}}}{\note{bb}{\tangle{B}}}"
                r"\end{aligned}"
            ),
            parameters={
                "N": {"value": 4.0, "min_value": 2, "max_value": 256, "step": 1, "digits": 0, "color": MODEL},
                "alpha": {"value": 10.0, "min_value": 0.5, "max_value": 100, "step": 0.5, "digits": 1, "color": MODEL},
                "S": {"value": 1074.0, "min_value": 0.001, "max_value": 10000, "step": 1, "digits": 3, "color": DATA},
                "B": {"value": 100.0, "min_value": 1, "max_value": 900, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"nn": "GPUs", "aa": "startup in microseconds", "ss": "MB of gradient", "bb": "GB/s per link"},
            theme="light",
        )
    )
    return (ring,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ring):
    _v, _v0 = ring.values, ring.committed_values
    _m = measured_allreduce()
    t_ring = ring_time_ms(_v["N"], _v["S"], _v["alpha"], _v["B"])
    _xs = np.geomspace(1e-3, 1e4, 120)
    _line = [{"s": float(x), "t": ring_time_ms(_v["N"], x, _v["alpha"], _v["B"])} for x in _xs]
    _old = [{"s": float(x), "t": ring_time_ms(_v0["N"], x, _v0["alpha"], _v0["B"])} for x in _xs]
    _pts = [{"s": b / 1e6, "t": ms, "set": "measured, NCCL_ALGO=Ring"} for b, ms in _m["sweep_ring"]]
    _pts += [{"s": b / 1e6, "t": ms, "set": "measured, NCCL default"} for b, ms in _m["sweep_default"]]
    ring_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", tickFormat: "~g", label: "message size S (MB)", grid: true },
            y: { type: "log", tickFormat: "~g", label: "time (ms)", grid: true },
            color: { legend: true, domain: ["measured, NCCL_ALGO=Ring", "measured, NCCL default"],
                     range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.line(old, { x: "s", y: "t", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(line, { x: "s", y: "t", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(pts, { x: "s", y: "t", fill: "set", r: 4 }),
                Plot.dot([{ s: snow, t: tnow }], { x: "s", y: "t", stroke: "#6f5cbd", strokeWidth: 3, r: 7 }),
            ],
        })
        """,
        variables={"line": _line, "old": _old, "pts": _pts, "snow": _v["S"], "tnow": t_ring},
        width=620,
        height=320,
    )
    _f = _m["fit_ring"]
    mo.vstack(
        [
            ring,
            ring_plot,
            mo.md(
                rf"""
                $T = {t_ring:.3f}$ ms for ${_v["S"]:.3f}$ MB on ${_v["N"]:.0f}$ GPUs (purple ring).
                The fit to the measured ring gives $\alpha = {_f["alpha_us"]:.1f}$ us and $B = {_f["bandwidth_gb_s"]:.0f}$ GB/s
                on {_m["world"]} GPUs. Put these values into the formula to lay the blue line on the teal points.
                """
            ),
        ],
        gap=0.6,
    )
    return (t_ring,)


@app.cell(hide_code=True)
def _(mo, ring, t_ring):
    _v = ring.values
    _lat = 2 * (_v["N"] - 1) * _v["alpha"] / 1000.0
    _bus = 2 * (_v["N"] - 1) / _v["N"] * _v["S"] / t_ring if t_ring > 0 else 0.0
    mo.md(rf"""
    **Analogy.** People at a round table pass bowls to the right, all at the same moment.
    Each bowl gets a spoon from everyone, then goes round again so that everyone has a full set.

    **Do.** Predict first, then drag to check:

    1. Raise $N$ from 4 to 64 at $S$ = 1000 MB. How much does $T$ grow?
    2. Shrink $S$ to 0.01 MB. Which term dominates now?
    3. Fit the line to the measured points with $\alpha$ and $B$.

    **Observe.** The startup part is ${_lat:.3f}$ ms of ${t_ring:.3f}$ ms.
    The bus bandwidth $2(N-1)/N \cdot S / T$ is ${_bus:.1f}$ GB/s: it reaches $B$ only for large messages.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ring = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_ring])
    return (check_ring,)


@app.cell(hide_code=True)
def _(check_ring, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_ring.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Ring or tree: the crossover

    Section 1 shows a startup term that grows with $N$. Is there a cheaper order for small messages?
    A tree combines pairs, then pairs of pairs: only $\log_2 N$ rounds each way (T2).
    The book's simple tree sends the full message in every round: $T = 2\log_2 N\,\alpha + 2\log_2 N\,S/B$.
    The ring wins for large $S$, the tree for small $S$. The two lines cross at one size $S^*$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    tree = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"S^* \approx \frac{\note{nn}{\tangle{N}} \cdot \note{aa}{\tangle{alpha}} \cdot \note{bb}{\tangle{B}}}"
                r"{\log_2 \tangle{N}}"
            ),
            parameters={
                "N": {"value": 64.0, "min_value": 4, "max_value": 1024, "step": 1, "digits": 0, "color": MODEL},
                "alpha": {"value": 5.0, "min_value": 0.5, "max_value": 100, "step": 0.5, "digits": 1, "color": MODEL},
                "B": {"value": 25.0, "min_value": 1, "max_value": 900, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"nn": "GPUs", "aa": "startup in microseconds", "bb": "GB/s per link"},
            theme="light",
        )
    )
    return (tree,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tree):
    _v = tree.values
    s_star = crossover_mb(_v["N"], _v["alpha"], _v["B"])
    approx = _v["N"] * _v["alpha"] * 1e-6 * _v["B"] * 1e9 / math.log2(_v["N"]) / 1e6
    _xs = np.geomspace(1e-3, 1e4, 120)
    _rows = [{"s": float(x), "t": ring_time_ms(_v["N"], x, _v["alpha"], _v["B"]), "alg": "ring"} for x in _xs]
    _rows += [{"s": float(x), "t": tree_time_ms(_v["N"], x, _v["alpha"], _v["B"]), "alg": "tree"} for x in _xs]
    tree_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", tickFormat: "~g", label: "message size S (MB)", grid: true },
            y: { type: "log", tickFormat: "~g", label: "time (ms)", grid: true },
            color: { legend: true, domain: ["ring", "tree"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.line(rows, { x: "s", y: "t", stroke: "alg", strokeWidth: 2.5 }),
                Plot.ruleX([star], { stroke: "#6f5cbd", strokeDasharray: "4,3" }),
            ],
        })
        """,
        variables={"rows": _rows, "star": s_star},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            tree,
            tree_plot,
            mo.md(
                rf"""
                The two models cross at $S^* = {s_star:.3f}$ MB (dashed); the large-$N$ form gives ${approx:.3f}$ MB.
                Below $S^*$ the tree is faster, above it the ring.
                """
            ),
        ],
        gap=0.6,
    )
    return approx, s_star


@app.cell(hide_code=True)
def _(approx, mo, s_star, tree):
    _v = tree.values
    mo.md(rf"""
    **Analogy.** A rumor spreads faster by phone trees than by passing a note round a circle.
    A thick report spreads better round the circle: each person copies only one page at a time.

    **Do.** Predict first, then drag to check:

    1. Double $\alpha$. Where does $S^*$ move?
    2. Raise $N$ from 64 to 1024. Does the crossover grow or shrink?
    3. Set $N = 4$. How close are the exact and the approximate forms?

    **Observe.** For ${_v["N"]:.0f}$ GPUs the approximation is off by ${100 * abs(approx / s_star - 1):.0f}$ %.
    NCCL selects its algorithm from message size, GPU count and topology (vol2 ch 5).
    So its default points can differ from the forced ring.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_tree = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_tree])
    return (check_tree,)


@app.cell(hide_code=True)
def _(check_tree, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_tree.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Step time and scaling efficiency

    The AllReduce is only one part of a training step. When is the extra GPU worth it?
    With the same batch on each GPU, the compute time $T_c$ stays fixed, and the AllReduce adds $T_{comm}(N)$.
    DistributedDataParallel starts it during the backward pass, so a share $\phi$ of it hides (vol2 ch 5, ch 6).
    The scaling efficiency compares one GPU with $N$: $E = T(1)/T(N)$, with $T(N) = T_c + (1-\phi)\,T_{comm}$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    eff = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"E = \frac{\note{tc}{\tangle{Tc}}}{\tangle{Tc} + (1 - \note{ph}{\tangle{phi}}) \cdot "
                r"\note{tm}{\tangle{Tm}}}"
            ),
            parameters={
                "Tc": {"value": 60.0, "min_value": 1, "max_value": 1000, "step": 1, "digits": 0, "color": DATA},
                "phi": {"value": 0.5, "min_value": 0, "max_value": 1, "step": 0.05, "digits": 2, "color": WEIGHT},
                "Tm": {"value": 15.0, "min_value": 0, "max_value": 500, "step": 0.5, "digits": 1, "color": DATA},
            },
            notes={"tc": "compute ms per step", "ph": "share hidden in backward", "tm": "AllReduce ms"},
            theme="light",
        )
    )
    return (eff,)


@app.cell(hide_code=True)
def _(ObservablePlot, eff, mo):
    _v, _v0 = eff.values, eff.committed_values
    _m = measured_allreduce()
    e_now = _v["Tc"] / step_time_ms(_v["Tc"], _v["Tm"], _v["phi"], 2)
    _f = _m["fit_ring"]
    _gb = _m["grad_bytes"] / 1e6
    _ns = [1, 2, 4, 8, 16, 32, 64]
    _curve = [{"n": n, "e": _v["Tc"] / step_time_ms(_v["Tc"], ring_time_ms(n, _gb, _f["alpha_us"], _f["bandwidth_gb_s"]),
                                                     _v["phi"], n)} for n in _ns]
    _old = [{"n": n, "e": _v0["Tc"] / step_time_ms(_v0["Tc"], ring_time_ms(n, _gb, _f["alpha_us"], _f["bandwidth_gb_s"]),
                                                    _v0["phi"], n)} for n in _ns]
    _t1 = _m["ddp"][0]
    _pts = [{"n": w, "e": _t1[2] / ov, "set": "measured DDP (overlap)"} for w, _, ov in _m["ddp"]]
    _pts += [{"n": w, "e": _t1[1] / no, "set": "measured, AllReduce after backward"} for w, no, _ in _m["ddp"]]
    eff_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", tickFormat: "~g", label: "GPUs N", grid: true },
            y: { label: "scaling efficiency", grid: true, domain: [0, 1.05] },
            color: { legend: true, domain: ["measured DDP (overlap)", "measured, AllReduce after backward"],
                     range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.line(old, { x: "n", y: "e", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "n", y: "e", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(pts, { x: "n", y: "e", fill: "set", r: 6 }),
            ],
        })
        """,
        variables={"curve": _curve, "old": _old, "pts": _pts},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            eff,
            eff_plot,
            mo.md(
                rf"""
                With these numbers $E = {e_now:.3f}$. Blue: $E$ for $N$ GPUs at your $T_c$ and $\phi$.
                There $T_{{comm}}$ follows the fitted ring for the measured gradient of ${_gb:.0f}$ MB.
                Dots: steps measured with {_m["world"]} GPUs or fewer, one batch per GPU.
                """
            ),
        ],
        gap=0.6,
    )
    return (e_now,)


@app.cell(hide_code=True)
def _(e_now, eff, mo):
    _v = eff.values
    _m = measured_allreduce()
    _w, _no, _ov = _m["ddp"][-1]
    _t1 = _m["ddp"][0][2]
    mo.md(rf"""
    **Analogy.** Four cooks make four pots of soup at once, then taste each other's pots to agree on the salt.
    If they taste while the soup still boils, the tasting costs no extra time.

    **Do.** Predict first, then drag to check:

    1. Set $\phi = 0$, then $\phi = 1$. How far does $E$ move?
    2. Make $T_c$ ten times smaller. Which term dominates?
    3. Set $T_c$ to the measured single-GPU step, ${_t1:.0f}$ ms. Does the blue line meet the dots?

    **Observe.** Now $E = {e_now:.3f}$. On {_w} GPUs the measured step takes ${_no:.1f}$ ms with the AllReduce after
    backward and ${_ov:.1f}$ ms with DDP. One GPU needs ${_t1:.1f}$ ms for the same step.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_eff = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_eff])
    return (check_eff,)


@app.cell(hide_code=True)
def _(check_eff, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_eff.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the ring time": mo.md(r"""
            Why $2(N-1)$ steps? Reduce-scatter: in step $k$ device $i$ sends its partial sum of one chunk to $i+1$.
            After $N-1$ steps each chunk holds all $N$ contributions on one device. All-gather passes the finished
            chunks round in $N-1$ more steps. Each step sends $S/N$ bytes on every link at once (T3), at $\alpha + S/(NB)$ (T2).
            So $T = 2(N-1)\,\alpha + 2\,\frac{N-1}{N}\,\frac{S}{B}$.
            The test `test_simulated_ring_sums_and_counts_bytes` runs the schedule with arrays and counts the bytes.
            """),
            "Derivation: the crossover": mo.md(r"""
            Why a single crossover? Both times are straight lines in $S$: ring $a_r + b_r S$, tree $a_t + b_t S$, with
            $a_r > a_t$ and $b_r < b_t$ for $N > 2$. They meet once, at $S^* = (a_r - a_t)/(b_t - b_r)
            = \alpha B\,(N - 1 - \log_2 N) / (\log_2 N - (N-1)/N)$. For large $N$ this tends to $N\alpha B / \log_2 N$.
            The test `test_crossover_matches_a_search` finds the crossing on a fine grid.
            """),
            "Derivation: the efficiency": mo.md(r"""
            Why can $E$ reach 1? With a fixed batch per GPU the arithmetic per GPU does not change.
            Only the exchange is new: $T(N) = T_c + T_{comm} - T_{overlap}$. If the exchange hides fully, $T(N) = T_c = T(1)$.
            Hiding needs gradient buckets that finish early in the backward pass, which DistributedDataParallel sends at once.
            The test `test_efficiency_limits` checks both ends.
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

            **Teach back.** A small policy (10 MB of gradient) trains in 2 ms per step on one GPU. A colleague moves it
            to 64 GPUs with $\alpha$ = 10 us and B = 50 GB/s. Will it scale? What would you change? Answer aloud first.
            """),
            mo.accordion({"Answer": mo.md(
                rf"Ring time ${ring_time_ms(64, 10.0, 10.0, 50.0):.2f}$ ms, of which "
                rf"${2 * 63 * 10.0 / 1000:.2f}$ ms is startup. With no overlap "
                rf"$E = {2.0 / step_time_ms(2.0, ring_time_ms(64, 10.0, 10.0, 50.0), 0.0, 64):.2f}$. "
                r"Use fewer GPUs, larger batches per GPU, a tree for small messages, or overlap with backward."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 3.
            Then read chapter 5 of volume 2, section "AllReduce Algorithms and Topologies", in the book's source.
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
