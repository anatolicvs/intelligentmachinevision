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
def budget(rate_hz, sense_ms, infer_ms, act_ms):
    """Period, used time and slack of one control cycle in ms. The stages run one after the other."""
    period = 1000.0 / rate_hz
    used = sense_ms + infer_ms + act_ms
    return {"period_ms": period, "used_ms": used, "slack_ms": period - used,
            "max_rate_hz": 1000.0 / used if used > 0 else math.inf}


@app.function
def floor_ms(params_m, bytes_per_weight, bw_gbs, tflops):
    """Lower bound of one batch-1 forward pass in ms: every weight is read once and used for 2 FLOP.

    max(P e / B, 2 P / R): the decode floor of vol1 ch 13 ("The decode floor") with the overlap of vol1 ch 1.
    """
    mem = params_m * 1e6 * bytes_per_weight / (bw_gbs * 1e9) * 1e3
    cmp = 2.0 * params_m * 1e6 / (tflops * 1e12) * 1e3
    return max(mem, cmp)


@app.function
def average_power(duty, p_active, p_idle):
    """Mean power of a device that is active a share `duty` of the time (vol1 ch 12, "Battery and thermal
    benchmarking"): d P_active + (1 - d) P_idle."""
    return duty * p_active + (1.0 - duty) * p_idle


@app.function
def battery_hours(capacity_wh, duty, p_active, p_idle):
    """Hours of battery at the average power."""
    return capacity_wh / average_power(duty, p_active, p_idle)


@app.function
def policy_layers():
    """The policy MLP of the CPU measurement: (inputs, outputs) of each linear layer."""
    return [(64, 256), (256, 256), (256, 16)]


@app.function
def measured_cpu_latency():
    """One forward pass of the policy MLP 64 -> 256 -> 256 -> 16 on one CPU thread, in microseconds.

    Source: integrations/mlsysbook/results/tinytorch_checks.json, job 26318199 (tinytorch_checks.py).
    rows: (implementation, batch, p50, p99) over 5000 calls.
    """
    return {'job': '26318199',
            'cpu': 'x86_64',
            'rows': [('numpy', 1, 18.0, 24.6),
                     ('tinytorch', 1, 899.3, 1174.1),
                     ('pytorch', 1, 69.1, 80.1),
                     ('numpy', 32, 111.2, 122.7),
                     ('tinytorch', 32, 21700.3, 22021.8),
                     ('pytorch', 32, 139.7, 152.8)]}


@app.function
def measured_gpu_policy():
    """One call of a policy MLP (64 -> 1024 -> 1024 -> 1024 -> 16) on one GPU at batch 1, host to host, in ms.

    Source: integrations/mlsysbook/results/serving.json, job 26317654 (measure_gpu.py serving).
    """
    return {'gpu': 'NVIDIA H100 NVL', 'job': '26317654', 'batch1_ms': 0.121, 'batch1_p99_ms': 0.3696}


@app.function
def datasheet_devices():
    """Datasheet values in MLSys·im 0.3.3 (Apache-2.0): peak TFLOP/s, memory GB/s and GiB, power in W.

    Source: integrations/mlsysbook/results/datasheets_mlsysim.json. These are datasheet values, not measurements.
    """
    return {'A100': {'name': 'NVIDIA A100',
                     'tflops': 312.0,
                     'bandwidth_gb_s': 2039.0,
                     'memory_gib': 80.0,
                     'tdp_w': 400.0,
                     'tdp_min_w': None},
            'JetsonAGXOrin': {'name': 'NVIDIA Jetson AGX Orin',
                              'tflops': 43.0,
                              'bandwidth_gb_s': 204.0,
                              'memory_gib': 64.0,
                              'tdp_w': 60.0,
                              'tdp_min_w': 15.0},
            'JetsonOrinNX': {'name': 'NVIDIA Jetson Orin NX',
                             'tflops': 25.0,
                             'bandwidth_gb_s': 102.0,
                             'memory_gib': 16.0,
                             'tdp_w': 25.0,
                             'tdp_min_w': 10.0},
            'JetsonOrinNano': {'name': 'NVIDIA Jetson Orin Nano',
                               'tflops': 10.0,
                               'bandwidth_gb_s': 68.0,
                               'memory_gib': 8.0,
                               'tdp_w': 15.0,
                               'tdp_min_w': 7.0},
            'STM32F4': {'name': 'STM32F407 (Cortex-M4F)',
                        'tflops': 0.000168,
                        'bandwidth_gb_s': 0.672,
                        'memory_gib': 0.00018310546875,
                        'tdp_w': None,
                        'tdp_min_w': None}}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What must fit into one period of a control loop?",
         "Sensing, inference and actuation of one cycle: their worst-case sum must stay below 1/f."),
        ("Which latency do you budget for, the median or the tail?",
         "The tail (p99 or the worst case): one late cycle is a late command to the motors."),
        ("Write the bandwidth floor of a batch-1 forward pass.",
         "P e / B: every weight crosses the memory bus once. Compute needs 2 P / R. "
         "The larger of the two is the floor."),
        ("How does INT4 change the floor against FP16?",
         "It divides P e by 4, so the floor falls to a quarter, if the kernels read packed INT4 weights."),
        ("Write the average power of a duty-cycled device.",
         "d $P_{\\mathrm{active}}$ + (1 - d) $P_{\\mathrm{idle}}$. Battery hours = capacity / average power."),
        ("Why can a microcontroller fail before latency matters?",
         "The STM32F407 of this notebook has 192 KiB of RAM: the weights P e must fit before any timing counts."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Period is one over rate", "A loop that runs f cycles each second has a period of 1/f seconds."),
        ("T2", "Energy is power times time", "At a constant power P, a task of duration t uses the energy P t."),
        ("T3", "Weights take P times e", "A model of P parameters stored with e bytes each takes P e bytes."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("B", "Stages must fit one period", ["T1"]),
        ("F", "Bandwidth sets a latency floor", ["T3"]),
        ("M", "Weights must fit the memory", ["T3"]),
        ("E", "Duty cycle sets mean power", ["T2"]),
        ("G", "Choose device and precision", ["B", "F", "M", "E"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A control loop runs at 50 Hz. How long is one period?", "20 ms", ["50 ms", "2 ms", "0.02 ms"],
         "1/f = 1/50 s = 20 ms (T1). The answer 0.02 ms mixes up seconds and milliseconds. "
         "If this was new, read [PID control](../robotics/14_pid_control.py), section 3, on sampled loops."),
        ("footing", "A model has 10 million parameters stored in FP16. How many bytes do its weights take?",
         "20 MB", ["10 MB", "40 MB", "160 MB"],
         "10 million x 2 bytes = 20 MB (T3). The answer 40 MB uses FP32, 160 MB counts bits. "
         "If this was new, read [Training memory](02_training_memory.py), section 1."),
        (1, "A 100 Hz loop spends 3 ms sensing and 2 ms acting. How long may inference take at most?",
         "5 ms", ["10 ms", "8 ms", "15 ms"],
         "The period is 10 ms (T1); 10 - 3 - 2 = 5 ms are left. The answer 10 ms forgets the other stages."),
        (1, "Which latency of the inference must fit the budget of a hard real-time loop?",
         "The p99 or worse", ["The median", "The mean", "The fastest call"],
         "A loop misses its deadline in every cycle where the call is slow. The median hides the slow half of the calls."),
        (2, "A 100-million-parameter FP16 policy runs at batch 1 with 204 GB/s. What is its bandwidth floor?",
         "0.98 ms", ["0.49 ms", "1.96 ms", "9.8 ms"],
         "200 MB / 204 GB/s = 0.98 ms (T3). The answer 0.49 ms uses one byte per weight; 1.96 ms uses FP32."),
        (2, "You quantize the policy from FP16 to INT4. What happens to the bandwidth floor?",
         "It falls to a quarter", ["It halves", "It stays the same", "It falls to an eighth"],
         "Bytes per weight go from 2 to 0.5: P e / B falls to a quarter. An eighth would need 2 bits."),
        (3, "A device draws 30 W for 20 % of the time and 5 W otherwise. What is its average power?",
         "10 W", ["30 W", "17.5 W", "6 W"],
         "0.2 x 30 + 0.8 x 5 = 10 W. The answer 17.5 W averages the two powers without the duty cycle (T2)."),
        (3, "A 100 Wh battery feeds that device. How long does it last?", "10 h", ["3.3 h", "20 h", "5.7 h"],
         "100 Wh / 10 W = 10 h. The answer 3.3 h assumes the active power all the time."),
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
def test_budget_adds_the_stages():
    b = budget(100.0, 3.0, 4.0, 2.0)
    assert abs(b["period_ms"] - 10.0) < 1e-12 and abs(b["slack_ms"] - 1.0) < 1e-12
    assert abs(b["max_rate_hz"] - 1000.0 / 9.0) < 1e-9


@app.function
def test_floor_counts_the_weight_bytes():
    # Independent count: the bytes of the weight matrices and biases of the measured policy, in FP32.
    params = sum(np.zeros((a, b)).size + b for a, b in policy_layers())
    assert params == 64 * 256 + 256 + 256 * 256 + 256 + 256 * 16 + 16
    t = floor_ms(params / 1e6, 4, 20.0, 1e9)
    assert abs(t - params * 4 / 20e9 * 1e3) < 1e-12


@app.function
def test_duty_cycle_equals_an_integrated_timeline():
    rng = np.random.default_rng(0)
    on = rng.uniform(0.001, 0.01, 20000)
    off = rng.uniform(0.001, 0.04, 20000)
    duty = on.sum() / (on.sum() + off.sum())
    energy = 30.0 * on.sum() + 5.0 * off.sum()  # integral of power over the timeline
    assert abs(energy / (on.sum() + off.sum()) - average_power(duty, 30.0, 5.0)) < 1e-9


@app.function
def test_measured_tails_lie_above_the_medians():
    # Measured data: each p99 is at least its p50, and the GPU call costs more than the NumPy call at batch 1.
    rows = measured_cpu_latency()["rows"]
    assert all(p99 >= p50 for _, _, p50, p99 in rows)
    numpy_b1 = [p50 for impl, b, p50, _ in rows if impl == "numpy" and b == 1][0]
    assert measured_gpu_policy()["batch1_ms"] * 1000 > numpy_b1


@app.function
def test_quiz_answers():
    assert abs(budget(50, 0, 0, 0)["period_ms"] - 20.0) < 1e-12
    assert 10e6 * 2 / 1e6 == 20.0
    assert abs(budget(100, 3, 0, 2)["slack_ms"] - 5.0) < 1e-12
    assert abs(floor_ms(100.0, 2, 204.0, 1e9) - 0.98) < 0.005
    assert abs(floor_ms(100.0, 0.5, 204.0, 1e9) / floor_ms(100.0, 2, 204.0, 1e9) - 0.25) < 1e-12
    assert abs(average_power(0.2, 30.0, 5.0) - 10.0) < 1e-12
    assert abs(battery_hours(100.0, 0.2, 30.0, 5.0) - 10.0) < 1e-12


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
    mo.md(r"""
    # On the robot: latency budget, bandwidth floor and power

    Take a robot that runs its policy inside a control loop on a small computer with a battery.
    Three limits decide whether a model fits: time per cycle, memory and its bandwidth, and energy.
    This notebook puts measured latencies of a small policy next to datasheet values of embedded devices.

    | Where this idea lives in the repository | File |
    |---|---|
    | Measurements behind this notebook (CPU and GPU latency) | [`integrations/mlsysbook/`](../../integrations/mlsysbook/README.md) |
    | Jetson plan and TensorRT for a vision encoder | [`integrations/policy_api/edge/`](../../integrations/policy_api/edge/README.md) |
    | INT8 engines and their latency | [`integrations/modelopt_inference/`](../../integrations/modelopt_inference/README.md) |

    Source of the formulas: *Machine Learning Systems* (V. Janapa Reddi), volume 1, chapters 1, 12 and 13, and
    volume 2, chapter 11 "Edge Intelligence". Device values come from MLSys·im (Apache-2.0). This notebook copies no book text.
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
    ## 1. One period for every stage

    A loop at rate $f$ has $1/f$ seconds per cycle (T1). In that time the robot senses, infers and acts.
    If the three stages run one after the other, their sum must fit: $t_s + t_i + t_a \le 1/f$.
    A loop misses its deadline in every slow cycle, so the budget must hold for the tail, not the median.
    The lower plot shows measured inference times of two small policy MLPs.
    One ran on a CPU thread, a wider one on a GPU.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\note{ts}{\tangle{ts}} + \note{ti}{\tangle{ti}} + \note{ta}{\tangle{ta}}"
                r" \le \frac{1000}{\note{ff}{\tangle{f}}}"
            ),
            parameters={
                "ts": {"value": 3.0, "min_value": 0, "max_value": 50, "step": 0.1, "digits": 1, "color": DATA},
                "ti": {"value": 1.0, "min_value": 0.01, "max_value": 50, "step": 0.01, "digits": 2, "color": DATA},
                "ta": {"value": 2.0, "min_value": 0, "max_value": 50, "step": 0.1, "digits": 1, "color": DATA},
                "f": {"value": 100.0, "min_value": 1, "max_value": 1000, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"ts": "sense ms", "ti": "infer ms", "ta": "act ms", "ff": "loop rate in Hz"},
            theme="light",
        )
    )
    return (loop,)


@app.cell(hide_code=True)
def _(ObservablePlot, loop, mo):
    _v = loop.values
    cyc = budget(_v["f"], _v["ts"], _v["ti"], _v["ta"])
    _cpu = measured_cpu_latency()
    _gpu = measured_gpu_policy()
    _rows = [{"impl": f"{impl}, batch {b}", "us": p99, "q": "p99"} for impl, b, _, p99 in _cpu["rows"] if b == 1]
    _rows += [{"impl": f"{impl}, batch {b}", "us": p50, "q": "p50"} for impl, b, p50, _ in _cpu["rows"] if b == 1]
    _rows += [{"impl": "GPU call, batch 1", "us": 1000.0 * _gpu["batch1_p99_ms"], "q": "p99"},
              {"impl": "GPU call, batch 1", "us": 1000.0 * _gpu["batch1_ms"], "q": "p50"}]
    _stack = [{"stage": "sense", "x1": 0, "x2": _v["ts"]},
              {"stage": "infer", "x1": _v["ts"], "x2": _v["ts"] + _v["ti"]},
              {"stage": "act", "x1": _v["ts"] + _v["ti"], "x2": cyc["used_ms"]}]
    stack_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 20,
            x: { label: "ms", grid: true, domain: [0, Math.max(period, used) * 1.1] },
            y: { axis: null },
            color: { legend: true, domain: ["sense", "infer", "act"], range: ["#147a68", "#246bce", "#a23b78"] },
            marks: [
                Plot.barX(stack, { x1: "x1", x2: "x2", y: () => "cycle", fill: "stage" }),
                Plot.ruleX([period], { stroke: "#6f5cbd", strokeWidth: 3 }),
            ],
        })
        """,
        variables={"stack": _stack, "period": cyc["period_ms"], "used": cyc["used_ms"]},
        width=620,
        height=110,
    )
    lat_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 140,
            x: { type: "log", tickFormat: "~g", label: "measured inference time (microseconds)", grid: true },
            y: { label: null },
            color: { legend: true, domain: ["p50", "p99"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.dot(rows, { y: "impl", x: "us", fill: "q", r: 6 }),
                Plot.ruleX([budget], { stroke: "#246bce", strokeDasharray: "4,3" }),
            ],
        })
        """,
        variables={"rows": _rows, "budget": 1000.0 * max(cyc["period_ms"] - _v["ts"] - _v["ta"], 1e-3)},
        width=620,
        height=200,
    )
    _state = "fits" if cyc["slack_ms"] >= 0 else "misses the deadline"
    mo.vstack(
        [
            loop,
            stack_plot,
            lat_plot,
            mo.md(
                rf"""
                The cycle uses ${cyc["used_ms"]:.2f}$ of ${cyc["period_ms"]:.2f}$ ms: it {_state}
                (slack ${cyc["slack_ms"]:.2f}$ ms). Lower plot: a policy MLP on one thread of the CPU job
                (job {_cpu["job"]}), and a wider MLP as one GPU call. Dashed: the time left for inference.
                """
            ),
        ],
        gap=0.6,
    )
    return (cyc,)


@app.cell(hide_code=True)
def _(cyc, loop, mo):
    _cpu = {(i, b): (p50, p99) for i, b, p50, p99 in measured_cpu_latency()["rows"]}
    _np, _tt, _pt = _cpu[("numpy", 1)], _cpu[("tinytorch", 1)], _cpu[("pytorch", 1)]
    mo.md(rf"""
    **Analogy.** A train timetable holds only if every stop, including the slowest one, fits its slot.
    One late stop delays the whole line.

    **Do.** Predict first, then drag to check:

    1. Raise $f$ to 500 Hz. Which stage has to shrink first?
    2. Set the inference time to the TinyTorch p99. Does a 100 Hz loop still fit?
    3. Find the highest loop rate that these stages allow.

    **Observe.** The stages allow at most ${cyc["max_rate_hz"]:.0f}$ Hz.
    On one CPU thread the p99 is ${_np[1]:.0f}$ us in NumPy and ${_pt[1]:.0f}$ us in PyTorch.
    TinyTorch needs ${_tt[1]:.0f}$ us: it multiplies matrices with explicit loops, on purpose, to teach.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_loop = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_loop])
    return (check_loop,)


@app.cell(hide_code=True)
def _(check_loop, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_loop.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The bandwidth floor of batch 1

    Section 1 takes the inference time as given. How small can it get on a given device?
    At batch 1, each weight of a linear layer crosses the memory bus once and feeds 2 FLOP.
    The weights take $P\,e$ bytes (T3).
    So one forward pass needs at least $P\,e / B$ for bandwidth $B$ and $2P/R$ for peak $R$; the larger wins.
    The bars use datasheet values of embedded devices. They are bounds, not measurements on those devices.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    flo = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"t \ge \frac{\note{pp}{\tangle{P}} \cdot \note{ee}{\tangle{e}}}{\note{bb}{\tangle{B}}}"
            ),
            parameters={
                "P": {"value": 100.0, "min_value": 0.01, "max_value": 10000, "step": 0.01, "digits": 2, "color": DATA},
                "e": {"value": 2.0, "min_value": 0.5, "max_value": 4, "step": 0.5, "digits": 1, "color": MODEL},
                "B": {"value": 204.0, "min_value": 0.5, "max_value": 5000, "step": 0.5, "digits": 1, "color": MODEL},
            },
            notes={"pp": "million parameters", "ee": "bytes per weight", "bb": "GB/s of memory"},
            theme="light",
        )
    )
    return (flo,)


@app.cell(hide_code=True)
def _(ObservablePlot, flo, mo):
    _v = flo.values
    t_floor = _v["P"] * _v["e"] / _v["B"]  # MB / (GB/s) = ms
    _devs = datasheet_devices()
    _rows = []
    for _k, _d in _devs.items():
        _fits = _v["P"] * 1e6 * _v["e"] <= _d["memory_gib"] * 2**30
        _rows.append({"dev": _d["name"], "ms": floor_ms(_v["P"], _v["e"], _d["bandwidth_gb_s"], _d["tflops"]),
                      "fits": "weights fit" if _fits else "weights do not fit"})
    dev_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 200,
            x: { type: "log", tickFormat: "~g", label: "floor of one batch-1 pass (ms)", grid: true },
            y: { label: null },
            color: { legend: true, domain: ["weights fit", "weights do not fit"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.barX(rows, { y: "dev", x1: 1e-4, x2: "ms", fill: "fits" }),
                Plot.ruleX([10], { stroke: "#6f5cbd", strokeDasharray: "4,3" }),
                Plot.ruleX([now], { stroke: "#147a68", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": t_floor},
        width=620,
        height=240,
    )
    mo.vstack(
        [
            flo,
            dev_plot,
            mo.md(
                rf"""
                Your bandwidth gives $t \ge {t_floor:.3f}$ ms (teal line). Each bar uses your $P$ and $e$ with the
                datasheet bandwidth and peak of one device. Dashed: the 10 ms period of a 100 Hz loop.
                Orange bars: the weights (${_v["P"] * _v["e"]:.1f}$ MB) exceed the device memory.
                """
            ),
        ],
        gap=0.6,
    )
    return (t_floor,)


@app.cell(hide_code=True)
def _(flo, mo, t_floor):
    _v = flo.values
    _a = datasheet_devices()["JetsonAGXOrin"]
    _m = datasheet_devices()["STM32F4"]
    mo.md(rf"""
    **Analogy.** A library reader who must read every page of a book is limited by turning speed, not by thinking.
    At that speed, a thinner book (fewer weight bytes) is the only way to finish sooner.

    **Do.** Predict first, then drag to check:

    1. Set $e$ from 2 to 0.5. By how much does the floor fall?
    2. Raise $P$ to 3000 (a 3B VLA). Which devices stay under 10 ms?
    3. Shrink $P$ until the weights fit the microcontroller.

    **Observe.** Now $t \ge {t_floor:.3f}$ ms. MLSys·im lists ${_a["bandwidth_gb_s"]:.0f}$ GB/s and
    {_a["memory_gib"]:.0f} GiB for the {_a["name"]}. The {_m["name"]} lists ${_m["memory_gib"] * 2**20:.0f}$ KiB of RAM:
    only ${_m["memory_gib"] * 2**30 / _v["e"] / 1e3:.0f}$ thousand weights of ${_v["e"]:.1f}$ bytes fit.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_flo = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_flo])
    return (check_flo,)


@app.cell(hide_code=True)
def _(check_flo, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_flo.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Power, duty cycle and battery

    A fast device can still drain the battery. How long does a robot run? Energy is power times time (T2).
    A device that is active a share $d$ of the time draws $d\,P_{act} + (1-d)\,P_{idle}$ on average.
    The battery lasts its capacity divided by that average. The defaults come from the Jetson AGX Orin datasheet in MLSys·im.
    Idle uses its lowest power mode, active its highest. They are not measured here.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    _a = datasheet_devices()["JetsonAGXOrin"]
    pwr = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\bar P &= \note{dd}{\tangle{d}} \cdot \note{pa}{\tangle{Pa}} + (1 - \tangle{d}) \cdot \note{pi}{\tangle{Pi}} \\"
                r"h &= \note{cc}{\tangle{C}} / \bar P"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 0.2, "min_value": 0, "max_value": 1, "step": 0.01, "digits": 2, "color": WEIGHT},
                "Pa": {"value": float(_a["tdp_w"]), "min_value": 0.1, "max_value": 100, "step": 0.1, "digits": 1,
                       "color": MODEL},
                "Pi": {"value": float(_a["tdp_min_w"]), "min_value": 0.01, "max_value": 50, "step": 0.01, "digits": 2,
                       "color": MODEL},
                "C": {"value": 100.0, "min_value": 1, "max_value": 2000, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"dd": "share of time active", "pa": "active watts", "pi": "idle watts", "cc": "battery Wh"},
            theme="light",
        )
    )
    return (pwr,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pwr):
    _v, _v0 = pwr.values, pwr.committed_values
    p_avg = average_power(_v["d"], _v["Pa"], _v["Pi"])
    hours = battery_hours(_v["C"], _v["d"], _v["Pa"], _v["Pi"])
    _ds = np.linspace(0, 1, 101)
    _line = [{"d": float(x), "h": battery_hours(_v["C"], x, _v["Pa"], _v["Pi"])} for x in _ds]
    _old = [{"d": float(x), "h": battery_hours(_v0["C"], x, _v0["Pa"], _v0["Pi"])} for x in _ds]
    pwr_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "share of time active d", grid: true },
            y: { label: "battery hours", grid: true },
            marks: [
                Plot.line(old, { x: "d", y: "h", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(line, { x: "d", y: "h", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot([{ d: dnow, h: hnow }], { x: "d", y: "h", stroke: "#a23b78", strokeWidth: 3, r: 7 }),
            ],
        })
        """,
        variables={"line": _line, "old": _old, "dnow": _v["d"], "hnow": hours},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            pwr,
            pwr_plot,
            mo.md(
                rf"""
                Mean power ${p_avg:.2f}$ W, so the battery lasts ${hours:.2f}$ h.
                Always active it would last ${_v["C"] / _v["Pa"]:.2f}$ h; always idle ${_v["C"] / _v["Pi"]:.2f}$ h.
                """
            ),
        ],
        gap=0.6,
    )
    return hours, p_avg


@app.cell(hide_code=True)
def _(hours, mo, p_avg, pwr):
    _v = pwr.values
    _e = _v["Pa"] * 1.0  # joules for 1 s of activity
    mo.md(rf"""
    **Analogy.** A car parked with the engine idling still burns fuel. How long it idles matters as much as how
    fast it drives.

    **Do.** Predict first, then drag to check:

    1. Halve $d$. Do the hours double?
    2. Set the idle power to 0. What limits the hours now?
    3. A 10 Hz policy needs 20 ms per call. Which $d$ is that?

    **Observe.** At $d = {_v["d"]:.2f}$ the mean is ${p_avg:.1f}$ W and the battery lasts ${hours:.1f}$ h.
    Each second of activity costs ${_e:.0f}$ J, so a shorter inference saves energy as well as time.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pwr = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_pwr])
    return (check_pwr,)


@app.cell(hide_code=True)
def _(check_pwr, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_pwr.value)})
    return

@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the bandwidth floor": mo.md(r"""
            Why each weight once? At batch 1, the product $W x$ uses each entry of $W$ for one multiply and one add.
            No other input shares it, so the kernel cannot reuse a weight. The bytes $P\,e$ must cross the bus (T3):
            $t \ge P\,e/B$. With full overlap the arithmetic $2P/R$ hides under it whenever $2/e < R/B$,
            the ridge point of [Iron Law and roofline](01_iron_law_roofline.py).
            The test `test_floor_counts_the_weight_bytes` counts the bytes of the measured policy layer by layer.
            """),
            "Derivation: the average power": mo.md(r"""
            Why a weighted mean? Energy adds over time (T2). Over a period $T$ the device is active for $dT$ and idle
            for $(1-d)T$: $E = P_{act}\,dT + P_{idle}\,(1-d)T$. Divide by $T$ for the mean power.
            The test `test_duty_cycle_equals_an_integrated_timeline` integrates a random timeline of 20,000 on-off pairs.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _a = datasheet_devices()["JetsonOrinNano"]
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A team wants a 3-billion-parameter VLA in FP16 at 20 Hz on a {_a["name"]}.
            MLSys·im lists {_a["bandwidth_gb_s"]:.0f} GB/s and {_a["memory_gib"]:.0f} GiB for its original power mode.
            Does it fit in memory and in time?
            Which change would you test first? Answer aloud first.
            """),
            mo.accordion({"Answer": mo.md(
                rf"Weights: $3000 \times 2$ MB = 6 GB, which leaves little of the {_a['memory_gib']:.0f} GiB. "
                rf"Floor: ${floor_ms(3000, 2, _a['bandwidth_gb_s'], _a['tflops']):.0f}$ ms per pass, above the 50 ms "
                rf"period of 20 Hz. INT4 gives ${floor_ms(3000, 0.5, _a['bandwidth_gb_s'], _a['tflops']):.0f}$ ms. "
                r"Test INT4 weights first, then a smaller model or action chunks."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the first derivation.
            Then read chapter 11 of volume 2, section "Design Constraints", in the book's source.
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
