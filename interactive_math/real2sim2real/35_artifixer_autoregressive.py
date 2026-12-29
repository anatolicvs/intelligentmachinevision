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
def latent_frames(n_raw, scale=4):
    """Latent frames of a clip: the first frame alone, then one latent frame per `scale` raw frames.

    ArtiFixer model_training/data/utils.py lines 495-502: 1 + ceil((n - 1) / 4) for the Wan 2.1 VAE.
    """
    return 1 + math.ceil((int(n_raw) - 1) / scale)


@app.function
def frame_padding(n_raw, block, scale=4):
    """Raw frames to append so that the clip fits the VAE (1 + 4 n frames) and whole chunks of `block` latent frames.

    Same steps as compute_frame_padding in ArtiFixer model_eval/inference.py lines 78-85.
    """
    n = int(n_raw) + (scale - (int(n_raw) - 1) % scale) % scale
    latent = (n - 1) // scale + 1
    padded_latent = math.ceil(latent / block) * block
    return (padded_latent - 1) * scale + 1 - int(n_raw)


@app.function
def chunk_plan(n_raw, block, scale=4):
    """Padding, latent frames and chunks of a clip of n_raw frames."""
    pad = frame_padding(n_raw, block, scale)
    latent = latent_frames(int(n_raw) + pad, scale)
    return {"pad": pad, "raw": int(n_raw) + pad, "latent": latent, "chunks": latent // int(block)}


@app.function
def visible_chunks(k, window, sink):
    """Chunks that chunk k attends to: the closed form of the rolling KV cache.

    The window holds `window` chunks, the current one included; the first `sink` chunks never leave
    (rollout_kv_cache.py lines 114-121). Before chunk k at most window - 1 finished chunks stay cached.
    """
    if k <= window - 1:
        return list(range(k + 1))
    recent = window - 1 - sink
    return list(range(sink)) + list(range(k - recent, k + 1))


@app.function
def simulate_cache(n_chunks, window, sink):
    """Brute force: run the eviction loop of evict_to_window chunk by chunk. Returns the visible chunks of each chunk."""
    cached, seen = [], []
    for k in range(n_chunks):
        while len(cached) > window - 1:
            cached.pop(sink)
        seen.append(cached + [k])
        cached.append(k)
    return seen


@app.function
def drift_variance(k, rho, c, s):
    """Variance of e_k for e_{j+1} = rho (1 - c) e_j + eta_j, eta_j ~ N(0, s^2), e_0 = 0.

    T2 gives V_{j+1} = a^2 V_j + s^2 with a = rho (1 - c); T3 sums the series: s^2 (1 - a^(2k)) / (1 - a^2), or k s^2 if a^2 = 1.
    """
    a2 = (rho * (1.0 - c)) ** 2
    k = np.asarray(k, dtype=float)
    if abs(1.0 - a2) < 1e-12:
        return k * s * s
    return s * s * (1.0 - a2 ** k) / (1.0 - a2)


@app.function
def stationary_variance(rho, c, s):
    """Limit of drift_variance for a^2 < 1: s^2 / (1 - a^2). Infinite for a^2 = 1."""
    a2 = (rho * (1.0 - c)) ** 2
    return math.inf if a2 >= 1.0 else s * s / (1.0 - a2)


@app.function
def simulate_drift(runs, n_chunks, rho, c, s, seed):
    """Seeded Monte Carlo of the drift model: an array (runs, n_chunks + 1) that starts at e_0 = 0."""
    rng = np.random.default_rng(seed)
    e = np.zeros((runs, n_chunks + 1))
    a = rho * (1.0 - c)
    noise = rng.normal(0.0, s, size=(runs, n_chunks))
    for j in range(n_chunks):
        e[:, j + 1] = a * e[:, j] + noise[:, j]
    return e


@app.function
def refine_defaults():
    """Settings of the real2sim2real plugin refine.artifixer, in latent frames, and their upstream source.

    nv-tlabs/ArtiFixer at 753543c2b39090c54517b8ed59f7f7c72fffbd6d, model_eval/inference_args.py lines 124-147
    (frames_per_block 7, local_attn_size 21, sink_size 7) and line 109 (num_inference_steps 4).
    The paper trains on clips of 81 frames (ArtiFixer paper, Sec. 4.1, p. 5).
    """
    return {"block": 7, "window": 21, "sink": 7, "steps": 4, "references": 12, "train_frames": 81}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How many latent frames does the Wan 2.1 VAE make from N raw frames?",
         "1 + ceil((N - 1) / 4): the first frame alone, then one latent frame for each next 4 frames."),
        ("Why does ArtiFixer pad a clip before the rollout?",
         "The VAE needs 1 + 4 n raw frames, and the rollout needs whole chunks of 7 latent frames."),
        ("What does chunk k attend to with window 21, sink 7 and chunks of 7 latent frames?",
         "The first chunk (the sink), the chunk before it and itself: 21 latent frames, the same for every chunk from the third on."),
        ("Why is the cost per chunk constant in a rolling KV cache?",
         "Eviction keeps at most window - 1 finished chunks, so each chunk reads the same number of keys."),
        ("How does the error variance grow without any condition (c = 0, rho = 1)?",
         "Linearly: $V_{k}$ = k $s^{2}$, since independent errors add their variances. The spread grows as sqrt(k) s."),
        ("Where does the error variance settle with a condition of strength c > 0?",
         "At $s^{2}$ / (1 - $a^{2}$) with a = rho (1 - c): a geometric series in $a^{2}$."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "VAE packs four frames",
         "The Wan 2.1 video VAE maps the first frame to one latent frame and each next group of 4 frames to one latent frame."),
        ("T2", "Independent variances add",
         "For independent X and Y and a fixed number a, Var(a X + Y) = $a^{2}$ Var(X) + Var(Y)."),
        ("T3", "Geometric sum closed form",
         "For r different from 1, 1 + r + $r^{2}$ + ... + $r^{n-1}$ = (1 - $r^{n}$) / (1 - r)."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("L", "Latent frames and padding", ["T1"]),
        ("W", "Window and sink fix cost", ["L"]),
        ("D", "Drift grows without condition", ["T2"]),
        ("B", "Condition bounds the drift", ["D", "T3"]),
        ("G", "Long rollouts stay cheap and bounded", ["W", "B"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "X and Y are independent, Var(X) = 4, Var(Y) = 1. What is Var(0.5 X + Y)?",
         "2", ["3", "1.5", "5"],
         "$0.5^{2}$ * 4 + 1 = 2. A factor enters the variance squared; the answer 3 uses 0.5 * 4 + 1. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "What is 1 + 0.5 + 0.25 + 0.125 + ..., summed forever?",
         "2", ["1.875", "No finite value", "1.5"],
         "1 / (1 - 0.5) = 2. Each term halves, so the sum stays finite; 1.875 stops after four terms. "
         "If this was new, read [MDPs and the Bellman equation](../rl/01_mdp_bellman.py), section 2."),
        ("footing", "A causal attention mask: which tokens may query t read?",
         "Tokens 1 to t", ["All tokens", "Only token t", "Tokens t to the end"],
         "The mask hides every later token, so a causal model can run one chunk after the other. "
         "If this was new, read [Attention](../learning/05_attention.py), section 1."),
        (1, "A clip has 81 raw frames. How many latent frames does the VAE make?",
         "21", ["20", "81", "27"],
         "1 + (81 - 1) / 4 = 21 (T1). The answer 20 forgets that the first frame has a latent frame of its own."),
        (1, "Window 21, sink 7, chunks of 7 latent frames. How many latent frames does chunk 10 attend to?",
         "21", ["28", "77", "14"],
         "The sink chunk, one recent chunk and the chunk itself: 3 chunks of 7. The window counts the sink and "
         "the current chunk; 28 adds the sink on top."),
        (2, "No condition (c = 0, rho = 1) and an error of s = 0.1 per chunk. What is the error spread after 100 chunks?",
         "1.0", ["10", "0.1", "0.01"],
         "The variance grows to 100 * $0.1^{2}$ = 1 (T2), so the spread is sqrt(1) = 1.0. Spreads do not add; variances do."),
        (2, "rho = 1 and c = 0.2. Where does the error variance settle, in units of $s^{2}$?",
         "About 2.8", ["It never settles", "About 1.25", "About 5"],
         "a = 0.8, so the variance settles at 1 / (1 - 0.64) = 2.78 (T3 with r = $a^{2}$). The answer 5 uses 1 / (1 - a)."),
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
def test_padding_matches_a_brute_force_search():
    # Brute force: the smallest N' >= N with (N' - 1) divisible by 4 and a latent count divisible by the chunk size.
    # Every N from 1 to 400 and every chunk size from 1 to 10. Deterministic.
    for block in range(1, 11):
        for n in range(1, 401):
            m = n
            while (m - 1) % 4 or (1 + (m - 1) // 4) % block:
                m += 1
            assert frame_padding(n, block) == m - n
            plan = chunk_plan(n, block)
            assert plan["raw"] == m and plan["latent"] % block == 0


@app.function
def test_latent_count_matches_frame_assignment():
    # Brute force: frame 0 goes to latent 0, frames 1..4 to latent 1, frames 5..8 to latent 2, and so on (T1).
    for n in range(1, 300):
        assert latent_frames(n) == len({(i + 3) // 4 for i in range(n)})


@app.function
def test_window_matches_the_eviction_loop():
    # The closed form of visible_chunks against a step-by-step run of the eviction loop, for all windows up to 8
    # chunks and all sinks below the window (the code requires sink < window). Every chunk sees min(k + 1, window)
    # chunks, and the sink chunks stay visible to every later chunk.
    for window in range(1, 9):
        for sink in range(window):
            runs = simulate_cache(30, window, sink)
            for k, seen in enumerate(runs):
                assert seen == visible_chunks(k, window, sink)
                assert len(seen) == min(k + 1, window)
                assert all(j in seen for j in range(min(sink, k + 1)))


@app.function
def test_variance_grows_linearly_without_condition():
    # c = 0, rho = 1: V_k = k s^2. 200,000 seeded runs; the sample variance has a relative standard error of
    # sqrt(2 / 200,000) = 0.32 %. A 2 % tolerance is 6 standard errors: each of the 2 checks fails by chance with a
    # probability below 2e-9.
    e = simulate_drift(200_000, 40, 1.0, 0.0, 0.3, seed=11)
    for k in (10, 40):
        assert abs(e[:, k].var() / (k * 0.09) - 1.0) < 0.02
    assert np.allclose(drift_variance(np.arange(41), 1.0, 0.0, 0.3), np.arange(41) * 0.09)


@app.function
def test_stationary_variance_matches_a_long_run():
    # One chain of 400,000 chunks for rho = 0.95, c = 0.3 (a = 0.665). Its values are correlated: Bartlett's formula
    # gives the sample variance a relative standard error of sqrt(2 (1 + a^2) / ((1 - a^2) n)) = 0.37 %.
    # The 3 % tolerance is 8 standard errors: a false failure has a probability below 1e-14.
    rho, c, s = 0.95, 0.3, 0.2
    e = simulate_drift(1, 400_000, rho, c, s, seed=12)[0, 1000:]
    assert abs(e.var() / stationary_variance(rho, c, s) - 1.0) < 0.03
    # The closed form for finite k approaches the limit, and the series sum matches step-by-step recursion.
    v, rec = drift_variance(np.arange(60), rho, c, s), [0.0]
    for _ in range(59):
        rec.append((rho * (1 - c)) ** 2 * rec[-1] + s * s)
    assert np.allclose(v, rec, rtol=1e-12, atol=1e-15)


@app.function
def test_quiz_answers():
    # Footing: 0.25 * 4 + 1 = 2; the series 1 / (1 - 0.5) = 2.
    assert abs(0.25 * 4 + 1 - 2) < 1e-15 and abs(sum(0.5 ** j for j in range(200)) - 2.0) < 1e-12
    # Section 1: 81 raw frames give 21 latent frames; chunk 10 attends to 3 chunks of 7.
    assert latent_frames(81) == 21
    assert 7 * len(visible_chunks(10, 21 // 7, 7 // 7)) == 21
    # Section 2: spread after 100 chunks is 1.0; the variance settles at 2.78 s^2 for a = 0.8.
    assert abs(math.sqrt(drift_variance(100, 1.0, 0.0, 0.1)) - 1.0) < 1e-12
    assert abs(stationary_variance(1.0, 0.2, 1.0) - 1.0 / 0.36) < 1e-12 and abs(1.0 / 0.36 - 2.78) < 0.01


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
    _d = refine_defaults()
    mo.md(rf"""
    # Chunks, KV cache, sinks and drift of the autoregressive video fixer

    The test path of our kitchen benchmark has 318 frames
    ([`artifixer_bench_eyeful_kitchen.json`](../../real2sim2real/results/artifixer_bench_eyeful_kitchen.json)).
    ArtiFixer's bidirectional teacher trains on clips of {_d["train_frames"]} frames.
    Its causal student writes one chunk after the other and reads its own earlier output.
    So errors could pile up along the path. This notebook counts what each chunk sees and how far its error can drift.

    | Where this idea lives in the repository | File |
    |---|---|
    | The real2sim2real chain: capture, poses, splat, simulation | [`real2sim2real/README.md`](../../real2sim2real/README.md) |
    | COLMAP scene folders for 3DGRUT and ArtiFixer | [`real2sim2real/plugins/artifixer_scene.py`](../../real2sim2real/plugins/artifixer_scene.py) |

    Notation: $N$ raw frames, $L$ latent frames, $b$ latent frames per chunk. Window and sink count latent frames, as in the code.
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
    ## 1. Frame bookkeeping: latent frames, chunks, window and sink

    A long path cannot go through attention in one piece: the cost grows with every frame.
    So the model first compresses time. The Wan 2.1 VAE keeps the first frame alone.
    It packs each next 4 frames into one latent frame (T1):
    $L = 1 + \lceil (N - 1)/4 \rceil$
    ([`data/utils.py` lines 495 to 502](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/data/utils.py#L495-L502)).
    Then the causal model writes chunks of $b$ latent frames. The clip needs whole chunks, so the code pads it
    ([`compute_frame_padding`, `inference.py` lines 78 to 85](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_eval/inference.py#L78-L85)).
    Each chunk reads earlier chunks from a key-value (KV) cache. A window caps that cache.
    Before each chunk the oldest chunk leaves, except the first chunks: the sink
    ([`rollout_kv_cache.py` lines 114 to 121](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/net/rollout_kv_cache.py#L114-L121)).
    The window counts the current chunk and the sink.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    frames = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"L &= 1 + \big\lceil (N - 1)/4 \big\rceil,\quad N = \note{nn}{\tangle{n}} \\[4pt]"
                r"L' &= b \cdot \big\lceil L / b \big\rceil \\[4pt]"
                r"b &= \note{bb}{\tangle{b}},\ \ \text{window} = \note{ww}{\tangle{w}}\, b,\ \ "
                r"\text{sink} = \note{ss}{\tangle{s}}\, b"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 400, "min_value": 1, "max_value": 641, "step": 4, "digits": 0, "color": DATA},
                "b": {"value": 7, "min_value": 3, "max_value": 12, "step": 1, "digits": 0, "color": MODEL},
                "w": {"value": 3, "min_value": 1, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
                "s": {"value": 1, "min_value": 0, "max_value": 4, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "nn": "raw frames of the camera path",
                "bb": "latent frames per chunk",
                "ww": "window in chunks, current included",
                "ss": "sink chunks that never leave",
            },
            theme="light",
        )
    )
    return (frames,)


@app.cell(hide_code=True)
def _(ObservablePlot, frames, mo):
    _v = frames.values
    _b, _w = int(_v["b"]), int(_v["w"])
    sink_used = min(int(_v["s"]), _w - 1)
    plan = chunk_plan(_v["n"], _b)
    _k = plan["chunks"]
    _cells = []
    for _q in range(_k):
        _vis = visible_chunks(_q, _w, sink_used)
        for _j in range(_q + 1):
            if _j == _q:
                _role = "current chunk"
            elif _j in _vis and _j < sink_used:
                _role = "sink"
            elif _j in _vis:
                _role = "window"
            else:
                _role = "evicted"
            _cells.append({"key": _j, "query": _q, "role": _role})
    _cost = [{"k": q, "frames": _b * len(visible_chunks(q, _w, sink_used)), "curve": "rolling cache"} for q in range(_k)]
    _cost += [{"k": q, "frames": _b * (q + 1), "curve": "keep every chunk"} for q in range(_k)]
    mask_plot = ObservablePlot(
        """
        Plot.plot({
            width, aspectRatio: 1,
            x: { label: "chunk that is read (key)", axis: "top", ticks: ticks, tickFormat: "d" },
            y: { label: "chunk that writes (query)", ticks: ticks, tickFormat: "d" },
            color: { legend: true, domain: ["sink", "window", "current chunk", "evicted"],
                     range: ["#a23b78", "#147a68", "#246bce", "#e4e4e4"] },
            marks: [
                Plot.cell(cells, { x: "key", y: "query", fill: "role", inset: 0.5 }),
            ],
        })
        """,
        variables={"cells": _cells, "ticks": list(range(0, _k, max(1, _k // 6)))},
        width=340,
        height=340,
    )
    cost_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "chunk k" },
            y: { grid: true, label: "latent frames that chunk k reads" },
            color: { legend: true, domain: ["rolling cache", "keep every chunk"], range: ["#246bce", "#888888"] },
            marks: [
                Plot.line(cost, { x: "k", y: "frames", stroke: "curve", strokeWidth: 2 }),
                Plot.dot(cost, { x: "k", y: "frames", fill: "curve", r: 2.5 }),
            ],
        })
        """,
        variables={"cost": _cost},
        width=340,
        height=340,
    )
    mo.vstack(
        [
            frames,
            mo.hstack([mask_plot, cost_plot], justify="start", gap=1),
            mo.md(
                rf"""
                $N = {int(_v["n"])}$ raw frames give $L = {latent_frames(_v["n"])}$ latent frames.
                The code pads {plan["pad"]} raw frames, to {plan["raw"]} frames and $L' = {plan["latent"]}$ latent frames: {_k} chunks.
                Left: each row is one chunk; its colored cells are the chunks it reads.
                Right: latent frames read per chunk, with the rolling cache and with a cache that keeps every chunk.
                The sink in use is {sink_used} chunk(s): the code needs a sink smaller than the window.
                """
            ),
        ],
        gap=0.6,
    )
    return plan, sink_used


@app.cell(hide_code=True)
def _(frames, mo, plan, sink_used):
    _v = frames.values
    _b, _w = int(_v["b"]), int(_v["w"])
    _last = plan["chunks"] - 1
    _full = _b * (_last + 1)
    _rolling = _b * len(visible_chunks(_last, _w, sink_used))
    mo.md(rf"""
    **Analogy.** A reader of a long novel keeps the first chapter and the last few pages in mind.
    The middle fades, but the start still anchors the story.

    **Do.** Predict first, then drag to check:

    1. Double $N$. Does the cost of the last chunk change?
    2. Set the sink to 0. Which cells of the first column disappear?
    3. Set $N$ to 81. How many chunks are there, and does any chunk evict?

    **Observe.** The last chunk reads {_rolling} latent frames with the rolling cache, against {_full} if every chunk stayed.
    From chunk {_w - 1} on, the cost per chunk stays at {_b * _w} latent frames.
    With a sink, the first chunk stays visible to all {plan["chunks"]} chunks; it carries the start of the path.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_frames = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_frames])
    return (check_frames,)


@app.cell(hide_code=True)
def _(check_frames, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_frames.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Drift: why the render condition keeps long rollouts bounded

    Section 1 keeps the cost flat. But each chunk reads chunks that the model itself wrote. Do their errors pile up?
    A toy model answers it. Let $e_k$ be the error of chunk $k$.
    The next chunk copies a share $\rho$ of it from the cache. It also makes a fresh error $\eta_k$ of spread $s$.
    The render and the reference views pull it back toward the truth, with strength $c$:

    $$e_{k+1} = \rho\,(1 - c)\, e_k + \eta_k, \qquad \eta_k \sim \mathcal{N}(0, s^2).$$

    This is an autoregressive process of order 1 (Hamilton 1994, Time Series Analysis, Sec. 3.4).
    It is a model of the idea, not of ArtiFixer's network. Without a condition, $c = 0$ and $\rho = 1$, T2 gives $V_k = k s^2$.
    With $c > 0$, T3 sums the series to a finite limit.
    The ArtiFixer paper reports that its conditions alone prevent error accumulation (Sec. 4.2, p. 5).
    So it trains on short clips and runs a rolling KV cache at inference.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    drift = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"e_{k+1} &= \note{rr}{\tangle{rho}} \cdot (1 - \note{cc}{\tangle{c}})\, e_k + \eta_k \\[4pt]"
                r"\eta_k &\sim \mathcal{N}(0,\ \note{ss}{\tangle{s}}^2),\quad k \le \note{kk}{\tangle{k}}"
                r"\end{aligned}"
            ),
            parameters={
                "rho": {"value": 1.0, "min_value": 0.5, "max_value": 1.0, "step": 0.01, "digits": 2, "color": MODEL},
                "c": {"value": 0.10, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "s": {"value": 0.10, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "k": {"value": 40, "min_value": 2, "max_value": 120, "step": 1, "digits": 0, "color": DATA},
            },
            notes={
                "rr": "share of the old error copied",
                "cc": "pull of the render condition",
                "ss": "fresh error per chunk",
                "kk": "chunks in the rollout",
            },
            theme="light",
        )
    )
    return (drift,)


@app.cell(hide_code=True)
def _(ObservablePlot, drift, mo):
    _v, _v0 = drift.values, drift.committed_values
    _n = int(_v["k"])
    _runs = simulate_drift(400, _n, _v["rho"], _v["c"], _v["s"], seed=21)
    _ks = np.arange(_n + 1)
    _band = [{"k": int(k), "lo": float(lo), "hi": float(hi)}
             for k, lo, hi in zip(_ks, np.quantile(_runs, 0.025, axis=0), np.quantile(_runs, 0.975, axis=0))]
    _sd = np.sqrt(drift_variance(_ks, _v["rho"], _v["c"], _v["s"]))
    _sd_free = np.sqrt(drift_variance(_ks, 1.0, 0.0, _v["s"]))
    _sd_before = np.sqrt(drift_variance(_ks, _v0["rho"], _v0["c"], _v0["s"]))
    _free = [{"k": int(k), "y": float(y)} for k, y in zip(_ks, 2 * _sd_free)]
    _paths = [{"k": int(k), "e": float(e), "run": r} for r in range(3) for k, e in zip(_ks, _runs[r])]
    drift_var = float(drift_variance(_n, _v["rho"], _v["c"], _v["s"]))
    mc_var = float(_runs[:, -1].var())
    drift_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "chunk k" },
            y: { grid: true, label: "error e_k" },
            marks: [
                Plot.areaY(band, { x: "k", y1: "lo", y2: "hi", fill: "#b45b1b", fillOpacity: 0.18 }),
                Plot.line(free, { x: "k", y: "y", stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "k", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(paths, { x: "k", y: "e", z: "run", stroke: "#246bce", strokeOpacity: 0.6 }),
                Plot.line(upper, { x: "k", y: "y", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.line(lower, { x: "k", y: "y", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "band": _band,
            "free": _free,
            "before": [{"k": int(k), "y": float(y)} for k, y in zip(_ks, 2 * _sd_before)],
            "paths": _paths,
            "upper": [{"k": int(k), "y": float(y)} for k, y in zip(_ks, 2 * _sd)],
            "lower": [{"k": int(k), "y": float(-y)} for k, y in zip(_ks, 2 * _sd)],
        },
        width=620,
        height=320,
    )
    mo.vstack(
        [
            drift,
            drift_plot,
            mo.md(
                rf"""
                Shaded: the middle 95 % of 400 seeded rollouts. Orange: the closed form $\pm 2\sqrt{{V_k}}$.
                Blue: three single rollouts. Dotted gray: $+2\sqrt{{k}}\,s$, the growth without a condition.
                Dashed gray: the closed form before your last drag.
                After {_n} chunks the closed form gives $V = {drift_var:.4f}$; the 400 rollouts give ${mc_var:.4f}$.
                """
            ),
        ],
        gap=0.6,
    )
    return drift_var, mc_var


@app.cell(hide_code=True)
def _(drift, drift_var, mo):
    _v = drift.values
    _a = _v["rho"] * (1.0 - _v["c"])
    _limit = stationary_variance(_v["rho"], _v["c"], _v["s"])
    _limit_text = "no limit: it grows without bound" if math.isinf(_limit) else f"the limit ${_limit:.4f}$"
    _small = stationary_variance(1.0, 0.05, _v["s"])
    mo.md(rf"""
    **Analogy.** A hiker walks a long trail without a map: small slips add up.
    A trail marker every few hundred metres pulls each slip back. The hiker never strays far.

    **Do.** Predict first, then drag to check:

    1. Set $c = 0$ and $\rho = 1$. How does the band widen with $k$?
    2. Raise $c$ a little, to 0.05. Does the band stop growing?
    3. Set $\rho = 0.9$ with $c = 0$. Does the drift settle without any condition?

    **Observe.** Now $a = \rho (1 - c) = {_a:.3f}$ and $V_{{{int(_v["k"])}}} = {drift_var:.4f}$, with {_limit_text}.
    Even $c = 0.05$ with $\rho = 1$ settles at ${_small:.4f}$, about {_small / _v["s"] ** 2:.1f} times $s^2$.
    A small pull is enough, since it acts at every chunk.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_drift = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_drift])
    return (check_drift,)


@app.cell(hide_code=True)
def _(check_drift, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_drift.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the padding of a clip": mo.md(r"""
            Why pad twice? The VAE needs $N = 1 + 4n$ raw frames (T1), and the rollout needs whole chunks.
            First add $(4 - (N - 1) \bmod 4) \bmod 4$ frames. Then $L = (N - 1)/4 + 1$ is a whole number.
            Round $L$ up to the next multiple of $b$: $L' = b \lceil L / b \rceil$.
            Go back to raw frames: $N' = 4 (L' - 1) + 1$. The padding is $N' - N$.
            The test `test_padding_matches_a_brute_force_search` compares this with a search over all $N' \ge N$.
            """),
            "Derivation: what chunk k sees": mo.md(r"""
            Why a closed form? It shows that the cost per chunk is constant.
            Before chunk $k$ the cache holds the finished chunks $0, \dots, k - 1$. Eviction removes the oldest
            chunk after the sink until at most $W - 1$ remain. For $k \le W - 1$ nothing leaves: chunk $k$ reads $k + 1$ chunks.
            Later the cache holds the $S$ sink chunks and the $W - 1 - S$ most recent ones. With the current chunk, that is $W$ chunks.
            The test `test_window_matches_the_eviction_loop` runs the loop of the code for all small windows and sinks.
            """),
            "Derivation: the drift variance": mo.md(r"""
            Why a recursion? Each chunk adds an independent error to a scaled copy of the old one.
            With $a = \rho (1 - c)$, T2 gives $V_{k+1} = a^2 V_k + s^2$, and $V_0 = 0$.
            Unroll it: $V_k = s^2 (1 + a^2 + a^4 + \dots + a^{2(k-1)})$.
            T3 with $r = a^2$: $V_k = s^2 (1 - a^{2k}) / (1 - a^2)$ for $a^2 \ne 1$, and $V_k = k s^2$ for $a^2 = 1$.
            For $a^2 < 1$ the term $a^{2k}$ vanishes, so $V_k \to s^2 / (1 - a^2)$.
            The tests `test_variance_grows_linearly_without_condition` and `test_stationary_variance_matches_a_long_run` check both cases.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _d = refine_defaults()
    _eyeful = chunk_plan(318, _d["block"])
    mo.md(rf"""
    ## 3. In real2sim2real

    The plugin `refine.artifixer` runs the distilled causal model with the released settings of the Wan 2.1 checkpoints.

    | Setting | Value | Upstream source at commit 753543c |
    |:---|:---|:---|
    | latent frames per chunk $b$ (`frames_per_block`) | {_d["block"]} | [`model_eval/inference_args.py` lines 124 to 133](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_eval/inference_args.py#L124-L133) |
    | window (`local_attn_size`) | {_d["window"]} latent frames, {_d["window"] // _d["block"]} chunks | [lines 134 to 140](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_eval/inference_args.py#L134-L140) |
    | sink (`sink_size`) | {_d["sink"]} latent frames, {_d["sink"] // _d["block"]} chunk | [lines 141 to 147](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_eval/inference_args.py#L141-L147) |
    | denoising steps per chunk | {_d["steps"]} | [line 109](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_eval/inference_args.py#L109) |
    | reference views | {_d["references"]} | upstream default, [`model_eval/reconstructed_colmap_evalsets.py` line 4](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_eval/reconstructed_colmap_evalsets.py#L4) |

    The pipeline counts window and sink in whole chunks
    ([`wan_kv_cache_pipeline.py` lines 80 and 81](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/pipeline/wan_kv_cache_pipeline.py#L80-L81)).
    It evicts before each chunk ([line 305](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/pipeline/wan_kv_cache_pipeline.py#L305)).
    An example: a path of 318 frames, as long as the camera 17 test path of the Eyeful kitchen benchmark.
    It gets {_eyeful["pad"]} padding frames, {_eyeful["latent"]} latent frames and {_eyeful["chunks"]} chunks.
    From chunk {_d["window"] // _d["block"] - 1} on (counting from 0), every chunk reads {_d["window"]} latent frames.
    The reference views and the opacity-mixed render ([`34_artifixer_opacity_mixing.py`](34_artifixer_opacity_mixing.py)) are the condition $c$ of section 2.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A robot drives a loop of 2,000 frames through a scanned room. Explain why ArtiFixer's cost
            per chunk stays flat. Then explain why its error does not grow with the loop, and what would happen without the render.
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The VAE packs 4 frames into one latent frame (T1). The rolling cache keeps at most the window:
            the sink plus the most recent chunks. Each chunk reads the same number of keys, so the cost is flat.
            The render and the reference views pull every chunk toward the truth. In the toy, a pull $c > 0$
            turns the growing variance $k s^2$ (T2) into a series with a finite sum (T3).
            Without the render, $c = 0$: the errors of the model's own chunks add up, and the spread grows as $\sqrt{k}\,s$.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the second derivation, then section 2.
            Then read the ArtiFixer paper, Sec. 4.2 "Long video generation" (p. 5).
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
