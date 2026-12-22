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
def code_constants():
    """Constants of the G1 walking code (paths below real2sim2real/robots/g1_loco/).

    obs_size, act_size: layout.py lines 22 and 64 (15 leg and waist joints, 89 observation numbers).
    ctrl_dt: layout.py line 35 (the policy runs at 50 Hz). action_scale: layout.py line 38.
    hidden: the policy layer sizes of the Playground config G1JoystickFlatTerrain, locomotion_params.py
    lines 96 to 107 at commit ed49b25; the run config of Slurm job 26304643 holds the same sizes.
    unroll, minibatches, evals, planned_steps: train.py ppo_config (lines 41 to 48) and the run config of
    Slurm job 26304643 (unroll_length 20, num_minibatches 32, num_evals 21, num_timesteps 600,000,000).
    check_samples, onnx_gate, layout_gate, layout_states: export.py lines 87, 151 and 104.
    """
    return {"obs_size": 89, "act_size": 15, "ctrl_dt": 0.02, "action_scale": 0.5, "hidden": (512, 256, 128),
            "unroll": 20, "minibatches": 32, "evals": 21, "planned_steps": 600_000_000,
            "check_samples": 512, "onnx_gate": 1e-4, "layout_gate": 1e-3, "layout_states": 30}


@app.function
def measured():
    """Measured numbers, all from real2sim2real/results/g1_loco.json unless noted.

    bench: key bench_env_steps_per_s, results[*].env_steps_per_s by impl and num_envs (bench job, Slurm job 26304607).
    last_step: runs[3].curve.last.step, the last evaluation of the training run of seed 3.
    train_s, jit_s, worlds: runs[0] (seed 0) and runs[3] (seed 3): train_summary.train_s,
    train_summary.jit_s and num_envs (training job, Slurm job 26304643).
    onnx_vs_jax, obs_layout: runs[3].policy_meta.check_onnx_vs_jax_max_abs and check_obs_layout_max_abs.
    tf32_note: the docstring of check_onnx in robots/g1_loco/export.py (lines 88 and 89): with TF32 matrix
    products the differences come near 1e-3 on the GPU.
    All four training runs stepped the physics with the Warp back end (env_overrides impl "warp" in the
    run config of Slurm job 26304643).
    """
    return {"bench": {"jax": {8192: 46103, 16384: 57969, 32768: 69309},
                      "warp": {8192: 192089, 16384: 230592, 32768: 247853}},
            "last_step": 602_931_200,
            "train_s": {0: 3246.8, 3: 2859.7}, "jit_s": {0: 16.2, 3: 32.0}, "worlds": {0: 8192, 3: 16384},
            "onnx_vs_jax": 1.8477439880371094e-06, "obs_layout": 5.960464477539063e-08, "tf32_note": 1e-3}


@app.function
def rate_model(n, top, half):
    """Steps per second of n worlds: top * n / (n + half). `top` is the top speed, `half` the worlds at half of it."""
    n = np.asarray(n, dtype=float)
    return top * n / (n + half)


@app.function
def fit_rate(points):
    """Least squares fit of rate_model to {worlds: rate}.

    1/rate = 1/top + (half/top) / n is a straight line in 1/n, so two normal equations give the two numbers.
    Returns (top, half).
    """
    n = np.array(sorted(points), dtype=float)
    y = 1.0 / np.array([points[k] for k in sorted(points)], dtype=float)
    a = np.c_[np.ones_like(n), 1.0 / n]
    c0, c1 = np.linalg.solve(a.T @ a, a.T @ y)
    return 1.0 / c0, c1 / c0


@app.function
def bench_fit(impl):
    """(top, half, relative residuals at the bench points) for impl "jax" or "warp"."""
    pts = measured()["bench"][impl]
    top, half = fit_rate(pts)
    ns = sorted(pts)
    res = rate_model(ns, top, half) / np.array([pts[k] for k in ns], dtype=float) - 1.0
    return top, half, res


@app.function
def brax_rounds(planned, worlds, unroll, evals):
    """The step count of Brax PPO (Brax 0.14.2, ppo/train.py, num_training_steps_per_epoch).

    One round: every world takes `unroll` steps, so a round gives worlds * unroll steps (train.py sets
    batch_size = worlds // minibatches). Brax splits the plan into evals - 1 parts and rounds the
    number of rounds per part up. Returns (steps per round, rounds per part, last step).
    """
    per_round = worlds * unroll
    per_part = math.ceil(planned / ((evals - 1) * per_round))
    return per_round, per_part, per_part * (evals - 1) * per_round


@app.function
def training_rate(seed):
    """Steps per second of a whole training run: last step / wall time (PPO updates and evaluations included)."""
    m = measured()
    return m["last_step"] / m["train_s"][seed]


@app.function
def layer_sizes(h1, h2, h3):
    """Inputs and outputs of the dense layers: 89 observation numbers in, 15 actions out."""
    c = code_constants()
    return [c["obs_size"], int(h1), int(h2), int(h3), c["act_size"]]


@app.function
def layer_counts(sizes):
    """Numbers stored in each part: the scaling (mean and spread of each input), then (inputs + 1) * outputs."""
    return [2 * sizes[0]] + [(a + 1) * b for a, b in zip(sizes[:-1], sizes[1:])]


@app.function
def param_count(sizes):
    """All numbers of the ONNX file: scaling plus weights and biases."""
    return int(sum(layer_counts(sizes)))


@app.function
def multiply_adds(sizes):
    """Multiply-adds of one call of the network: inputs * outputs for each dense layer."""
    return int(sum(a * b for a, b in zip(sizes[:-1], sizes[1:])))


@app.function
def sigmoid(x):
    """1 / (1 + e^-x)."""
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


@app.function
def swish(x):
    """The bend of the hidden layers: x * sigmoid(x) (Brax default activation, export.py Sigmoid then Mul)."""
    x = np.asarray(x, dtype=float)
    return x * sigmoid(x)


@app.function
def swish_slope(x):
    """d/dx of x * sigmoid(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))."""
    s = sigmoid(x)
    return s * (1.0 + np.asarray(x, dtype=float) * (1.0 - s))


@app.function
def forward(obs, mean, std, layers):
    """The graph of the ONNX file in NumPy: scale, [dense, swish] for all but the last layer, dense, tanh."""
    x = (np.asarray(obs) - mean) / std
    for w, b in layers[:-1]:
        x = swish(x @ w + b)
    w, b = layers[-1]
    return np.tanh(x @ w + b)


@app.function
def random_layers(sizes, seed):
    """Weights and biases of the given sizes, drawn with spread 1/sqrt(inputs). Seeded."""
    rng = np.random.default_rng(seed)
    return [(rng.normal(0.0, 1.0 / math.sqrt(a), (a, b)), rng.normal(0.0, 0.1, b)) for a, b in zip(sizes[:-1], sizes[1:])]


@app.function
def quantize(x, bits):
    """Round x to the nearest number with `bits` binary digits after the point of its leading 1.

    Between 1 and 2 the neighbours then lie 2^-bits apart. bits = 23 is float32, bits = 10 is TF32.
    np.round rounds a tie to even, as IEEE 754 does.
    """
    m, e = np.frexp(np.asarray(x, dtype=float))
    scale = 2.0 ** (int(bits) + 1)
    return np.ldexp(np.round(m * scale) / scale, e)


@app.function
def gap_near_one(bits):
    """Distance between neighbouring numbers between 1 and 2: 2^-bits."""
    return 2.0 ** (-int(bits))


@app.function
def drift_model(bits, n):
    """Typical drift after n roundings that point up or down at random: gap * sqrt(n / 12).

    One rounding error is uniform on [-gap/2, gap/2], with variance gap^2 / 12. Independent variances add.
    """
    return gap_near_one(bits) * np.sqrt(np.asarray(n, dtype=float) / 12.0)


@app.function
def rounding_experiment(bits, checkpoints=(4, 16, 64, 256, 1024, 4096), trials=300, seed=7):
    """Round random numbers between 1 and 2 to `bits` bits and add up the rounding errors.

    Returns the root mean square of that sum over `trials` runs at each checkpoint. Seeded.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(1.0, 2.0, size=(trials, max(checkpoints)))
    total = np.cumsum(quantize(x, bits) - x, axis=1)
    return [float(np.sqrt(np.mean(total[:, k - 1] ** 2))) for k in checkpoints]


@app.function
def roundings_for(drift, bits):
    """The n at which drift_model(bits, n) reaches `drift`: 12 * (drift / gap)^2."""
    return 12.0 * (drift / gap_near_one(bits)) ** 2


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How many steps does one PPO round of the G1 training give, with n worlds?",
         "n times 20: every world takes 20 steps of 20 ms. With 16,384 worlds that is 327,680 steps."),
        ("Why does doubling the worlds not halve the training time?",
         "The GPU fills up. The rate R n / (n + n_half) climbs towards a top speed R and levels off."),
        ("What does the ONNX file of the walker compute?",
         "It scales the 89 inputs, runs dense layers of 512, 256 and 128 outputs with swish, "
         "then a dense layer of 15 outputs and tanh."),
        ("What is swish?",
         "x times sigmoid(x): near 0 for large negative x, near x for large positive x, smooth in between."),
        ("Why does the ONNX file keep only 15 of the 30 outputs of the last Brax layer?",
         "The first 15 are the means of the actions. The other 15 set the spread of the random tries of training."),
        ("Why is the ONNX check never exactly zero?",
         "float32 keeps 24 significant bits. Two programs add in a different order and round differently. "
         "Our run: 1.85e-6, exactly 31 times 2^-24."),
        ("Why does export.py ask the GPU for full float32 matrix products?",
         "The GPU default TF32 keeps 10 bits: neighbours near 1 lie 2^-10 apart, above the gate of 1e-4."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Separate worlds step side by side",
         "Worlds that share nothing can step at the same time. The total number of steps is worlds times "
         "the steps of each world."),
        ("T2", "A dense layer weighs, adds, bends",
         "A dense layer computes act(W x + b): each output is a weighted sum of all inputs, plus a bias, "
         "then a bend."),
        ("T3", "Float32 neighbours have fixed gaps",
         "Between 1 and 2, neighbouring float32 numbers lie $2^{-23}$ apart. Between 0.5 and 1 they lie "
         "$2^{-24}$ apart."),
        ("T4", "A check covers only its samples",
         "A comparison of two programs bounds their difference on the inputs it runs, and on no other input."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("R", "Rate climbs, then levels off", ["T1"]),
        ("N", "The walker is 212,417 numbers", ["T2"]),
        ("C", "Two checks with gates", ["T3", "T4"]),
        ("G", "A checked walker file", ["R", "N", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A layer maps 4 inputs to 3 outputs. It has a weight for each pair and a bias for each output. "
         "How many numbers does it hold?",
         "15", ["12", "7", "16"],
         "4 x 3 = 12 weights plus 3 biases make 15. The answer 12 forgets the biases. "
         "If this was new, read [Linear maps](../foundations/01_linear_maps.py), section 1."),
        ("footing", "The G1 policy acts 50 times per second. How many actions does one minute of walking take?",
         "3,000", ["1,200", "50", "300"],
         "60 s x 50 per second = 3,000. The answer 1,200 multiplies by the 20 ms of one step instead. "
         "If the 50 Hz policy is new, read [G1 walking](11_g1_walking.py), section 1."),
        ("footing", "You round 0.37 to the nearest tenth. How far did the number move?",
         "0.03", ["0.07", "0.3", "0.1"],
         "0.37 goes to 0.4, a move of 0.03. A rounding never moves a number by more than half a step, here 0.05. "
         "If rounding steps are new, read [Quantization](../mlsys/03_quantization.py), section 1."),
        (1, "A GPU steps 16,384 worlds 20 times in one round. How many steps does the coach get from that round?",
         "327,680", ["16,404", "819", "16,384"],
         "Worlds times steps of each world (T1): 16,384 x 20 = 327,680. The answer 16,404 adds instead."),
        (1, "With the Warp fit, you double the worlds from 16,384 to 32,768. What happens to the training time?",
         "It falls, but by less than half", ["It falls to exactly half", "It stays the same", "It doubles"],
         "The rate climbs towards its top speed, so twice the worlds give less than twice the rate. "
         "Exactly half would need a rate that grows in step with the worlds forever."),
        (2, "A dense layer takes 128 inputs and gives 15 outputs. How many numbers does it hold?",
         "1,935", ["1,920", "143", "3,870"],
         "(128 + 1) x 15 = 1,935: one weight per pair and one bias per output. 1,920 forgets the biases. "
         "3,870 is the Brax layer with 30 outputs, before the export keeps 15."),
        (2, "The export keeps 15 of the 30 outputs of the last Brax layer. What do the dropped 15 set?",
         "The spread of the random tries", ["The speeds of the 15 joints", "The targets of the arm joints",
                                            "A second copy of the mean"],
         "PPO tries random actions around a mean. The second half sets how widely it tries. "
         "The walker on the CPU tries nothing at random, so it needs only the means."),
        (3, "float32 neighbours near 1 lie $2^{-23}$ apart. TF32 keeps 10 bits instead of 23. "
         "How far apart are its neighbours?",
         "2⁻¹⁰, about 0.001", ["2⁻¹³, about 0.0001", "2⁻²³, as float32", "2⁻³³, much closer"],
         "Fewer bits, larger gaps: $2^{-10} = 0.00098$. The answer $2^{-13}$ subtracts 10 from 23."),
        (3, "The ONNX check passes on its 512 random observations. What do you know about a new observation?",
         "Nothing for sure: it was not compared",
         ["Its difference is below 1e-4 too", "Its difference is exactly zero"],
         "A check bounds the difference only on the inputs it runs (T4). Other inputs need their own check."),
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


# flow figure: begin (generated by interactive_math/real2sim2real/robot_policy_flows.py, do not edit)
@app.function
def flow_svg():
    """The tile flow picture of this notebook (tools/flow_figure.py style)."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 110 1210 278" width="100%" style="max-width:1210px;height:auto" role="img" aria-labelledby="r2s58-onnx-title r2s58-onnx-desc">
<title id="r2s58-onnx-title">Many worlds, then a small file</title>
<desc id="r2s58-onnx-desc">Thousands of worlds train the policy on one GPU. The policy becomes an ONNX file. Two checks compare it with the training program before the CPU player uses it.</desc>
<defs><marker id="r2s58-onnx-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect y="110" width="100%" height="100%" fill="#ffffff"/>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s58-onnx-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s58-onnx-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s58-onnx-head)"/>
<line x1="905.0" y1="210.0" x2="1031.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s58-onnx-head)"/>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g stroke="none"><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(0 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(45 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(90 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(135 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(180 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(225 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(270 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(315 50 50)"/><circle cx="50" cy="50" r="28" fill="#fff"/><circle cx="50" cy="50" r="12" fill="#db6a2a"/></g></g>
<g transform="translate(161.0 230.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Many worlds</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">16,384 at once</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g stroke="#fff" stroke-width="3" stroke-linecap="round"><line x1="16" y1="26" x2="50" y2="16"/><line x1="16" y1="26" x2="50" y2="38"/><line x1="16" y1="26" x2="50" y2="62"/><line x1="16" y1="26" x2="50" y2="84"/><line x1="16" y1="50" x2="50" y2="16"/><line x1="16" y1="50" x2="50" y2="38"/><line x1="16" y1="50" x2="50" y2="62"/><line x1="16" y1="50" x2="50" y2="84"/><line x1="16" y1="74" x2="50" y2="16"/><line x1="16" y1="74" x2="50" y2="38"/><line x1="16" y1="74" x2="50" y2="62"/><line x1="16" y1="74" x2="50" y2="84"/><line x1="50" y1="16" x2="84" y2="36"/><line x1="50" y1="16" x2="84" y2="64"/><line x1="50" y1="38" x2="84" y2="36"/><line x1="50" y1="38" x2="84" y2="64"/><line x1="50" y1="62" x2="84" y2="36"/><line x1="50" y1="62" x2="84" y2="64"/><line x1="50" y1="84" x2="84" y2="36"/><line x1="50" y1="84" x2="84" y2="64"/></g><g fill="#fff"><circle cx="16" cy="26" r="8"/><circle cx="16" cy="50" r="8"/><circle cx="16" cy="74" r="8"/><circle cx="50" cy="16" r="8"/><circle cx="50" cy="38" r="8"/><circle cx="50" cy="62" r="8"/><circle cx="50" cy="84" r="8"/><circle cx="84" cy="36" r="8"/><circle cx="84" cy="64" r="8"/></g></g>
<g transform="translate(401.0 230.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">PPO</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">600 million steps</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 8 H50 L64 22 V90 H14 Z M50 8 V22 H64"/><path d="M38 56 H90 M78 44 L90 56 L78 68" stroke-width="6"/></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">ONNX file</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">89 in, 15 out</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M50 8 L86 20 V48 C86 70 70 86 50 94 C30 86 14 70 14 48 V20 Z" fill="#fff"/><path d="M34 50 L46 62 L68 38" stroke="#f2b200" stroke-width="8"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Two checks</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">same numbers</text>
<rect x="1035.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1051.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><circle cx="50" cy="16" r="9" fill="#fff"/><path d="M50 28 V58 M50 34 L28 50 M50 34 L74 46 L80 36 M50 58 L36 92 M50 58 L64 92"/></g></g>
<text x="1085" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">CPU player</text>
<text x="1085" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">50 Hz</text>
</svg>
"""
# flow figure: end


@app.function
def test_fit_passes_through_the_bench_points():
    # Two numbers, three points: the fit cannot hit all three, but it stays within 2 % of each.
    # The normal equations hold at the solution: the residual is orthogonal to both columns.
    for impl in ("jax", "warp"):
        top, half, res = bench_fit(impl)
        assert np.max(np.abs(res)) < 0.02 and top > 0 and half > 0
        pts = measured()["bench"][impl]
        n = np.array(sorted(pts), dtype=float)
        a = np.c_[np.ones_like(n), 1.0 / n]
        r = 1.0 / np.array([pts[k] for k in sorted(pts)], dtype=float) - a @ np.array([1.0 / top, half / top])
        assert np.max(np.abs(a.T @ r)) < 1e-15


@app.function
def test_fit_is_the_best_line_on_a_grid():
    # Brute force: no (top, half) on a 41 x 41 grid near the fit has a smaller squared error in 1/rate.
    pts = measured()["bench"]["warp"]
    n = np.array(sorted(pts), dtype=float)
    y = 1.0 / np.array([pts[k] for k in sorted(pts)], dtype=float)
    top, half = fit_rate(pts)

    def err(t, h):
        return float(np.sum((y - (1.0 / t + (h / t) / n)) ** 2))

    best = err(top, half)
    for t in np.linspace(0.98 * top, 1.02 * top, 41):
        for h in np.linspace(0.9 * half, 1.1 * half, 41):
            assert err(t, h) >= best - 1e-24


@app.function
def test_last_step_follows_the_brax_rounding():
    c, m = code_constants(), measured()
    for seed in (0, 3):
        per_round, _, last = brax_rounds(c["planned_steps"], m["worlds"][seed], c["unroll"], c["evals"])
        assert last == m["last_step"]
        # train.py: batch_size * minibatches = worlds, so a round is worlds * unroll steps, as Brax counts it.
        assert (m["worlds"][seed] // c["minibatches"]) * c["minibatches"] * c["unroll"] == per_round
    assert brax_rounds(c["planned_steps"], 16384, 20, 21)[:2] == (327_680, 92)
    assert brax_rounds(c["planned_steps"], 8192, 20, 21)[:2] == (163_840, 184)


@app.function
def test_training_rates_are_derived_from_the_file():
    m = measured()
    assert abs(training_rate(3) * m["train_s"][3] - m["last_step"]) < 1e-6
    assert training_rate(3) < m["bench"]["warp"][16384] and training_rate(0) < m["bench"]["warp"][8192]


@app.function
def test_parameter_count_matches_a_forward_pass():
    # Arrays of the export's shapes: their sizes add up to param_count, and a forward pass gives 15 actions in (-1, 1).
    sizes = layer_sizes(*code_constants()["hidden"])
    layers = random_layers(sizes, seed=0)
    mean, std = np.zeros(sizes[0]), np.ones(sizes[0])
    assert sum(w.size + b.size for w, b in layers) + mean.size + std.size == param_count(sizes) == 212_417
    out = forward(np.random.default_rng(1).normal(size=(512, sizes[0])), mean, std, layers)
    assert out.shape == (512, 15) and np.all(np.abs(out) < 1.0)
    assert multiply_adds(sizes) == sum(w.size for w, _ in layers)


@app.function
def test_swish_slope_matches_a_finite_difference():
    # Central difference with h = 1e-5: error about h^2 * |f'''| / 6 < 1e-10.
    x = np.linspace(-6.0, 6.0, 241)
    h = 1e-5
    assert np.max(np.abs((swish(x + h) - swish(x - h)) / (2 * h) - swish_slope(x))) < 1e-8
    assert abs(float(swish(0.0))) < 1e-15 and abs(float(swish(20.0)) - 20.0) < 1e-6


@app.function
def test_quantize_to_23_bits_is_float32():
    rng = np.random.default_rng(2)
    x = rng.uniform(-1000.0, 1000.0, 20_000)
    assert np.array_equal(quantize(x, 23), x.astype(np.float32).astype(np.float64))
    assert gap_near_one(23) == float(np.spacing(np.float32(1.0)))


@app.function
def test_rounding_drift_follows_the_random_walk_model():
    # Real float32 sums: start at 1.5 and add 512 terms in (-0.005, 0.005), rounding after each add.
    # Each rounding error is uniform on half a gap of 2^-23, so the error of the sum has spread gap * sqrt(n / 12).
    # 4,000 runs estimate that spread to about 1.1 % (1 / sqrt(2 * 4000)); 8 % is 7 standard errors,
    # so a correct model fails with a probability below 1e-11. The worst case n * gap / 2 always holds.
    rng = np.random.default_rng(5)
    n, runs = 512, 4000
    terms = rng.uniform(-0.005, 0.005, size=(runs, n)).astype(np.float32)
    total32 = np.full(runs, 1.5, dtype=np.float32)
    for k in range(n):
        total32 = total32 + terms[:, k]
    exact = 1.5 + terms.astype(np.float64).sum(axis=1)
    err = total32.astype(np.float64) - exact
    assert abs(float(np.sqrt(np.mean(err ** 2))) / float(drift_model(23, n)) - 1.0) < 0.08
    assert np.max(np.abs(err)) <= n * gap_near_one(23) / 2


@app.function
def test_experiment_dots_follow_the_model():
    # 300 runs estimate the spread to about 4 %; a 20 % tolerance is 5 standard errors (p < 1e-6 per point).
    for bits in (7, 10, 23):
        dots = rounding_experiment(bits)
        model = drift_model(bits, np.array([4, 16, 64, 256, 1024, 4096]))
        assert np.max(np.abs(np.array(dots) / model - 1.0)) < 0.2


@app.function
def test_measured_gaps_are_whole_last_bit_steps():
    m, c = measured(), code_constants()
    assert m["onnx_vs_jax"] == 31 * 2.0 ** -24 and m["obs_layout"] == 2.0 ** -24
    assert m["onnx_vs_jax"] < c["onnx_gate"] and m["obs_layout"] < c["layout_gate"]
    assert gap_near_one(10) > c["onnx_gate"]


@app.function
def test_quiz_answers():
    assert (4 + 1) * 3 == 15 and 60 * 50 == 3000 and abs(round(0.37, 1) - 0.37 - 0.03) < 1e-12
    assert brax_rounds(600_000_000, 16384, 20, 21)[0] == 327_680
    top, half, _ = bench_fit("warp")
    speedup = float(rate_model(32768, top, half) / rate_model(16384, top, half))
    assert 1.0 < speedup < 2.0
    assert layer_counts([128, 15])[1] == 1935 and layer_counts([128, 30])[1] == 3870
    assert gap_near_one(10) == 2.0 ** -10 and abs(gap_near_one(10) - 0.001) < 3e-5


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


@app.function
def test_flow_figure_is_current():
    # flow_svg() must equal a fresh render of its spec in robot_policy_flows.py (same folder).
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).resolve().parent / "robot_policy_flows.py"
    if not path.exists():
        return
    spec = importlib.util.spec_from_file_location("robot_policy_flows", path)
    flows = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flows)
    assert flows.svg("58_many_worlds_onnx") == flow_svg()


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    _days = _m["last_step"] * code_constants()["ctrl_dt"] / 86400.0
    mo.vstack(
        [
            mo.md(rf"""
            # Practice in many worlds at once, then pack the walker into a small file

            **Analogy.** One child practises piano for an hour. A whole school practises for the same hour.
            Each child sits at a piano of their own. The school plays far more notes, yet no child plays faster.

            The G1 walker learns to walk by trial and error. It needed {_m["last_step"]:,} steps of practice.
            One robot in real time would need {_days:.1f} days for that.
            A graphics card (GPU) runs thousands of copies of the robot at once.
            After training, the walker must leave the GPU program and run as a small file on a normal CPU.
            Two checks make sure that the file computes what training computed.
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. Orange is where the work starts, yellow tiles are stages,
            and green is the result that the CPU player uses. A GPU badge marks a tile that runs on the graphics card.

            | Where this idea lives in the repository | File |
            |---|---|
            | Training with Brax PPO in many worlds | [`real2sim2real/robots/g1_loco/train.py`](../../real2sim2real/robots/g1_loco/train.py) |
            | Steps per second of each back end | [`real2sim2real/robots/g1_loco/bench.py`](../../real2sim2real/robots/g1_loco/bench.py) |
            | The network to ONNX, and the two checks | [`real2sim2real/robots/g1_loco/export.py`](../../real2sim2real/robots/g1_loco/export.py) |
            | The CPU player that runs the file | [`real2sim2real/robots/g1_loco/player.py`](../../real2sim2real/robots/g1_loco/player.py) |
            | Measured numbers | [`real2sim2real/results/g1_loco.json`](../../real2sim2real/results/g1_loco.json) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [Learning to walk by trial and error](56_ppo_trial_and_error.py) | the score card and the PPO clip |
            | [G1 walking](11_g1_walking.py) | the 89 observation numbers and the gait clock |
            | [Sim2sim](59_sim2sim.py) | the file walks in a second simulator |
            | [PPO clip](../rl/08_ppo_clip.py) | the PPO objective in depth |
            | [Iron law and roofline](../mlsys/01_iron_law_roofline.py) | what limits the speed of a GPU |
            """),
        ]
    )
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
    ## 1. Many worlds at once: how fast the practice runs

    PPO learns from steps: the robot acts, the simulator moves it 20 ms, and a score comes back.
    It needs hundreds of millions of steps. One step of one robot is a small job.
    A GPU has thousands of small cores.
    So we give it many **worlds**. A world is one copy of the robot and its floor, with its own physics.
    Worlds share nothing, so the GPU steps them all at the same time (T1).
    Then the total is the number of worlds times the steps of each world.
    But twice the worlds do not give twice the speed. The **rate**, in steps per second, climbs and then levels off.

    **Analogy.** A music school has a fixed number of practice rooms.
    With few children, every child gets a room and plays at once. With many children, some must wait.
    More children still play more notes in the hour, but each extra child adds less.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, rate_widget):
    _v, _v0 = rate_widget.values, rate_widget.committed_values
    _ns = np.geomspace(1024, 131072, 80)
    _fits = []
    for _impl, _name in (("warp", "Warp bench"), ("jax", "JAX bench")):
        _top, _half, _ = bench_fit(_impl)
        _fits += [{"n": float(_n), "r": float(rate_model(_n, _top, _half)), "impl": _name} for _n in _ns]
    _bench = [{"n": _n, "r": _r, "impl": "Warp bench" if _impl == "warp" else "JAX bench"}
              for _impl, _pts in measured()["bench"].items() for _n, _r in _pts.items()]
    _yours = [{"n": float(_n), "r": float(rate_model(_n, _v["top"], _v["half"]))} for _n in _ns]
    _before = [{"n": float(_n), "r": float(rate_model(_n, _v0["top"], _v0["half"]))} for _n in _ns]
    rate_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 70,
            x: { type: "log", domain: [1024, 131072], label: "worlds stepped at once" },
            y: { grid: true, domain: [0, ymax], label: "steps per second" },
            color: { legend: true, domain: ["Warp bench", "JAX bench", "your curve"],
                     range: ["#147a68", "#444444", "#6f5cbd"] },
            marks: [
                Plot.line(fits, { x: "n", y: "r", z: "impl", stroke: "impl", strokeDasharray: "5,4", strokeWidth: 1.5 }),
                Plot.line(before, { x: "n", y: "r", stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(yours, { x: "n", y: "r", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot(bench, { x: "n", y: "r", fill: "impl", r: 5 }),
                Plot.ruleX([now], { stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"fits": _fits, "bench": _bench, "yours": _yours, "before": _before, "now": float(_v["n"]),
                   "ymax": float(max(320000.0, 1.05 * _v["top"]))},
        width=620,
        height=320,
    )
    mo.vstack(
        [
            rate_plot,
            mo.md("Dots: steps per second that the bench measured for each back end. Dashed: the least-squares fit "
                  "of each back end. Purple: your curve; dotted gray: your curve before the last drag. "
                  "Blue line: your number of worlds."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    The rule in steps, as one round of training runs it:

    1. Copy the robot into $n$ worlds. Each world gets its own random start and command.
    2. Step all worlds at once. One call moves every world by 20 ms.
    3. Repeat {_c["unroll"]} times. The coach now has $n \cdot {_c["unroll"]}$ steps to learn from.
    4. PPO updates the network on those steps. That ends one round.
    5. Go back to step 2 until training reaches the planned steps.

    A **back end** is the program that does the physics on the GPU. MJX, the GPU version of MuJoCo,
    can use a back end written in JAX or one written in Warp. The formula below models the rate with two numbers.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    rate_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"n &= \note{n}{\tangle{n}}\ \text{worlds} \\[10pt]"
                r"\text{rate} &= R \cdot \frac{n}{n + n_{1/2}} \\[10pt]"
                r"R &= \note{R}{\tangle{top}},\quad n_{1/2} = \note{h}{\tangle{half}}"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 16384, "min_value": 1024, "max_value": 131072, "step": 1024, "digits": 0,
                      "color": STATE},
                "top": {"value": 300000, "min_value": 20000, "max_value": 500000, "step": 1000, "digits": 0,
                        "color": MODEL},
                "half": {"value": 8000, "min_value": 500, "max_value": 30000, "step": 100, "digits": 0, "color": MODEL},
            },
            notes={"n": "worlds stepped at once", "R": "top speed, steps per second",
                   "h": "worlds at half the top speed"},
            theme="light",
        )
    )
    return (rate_widget,)


@app.cell(hide_code=True)
def _(mo, rate_widget):
    _v = rate_widget.values
    _steps = measured()["last_step"]
    _rate = float(rate_model(_v["n"], _v["top"], _v["half"]))
    _times = {_impl: _steps / float(rate_model(_v["n"], *bench_fit(_impl)[:2])) / 60.0 for _impl in ("warp", "jax")}
    _double = float(rate_model(2 * _v["n"], _v["top"], _v["half"])) / _rate
    mo.vstack(
        [
            rate_widget,
            mo.md(
                rf"""
                Your curve gives {_rate:,.0f} steps per second at {int(_v["n"]):,} worlds.
                Then {_steps:,} steps take {_steps / _rate / 60.0:.1f} min.
                The fit of the Warp dots needs {_times["warp"]:.1f} min, the fit of the JAX dots {_times["jax"]:.1f} min.
                Twice the worlds make your curve {_double:.2f} times faster, not 2 times.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _b = _m["bench"]
    _per_round = brax_rounds(_c["planned_steps"], _m["worlds"][3], _c["unroll"], _c["evals"])[0]
    _robot_s = _m["last_step"] * _c["ctrl_dt"]
    _per_world = _m["last_step"] // _m["worlds"][3]
    mo.md(rf"""
    Our code: [`train.py`](../../real2sim2real/robots/g1_loco/train.py) picks the back end in lines 69 to 71.
    All four training runs used Warp (run config of Slurm job 26304643).
    [`bench.py`](../../real2sim2real/robots/g1_loco/bench.py), lines 18 to 43, steps all worlds once to warm up.
    Then it steps them 40 times more and divides the steps by the time.
    The bench measured these rates, in steps per second (Slurm job 26304607,
    [`results/g1_loco.json`](../../real2sim2real/results/g1_loco.json)):

    | Worlds | JAX | Warp |
    |---|---|---|
    | 8,192 | {_b["jax"][8192]:,} | {_b["warp"][8192]:,} |
    | 16,384 | {_b["jax"][16384]:,} | {_b["warp"][16384]:,} |
    | 32,768 | {_b["jax"][32768]:,} | {_b["warp"][32768]:,} |

    The selected walker (seed 3) trained with {_m["worlds"][3]:,} worlds. One round gave {_per_round:,} steps.
    After {_m["train_s"][3]:,} s it reached step {_m["last_step"]:,}: {training_rate(3):,.0f} steps per second.
    That is {training_rate(3) / _b["warp"][16384]:.0%} of the bench rate. Training also compiles
    ({_m["jit_s"][3]} s), updates the network and runs {_c["evals"]} evaluations.
    Seed 0 trained with {_m["worlds"][0]:,} worlds in {_m["train_s"][0]:,} s.
    The walker practised {_robot_s / 86400.0:.1f} days of robot time in {_m["train_s"][3] / 60.0:.1f} minutes:
    {_robot_s / _m["train_s"][3]:,.0f} times faster than real time. Each world walked {_per_world:,} steps.

    **Do.** Predict first, then drag to check:

    1. Double $n$ from 16,384 to 32,768. Does the time with your curve halve?
    2. Drag $R$ and $n_{{1/2}}$ until your purple curve runs through the teal Warp dots.
    3. Now fit the gray JAX dots. Which back end has the larger top speed?
    """)
    return


@app.cell(hide_code=True)
def _(mo, rate_widget):
    _v = rate_widget.values
    _tw, _hw, _rw = bench_fit("warp")
    _tj, _hj, _rj = bench_fit("jax")
    _b = measured()["bench"]
    _worst = 100 * max(np.max(np.abs(_rw)), np.max(np.abs(_rj)))
    mo.md(rf"""
    **Observe.** The Warp fit has a top speed of {_tw:,.0f} steps per second. It reaches half of it at {_hw:,.0f} worlds.
    The JAX fit: {_tj:,.0f} and {_hj:,.0f}. Both fits stay within {_worst:.1f} % of the bench dots.
    At 16,384 worlds Warp runs {_b["warp"][16384] / _b["jax"][16384]:.1f} times faster than JAX.
    Your curve now sits at {float(rate_model(_v["n"], _v["top"], _v["half"])) / _v["top"]:.0%} of its own top speed.

    **Gap check.** The bench stops at 32,768 worlds. Beyond that the curve is a guess, and GPU memory sets a limit.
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
def _(ObservablePlot, mo):
    _steps = measured()["last_step"]
    _x = np.linspace(-5.0, 5.0, 201)
    _rows = ([{"x": float(a), "y": float(b), "f": "swish"} for a, b in zip(_x, swish(_x))]
             + [{"x": float(a), "y": float(b), "f": "tanh"} for a, b in zip(_x, np.tanh(_x))])
    bend_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "input of the bend" },
            y: { grid: true, label: "output", domain: [-1.5, 5] },
            color: { legend: true, domain: ["swish", "tanh"], range: ["#246bce", "#444444"] },
            marks: [ Plot.ruleY([0]), Plot.ruleX([0]), Plot.line(rows, { x: "x", y: "y", stroke: "f", strokeWidth: 2 }) ],
        })
        """,
        variables={"rows": _rows},
        width=380,
        height=240,
    )
    mo.vstack(
        [
            mo.md(rf"""
            ## 2. The walker as numbers: a small network

            Training ends with a trained **network**: a function made of numbers.
            The CPU player uses neither JAX nor Brax, the libraries of training.
            So the code writes the network into an **ONNX file**. ONNX is a common file format for networks.
            Many programs can run it, also on a plain CPU. What is inside?
            The network reads the 89 observation numbers. It shifts and scales each one to a common size.
            Then three **dense layers** follow (T2). Each output is a weighted sum of all inputs, plus a bias.
            A **bend** then curves it: $\operatorname{{swish}}(x) = x \cdot \sigma(x)$, with $\sigma(x) = 1/(1 + e^{{-x}})$.
            A last dense layer gives 15 numbers, and $\tanh$ squeezes each into $(-1, 1)$.

            **Analogy.** A recipe card turns ingredients into a cake. The card is short, though the cook practised for years.
            The ONNX file is the card. The {_steps:,} steps were the practice.
            """),
            bend_plot,
            mo.md("The two bends. Swish lets large inputs through and damps negative ones. "
                  "Tanh keeps every action between -1 and 1."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, net_widget):
    _v = net_widget.values
    _names = ["scaling", "dense 1", "dense 2", "dense 3", "last"]
    _yours = layer_counts(layer_sizes(_v["h1"], _v["h2"], _v["h3"]))
    _file = layer_counts(layer_sizes(*code_constants()["hidden"]))
    net_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 70,
            x: { domain: names, label: "part of the network" },
            y: { grid: true, label: "numbers stored" },
            marks: [
                Plot.barY(yours, { x: "part", y: "count", fill: "#246bce" }),
                Plot.tickY(file, { x: "part", y: "count", stroke: "#222222", strokeWidth: 3 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"names": _names,
                   "yours": [{"part": a, "count": int(b)} for a, b in zip(_names, _yours)],
                   "file": [{"part": a, "count": int(b)} for a, b in zip(_names, _file)]},
        width=560,
        height=280,
    )
    mo.vstack(
        [
            net_plot,
            mo.md("Blue bars: the numbers of each part with your layer sizes. "
                  "Black marks: the walker file, with sizes 512, 256 and 128."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    The rule in steps, as the ONNX file computes one action:

    1. Subtract the training mean from each of the {_c["obs_size"]} numbers. Divide by the training spread.
    2. Dense layer with {_c["hidden"][0]} outputs, then swish.
    3. Dense layers with {_c["hidden"][1]} and {_c["hidden"][2]} outputs, each followed by swish.
    4. Dense layer with {_c["act_size"]} outputs, then tanh: {_c["act_size"]} actions between -1 and 1.
    5. The player sets each joint target to its default angle plus {_c["action_scale"]} times the action.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    net_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"h_1 &= \note{a}{\tangle{h1}},\quad h_2 = \note{b}{\tangle{h2}},\quad h_3 = \note{c}{\tangle{h3}} \\[14pt]"
                r"P &= (89+1) \cdot h_1 + (h_1+1) \cdot h_2 \\"
                r"&\quad + (h_2+1) \cdot h_3 + (h_3+1) \cdot 15 + 2 \cdot 89"
                r"\end{aligned}"
            ),
            parameters={
                "h1": {"value": 512, "min_value": 16, "max_value": 1024, "step": 16, "digits": 0, "color": STATE},
                "h2": {"value": 256, "min_value": 16, "max_value": 1024, "step": 16, "digits": 0, "color": STATE},
                "h3": {"value": 128, "min_value": 8, "max_value": 512, "step": 8, "digits": 0, "color": STATE},
            },
            notes={"a": "outputs of layer 1", "b": "outputs of layer 2", "c": "outputs of layer 3"},
            theme="light",
        )
    )
    return (net_widget,)


@app.cell(hide_code=True)
def _(mo, net_widget):
    _v = net_widget.values
    _sizes = layer_sizes(_v["h1"], _v["h2"], _v["h3"])
    _p, _ma = param_count(_sizes), multiply_adds(_sizes)
    _hz = 1.0 / code_constants()["ctrl_dt"]
    mo.vstack(
        [
            net_widget,
            mo.md(
                rf"""
                With your sizes the file holds $P$ = {_p:,} numbers. At 4 bytes each (float32) that is {4 * _p:,} bytes,
                {4 * _p / 1e6:.2f} MB. One call needs {_ma:,} multiply-adds.
                At {_hz:.0f} calls per second the CPU does {_ma * _hz / 1e6:.1f} million multiply-adds per second.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    _sizes = layer_sizes(*_c["hidden"])
    _brax_last = (_c["hidden"][2] + 1) * 2 * _c["act_size"]
    mo.md(rf"""
    Our code: `to_onnx` in [`export.py`](../../real2sim2real/robots/g1_loco/export.py), lines 43 to 72, writes
    the graph with seven operations only. Sub and Div do the scaling. MatMul and Add do a dense layer.
    Sigmoid and Mul make swish. Tanh ends it.
    The layer sizes 512, 256 and 128 come from the G1 config of MuJoCo Playground
    ([`locomotion_params.py`](https://github.com/google-deepmind/mujoco_playground/blob/ed49b250021e827ef1bb296e66df6b1e80b2794f/rss2025/mujoco_playground/config/locomotion_params.py),
    lines 96 to 107). During training, PPO tries random actions around a mean.
    So the last Brax layer has {2 * _c["act_size"]} outputs (Brax 0.14.2, `NormalTanhDistribution`).
    {_c["act_size"]} are means, and {_c["act_size"]} set the spread of the tries. It holds {_brax_last:,} numbers.
    The walker on the CPU tries nothing at random. Line 55 keeps the {_c["act_size"]} means:
    {layer_counts(_sizes)[-1]:,} numbers. The whole file holds {param_count(_sizes):,} numbers,
    {4 * param_count(_sizes):,} bytes. The player turns each action into a joint target in
    [`player.py`](../../real2sim2real/robots/g1_loco/player.py), line 122.

    **Do.** Predict first, then drag to check:

    1. Halve $h_1$ from 512 to 256. Which bar shrinks most?
    2. Double $h_2$. Does the total double too?
    3. Find sizes that give fewer than 100,000 numbers.
    """)
    return


@app.cell(hide_code=True)
def _(mo, net_widget):
    _v = net_widget.values
    _counts = layer_counts(layer_sizes(_v["h1"], _v["h2"], _v["h3"]))
    _big = int(np.argmax(_counts))
    _names = ["the scaling", "dense layer 1", "dense layer 2", "dense layer 3", "the last layer"]
    mo.md(rf"""
    **Observe.** Now {_names[_big]} holds the most: {_counts[_big] / sum(_counts):.0%} of all numbers.
    A layer between two wide layers is large. Its weights grow with the product of two sizes.

    **Gap check.** A count says nothing about what the numbers mean. Two files of the same size can walk well or fall at once.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_net = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_net])
    return (check_net,)


@app.cell(hide_code=True)
def _(check_net, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_net.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    ## 3. Two checks, and why they never show zero

    The file must compute what the training program computed. Two checks compare them, each on its own samples (T4).
    Check one feeds the same {_c["check_samples"]} random observations to the training network (JAX) and to the ONNX file.
    Check two builds the 89 observation numbers twice from the same physics state.
    Training builds them once, and the CPU player builds them once. Neither difference comes out as zero. Why not?
    A computer stores a number with a fixed count of binary digits.
    **float32** keeps 24 significant bits. Between 1 and 2 its neighbours lie $2^{{-23}}$ apart (T3).
    We call that distance the **gap**. Each sum rounds to the nearest neighbour.
    Two programs add in a different order, so they round differently.
    A **gate** is the largest difference that a check accepts.

    **Analogy.** Two children add the same long list of prices. Each rounds to whole cents after every step.
    One starts at the top, one at the bottom. Their totals differ by a few cents, and neither made a mistake.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, round_widget):
    _v = round_widget.values
    _c, _m = code_constants(), measured()
    _ns = np.geomspace(1, 1e6, 61)
    _model = [{"n": float(_n), "d": float(drift_model(_v["b"], _n))} for _n in _ns]
    _cp = (4, 16, 64, 256, 1024, 4096)
    _dots = [{"n": _n, "d": _d} for _n, _d in zip(_cp, rounding_experiment(_v["b"], _cp))]
    round_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", domain: [1, 1e6], label: "roundings n" },
            marginLeft: 60,
            y: { type: "log", domain: [1e-13, 10], label: "drift of the total", tickFormat: ".0e" },
            marks: [
                Plot.ruleY([gate], { stroke: "#6f5cbd", strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.text([{ n: 1.5, d: gate, t: "gate of the ONNX check" }],
                          { x: "n", y: "d", text: "t", dy: -8, textAnchor: "start", fill: "#6f5cbd" }),
                Plot.ruleY([meas], { stroke: "#147a68", strokeDasharray: "2,3", strokeWidth: 1.5 }),
                Plot.text([{ n: 1.5, d: meas, t: "measured ONNX difference" }],
                          { x: "n", y: "d", text: "t", dy: 12, textAnchor: "start", fill: "#147a68" }),
                Plot.line(model, { x: "n", y: "d", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(dots, { x: "n", y: "d", fill: "#246bce", r: 4 }),
                Plot.ruleX([now], { stroke: "#246bce", strokeOpacity: 0.5 }),
            ],
        })
        """,
        variables={"model": _model, "dots": _dots, "gate": _c["onnx_gate"], "meas": _m["onnx_vs_jax"],
                   "now": float(_v["n"])},
        width=620,
        height=320,
    )
    mo.vstack(
        [
            round_plot,
            mo.md("Blue line: the model of the drift. Blue dots: an experiment. It rounds random numbers between 1 and 2 "
                  "to $b$ bits and adds up the rounding errors, 300 times. Purple: the gate. Teal: our measured difference."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, for the size of a rounding drift:

    1. Pick the number format: $b$ bits after the leading 1.
    2. Between 1 and 2, neighbours then lie $2^{-b}$ apart. That is the gap.
    3. Each rounding moves a number by at most half a gap.
    4. Roundings up and roundings down partly cancel, like the steps of a random walk.
    5. After $n$ roundings the total drifts by about $\text{gap} \cdot \sqrt{n/12}$.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    round_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"b &= \note{b}{\tangle{b}}\ \text{bits},\quad n = \note{n}{\tangle{n}} \\[14pt]"
                r"\text{gap} &= 2^{-b},\quad \text{drift} \approx \text{gap} \cdot \sqrt{n / 12}"
                r"\end{aligned}"
            ),
            parameters={
                "b": {"value": 23, "min_value": 5, "max_value": 40, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "n": {"value": 512, "min_value": 16, "max_value": 65536, "step": 16, "digits": 0, "color": STATE},
            },
            notes={"b": "bits after the leading 1", "n": "roundings in one long sum"},
            theme="light",
        )
    )
    return (round_widget,)


@app.cell(hide_code=True)
def _(mo, round_widget):
    _v = round_widget.values
    _c = code_constants()
    _gap = gap_near_one(_v["b"])
    _d = float(drift_model(_v["b"], _v["n"]))
    mo.vstack(
        [
            round_widget,
            mo.md(
                rf"""
                With {int(_v["b"])} bits the gap near 1 is {_gap:.3g}. After {int(_v["n"]):,} roundings the total drifts
                by about {_d:.3g}. That is {_d / _c["onnx_gate"]:.3g} times the gate of the ONNX check.
                The worst case, with every rounding the same way, is {int(_v["n"]) * _gap / 2:.3g}.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    mo.md(rf"""
    Our code: `check_onnx` in [`export.py`](../../real2sim2real/robots/g1_loco/export.py), lines 87 to 101,
    draws {_c["check_samples"]} observations around the training mean. JAX and the ONNX runtime compute the actions.
    The largest difference for the selected walker was {_m["onnx_vs_jax"]:.3g}
    ([`results/g1_loco.json`](../../real2sim2real/results/g1_loco.json)).
    That is exactly 31 times $2^{{-24}}$: 31 last-bit steps for an action between 0.5 and 1.
    The gate is {_c["onnx_gate"]:g}, so the check passed with a margin of {_c["onnx_gate"] / _m["onnx_vs_jax"]:.0f} times.
    `obs_crosscheck` (lines 104 to 125) compares {_c["layout_states"]} states of the training task with the player.
    The largest difference was {_m["obs_layout"]:.3g}, exactly $2^{{-24}}$: the two programs landed on neighbouring
    float32 numbers. Its gate is {_c["layout_gate"]:g}. Line 151 stops the export if a check crosses its gate.
    The GPU's default for matrix products is TF32. It keeps 10 bits, so its gap near 1 is {gap_near_one(10):.2g}.
    The docstring of `check_onnx` reports differences near {_m["tf32_note"]:g} with TF32.
    That would hide a real export error. So line 96 asks JAX for full float32 products.

    **Do.** Predict first, then drag to check:

    1. Set $b$ to 10, the bits of TF32. Is the drift of 512 roundings above the gate?
    2. Keep $b$ = 23 and raise $n$. How many roundings reach the measured difference?
    3. Multiply $n$ by 4. By how much does the drift grow?
    """)
    return


@app.cell(hide_code=True)
def _(mo, round_widget):
    _v = round_widget.values
    _m = measured()
    mo.md(rf"""
    **Observe.** The dots lie on the line: random roundings drift like $\sqrt{{n}}$. Four times the roundings give
    {math.sqrt(4):.0f} times the drift, not 4 times. At {int(_v["b"])} bits the drift reaches the measured difference
    of {_m["onnx_vs_jax"]:.3g} after about {roundings_for(_m["onnx_vs_jax"], _v["b"]):,.0f} roundings.
    One call of the network does {multiply_adds(layer_sizes(*code_constants()["hidden"])):,} multiply-adds.

    **Gap check.** The model assumes that roundings point up or down at random.
    A bad order of additions can push every rounding the same way: up to $n$ half gaps.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_round = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_round])
    return (check_round,)


@app.cell(hide_code=True)
def _(check_round, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_round.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _pr, _pp, _last = brax_rounds(_c["planned_steps"], _m["worlds"][3], _c["unroll"], _c["evals"])
    _pr0, _pp0, _ = brax_rounds(_c["planned_steps"], _m["worlds"][0], _c["unroll"], _c["evals"])
    mo.accordion(
        {
            f"Derivation: why training ended at {_last:,} steps": mo.md(rf"""
            Why not at the planned {_c["planned_steps"]:,}? Brax PPO counts in whole rounds.
            With {_m["worlds"][3]:,} worlds a round gives {_m["worlds"][3]:,} $\cdot$ {_c["unroll"]} = {_pr:,} steps (T1).
            Brax splits the plan into {_c["evals"] - 1} parts, one per evaluation after the first.
            Each part gets a whole number of rounds, rounded up:
            $\lceil {_c["planned_steps"]:,} / ({_c["evals"] - 1} \cdot {_pr:,}) \rceil = {_pp}$.
            So the run ends at ${_pp} \cdot {_c["evals"] - 1} \cdot {_pr:,} = {_last:,}$ steps.
            Seed 0 with {_m["worlds"][0]:,} worlds takes {_pp0} rounds of {_pr0:,} steps per part: the same total.
            The test `test_last_step_follows_the_brax_rounding` checks both against the results file.
            """),
            "Derivation: a curve fit with a ruler": mo.md(r"""
            Why turn the curve upside down? $1/\text{rate} = 1/R + (n_{1/2}/R) \cdot (1/n)$.
            In the variable $1/n$ this is a straight line. Its height is $1/R$ and its slope is $n_{1/2}/R$.
            A straight line through three points is a least-squares problem with two normal equations.
            Their solution gives $R$ and $n_{1/2}$ at once, without a search.
            `test_fit_is_the_best_line_on_a_grid` tries 1,681 other pairs, and none fits better.
            """),
            "Derivation: the drift of n random roundings": mo.md(r"""
            Why $\sqrt{n/12}$? One rounding error $e$ lies anywhere between $-\text{gap}/2$ and $+\text{gap}/2$, all places equally likely.
            Its variance is $\text{gap}^2/12$: the integral of $e^2$ over that range, divided by its length.
            Independent variances add, so $n$ errors give $n \cdot \text{gap}^2 / 12$.
            The typical size is the square root: $\text{gap} \cdot \sqrt{n/12}$.
            `test_rounding_drift_follows_the_random_walk_model` checks it on 4,000 real float32 sums.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A friend exports another walker. The ONNX check reports 0.03 on 512 samples.
            Is that rounding, or an error? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"""An error. float32 rounding through this network gave {_m["onnx_vs_jax"]:.3g} in our run.
                0.03 is {0.03 / _c["onnx_gate"]:.0f} times the gate and {0.03 / _m["onnx_vs_jax"]:,.0f} times our difference.
                Look first at what both programs read. Check the order of the 89 inputs and the mean and spread of the scaling."""
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and its rule in steps.
            Then read `check_onnx` and `export_run` in `robots/g1_loco/export.py`.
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
