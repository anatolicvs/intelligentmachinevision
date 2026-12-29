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
def openpi_lora():
    """LoRA in openpi at commit 215abfb (paths under src/openpi/).

    models/gemma.py lines 88 to 108: gemma_2b_lora has rank 16 and alpha 16, gemma_300m_lora rank 32 and alpha 32,
    for attention ("attn") and feed-forward ("ffn"); both have 18 layers, 8 heads, 1 key-value head, head size 256.
    models/lora.py line 20: A and B start from N(0, 0.01^2); line 30: the scale alpha / rank; lines 48 to 50: the
    shape rule. models/pi0_config.py lines 88 to 117: the freeze filter. scripts/train.py lines 103 to 104: frozen
    weights become bfloat16. real2sim2real/policy/openpi_r2s.py line 109: ema_decay=None.
    """
    return {
        "init_std": 0.01, "depth": 18, "heads": 8, "kv_heads": 1, "head": 256,
        "gemma": {"width": 2048, "mlp": 16_384, "rank": 16, "alpha": 16.0},
        "expert": {"width": 1024, "mlp": 4096, "rank": 32, "alpha": 32.0},
        "frozen_regex": ".*llm.*", "lora_regex": ".*lora.*",
        "bytes": {"f32": 4, "bf16": 2},
    }


@app.function
def measured():
    """Every weight array of our pi0.5 LoRA model: (path, shape, dtype) as openpi scripts/train.py prints them
    ("Initialized train state") in the Slurm job 26307420 log. The four seeds print the same 71 arrays.
    dtype "bf16" marks an array that train.py turned into bfloat16, "f32" one that stays float32.
    """
    return {
        "tree": (
            ("PaliGemma/img/Transformer/encoder_norm/bias", (1152,), "f32"),
            ("PaliGemma/img/Transformer/encoder_norm/scale", (1152,), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/LayerNorm_0/bias", (27, 1152), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/LayerNorm_0/scale", (27, 1152), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/LayerNorm_1/bias", (27, 1152), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/LayerNorm_1/scale", (27, 1152), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/bias", (27, 4304), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/kernel", (27, 1152, 4304), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_1/bias", (27, 1152), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_1/kernel", (27, 4304, 1152), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/key/bias", (27, 16, 72), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/key/kernel", (27, 1152, 16, 72), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/out/bias", (27, 1152), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/out/kernel", (27, 16, 72, 1152), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/query/bias", (27, 16, 72), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/query/kernel", (27, 1152, 16, 72), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/value/bias", (27, 16, 72), "f32"),
            ("PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/value/kernel", (27, 1152, 16, 72), "f32"),
            ("PaliGemma/img/embedding/bias", (1152,), "f32"),
            ("PaliGemma/img/embedding/kernel", (14, 14, 3, 1152), "f32"),
            ("PaliGemma/img/head/bias", (2048,), "f32"),
            ("PaliGemma/img/head/kernel", (1152, 2048), "f32"),
            ("PaliGemma/img/pos_embedding", (1, 256, 1152), "f32"),
            ("PaliGemma/llm/embedder/input_embedding", (257152, 2048), "bf16"),
            ("PaliGemma/llm/final_norm/scale", (2048,), "bf16"),
            ("PaliGemma/llm/final_norm_1/Dense_0/bias", (3072,), "bf16"),
            ("PaliGemma/llm/final_norm_1/Dense_0/kernel", (1024, 3072), "bf16"),
            ("PaliGemma/llm/layers/attn/attn_vec_einsum/lora_a", (18, 8, 256, 16), "f32"),
            ("PaliGemma/llm/layers/attn/attn_vec_einsum/lora_b", (18, 8, 16, 2048), "f32"),
            ("PaliGemma/llm/layers/attn/attn_vec_einsum/w", (18, 8, 256, 2048), "bf16"),
            ("PaliGemma/llm/layers/attn/attn_vec_einsum_1/lora_a", (18, 8, 256, 32), "f32"),
            ("PaliGemma/llm/layers/attn/attn_vec_einsum_1/lora_b", (18, 8, 32, 1024), "f32"),
            ("PaliGemma/llm/layers/attn/attn_vec_einsum_1/w", (18, 8, 256, 1024), "bf16"),
            ("PaliGemma/llm/layers/attn/kv_einsum/lora_a", (18, 2, 1, 2048, 16), "f32"),
            ("PaliGemma/llm/layers/attn/kv_einsum/lora_b", (18, 2, 1, 16, 256), "f32"),
            ("PaliGemma/llm/layers/attn/kv_einsum/w", (18, 2, 1, 2048, 256), "bf16"),
            ("PaliGemma/llm/layers/attn/kv_einsum_1/lora_a", (18, 2, 1, 1024, 32), "f32"),
            ("PaliGemma/llm/layers/attn/kv_einsum_1/lora_b", (18, 2, 1, 32, 256), "f32"),
            ("PaliGemma/llm/layers/attn/kv_einsum_1/w", (18, 2, 1, 1024, 256), "bf16"),
            ("PaliGemma/llm/layers/attn/q_einsum/lora_a", (18, 8, 2048, 16), "f32"),
            ("PaliGemma/llm/layers/attn/q_einsum/lora_b", (18, 8, 16, 256), "f32"),
            ("PaliGemma/llm/layers/attn/q_einsum/w", (18, 8, 2048, 256), "bf16"),
            ("PaliGemma/llm/layers/attn/q_einsum_1/lora_a", (18, 8, 1024, 32), "f32"),
            ("PaliGemma/llm/layers/attn/q_einsum_1/lora_b", (18, 8, 32, 256), "f32"),
            ("PaliGemma/llm/layers/attn/q_einsum_1/w", (18, 8, 1024, 256), "bf16"),
            ("PaliGemma/llm/layers/mlp/gating_einsum", (18, 2, 2048, 16384), "bf16"),
            ("PaliGemma/llm/layers/mlp/gating_einsum_lora_a", (18, 2, 2048, 16), "f32"),
            ("PaliGemma/llm/layers/mlp/gating_einsum_lora_b", (18, 2, 16, 16384), "f32"),
            ("PaliGemma/llm/layers/mlp/linear", (18, 16384, 2048), "bf16"),
            ("PaliGemma/llm/layers/mlp/linear_lora_a", (18, 16384, 16), "f32"),
            ("PaliGemma/llm/layers/mlp/linear_lora_b", (18, 16, 2048), "f32"),
            ("PaliGemma/llm/layers/mlp_1/gating_einsum", (18, 2, 1024, 4096), "bf16"),
            ("PaliGemma/llm/layers/mlp_1/gating_einsum_lora_a", (18, 2, 1024, 32), "f32"),
            ("PaliGemma/llm/layers/mlp_1/gating_einsum_lora_b", (18, 2, 32, 4096), "f32"),
            ("PaliGemma/llm/layers/mlp_1/linear", (18, 4096, 1024), "bf16"),
            ("PaliGemma/llm/layers/mlp_1/linear_lora_a", (18, 4096, 32), "f32"),
            ("PaliGemma/llm/layers/mlp_1/linear_lora_b", (18, 32, 1024), "f32"),
            ("PaliGemma/llm/layers/pre_attention_norm/scale", (18, 2048), "bf16"),
            ("PaliGemma/llm/layers/pre_attention_norm_1/Dense_0/bias", (18, 3072), "bf16"),
            ("PaliGemma/llm/layers/pre_attention_norm_1/Dense_0/kernel", (18, 1024, 3072), "bf16"),
            ("PaliGemma/llm/layers/pre_ffw_norm/scale", (18, 2048), "bf16"),
            ("PaliGemma/llm/layers/pre_ffw_norm_1/Dense_0/bias", (18, 3072), "bf16"),
            ("PaliGemma/llm/layers/pre_ffw_norm_1/Dense_0/kernel", (18, 1024, 3072), "bf16"),
            ("action_in_proj/bias", (1024,), "f32"),
            ("action_in_proj/kernel", (32, 1024), "f32"),
            ("action_out_proj/bias", (32,), "f32"),
            ("action_out_proj/kernel", (1024, 32), "f32"),
            ("time_mlp_in/bias", (1024,), "f32"),
            ("time_mlp_in/kernel", (1024, 1024), "f32"),
            ("time_mlp_out/bias", (1024,), "f32"),
            ("time_mlp_out/kernel", (1024, 1024), "f32"),
        ),
    }


@app.function
def is_frozen(path):
    """The freeze filter of Pi0Config.get_freeze_filter with LoRA in both models: the path matches ".*llm.*"
    and does not match ".*lora.*" (nnx_utils.PathRegex joins the path with "/" and uses fullmatch)."""
    import re

    c = openpi_lora()
    return re.fullmatch(c["frozen_regex"], path) is not None and re.fullmatch(c["lora_regex"], path) is None


@app.function
def tree_counts():
    """Weights of the logged tree, by group: frozen, LoRA parts, SigLIP, the small layers outside PaliGemma."""
    out = {"frozen": 0, "lora": 0, "siglip": 0, "small": 0, "all": 0, "bf16": 0, "f32": 0}
    for path, shape, dtype in measured()["tree"]:
        n = math.prod(shape)
        out["all"] += n
        out[dtype] += n
        if is_frozen(path):
            out["frozen"] += n
        elif "lora" in path:
            out["lora"] += n
        elif path.startswith("PaliGemma/img/"):
            out["siglip"] += n
        else:
            out["small"] += n
    out["trained"] = out["all"] - out["frozen"]
    return out


@app.function
def matrices(kind):
    """The big matrices of one layer as (name, copies, d, k): the weight has the shape (copies..., d, k).

    gemma.py: q_einsum (heads, width, head), kv_einsum (2, kv_heads, width, head), attn_vec_einsum (heads, head,
    width); lora.py FeedForward: gating_einsum (2, width, mlp) and linear (mlp, width)."""
    c = openpi_lora()
    w, f = c[kind]["width"], c[kind]["mlp"]
    return [("query", c["heads"], w, c["head"]), ("key and value", 2 * c["kv_heads"], w, c["head"]),
            ("output", c["heads"], c["head"], w), ("gate and up", 2, w, f), ("down", 1, f, w)]


@app.function
def lora_count(copies, d, k, rank):
    """LoRA weights of one weight array: A of shape (copies, d, r) and B of shape (copies, r, k) (lora.py, lines 48 to 50)."""
    return copies * rank * (d + k)


@app.function
def layer_lora(kind, rank):
    """LoRA weights of one layer of `kind` ("gemma" or "expert") at the given rank."""
    return sum(lora_count(n, d, k, rank) for _, n, d, k in matrices(kind))


@app.function
def model_lora(kind, rank):
    """LoRA weights of all 18 layers of `kind`."""
    return openpi_lora()["depth"] * layer_lora(kind, rank)


@app.function
def memory_gb(trained, frozen, word_bytes, frozen_bytes, ema):
    """Memory of the weights during training, in GB (10^9 bytes): each trained weight holds itself, its gradient
    and the two Adam numbers m and v; each frozen weight holds itself. An EMA copy adds one more of each weight."""
    parts = {"trained weights": trained * word_bytes, "gradients": trained * word_bytes,
             "Adam m and v": 2 * trained * word_bytes, "frozen weights": frozen * frozen_bytes,
             "EMA copy": ema * (trained * word_bytes + frozen * frozen_bytes)}
    return {k: v / 1e9 for k, v in parts.items()}


@app.function
def first_change(d, rank, std):
    """Size of the first LoRA change x A B against the base output x W, for an input x with entries of size 1.

    Each entry of A and B has the spread `std`, W has the spread 1 / sqrt(d) (lecun normal). Then x A B has the
    spread std^2 sqrt(rank) |x| = std^2 sqrt(rank d), and x W has the spread |x| / sqrt(d) = 1."""
    return {"lora": std * std * math.sqrt(rank * d), "base": 1.0, "ratio": std * std * math.sqrt(rank * d)}


@app.function
def sample_first_change(d, rank, std, k=256, seed=0):
    """One seeded draw: x with entries +-1, W, A and B as in first_change. Returns the measured spreads."""
    rng = np.random.default_rng(seed)
    x = rng.choice([-1.0, 1.0], size=d)
    w = rng.normal(0.0, 1.0 / math.sqrt(d), size=(d, k))
    a, b = rng.normal(0.0, std, size=(d, rank)), rng.normal(0.0, std, size=(rank, k))
    return {"lora": float(np.std((x @ a) @ b)), "base": float(np.std(x @ w)), "lora_values": (x @ a) @ b,
            "base_values": x @ w}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("A frozen matrix has d x k numbers. How many numbers does LoRA of rank r add?",
         "r (d + k): A has d x r and B has r x k numbers."),
        ("What ranks does openpi use for Gemma 2B and for the action expert?",
         "Rank 16 for Gemma 2B and rank 32 for the expert, with alpha equal to the rank, so the scale is 1."),
        ("Which weights does the freeze filter freeze in our pi0.5 training?",
         "Every path with llm and without lora: the base weights of Gemma 2B and of the expert. "
         "SigLIP and the small action and time layers still train."),
        ("How many bytes does one trained weight cost in our run, and one frozen weight?",
         "16 bytes: weight, gradient, Adam m and v in float32. A frozen weight costs 2 bytes in bfloat16."),
        ("How does openpi start A and B, and how does the LoRA paper start them?",
         "openpi: both from N(0, $0.01^{2}$), so the first change is small but not zero. The paper: B = 0, so the change starts at zero."),
        ("How does the first change grow with the rank r?",
         "Like the square root of r: its spread is $\\mathrm{std}^{2}$ sqrt(r d) for inputs with entries of size 1."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A thin product has small rank",
         "A product A B of a d x r matrix A and an r x k matrix B has rank at most r."),
        ("T2", "An array holds its shape product",
         "An array of shape (a, b, c) holds a times b times c numbers."),
        ("T3", "Adam stores two numbers per weight",
         "Adam keeps two running averages, m and v, for each weight that it trains."),
        ("T4", "Independent variances add",
         "The variance of a sum of independent terms is the sum of their variances."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Count the thin matrices", ["T1", "T2"]),
        ("F", "What the filter freezes", ["C"]),
        ("M", "Memory: LoRA against full", ["F", "T3"]),
        ("S", "The first change is small", ["T4", "C"]),
        ("G", "LoRA on pi0.5", ["M", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A has 4 rows and 2 columns, B has 2 rows and 5 columns. What is the largest rank of A B?",
         "2", ["4", "5", "10"],
         "Every column of A B is a mix of the 2 columns of A, so the rank is at most 2 (T1). "
         "If this was new, read [LoRA](../post_training/02_lora.py), section 1."),
        ("footing", "Adam trains 1,000 weights. How many running averages does it keep?",
         "2,000", ["1,000", "4,000", "2"],
         "Two for each weight: m and v (T3). The answer 2 forgets that each weight has its own pair. "
         "If this was new, read [LoRA](../post_training/02_lora.py), section 1."),
        (1, "A frozen matrix has 2048 x 256 numbers. LoRA of rank 16 adds A and B. How many new numbers?",
         "36,864", ["524,288", "32,768", "4,096"],
         "A has 2048 x 16 = 32,768 numbers, B has 16 x 256 = 4,096: together 16 x (2048 + 256) = 36,864. "
         "The answer 524,288 counts the frozen matrix itself."),
        (1, "You double the rank of the expert from 32 to 64. How do its LoRA weights change?",
         "They double", ["They grow 4 times", "They stay the same"],
         "Each array adds r (d + k) numbers: a straight line in r. Only a square matrix of size r would grow 4 times."),
        (2, "Which of these weights does our LoRA training change?",
         "The image encoder SigLIP", ["The word table of Gemma", "The base matrices of the expert",
                                      "The adaptive norms of the expert"],
         "The filter freezes every path with llm and without lora. SigLIP lives under PaliGemma/img, so it trains."),
        (2, "How many bytes does each trained weight cost in our run, with its gradient and Adam?",
         "16", ["12", "8", "4"],
         "Four float32 numbers of 4 bytes: the weight, its gradient, m and v. The answer 4 counts the weight alone; "
         "12 forgets one of the two Adam numbers."),
        (3, "In openpi, how big is the LoRA change x A B at step 0?",
         "Small, but not zero", ["Exactly zero", "As large as x W"],
         "openpi starts A and B both from N(0, $0.01^{2}$). The LoRA paper starts B at zero, which gives exactly zero."),
        (3, "You make the rank r 4 times larger. How does the spread of the first change grow?",
         "2 times", ["4 times", "16 times", "It stays the same"],
         "The spread is $\\mathrm{std}^{2}$ sqrt(r d), so 4 times the rank gives sqrt(4) = 2 times the spread (T4)."),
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
    """The tile flow picture of this notebook (shared/flow_figure.py style)."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 110 970 278" width="100%" style="max-width:970px;height:auto" role="img" aria-labelledby="r2s63-lora-title r2s63-lora-desc">
<title id="r2s63-lora-title">LoRA: small parts on a frozen model</title>
<desc id="r2s63-lora-desc">The base weights of Gemma 2B and of the action expert stay frozen. Each attention and feed-forward matrix gets two thin matrices A and B. Training changes only those and the parts outside the two language models: the image encoder SigLIP and the small action and time layers.</desc>
<defs><marker id="r2s63-lora-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect y="110" width="100%" height="100%" fill="#ffffff"/>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s63-lora-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s63-lora-head)"/>
<line x1="665.0" y1="210.0" x2="791.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s63-lora-head)"/>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"><path d="M50 30 C40 22 24 22 12 26 V78 C24 74 40 74 50 82 Z"/><path d="M50 30 C60 22 76 22 88 26 V78 C76 74 60 74 50 82 Z"/><g stroke-width="3.5"><path d="M20 40 C28 37 36 37 43 40"/><path d="M57 40 C64 37 72 37 80 40"/><path d="M20 52 C28 49 36 49 43 52"/><path d="M57 52 C64 49 72 49 80 52"/><path d="M20 64 C28 61 36 61 43 64"/><path d="M57 64 C64 61 72 61 80 64"/></g></g></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Frozen model</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">Gemma, expert</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M20 8 H60 L80 28 V92 H20 Z M60 8 V28 H80"/><path d="M32 44 H68 M32 58 H68 M32 72 H56" stroke-width="4"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">A and B</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">thin matrices</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g stroke="#fff" stroke-width="3" stroke-linecap="round"><line x1="16" y1="26" x2="50" y2="16"/><line x1="16" y1="26" x2="50" y2="38"/><line x1="16" y1="26" x2="50" y2="62"/><line x1="16" y1="26" x2="50" y2="84"/><line x1="16" y1="50" x2="50" y2="16"/><line x1="16" y1="50" x2="50" y2="38"/><line x1="16" y1="50" x2="50" y2="62"/><line x1="16" y1="50" x2="50" y2="84"/><line x1="16" y1="74" x2="50" y2="16"/><line x1="16" y1="74" x2="50" y2="38"/><line x1="16" y1="74" x2="50" y2="62"/><line x1="16" y1="74" x2="50" y2="84"/><line x1="50" y1="16" x2="84" y2="36"/><line x1="50" y1="16" x2="84" y2="64"/><line x1="50" y1="38" x2="84" y2="36"/><line x1="50" y1="38" x2="84" y2="64"/><line x1="50" y1="62" x2="84" y2="36"/><line x1="50" y1="62" x2="84" y2="64"/><line x1="50" y1="84" x2="84" y2="36"/><line x1="50" y1="84" x2="84" y2="64"/></g><g fill="#fff"><circle cx="16" cy="26" r="8"/><circle cx="16" cy="50" r="8"/><circle cx="16" cy="74" r="8"/><circle cx="50" cy="16" r="8"/><circle cx="50" cy="38" r="8"/><circle cx="50" cy="62" r="8"/><circle cx="50" cy="84" r="8"/><circle cx="84" cy="36" r="8"/><circle cx="84" cy="64" r="8"/></g></g>
<g transform="translate(641.0 230.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Train</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">LoRA and SigLIP</text>
<rect x="795.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(811.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round"><ellipse cx="50" cy="22" rx="30" ry="10"/><path d="M20 22 V76 C20 90 80 90 80 76 V22"/><path d="M20 40 C20 54 80 54 80 40"/><path d="M20 58 C20 72 80 72 80 58"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">New weights</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">LoRA, SigLIP, heads</text>
</svg>
"""
# flow figure: end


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
    assert flows.svg("63_lora_small_parts") == flow_svg()


@app.function
def test_shape_rule_counts_match_numpy_arrays_and_the_log():
    # Build A and B with the shape rule of lora.py (axes -2, -1) as real NumPy arrays at a small scale, and count.
    for copies, d, k, r in [(8, 32, 16, 4), (2, 32, 64, 3), (1, 64, 32, 5)]:
        shape = [copies, d, k]
        shape_a, shape_b = list(shape), list(shape)
        shape_a[-1], shape_b[-2] = r, r
        a, b = np.zeros(shape_a), np.zeros(shape_b)
        assert a.size + b.size == lora_count(copies, d, k, r)
    # The full model: the formula at ranks 16 and 32 against the LoRA arrays of the logged tree, model by model.
    c = openpi_lora()
    logged = {"gemma": 0, "expert": 0}
    for path, shape, _ in measured()["tree"]:
        if "lora" in path:
            expert = any(part.endswith("_1") for part in path.split("/"))
            logged["expert" if expert else "gemma"] += math.prod(shape)
    assert logged["gemma"] == model_lora("gemma", c["gemma"]["rank"]) == 27_869_184
    assert logged["expert"] == model_lora("expert", c["expert"]["rank"]) == 22_118_400
    assert tree_counts()["lora"] == 49_987_584
    # alpha equals the rank in both configs, so the scale alpha / rank of lora.py is 1.
    assert c["gemma"]["alpha"] / c["gemma"]["rank"] == c["expert"]["alpha"] / c["expert"]["rank"] == 1.0


@app.function
def test_freeze_filter_matches_the_logged_dtypes():
    # train.py turns exactly the frozen arrays into bfloat16. So the regex filter must pick exactly the bf16 arrays.
    for path, _, dtype in measured()["tree"]:
        assert is_frozen(path) == (dtype == "bf16"), path
    counts = tree_counts()
    assert counts["frozen"] == counts["bf16"] == 2_936_464_384
    assert counts["trained"] == counts["f32"] == 466_957_072
    assert counts["siglip"] == 414_803_696 and counts["small"] == 2_165_792
    assert counts["all"] == 3_403_421_456 == counts["lora"] + counts["siglip"] + counts["small"] + counts["frozen"]
    # Example paths: a base weight freezes, its LoRA part and SigLIP train.
    assert is_frozen("PaliGemma/llm/layers/mlp_1/linear")
    assert not is_frozen("PaliGemma/llm/layers/mlp_1/linear_lora_a")
    assert not is_frozen("PaliGemma/img/embedding/kernel") and not is_frozen("action_out_proj/kernel")


@app.function
def test_memory_formula_matches_a_byte_count():
    # Count bytes array by array: a trained array keeps 4 float32 copies (weight, gradient, m, v), a frozen one 1 bf16.
    total = 0
    for path, shape, _ in measured()["tree"]:
        total += math.prod(shape) * (2 if is_frozen(path) else 16)
    c = tree_counts()
    gb = memory_gb(c["trained"], c["frozen"], 4, 2, 0)
    assert abs(sum(gb.values()) - total / 1e9) < 1e-9
    full = memory_gb(c["all"], 0, 4, 2, 0)
    assert abs(sum(full.values()) - 16 * c["all"] / 1e9) < 1e-9


@app.function
def test_first_change_matches_monte_carlo():
    # 20,000 seeded draws of x (entries +-1, d = 64), A (64 x 4) and one column of B, each entry N(0, 0.01^2).
    # E[(x A b)^2] = std^4 r |x|^2 exactly. One square has a relative variance of 2 + 6 / r = 3.5, so the mean of 20,000
    # has a relative standard error of 0.0132. The tolerance 0.08 is 6 standard errors: false failure below 1e-8.
    rng = np.random.default_rng(1)
    n, d, r, std = 20_000, 64, 4, 0.01
    x = rng.choice([-1.0, 1.0], size=(n, d))
    a = rng.normal(0.0, std, size=(n, d, r))
    b = rng.normal(0.0, std, size=(n, r))
    z = np.einsum("nd,ndr,nr->n", x, a, b)
    assert abs(float(np.mean(z * z)) / first_change(d, r, std)["lora"] ** 2 - 1.0) < 0.08
    # The base output x W with W from N(0, 1/d): mean square 1 for |x|^2 = d. Relative standard error sqrt(2 / n).
    w = rng.normal(0.0, 1.0 / math.sqrt(d), size=(n, d))
    base = np.einsum("nd,nd->n", x, w)
    assert abs(float(np.mean(base * base)) - first_change(d, r, std)["base"] ** 2) < 0.06
    # The ratio grows like the square root of r d: 4 times the rank, 2 times the ratio.
    assert abs(first_change(2048, 64, std)["ratio"] / first_change(2048, 16, std)["ratio"] - 2.0) < 1e-12


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards().
    assert np.linalg.matrix_rank(np.random.default_rng(0).normal(size=(4, 2)) @ np.random.default_rng(1).normal(size=(2, 5))) == 2
    assert lora_count(1, 2048, 256, 16) == 36_864 and 2048 * 256 == 524_288 and 2048 * 16 == 32_768 and 16 * 256 == 4096
    assert model_lora("expert", 64) == 2 * model_lora("expert", 32)
    assert 4 * openpi_lora()["bytes"]["f32"] == 16
    assert not is_frozen("PaliGemma/img/Transformer/encoder_norm/scale")
    assert is_frozen("PaliGemma/llm/embedder/input_embedding") and is_frozen("PaliGemma/llm/layers/pre_ffw_norm_1/Dense_0/kernel")
    assert abs(first_change(1024, 128, 0.01)["ratio"] / first_change(1024, 32, 0.01)["ratio"] - 2.0) < 1e-12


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


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # One color for each role, the same in every chapter (AUTHORING.md).
    # Ranks and byte sizes are model numbers, the start spread is an uncertainty, the input width is data.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    _c = tree_counts()
    mo.vstack(
        [
            mo.md(rf"""
            # LoRA: teach a big model with small extra parts

            **Analogy.** A printed encyclopedia stays as it is. You add thin sticky notes to some pages.
            The notes change what you read on those pages, and the book underneath stays the same.

            Our pi0.5 model holds {_c["all"]:,} weights. We want it to learn the TidyBot task from our demonstrations.
            Training all weights costs much memory: each trained weight needs room for itself, its gradient and two Adam numbers.
            LoRA keeps the big matrices of Gemma 2B and of the action expert frozen. Next to each attention and feed-forward matrix it trains two thin matrices.
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. The frozen model gets thin matrices A and B, and training changes the new parts.
            The last tile names what our run stores as new weights.

            | Where this idea lives in the repository | File |
            |---|---|
            | Our LoRA configs: ranks, freeze filter, no EMA | [`real2sim2real/policy/openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py) |
            | LoRA layers in openpi | [`lora.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/lora.py) |
            | Ranks of the two models | [`gemma.py`, lines 88 to 108](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L88-L108) |
            | The freeze filter | [`pi0_config.py`, lines 88 to 117](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_config.py#L88-L117) |
            | The paper: Hu et al. (2021), section 4.1 | [arXiv 2106.09685](https://arxiv.org/abs/2106.09685) |

            | Notebooks that go deeper | What they add |
            |---|---|
            | [LoRA](../post_training/02_lora.py) | the scale alpha over r, the speed of training, what a rank can hold |
            | [pi0.5 in one picture](61_pi05_picture.py) | the two transformers that get the thin matrices |
            | [Flow matching for a chunk](62_flow_matching_chunk.py) | the loss that our LoRA training lowers |
            | [From demonstrations to a policy](12_demos_to_policy.py) | the training run as one stage of the chain |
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
    _c = openpi_lora()
    mo.md(rf"""
    ## 1. Counting the small parts

    A frozen matrix $W$ has $d$ rows and $k$ columns. LoRA adds a change $A\,B$ to it.
    $A$ has $d$ rows and only $r$ columns. $B$ has $r$ rows and $k$ columns.
    The number $r$ is the rank: the width of the sticky note.
    A product of such thin matrices has rank at most $r$ (T1). So the change is simple, and it is small to store.
    How small? Count the numbers in $A$ and $B$ (T2): $r\,(d + k)$ instead of $d\,k$.
    The code of openpi gives Gemma 2B the rank {_c["gemma"]["rank"]} and the action expert the rank {_c["expert"]["rank"]}.

    **Analogy.** A page of the encyclopedia has room for $d$ times $k$ letters. A sticky note covers one narrow strip.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, rank_widget):
    _v = rank_widget.values
    _rows = []
    for _kind, _label, _r in [("gemma", "Gemma 2B", int(_v["rg"])), ("expert", "action expert", int(_v["re"]))]:
        for _name, _n, _d, _k in matrices(_kind):
            _rows.append({"matrix": _name, "model": _label,
                          "share": 100.0 * lora_count(_n, _d, _k, _r) / (_n * _d * _k)})
    share_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 100, marginRight: 20,
            x: { label: "new numbers per frozen number (%)", grid: true, domain: [0, xmax] },
            y: { label: null, domain: ["query", "key and value", "output", "gate and up", "down"] },
            fy: { label: null, axis: null },
            color: { legend: true, domain: ["Gemma 2B", "action expert"], range: ["#246bce", "#a23b78"] },
            marks: [
                Plot.barX(rows, { x: "share", y: "matrix", fy: "model", fill: "model" }),
                Plot.text(rows, { x: "share", y: "matrix", fy: "model", text: d => d.share.toFixed(2) + " %", dx: 4,
                    textAnchor: "start", fontSize: 11 }),
                Plot.ruleX([0]),
            ],
        })
        """,
        variables={"rows": _rows, "xmax": 1.25 * max(_r["share"] for _r in _rows)},
        width=620,
        height=330,
    )
    mo.vstack(
        [
            share_plot,
            mo.md("For each matrix of one layer: how many new numbers LoRA adds, for each frozen number. "
                  "Wide matrices such as the feed-forward ones get the smallest share."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = openpi_lora()
    mo.md(rf"""
    The rule in steps:

    1. Take one frozen matrix with $d$ rows and $k$ columns.
    2. Give it a matrix $A$ with $d$ rows and $r$ columns.
    3. Give it a matrix $B$ with $r$ rows and $k$ columns.
    4. Count $r\,(d + k)$ new numbers, times the copies of the matrix.
    5. Add all matrices of a layer, then multiply by the {_c["depth"]} layers.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    _c = openpi_lora()
    _g, _e = f"{layer_lora('gemma', 1):,}".replace(",", "{,}"), f"{layer_lora('expert', 1):,}".replace(",", "{,}")
    rank_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r_{\text{Gemma}} &= \note{ng}{\tangle{rg}},\quad r_{\text{expert}} = \note{ne}{\tangle{re}} \\"
                rf"N_{{\text{{LoRA}}}} &= {_c['depth']} \cdot (r_{{\text{{Gemma}}}} \cdot {_g} + r_{{\text{{expert}}}} \cdot {_e})"
                r"\end{aligned}"
            ),
            parameters={
                "rg": {"value": _c["gemma"]["rank"], "min_value": 1, "max_value": 128, "step": 1, "digits": 0, "color": MODEL},
                "re": {"value": _c["expert"]["rank"], "min_value": 1, "max_value": 128, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"ng": "rank of the notes on Gemma", "ne": "rank of the notes on the expert"},
            theme="light",
        )
    )
    return (rank_widget,)


@app.cell(hide_code=True)
def _(mo, rank_widget):
    _v = rank_widget.values
    _c = tree_counts()
    lora_now = model_lora("gemma", int(_v["rg"])) + model_lora("expert", int(_v["re"]))
    mo.vstack(
        [
            rank_widget,
            mo.md(rf"""
            Your ranks give {lora_now:,} LoRA weights: {model_lora("gemma", int(_v["rg"])):,} on Gemma 2B and
            {model_lora("expert", int(_v["re"])):,} on the expert.
            That is {100 * lora_now / _c["frozen"]:.2f} % of the {_c["frozen"]:,} frozen weights.
            """),
        ],
        gap=0.6,
    )
    return (lora_now,)


@app.cell(hide_code=True)
def _(mo):
    _c, _t = openpi_lora(), tree_counts()
    mo.md(rf"""
    The openpi code does exactly this. `LoRAConfig` holds the rank and `alpha` ([`lora.py`, lines 11 to 30](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/lora.py#L11-L30)).
    `Einsum` builds $A$ and $B$ by the shape rule (lines 46 to 52).
    The last axis of $A$ and the second last axis of $B$ become $r$.
    It adds the change times $\alpha / r$ (line 63). `alpha` equals the rank in both configs, so this scale is 1.
    `FeedForward` adds $x\,A\,B$ with no scale at all (lines 109 to 121 and 144 to 148).
    Our configs choose `gemma_2b_lora` and `gemma_300m_lora` ([`openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py), lines 98 to 99).

    Our measured count comes from the log of Slurm job 26307420. It lists {sum(1 for p, _, _ in measured()["tree"] if "lora" in p)} LoRA arrays.
    They hold {_t["lora"]:,} weights, exactly the formula at ranks {_c["gemma"]["rank"]} and {_c["expert"]["rank"]}.

    **Do.** Predict first, then drag to check:

    1. Double the rank of the expert. Does its count double?
    2. Set both ranks to 1. How many new numbers does one layer of Gemma get?
    3. Which matrix gets the largest share in the picture, and why?
    """)
    return


@app.cell(hide_code=True)
def _(lora_now, mo):
    _c = tree_counts()
    mo.md(rf"""
    **Observe.** The count grows in a straight line with each rank. Now: {lora_now:,} weights.
    The share of a matrix is $r/k + r/d$. A narrow side, such as the head size {openpi_lora()["head"]}, gives the largest share.
    At our ranks LoRA adds {100 * _c["lora"] / _c["frozen"]:.2f} % to the frozen weights.

    **Gap check.** A thin change can only point in $r$ directions per matrix. LoRA cannot learn a task that needs more directions ([LoRA](../post_training/02_lora.py), section 3).
    """)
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
    _c = openpi_lora()
    mo.md(rf"""
    ## 2. What the freeze filter freezes, and the memory it saves

    Which weights stay frozen? A filter decides by the name of each weight array.
    The name is a path, like a folder path on a computer: `PaliGemma/llm/layers/mlp/linear`.
    The rule: freeze a path when it contains `llm` and does not contain `lora`.
    So the base weights of Gemma 2B and of the expert freeze, the word table and the norms too.
    Everything else trains: the LoRA parts, the image encoder SigLIP under `PaliGemma/img`, and the small action and time layers.
    Why does this matter? Memory. Adam keeps two numbers for each trained weight (T3).
    A trained weight in float32 also needs its gradient. So it costs 4 numbers of {_c["bytes"]["f32"]} bytes.
    A frozen weight needs only itself, and the code stores it in bfloat16: {_c["bytes"]["bf16"]} bytes.

    **Analogy.** You can print the pages that you only read in small type. Pages you write on need room for pencil, eraser and notes.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, memory_widget, mo):
    _v = memory_widget.values
    _c = tree_counts()
    _cases = [("full fine-tune", memory_gb(_c["all"], 0, _v["b"], _v["f"], _v["e"])),
              ("our LoRA run", memory_gb(_c["trained"], _c["frozen"], _v["b"], _v["f"], _v["e"]))]
    _rows = [{"case": _name, "part": _part, "gb": _gb} for _name, _parts in _cases for _part, _gb in _parts.items()]
    memory_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 110,
            x: { label: "memory of the weights (GB)", grid: true },
            y: { label: null, domain: ["full fine-tune", "our LoRA run"] },
            color: { legend: true, domain: ["trained weights", "gradients", "Adam m and v", "frozen weights", "EMA copy"],
                     range: ["#246bce", "#75a7ff", "#a23b78", "#bbbbbb", "#b45b1b"] },
            marks: [ Plot.barX(rows, Plot.stackX({ x: "gb", y: "case", fill: "part" })), Plot.ruleX([0]) ],
        })
        """,
        variables={"rows": _rows},
        width=640,
        height=200,
    )
    mo.vstack(
        [
            memory_plot,
            mo.md("Memory for the weights of the whole model, in GB of $10^9$ bytes. "
                  "Top: every weight trains. Bottom: our run, with the measured counts of trained and frozen weights."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Join the names of each weight array with slashes into one path.
    2. Freeze the array when the path contains `llm` and not `lora`.
    3. Store each frozen array in bfloat16.
    4. Give each trained weight room for a gradient and two Adam numbers.
    5. Add up the bytes of all arrays.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    memory_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"M &= N_t\,(4 + \note{ne}{\tangle{e}})\,\note{nb}{\tangle{b}} + N_f\,(1 + \tangle{e})\,\note{nf}{\tangle{f}} \\"
                r"M_{\text{full}} &= (N_t + N_f)\,(4 + \tangle{e})\,\tangle{b}"
                r"\end{aligned}"
            ),
            parameters={
                "e": {"value": 0, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": MODEL},
                "b": {"value": 4, "min_value": 2, "max_value": 4, "step": 2, "digits": 0, "color": MODEL},
                "f": {"value": 2, "min_value": 1, "max_value": 4, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"ne": "EMA copies: 0 or 1", "nb": "bytes of a trained number", "nf": "bytes of a frozen number"},
            theme="light",
        )
    )
    return (memory_widget,)


@app.cell(hide_code=True)
def _(memory_widget, mo):
    _v = memory_widget.values
    _c = tree_counts()
    _lora = sum(memory_gb(_c["trained"], _c["frozen"], _v["b"], _v["f"], _v["e"]).values())
    _full = sum(memory_gb(_c["all"], 0, _v["b"], _v["f"], _v["e"]).values())
    memory_now = {"lora": _lora, "full": _full}
    mo.vstack(
        [
            memory_widget,
            mo.md(rf"""
            Our run has $N_t$ = {_c["trained"]:,} trained and $N_f$ = {_c["frozen"]:,} frozen weights.
            By the formula it needs {_lora:.1f} GB, a full fine-tune {_full:.1f} GB. That is {_full / _lora:.1f} times as much.
            """),
        ],
        gap=0.6,
    )
    return (memory_now,)


@app.cell(hide_code=True)
def _(mo):
    _c = tree_counts()
    mo.md(rf"""
    The openpi code does exactly this. `get_freeze_filter` builds the rule from two path patterns
    ([`pi0_config.py`, lines 88 to 117](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_config.py#L88-L117)).
    `PathRegex` joins the names with `/` and asks for a full match
    ([`nnx_utils.py`, lines 47 to 63](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/shared/nnx_utils.py#L47-L63)).
    The training script stores the frozen arrays in bfloat16. It gives Adam only the trained ones
    ([`train.py`, lines 103 to 111](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/scripts/train.py#L103-L111)).
    Our config passes this filter and switches the slow average copy (EMA) off
    ([`openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py), line 109).

    Our measured tree comes from the log of Slurm job 26307420.
    It prints {_c["frozen"]:,} weights in bfloat16: exactly the arrays that the rule freezes.
    It prints {_c["trained"]:,} weights in float32. Of these, {_c["lora"]:,} are LoRA weights and {_c["siglip"]:,} sit in SigLIP.
    The small action and time layers hold {_c["small"]:,}.
    So SigLIP makes up {100 * _c["siglip"] / _c["trained"]:.0f} % of what our run trains.

    **Do.** Predict first, then drag to check:

    1. Switch the EMA copy on with $e = 1$. Which bar grows more?
    2. Set the bytes of a trained number to 2. Does LoRA still save memory?
    3. Store the frozen weights in float32 with $f = 4$. How much does our run need now?
    """)
    return


@app.cell(hide_code=True)
def _(memory_now, memory_widget, mo):
    _c = tree_counts()
    _adam_saved = 2 * memory_widget.values["b"] * _c["frozen"] / 1e9
    mo.md(rf"""
    **Observe.** Our run needs {memory_now["lora"]:.1f} GB for its weights, the full fine-tune {memory_now["full"]:.1f} GB.
    Adam keeps m and v only for {100 * _c["trained"] / _c["all"]:.1f} % of the weights.
    That alone saves {_adam_saved:.1f} GB: {100 * _adam_saved / (memory_now["full"] - memory_now["lora"]):.0f} % of the saving.

    **Gap check.** These numbers cover the weights only. The activations of a batch need memory on top, and the filter leaves SigLIP free to change.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_freeze = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_freeze])
    return (check_freeze,)


@app.cell(hide_code=True)
def _(check_freeze, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_freeze.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = openpi_lora()
    mo.md(rf"""
    ## 3. How big is the first change?

    At the first training step, what does the model look like? It depends on how $A$ and $B$ start.
    The LoRA paper starts $B$ at zero, so the change $x\,A\,B$ starts at exactly zero (Hu et al., section 4.1).
    The code of openpi starts both $A$ and $B$ with small random numbers of spread {_c["init_std"]}.
    So our model starts a little away from the downloaded weights. How far?
    One output of $x\,A$ is a sum of $d$ independent terms, so its variances add (T4).
    The same holds again for $B$. The spread of one output of $x\,A\,B$ comes out as $\sigma^2 \sqrt{{r}}\,\lvert x \rvert$.

    **Analogy.** A new sticky note with a faint pencil mark. You can barely read it, but it is there.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, change_widget, mo):
    _v = change_widget.values
    _s = sample_first_change(int(_v["d"]), int(_v["r"]), float(_v["s"]))
    _rows = ([{"value": float(_x), "kind": "base output x W"} for _x in _s["base_values"]]
             + [{"value": float(_x), "kind": "first change x A B"} for _x in _s["lora_values"]])
    change_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "value of one output", domain: [-3.5, 3.5] },
            y: { label: "outputs", grid: true },
            color: { legend: true, domain: ["base output x W", "first change x A B"], range: ["#bbbbbb", "#b45b1b"] },
            marks: [
                Plot.rectY(rows, Plot.binX({ y: "count" }, { x: "value", fill: "kind", thresholds: 70,
                    domain: [-3.5, 3.5], mixBlendMode: "multiply" })),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _rows},
        width=620,
        height=260,
    )
    mo.vstack(
        [
            change_plot,
            mo.md(f"One seeded draw: {len(_s['base_values'])} outputs of the base layer (gray) and of the first LoRA change (orange). "
                  "The input has entries of size 1."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Fill $A$ and $B$ with random numbers of spread $\sigma$.
    2. One output of $x\,A$ is a sum of $d$ terms: its spread is $\sigma \lvert x \rvert$.
    3. One output of $x\,A\,B$ is a sum of $r$ such terms times $B$: spread $\sigma^2 \sqrt{r}\,\lvert x \rvert$.
    4. Compare with the base output $x\,W$: spread $\lvert x \rvert / \sqrt{d}$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    _c = openpi_lora()
    change_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\frac{\text{change}}{\text{base}} &= \note{ns}{\tangle{s}}^2 \cdot \sqrt{\note{nr}{\tangle{r}} \cdot \note{nd}{\tangle{d}}}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": _c["init_std"], "min_value": 0.002, "max_value": 0.2, "step": 0.002, "digits": 3,
                      "color": UNCERTAINTY},
                "r": {"value": _c["gemma"]["rank"], "min_value": 1, "max_value": 128, "step": 1, "digits": 0, "color": MODEL},
                "d": {"value": _c["gemma"]["width"], "min_value": 64, "max_value": 16_384, "step": 64, "digits": 0,
                      "color": DATA},
            },
            notes={"ns": "start spread of A and B", "nr": "rank", "nd": "inputs of the matrix"},
            theme="light",
        )
    )
    return (change_widget,)


@app.cell(hide_code=True)
def _(change_widget, mo):
    _v = change_widget.values
    change_now = first_change(int(_v["d"]), int(_v["r"]), float(_v["s"]))
    _s = sample_first_change(int(_v["d"]), int(_v["r"]), float(_v["s"]))
    mo.vstack(
        [
            change_widget,
            mo.md(rf"""
            The first change is {100 * change_now["ratio"]:.2f} % of the base output.
            The draw above gives {100 * _s["lora"] / _s["base"]:.2f} %. One draw scatters, because $x\,A$ holds only $r$ numbers.
            """),
        ],
        gap=0.6,
    )
    return (change_now,)


@app.cell(hide_code=True)
def _(mo):
    _c = openpi_lora()
    _q = first_change(_c["gemma"]["width"], _c["gemma"]["rank"], _c["init_std"])["ratio"]
    _e = first_change(_c["expert"]["width"], _c["expert"]["rank"], _c["init_std"])["ratio"]
    _down = first_change(_c["gemma"]["mlp"], _c["gemma"]["rank"], _c["init_std"])["ratio"]
    mo.md(rf"""
    The openpi code does exactly this. `LoRAConfig` sets the start of $A$ and $B$ to a normal draw of spread {_c["init_std"]}
    ([`lora.py`, line 20](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/lora.py#L20)).
    The downloaded weights hold no LoRA parts, so the loader keeps these random starts
    ([`weight_loaders.py`, line 54](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/weight_loaders.py#L54)).
    For the query matrix of Gemma 2B ($d$ = {_c["gemma"]["width"]:,}, $r$ = {_c["gemma"]["rank"]}) the first change is {100 * _q:.2f} % of a base output.
    For the expert ($d$ = {_c["expert"]["width"]:,}, $r$ = {_c["expert"]["rank"]}) it is {100 * _e:.2f} %: $r\,d$ is the same.
    For the down matrix of Gemma ($d$ = {_c["gemma"]["mlp"]:,}) it is {100 * _down:.2f} %.

    **Do.** Predict first, then drag to check:

    1. Make the rank 4 times larger. How much does the change grow?
    2. Halve the start spread. How much does the change shrink?
    3. Find a width $d$ at which the change reaches 5 %.
    """)
    return


@app.cell(hide_code=True)
def _(change_now, mo):
    mo.md(rf"""
    **Observe.** Now the first change is {100 * change_now["ratio"]:.2f} % of the base output.
    The spread enters squared, the rank and the width only as a square root.
    So the start spread is the strongest knob.

    **Gap check.** The real base weights are trained, not lecun-sized, and the inputs come out of a norm. The percentages give the size, not the exact value.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_change = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_change])
    return (check_change,)


@app.cell(hide_code=True)
def _(check_change, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_change.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the LoRA count of one matrix": mo.md(r"""
            Why $r\,(d + k)$? The weight has the shape (copies, $d$, $k$).
            The shape rule replaces the last axis of $A$ and the second last axis of $B$ with $r$.
            So $A$ has the shape (copies, $d$, $r$) and $B$ has (copies, $r$, $k$) (T2).
            Together they hold copies $\cdot\, r\,(d + k)$ numbers.
            The test `test_shape_rule_counts_match_numpy_arrays_and_the_log` builds such arrays and counts the logged ones.
            """),
            "Derivation: 16 bytes for each trained weight": mo.md(rf"""
            Why four numbers? Training keeps the weight itself. The backward pass makes one gradient for it.
            Adam keeps the running averages $m$ and $v$ (T3). Each is a float32 number of {openpi_lora()["bytes"]["f32"]} bytes.
            A frozen weight gets no gradient and no Adam numbers, and the code stores it in bfloat16: {openpi_lora()["bytes"]["bf16"]} bytes.
            The test `test_memory_formula_matches_a_byte_count` adds up the bytes array by array.
            The test `test_freeze_filter_matches_the_logged_dtypes` checks that the rule freezes exactly the bfloat16 arrays.
            """),
            "Derivation: the spread of the first change": mo.md(r"""
            Why add variances? One output of $y = x\,A$ is $\sum_i x_i A_{ij}$: $d$ independent terms (T4).
            Each term has the variance $x_i^2 \sigma^2$, so $y_j$ has the variance $\sigma^2 \lvert x \rvert^2$.
            One output of $y\,B$ is $\sum_j y_j B_{jl}$: $r$ terms with the variance $y_j^2 \sigma^2$.
            On average this gives $\sigma^4\, r\, \lvert x \rvert^2$. The spread is the square root: $\sigma^2 \sqrt{r}\,\lvert x \rvert$.
            With entries of size 1, $\lvert x \rvert = \sqrt{d}$, and the base output $x\,W$ has the spread 1.
            The test `test_first_change_matches_monte_carlo` checks both spreads with 20,000 draws.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = tree_counts()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A friend says: "Our LoRA run trains only {100 * _c["lora"] / _c["frozen"]:.1f} % of pi0.5."
            What is right, and what is missing? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The LoRA parts are {_c["lora"]:,} weights: {100 * _c["lora"] / _c["frozen"]:.1f} % of the frozen weights.
            But the filter freezes only paths with `llm`. SigLIP ({_c["siglip"]:,}) and the small layers ({_c["small"]:,}) train in full.
            So the run trains {_c["trained"]:,} weights: {100 * _c["trained"] / _c["all"]:.1f} % of the model.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and its rule in steps.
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
