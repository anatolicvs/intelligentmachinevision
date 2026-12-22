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
def openpi_sizes():
    """The sizes of pi0.5 in openpi at commit 215abfb (paths under src/openpi/ unless named).

    models/gemma.py lines 69 to 108: gemma_300m(_lora) width 1024, mlp 4096; gemma_2b(_lora) width 2048, mlp 16,384;
    both 18 layers, 8 heads, 1 key-value head, head size 256. gemma.py line 41: a word table of 257,152 rows.
    models/pi0.py line 84: SigLIP So400m/14, so tiles of 14 x 14 pixels. models/model.py line 47: images of 224 x 224.
    models/pi0_config.py line 39: at most 200 prompt tokens for pi0.5; line 25: 32 numbers in each action;
    line 26: a chunk of 50 actions for pi0 by default.
    models/pi0.py line 222: sample_actions takes 10 steps unless told otherwise (openpi serves with the default).
    real2sim2real/policy/openpi_r2s.py line 56: three image slots; line 76: 11 action numbers of the TidyBot;
    line 97: a chunk of 10 actions.
    """
    return {
        "image": 224, "patch": 14, "slots": 3, "max_words": 200, "horizon": 10, "action_dim": 32, "robot_dims": 11,
        "steps": 10, "pi0_horizon": 50,
        "vocab": 257_152, "bins": 256, "cameras": 2,
        "gemma": {"width": 2048, "depth": 18, "mlp": 16_384, "heads": 8, "kv_heads": 1, "head": 256},
        "expert": {"width": 1024, "depth": 18, "mlp": 4096, "heads": 8, "kv_heads": 1, "head": 256},
    }


@app.function
def measured():
    """Numbers printed by openpi scripts/train.py in the Slurm job 26307420 log (pi0.5 LoRA, four seeds, same prints).

    batch_*: the shapes of the first training batch ("Initialized data loader"). siglip_positions: the shape of
    PaliGemma/img/pos_embedding. llm_base: the frozen arrays under PaliGemma/llm ("Initialized train state"), with
    their shapes; a name with a part ending in "_1" belongs to the action expert (gemma.py, function _name).
    siglip_weights: the sum over the 23 arrays under PaliGemma/img. lora_weights: the sum over the 20 LoRA arrays
    under PaliGemma/llm. all_weights: the sum over all 71 arrays.
    """
    return {
        "batch_image": (32, 224, 224, 3), "image_slots": 3, "batch_prompt": (32, 200), "batch_actions": (32, 10, 32),
        "siglip_positions": (1, 256, 1152),
        "llm_base": (
            ("embedder/input_embedding", (257_152, 2048)),
            ("final_norm/scale", (2048,)),
            ("final_norm_1/Dense_0/bias", (3072,)),
            ("final_norm_1/Dense_0/kernel", (1024, 3072)),
            ("layers/attn/attn_vec_einsum/w", (18, 8, 256, 2048)),
            ("layers/attn/attn_vec_einsum_1/w", (18, 8, 256, 1024)),
            ("layers/attn/kv_einsum/w", (18, 2, 1, 2048, 256)),
            ("layers/attn/kv_einsum_1/w", (18, 2, 1, 1024, 256)),
            ("layers/attn/q_einsum/w", (18, 8, 2048, 256)),
            ("layers/attn/q_einsum_1/w", (18, 8, 1024, 256)),
            ("layers/mlp/gating_einsum", (18, 2, 2048, 16_384)),
            ("layers/mlp/linear", (18, 16_384, 2048)),
            ("layers/mlp_1/gating_einsum", (18, 2, 1024, 4096)),
            ("layers/mlp_1/linear", (18, 4096, 1024)),
            ("layers/pre_attention_norm/scale", (18, 2048)),
            ("layers/pre_attention_norm_1/Dense_0/bias", (18, 3072)),
            ("layers/pre_attention_norm_1/Dense_0/kernel", (18, 1024, 3072)),
            ("layers/pre_ffw_norm/scale", (18, 2048)),
            ("layers/pre_ffw_norm_1/Dense_0/bias", (18, 3072)),
            ("layers/pre_ffw_norm_1/Dense_0/kernel", (18, 1024, 3072)),
        ),
        "siglip_weights": 414_803_696,
        "lora_weights": 49_987_584,
        "all_weights": 3_403_421_456,
    }


@app.function
def logged_weights(expert):
    """Sum of the logged frozen arrays of Gemma (expert=False) or of the action expert (expert=True)."""
    total = 0
    for name, shape in measured()["llm_base"]:
        is_expert = any(part.endswith("_1") for part in name.split("/"))
        if is_expert == expert:
            total += math.prod(shape)
    return total


@app.function
def tokens_per_image(size, patch):
    """Image tokens of one picture. SigLIP cuts it with a convolution of stride `patch` and no padding
    (siglip.py, lines 216 to 226), so floor(size / patch) tiles fit in each row and in each column."""
    return (size // patch) ** 2


@app.function
def token_parts(cameras, size, patch, words, horizon):
    """The token list of one pi0.5 input, in the order of pi0.py embed_prefix and embed_suffix (lines 106 to 186).

    Returns (part, count, valid, group). All three image slots run; a slot without a camera is padding.
    The prompt is padded to 200 tokens. Group 0: images and words (ar_mask False); group 1: the actions."""
    s = openpi_sizes()
    n = tokens_per_image(size, patch)
    words = min(words, s["max_words"])
    parts = [(name, n, k < cameras, 0) for k, name in enumerate(["base camera", "wrist camera", "third slot"])]
    parts += [("words and state", words, True, 0), ("word padding", s["max_words"] - words, False, 0),
              ("actions", horizon, True, 1)]
    return parts


@app.function
def count_tokens(cameras, size, patch, words, horizon):
    """Totals of token_parts: all tokens, real (valid) tokens, valid prefix tokens P and action tokens H."""
    parts = token_parts(cameras, size, patch, words, horizon)
    prefix = sum(n for _, n, v, g in parts if v and g == 0)
    return {"all": sum(n for _, n, _, _ in parts), "valid": sum(n for _, n, v, _ in parts if v),
            "prefix": prefix, "actions": horizon, "per_image": tokens_per_image(size, patch)}


@app.function
def block_mask(parts):
    """Who reads whom over all tokens, by the block rule: token i reads token j when both are real tokens and
    the group number of j is not larger than the group number of i."""
    valid = np.concatenate([np.full(n, v, dtype=bool) for _, n, v, _ in parts])
    group = np.concatenate([np.full(n, g) for _, n, _, g in parts])
    return (group[None, :] <= group[:, None]) & valid[None, :] & valid[:, None]


@app.function
def cumsum_mask(input_mask, ar_mask):
    """make_attn_mask of pi0.py (lines 19 to 44) in NumPy, for one example: i reads j when cumsum(ar)[j] <= cumsum(ar)[i]."""
    cumsum = np.cumsum(np.asarray(ar_mask, dtype=int))
    valid = np.asarray(input_mask, dtype=bool)
    return (cumsum[None, :] <= cumsum[:, None]) & valid[None, :] & valid[:, None]


@app.function
def read_pairs(prefix, horizon):
    """Allowed (reader, read) pairs among the real tokens. The prefix reads itself: P^2 pairs.
    Each action token reads all P + H real tokens: H (P + H) pairs."""
    own, added = prefix * prefix, horizon * (prefix + horizon)
    return {"prefix": own, "actions": added, "total": own + added, "share": added / (own + added),
            "full_rerun": (prefix + horizon) ** 2, "cached_step": added}


@app.function
def layer_weights(width, mlp, heads=8, kv_heads=1, head=256):
    """Weights of the big matrices of one layer, from the shapes in gemma.py and lora.py.

    q_einsum (heads, width, head), kv_einsum (2, kv_heads, width, head), attn_vec_einsum (heads, head, width),
    gating_einsum (2, width, mlp) and linear (mlp, width). Norms are left out."""
    attention = heads * width * head + 2 * kv_heads * width * head + heads * head * width
    ffn = 2 * width * mlp + mlp * width
    return {"attention": attention, "ffn": ffn, "layer": attention + ffn}


@app.function
def transformer_weights(width, mlp, depth, heads=8, kv_heads=1, head=256):
    """depth times the big matrices of one layer (layer_weights)."""
    return depth * layer_weights(width, mlp, heads, kv_heads, head)["layer"]


@app.function
def outside_formula(kind):
    """Weights that transformer_weights leaves out, from the shapes of gemma.py.

    Gemma: the word table (vocab x width, line 142) and 2 norm scales per layer plus a final one (line 121).
    Expert of pi0.5: 2 adaptive norms per layer plus a final one, each a dense layer from width to 3 x width
    with a bias (lines 127 to 128)."""
    s = openpi_sizes()
    if kind == "gemma":
        g = s["gemma"]
        return s["vocab"] * g["width"] + (2 * g["depth"] + 1) * g["width"]
    e = s["expert"]
    return (2 * e["depth"] + 1) * (e["width"] * 3 * e["width"] + 3 * e["width"])


@app.function
def shared_attention(x_pre, x_act, w_pre, w_act, allowed):
    """One attention step of two transformers that share attention, with one head (gemma.py, lines 172 to 249).

    Each group projects its own tokens with its own weights (dicts with q, k, v of shape (D, h) and o of shape
    (h, D)). The scores run over the joined list of P + H tokens, with the mask `allowed` (True = may read).
    Returns the outputs of the prefix and of the actions."""
    q = np.vstack([x_pre @ w_pre["q"], x_act @ w_act["q"]])
    k = np.vstack([x_pre @ w_pre["k"], x_act @ w_act["k"]])
    v = np.vstack([x_pre @ w_pre["v"], x_act @ w_act["v"]])
    scores = np.where(allowed, q @ k.T / math.sqrt(q.shape[1]), -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    out = weights @ v
    p = len(x_pre)
    return out[:p] @ w_pre["o"], out[p:] @ w_act["o"]


@app.function
def cached_action_step(x_pre, x_act, w_pre, w_act):
    """The same action outputs as shared_attention, the way sample_actions runs them (pi0.py, lines 233 to 271):
    keys and values of the prefix come from a pass over the prefix alone, and only the actions are new."""
    k_pre, v_pre = x_pre @ w_pre["k"], x_pre @ w_pre["v"]
    q = x_act @ w_act["q"]
    k = np.vstack([k_pre, x_act @ w_act["k"]])
    v = np.vstack([v_pre, x_act @ w_act["v"]])
    scores = q @ k.T / math.sqrt(q.shape[1])
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return (weights @ v) @ w_act["o"]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How many tokens does pi0.5 make from one 224 x 224 picture, and why?",
         "256. SigLIP cuts the picture into tiles of 14 x 14 pixels: 16 rows of 16 tiles."),
        ("The TidyBot has two cameras, but pi0.5 has three image slots. What fills the third one?",
         "A black (zero) image. Its mask is False, so no token reads its 256 tokens."),
        ("What do the two transformers of pi0.5 share, and what do they keep apart?",
         "They share one attention over the joined token list. Each keeps its own weights: Gemma 2B for images "
         "and words, the action expert for the action tokens."),
        ("Why may the images and words never read the action tokens?",
         "The action tokens change at each of the 10 sampling steps. Because the prefix never reads them, its keys "
         "and values are computed once and reused."),
        ("Which formula counts the big matrices of one layer?",
         "Attention D h (2N + 2K) plus feed-forward 3 D F. For the expert: 17,301,504 per layer, 311,427,072 for 18 layers."),
        ("Which weights does the layer formula leave out?",
         "The word table and the norms of Gemma, the adaptive norms of the expert, and the SigLIP image encoder."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Tokens read what the mask allows",
         "In attention, a token mixes the values of exactly those tokens that its row of the mask allows."),
        ("T2", "A grid: rows times columns",
         "A grid with n rows and n columns has n times n cells."),
        ("T3", "An array holds its shape product",
         "An array of shape (a, b, c) holds a times b times c numbers."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Count the tokens", ["T2"]),
        ("M", "The mask: who reads whom", ["T1", "C"]),
        ("K", "Prefix computed once, reused", ["M"]),
        ("S", "Sizes of the two transformers", ["T3"]),
        ("G", "pi0.5 in one picture", ["K", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    e = openpi_sizes()["expert"]
    grow = layer_weights(e["width"], 2 * e["mlp"])["layer"] / layer_weights(e["width"], e["mlp"])["layer"]
    return [
        ("footing", "The mask hides one key from a query. What does that key add to the output of this query?",
         "Nothing", ["Its value at half weight", "Its value, one layer later"],
         "A hidden key gets the weight 0 in the softmax, so its value adds nothing. "
         "If this was new, read [attention](../learning/05_attention.py), section 1."),
        ("footing", "An array has the shape (8, 1024, 256). How many numbers does it hold?",
         "2,097,152", ["1,288", "8,192", "262,144"],
         "Multiply the sizes: 8 x 1024 x 256 = 2,097,152 (T3). The trap is to add the sizes: 1,288. "
         "If this was new, read [LoRA](../post_training/02_lora.py), section 1."),
        ("footing", "What does pi0.5 give back for one moment of the robot?",
         "A chunk of several future actions", ["One action for the next tick", "A sentence that names the action"],
         f"pi0.5 answers with a chunk: here {openpi_sizes()['horizon']} actions at once. "
         "If this was new, read [pi0 as a flow policy](../vla/01_pi0_flow_policy.py), section 1."),
        (1, "A 224 x 224 picture is cut into tiles of 14 x 14 pixels. How many image tokens does it give?",
         "256", ["16", "3,136", "50,176"],
         "224 / 14 = 16 tiles in a row and 16 rows: 16 x 16 = 256 (T2). The answer 16 counts one row only; "
         "50,176 counts pixels."),
        (1, "The TidyBot sends two camera pictures. How many image tokens can the other tokens read?",
         "512", ["768", "256", "1,024"],
         "Three slots of 256 tokens sit in the list, 768 in all. The third slot is a zero image with mask False, "
         "so only 2 x 256 = 512 can be read."),
        (2, "The action tokens change at each sampling step. Which tokens must run through the network again?",
         "Only the action tokens", ["All image, word and action tokens", "Only the image and word tokens"],
         "The images and words never read the actions, so their keys and values stay the same. "
         "sample_actions stores them once and runs only the actions at each step."),
        (2, "Take one image token and one action token. Who can read whom?",
         "The action token reads the image token", ["The image token reads the action token",
                                                    "Both read each other", "Neither reads the other"],
         "The image token has group number 0, the action token 1. A token reads numbers up to its own."),
        (3, "You double the feed-forward size F of the expert and keep the rest. How do the weights of a layer change?",
         f"They grow {grow:.2f} times", ["They grow 2.00 times", "They grow 4.00 times"],
         "Only the feed-forward part 3 D F doubles. The attention part D h (2N + 2K) stays, so the layer grows "
         f"less than 2 times: {grow:.2f}."),
        (3, "Which part of one Gemma 2B layer holds most of its weights?",
         "The feed-forward part", ["The attention part", "Both parts hold the same"],
         "Feed-forward: 3 x 2048 x 16,384 = 100,663,296. Attention: 2048 x 256 x 18 = 9,437,184."),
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
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1210 388" width="100%" style="max-width:1210px;height:auto" role="img" aria-labelledby="r2s61-pi05-title r2s61-pi05-desc">
<title id="r2s61-pi05-title">pi0.5 in one picture</title>
<desc id="r2s61-pi05-desc">Two camera images and the instruction become tokens. Gemma 2B reads them. The action expert reads Gemma's work through shared attention and writes an action chunk of 10 steps.</desc>
<defs><marker id="r2s61-pi05-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect width="100%" height="100%" fill="#ffffff"/>
<rect x="505.0" y="24" width="440.0" height="340.0" rx="16" fill="none" stroke="#1b1b1b" stroke-width="2.5" stroke-dasharray="9 7"/>
<text x="725.0" y="116.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="27" font-weight="700" fill="#1b1b1b" text-anchor="middle">Shared attention</text>
<g transform="translate(691.0 42) scale(0.8636)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="739.0" y="67" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" fill="#1b1b1b">runs on a GPU</text>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s61-pi05-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s61-pi05-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s61-pi05-head)"/>
<line x1="905.0" y1="210.0" x2="1031.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s61-pi05-head)"/>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M10 32 H32 L40 20 H60 L68 32 H90 V82 H10 Z"/><circle cx="50" cy="56" r="17" fill="#db6a2a"/><circle cx="50" cy="56" r="7"/><path d="M76 42 H82" stroke-width="4"/></g></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Inputs</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">2 images, text</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><circle cx="18" cy="24" r="6" fill="#fff"/><path d="M32 24 H86"/><circle cx="18" cy="50" r="6" fill="#fff"/><path d="M32 50 H72"/><circle cx="18" cy="76" r="6" fill="#fff"/><path d="M32 76 H80"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Tokens</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">256 per image</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g stroke="#fff" stroke-width="3" stroke-linecap="round"><line x1="16" y1="26" x2="50" y2="16"/><line x1="16" y1="26" x2="50" y2="38"/><line x1="16" y1="26" x2="50" y2="62"/><line x1="16" y1="26" x2="50" y2="84"/><line x1="16" y1="50" x2="50" y2="16"/><line x1="16" y1="50" x2="50" y2="38"/><line x1="16" y1="50" x2="50" y2="62"/><line x1="16" y1="50" x2="50" y2="84"/><line x1="16" y1="74" x2="50" y2="16"/><line x1="16" y1="74" x2="50" y2="38"/><line x1="16" y1="74" x2="50" y2="62"/><line x1="16" y1="74" x2="50" y2="84"/><line x1="50" y1="16" x2="84" y2="36"/><line x1="50" y1="16" x2="84" y2="64"/><line x1="50" y1="38" x2="84" y2="36"/><line x1="50" y1="38" x2="84" y2="64"/><line x1="50" y1="62" x2="84" y2="36"/><line x1="50" y1="62" x2="84" y2="64"/><line x1="50" y1="84" x2="84" y2="36"/><line x1="50" y1="84" x2="84" y2="64"/></g><g fill="#fff"><circle cx="16" cy="26" r="8"/><circle cx="16" cy="50" r="8"/><circle cx="16" cy="74" r="8"/><circle cx="50" cy="16" r="8"/><circle cx="50" cy="38" r="8"/><circle cx="50" cy="62" r="8"/><circle cx="50" cy="84" r="8"/><circle cx="84" cy="36" r="8"/><circle cx="84" cy="64" r="8"/></g></g>
<g transform="translate(641.0 230.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Gemma 2B</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">looks and reads</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 90 H62 M24 90 V80 H52 V90"/><path d="M38 80 V66 L26 38 L66 20"/><circle cx="38" cy="66" r="6" fill="#fff"/><circle cx="26" cy="38" r="6" fill="#fff"/><path d="M66 20 L76 16 M84 6 L74 10 L80 26 L90 22"/></g></g>
<g transform="translate(881.0 230.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Action expert</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">writes the chunk</text>
<rect x="1035.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1051.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-linecap="round"><path d="M12 88 C30 88 32 60 50 58 S70 30 90 28" stroke-width="3" opacity=".7"/><path d="M12 80 C28 80 28 52 46 50 S66 22 88 20" stroke-width="5" stroke-dasharray="9 7"/><circle cx="12" cy="80" r="7" fill="#fff"/><circle cx="46" cy="50" r="7" fill="#fff"/><circle cx="88" cy="20" r="7" fill="#fff"/></g></g>
<text x="1085" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Action chunk</text>
<text x="1085" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">10 steps</text>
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
    assert flows.svg("61_pi05_picture") == flow_svg()


@app.function
def test_token_counts_match_the_logged_batch():
    # The config numbers against the shapes that the training job printed.
    s, m = openpi_sizes(), measured()
    assert tokens_per_image(s["image"], s["patch"]) == m["siglip_positions"][1] == 256
    assert m["batch_image"][1:3] == (s["image"], s["image"]) and m["image_slots"] == s["slots"]
    assert m["batch_prompt"][1] == s["max_words"]
    assert m["batch_actions"][1:] == (s["horizon"], s["action_dim"])
    c = count_tokens(s["cameras"], s["image"], s["patch"], 60, s["horizon"])
    assert c["all"] == s["slots"] * 256 + s["max_words"] + s["horizon"] == 978
    assert c["valid"] == 2 * 256 + 60 + 10
    # A brute-force tile count: the top-left corners of all whole tiles inside the picture.
    for size, patch in [(224, 14), (224, 16), (230, 14)]:
        corners = sum(1 for y in range(0, size, patch) for x in range(0, size, patch)
                      if y + patch <= size and x + patch <= size)
        assert corners == tokens_per_image(size, patch)


@app.function
def test_cumsum_mask_equals_the_block_rule():
    # make_attn_mask with the ar_mask of pi0.py (prefix all False, actions True then False) against the block rule,
    # with padding in the third image slot and after the words.
    for cameras, words, horizon in [(2, 37, 10), (3, 200, 4), (1, 0, 1)]:
        parts = token_parts(cameras, 56, 14, words, horizon)  # 16 tokens per image keep the test small
        input_mask = np.concatenate([np.full(n, v, dtype=bool) for _, n, v, _ in parts])
        ar = [False] * (len(input_mask) - horizon) + [True] + [False] * (horizon - 1)
        assert np.array_equal(cumsum_mask(input_mask, ar), block_mask(parts))
        prefix = count_tokens(cameras, 56, 14, words, horizon)["prefix"]
        assert int(block_mask(parts).sum()) == read_pairs(prefix, horizon)["total"]


@app.function
def test_the_prefix_never_reads_the_actions_so_the_cache_is_exact():
    # Two groups with their own weights and widths share one attention. Changing the action tokens leaves the
    # prefix output unchanged, and the cached step of sample_actions gives the same action outputs as one full pass.
    rng = np.random.default_rng(5)
    p, h, d1, d2, dh = 7, 4, 8, 5, 3
    w_pre = {k: rng.normal(size=(d1, dh)) for k in "qkv"} | {"o": rng.normal(size=(dh, d1))}
    w_act = {k: rng.normal(size=(d2, dh)) for k in "qkv"} | {"o": rng.normal(size=(dh, d2))}
    allowed = cumsum_mask(np.ones(p + h, dtype=bool), [False] * p + [True] + [False] * (h - 1))
    x_pre = rng.normal(size=(p, d1))
    first = shared_attention(x_pre, rng.normal(size=(h, d2)), w_pre, w_act, allowed)
    x_act = rng.normal(size=(h, d2))
    second = shared_attention(x_pre, x_act, w_pre, w_act, allowed)
    assert np.allclose(first[0], second[0], atol=1e-12)
    assert np.allclose(second[1], cached_action_step(x_pre, x_act, w_pre, w_act), atol=1e-12)


@app.function
def test_layer_formula_matches_the_comment_and_the_log():
    # The expert: the formula gives 311,427,072, the "311M params" comment of gemma.py (line 70).
    s = openpi_sizes()
    g, e = s["gemma"], s["expert"]
    expert = transformer_weights(e["width"], e["mlp"], e["depth"])
    assert expert == 311_427_072 and round(expert / 1e6) == 311
    # Explicit shapes of one layer, as gemma.py declares them, counted without the formula.
    for c in (g, e):
        shapes = [(8, c["width"], 256), (2, 1, c["width"], 256), (8, 256, c["width"]), (2, c["width"], c["mlp"]),
                  (c["mlp"], c["width"])]
        assert layer_weights(c["width"], c["mlp"])["layer"] == sum(math.prod(x) for x in shapes)
    # Formula plus what it leaves out equals the logged arrays.
    assert transformer_weights(g["width"], g["mlp"], g["depth"]) + outside_formula("gemma") == logged_weights(False)
    assert expert + outside_formula("expert") == logged_weights(True) == 427_932_672
    # The parts of the whole model: Gemma, expert, their LoRA parts, SigLIP and the small projections outside PaliGemma.
    m = measured()
    rest = m["all_weights"] - logged_weights(False) - logged_weights(True) - m["siglip_weights"] - m["lora_weights"]
    assert rest == 2_165_792
    # action_in_proj (32 -> 1024), action_out_proj (1024 -> 32), time_mlp_in and time_mlp_out (1024 -> 1024), with biases.
    assert rest == (32 * 1024 + 1024) + (1024 * 32 + 32) + 2 * (1024 * 1024 + 1024)


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards().
    assert tokens_per_image(224, 14) == 256 and 224 // 14 == 16 and 224 * 14 == 3136 and 224 * 224 == 50_176
    assert count_tokens(2, 224, 14, 50, 10)["prefix"] - 50 == 512 and 3 * 256 == 768
    assert math.prod((8, 1024, 256)) == 2_097_152 and 8 + 1024 + 256 == 1288
    e = openpi_sizes()["expert"]
    grow = layer_weights(e["width"], 2 * e["mlp"])["layer"] / layer_weights(e["width"], e["mlp"])["layer"]
    assert abs(grow - 1.7273) < 1e-4
    g = layer_weights(2048, 16_384)
    assert g["ffn"] == 100_663_296 and g["attention"] == 9_437_184 and g["ffn"] > g["attention"]
    # The mask: an action token (group 1) reads an image token (group 0), not the other way.
    parts = token_parts(1, 28, 14, 0, 1)
    mask = block_mask(parts)
    assert mask[-1, 0] and not mask[0, -1]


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

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    # Counts of inputs are data; sizes of the network (patch, widths, depth, horizon) are model numbers.
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    _s = openpi_sizes()
    mo.vstack(
        [
            mo.md(rf"""
            # pi0.5 in one picture: a model that sees and reads, and an expert for motion

            **Analogy.** A restaurant kitchen has a chef and a helper. The chef reads the order and looks around the kitchen.
            The helper has fast hands and does the cutting. The helper reads the chef's notes again and again.
            The chef never waits for the helper.

            Our TidyBot robot must move an object on a table, for example "put the tea tin in the goal area".
            At each moment it has {_s["cameras"]} camera pictures, its state and this sentence.
            The state is the pose of the base, the arm joint angles and the gripper.
            It must answer with its next {_s["horizon"]} actions.
            In our pipeline, the network pi0.5 gives this answer. It has two parts: the chef and the helper.
            """),
            mo.Html(flow_svg()),
            mo.md(rf"""
            Read the picture from left to right: inputs become tokens, Gemma 2B reads them, the action expert writes the chunk.
            The dashed frame marks the two parts that share one attention.

            | Where this idea lives in the repository | File |
            |---|---|
            | Our pi0.5 settings: cameras, chunk, LoRA, freeze filter | [`real2sim2real/policy/openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py) |
            | The loop that asks the policy for chunks | [`real2sim2real/policy/rollout.py`](../../real2sim2real/policy/rollout.py) |
            | The demonstrations as a training set | [`real2sim2real/policy/to_lerobot.py`](../../real2sim2real/policy/to_lerobot.py) |
            | The model in openpi: tokens, mask, sampling | [`pi0.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py) |
            | The two transformers and their sizes | [`gemma.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py) |
            | The paper: Physical Intelligence (2025), section IV | [arXiv 2504.16054](https://arxiv.org/abs/2504.16054) |

            | Notebooks that go deeper | What they add |
            |---|---|
            | [pi0 as a flow policy](../vla/01_pi0_flow_policy.py) | how the action expert turns noise into actions |
            | [pi0.5 and knowledge insulation](../vla/03_pi05_knowledge_insulation.py) | the time in the norms, the state as words |
            | [Attention](../learning/05_attention.py) | how one token reads the others |
            | [Flow matching for a chunk](62_flow_matching_chunk.py) | the {_s["steps"]} steps from noise to a chunk |
            | [LoRA: small extra parts](63_lora_small_parts.py) | how we train this big model |
            | [From recorded episodes to a training set](60_lerobot_dataset.py) | the scale and the bins of the state |
            | [The closed loop](64_closed_loop_rollout.py) | how the robot asks for chunks and uses them |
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
    _s = openpi_sizes()
    _n = tokens_per_image(_s["image"], _s["patch"])
    mo.md(rf"""
    ## 1. Counting the tokens

    A network cannot look at a picture the way you do. It reads a list of tokens.
    A token is one small piece of the input, stored as a list of numbers.
    So the first question is: how many tokens does one moment of the robot make?
    A picture becomes tokens when you cut it into square tiles, like a grid (T2).
    Each tile becomes one token. Each word piece of the sentence becomes one token, too.
    The robot state becomes words as well. The code scales each state number and writes it as a whole number: its bin among {_s["bins"]}.
    Each of the {_s["horizon"]} future actions gets one token.

    **Analogy.** A jigsaw puzzle cuts one picture into many small pieces.
    Here each {_s["image"]} by {_s["image"]} picture becomes {_n} pieces of {_s["patch"]} by {_s["patch"]} pixels.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tokens):
    _v = tokens.values
    _parts = token_parts(int(_v["c"]), int(_v["S"]), int(_v["p"]), int(_v["L"]), int(_v["H"]))
    _kind = {"base camera": "picture", "wrist camera": "picture", "third slot": "picture",
             "words and state": "words and state", "word padding": "words and state", "actions": "actions"}
    _rows, _x = [], 0
    for _name, _n, _valid, _ in _parts:
        _rows.append({"x1": _x, "x2": _x + _n, "part": _kind[_name] if _valid else "padding", "label": f"{_n}"})
        _x += _n
    token_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 20, marginRight: 20,
            x: { label: "position in the token list", grid: true },
            y: { axis: null, domain: [0, 1] },
            color: { legend: true, domain: ["picture", "words and state", "actions", "padding"],
                     range: ["#147a68", "#6f5cbd", "#246bce", "#cccccc"] },
            marks: [
                Plot.rect(rows, { x1: "x1", x2: "x2", y1: 0, y2: 1, fill: "part", stroke: "white", strokeWidth: 2 }),
                Plot.text(rows.filter(d => d.x2 - d.x1 >= 40), { x: d => (d.x1 + d.x2) / 2, y: 0.5, text: "label",
                    fill: "white", fontSize: 13, fontWeight: "bold" }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=640,
        height=150,
    )
    mo.vstack(
        [
            token_plot,
            mo.md("The token list of one moment, from left to right. Each block is one part; the number is its token count. "
                  "Gray blocks are padding: an empty camera slot and the unused end of the sentence."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _s = openpi_sizes()
    mo.md(rf"""
    The rule in steps:

    1. Cut each camera picture into tiles of {_s["patch"]} by {_s["patch"]} pixels.
    2. Turn each tile into one token: {tokens_per_image(_s["image"], _s["patch"])} tokens per picture.
    3. Add one token for each word piece of the sentence and of the state.
    4. Add one token for each action of the chunk.
    5. Mark the tokens without real input as padding.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    _s = openpi_sizes()
    tokens = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{per picture} &= \left\lfloor \note{ns}{\tangle{S}} / \note{np}{\tangle{p}} \right\rfloor^2 \\"
                r"\text{real tokens} &= \note{nc}{\tangle{c}} \cdot \text{per picture}"
                r" + \note{nl}{\tangle{L}} + \note{nh}{\tangle{H}}"
                r"\end{aligned}"
            ),
            parameters={
                "S": {"value": _s["image"], "min_value": 112, "max_value": 448, "step": 14, "digits": 0, "color": DATA},
                "p": {"value": _s["patch"], "min_value": 8, "max_value": 32, "step": 1, "digits": 0, "color": MODEL},
                "c": {"value": _s["cameras"], "min_value": 1, "max_value": _s["slots"], "step": 1, "digits": 0, "color": DATA},
                "L": {"value": 60, "min_value": 0, "max_value": _s["max_words"], "step": 1, "digits": 0, "color": DATA},
                "H": {"value": _s["horizon"], "min_value": 1, "max_value": 50, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "ns": "picture side in pixels",
                "np": "tile side in pixels",
                "nc": "cameras with a picture",
                "nl": "word tokens",
                "nh": "actions in a chunk",
            },
            theme="light",
        )
    )
    return (tokens,)


@app.cell(hide_code=True)
def _(mo, tokens):
    _v = tokens.values
    count = count_tokens(int(_v["c"]), int(_v["S"]), int(_v["p"]), int(_v["L"]), int(_v["H"]))
    mo.vstack(
        [
            tokens,
            mo.md(
                rf"""
                One picture gives ${count["per_image"]}$ tokens. The list holds {count["all"]:,} tokens, and {count["valid"]:,} of them are real.
                The pictures and words make the first part, the prefix: {count["prefix"]:,} real tokens.
                """
            ),
        ],
        gap=0.6,
    )
    return (count,)


@app.cell(hide_code=True)
def _(mo):
    _s, _m = openpi_sizes(), measured()
    mo.md(rf"""
    Our code does exactly this. The model always has {_s["slots"]} image slots.
    `R2SInputs` puts the room camera and the wrist camera into the first two.
    It fills the third slot with a black image and marks it as padding
    ([`openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py), lines 50 to 58).
    `embed_prefix` runs the image encoder on every slot. It copies the mask of each slot to its tokens
    ([`pi0.py`, lines 112 to 125](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L112-L125)).
    The tokenizer writes the state as numbers into the sentence
    ([`tokenizer.py`, lines 24 to 28](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/tokenizer.py#L24-L28)).
    It pads the sentence to {_s["max_words"]} tokens
    ([`pi0_config.py`, line 39](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_config.py#L39)).
    Our chunk has {_s["horizon"]} actions ([`openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py), line 97).
    Each action has {_s["action_dim"]} numbers inside the model. The TidyBot uses the first {_s["robot_dims"]}.
    The rest are zeros ([`transforms.py`, lines 328 to 337](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/transforms.py#L328-L337)).

    Our measured shapes come from the log of Slurm job 26307420. One batch holds {_m["batch_image"][0]} examples.
    Each has {_m["image_slots"]} pictures of {_m["batch_image"][1]} by {_m["batch_image"][2]} pixels and {_m["batch_prompt"][1]} prompt tokens.
    Its chunk holds {_m["batch_actions"][1]} by {_m["batch_actions"][2]} numbers.
    The image encoder has a position table with {_m["siglip_positions"][1]} rows: one row for each tile.

    **Do.** Predict first, then drag to check:

    1. Change the tile side $p$ to 16. How many tokens does one picture give now?
    2. Set the cameras $c$ to 3. Which gray block disappears?
    3. Drag $L$ to its end. How long is the longest list of real tokens?
    """)
    return


@app.cell(hide_code=True)
def _(count, mo, tokens):
    _s = openpi_sizes()
    _v = tokens.values
    mo.md(rf"""
    **Observe.** With your numbers, one picture gives ${count["per_image"]}$ tokens.
    The {_s["slots"]} image slots take {_s["slots"] * count["per_image"]:,} places in the list.
    The cameras fill {int(_v["c"]) * count["per_image"]:,} of them with real tokens.
    The actions are only {count["actions"]} of the {count["valid"]:,} real tokens.

    **Gap check.** The black third picture still runs through the image encoder. The mask hides its tokens; it does not skip the work.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_tokens = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_tokens])
    return (check_tokens,)


@app.cell(hide_code=True)
def _(check_tokens, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_tokens.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = openpi_sizes()
    mo.md(rf"""
    ## 2. Who reads whom: the attention mask

    A transformer is a network in which every token reads other tokens and mixes what it reads.
    We call this reading step attention. A table, the mask, says who may read whom (T1).
    The model pi0.5 has two transformers. Gemma 2B reads the pictures and the words. The action expert works on the action tokens.
    They share one attention: all tokens sit in one list, but each transformer uses its own weights.
    Now a problem. To draw one chunk, the model updates the action tokens {_s["steps"]} times ([section 2 of 62](62_flow_matching_chunk.py)).
    If the pictures and words read the actions, Gemma would have to run {_s["steps"]} times, too.
    So the mask forbids it. Each token gets a group number: 0 for pictures and words, 1 for actions.
    A token reads another token only when the other number is not larger. Padding reads nothing.

    **Analogy.** The chef writes the notes once. The helper reads the notes again at each cut.
    The chef never reads the helper's cutting board, so the notes never need rewriting.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mask_widget, mo):
    _s = openpi_sizes()
    _v = mask_widget.values
    _parts = token_parts(_s["cameras"], _s["image"], _s["patch"], int(_v["L"]), int(_v["H"]))
    _names = [f"{_name} ({_n})" for _name, _n, _, _ in _parts]
    _cells = []
    for _i, (_, _ni, _vi, _gi) in enumerate(_parts):
        for _j, (_, _nj, _vj, _gj) in enumerate(_parts):
            if not (_vi and _vj) or _ni == 0 or _nj == 0:
                _kind = "padding or empty"
            elif _gi == 0 and _gj == 0:
                _kind = "pictures and words read each other"
            elif _gi == 1 and _gj == 0:
                _kind = "actions read pictures and words"
            elif _gi == 1:
                _kind = "actions read actions"
            else:
                _kind = "never: pictures and words read actions"
            _allowed = _kind not in ("padding or empty", "never: pictures and words read actions")
            _cells.append({"read": _names[_j], "reader": _names[_i], "kind": _kind,
                           "pairs": f"{_ni * _nj:,}" if _allowed else "0"})
    mask_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 150, marginBottom: 90,
            x: { label: "part that is read", domain: names, tickRotate: -30 },
            y: { label: "part that reads", domain: names },
            color: { legend: true, columns: 2,
                     domain: ["pictures and words read each other", "actions read pictures and words",
                              "actions read actions", "never: pictures and words read actions", "padding or empty"],
                     range: ["#147a68", "#246bce", "#a23b78", "#f2d7a6", "#e4e4e4"] },
            marks: [
                Plot.cell(cells, { x: "read", y: "reader", fill: "kind", stroke: "white", strokeWidth: 2 }),
                Plot.text(cells, { x: "read", y: "reader", text: "pairs", fill: d => d.pairs === "0" ? "#555555" : "white",
                    fontSize: 11 }),
            ],
        })
        """,
        variables={"cells": _cells, "names": _names},
        width=640,
        height=470,
    )
    mo.vstack(
        [
            mask_plot,
            mo.md("The mask as a table of parts. A row is a part that reads; a column is a part that others read. "
                  "The number in a cell counts its allowed pairs of tokens. The orange cells stay empty on purpose."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Give each picture token and each word token the group number 0.
    2. Give each action token the group number 1.
    3. A token reads another token when the other number is not larger.
    4. Padding tokens read nothing, and no token reads them.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    _s = openpi_sizes()
    _img = _s["cameras"] * tokens_per_image(_s["image"], _s["patch"])
    mask_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                rf"P &= {_img} + \note{{nl}}{{\tangle{{L}}}} \\"
                r"\text{pairs} &= P^2 + \note{nh}{\tangle{H}} \cdot (P + \tangle{H})"
                r"\end{aligned}"
            ),
            parameters={
                "L": {"value": 60, "min_value": 0, "max_value": _s["max_words"], "step": 1, "digits": 0, "color": DATA},
                "H": {"value": _s["horizon"], "min_value": 1, "max_value": 50, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"nl": "word tokens of the sentence", "nh": "actions in one chunk"},
            theme="light",
        )
    )
    return (mask_widget,)


@app.cell(hide_code=True)
def _(mask_widget, mo):
    _s = openpi_sizes()
    _v = mask_widget.values
    _prefix = count_tokens(_s["cameras"], _s["image"], _s["patch"], int(_v["L"]), int(_v["H"]))["prefix"]
    pairs = read_pairs(_prefix, int(_v["H"]))
    mo.vstack(
        [
            mask_widget,
            mo.md(
                rf"""
                The prefix has $P = {_prefix}$ real tokens. Allowed pairs: {pairs["total"]:,}.
                The actions add {pairs["actions"]:,} of them, a share of {100 * pairs["share"]:.2f} %.
                """
            ),
        ],
        gap=0.6,
    )
    return (pairs,)


@app.cell(hide_code=True)
def _(mo):
    _s = openpi_sizes()
    mo.md(rf"""
    Our code does exactly this. `embed_prefix` marks pictures and words with `False` in `ar_mask`
    ([`pi0.py`, lines 125 and 133](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L125-L133)).
    `embed_suffix` marks the first action with `True` and the others with `False` (line 182).
    `make_attn_mask` adds up these marks along the list. The sums are the group numbers
    ([`pi0.py`, lines 19 to 44](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L19-L44)).
    `sample_actions` runs the prefix once and keeps its keys and values in a cache (lines 233 to 237).
    Each of the {_s["steps"]} steps then runs only the action tokens against this cache (lines 239 to 271).

    **Do.** Predict first, then drag to check:

    1. Set $H$ to 1. How large is the share of the actions now?
    2. Drag $L$ up and down. Which cells of the table change their numbers?
    3. Set $H$ to {_s["pi0_horizon"]}, the default chunk length of pi0. Which row of the table grows?
    """)
    return


@app.cell(hide_code=True)
def _(mo, pairs):
    _s = openpi_sizes()
    mo.md(rf"""
    **Observe.** A pass over all real tokens scores $(P + H)^2$ = {pairs["full_rerun"]:,} pairs, the orange cells included.
    With the cache, one sampling step scores only $H\,(P + H)$ = {pairs["cached_step"]:,} pairs.
    That is {pairs["full_rerun"] / pairs["cached_step"]:.0f} times fewer, at each of the {_s["steps"]} steps.

    **Gap check.** The real mask has one copy per example and per head; all {_s["gemma"]["heads"]} heads use the same table.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_mask = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_mask])
    return (check_mask,)


@app.cell(hide_code=True)
def _(check_mask, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_mask.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = openpi_sizes()
    _g, _e = _s["gemma"], _s["expert"]
    mo.md(rf"""
    ## 3. How big are the two transformers?

    The weights are the numbers that a network learns. How many does each transformer of pi0.5 have?
    Count them from the shapes of the weight arrays (T3).
    The two transformers share attention, so they must agree on its shape.
    Both have {_g["depth"]} layers, {_g["heads"]} heads, {_g["kv_heads"]} key-value head and a head size of {_g["head"]}.
    They differ in width: the length of the number list of each token.
    Gemma 2B has the width {_g["width"]:,}. The action expert has {_e["width"]:,}.
    Each layer also has a feed-forward part with a hidden size $F$: {_g["mlp"]:,} and {_e["mlp"]:,}.

    **Analogy.** A big cook and a small cook share one order board. Both write on cards of the same size.
    The big cook has a bigger kitchen behind the board.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, size_widget):
    _s = openpi_sizes()
    _g, _e = _s["gemma"], _s["expert"]
    _v = size_widget.values
    _rows = []
    for _name, _w, _f, _l, _logged in [("your values", _v["D"], _v["F"], _v["L"], None),
                                       ("Gemma 2B", _g["width"], _g["mlp"], _g["depth"], logged_weights(False)),
                                       ("action expert", _e["width"], _e["mlp"], _e["depth"], logged_weights(True))]:
        _lw = layer_weights(int(_w), int(_f))
        _att, _ffn = int(_l) * _lw["attention"] / 1e6, int(_l) * _lw["ffn"] / 1e6
        _rows += [{"model": _name, "part": "attention", "m": _att}, {"model": _name, "part": "feed-forward", "m": _ffn}]
        if _logged is not None:
            _rows.append({"model": _name, "part": "outside the formula", "m": _logged / 1e6 - _att - _ffn})
    size_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 110,
            x: { label: "weights in millions", grid: true },
            y: { label: null, domain: ["your values", "Gemma 2B", "action expert"] },
            color: { legend: true, domain: ["attention", "feed-forward", "outside the formula"],
                     range: ["#6f5cbd", "#246bce", "#bbbbbb"] },
            marks: [ Plot.barX(rows, Plot.stackX({ x: "m", y: "model", fill: "part" })), Plot.ruleX([0]) ],
        })
        """,
        variables={"rows": _rows},
        width=640,
        height=220,
    )
    mo.vstack(
        [
            size_plot,
            mo.md("Weights of three transformers, split into attention and feed-forward. "
                  "Gray: what the logged arrays hold beyond the formula."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Count the attention weights: queries, keys and values, and the output matrix.
    2. Count the feed-forward weights: two input matrices and one output matrix.
    3. Add both, then multiply by the number of layers.
    4. Add what the formula leaves out: the word table and the norms.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    _e = openpi_sizes()["expert"]
    size_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{per layer} &= \note{nd}{\tangle{D}} \cdot h\,(2N + 2K) + 3 \cdot \tangle{D} \cdot \note{nf}{\tangle{F}} \\"
                r"\text{weights} &= \note{nn}{\tangle{L}} \cdot \text{per layer}"
                r"\end{aligned}"
            ),
            parameters={
                "D": {"value": _e["width"], "min_value": 256, "max_value": 4096, "step": 256, "digits": 0, "color": MODEL},
                "F": {"value": _e["mlp"], "min_value": 512, "max_value": 32_768, "step": 512, "digits": 0, "color": MODEL},
                "L": {"value": _e["depth"], "min_value": 1, "max_value": 48, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"nd": "width of each token", "nf": "hidden size of feed-forward", "nn": "number of layers"},
            theme="light",
        )
    )
    return (size_widget,)


@app.cell(hide_code=True)
def _(mo, size_widget):
    _e = openpi_sizes()["expert"]
    _v = size_widget.values
    your = transformer_weights(int(_v["D"]), int(_v["F"]), int(_v["L"]))
    mo.vstack(
        [
            size_widget,
            mo.md(rf"With $h = {_e['head']}$, $N = {_e['heads']}$ and $K = {_e['kv_heads']}$, your values give {your:,} weights."),
        ],
        gap=0.6,
    )
    return (your,)


@app.cell(hide_code=True)
def _(mo):
    _s, _m = openpi_sizes(), measured()
    _g, _e = _s["gemma"], _s["expert"]
    _ge, _ee = transformer_weights(_g["width"], _g["mlp"], _g["depth"]), transformer_weights(_e["width"], _e["mlp"], _e["depth"])
    mo.md(rf"""
    Our code does exactly this. It checks that both transformers agree on heads, head size and depth
    ([`gemma.py`, lines 165 to 168](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L165-L168), and line 352).
    `Attention` declares the shapes of the query, key-value and output arrays
    ([`gemma.py`, lines 185 to 243](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L185-L243)).
    `FeedForward` declares two input matrices in one array and one output matrix
    ([`lora.py`, lines 96 to 106](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/lora.py#L96-L106)).
    The formula gives {_ee:,} weights for the expert.
    That is the "311M params" comment of the code ([`gemma.py`, line 70](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L70)).
    For Gemma 2B it gives {_ge:,}.

    Our measured counts come from the log of Slurm job 26307420. It prints every weight array with its shape.
    Gemma 2B holds {logged_weights(False):,} weights: the formula plus a word table of {_s["vocab"]:,} rows and the norms.
    The expert holds {logged_weights(True):,}: the formula plus {2 * _e["depth"] + 1} adaptive norms.
    These norms bring the time of the flow into the expert ([pi0.5 notebook](../vla/03_pi05_knowledge_insulation.py), section 1).
    The image encoder SigLIP holds {_m["siglip_weights"]:,}. The whole model holds {_m["all_weights"]:,} weights.

    **Do.** Predict first, then drag to check:

    1. Double $F$ from {_e["mlp"]:,}. Does the count double?
    2. Set $D$ to {_g["width"]:,} and $F$ to {_g["mlp"]:,}. Which real bar do you match?
    3. Halve $L$. What happens to the count?
    """)
    return


@app.cell(hide_code=True)
def _(mo, your):
    _g, _e = openpi_sizes()["gemma"], openpi_sizes()["expert"]
    _ge, _ee = transformer_weights(_g["width"], _g["mlp"], _g["depth"]), transformer_weights(_e["width"], _e["mlp"], _e["depth"])
    mo.md(rf"""
    **Observe.** Your transformer has {your:,} weights in its layers, {your / _ee:.2f} times the expert's layers.
    The expert's layers hold {100 * _ee / (_ge + _ee):.1f} % of the layer weights of the two transformers.

    **Gap check.** The formula counts only the big matrices of the layers. Word table, norms and SigLIP come on top.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_size = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_size])
    return (check_size,)


@app.cell(hide_code=True)
def _(check_size, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_size.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = openpi_sizes()
    _e = _s["expert"]
    mo.accordion(
        {
            "Derivation: the running sum gives the group numbers": mo.md(rf"""
            Why a running sum? The code marks only where a new group starts: `True` at the first action, `False` elsewhere.
            Add the marks from the start of the list. Every picture and word token gets 0, every action token 1.
            `make_attn_mask` lets token $i$ read token $j$ when the sum at $j$ is not larger than the sum at $i$.
            Why also the padding test? A padding token holds no input, so it must neither read nor be read (T1).
            The code multiplies the rule with the padding mask of both tokens.
            The test `test_cumsum_mask_equals_the_block_rule` builds both tables, with padding, and compares them.
            """),
            "Derivation: the weights of one layer": mo.md(rf"""
            Why count shapes? An array of shape $(a, b, c)$ holds $a\,b\,c$ numbers (T3).
            The query array has the shape $(N, D, h)$: $N D h$ weights.
            The key-value array has $(2, K, D, h)$: $2 K D h$. The output array has $(N, h, D)$: $N h D$.
            Together: $D h\,(2N + 2K)$. The feed-forward part has $(2, D, F)$ and $(F, D)$: $3 D F$.
            For the expert: ${_e["width"]} \cdot {_e["head"]} \cdot {2 * _e["heads"] + 2 * _e["kv_heads"]} + 3 \cdot {_e["width"]} \cdot {_e["mlp"]}$,
            which gives {layer_weights(_e["width"], _e["mlp"])["layer"]:,} weights per layer.
            The test `test_layer_formula_matches_the_comment_and_the_log` counts the arrays one by one and compares.
            """),
            "Derivation: why the cache gives the same chunk": mo.md(r"""
            Why may sampling keep the prefix? A prefix token reads only prefix tokens (section 2).
            So its output does not depend on the action tokens at all.
            Its keys and values are the same at every step. The cache stores them once.
            An action token reads the cached keys and the new action keys. That is exactly the full pass.
            The test `test_the_prefix_never_reads_the_actions_so_the_cache_is_exact` checks both claims with two small transformers.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    _s = openpi_sizes()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A friend says: "pi0.5 runs all its {_m["all_weights"]:,} weights {_s["steps"]} times for each chunk."
            What is right, and what is wrong? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The pictures and words run once: SigLIP and Gemma 2B fill the cache.
            Only the action expert runs {_s["steps"]} times, and only on the {_s["horizon"]} action tokens.
            Its layers and norms hold {logged_weights(True):,} weights. The mask makes this possible.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the third derivation.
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
