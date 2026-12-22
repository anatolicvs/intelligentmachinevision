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
def dct_matrix(horizon):
    """Orthonormal DCT-II as a matrix: M[k, n] = sqrt(2 / H) cos(pi / H (n + 1/2) k), and sqrt(1 / H) in row 0."""
    k, n = np.arange(horizon)[:, None], np.arange(horizon)[None, :]
    matrix = math.sqrt(2.0 / horizon) * np.cos(np.pi / horizon * (n + 0.5) * k)
    matrix[0] = 1.0 / math.sqrt(horizon)
    return matrix


@app.function
def smooth_chunks(count, horizon, seed):
    """Seeded chunks of one second in m, shape (count, horizon, 3): a reach in x, an arc in y, a gripper that opens or closes.

    The reach follows the minimum-jerk profile 10 t^3 - 15 t^4 + 6 t^5. The motion does not depend on the horizon.
    """
    rng, t = np.random.default_rng(seed), (np.arange(horizon) + 0.5) / horizon
    reach = 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5
    draw = lambda low, high: rng.uniform(low, high, count)[:, None]
    x = draw(0.35, 0.45) + draw(-0.2, 0.2) * reach
    y = draw(-0.1, 0.1) + draw(-0.2, 0.2) * reach + draw(-0.08, 0.08) * np.sin(np.pi * t)
    gripper = 0.04 + 0.04 * rng.choice([-1.0, 1.0], count)[:, None] * np.tanh((t - draw(0.3, 0.8)) / 0.06)
    return np.stack([x, y, gripper], axis=-1)


@app.function
def quantile_bounds(actions):
    """1st and 99th percentile of each action dimension over all chunks and steps (FAST paper, section V-B)."""
    return np.percentile(actions, [1.0, 99.0], axis=(0, 1))


@app.function
def normalize(actions, bounds):
    """Map the 1st percentile to -1 and the 99th to 1, without a clip (openpi transforms.py, _normalize_quantile)."""
    return 2.0 * (actions - bounds[0]) / (bounds[1] - bounds[0]) - 1.0


@app.function
def denormalize(values, bounds):
    """Inverse of normalize: model units back to robot units."""
    return (values + 1.0) / 2.0 * (bounds[1] - bounds[0]) + bounds[0]


@app.function
def quantize(chunks, scale):
    """q = round(scale * DCT along time), for chunks of shape (..., horizon, dims). Row k holds frequency k."""
    return np.rint(scale * (dct_matrix(chunks.shape[-2]) @ chunks)).astype(int)


@app.function
def dequantize(integers, scale):
    """Decoded chunk: inverse DCT of q / scale. The inverse of the orthonormal DCT matrix is its transpose."""
    return dct_matrix(integers.shape[-2]).T @ (integers / scale)


@app.function
def merge_pair(row, a, b, new):
    """Replace each non-overlapping pair (a, b) by the id new, from left to right."""
    hits = np.flatnonzero((row[:-1] == a) & (row[1:] == b))
    if a == b and hits.size:
        # In a run such as 0 0 0 0 the pairs overlap. Keep every second hit of each run.
        starts = np.r_[True, np.diff(hits) != 1]
        first = np.maximum.accumulate(np.where(starts, np.arange(hits.size), 0))
        hits = hits[(np.arange(hits.size) - first) % 2 == 0]
    out = row.copy()
    out[hits] = new
    return np.delete(out, hits + 1)


@app.function
def train_merges(rows, alphabet, count):
    """Byte-pair encoding: merge the most frequent neighbor pair, up to count times, while a pair occurs twice.

    Symbols are 0 ... alphabet - 1, and merge number i gets the id alphabet + i. A tie goes to the smaller pair.
    The value -1 marks the end of a row, so no pair crosses two rows.
    """
    joined, size, merges = np.concatenate([np.append(r, -1) for r in rows]), alphabet + count, []
    for new in range(alphabet, size):
        left, right = joined[:-1], joined[1:]
        inside = (left >= 0) & (right >= 0)
        keys, times = np.unique(left[inside] * size + right[inside], return_counts=True)
        if times.size == 0 or times.max() < 2:
            break
        merges.append(divmod(int(keys[times.argmax()]), size))
        joined = merge_pair(joined, *merges[-1], new)
    return merges


@app.function
def bpe_encode(rows, merges, alphabet):
    """Apply the merges in the order of training to each row of symbols. Returns one array of token ids for each row."""
    joined = np.concatenate([np.append(r, -1) for r in rows])
    for i, (a, b) in enumerate(merges):
        joined = merge_pair(joined, a, b, alphabet + i)
    ends = np.flatnonzero(joined == -1)
    return [joined[start:end] for start, end in zip(np.r_[0, ends[:-1] + 1], ends)]


@app.function
def fit_tokenizer(horizon, scale):
    """A small FAST tokenizer: bounds and up to 200 merges from 120 seeded chunks, half of them with jitter up to 0.2.

    table[t] lists the integers of token t. The official one has a larger vocabulary and real robot data (FAST paper, V-B and V-C).
    """
    rng, raw = np.random.default_rng(1), smooth_chunks(120, horizon, 1)
    bounds = quantile_bounds(smooth_chunks(400, horizon, 0))
    spread = rng.uniform(0.0, 0.2, 120) * (np.arange(120) % 2)
    q = quantize(normalize(raw, bounds) + spread[:, None, None] * rng.standard_normal(raw.shape), scale)
    low, alphabet = int(q.min()), int(q.max() - q.min()) + 1
    merges = train_merges([c.ravel() - low for c in q], alphabet, 200)
    table = [(low + s,) for s in range(alphabet)]
    for a, b in merges:
        table.append(table[a] + table[b])
    return {"horizon": horizon, "scale": scale, "bounds": bounds, "low": low, "alphabet": alphabet, "merges": merges, "table": table}


@app.function
def encode_chunks(chunks, tok):
    """Normalized chunks (count, horizon, 3) -> integers and token lists. The flatten order is frequency first.

    An integer outside the training range moves to the end of that range. The official code clips the lower end too.
    """
    q = np.clip(quantize(chunks, tok["scale"]), tok["low"], tok["low"] + tok["alphabet"] - 1)
    return q, bpe_encode([c.ravel() - tok["low"] for c in q], tok["merges"], tok["alphabet"])


@app.function
def expand(tokens, tok):
    """Token ids -> the flat list of integers."""
    return np.array([v for t in tokens for v in tok["table"][int(t)]], dtype=int)


@app.function
def decode_tokens(tokens, tok, strict=True):
    """Token ids -> normalized chunk.

    strict: a wrong number of integers gives a chunk of zeros, as in the official code (processing_action_tokenizer.py,
    lines 80 to 95). Otherwise (ours, to show the shift): cut the list, or fill it with zeros at the end.
    """
    size, flat = tok["horizon"] * 3, expand(tokens, tok)
    if flat.size != size:
        flat = np.zeros(size, dtype=int) if strict else np.r_[flat, np.zeros(size, dtype=int)][:size]
    return dequantize(flat.reshape(-1, 3), tok["scale"])


@app.function
def jittered(count, jitter, tok, seed=2):
    """Normalized test chunks that the tokenizer did not see, plus Gaussian jitter in normalized units."""
    base = normalize(smooth_chunks(count, tok["horizon"], seed), tok["bounds"])
    return base + jitter * np.random.default_rng(seed + 1).standard_normal(base.shape)


@app.function
def rms(values):
    """Root mean square of an array."""
    return float(np.sqrt(np.mean(np.square(values))))


@app.function
def bins_for(error):
    """Number of uniform bins on [-1, 1] with the RMS rounding error `error`: solve 2 / (bins - 1) / sqrt(12) = error."""
    return 1.0 + 2.0 / (math.sqrt(12.0) * error)


@app.function
def attention_mask(ar_flags):
    """allowed[i, j] = [c_j <= c_i] with c = cumulative sum of the flags (pi0_fast.py, make_attn_mask, no padding)."""
    c = np.cumsum(ar_flags)
    return c[None, :] <= c[:, None]


@app.function
def masked_token_loss(logits, tokens, loss_flags):
    """Mean of -log p over the flagged tokens (pi0_fast.py, compute_loss): output i predicts token i + 1."""
    z = logits[:-1] - logits[:-1].max(axis=1, keepdims=True)
    logp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
    flags = np.asarray(loss_flags)[1:]
    return float(-np.sum(logp[np.arange(len(z)), tokens[1:]] * flags) / max(flags.sum(), 1))


@app.function
def frame_tokens():
    """Tokens before and after the FAST tokens, from the PaliGemma tokenizer: `Action`, `:`, space, then the bar and <eos>."""
    return 3, 2


@app.function
def postfix_losses(length, p, p_first):
    """-log p for each postfix token. The first FAST token is the first one after the frame tokens of `Action: `."""
    chance = np.full(length, float(p))
    chance[frame_tokens()[0]] = p_first
    return -np.log(chance)


@app.function
def integer_error(horizon, scale, k, e):
    """Change of one action dimension if the integer of frequency k is wrong by e: (e / scale) times row k of the DCT."""
    weight = math.sqrt((1.0 if k == 0 else 2.0) / horizon)
    return e / scale * weight * np.cos(np.pi / horizon * (np.arange(horizon) + 0.5) * k)


@app.function
def running_sum_peak(horizon, scale, k, e):
    """Largest |sum of the first n errors| over n. For k >= 1 it uses sum_{m<n} cos(pi/H (m + 1/2) k) = sin(pi k n/H) / (2 sin(pi k/(2H)))."""
    if k == 0:
        return abs(e) / scale * math.sqrt(horizon)
    top = float(np.max(np.abs(np.sin(np.pi * k * np.arange(1, horizon + 1) / horizon))))
    return abs(e) / scale * math.sqrt(2.0 / horizon) * top / (2.0 * math.sin(np.pi * k / (2.0 * horizon)))


@app.function
def wrong_token(tokens, j, length, tok):
    """The token list with token j replaced by a wrong token that stands for `length` integers.

    length 1: the first integer of the right token plus 2. Otherwise: the earliest merge of that length that differs
    from the right token and is not all zeros. Both rules are ours. A trained policy has its own typical mistakes.
    """
    right = int(tokens[j])
    wrong = (min(tok["table"][right][0] + 2 - tok["low"], tok["alphabet"] - 1) if length == 1 else
             next(t for t, integers in enumerate(tok["table"]) if len(integers) == length and t != right and any(integers)))
    return np.r_[tokens[:j], wrong, tokens[j + 1:]].astype(int)


@app.function
def demo_case():
    """The fixed chunk of section 2: 20 steps of 3 numbers with a little jitter, scale 10, and its tokens."""
    tok = fit_tokenizer(20, 10.0)
    q, tokens = encode_chunks(jittered(8, 0.02, tok)[5:6], tok)
    return {"tok": tok, "q": q[0], "tokens": tokens[0]}


@app.function
def strip(tokens, tok, columns, right=None, mark=None):
    """Cells, token boxes and row labels of a picture of the integer list, `columns` integers in each row.

    right: the right integers. A cell gets new = True if its integer differs. mark: index of the wrong token.
    """
    flat, boxes, at = expand(tokens, tok), [], 0
    right = flat if right is None else right
    cells = [{"row": i // columns, "x": i % columns + 0.5, "text": str(v), "new": i >= len(right) or bool(v != right[i])}
             for i, v in enumerate(flat)]
    for t, token in enumerate(tokens):
        integers = tok["table"][int(token)]
        tone, end = "wrong" if t == mark else "value" if any(integers) else "zero", at + len(integers)
        while at < end:  # a long token continues in the next row
            stop = min(end, (at // columns + 1) * columns)
            boxes.append({"row": at // columns, "x1": at % columns, "x2": at % columns + stop - at, "tone": tone})
            at = stop
    rows, step = range(math.ceil(len(flat) / columns)), columns // 3
    return cells, boxes, [f"k = {r * step} to {min((r + 1) * step, tok['horizon']) - 1}" if r * step < tok["horizon"] else "extra" for r in rows]


@app.function
def answer_times(prefix, tokens, token_pass, steps, flow_step):
    """(pi0-FAST, pi0) in ms: one prefix pass, then one pass for each token, or one pass for each flow step."""
    return prefix + tokens * token_pass, prefix + steps * flow_step


@app.function
def measured_times():
    """Times in ms. `timer` is openpi's own clock around the sampler.

    H200: integrations/openpi/results/real_model.json. A100: vla/figures/iclr26/lesson_d_openpi.json.
    RTX 4090: pi0 paper, Table I (14 + 32 ms before the flow, 27 ms for 10 steps); FAST paper, section VI-E.
    """
    return {"H200 NVL": {"prefix": 18.6, "flow_step": 2.17, "sampler": 39.4},
            "A100": {"fast": 237.4, "fast_timer": 226.9, "pi05": 82.7, "pi05_timer": 59.7},
            "RTX 4090": {"fast": 750.0, "tokens": (30, 60), "prefix": 46.0, "flow_step": 2.7}}


@app.function
def measured_counts():
    """Tokens for one second of motion: (data, numbers in the chunk, FAST tokens, source)."""
    return [("BridgeV2, 5 Hz, 7 numbers", 35, 20.0, "FAST paper, Table I"),
            ("DROID, 15 Hz, 7 numbers", 105, 29.0, "FAST paper, Table I"),
            ("Table bussing, 20 Hz, 7 numbers", 140, 28.0, "FAST paper, Table I"),
            ("Shirt folding, 50 Hz, 14 numbers", 700, 53.0, "FAST paper, Table I"),
            ("xArm pick and place, 10 Hz, 7 numbers", 70, 15.8, "lesson B of `vla/README.md`")]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Name the five steps from an action chunk to FAST tokens.",
         "Normalize each dimension with its 1st and 99th percentile, take the DCT along time, scale and round, "
         "flatten with the low frequencies first, merge with byte-pair encoding."),
        ("Which step of FAST loses information, and how much?",
         "The rounding. Its RMS error is at most 1/(2 scale) in normalized units. The flatten step and the merges are lossless."),
        ("Why does a smooth chunk need few FAST tokens, and a noisy chunk many?",
         "A smooth chunk has few large DCT coefficients, so most integers are 0 and merge. Noise puts energy into all frequencies."),
        ("On which tokens does pi0-FAST have a loss, and which tokens can each token read?",
         "The loss counts only the postfix: `Action: `, the FAST tokens, the bar and the end token. Prefix tokens read the whole "
         "prefix. A postfix token reads the prefix, itself and the postfix tokens before it."),
        ("An integer is wrong by e steps. Does the frequency change the RMS error of the chunk?",
         "No. The orthonormal DCT keeps lengths, so the RMS error is |e| / (scale sqrt(H)) at each frequency. "
         "But a low frequency pushes many steps in the same direction, and low-frequency integers are larger."),
        ("A wrong token stands for a wrong number of integers. What happens to the integers after it?",
         "They all shift and land on other dimensions or frequencies. The official decoder sees the wrong number of integers "
         "and returns zeros: the middle between the 1st and the 99th percentile."),
        ("How long does one answer of pi0-FAST take, and one of pi0?",
         "pi0-FAST: prefix pass plus one pass of the 2B language model for each token. pi0: prefix pass plus N passes of the "
         "300M action expert, with N = 10 by default."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Orthonormal matrices keep lengths",
         r"Every square matrix $M$ with $M M^\top = I$ keeps the length of every vector: $\lVert Mx \rVert = \lVert x \rVert$."),
        ("T2", "Rounding error: at most half step",
         r"Rounding a number to the nearest point of a grid with spacing $\Delta$ moves it by at most $\Delta/2$."),
        ("T3", "Chain rule of probability",
         "The probability of a sequence is the product of the probabilities of each token, "
         "given all tokens before it."),
        ("T4", "Passes in a row add up",
         "Passes that run one after the other take the sum of their times."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("E", "Rounding error bounds chunk error", ["T1", "T2"]),
        ("W", "One wrong integer: same RMS everywhere", ["T1"]),
        ("L", "Loss: sum of token log chances", ["T3"]),
        ("T", "Answer time grows with each token", ["T4"]),
        ("G", "Weigh FAST tokens against flow steps", ["E", "W", "L", "T"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A smooth reach goes through the DCT along time. Where does almost all of its energy sit?",
         "In a few low frequencies", ["In a few high frequencies", "Evenly over all frequencies"],
         "A smooth curve looks like a few slow cosines, so the low frequencies carry its energy. "
         "'Evenly' holds for white noise, not for a smooth motion. "
         "If this was new, read [Action tokenization](../learning/02_action_tokenization.py), section 2."),
        ("footing", "FAST rounds γ times C_k to an integer, with γ = 10. How far can one coefficient C_k move at most?",
         "0.05", ["0.10", "0.50", "1.00"],
         r"The integers lie $1/\gamma = 0.1$ apart in units of $C_k$. Rounding moves by at most half of that: 0.05 (T2). "
         "0.1 is a full step, the error of a floor rule. "
         "If this was new, read [Action tokenization](../learning/02_action_tokenization.py), section 3."),
        ("footing", "A causal mask lets position t read the positions 1 to t. Which positions can position 3 read?",
         "1, 2 and 3", ["Only 3", "1, 2, 3 and 4", "All positions"],
         "The mask hides every later position. Position 3 reads itself and the two before it. "
         "'1, 2, 3 and 4' would let it read a token that does not exist yet. "
         "If this was new, read [Attention](../learning/05_attention.py), section 1."),
        (1, "Which of the five steps of FAST loses information?",
         "The rounding", ["The DCT", "The byte-pair merges", "The flatten order"],
         "The DCT keeps lengths and has an inverse (T1). The merges and the flatten order only regroup integers. "
         "Only the rounding moves numbers (T2). 'The merges' confuses fewer tokens with less information."),
        (1, "H = 50, γ = 10. You raise the jitter from 0 to 0.10. What happens to the number of FAST tokens?",
         "It grows", ["It stays the same", "It shrinks"],
         "Jitter puts energy into all frequencies, so more integers are not 0, and fewer runs of zeros merge. "
         "'It stays the same' assumes that FAST counts steps, as bins do."),
        (2, "Each of 22 postfix tokens gets the probability 0.9 for the right token. "
            "What is the probability of the whole right answer?",
         "About 10 %", ["About 90 %", "About 50 %"],
         r"The chain rule multiplies the token probabilities (T3): $0.9^{22} = 0.098$. "
         "'About 90 %' reads the chance of one token as the chance of the whole answer."),
        (2, "One integer at frequency k is wrong by e steps. How does the RMS error of the chunk depend on k?",
         "Not at all", ["It falls as k grows", "It grows as k grows"],
         r"Each row of the orthonormal DCT has length 1 (T1), so the RMS error is $|e|/(\gamma\sqrt{H})$ for every k. "
         "'It falls as k grows' mixes up one wrong step with a lost integer: low-frequency integers are larger."),
        (3, "Prefix pass 20 ms, 34 tokens at 5 ms each, 10 flow steps at 2 ms each. How long does pi0-FAST need?",
         "190 ms", ["170 ms", "40 ms"],
         "One prefix pass plus one pass for each token (T4): 20 + 34 · 5 = 190 ms. 170 ms forgets the prefix pass. "
         "40 ms is the time of pi0 with its 10 flow steps."),
        (3, "The prefix pass grows from 20 ms to 60 ms. What happens to the difference between the two answer times?",
         "It stays the same", ["It grows by 40 ms", "It shrinks by 40 ms"],
         "Both sums hold the prefix pass once (T4), so it cancels in the difference. "
         "'It grows by 40 ms' adds the prefix to one model only."),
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
def test_dct_matrix_matches_the_fft_route():
    # Independent route (Makhoul 1980): mirror the signal, take the FFT, and turn term k by exp(-i pi k / (2 H)).
    rng = np.random.default_rng(0)
    for horizon in (1, 2, 7, 10, 50):
        x, m = rng.normal(0.0, 1.0, horizon), dct_matrix(horizon)
        turned = np.fft.fft(np.r_[x, x[::-1]])[:horizon] * np.exp(-1j * np.pi * np.arange(horizon) / (2 * horizon))
        weight = np.r_[math.sqrt(1.0 / horizon), np.full(horizon - 1, math.sqrt(2.0 / horizon))]
        assert np.allclose(m @ x, 0.5 * turned.real * weight, atol=1e-12)
        assert np.allclose(m @ m.T, np.eye(horizon), atol=1e-12)


@app.function
def test_merges_on_the_usual_example():
    # The usual example of byte-pair encoding: aaabdaaabac becomes X d X a c, with Z = aa, Y = ab, X = ZY.
    row = np.array([0, 0, 0, 1, 3, 0, 0, 0, 1, 0, 2])  # a = 0, b = 1, c = 2, d = 3
    merges = train_merges([row], 4, 10)
    assert merges == [(0, 0), (0, 1), (4, 5)]
    assert bpe_encode([row], merges, 4)[0].tolist() == [6, 3, 6, 0, 2]


@app.function
def test_merges_match_a_slow_list_version():
    # Independent version with Python lists. Training: count the pairs with a dictionary. Encoding: always apply the
    # earliest merge that still fits, as a byte-pair encoder does.
    def replace(row, pair, new):
        out, i = [], 0
        while i < len(row):
            hit = tuple(row[i:i + 2]) == pair
            out.append(new if hit else row[i])
            i += 2 if hit else 1
        return out

    rng = np.random.default_rng(1)
    draw = lambda size: rng.choice(5, size=size, p=[0.6, 0.1, 0.1, 0.1, 0.1])
    for _ in range(10):
        rows = [draw(int(rng.integers(2, 40))) for _ in range(6)]
        lists, slow = [r.tolist() for r in rows], []
        for new in range(5, 17):
            counts = {}
            for pair in (pair for row in lists for pair in zip(row, row[1:])):
                counts[pair] = counts.get(pair, 0) + 1
            if max(counts.values(), default=0) < 2:
                break
            slow.append(min(p for p in counts if counts[p] == max(counts.values())))
            lists = [replace(row, slow[-1], new) for row in lists]
        assert train_merges(rows, 5, 12) == slow
        fresh = draw(60)
        row = fresh.tolist()
        while fits := [slow.index(pair) for pair in zip(row, row[1:]) if pair in slow]:
            row = replace(row, slow[min(fits)], 5 + min(fits))
        assert bpe_encode([fresh], slow, 5)[0].tolist() == row


@app.function
def test_round_trip_loses_only_the_rounding():
    for horizon, scale in ((10, 5.0), (20, 10.0), (50, 40.0)):
        tok = fit_tokenizer(horizon, scale)
        raw = smooth_chunks(4, horizon, 2)
        assert np.allclose(denormalize(normalize(raw, tok["bounds"]), tok["bounds"]), raw, atol=1e-12)
        chunks = np.concatenate([jittered(4, jitter, tok) for jitter in (0.0, 0.05)])
        q, tokens = encode_chunks(chunks, tok)
        assert np.array_equal(q, quantize(chunks, scale))  # no integer leaves the training range
        for chunk, integers, row in zip(chunks, q, tokens):
            assert len(row) <= integers.size and np.array_equal(expand(row, tok), integers.ravel())
            # Rounding moves each coefficient by at most 1/(2 scale), and the DCT keeps lengths.
            assert rms(decode_tokens(row, tok) - chunk) <= 0.5 / scale + 1e-12


@app.function
def test_each_frequency_costs_the_same_rms_error():
    # Change one integer, decode both chunks with the inverse DCT, and compare with the closed forms.
    rng = np.random.default_rng(2)
    for horizon, scale in ((10, 10.0), (20, 10.0), (33, 4.0)):
        q = rng.integers(-9, 10, (horizon, 1))
        for k, e in ((k, e) for k in range(horizon) for e in (-7, 1, 4)):
            wrong = q + e * (np.arange(horizon) == k)[:, None]
            change = (dequantize(wrong, scale) - dequantize(q, scale))[:, 0]
            assert np.allclose(change, integer_error(horizon, scale, k, e), atol=1e-12)
            assert abs(rms(change) - abs(e) / (scale * math.sqrt(horizon))) < 1e-12
            assert abs(float(np.max(np.abs(np.cumsum(change)))) - running_sum_peak(horizon, scale, k, e)) < 1e-12


@app.function
def test_a_wrong_token_shifts_or_empties_the_chunk():
    case = demo_case()
    tok, tokens, right = case["tok"], case["tokens"], case["q"].ravel()
    for j, length in ((j, length) for j in range(len(tokens)) for length in (1, 2, 3, 4)):
        start, old = expand(tokens[:j], tok).size, len(tok["table"][int(tokens[j])])
        swapped = wrong_token(tokens, j, length, tok)
        flat = expand(swapped, tok)
        assert flat.size == right.size + length - old and not np.array_equal(flat, right)
        assert np.array_equal(flat[:start], right[:start]) and np.array_equal(flat[start + length:], right[start + old:])
        assert bool(np.any(decode_tokens(swapped, tok))) == (length == old)


@app.function
def test_mask_matches_the_rule_in_loops():
    for prefix, postfix in ((1, 1), (3, 5), (12, 20)):
        mask = attention_mask([0] * prefix + [1] * postfix)
        for i, j in np.ndindex(mask.shape):
            assert bool(mask[i, j]) == (j < prefix if i < prefix else j <= i)


@app.function
def test_masked_loss_is_the_chain_rule():
    # A policy as a table over 3 symbols: the logits of the next token depend on all postfix tokens so far.
    # The answers have 3 tokens, so there are 27 of them. exp(-3 * loss) must be the probability of the answer,
    # computed here as a product of softmax values. All 27 must add up to 1.
    rng = np.random.default_rng(3)
    table = {start: rng.normal(0.0, 1.0, 3) for size in range(3) for start in np.ndindex(*(3,) * size)}
    total = 0.0
    for answer in np.ndindex(3, 3, 3):
        # Outputs 0 and 4 predict no postfix token. Random numbers there must not matter.
        logits = np.stack([rng.normal(0.0, 5.0, 3), *(table[answer[:step]] for step in range(3)), rng.normal(0.0, 5.0, 3)])
        softmax = [np.exp(table[answer[:step]]) / np.exp(table[answer[:step]]).sum() for step in range(3)]
        by_hand = math.prod(float(softmax[step][answer[step]]) for step in range(3))
        assert abs(math.exp(-3.0 * masked_token_loss(logits, [2, 0, *answer], [0, 0, 1, 1, 1])) - by_hand) < 1e-12
        total += by_hand
    assert abs(total - 1.0) < 1e-12
    # Section 2 uses the probabilities of the right tokens alone. It must give the same loss.
    losses = postfix_losses(6, 0.8, 0.3)
    logits = np.log([[1.0 - c, c] for c in np.r_[0.5, np.exp(-losses), 0.5]])
    assert abs(masked_token_loss(logits, [0, 0] + [1] * 6, [0, 0] + [1] * 6) - float(losses.mean())) < 1e-12


@app.function
def test_answer_times_count_the_passes_of_the_two_loops():
    # pi0.py, lines 239 to 278: time starts at 1 and falls by 1/N while time >= 1/(2N). Single precision, as on the GPU.
    # pi0_fast.py, lines 273 to 312: take a token, look for the end token (id 1), run one pass, then stop or go on.
    rng = np.random.default_rng(4)
    for steps in range(1, 51):
        time, flow_passes = np.float32(1.0), 0
        while time >= 0.5 / steps:
            time, flow_passes = np.float32(time - np.float32(1.0 / steps)), flow_passes + 1
        answer, token_passes, done = [*rng.integers(2, 99, int(rng.integers(5, 60))), 1], 0, False
        while not done:
            done, token_passes = answer[token_passes] == 1, token_passes + 1
        assert answer_times(18.0, len(answer), 5.0, steps, 2.0) == (18.0 + 5.0 * token_passes, 18.0 + 2.0 * flow_passes)
    # The formula with the measured parts must give the measured sampler time of the H200 within 5 %.
    h = measured_times()["H200 NVL"]
    assert abs(answer_times(h["prefix"], 1, 1.0, 10, h["flow_step"])[1] / h["sampler"] - 1.0) < 0.05


@app.function
def test_quiz_answers():
    tok = fit_tokenizer(50, 10.0)
    # Footing 1: the first 5 of 50 DCT coefficients of seeded smooth chunks hold more than 99 % of the energy.
    x = normalize(smooth_chunks(4, 50, 3), tok["bounds"])[:, :, 0]
    energy = (x @ dct_matrix(50).T) ** 2
    assert np.all(energy[:, :5].sum(axis=1) > 0.99 * energy.sum(axis=1))
    # Footing 2: rounding gamma C_k with gamma = 10 moves each C_k by at most 0.05.
    chunks = jittered(8, 0.05, tok)
    q = quantize(chunks, 10.0)
    assert np.max(np.abs(q / 10.0 - dct_matrix(50) @ chunks)) <= 0.05 + 1e-12
    # Footing 3: with a causal mask, position 3 reads positions 1, 2 and 3.
    assert attention_mask([1, 1, 1, 1])[2].tolist() == [True, True, True, False]
    # Section 1: the DCT and the merges are lossless; only the rounding changes the chunk.
    m = dct_matrix(50)
    assert np.allclose(m.T @ (m @ chunks[0]), chunks[0], atol=1e-12)
    q, tokens = encode_chunks(chunks, tok)
    assert all(np.array_equal(expand(t, tok), c.ravel()) for t, c in zip(tokens, q))
    assert rms(dequantize(q, 10.0) - chunks) > 0.0
    # Section 1: jitter 0.10 gives more tokens than no jitter (mean of 8 seeded chunks: 19 against 64).
    count = lambda jitter: float(np.mean([len(t) for t in encode_chunks(jittered(8, jitter, tok), tok)[1]]))
    assert count(0.10) > count(0.0)
    # Section 2: 22 tokens at 0.9 give 0.9^22 = 0.098.
    assert abs(math.exp(-float(postfix_losses(22, 0.9, 0.9).sum())) - 0.098) < 0.001
    # Section 2: one wrong integer has the same RMS error at every frequency.
    assert all(abs(rms(integer_error(20, 10.0, k, 3)) - 3.0 / (10.0 * math.sqrt(20.0))) < 1e-12 for k in range(20))
    # Section 3: 190 ms and 40 ms; a longer prefix keeps the difference.
    fast, flow = answer_times(20.0, 34, 5.0, 10, 2.0)
    fast2, flow2 = answer_times(60.0, 34, 5.0, 10, 2.0)
    assert (fast, flow) == (190.0, 40.0) and fast2 - flow2 == fast - flow and fast - 20.0 == 170.0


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

    # Role palette of interactive_math/curriculum.json. Scale and probability are weights. Horizon and counts are model
    # numbers. Jitter and a wrong integer or token are errors (uncertainty). Measured times are data.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    DIMS = ["x", "y", "gripper"]

    def formula(latex, notes, **numbers):
        """A formula with draggable numbers: name = (start value, minimum, maximum, step, digits, color)."""
        keys = ("value", "min_value", "max_value", "step", "digits", "color")
        parameters = {name: dict(zip(keys, number)) for name, number in numbers.items()}
        return mo.ui.anywidget(TangleLatex(latex=latex, parameters=parameters, notes=notes, theme="light"))

    def plot(code, width, height, **data):
        """An Observable Plot. `code` holds the scales and marks, and `data` gives its variables."""
        return ObservablePlot("Plot.plot({ width, height, " + code + " })", variables=data, width=width, height=height)

    def strip_plot(tokens, tok, right=None, mark=None):
        """The integer list as a strip with 30 integers in a row. Each box is one token."""
        cells, boxes, labels = strip(tokens, tok, 30, right, mark)
        return plot(
            """
            marginLeft: 92, marginTop: 4, marginBottom: 4,
            x: { domain: [0, 30], axis: null },
            y: { domain: labels, label: null, tickSize: 0, padding: 0.12 },
            color: { domain: ["zero", "value", "wrong"], range: ["#e4e4e4", "#cfe0f8", "#f5cfae"] },
            marks: [
                Plot.barX(boxes, { x1: "x1", x2: "x2", y: d => labels[d.row], fill: "tone", stroke: "#666666", strokeWidth: 0.8, insetLeft: 1.5, insetRight: 1.5, rx: 3 }),
                Plot.text(cells, { x: "x", y: d => labels[d.row], text: "text", fontSize: 12, fill: d => d.new ? "#a0400a" : "#222222", fontWeight: d => d.new ? 700 : 400 }),
            ],
            """, 1000, 10 + 30 * len(labels), cells=cells, boxes=boxes, labels=labels)

    return DATA, DIMS, MODEL, UNCERTAINTY, WEIGHT, formula, mo, plot, strip_plot


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    # pi0-FAST: an action chunk as a short sentence

    A robot policy plans a chunk: the next actions, one row of numbers for each time step.
    A language model writes tokens, one after the other. $\pi_0$-FAST connects the two.
    It turns the chunk into about 30 tokens, and a vision-language model learns to write them.
    How do the tokens arise, and how does the model learn them? What does one wrong token cost? How long does one answer take?

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The openpi lesson: one real call of $\pi_{{0.5}}$ in its steps, with times | [`integrations/openpi/README.md`](../../integrations/openpi/README.md) |
    | The DCT and the rounding error, step by step | [`learning/02_action_tokenization.py`](../learning/02_action_tokenization.py) |
    | Attention and the cache of keys and values | [`learning/05_attention.py`](../learning/05_attention.py) |
    | The same tokenizer on robot data, next to the official one | [`vla/vla_lab/action_chunk_tokenizers.py`](../../vla/vla_lab/action_chunk_tokenizers.py) |
    | Lessons B and D: token counts and the time of real answers | [`vla/README.md`](../../vla/README.md) |

    | Source on the web | Link |
    |:---|:---|
    | FAST tokens and $\pi_0$-FAST: Pertsch et al. (2025) | [arXiv 2501.09747](https://arxiv.org/abs/2501.09747) |
    | $\pi_0$: Black et al. (2024) | [arXiv 2410.24164](https://arxiv.org/abs/2410.24164) |
    | Prompt, state and action tokens in openpi | [`tokenizer.py`, lines 51 to 139](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/tokenizer.py#L51-L139) |
    | Loss and sampler of $\pi_0$-FAST in openpi | [`pi0_fast.py`, lines 197 to 313](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_fast.py#L197-L313) |
    | The official FAST tokenizer | [`physical-intelligence/fast`](https://huggingface.co/physical-intelligence/fast) |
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
def _(MODEL, UNCERTAINTY, WEIGHT, formula, mo):
    fast_widget = formula(
        r"\begin{aligned}"
        r"a_n &= \text{smooth}_n + \note{nj}{\tangle{jitter}} \cdot \varepsilon_n, \quad n = 0, \dots, \note{nh}{\tangle{H}} - 1 \\"
        r"q_k &= \operatorname{round}\big(\note{ng}{\tangle{gamma}} \cdot C_k\big)"
        r"\end{aligned}",
        {"nj": "jitter: noise on each number", "nh": "$H$: steps in one second", "ng": r"$\gamma$: scale before the rounding"},
        jitter=(0.0, 0.0, 0.2, 0.01, 2, UNCERTAINTY), H=(50, 10, 50, 5, 0, MODEL), gamma=(10, 2, 40, 1, 0, WEIGHT),
    )
    mo.md(r"""
    ## 1. From a chunk to tokens

    A language model writes tokens, so the chunk must become tokens. How few tokens can carry it, and at what error?
    The simple way writes one token for each number: 256 bins, and the token is the index of the bin.
    A chunk of one second at 50 Hz with 3 numbers then needs 150 tokens. Most of them repeat their neighbors. FAST looks at the whole chunk first. It has five steps:

    1. Normalize each action dimension: the 1st percentile of the training data becomes $-1$, and the 99th becomes 1.
    2. Take the discrete cosine transform (DCT) along time, for each dimension. $C_k$ is the share of the cosine with $k$ half waves.
    3. Multiply by the scale $\gamma$ and round to integers $q_k$. This is the only step that loses information (T2).
    4. Write the integers in one list: frequency 0 of all dimensions first, then frequency 1, and so on.
    5. Merge pairs that occur often into one token. This is byte-pair encoding (BPE).

    $$C_k = w_k \sum_{n=0}^{H-1} a_n \cos\!\Big(\frac{\pi}{H}\big(n + \tfrac12\big)k\Big), \qquad w_0 = \sqrt{\tfrac1H}, \quad w_k = \sqrt{\tfrac2H}.$$

    The weights $w_k$ keep lengths (T1). The official code uses them, and the paper does not state them.
    Sources: Pertsch et al. (2025), section V-B and Algorithm 1. The notebook
    [`learning/02_action_tokenization.py`](../learning/02_action_tokenization.py) explains the DCT itself.

    The toy chunk lasts one second. It has $H$ steps of 3 numbers: $x$, $y$ and the gripper opening.
    Jitter is seeded noise on each normalized number. The toy tokenizer learns up to 200 merges from 120 other chunks. It learns them again for each $\gamma$ and $H$.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return (fast_widget,)


@app.cell(hide_code=True)
def _(DIMS, fast_widget, mo, plot, strip_plot):
    _h, _gamma, _jitter = int(fast_widget.values["H"]), float(fast_widget.values["gamma"]), round(fast_widget.values["jitter"], 3)
    _tok, _naive = fit_tokenizer(_h, _gamma), 3 * _h
    # Eight test chunks at each jitter of the right plot. The first one at your jitter is the chunk on the left.
    _grid = sorted({round(0.025 * _i, 3) for _i in range(9)} | {_jitter})
    _chunks = np.concatenate([jittered(8, _s, _tok) for _s in _grid])
    _q, _tokens = encode_chunks(_chunks, _tok)
    _counts = np.reshape([len(_t) for _t in _tokens], (-1, 8)).mean(axis=1)
    _nonzero = np.count_nonzero(_q.reshape(len(_grid), 8, -1), axis=2).mean(axis=1)
    _now = 8 * _grid.index(_jitter)
    _chunk, _mine, _decoded = _chunks[_now], _tokens[_now], decode_tokens(_tokens[_now], _tok)
    _chunk_plot = plot(
        """
        marginLeft: 45, color: { legend: true, domain: dims, range: ["#246bce", "#147a68", "#6f5cbd"] },
        x: { label: "step n" }, y: { domain: [-1.7, 1.7], grid: true, label: "normalized action" },
        marks: [
            Plot.dot(rows, { x: "n", y: "a", fill: "dim", r: 2.2, fillOpacity: 0.6, clip: true }),
            Plot.line(rows, { x: "n", y: "d", stroke: "dim", strokeWidth: 2, clip: true }),
        ],
        """, 470, 300, dims=DIMS,
        rows=[{"n": _n, "a": float(_chunk[_n, _d]), "d": float(_decoded[_n, _d]), "dim": _dim} for _d, _dim in enumerate(DIMS) for _n in range(_h)])
    _names = ["256 bins", "integers that are not 0", "FAST tokens"]
    _count_plot = plot(
        """
        marginLeft: 45, color: { legend: true, domain: names, range: ["#444444", "#b45b1b", "#246bce"] },
        x: { domain: [0, 0.2], label: "jitter" }, y: { domain: [0, top], grid: true, label: "per chunk, mean of 8 chunks" },
        marks: [
            Plot.ruleY([0]),
            Plot.line(rows, { x: "s", y: "y", stroke: "what", strokeWidth: 2.5 }),
            Plot.dot(rows.filter(d => d.s === now), { x: "s", y: "y", fill: "what", r: 5 }),
        ],
        """, 470, 300, names=_names, top=1.08 * _naive, now=_jitter,
        rows=[{"s": _s, "y": float(_y), "what": _what} for _what, _ys in zip(_names, (np.full(len(_grid), _naive), _nonzero, _counts))
              for _s, _y in zip(_grid, _ys)])
    _error = rms(_decoded - _chunk)
    _mm = 500.0 * rms((_decoded - _chunk)[:, 0]) * float(_tok["bounds"][1][0] - _tok["bounds"][0][0])
    _table = "\n    ".join(f"| {_data} | {_values} | {_fast:g} | {_values / _fast:.1f} | {_source} |" for _data, _values, _fast, _source in measured_counts())
    mo.vstack([fast_widget, mo.hstack([_chunk_plot, _count_plot], justify="start", align="end", gap=1, wrap=True), strip_plot(_mine, _tok), mo.md(rf"""
    Left: the normalized chunk (dots) and its decode from the tokens (lines). Right: tokens for each chunk. The dots mark your jitter.
    Below: the integers of the left chunk, in the order of the list. It starts with $x$, $y$ and gripper of frequency 0. Each box is one token. A gray box holds only zeros.

    **Analogy.** A recording stores the sound at each millisecond. A score is shorter: a few notes, and one sign for a long rest.
    The DCT finds the notes, and a merged token is the sign for the rest.

    **Do.** Predict first, then drag to check:

    1. Keep the jitter at 0 and lower $H$ from 50 to 10. The bins need a fifth of the tokens. What does FAST need?
    2. Set $H = 50$ and raise the jitter to 0.10. Where do the new integers appear in the strip?
    3. Set the jitter back to 0 and raise $\gamma$ to 40. What do you pay for the smaller error?

    **Observe.** This chunk has {_naive} numbers, so 256 bins need {_naive} tokens. FAST needs {len(_mine)}.
    Only {int(np.count_nonzero(_q[_now]))} integers are not 0, and the longest token stands for {max(len(_tok["table"][int(_t)]) for _t in _mine)} integers.
    The RMS error is ${_error:.4f}$ in normalized units, or {_mm:.1f} mm in $x$. The rounding allows at most $1/(2\gamma) = {0.5 / _gamma:.4f}$.

    The comparison is fair only at equal error. 256 bins have an RMS error of ${2.0 / 255.0 / math.sqrt(12.0):.4f}$, so they are {"more" if _error > 2.0 / 255.0 / math.sqrt(12.0) else "less"} exact here.
    About {bins_for(_error):.0f} bins give the error of FAST. They still need {_naive} tokens, because the number of bins does not change the count.

    | One second of real robot motion | Bin tokens | FAST tokens | Ratio | Source |
    |:---|---:|---:|---:|:---|
    {_table}

    The toy and the table agree. The number of FAST tokens follows the motion. The number of bin tokens follows the clock.
    """).style(display="block")], gap=0.6)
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
def _(MODEL, WEIGHT, formula, mo):
    loss_widget = formula(
        r"\begin{aligned}"
        r"\text{flags} &: \ \note{np}{\tangle{P}} \text{ zeros, then } \note{na}{\tangle{A}} \text{ ones} \\[4pt]"
        r"L &= -\frac{1}{\tangle{A}}\Big[(\tangle{A} - 1) \cdot \log \note{nq}{\tangle{p}} + \log \note{n4}{\tangle{p4}}\Big]"
        r"\end{aligned}",
        {"np": "$P$: prefix tokens", "na": "$A$: postfix tokens", "nq": "$p$: chance of each right token", "n4": "$p_4$: first FAST token"},
        P=(14, 4, 24, 1, 0, MODEL), A=(22, 6, 40, 1, 0, MODEL), p=(0.9, 0.3, 0.99, 0.01, 2, WEIGHT), p4=(0.4, 0.01, 0.99, 0.01, 2, WEIGHT),
    )
    _before, _after = frame_tokens()
    mo.md(rf"""
    ## 2. The policy as a language model

    Section 1 turned a chunk into tokens. Which network writes them, and what does it learn from?
    $\pi_0$-FAST has no separate network for actions. One model reads the images, the sentence and the state, and then writes the action tokens.
    It needs no new vocabulary: openpi maps the FAST tokens to ids near the end of the vocabulary of PaliGemma.

    | Part of the sequence | Start flag | In the loss? | Each token reads |
    |:---|:---:|:---:|:---|
    | Prefix: images, `Task: ...`, `State: ...` with each number in 256 bins | 0 | no | the whole prefix |
    | `Action: ` ({_before} tokens) | 1 | yes | the prefix and the postfix up to itself |
    | The FAST tokens | 1 | yes | the prefix and the postfix up to itself |
    | A vertical bar and the end token ({_after} tokens) | 1 | yes | the prefix and the postfix up to itself |

    The cumulative sum of the start flags gives the block number $c_i$ of each token. Token $i$ can read token $j$ if $c_j \le c_i$.
    The prefix is one block. Each postfix token starts a new block, so it cannot read the tokens after it.
    The chain rule (T3) turns the probability of the chunk into a product. The loss is its negative logarithm:

    $$-\log p(a) = -\sum_{{i=1}}^{{A}} \log p(y_i \mid y_{{<i}},\, \text{{prefix}}).$$

    openpi divides this sum by the number $A$ of postfix tokens. Each output predicts the next token, so the last prefix token predicts the first postfix token.
    Sources: [`tokenizer.py`, lines 91 to 96](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/tokenizer.py#L91-L96), and `pi0_fast.py`,
    [lines 23 to 47](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_fast.py#L23-L47) and [209 to 233](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_fast.py#L209-L233).

    The toy gives the right token the probability $p$ at each place. Only the first FAST token is harder: it is postfix token {_before + 1}, and it gets $p_{_before + 1}$.
    """)
    return (loss_widget,)


@app.cell(hide_code=True)
def _(loss_widget, mo, plot):
    _prefix, _postfix, _p = int(loss_widget.values["P"]), int(loss_widget.values["A"]), loss_widget.values["p"]
    _size, _losses = _prefix + _postfix, postfix_losses(_postfix, _p, loss_widget.values["p4"])
    # Each row of the mask is one run of allowed tokens that starts at the first token. Two bars draw it.
    _reach = attention_mask([0] * _prefix + [1] * _postfix).sum(axis=1)
    _mask_plot = plot(
        """
        marginLeft: 45, marginBottom: 38,
        color: { legend: true, domain: ["reads the prefix", "reads the postfix"], range: ["#9fcabf", "#86aee6"] },
        x: { domain: [0, size + 1.5], label: "token that is read" }, y: { domain: [size, 0], label: "token that reads" },
        marks: [
            Plot.rect(reach, { x1: 0, x2: d => Math.min(d, prefix), y1: (d, i) => i, y2: (d, i) => i + 1, fill: () => "reads the prefix", stroke: "white", strokeWidth: 0.6 }),
            Plot.rect(reach, { x1: prefix, x2: d => Math.max(d, prefix), y1: (d, i) => i, y2: (d, i) => i + 1, fill: () => "reads the postfix", stroke: "white", strokeWidth: 0.6 }),
            Plot.ruleX([prefix], { stroke: "#444444", strokeDasharray: "4,3" }), Plot.ruleY([prefix], { stroke: "#444444", strokeDasharray: "4,3" }),
            Plot.dot(d3.range(prefix - 1, size - 1), { x: size + 0.8, y: d => d + 0.5, fill: "#a23b78", r: 2.6 }),
        ],
        """, 430, 370, reach=[int(_r) for _r in _reach], size=_size, prefix=_prefix)
    _loss_plot = plot(
        """
        marginLeft: 45, marginBottom: 38,
        x: { domain: [0, size + 1.5], label: "token in the sequence" }, y: { domain: [0, top], grid: true, label: "−log p of the right token" },
        marks: [
            Plot.rect([0], { x1: 0, x2: prefix, y1: 0, y2: top, fill: "#9fcabf", fillOpacity: 0.35 }),
            Plot.text(["no loss"], { x: prefix / 2, y: top / 2, fontSize: 13 }),
            Plot.rectY(losses, { x1: (d, i) => prefix + i + 0.1, x2: (d, i) => prefix + i + 0.9, y: d => d, fill: (d, i) => i === first ? "#b45b1b" : "#a23b78" }),
            Plot.ruleY([mean], { stroke: "#222222", strokeDasharray: "5,3", strokeWidth: 1.5 }), Plot.ruleY([0]),
        ],
        """, 500, 340, losses=[float(_l) for _l in _losses], size=_size, prefix=_prefix, first=frame_tokens()[0], mean=float(_losses.mean()),
        top=max(0.5, 1.15 * float(_losses.max())))
    _sum = float(_losses.sum())
    mo.vstack([loss_widget, mo.hstack([_mask_plot, _loss_plot], justify="start", align="end", gap=1, wrap=True), mo.md(rf"""
    Left: the attention mask. An empty place is blind. A magenta dot marks an output that enters the loss.
    Right: the loss of each token. Orange is the first FAST token. The dashed line is the mean $L$.

    **Analogy.** A student writes an essay below a question. The teacher marks the essay, not the question.
    The student sees the whole question at once. Of the essay, the student sees only the words that are already on the paper.

    **Do.** Predict first, then drag to check:

    1. Raise $A$ from 22 to 40. What happens to $L$, and what happens to the probability of the whole answer?
    2. Raise $P$. Which rows of the mask grow? Does $L$ change?
    3. Set $p = 0.99$ and lower $p_4$ to 0.10. Which share of the loss does one token hold?

    **Observe.** The loss is $L = {float(_losses.mean()):.3f}$. The sum over the postfix is ${_sum:.2f}$.
    So the model writes the complete right answer with the probability $e^{{-{_sum:.2f}}} = {100.0 * math.exp(-_sum):.1f}$ %.
    The first FAST token holds {100.0 * float(_losses[frame_tokens()[0]]) / _sum:.0f} % of the sum. Each extra token multiplies the probability by $p = {_p:.2f}$, so a short answer helps.

    The first FAST token starts with the lowest frequency of the first dimension. It says where the motion lies on average.
    If left and right are both good, it can give both a high probability. The later tokens read the choice and follow it.
    Pertsch et al. (2025), section V-B, report more stable rollouts with the low frequencies first.
    Their section IV explains the weakness of one token per number. At a high control rate, each new token adds almost no information.
    """).style(display="block")], gap=0.6)
    return


@app.cell(hide_code=True)
def _(MODEL, UNCERTAINTY, formula, mo):
    integer_widget = formula(
        r"q_k \leftarrow q_k + \note{ne}{\tangle{e}}, \qquad k = \note{nk}{\tangle{k}}, \qquad \text{RMS}(\Delta a) = \frac{|\tangle{e}|}{10 \cdot \sqrt{20}}",
        {"ne": "$e$: error in integer steps", "nk": "$k$: frequency"},
        e=(6, -15, 15, 1, 0, UNCERTAINTY), k=(0, 0, 19, 1, 0, MODEL),
    )
    demo = demo_case()
    mo.md(rf"""
    ### What one wrong integer costs

    A trained policy still makes mistakes. Which mistakes hurt the robot most?
    Suppose that the integer of frequency $k$ is wrong by $e$. The inverse DCT adds one cosine to the chunk of this dimension:

    $$\Delta a_n = \frac{{e}}{{\gamma}}\, w_k \cos\!\Big(\frac{{\pi}}{{H}}\big(n + \tfrac12\big)k\Big), \qquad \text{{RMS}}(\Delta a) = \frac{{|e|}}{{\gamma\sqrt{{H}}}}.$$

    The RMS error does not depend on $k$ (T1): the same integer error costs the same at each frequency. Two other facts make the low frequencies more important.
    First, they push many steps in one direction. This error adds up if each action is a small step, as in
    [the LIBERO data](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L332-L333). Second, their integers are large. A policy that misses a low frequency makes a large error.

    From here on, the chunk is fixed: $H = {demo["tok"]["horizon"]}$, $\gamma = {demo["tok"]["scale"]:.0f}$ and a jitter of 0.02. The wrong integer is in dimension $y$.
    """)
    return demo, integer_widget


@app.cell(hide_code=True)
def _(demo, integer_widget, mo, plot):
    _k, _e, _h, _scale = int(integer_widget.values["k"]), int(integer_widget.values["e"]), demo["tok"]["horizon"], demo["tok"]["scale"]
    _right, _change = decode_tokens(demo["tokens"], demo["tok"])[:, 1], integer_error(_h, _scale, _k, _e)
    _action_plot = plot(
        """
        marginLeft: 45, color: { legend: true, domain: ["right integers", "one wrong integer"], range: ["#444444", "#b45b1b"] },
        x: { label: "step n" }, y: { domain: [-1.4, 1.4], grid: true, label: "y, normalized" },
        marks: [Plot.line(rows, { x: "n", y: "y", stroke: "what", strokeWidth: 2.5, clip: true })],
        """, 330, 280, rows=[{"n": _n, "y": float(_y), "what": _what} for _what, _ys in (("right integers", _right), ("one wrong integer", _right + _change))
                             for _n, _y in enumerate(_ys)])
    _sums = [float(_s) for _s in np.cumsum(_change)]
    _sum_plot = plot(
        """
        marginLeft: 45, x: { label: "step n" }, y: { domain: [-top, top], grid: true, label: "sum of the errors up to step n" },
        marks: [Plot.ruleY([0]), Plot.areaY(sums, { fill: "#b45b1b", fillOpacity: 0.25 }), Plot.line(sums, { x: (d, i) => i, y: d => d, stroke: "#b45b1b", strokeWidth: 2.5 })],
        """, 330, 250, sums=_sums, top=max(1.0, 1.1 * max(map(abs, _sums))))
    # RMS error if the policy writes 0 at one frequency of y: the mean over 100 seeded chunks, next to the flat line of e.
    _unit = 1.0 / (_scale * math.sqrt(_h))
    _lost = np.abs(quantize(jittered(100, 0.02, demo["tok"], seed=5), _scale)[:, :, 1]).mean(axis=0) * _unit
    _cost_plot = plot(
        """
        marginLeft: 45, x: { label: "frequency k", ticks: [0, 5, 10, 15], domain: [-0.6, 19.6] }, y: { domain: [0, 0.5], grid: true, label: "RMS error of the chunk" },
        marks: [
            Plot.rectY(lost, { x1: (d, i) => i - 0.4, x2: (d, i) => i + 0.4, y: d => d, fill: "#246bce", fillOpacity: 0.7 }),
            Plot.ruleY([now], { stroke: "#b45b1b", strokeWidth: 2.5 }), Plot.dot([now], { x: k, y: now, fill: "#b45b1b", r: 5 }), Plot.ruleY([0]),
        ],
        """, 330, 250, lost=[float(_l) for _l in _lost], now=abs(_e) * _unit, k=_k)
    _peak = lambda _f: running_sum_peak(_h, _scale, _f, _e)
    mo.vstack([integer_widget, mo.hstack([_action_plot, _sum_plot, _cost_plot], justify="start", align="end", gap=1, wrap=True), mo.md(rf"""
    Left: the decoded $y$ with the right integers and with one wrong integer. Middle: the sum of the errors up to each step.
    Right: the cost for each frequency. The orange line is your error $e$, the same for all $k$.
    A blue bar is the mean cost of a lost integer: the policy writes 0 instead. The mean is over 100 chunks.

    **Do.** Predict first, then drag to check:

    1. Drag $k$ from 0 to 19. Which of the three plots keeps its height?
    2. Set $k = 0$, then $k = 1$. Why does the sum of the errors return to 0 at the last step for $k = 1$?
    3. Set $e = 1$. From which $k$ on does a lost integer cost less than this one step?

    **Observe.** Your error of {_e} steps at $k = {_k}$ gives an RMS error of ${abs(_e) * _unit:.4f}$, whatever $k$ is.
    The largest sum of the errors is ${_peak(_k):.2f}$. With the same $e$ it is ${_peak(0):.2f}$ at $k = 0$, ${_peak(1):.2f}$ at $k = 1$ and ${_peak(10):.2f}$ at $k = 10$.
    A lost integer costs ${float(_lost[0]):.3f}$ at $k = 0$ on average, ${float(_lost[2]):.3f}$ at $k = 2$ and ${float(_lost[10]):.3f}$ at $k = 10$.
    So one wrong step is equally bad everywhere. But a missing low frequency is much worse than a missing high one.
    """).style(display="block")], gap=0.6)
    return


@app.cell(hide_code=True)
def _(MODEL, UNCERTAINTY, demo, formula, mo):
    swap_widget = formula(
        r"\text{shift} = \note{nl}{\tangle{l}} - \ell_j, \qquad j = \note{nj}{\tangle{j}}",
        {"nl": r"$\ell'$: integers in the wrong token", "nj": "$j$: place of the wrong token"},
        l=(2, 1, 4, 1, 0, UNCERTAINTY), j=(5, 1, len(demo["tokens"]), 1, 0, MODEL),
    )
    mo.md(rf"""
    ### What one wrong token costs

    A policy writes tokens, not integers. So the worse mistake is a wrong token. One token stands for one integer or for many.
    Suppose that the right token $j$ stands for $\ell_j$ integers, and the wrong one stands for $\ell'$.
    Then every later integer moves by $\ell' - \ell_j$ places. An integer of $x$ can land on $y$, or on another frequency.

    The decoder knows how many integers a chunk must have: here ${demo["tok"]["horizon"]} \cdot 3 = {demo["q"].size}$.
    With any other number, the official decoder does not guess. It returns zeros for all normalized actions.
    The last step of openpi maps 0 to the middle between the 1st and the 99th percentile.
    Sources: `decode` in `processing_action_tokenizer.py` of `physical-intelligence/fast`, and
    [`transforms.py`, lines 175 to 181](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/transforms.py#L175-L181).

    This chunk has {len(demo["tokens"])} tokens. The toy replaces token $j$ and keeps all later tokens.
    A real policy writes the later tokens after it has read the wrong one, so they can change too.
    """)
    return (swap_widget,)


@app.cell(hide_code=True)
def _(DIMS, demo, mo, plot, strip_plot, swap_widget):
    _tok, _tokens, _j = demo["tok"], demo["tokens"], int(swap_widget.values["j"]) - 1
    _swapped = wrong_token(_tokens, _j, int(swap_widget.values["l"]), _tok)
    _chunks = {"right tokens": decode_tokens(_tokens, _tok), "shifted integers": decode_tokens(_swapped, _tok, strict=False),
               "official decoder": decode_tokens(_swapped, _tok)}
    _swap_plot = plot(
        """
        marginLeft: 45, color: { legend: true, domain: names, range: ["#444444", "#246bce", "#b45b1b"] },
        fx: { domain: dims, label: null }, x: { label: "step n" }, y: { domain: [-2.2, 2.2], grid: true, label: "normalized action" },
        marks: [
            Plot.frame({ stroke: "#cccccc" }),
            ...names.map((name, i) => Plot.line(rows.filter(d => d.what === name), { fx: "dim", x: "n", y: "y", stroke: "what", strokeWidth: 2.5, strokeDasharray: i === 2 ? "5,3" : "none", clip: true })),
        ],
        """, 1000, 280, names=list(_chunks), dims=DIMS,
        rows=[{"n": _n, "y": float(_c[_n, _d]), "what": _what, "dim": _dim} for _what, _c in _chunks.items() for _d, _dim in enumerate(DIMS) for _n in range(len(_c))])
    _old, _new = _tok["table"][int(_tokens[_j])], _tok["table"][int(_swapped[_j])]
    _shift = len(_new) - len(_old)
    _text = (f"All later integers move by {abs(_shift)} {'place' if abs(_shift) == 1 else 'places'} to the {'right' if _shift > 0 else 'left'}. "
             f"The list now has {demo['q'].size + _shift} integers instead of {demo['q'].size}, so the official decoder returns zeros."
             if _shift else "Both tokens stand for the same number of integers, so nothing shifts, and both decodes agree.")
    if _shift and _shift % 3 == 0:
        _text += " The shift is a multiple of 3, so each integer stays in its dimension and changes only its frequency."
    _off = {_what: [rms(_c[:, _d] - _chunks["right tokens"][:, _d]) for _d in range(3)] for _what, _c in _chunks.items()}
    _table = "\n    ".join(f"| {_n} | {_a:.3f} | {_b:.3f} | {_m:.3f} m |" for _n, _a, _b, _m in
                           zip(DIMS, _off["shifted integers"], _off["official decoder"], denormalize(np.zeros(3), _tok["bounds"])))
    mo.vstack([swap_widget, mo.md("The right tokens, with token $j$ in orange:"), strip_plot(_tokens, _tok, mark=_j),
               mo.md("After the error. A bold orange number differs from the right integer at its place:"),
               strip_plot(_swapped, _tok, right=demo["q"].ravel(), mark=_j), _swap_plot, mo.md(rf"""
    Gray: the chunk of the right tokens. Blue: the decode if the decoder cuts the list, or fills it with zeros at the end. Dashed orange: the official decoder.

    **Do.** Predict first, then drag to check:

    1. Set $j = 5$ and $\ell' = 1$. The right token stands for one integer too. Which dimension changes?
    2. Keep $j = 5$ and set $\ell' = 2$. Why do all three dimensions change now?
    3. Set $\ell' = 4$ and move $j$ to the last token. Why is the blue line close to the gray line, and the official result still 0?

    **Observe.** Token {_j + 1} was $({", ".join(map(str, _old))})$ and is now $({", ".join(map(str, _new))})$. {_text}

    | Dimension | RMS error, shifted integers | RMS error, official decoder | Value of a normalized 0 |
    |:---|---:|---:|---:|
    {_table}

    The middle value is a real command. If the actions are small steps in both directions, the middle is near 0 and the arm almost stops.
    The toy has absolute positions, so there the middle value moves the gripper to the middle of the data. The rule also has a good side: a program can count the integers before the robot moves.
    """).style(display="block")], gap=0.6)
    return


@app.cell(hide_code=True)
def _(mo):
    check_loss = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_loss])
    return (check_loss,)


@app.cell(hide_code=True)
def _(check_loss, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_loss.value)})
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, formula, mo):
    _h200 = measured_times()["H200 NVL"]
    time_widget = formula(
        r"\begin{aligned}"
        r"T_{\text{FAST}} &= \note{np}{\tangle{P}} + \note{nn}{\tangle{n}} \cdot \note{nt}{\tangle{t}} \\"
        r"T_{\pi_0} &= \tangle{P} + \note{ns}{\tangle{N}} \cdot \note{nf}{\tangle{f}}"
        r"\end{aligned}",
        {"np": "$T_P$: prefix pass in ms", "nn": "$n$: tokens of the answer", "nt": "ms for one token pass", "ns": "$N$: flow steps", "nf": "ms for one flow step"},
        P=(_h200["prefix"], 5, 60, 0.1, 1, DATA), n=(34, 6, 120, 1, 0, MODEL), t=(5.5, 0.5, 25, 0.1, 1, DATA),
        N=(10, 1, 50, 1, 0, MODEL), f=(_h200["flow_step"], 0.5, 10, 0.01, 2, DATA),
    )
    _h, _a, _r = measured_times().values()
    mo.md(rf"""
    ## 3. The time of one answer

    A robot waits for each answer, so its time matters as much as its error. What sets that time?
    Both models first read the images and the text in one prefix pass. They keep its keys and values in a cache.
    Then $\pi_0$-FAST runs the whole language model once for each token. $\pi_0$ runs its smaller action expert once for each flow step.
    Passes in a row add their times (T4):

    $$T_{{\text{{FAST}}}} = T_P + n\,t_{{\text{{token}}}}, \qquad T_{{\pi_0}} = T_P + N\,t_{{\text{{flow}}}}.$$

    Here $n$ counts all postfix tokens, the end token too. The loop of openpi runs one pass for each of them. It does not use the result of the last pass.
    Sources: [`pi0_fast.py`, lines 273 to 312](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_fast.py#L273-L312) and
    [`pi0.py`, lines 228 to 279](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L228-L279).

    | GPU | What | Time | Source |
    |:---|:---|---:|:---|
    | NVIDIA H200 NVL | `pi05_libero`, prefix pass | {_h["prefix"]:.1f} ms | `integrations/openpi/README.md` |
    | NVIDIA H200 NVL | `pi05_libero`, one flow step | {_h["flow_step"]:.2f} ms | `integrations/openpi/README.md` |
    | NVIDIA A100, 40 GB | `pi0_fast_droid`, whole call | {_a["fast"]:.1f} ms | lesson D of `vla/README.md` |
    | NVIDIA A100, 40 GB | `pi05_droid`, whole call with 10 flow steps | {_a["pi05"]:.1f} ms | lesson D of `vla/README.md` |
    | NVIDIA RTX 4090 | $\pi_0$, all work before the flow | {_r["prefix"]:.0f} ms | Black et al. (2024), Table I |
    | NVIDIA RTX 4090 | $\pi_0$, one flow step | {_r["flow_step"]:.1f} ms | Black et al. (2024), Table I |
    | NVIDIA RTX 4090 | $\pi_0$ with FAST, whole answer with {_r["tokens"][0]} to {_r["tokens"][1]} tokens | about {_r["fast"]:.0f} ms | Pertsch et al. (2025), section VI-E |

    Compare times only inside one GPU. The formula starts with the two H200 values. $\pi_{{0.5}}$ has the same sampler loop as $\pi_0$. The start value of $n$ is 34: Pertsch et al. (2025) report 29 FAST tokens for DROID, and the frame around them adds {sum(frame_tokens())}.
    The table has no time for a single token pass. The start value of 5.5 ms is an estimate from the A100 rows, and the text below shows how.
    """)
    return (time_widget,)


@app.cell(hide_code=True)
def _(mo, plot, time_widget):
    _prefix, _n, _token, _steps, _flow = (time_widget.values[_name] for _name in ("P", "n", "t", "N", "f"))
    _fast_ms, _flow_ms = answer_times(_prefix, _n, _token, _steps, _flow)
    _even = _steps * _flow / _token
    _bars = [{"model": _m, "x1": 0.0, "x2": _prefix, "what": "prefix pass"} for _m in ("pi0-FAST", "pi0")]
    for _m, _count, _pass, _what in (("pi0-FAST", _n, _token, "token pass"), ("pi0", _steps, _flow, "flow step")):
        _bars += [{"model": _m, "x1": _prefix + _i * _pass, "x2": _prefix + (_i + 1) * _pass, "what": _what} for _i in range(int(_count))]
    _timeline = plot(
        """
        marginLeft: 75, marginRight: 60, color: { legend: true, domain: ["prefix pass", "token pass", "flow step"], range: ["#999999", "#246bce", "#b45b1b"] },
        x: { domain: [0, 1.02 * Math.max(...times)], grid: true, label: "ms" }, y: { domain: ["pi0-FAST", "pi0"], label: null },
        marks: [
            Plot.barX(bars, { x1: "x1", x2: "x2", y: "model", fill: "what", stroke: "white", strokeWidth: 0.5 }),
            Plot.text(times, { x: d => d, y: (d, i) => ["pi0-FAST", "pi0"][i], text: d => `${d.toFixed(0)} ms`, dx: 6, textAnchor: "start", fontSize: 13 }),
        ],
        """, 560, 220, bars=_bars, times=[_fast_ms, _flow_ms])
    _curve = plot(
        """
        marginLeft: 50, color: { legend: true, domain: ["pi0-FAST", "pi0"], range: ["#246bce", "#b45b1b"] },
        x: { domain: [0, 120], label: "tokens n of the answer" }, y: { domain: [0, top], grid: true, label: "time of one answer in ms" },
        marks: [
            Plot.ruleX(even <= 120 ? [even] : [], { stroke: "#222222", strokeDasharray: "4,3" }),
            Plot.line(rows, { x: "n", y: "ms", stroke: "model", strokeWidth: 2.5 }),
            Plot.dot(rows.filter(d => d.n === now), { x: "n", y: "ms", fill: "model", r: 5 }),
        ],
        """, 420, 290, even=_even, now=_n, top=1.08 * max(_prefix + 120 * _token, _flow_ms),
        rows=[{"n": _x, "ms": _t, "model": _m} for _x in (0, _n, 120) for _m, _t in zip(("pi0-FAST", "pi0"), answer_times(_prefix, _x, _token, _steps, _flow))])
    _a, _r = measured_times()["A100"], measured_times()["RTX 4090"]
    _first = "$\\pi_0$ answers first" if _flow_ms < _fast_ms else "$\\pi_0$-FAST answers first" if _fast_ms < _flow_ms else "both are equally fast"
    mo.vstack([time_widget, mo.hstack([_timeline, _curve], justify="start", align="end", gap=1, wrap=True), mo.md(rf"""
    Left: one answer of each model on a time line. Each block is one pass through a network.
    Right: the time against the number of tokens. At the dashed line both models are equally fast.

    **Analogy.** Two clerks read the same file once. One writes the answer word by word and looks at every word before the next.
    The other makes a rough sketch of the whole answer and corrects all of it a few times.

    **Do.** Predict first, then drag to check:

    1. Raise the prefix pass to 60 ms. Does the difference between the two answers change?
    2. Lower $n$. Can the answer be short enough to make both models equally fast?
    3. Type the values of the RTX 4090: 46 ms, 45 tokens, 15.6 ms, 10 steps, 2.7 ms. How large is the factor?

    **Observe.** $\pi_0$-FAST needs {_fast_ms:.0f} ms and $\pi_0$ needs {_flow_ms:.0f} ms, so {_first}. The factor is {_fast_ms / _flow_ms:.1f}.
    Both are equally fast at $n = N\,t_{{\text{{flow}}}}/t_{{\text{{token}}}} = {_even:.1f}$ tokens. The frame alone has {sum(frame_tokens())} tokens.
    The prefix pass is the same term in both sums. It changes the factor, but not the difference of {abs(_fast_ms - _flow_ms):.0f} ms.

    The A100 result bounds the time of one token pass. The timer of openpi around the sampler shows {_a["fast_timer"]:.1f} ms for `pi0_fast_droid` and {_a["pi05_timer"]:.1f} ms for `pi05_droid`.
    Suppose that the prefix pass of `pi0_fast_droid` takes at most these {_a["pi05_timer"]:.1f} ms. With $n = {_n:.0f}$ tokens, one token pass then takes {(_a["fast_timer"] - _a["pi05_timer"]) / _n:.1f} to {_a["fast_timer"] / _n:.1f} ms.
    The stored result has no token count, so this range is only as good as your $n$.
    The RTX 4090 values give {(_r["fast"] - _r["prefix"]) / _r["tokens"][1]:.0f} to {(_r["fast"] - _r["prefix"]) / _r["tokens"][0]:.0f} ms. This takes the {_r["prefix"]:.0f} ms of $\pi_0$ as the prefix pass.

    Pertsch et al. (2025) name two reasons for the slow answer. It needs more passes, and each pass runs a language model with 2 billion weights.
    The action expert of $\pi_0$ has 300 million. One flow step also moves all actions of the chunk at once, but token $i + 1$ must wait for token $i$.
    """).style(display="block")], gap=0.6)
    return


@app.cell(hide_code=True)
def _(mo):
    check_time = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_time])
    return (check_time,)


@app.cell(hide_code=True)
def _(check_time, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_time.value)})
    return


@app.cell(hide_code=True)
def _(demo, mo):
    # Fixed tables. No drag changes them, so this cell runs once.
    _show = lambda _t: f"$({', '.join(map(str, demo['tok']['table'][_t]))})$"
    _merges = "\n    ".join(f"| {_i + 1} | {_show(_a)} and {_show(_b)} | {_show(demo['tok']['alphabet'] + _i)} |" for _i, (_a, _b) in enumerate(demo["tok"]["merges"][:5]))

    def _measure(_horizon, _scale, _jitter):
        _tok = fit_tokenizer(_horizon, _scale)
        _chunks = jittered(40, _jitter, _tok, seed=7)
        _q, _tokens = encode_chunks(_chunks, _tok)
        return float(np.mean([len(_t) for _t in _tokens])), rms(dequantize(_q, _scale) - _chunks)

    _rows = []
    for _horizon, _scale in ((50, 5.0), (50, 10.0), (50, 20.0), (50, 40.0), (20, 10.0), (10, 10.0)):
        (_n0, _e0), (_n1, _e1) = _measure(_horizon, _scale, 0.0), _measure(_horizon, _scale, 0.1)
        _rows.append(f"| {_horizon} | {_scale:.0f} | {3 * _horizon} | {_n0:.1f} | {_e0:.4f} | {_n1:.1f} | {_e1:.4f} |")
    _table = "\n    ".join(_rows)
    _h200 = measured_times()["H200 NVL"]
    mo.vstack([mo.md("## 4. Derivations"), mo.accordion({
        "Derivation: what the merges do, and why they lose nothing": mo.md(rf"""
    Why merge at all? Most integers of a smooth chunk are 0, and their runs repeat in every chunk.
    Byte-pair encoding starts with one token for each integer. It counts all pairs of neighbors in the training chunks.
    The most frequent pair becomes a new token. Then it counts again, until the vocabulary is full. These are the first merges of the toy tokenizer of section 2:

    | Merge | Two neighbors | New token stands for |
    |---:|:---|:---|
    {_merges}

    Runs of zeros come first. The flatten order helps: the zeros of the high frequencies lie together at the end of the list.
    Each token is a fixed list of integers. The decoder writes the lists one after the other, and the exact integers are back.
    A merge replaces two tokens by one, so the count never grows. Tests: `test_merges_on_the_usual_example`, `test_merges_match_a_slow_list_version`, `test_round_trip_loses_only_the_rounding`.
    """),
        "Measurement: tokens against error and control rate": mo.md(rf"""
    Why measure? The toy shows how tokens and error trade against the scale and the control rate.
    Each row uses its own toy tokenizer and 40 chunks that the tokenizer did not see. The motion always lasts one second.

    | $H$ | $\gamma$ | Bin tokens | FAST tokens, smooth | RMS error | FAST tokens, jitter 0.10 | RMS error |
    |---:|---:|---:|---:|---:|---:|---:|
    {_table}

    With jitter, the rounding error is near $1/(\gamma\sqrt{{12}})$. A smooth chunk has less error, because its many tiny coefficients lose almost nothing.
    A higher control rate adds points on the same smooth curve, so FAST needs few extra tokens for them.
    The coefficients of a fixed motion grow like $\sqrt H$, so some more of them survive the rounding. Jitter is new information at each step.
    """),
        "Derivation: one wrong integer": mo.md(r"""
    Why look at one integer? A policy writes the integers one by one, so a mistake hits one of them first.
    The decoder computes $\hat a = M^\top q/\gamma$, with the orthonormal DCT matrix $M$. Add $e$ to $q_k$.
    The chunk changes by $\Delta a = \tfrac{e}{\gamma} m_k$, where $m_k$ is row $k$ of $M$. Each row has the length 1 (T1), so

    $$\text{RMS}(\Delta a) = \sqrt{\frac1H \sum_n \Delta a_n^2} = \frac{|e|}{\gamma\sqrt H}.$$

    The frequency does not appear. A lost integer has $e = -q_k$, so it costs $|q_k|/(\gamma\sqrt H)$. The sum of the first $n$ errors uses

    $$\sum_{m=0}^{n-1} \cos\!\Big(\frac{\pi}{H}\big(m + \tfrac12\big)k\Big) = \frac{\sin(\pi k n/H)}{2\sin\big(\pi k/(2H)\big)}, \qquad k \ge 1.$$

    At $n = H$ the numerator is $\sin(\pi k) = 0$: the pushes cancel over the whole chunk. Between, the peak is near $H/(\pi k)$ for small $k$.
    For $k = 0$ the sum grows with each step up to $\tfrac{|e|}{\gamma}\sqrt H$.
    Test: `test_each_frequency_costs_the_same_rms_error` changes each integer, decodes, and compares all three formulas.
    """),
        "Derivation: the mask and the loss fit together": mo.md(r"""
    Why must the mask and the loss fit? The loss multiplies the chances of each token given the tokens before it (T3).
    All prefix flags are 0, so all prefix tokens have the block number 0. They read each other and no postfix token.
    Postfix token $i$ has the block number $i$. The rule $c_j \le c_i$ allows the prefix and the postfix tokens $1, \dots, i$.
    Its output predicts token $i + 1$, so this probability is $p(y_{i+1} \mid y_{\le i}, \text{prefix})$.
    The product of these terms is the probability of the whole answer, with no approximation. Over all possible answers it adds up to 1.

    The mask also makes the cache exact. An earlier token never reads a later one, so its keys and values stay valid.
    In training the model reads the right earlier tokens. In an answer it reads its own tokens, so an early mistake reaches all later ones.
    Tests: `test_mask_matches_the_rule_in_loops`, `test_masked_loss_is_the_chain_rule`.
    """),
        "Derivation: when both models are equally fast": mo.md(rf"""
    Why compare the sums? Each model adds the times of its passes (T4), so equal sums mean equal speed.
    Set $T_P + n\,t_{{\text{{token}}}} = T_P + N\,t_{{\text{{flow}}}}$. The prefix pass cancels, and $n = N\,t_{{\text{{flow}}}}/t_{{\text{{token}}}}$.
    The real prefixes are similar, not equal. $\pi_0$-FAST reads the state as text, and $\pi_0$ has one state token after the prefix.

    The H200 values test the formula for $\pi_{{0.5}}$: ${_h200["prefix"]} + 10 \cdot {_h200["flow_step"]} = {answer_times(_h200["prefix"], 1, 1.0, 10, _h200["flow_step"])[1]:.1f}$ ms. The sampler took {_h200["sampler"]:.1f} ms.
    A measured total $T$ and a prefix pass between 0 and $T_{{\max}}$ bound one token pass: $(T - T_{{\max}})/n \le t_{{\text{{token}}}} \le T/n$.
    Test: `test_answer_times_count_the_passes_of_the_two_loops`.
    """)})])
    return


@app.cell(hide_code=True)
def _(mo):
    _steps, _dims, _fast, _right, _wrong, _prefix, _token, _flow = 25, 7, 30, 1, 3, 20, 5, 2  # the numbers of the question
    _n = _fast + sum(frame_tokens())
    _times = answer_times(_prefix, _n, _token, 10, _flow)
    mo.vstack([mo.md(rf"""
    ## 5. Teach back

    **Teach back.** A chunk has {_steps} steps of {_dims} numbers, and FAST writes {_fast} tokens for it.

    1. How many tokens do 256 bins need?
    2. One token is wrong. The right token stands for {_right} integer, the wrong one for {_wrong}. What does the official decoder return?
    3. The prefix pass takes {_prefix} ms, a token pass {_token} ms and a flow step {_flow} ms. How long do both models need, with 10 flow steps?

    Answer aloud before you open the answer.
    """).style(display="block"), mo.accordion({"Answer": mo.md(rf"""
    1. One token for each number: ${_steps} \cdot {_dims} = {_steps * _dims}$ tokens.
    2. The list has {_steps * _dims + _wrong - _right} integers instead of {_steps * _dims}. So the decoder returns zeros, and the robot gets the middle of the data range.
    3. With the frame, the answer has ${_fast} + {sum(frame_tokens())} = {_n}$ tokens. $\pi_0$-FAST needs ${_prefix} + {_n} \cdot {_token} = {_times[0]}$ ms, and $\pi_0$ needs ${_prefix} + 10 \cdot {_flow} = {_times[1]}$ ms.
    """)}), mo.md(rf"""
    **Gap check.** If question 1 or 2 was hard, reread section 1 and the last part of section 2. Then drag $j$ and $\ell'$ again.
    If you forgot the tokens around the FAST tokens, read `tokenize` in [`tokenizer.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/tokenizer.py#L64-L117).
    For the flow steps of $\pi_0$, go to [`vla/01_pi0_flow_policy.py`](01_pi0_flow_policy.py).
    """)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md("## 6. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
        mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
    ])
    return


if __name__ == "__main__":
    app.run()
