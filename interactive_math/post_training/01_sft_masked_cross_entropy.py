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
def slots(prompt_len, response_len):
    """Training slots of one run of N = prompt_len + response_len tokens: a list of (input_index, target_index, weight).

    Slot i reads tokens[: i + 1] and predicts tokens[i + 1]. The weight comes from the loss mask of the TARGET token:
    input = tokens[:-1], targets = tokens[1:], weights = mask[1:], as build_sample of the cookbook does.
    """
    tokens = list(range(prompt_len + response_len))
    mask = [0.0] * prompt_len + [1.0] * response_len
    return list(zip(tokens[:-1], tokens[1:], mask[1:]))


@app.function
def shifted_weights(prompt_len, response_len, error):
    """The weights of two silent errors. Both lists have N - 1 values, the right length.

    "late"  = mask[:-1]: the mask is trimmed at the wrong end, so slot i gets the mask of its input token i.
    "early" = mask[2:] + [0]: the mask is shifted twice, so slot i gets the mask of token i + 2.
    """
    mask = [0.0] * prompt_len + [1.0] * response_len
    if error == "late":
        return mask[:-1]
    if error == "early":
        return (mask[2:] + [0.0])[: len(mask) - 1]
    raise ValueError(f"unknown error {error!r}")


@app.function
def trained_targets(weights):
    """Token indices that train: slot i has the target i + 1, and it trains when its weight is not 0."""
    return [i + 1 for i, w in enumerate(weights) if w != 0.0]


@app.function
def example_run(prompt_len, response_len):
    """Words of the toy run: the last prompt_len prompt words, the first response words, then the stop token.

    Each word counts as one token here. A real tokenizer splits text in a different way.
    """
    prompt = ["<user>", "Is", "the", "number", "42", "even", "?", "<assistant>"]
    response = ["Yes", "because", "42", "/", "2", "=", "21"]
    return prompt[len(prompt) - prompt_len:] + response[: response_len - 1] + ["<stop>"]


@app.function
def softmax(logits):
    """p_k = exp(z_k) / sum_j exp(z_j). The largest logit is subtracted first, so exp never overflows."""
    z = np.asarray(logits, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


@app.function
def ce_loss(logits, target, weight):
    """L = -w log softmax(z)_y for one slot."""
    z = np.asarray(logits, dtype=float)
    top = z.max()
    return float(weight * (top + math.log(np.sum(np.exp(z - top))) - z[target]))


@app.function
def ce_grad(logits, target, weight):
    """dL/dz_k = w (p_k - 1[k = y]) for L = -w log softmax(z)_y."""
    grad = softmax(logits)
    grad[target] -= 1.0
    return weight * grad


@app.function
def entropy(q):
    """H(q) = -sum_k q_k log q_k in nats, with 0 log 0 = 0."""
    q = np.asarray(q, dtype=float)
    q = q[q > 0]
    return float(-np.sum(q * np.log(q))) + 0.0


@app.function
def expected_loss(q, p):
    """E_q[L] = -sum_k q_k log p_k: the mean loss per trained token when the data follow q and the model predicts p."""
    q, p = np.asarray(q, dtype=float), np.asarray(p, dtype=float)
    seen = q > 0
    return float(-np.sum(q[seen] * np.log(p[seen])))


@app.function
def kl(q, p):
    """D_KL(q || p) = sum_k q_k log(q_k / p_k) in nats."""
    q, p = np.asarray(q, dtype=float), np.asarray(p, dtype=float)
    seen = q > 0
    return float(np.sum(q[seen] * np.log(q[seen] / p[seen])))


@app.function
def trained_share(prompt_len, response_len):
    """Share of the slots that train, R / (P + R - 1) for P >= 1: the factor between the two means."""
    return response_len / (prompt_len + response_len - 1)


@app.function
def perplexity(mean_loss):
    """exp(mean loss in nats): the number of equally likely tokens that gives the same loss."""
    return math.exp(mean_loss)


@app.function
def teach_back_case():
    """The run of the teach-back question: prompt length and response length."""
    return {"P": 3, "R": 2}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("A run has N tokens. How many slots does it give, and what does slot i read and predict?",
         "N - 1 slots. Slot i reads tokens[:i+1] and predicts tokens[i+1]. "
         "The first token is never a target, and the last token is never an input."),
        ("How do you build input, targets and weights from tokens and a loss mask?",
         "input = tokens[:-1], targets = tokens[1:], weights = mask[1:]. The weight belongs to the target token."),
        ("What does the silent error weights = mask[:-1] train?",
         "Every slot gets the mask of its input token. The first response token never trains. "
         "The length is right, so nothing raises."),
        ("A mask is shifted twice. Which targets get the wrong weight?",
         "The last prompt token trains, and the stop token does not. The model then does not learn to stop."),
        ("What probability does the masked sum of the loss measure?",
         "With weights 0 and 1 it is -log p(response | prompt), by the chain rule of probability."),
        ("What is the gradient of L = -w log softmax(z)_y with respect to the logits?",
         "dL/dz_k = w ($p_{k}$ - 1[k = y]). The components sum to 0. The target logit gets the push w (1 - $p_{y}$)."),
        ("What is the lowest expected cross-entropy on fresh data that follow q?",
         "The entropy H(q), because $E_{q}$[L] = H(q) + KL(q || p) and KL >= 0. Only p = q reaches it."),
        ("Why must the mean loss divide by the sum of the weights and not by the row length?",
         "Prompt slots add 0 to the sum but 1 to the row length. "
         "The mean then falls with a longer prompt, and the model is no better."),
        ("What does a perplexity of 5 mean?",
         "The mean loss is log 5 nats per token: as unsure as a fair choice among 5 tokens."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Chain rule of probability",
         "The probability of a token sequence is the product of the probability of each token, "
         "given all tokens before it."),
        ("T2", "Softmax turns logits into probabilities",
         "The softmax turns logits into probabilities: $p_{k}$ is exp($z_{k}$) divided by the sum of all exp($z_{j}$)."),
        ("T3", "Slot loss: weight times surprise",
         "The loss of one slot is its weight times minus the log-probability of its target token."),
        ("T4", "Log never above its tangent",
         "For every positive number u, log u is at most u - 1. The two are equal only at u = 1."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "Masked sum scores the response", ["T1", "T3"]),
        ("G", "Push: prediction minus target", ["T2", "T3"]),
        ("F", "Loss floor: entropy of the data", ["T3", "T4"]),
        ("D", "Read a fine-tuning log", ["M", "G", "F"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two tokens have the logits 2 and 1. What probability does the softmax give the first token?",
         "0.73", ["0.67", "1.00"],
         r"The softmax compares $e^2$ with $e^1$: $p = e^2 / (e^2 + e^1) = 0.73$. "
         "The answer 0.67 divides the logits themselves, 2 / 3, but logits are no probabilities. "
         "The answer 1.00 gives the larger logit everything. "
         "If this was new, read [Policy gradient](../rl/06_policy_gradient.py), section 1."),
        ("footing", "A model gives p(a) = 0.5 and p(b after a) = 0.4. What is the probability of the pair a, b?",
         "0.2", ["0.9", "0.4"],
         "The product rule multiplies the two factors: 0.5 times 0.4 = 0.2. "
         "The sum 0.9 is larger than p(a) alone, and a pair can never be likelier than its first token. "
         "The answer 0.4 keeps only the last factor. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 1 and its first derivation."),
        ("footing", "Data follow q, and a model predicts p. When is the KL divergence from q to p equal to 0?",
         "Only when p equals q", ["Only when p is uniform", "Only when p is sure of one token"],
         r"Gibbs' inequality: $D_{KL}(q \,\|\, p) \ge 0$, with equality only at $p = q$. "
         "A sure model is far from data that disagree, and a uniform model ignores the data. "
         "If this was new, read [Entropy, cross-entropy and KL divergence](../foundations/08_entropy_kl.py), section 2."),
        (1, "A run has 4 prompt tokens and 4 response tokens. How many of its slots train?",
         "4", ["7", "3", "8"],
         "The run has 4 + 4 - 1 = 7 slots. The slot that reads the last prompt token predicts the first response token. "
         "So all 4 response tokens train (T1). The answer 7 counts the prompt slots too. "
         "The answer 3 forgets the slot of the last prompt token."),
        (1, "A colleague uses mask[:-1] as the weights. Which token loses its training?",
         "The first response token", ["The stop token", "The last prompt token"],
         "mask[:-1] gives slot i the mask of its input token. The slot that predicts the first response token "
         "reads a prompt token, so its weight becomes 0. The other error, the double shift, loses the stop token."),
        (2, "The target token has $p_{y}$ = 0.25, and the weight is 1. What push does its logit get?",
         "+0.75", ["+0.25", "+1.39", "+1.00"],
         r"The push is $w\,(1 - p_y) = 1 - 0.25 = 0.75$: the missing share of probability. "
         r"The answer 0.25 takes the probability itself. The answer 1.39 is the loss $-\log 0.25$, not its slope."),
        (2, "What do the four pushes of one slot sum to?",
         "0", ["1", "The weight w"],
         "The probabilities sum to 1 (T2), and so does the target indicator. "
         "So the gradient sums to w (1 - 1) = 0. What the target gains, the other tokens give up."),
        (3, "Half the data answer Yes, and half answer No. What is the lowest expected loss on fresh data?",
         "0.69 nats", ["0.00 nats", "1.00 nats"],
         "The floor is the entropy of the data: H(q) = log 2 = 0.69 nats. "
         "The answer 1.00 is the entropy of a fair coin in bits, not in nats. "
         "Only memorised training examples get to 0, never fresh data."),
        (3, "The prompts grow from 60 to 300 tokens, and the model stays the same. What does the mean over the whole row do?",
         "It falls", ["It stays the same", "It rises"],
         "The row mean is the trained mean times R / (P + R - 1). A longer prompt adds slots with loss 0. "
         "The mean per trained token stays the same, and that is the one to log."),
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
def test_slots_match_the_table_of_the_documentation():
    # The six-token example of the documentation page "Build samples and loss masks": t0 to t5, a prompt of three tokens.
    table = [(0, 1, 0.0), (1, 2, 0.0), (2, 3, 1.0), (3, 4, 1.0), (4, 5, 1.0)]
    assert slots(3, 3) == table


@app.function
def test_trained_slots_count_the_response_tokens():
    # Brute force over every token of the run: a token trains if it belongs to the response and has a token before it.
    for P in range(0, 9):
        for R in range(1, 9):
            rows = slots(P, R)
            assert len(rows) == P + R - 1
            by_hand = [t for t in range(P + R) if t >= P and t >= 1]
            assert [target for _, target, weight in rows if weight == 1.0] == by_hand
            assert len(by_hand) == (R if P >= 1 else R - 1)


@app.function
def test_the_masked_sum_is_the_probability_of_the_response():
    # A random joint distribution over all 3^5 runs of 5 tokens. The independent value is a ratio of two sums
    # over complete runs: p(response | prompt) = p(prompt and response) / p(prompt). No randomness enters the check.
    joint = np.random.default_rng(0).dirichlet(np.full(3**5, 0.5)).reshape((3,) * 5)

    def prefix(run, n):
        return float(joint[tuple(run[:n])].sum())

    for run in [(0, 1, 2, 0, 1), (2, 2, 0, 1, 1), (1, 0, 0, 2, 2)]:
        logp = [math.log(prefix(run, i + 2) / prefix(run, i + 1)) for i in range(4)]  # the next-token model of slot i
        for P in (1, 2, 3):
            R = 5 - P
            want = -math.log(float(joint[run]) / prefix(run, P))
            masked = -sum(w * logp[i] for i, _, w in slots(P, R))
            assert abs(masked - want) < 1e-12
            for error in ("late", "early"):
                wrong = -sum(w * lp for w, lp in zip(shifted_weights(P, R, error), logp))
                assert abs(wrong - want) > 1e-3


@app.function
def test_wrong_masks_leave_a_response_token_untrained():
    # Train a table of logits (one row per slot, 4 tokens) by gradient descent on the summed loss. The gradient is a
    # central finite difference of -sum w log p, so ce_grad and slots are not used. A row moves only if its slot trains.
    P, R, V, d = 3, 3, 4, 1e-5
    target = [1, 2, 3, 0, 1]  # the target token of each slot: the first response token is slot 2, the stop token slot 4

    def total(table, weights):
        logp = table - np.log(np.exp(table).sum(axis=1, keepdims=True))
        return -sum(w * logp[i, target[i]] for i, w in enumerate(weights))

    learned = {}
    for name, weights in [("right", [0, 0, 1, 1, 1]), ("late", shifted_weights(P, R, "late")),
                          ("early", shifted_weights(P, R, "early"))]:
        table = np.zeros((P + R - 1, V))
        for _ in range(60):
            grad = np.zeros_like(table)
            for k in np.ndindex(*table.shape):
                step = np.zeros_like(table)
                step[k] = d
                grad[k] = (total(table + step, weights) - total(table - step, weights)) / (2.0 * d)
            table -= grad
        p = np.exp(table) / np.exp(table).sum(axis=1, keepdims=True)
        learned[name] = [bool(p[i, target[i]] > 0.9) for i in range(P + R - 1)]
        assert all(abs(p[i, target[i]] - 1.0 / V) < 1e-6 for i in range(P + R - 1) if not learned[name][i])
    assert learned["right"] == [False, False, True, True, True]
    assert learned["late"] == [False, False, False, True, True]   # the first response token stays at 1/V
    assert learned["early"] == [False, True, True, True, False]   # a prompt token trains, the stop token does not


@app.function
def test_gradient_matches_finite_differences():
    # 200 seeded logit vectors. The bound holds for every draw: central differences with d = 1e-5 have an error
    # below 1e-8 here, so the test cannot fail by chance.
    rng, d = np.random.default_rng(1), 1e-5
    for _ in range(200):
        z, y, w = rng.uniform(-3.0, 3.0, 5), int(rng.integers(5)), float(rng.uniform(0.0, 2.0))
        fd = []
        for k in range(5):
            e = np.zeros(5)
            e[k] = d
            up, down = [-w * math.log(math.exp(v[y]) / sum(math.exp(x) for x in v)) for v in (z + e, z - e)]
            fd.append((up - down) / (2.0 * d))
        assert np.allclose(ce_grad(z, y, w), fd, rtol=0.0, atol=1e-8)


@app.function
def test_the_push_vanishes_only_for_a_certain_model():
    # One slot with two tokens: p_y = 1 / (1 + e^-gap). The slope of log(1 + e^-gap) in the gap is the push on the target.
    d = 1e-6
    for gap in (-3.0, 0.0, 2.0, 6.0):
        slope = (math.log1p(math.exp(-gap + d)) - math.log1p(math.exp(-gap - d))) / (2.0 * d)
        push = -ce_grad([gap, 0.0], 0, 1.0)
        assert abs(push[0] - slope) < 1e-8 and abs(push.sum()) < 1e-12
    assert -ce_grad([6.0, 0.0], 0, 1.0)[0] < 0.003


@app.function
def test_expected_loss_matches_samples():
    # 400,000 seeded draws from q. One loss -log p_k lies between 0.22 and 2.31, so its standard deviation is below 1.05,
    # and the standard error is below 0.0017. The tolerance 0.012 is 7 standard errors: a false failure is below 1e-11.
    q, p = np.array([0.6, 0.3, 0.1]), np.array([0.1, 0.8, 0.1])
    draws = np.random.default_rng(2).choice(3, size=400_000, p=q)
    assert abs(float(np.mean(-np.log(p[draws]))) - (entropy(q) + kl(q, p))) < 0.012
    assert abs(expected_loss(q, p) - (entropy(q) + kl(q, p))) < 1e-12


@app.function
def test_the_floor_of_the_loss_is_the_entropy():
    # Grid search over all model predictions of three tokens. The lowest loss sits at p = q with the value H(q).
    grid = np.arange(0.01, 0.99, 0.01)
    for q in [(0.5, 0.3, 0.2), (0.7, 0.2, 0.1)]:
        best = min((-(q[0] * math.log(a) + q[1] * math.log(b) + q[2] * math.log(1.0 - a - b)), round(a, 2), round(b, 2))
                   for a in grid for b in grid if a + b < 0.995)
        assert best[1:] == q[:2]
        assert abs(best[0] - entropy(q)) < 1e-12


@app.function
def test_gradient_descent_on_fresh_data_stops_at_the_data_shares():
    # Descend the expected gradient: sum_y q_y ce_grad(z, y, 1). The model must reach p = q, and the loss H(q).
    q, z = np.array([0.6, 0.3, 0.1]), np.zeros(3)
    for _ in range(2000):
        z = z - sum(q[y] * ce_grad(z, y, 1.0) for y in range(3))
    p = np.exp(z) / np.exp(z).sum()
    assert np.allclose(p, q, atol=1e-9)
    assert abs(expected_loss(q, p) - (0.6 * math.log(1 / 0.6) + 0.3 * math.log(1 / 0.3) + 0.1 * math.log(10))) < 1e-9


@app.function
def test_memorised_examples_beat_the_floor_only_on_their_own_data():
    # 40 different prompts, one drawn answer each, and one free row of logits per prompt. The training loss goes far
    # below H(q). On fresh answers to the same prompts, the expected loss stays above H(q): Gibbs, for every draw.
    q = np.array([0.7, 0.3])
    answers = np.random.default_rng(3).choice(2, size=40, p=q)
    table = np.zeros((40, 2))
    for _ in range(300):
        table -= np.array([ce_grad(row, int(y), 1.0) for row, y in zip(table, answers)])
    train = np.mean([ce_loss(row, int(y), 1.0) for row, y in zip(table, answers)])
    fresh = np.mean([q[0] * ce_loss(row, 0, 1.0) + q[1] * ce_loss(row, 1, 1.0) for row in table])
    assert train < 0.01 < entropy(q) < fresh


@app.function
def test_the_mean_over_all_slots_shrinks_with_the_prompt():
    # Explicit rows of slot losses: zeros on the prompt slots, random losses on the trained slots. np.mean is the
    # mean over the row, and the closed form is the trained mean times R / (P + R - 1).
    rng = np.random.default_rng(4)
    for P, R in [(1, 1), (1, 6), (40, 8), (300, 50)]:
        weights = np.array([w for _, _, w in slots(P, R)])
        row = np.where(weights > 0, rng.exponential(1.0, weights.size), 0.0)
        trained = [x for x, w in zip(row, weights) if w > 0]
        assert abs(float(np.mean(row)) - sum(trained) / len(trained) * trained_share(P, R)) < 1e-12


@app.function
def test_perplexity_of_a_fair_choice_is_the_number_of_tokens():
    for n in (1, 2, 5, 1000):
        fair = np.full(n, 1.0 / n)
        assert abs(perplexity(expected_loss(fair, fair)) / n - 1.0) < 1e-12
        # Perplexity is also the inverse geometric mean of the token probabilities.
        assert abs(math.prod([1.0 / n] * 4) ** (-1.0 / 4.0) / perplexity(entropy(fair)) - 1.0) < 1e-12


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Every check is exact arithmetic, so no check can fail by chance.
    # Footing: softmax 0.73 against the logit ratio 0.67; the product rule 0.2; the KL divergence is 0 only at p = q.
    assert round(float(softmax([2.0, 1.0])[0]), 2) == 0.73 and round(2.0 / 3.0, 2) == 0.67
    joint = np.array([[0.2, 0.3], [0.1, 0.4]])  # p(first, second); token a = token b = index 0
    p_a, p_b_after_a = joint[0].sum(), joint[0, 0] / joint[0].sum()
    assert abs(p_a - 0.5) < 1e-12 and abs(p_b_after_a - 0.4) < 1e-12 and abs(p_a * p_b_after_a - joint[0, 0]) < 1e-12
    q = [0.6, 0.3, 0.1]
    assert kl(q, q) == 0.0 and kl(q, [1 / 3] * 3) > 0.1 and kl(q, [0.98, 0.01, 0.01]) > 0.1
    # Section 1: 7 slots, 4 train; mask[:-1] loses the first response token (index 4), the double shift the stop token (7).
    right = trained_targets([w for _, _, w in slots(4, 4)])
    assert len(slots(4, 4)) == 7 and right == [4, 5, 6, 7]
    assert sorted(set(right) - set(trained_targets(shifted_weights(4, 4, "late")))) == [4]
    assert sorted(set(right) - set(trained_targets(shifted_weights(4, 4, "early")))) == [7]
    # Section 2: four equal logits give p_y = 0.25, the push 0.75 and the loss log 4 = 1.39; the pushes sum to 0.
    assert abs(softmax(np.zeros(4))[0] - 0.25) < 1e-12 and abs(-ce_grad(np.zeros(4), 0, 1.0)[0] - 0.75) < 1e-12
    assert round(ce_loss(np.zeros(4), 0, 1.0), 2) == 1.39
    assert abs(float(ce_grad([0.5, 1.0, -0.5, -1.5], 0, 0.7).sum())) < 1e-12
    # Section 3: the floor of a fair Yes/No is log 2 = 0.69 nats, which is 1.00 bit; the row mean falls with the prompt.
    assert round(entropy([0.5, 0.5]), 2) == 0.69 and abs(entropy([0.5, 0.5]) / math.log(2.0) - 1.0) < 1e-12
    assert trained_share(300, 40) < trained_share(60, 40)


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
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Supervised fine-tuning: the loss mask and next-token cross-entropy

    A pretrained language model continues text. An assistant or a robot policy must answer instead, in a fixed form, and then stop.
    Supervised fine-tuning (SFT) trains the model on example responses, one token at a time.
    A loss mask selects the tokens that train. An error of one position in this mask raises no error message, and the model learns the wrong thing.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The post-training lesson that this notebook supports | [`reinforcement_learning/post_training/README.md`](../../reinforcement_learning/post_training/README.md) |
    | The same loss in PyTorch: `cross_entropy` | [`reinforcement_learning/post_training/losses.py`](../../reinforcement_learning/post_training/losses.py) |
    | A vision-language policy that trains on its answer tokens only: `encode` | [`integrations/policy_api/finetune.py`](../../integrations/policy_api/finetune.py) |
    | Next-token cross-entropy on robot action tokens: `ar_loss` | [`vla/vla_lab/discrete_diffusion.py`](../../vla/vla_lab/discrete_diffusion.py) |
    | Entropy, cross-entropy and KL divergence from the start | [`interactive_math/foundations/08_entropy_kl.py`](../foundations/08_entropy_kl.py) |

    The payload follows the Together documentation, [Build samples and loss masks](https://docs.together.ai/docs/post-training/samples),
    and [`samples.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/samples.py) of the Post-Training Cookbook.

    | Term | Meaning |
    |:---|:---|
    | Token | A piece of text with an integer id. It is a word, a part of a word, or a marker such as `<stop>`. |
    | Prompt, response | The tokens that the model gets, and the tokens that it must produce. A response that a model samples is a completion. |
    | Log-probability | The logarithm of the probability that the model gives to a token, given all tokens before it. |
    | Trainer | The copy of the model that gets gradients. |
    | Generator | The copy of the model that samples completions. SFT samples nothing, so it needs only the trainer. |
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
    ## 1. Alignment: each slot predicts the next token

    The model must learn to produce the response, not to repeat the prompt. So which predictions should the loss count?
    The model never scores a whole response at once. It predicts one next token at a time.
    The chain rule (T1) joins these next-token factors into the probability of the response.
    So each factor becomes one training slot.

    A run is the prompt followed by the response: $N = P + R$ tokens $x_0, \dots, x_{N-1}$.
    It gives $N - 1$ training slots. Slot $i$ reads $x_0, \dots, x_i$ and predicts $x_{i+1}$.
    So the payload drops one token at each end: the input is `tokens[:-1]`, and the targets are `tokens[1:]`.

    The loss mask $m$ holds one value per token: 0 for the prompt and 1 for the response.
    A weight belongs to the target of its slot, so $w_i = m_{i+1}$, and the weights are `mask[1:]`.
    The loss is the weighted sum of the slot losses (T3):

    $$L = -\sum_{i=0}^{N-2} w_i \log p(x_{i+1} \mid x_0, \dots, x_i) = -\log p(\text{response} \mid \text{prompt}).$$

    The second equality is the chain rule of probability, for weights 0 and 1 and $P \ge 1$.
    The slot that reads the last prompt token trains, because its target is the first response token.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    run_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"N &= P + R = \note{np}{\tangle{P}} + \note{nr}{\tangle{R}} \\"
                r"\text{target}_i &= x_{i+1}, \quad w_i = m_{i+1}, \quad i = 0, \dots, N - 2"
                r"\end{aligned}"
            ),
            parameters={
                "P": {"value": 4, "min_value": 0, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
                "R": {"value": 4, "min_value": 1, "max_value": 8, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"np": "prompt tokens: mask 0", "nr": "response tokens with the stop token: mask 1"},
            theme="light",
        )
    )
    return (run_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, run_widget):
    _P, _R = int(round(run_widget.values["P"])), int(round(run_widget.values["R"]))
    run_words = example_run(_P, _R)
    run_slots = slots(_P, _R)
    _right = [_w for _, _, _w in run_slots]
    _columns = ["slot i", "newest input x_i", "target x_i+1", "mask[1:]  correct", "mask[:-1]  late", "mask[2:]+[0]  early"]
    _cells = []
    for _i, _t, _w in run_slots:
        _cells.append({"i": _i, "c": _columns[0], "s": str(_i), "fill": "#ffffff", "ink": "#444444", "bad": False})
        for _column, _token in ((_columns[1], _i), (_columns[2], _t)):
            _cells.append({"i": _i, "c": _column, "s": run_words[_token], "ink": "#222222", "bad": False,
                           "fill": "#cfe8e2" if _token >= _P else "#e2def3"})
    for _column, _weights in ((_columns[3], _right), (_columns[4], shifted_weights(_P, _R, "late")),
                              (_columns[5], shifted_weights(_P, _R, "early"))):
        for _i, _w in enumerate(_weights):
            _cells.append({"i": _i, "c": _column, "s": f"{_w:.0f}", "fill": "#a23b78" if _w else "#f3f3f3",
                           "ink": "#ffffff" if _w else "#777777", "bad": _w != _right[_i]})
    slot_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 8, marginRight: 8, marginTop: 34, marginBottom: 6,
            style: { fontSize: "13px" },
            x: { type: "band", domain: columns, axis: "top", label: null, tickSize: 0, padding: 0.04 },
            y: { type: "band", domain: d3.range(count), axis: null, padding: 0.1 },
            marks: [
                Plot.cell(cells, { x: "c", y: "i", fill: "fill" }),
                Plot.cell(cells.filter(d => d.bad), { x: "c", y: "i", fill: "none", stroke: "#b45b1b", strokeWidth: 3 }),
                Plot.text(cells, { x: "c", y: "i", text: "s", fill: "ink" }),
            ],
        })
        """,
        variables={"cells": _cells, "columns": _columns, "count": len(run_slots)},
        width=820,
        height=40 + 25 * max(len(run_slots), 1),
    )
    mo.vstack(
        [
            run_widget,
            slot_plot,
            mo.md(
                rf"""
                The run is `{" ".join(run_words)}`. One row is one slot. Here each word counts as one token.
                Purple cells are prompt tokens, and green cells are response tokens.
                A magenta cell is a weight of 1: the slot trains on its target.
                An orange frame marks a weight that differs from the correct one.
                """
            ),
        ],
        gap=0.6,
    )
    return run_slots, run_words


@app.cell(hide_code=True)
def _(mo, run_slots, run_widget, run_words):
    _P, _R = int(round(run_widget.values["P"])), int(round(run_widget.values["R"]))
    _right = trained_targets([_w for _, _, _w in run_slots])
    _names = lambda _targets: ", ".join(f"`{run_words[_t]}`" for _t in _targets) or "none"
    _late = trained_targets(shifted_weights(_P, _R, "late"))
    _early = trained_targets(shifted_weights(_P, _R, "early"))
    _parts = []
    for _label, _wrong in (("`mask[:-1]`", _late), ("`mask[2:] + [0]`", _early)):
        _lost, _extra = [_t for _t in _right if _t not in _wrong], [_t for _t in _wrong if _t not in _right]
        _line = f"{_label} trains {len(_wrong)} slots. Response tokens that it never trains: {_names(_lost)}."
        if _extra:
            _line += f" Prompt tokens that it trains by mistake: {_names(_extra)}."
        _parts.append(_line)
    _edge = ""
    if not _right:
        _edge = "This run trains nothing, and `build_sample` in the cookbook refuses it."
    elif _P == 0:
        _edge = "Without a prompt, the first response token has no slot that predicts it, so it cannot train."
    mo.md(rf"""
    **Analogy.** A dictation test has a question sheet and an answer sheet. Someone staples the answer sheet one line too low.
    Both sheets still have the same number of lines, so nobody notices until the grades come back.

    **Do.** Predict first, then drag to check:

    1. Raise $P$ from 4 to 8. Does the number of trained slots change?
    2. Set $R = 2$: one answer word and the stop token. What is left to train with `mask[:-1]`?
    3. Set $P = 0$. How many of the $R$ response tokens train now?

    **Observe.** $N = {_P + _R}$ tokens give {len(run_slots)} slots, and {len(_right)} of them train: {_names(_right)}. {_edge}

    {_parts[0]}

    {_parts[1]}

    All three weight lists have {len(run_slots)} values, so no length check can find the error.
    The documentation warns that the service does not shift arrays or check that they line up.
    Other libraries do shift: `ForCausalLMLoss` in [transformers](https://github.com/huggingface/transformers/blob/v5.0.0/src/transformers/loss/loss_utils.py) moves the labels by one slot itself.
    Code moved unchanged between the two kinds of library has one shift too few or one too many.
    The late error loses the first response token. For a one-word answer, that token is the whole answer.
    The early error loses the stop token, so the model does not learn when to stop.
    The cure is one function that trims every array, as `build_sample` in the cookbook does.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_alignment = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_alignment])
    return (check_alignment,)


@app.cell(hide_code=True)
def _(check_alignment, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_alignment.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The gradient: prediction minus target

    Section 1 says which slots train. A loss value alone does not change the model, though.
    Training needs a direction for each score: which ones should rise, and by how much?
    In one slot, the model gives one score to every token $k$ of the vocabulary: the logit $z_k$.
    The softmax (T2) turns logits into probabilities $p_k = e^{z_k} / \sum_j e^{z_j}$.
    With the target token $y$ and the weight $w$, the loss of the slot is $L = -w \log p_y$ (T3). Its gradient is

    $$\frac{\partial L}{\partial z_k} = w\,\big(p_k - \mathbf{1}[k = y]\big).$$

    Here $\mathbf{1}[k = y]$ is 1 for the target token and 0 for every other token.
    Gradient descent moves each logit against its gradient, so the push on logit $k$ is $-\partial L / \partial z_k$.
    The target goes up by $w\,(1 - p_y)$. Every other token goes down by $w\,p_k$.
    The network then passes these pushes back to its parameters $\theta$ by the chain rule: $\sum_k \frac{\partial L}{\partial z_k} \frac{\partial z_k}{\partial \theta}$.

    The toy vocabulary has four tokens, and the target is `Yes`.
    The documentation allows fractional weights: 0 excludes a token, and a value below 1 [reduces its contribution](https://docs.together.ai/docs/post-training/sft).
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    _logit = {"min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": STATE}
    grad_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"z &= (\note{n0}{\tangle{z0}},\ \note{n1}{\tangle{z1}},\ \note{n2}{\tangle{z2}},\ \note{n3}{\tangle{z3}}) \\"
                r"\frac{\partial L}{\partial z_k} &= \note{nw}{\tangle{w}} \cdot \big(p_k - \mathbf{1}[k = y]\big)"
                r"\end{aligned}"
            ),
            parameters={
                "z0": {"value": 0.5, **_logit},
                "z1": {"value": 1.0, **_logit},
                "z2": {"value": -0.5, **_logit},
                "z3": {"value": -1.5, **_logit},
                "w": {"value": 1.0, "min_value": 0, "max_value": 1, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "n0": "Yes (target)",
                "n1": "No",
                "n2": "Maybe",
                "n3": "stop",
                "nw": "weight of this slot",
            },
            theme="light",
        )
    )
    return (grad_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, grad_widget, mo):
    _v, _v0 = grad_widget.values, grad_widget.committed_values
    _tokens = ["Yes (target)", "No", "Maybe", "<stop>"]
    _z, _z0 = [[_x[f"z{_k}"] for _k in range(4)] for _x in (_v, _v0)]
    _p = softmax(_z)
    grad_push = -ce_grad(_z, 0, _v["w"]) + 0.0
    _push0 = -ce_grad(_z0, 0, _v0["w"])
    grad_loss = ce_loss(_z, 0, _v["w"])
    _bars = [{"t": _t, "p": float(_pk), "g": float(_g), "g0": float(_g0)} for _t, _pk, _g, _g0 in zip(_tokens, _p, grad_push, _push0)]
    push_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 30, marginTop: 26,
            style: { fontSize: "12px" },
            color: { legend: true, domain: ["probability p", "push on the target", "push on another token"],
                     range: ["#b9b9b9", "#147a68", "#b45b1b"] },
            x: { type: "band", domain: bars.map(d => d.t), label: null, axis: "bottom", tickSize: 0 },
            y: { domain: [-1, 1], grid: true, label: "probability and push" },
            marks: [
                Plot.barY(bars, { x: "t", y: "p", fill: "#b9b9b9", insetLeft: 4, insetRight: 37 }),
                Plot.barY(bars, { x: "t", y: "g", fill: (d, i) => i === 0 ? "#147a68" : "#b45b1b", insetLeft: 37, insetRight: 4 }),
                Plot.tickY(bars.filter(d => Math.abs(d.g - d.g0) > 1e-9), { x: "t", y: "g0", stroke: "#666666", strokeDasharray: "4,3", insetLeft: 33, insetRight: 0 }),
                Plot.text(bars, { x: "t", y: "p", text: d => d.p.toFixed(2), dx: -17, dy: -8, fill: "#444444" }),
                Plot.text(bars, { x: "t", y: "g", text: d => (d.g > 0 ? "+" : "") + d.g.toFixed(2), dx: 17,
                                  dy: -3, lineAnchor: "bottom", filter: d => d.g > 0, fill: "#147a68" }),
                Plot.text(bars, { x: "t", y: "g", text: d => d.g.toFixed(2), dx: 17, dy: 4,
                                  lineAnchor: "top", filter: d => d.g <= 0, fill: "#b45b1b" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars},
        width=430,
        height=320,
    )
    _grid = np.linspace(0.005, 1.0, 200)
    _rows = [{"p": float(_x), "v": float(-_v["w"] * math.log(_x)) + 0.0, "curve": "loss L"} for _x in _grid]
    _rows += [{"p": float(_x), "v": float(_v["w"] * (1.0 - _x)), "curve": "push on the target"} for _x in _grid]
    _top = 4.0
    _dots = [{"p": float(_p[0]), "v": min(grad_loss, _top), "curve": "loss L", "in": grad_loss <= _top},
             {"p": float(_p[0]), "v": float(grad_push[0]), "curve": "push on the target", "in": True}]
    confidence_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 26, marginBottom: 48,
            style: { fontSize: "12px" },
            color: { legend: true, domain: ["loss L", "push on the target"], range: ["#246bce", "#147a68"] },
            x: { domain: [0, 1], label: "probability of the target token", labelOffset: 38 },
            y: { domain: [0, 4], grid: true, label: "nats for the loss; logit units for the push" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([dots[0].p], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(rows, { x: "p", y: "v", stroke: "curve", strokeWidth: 2.5, clip: true }),
                Plot.dot(dots, { x: "p", y: "v", stroke: "curve", strokeWidth: 2, fill: d => d.in ? (d.curve === "loss L" ? "#246bce" : "#147a68") : "white", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "dots": _dots},
        width=430,
        height=320,
    )
    _edge = "The loss is above the axis now, so a hollow dot marks it at the edge." if grad_loss > _top else ""
    mo.vstack(
        [
            grad_widget,
            mo.hstack([push_plot, confidence_plot], justify="start", align="end", gap=1),
            mo.md(
                rf"""
                Left: the probability of each token (gray) and the push on its logit (green up, orange down).
                The dashed ticks keep the pushes from before the drag.
                Right: the loss and the push on the target, for every possible probability of the target. {_edge}
                """
            ),
        ],
        gap=0.6,
    )
    return grad_loss, grad_push


@app.cell(hide_code=True)
def _(grad_loss, grad_push, grad_widget, mo):
    _v = grad_widget.values
    _z = np.array([_v[f"z{_k}"] for _k in range(4)])
    _p_now, _p_next = float(softmax(_z)[0]), float(softmax(_z + grad_push)[0])
    _sure = -ce_grad([math.log(99.0), 0.0], 0, 1.0)[0]
    _lost = -ce_grad([-math.log(99.0), 0.0], 0, 1.0)[0]
    _zero = "With $w = 0$ the slot pushes nothing: this is what the mask does to the prompt." if _v["w"] == 0 else ""
    mo.md(rf"""
    **Analogy.** The four tokens share one cake of probability. The target token may only grow by what the others give up.
    When the target already holds almost the whole cake, there is almost nothing left to move.

    **Do.** Predict first, then drag to check:

    1. Drag the logit of `Yes` to 3.0. What happens to all four pushes?
    2. Make the logit of `No` the largest one. Which token gets the strongest push down?
    3. Set the weight to 0.50. Do the probabilities change, or only the pushes?

    **Observe.** Now $p_y = {_p_now:.3f}$, and the loss is ${grad_loss:.3f}$ nats.
    The target gets the push ${grad_push[0]:+.3f}$. The other three get ${grad_push[1]:+.3f}$, ${grad_push[2]:+.3f}$ and ${grad_push[3]:+.3f}$.
    The four pushes sum to ${abs(float(grad_push.sum())):.3f}$, because probabilities always sum to 1.
    One step of size 1 on the logits moves $p_y$ from ${_p_now:.3f}$ to ${_p_next:.3f}$. {_zero}

    The gradient never compares whole sentences. It asks one question per slot: how much probability is missing on the target?
    At $w = 1$, a target with $p_y = 0.01$ gets the push ${_lost:.2f}$, and a target with $p_y = 0.99$ gets ${_sure:.2f}$.
    So the tokens that the model already predicts well hardly train it. The surprising tokens do the work.
    A wrong token in the examples is also surprising, so an error in the data pushes at almost full strength.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gradient = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_gradient])
    return (check_gradient,)


@app.cell(hide_code=True)
def _(check_gradient, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_gradient.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. What the loss can reach

    The pushes of section 2 make the loss fall. A loss curve then flattens. Is the model done, or can it go lower?
    Two people can answer the same prompt in different ways. Let $q$ be the distribution of the next token in the data, and $p$ the model's prediction.
    The expected loss of one trained slot with $w = 1$ (T3) splits into two parts:

    $$\mathbb{E}_q[L] = -\sum_k q_k \log p_k = H(q) + D_{KL}(q \,\|\, p), \qquad H(q) = -\sum_k q_k \log q_k.$$

    $D_{KL} \ge 0$ (T4, third derivation) measures the error of the model, and training can remove it.
    The entropy $H(q)$ measures the disagreement in the data. No model gets below it on fresh data.

    A log shows the mean over a batch, and the denominator matters.
    The cookbook divides the summed loss by the sum of the weights.
    So its log shows the [mean cross-entropy per trained token](https://docs.together.ai/docs/post-training/monitoring).
    The documentation on [custom loss functions](https://docs.together.ai/docs/post-training/custom-loss-functions) warns about the other choice, the mean over the whole row.
    Prompt slots come back as 0, and these zeros still count in that mean.

    The perplexity is $\exp(\text{mean loss})$: the number of equally likely tokens that gives the same loss.
    Source: Jurafsky and Martin, [*Speech and Language Processing*](https://web.stanford.edu/~jurafsky/slp3/3.pdf), 3rd ed. draft, sections 3.3 and 3.7.

    In the toy, the data answer `Yes` with the share $q$ and `No` otherwise. The model gives `Yes` the probability $p$.
    Every response token of the toy has this same loss.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    floor_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\mathbb{E}_q[L] &= H(q) + D_{KL}(q \,\|\, p), \quad q = \note{nq}{\tangle{q}},\ \ p = \note{np}{\tangle{p}} \\"
                r"\text{row mean} &= \frac{R}{P + R - 1}\; \mathbb{E}_q[L], \quad P = \note{nP}{\tangle{P}},\ \ R = \note{nR}{\tangle{R}}"
                r"\end{aligned}"
            ),
            parameters={
                "q": {"value": 0.7, "min_value": 0, "max_value": 1, "step": 0.01, "digits": 2, "color": DATA},
                "p": {"value": 0.35, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": STATE},
                "P": {"value": 60, "min_value": 1, "max_value": 300, "step": 1, "digits": 0, "color": MODEL},
                "R": {"value": 40, "min_value": 1, "max_value": 300, "step": 1, "digits": 0, "color": DATA},
            },
            notes={
                "nq": "share of Yes in the data",
                "np": "model probability of Yes",
                "nP": "prompt tokens",
                "nR": "response tokens",
            },
            theme="light",
        )
    )
    return (floor_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, floor_widget, mo):
    _v, _v0 = floor_widget.values, floor_widget.committed_values
    _pair = lambda _x: [_x, 1.0 - _x]
    _q, _q0 = _pair(_v["q"]), _pair(_v0["q"])
    _loss, _floor = expected_loss(_q, _pair(_v["p"])), entropy(_q)
    floor_numbers = {"loss": _loss, "floor": _floor, "kl": kl(_q, _pair(_v["p"])),
                     "row": _loss * trained_share(_v["P"], _v["R"])}
    _top = 3.0
    _grid = np.linspace(0.01, 0.99, 197)
    _curve = [{"p": float(_x), "v": expected_loss(_q, _pair(_x))} for _x in _grid]
    _before = [{"p": float(_x), "v": expected_loss(_q0, _pair(_x))} for _x in _grid]
    floor_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 26, marginBottom: 48,
            style: { fontSize: "12px" },
            x: { domain: [0, 1], label: "model probability p of Yes", labelOffset: 38 },
            y: { domain: [0, 3], grid: true, label: "expected loss per trained token (nats)" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "p", y: "v", stroke: "#999999", strokeDasharray: "4,4", clip: true }),
                Plot.ruleY([floor], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.text([floor], { x: 0.99, y: d => d, text: d => "floor H(q)", textAnchor: "end", dy: floor > 0.25 ? 10 : -9, fill: "#147a68", stroke: "white", strokeWidth: 4 }),
                Plot.line(curve, { x: "p", y: "v", stroke: "#246bce", strokeWidth: 2.5, clip: true }),
                Plot.ruleX([now], { x: "p", y1: floor, y2: "v", stroke: "#b45b1b", strokeWidth: 4, strokeOpacity: 0.6 }),
                Plot.dot([now], { x: "p", y: "v", fill: now.in ? "#246bce" : "white", stroke: "#246bce", strokeWidth: 2, r: 5.5 }),
            ],
        })
        """,
        variables={"curve": _curve, "before": _before, "floor": _floor,
                   "now": {"p": _v["p"], "v": min(_loss, _top), "in": _loss <= _top}},
        width=430,
        height=320,
    )
    _lengths = np.unique(np.concatenate([np.arange(1, 20), np.arange(20, 301, 4), [300]]))
    _rows = [{"P": int(_n), "v": _loss, "mean": "per trained token"} for _n in _lengths]
    _rows += [{"P": int(_n), "v": _loss * trained_share(int(_n), _v["R"]), "mean": "over the whole row"} for _n in _lengths]
    mean_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 26, marginBottom: 48,
            style: { fontSize: "12px" },
            color: { legend: true, domain: ["per trained token", "over the whole row"], range: ["#246bce", "#b45b1b"] },
            x: { domain: [0, 300], label: "prompt length P (tokens)", labelOffset: 38 },
            y: { domain: [0, Math.max(0.2, 1.15 * loss)], grid: true, label: "mean loss (nats)" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleY([floor], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.text([floor], { x: 298, y: d => d, text: d => "floor H(q)", textAnchor: "end", dy: -9, fill: "#147a68", stroke: "white", strokeWidth: 4 }),
                Plot.ruleX([dots[0].P], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(rows, { x: "P", y: "v", stroke: "mean", strokeWidth: 2.5 }),
                Plot.dot(dots, { x: "P", y: "v", fill: "mean", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "loss": _loss, "floor": _floor,
                   "dots": [{"P": _v["P"], "v": _loss, "mean": "per trained token"},
                            {"P": _v["P"], "v": floor_numbers["row"], "mean": "over the whole row"}]},
        width=430,
        height=320,
    )
    _edge = "The loss is above the axis now, so a hollow dot marks it at the edge." if _loss > _top else ""
    mo.vstack(
        [
            floor_widget,
            mo.hstack([floor_plot, mean_plot], justify="start", align="end", gap=1),
            mo.md(
                rf"""
                Left: the expected loss for every prediction $p$ (blue), and the floor $H(q)$ (green).
                The orange bar is $D_{{KL}}(q \,\|\, p)$, the part that training can remove. {_edge}
                The dashed gray curve is the loss curve from before the drag.
                Right: the same model in two logs. The blue mean divides by the trained tokens, and the orange mean divides by all slots.
                """
            ),
        ],
        gap=0.6,
    )
    return (floor_numbers,)


@app.cell(hide_code=True)
def _(floor_numbers, floor_widget, mo):
    _v, _n = floor_widget.values, floor_numbers
    _false = ""
    if _n["row"] < _n["floor"] - 1e-9:
        _false = ("It lies below the floor $H(q)$. No model can do that on fresh data, so here the value proves a wrong denominator. "
                  "A real log does not show $H(q)$, so look for the denominator in the code.")
    mo.md(rf"""
    **Analogy.** Nobody can predict a fair coin. The best forecast is one half, and each toss still surprises the forecaster.
    That last bit of surprise belongs to the coin, not to the forecaster.

    **Do.** Predict first, then drag to check:

    1. Drag $p$ until the orange bar is gone. Where does $p$ stand, and what is the loss there?
    2. Drag $q$ to 1.00. Where does the floor go when all examples agree?
    3. Drag $P$ from 60 to 300. Which of the two means changes, and did the model improve?

    **Observe.** The loss is $H(q) + D_{{KL}} = {_n["floor"]:.3f} + {_n["kl"]:.3f} = {_n["loss"]:.3f}$ nats per trained token.
    The perplexity is $e^{{{_n["loss"]:.3f}}} = {perplexity(_n["loss"]):.2f}$. The best possible perplexity here is ${perplexity(_n["floor"]):.2f}$.
    The mean over the whole row is ${_n["row"]:.3f}$ nats, because only ${100.0 * trained_share(_v["P"], _v["R"]):.1f}$ % of the slots train. {_false}

    The floor holds for fresh data. On its own training examples, a model can go lower: it can remember the answer to each single prompt.
    A training loss near 0 with a rising loss on held-out examples is the sign of this memorisation.

    These signs help to read a training log:

    | Sign | Likely cause | Check |
    |:---|:---|:---|
    | The loss falls, but the first token of each response stays as before | The mask is one slot late: `mask[:-1]` | Print the targets with weight 1 |
    | The loss falls, but the samples never end | The stop token has weight 0, or the template adds none | Look at the last target and its weight |
    | The loss jumps with the length of the prompts | The mean runs over the whole row | Divide by the sum of the weights |
    | The loss grows with the batch size | The log shows the sum, `loss_sum` | Divide by `trained_tokens` |
    | The training loss goes to 0, and the held-out loss rises | Memorisation | Stop earlier, or add data |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_floor = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_floor])
    return (check_floor,)


@app.cell(hide_code=True)
def _(check_floor, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_floor.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the masked sum is the probability of the response": mo.md(r"""
            Why the chain rule? The model gives only next-token probabilities, but the loss must score the whole response.
            The chain rule of probability (T1) splits the probability of a run into next-token factors:

            $$p(x_0, \dots, x_{N-1}) = p(x_0, \dots, x_{P-1}) \prod_{t=P}^{N-1} p(x_t \mid x_0, \dots, x_{t-1}).$$

            Why divide by the prompt? The model gets the prompt as input, so only the response factors should count.
            Divide by the probability of the prompt $x_0, \dots, x_{P-1}$. The remaining product is $p(\text{response} \mid \text{prompt})$.
            Take $-\log$. The sum runs over $t = P, \dots, N-1$, and token $t$ is the target of slot $i = t - 1$.
            So the trained slots are $i = P - 1, \dots, N - 2$: exactly $R$ slots, and $w_i = m_{i+1} = 1$ on them.

            Why check the wrong masks the same way? Both have the right length, so only the trained slots tell them apart.
            With `mask[:-1]`, slot $i$ gets $m_i$. Then the slots $P, \dots, N - 2$ train: one slot fewer, without the first response token.
            With a second shift, slot $i$ gets $m_{i+2}$. Then the slots $P - 2, \dots, N - 3$ train.
            For $P \ge 2$ these are again $R$ slots, so even the count of the trained tokens looks right.

            `test_the_masked_sum_is_the_probability_of_the_response` compares the sum with a ratio of two sums over complete runs.
            `test_wrong_masks_leave_a_response_token_untrained` trains a small table with each mask and looks at what it learned.
            `test_slots_match_the_table_of_the_documentation` and `test_trained_slots_count_the_response_tokens` check the slots.
            """),
            "Derivation: the gradient on the logits": mo.md(r"""
            Why differentiate by the logits? Gradient descent moves the logits, so it needs the slope of the loss for each one.
            Why remove the fraction? The log of a ratio is a difference, and each part has a simple derivative.
            Write the loss (T3) with the softmax (T2) and without a fraction:

            $$L = -w \log \frac{e^{z_y}}{\sum_j e^{z_j}} = w \Big(\log \sum_j e^{z_j} - z_y\Big).$$

            The first term has the derivative $\frac{e^{z_k}}{\sum_j e^{z_j}} = p_k$ with respect to $z_k$. The second term gives $\mathbf{1}[k = y]$.
            So $\partial L / \partial z_k = w\,(p_k - \mathbf{1}[k = y])$.

            Why sum the gradient? The sum shows what a shift of all logits does.
            Sum over $k$: $w\,(\sum_k p_k - 1) = 0$. A constant that shifts all logits does not change the loss.
            For the target, the size of the gradient is $w\,(1 - p_y)$. It goes to 0 as $p_y \to 1$, and it never exceeds $w$.
            The loss itself has no such bound: $-\log p_y$ grows without limit as $p_y \to 0$.

            Tests: `test_gradient_matches_finite_differences`, `test_the_push_vanishes_only_for_a_certain_model`.
            The source for the softmax and its cross-entropy is Goodfellow, Bengio and Courville, *Deep Learning*, section 6.2.2.3.
            """),
            "Derivation: the floor of the loss": mo.md(r"""
            Why add and subtract the same sum? It splits the loss into a part of the data and a part of the model.
            Add and subtract $\sum_k q_k \log q_k$ in the expected loss:

            $$-\sum_k q_k \log p_k = -\sum_k q_k \log q_k + \sum_k q_k \log \frac{q_k}{p_k} = H(q) + D_{KL}(q \,\|\, p).$$

            Why is the model part never negative? The inequality $\log u \le u - 1$ (T4) with $u = p_k / q_k$ gives $-D_{KL} = \sum_k q_k \log \frac{p_k}{q_k} \le \sum_k q_k \big(\frac{p_k}{q_k} - 1\big) \le 0$.
            Equality needs $p_k = q_k$ for every $k$. So the model with the lowest expected loss copies the shares of the data.
            The expected gradient says the same: $\sum_y q_y (p_k - \mathbf{1}[k = y]) = p_k - q_k$, and it is 0 only at $p = q$.

            Why can a training loss still go below $H(q)$? The shares $q$ belong to one context. Take a training set that holds each context only once.
            Then the shares in the training set are 0 and 1, and their entropy is 0.
            A large model can push the training loss towards this floor of 0.
            On fresh answers, the same model pays $H(q)$ plus its KL divergence again.

            Tests: `test_expected_loss_matches_samples`, `test_the_floor_of_the_loss_is_the_entropy`,
            `test_gradient_descent_on_fresh_data_stops_at_the_data_shares`, `test_memorised_examples_beat_the_floor_only_on_their_own_data`.
            """),
            "Derivation: two denominators and the perplexity": mo.md(r"""
            Why compare two means? Logs and custom losses use both, and only one of them measures the model.
            Let $S = \sum_i w_i \ell_i$ be the masked sum of the slot losses $\ell_i$. The mean per trained token is $S / \sum_i w_i$.
            With weights 0 and 1 and $P \ge 1$, the sum of the weights is $R$, and the row has $P + R - 1$ slots.
            So the mean over the row is the trained mean times $\frac{R}{P + R - 1}$.

            The factor belongs to the data, not to the model. It also scales the gradient.
            A custom loss with the row mean gives less weight to a response behind a longer prompt.

            Why a perplexity? A count of tokens is easier to picture than a loss in nats.
            Perplexity is the inverse geometric mean of the token probabilities (Jurafsky and Martin, Eq. 3.14 and 3.15).
            For a model that reads all earlier tokens, each $p_t$ is the probability of token $t$ after these tokens:

            $$\Big(\prod_{t=1}^{n} p_t\Big)^{-1/n} = \exp\Big(-\frac{1}{n}\sum_{t=1}^{n} \log p_t\Big) = \exp(\text{mean loss}).$$

            A fair choice among $n$ tokens has the loss $\log n$, so its perplexity is $n$.
            The exponential must get the mean per trained token. The row mean gives a perplexity that is too small.

            Tests: `test_the_mean_over_all_slots_shrinks_with_the_prompt`, `test_perplexity_of_a_fair_choice_is_the_number_of_tokens`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    _rows = slots(_c["P"], _c["R"])
    _right = trained_targets([_w for _, _, _w in _rows])
    _late = trained_targets(shifted_weights(_c["P"], _c["R"], "late"))
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A run has a prompt of {_c["P"]} tokens and a response of {_c["R"]}: one answer word and the stop token.
            A colleague sends `mask[:-1]` as the weights. Which targets train, and will the loss curve show the problem?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The run has {len(_rows)} slots. The correct weights train the targets {" and ".join(f"$x_{_t}$" for _t in _right)}.
                    With `mask[:-1]`, only {" and ".join(f"$x_{_t}$" for _t in _late)} trains: the stop token.
                    The loss curve falls, because the model learns to predict the stop token after the answer word.
                    The answer word itself has weight 0, so the model never learns it.
                    Only the printed targets or the samples show the error.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the targets did not come, reread section 1 and the first derivation.
            If the loss curve did not come, reread section 3 and the table of signs.
            Then read [`samples.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/samples.py) in the cookbook: the first comment states the trim.
            [`sft/train.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/sft/train.py) divides the summed loss by `trained_slots`.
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
