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
def push(loss, p, p_old, adv, low, high, beta, delta):
    """c = -dL / dlog p for one sampled token: the push of gradient descent on its log-probability.

    loss   "is", "ppo" (also GRPO with the token ratio and no KL penalty), "cispo", "dro" or "dppo"
    p      probability of the token under the trainer (a number or an array), p_old: under the generator
    adv    advantage A, a constant
    low, high   absolute bounds of the ratio r = p / p_old, for "ppo" and "cispo"
    beta   weight of the quadratic log-ratio penalty, for "dro"
    delta  limit of the probability change, the same for both signs of A, for "dppo"
    A value within 1e-9 of a bound counts as inside, because the widgets send rounded decimals.
    """
    p = np.asarray(p, dtype=float)
    r, tol = p / p_old, 1e-9
    if loss == "is":
        c = r * adv
    elif loss == "ppo":
        stopped = (adv > 0) & (r > high + tol) | (adv < 0) & (r < low - tol)
        c = np.where(stopped, 0.0, r * adv)
    elif loss == "cispo":
        c = np.clip(r, low, high) * adv
    elif loss == "dro":
        c = adv - beta * np.log(r)
    elif loss == "dppo":
        move = p - p_old
        stopped = (adv > 0) & (move > delta + tol) | (adv < 0) & (-move > delta + tol)
        c = np.where(stopped, 0.0, r * adv)
    else:
        raise ValueError(f"unknown loss {loss!r}")
    return float(c) if np.ndim(c) == 0 else c


@app.function
def defaults():
    """Default values on the docs page "loss-functions". The API names no default for beta; 0.05 is its example."""
    return {"ppo": (0.8, 1.2), "cispo": (0.0, 4.0), "delta": 0.15, "beta_example": 0.05, "dapo_high": 1.28}


@app.function
def ratio_limit(p_old, delta):
    """Largest ratio that the probability rule lets a token reach before it stops the push: 1 + delta / p_old.

    A probability cannot exceed 1, so the ratio also stays at or below 1 / p_old.
    """
    return np.minimum(1.0 + delta / np.asarray(p_old, dtype=float), 1.0 / np.asarray(p_old, dtype=float))


@app.function
def rule_crossing(delta, bound):
    """The p_old at which the ratio rule and the probability rule stop at the same p.

    bound * p_old = p_old + delta for a rise (bound > 1), bound * p_old = p_old - delta for a fall (bound < 1).
    """
    return delta / abs(bound - 1.0)


@app.function
def token_weight(agg, lengths, padded):
    """Weight of one trained token of each sequence, after the loss became one number.

    agg      "FIXED_HORIZON", "TOKEN_MEAN", "SEQUENCE_MEAN" (the names of the docs), or "SUM" for the other losses
    lengths  trained tokens n_i of each sequence, padded: length T of every row of the batch, with prompt and padding
    """
    B = len(lengths)
    if agg == "FIXED_HORIZON":
        return [1.0 / (B * padded)] * B
    if agg == "TOKEN_MEAN":
        return [1.0 / sum(lengths)] * B
    if agg == "SEQUENCE_MEAN":
        return [1.0 / (B * n) for n in lengths]
    if agg == "SUM":
        return [1.0] * B
    raise ValueError(f"unknown aggregation {agg!r}")


@app.function
def token_loss(loss, logp, logp_old, adv, low, high, beta, delta, logp_now):
    """The loss of one token as a function of logp, written as in the docs and the papers.

    logp_now fills the places that carry no gradient: the clipped ratio of CISPO and the mask of DPPO.
    """
    r, r_now = math.exp(logp - logp_old), math.exp(logp_now - logp_old)
    if loss == "is":
        return -r * adv
    if loss == "ppo":
        return -min(r * adv, min(max(r, low), high) * adv)
    if loss == "cispo":
        return -min(max(r_now, low), high) * adv * logp
    if loss == "dro":
        return -(adv * logp - 0.5 * beta * (logp - logp_old) ** 2)
    if loss == "dppo":
        move = math.exp(logp_now) - math.exp(logp_old)
        keep = not ((adv > 0 and move > delta) or (adv < 0 and -move > delta))
        return -r * adv * keep
    raise ValueError(loss)


@app.function
def reuse_settings():
    """Numbers of the table "one batch, many updates": token, advantage, rule values, step size, updates."""
    return {"p_old": 0.2, "adv": 0.5, "beta": 1.0, "step": 0.05, "updates": 2000}


@app.function
def reuse_one_batch(loss, p_old, adv, low, high, beta, delta, step, updates):
    """Repeat theta += step * c * dlog p / dtheta on one token with p = sigmoid(theta), from p = p_old. Returns the last p.

    For a sigmoid, dlog p / dtheta = 1 - p.
    """
    theta = math.log(p_old / (1.0 - p_old))
    for _ in range(updates):
        p = 1.0 / (1.0 + math.exp(-theta))
        theta += step * push(loss, p, p_old, adv, low, high, beta, delta) * (1.0 - p)
    return 1.0 / (1.0 + math.exp(-theta))


@app.function
def total_variation(a, b):
    """Total variation distance of two discrete distributions: half the sum of |a_k - b_k|."""
    return 0.5 * float(np.sum(np.abs(np.asarray(a) - np.asarray(b))))


@app.function
def adam_steps(gradients, lr=0.01, b1=0.9, b2=0.999, eps=1e-12):
    """The parameter steps of Adam (Kingma and Ba, Algorithm 1) for a sequence of scalar gradients."""
    m = v = 0.0
    steps = []
    for t, g in enumerate(gradients, start=1):
        m, v = b1 * m + (1 - b1) * g, b2 * v + (1 - b2) * g * g
        steps.append(-lr * (m / (1 - b1**t)) / (math.sqrt(v / (1 - b2**t)) + eps))
    return np.array(steps)


@app.function
def teach_back_case():
    """Two tokens of the teach-back question, with the default bounds of the docs."""
    return {"rare": (0.01, 0.05), "common": (0.99, 0.80)}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does c = -dL/dlog p tell you about one token?",
         "It is the push on the log-probability of the sampled token. The update follows the sum of c times grad log p over all tokens. "
         "A positive c makes the token more likely. With c = 0 the token no longer trains."),
        ("Why does the importance-sampling loss -r A give the push r A?",
         "r = exp(log p - log $p_{\\mathrm{old}}$), so dr/dlog p = r. For A > 0 each step raises r, and the larger r raises the next push."),
        ("When does the PPO and GRPO clip stop a token?",
         "Only on the side of A. For A > 0 it stops above the high bound, for A < 0 below the low bound. The push is then 0."),
        ("What does CISPO do with a ratio above its upper bound?",
         "It keeps the push at high times A. The clipped ratio is a constant weight, so no token loses its gradient."),
        ("At which ratio does the DRO push vanish?",
         "c = A - beta log r is 0 at r = exp(A / beta). Beyond it, the push turns around and pulls the token back."),
        ("How far can a token with $p_{\\mathrm{old}}$ = 0.01 rise under the ratio rule and under the probability rule?",
         "Ratio rule with the bound 1.2: to 0.012. Probability rule with delta = 0.15: to 0.16, so to a ratio of 16."),
        ("Which tokens does only the probability rule stop?",
         "Common tokens with a large move in probability. A fall from 0.99 to 0.80 has the ratio 0.81, inside the band, "
         "but it moves 0.19 of probability."),
        ("What is the weight of one token under FIXED_HORIZON, TOKEN_MEAN and SEQUENCE_MEAN?",
         "1/(B T), 1/($n_{1}$ + ... + $n_{B}$) and 1/(B $n_{i}$). T counts prompt and padding. "
         "Only SEQUENCE_MEAN gives each sequence the same total weight."),
        ("Why do you keep the aggregation fixed when you compare runs?",
         "It changes the size of the gradient, so it acts like another learning rate. FIXED_HORIZON also changes with the padding."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Chain rule splits the gradient",
         "Chain rule: the gradient of a loss of log p is dL/dlog p times the gradient of log p."),
        ("T2", "Ratio: trainer over generator",
         "The ratio of a token is r = p / $p_{\\mathrm{old}}$, and this equals exp(log p - log $p_{\\mathrm{old}}$)."),
        ("T3", "Constant factors stay factors",
         "A constant has the derivative 0, and a constant factor stays a factor of the derivative."),
        ("T4", "Probabilities lie between 0 and 1",
         "Every probability lies between 0 and 1."),
        ("T5", "Divisor sets each term weight",
         "A sum divided by D gives each of its terms the weight 1/D."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "The push c tells losses apart", ["T1", "T2", "T3"]),
        ("R", "Percent rule or points rule", ["P", "T4"]),
        ("W", "Aggregation sets each token weight", ["T5"]),
        ("G", "Choose and read a policy loss", ["R", "W"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A token had the probability 0.2 under the old policy and has 0.3 now. What is the ratio r?",
         "1.5", ["0.67", "0.1", "1.1"],
         "r = p / $p_{\\mathrm{old}}$ = 0.3 / 0.2 = 1.5. The answer 0.67 divides the wrong way round. "
         "The answer 0.1 is the move in probability, the measure of DPPO in section 2. "
         "If this was new, read [PPO: the clipped objective](../rl/08_ppo_clip.py), section 1."),
        ("footing", "PPO clips with epsilon = 0.2. A token has A > 0 and the ratio 1.5. What does the clipped objective do?",
         "It stops pushing the token", ["It pushes the token back to 1.2", "It keeps the full push"],
         "Above 1 + epsilon the minimum takes the clipped term (1 + epsilon) A. That term is constant, so its slope is 0. "
         "The clip never pulls a token back: it only stops the push. "
         "If this was new, read [PPO: the clipped objective](../rl/08_ppo_clip.py), section 2."),
        ("footing", "Samples come from q, but you want a mean under p. What weight does each sample get?",
         "p(x) / q(x)", ["q(x) / p(x)", "p(x) - q(x)"],
         "Multiply and divide the mean under p by q: each sample gets the weight p(x)/q(x). "
         "The ratio r of this notebook is this weight: the trainer over the generator. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 3."),
        (1, "A token has A = 0.5 and r = 1.5, with the PPO bounds [0.8, 1.2]. What push does PPO give it?",
         "0.00", ["0.60", "0.75"],
         "Above h with A > 0, the minimum takes the constant term h A, so the push is 0 (T3). "
         "The answer 0.60 is the cap h A: CISPO caps the push, PPO stops it. The answer 0.75 is the plain push r A."),
        (1, "The trainer has not moved yet, so r = 1. How do the pushes of the six losses compare?",
         "All six give the push A", ["Each loss gives its own push", "Only the clipped losses give A"],
         "At r = 1, log r = 0, the move is 0, and no bound is active. So every push in the table reduces to A. "
         "The losses differ only after the trainer leaves the generator."),
        (2, "A token rises from 0.01 to 0.10. Which rule stops it, with h = 1.2 and delta = 0.15?",
         "Only the ratio rule", ["Only the probability rule", "Both rules", "Neither rule"],
         "The ratio is 10, far above 1.2. The move is only 0.09, below delta = 0.15. "
         "A percent limit holds rare tokens tight, and a limit in points holds common tokens tight."),
        (2, "With delta = 0.15, a token starts at $p_{\\mathrm{old}}$ = 0.05. Up to which ratio may it rise under the probability rule?",
         "4", ["1.15", "1.2", "20"],
         "The rule allows p up to $p_{\\mathrm{old}}$ + delta = 0.20. Divide by $p_{\\mathrm{old}}$: 1 + 0.15/0.05 = 4. "
         "The answer 1.15 reads delta as a percent. The answer 20 is 1/$p_{\\mathrm{old}}$, the limit p = 1 (T4)."),
        (3, "Two completions have 400 and 50 trained tokens. Under SEQUENCE_MEAN, what share of the update does the short one decide?",
         "50 %", ["11 %", "89 %"],
         "SEQUENCE_MEAN gives each sequence the total weight 1/B, here one half (T5). "
         "The answer 11 % is the share under the token mean and the fixed horizon: 50 of 450 tokens."),
        (3, "You double the padded row length T and change no trained token. What happens to the step under FIXED_HORIZON?",
         "It halves", ["It stays the same", "It doubles"],
         "Each token gets the weight 1/(B T), so a doubled T halves every weight (T5). "
         "The token mean and the sequence mean ignore padding. Only they keep the step."),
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
def test_push_matches_finite_differences_of_each_loss():
    # Central differences of the loss itself. Points closer than 1e-3 to a bound are left out: the push jumps there.
    rng = np.random.default_rng(0)
    d, checked = 1e-6, 0
    for _ in range(400):
        p_old, p = rng.uniform(0.02, 0.98, 2)
        adv, beta, delta = rng.uniform(-1.0, 1.0), rng.uniform(0.0, 1.0), rng.uniform(0.02, 0.5)
        low, high = rng.uniform(0.0, 1.0), rng.uniform(1.0, 3.0)
        r = p / p_old
        if min(abs(r - low), abs(r - high), abs(abs(p - p_old) - delta)) < 1e-3:
            continue
        checked += 1
        now, old = math.log(p), math.log(p_old)
        for loss in ("is", "ppo", "cispo", "dro", "dppo"):
            up, down = (token_loss(loss, now + s * d, old, adv, low, high, beta, delta, now) for s in (1, -1))
            assert abs(-(up - down) / (2 * d) - push(loss, p, p_old, adv, low, high, beta, delta)) < 1e-6 * max(1.0, r), loss
    assert checked > 350


@app.function
def test_bounds_hold_on_the_slider_grid():
    # Integer hundredths decide each bound without rounding: p / p_old > high is 100 P > H P_old. Every p, p_old pair.
    P = np.arange(1, 100)
    for O in range(1, 100):
        for H, L, D in [(120, 80, 15), (128, 50, 9), (200, 100, 30), (100, 0, 1)]:
            args = (P / 100.0, O / 100.0)
            rest = (L / 100.0, H / 100.0, 0.0, D / 100.0)
            assert np.array_equal(push("ppo", *args, 1.0, *rest) == 0.0, 100 * P > H * O)
            assert np.array_equal(push("ppo", *args, -1.0, *rest) == 0.0, 100 * P < L * O)
            assert np.array_equal(push("dppo", *args, 1.0, *rest) == 0.0, P - O > D)
            assert np.array_equal(push("dppo", *args, -1.0, *rest) == 0.0, O - P > D)


@app.function
def test_dro_rests_at_the_top_of_its_objective():
    # Grid search for the log ratio x that maximizes A x - beta x^2 / 2, against the closed form x = A / beta.
    x = np.linspace(-6.0, 6.0, 1_200_001)
    for adv, beta in [(0.5, 0.2), (-0.4, 0.1), (1.0, 1.0)]:
        best = float(x[np.argmax(adv * x - 0.5 * beta * x * x)])
        assert abs(best - adv / beta) < 2e-5
        r = math.exp(best)
        assert abs(push("dro", 0.001 * r, 0.001, adv, 0, 1, beta, 0)) < 1e-5


@app.function
def test_ratio_limit_matches_a_scan():
    # Raise p in steps of 1e-5 and keep the last p that the probability rule still pushes up.
    p = np.arange(1, 100_001) / 100_000.0
    for p_old in (0.01, 0.05, 0.3, 0.7, 0.9):
        for delta in (0.05, 0.15, 0.4):
            alive = p[push("dppo", p, p_old, 1.0, 0, 1, 0, delta) > 0.0]
            assert abs(alive.max() / p_old - ratio_limit(p_old, delta)) < 2e-5 / p_old


@app.function
def test_rule_crossing_matches_a_scan():
    # Below the crossing the ratio rule stops first, above it the probability rule does.
    for bound, delta in [(1.2, 0.15), (1.5, 0.2), (0.8, 0.15), (0.5, 0.3)]:
        cross, sign = rule_crossing(delta, bound), 1.0 if bound > 1.0 else -1.0
        low, high = min(bound, 1.0), max(bound, 1.0)
        for p_old in (0.9 * cross, 1.1 * cross):
            moves = np.linspace(0.0, 1.0, 100_001)
            p = p_old + sign * moves
            p = p[p > 0.0]  # a probability above 1 is allowed here: the crossing is a line of the plane
            first = {name: np.argmax(push(name, p, p_old, sign, low, high, 0, delta) == 0.0) for name in ("ppo", "dppo")}
            assert (first["ppo"] < first["dppo"]) == (p_old < cross)


@app.function
def test_the_probability_move_bounds_the_total_variation():
    # Independent definition of the distance: the largest difference of the probability of any set of tokens (2^5 sets).
    rng = np.random.default_rng(1)
    for _ in range(100):  # the bound holds for each pair, so no chance is involved
        a, b = rng.dirichlet(np.ones(5) * 0.5, 2)
        sets = max(abs(sum(a[k] - b[k] for k in range(5) if mask >> k & 1)) for mask in range(32))
        assert abs(total_variation(a, b) - sets) < 1e-12
        assert np.max(np.abs(a - b)) <= sets + 1e-12
        # The collapsed distribution (this token, every other token) has exactly this distance.
        assert abs(total_variation([a[0], 1 - a[0]], [b[0], 1 - b[0]]) - abs(a[0] - b[0])) < 1e-12


@app.function
def test_token_weight_matches_the_slope_of_an_explicit_reduction():
    # Build the padded (B, T) table of token losses with a prompt and padding, reduce it as the docs describe, and
    # move one entry: the change of the result is the weight of that token. The reductions are linear, so this is exact.
    def reduce(table, mask, agg):
        if agg == "FIXED_HORIZON":
            return float((table * mask).sum() / table.size)
        if agg == "TOKEN_MEAN":
            return float((table * mask).sum() / mask.sum())
        if agg == "SEQUENCE_MEAN":
            return float(np.mean([row[m > 0].mean() for row, m in zip(table, mask)]))
        return float((table * mask).sum())

    rng = np.random.default_rng(2)
    for lengths, prompt, T in [((7, 3), 4, 12), ((1, 20, 5), 2, 30)]:
        table, mask = rng.normal(size=(len(lengths), T)), np.zeros((len(lengths), T))
        for i, n in enumerate(lengths):
            mask[i, prompt:prompt + n] = 1.0
        for agg in ("FIXED_HORIZON", "TOKEN_MEAN", "SEQUENCE_MEAN", "SUM"):
            for i in range(len(lengths)):
                moved = table.copy()
                moved[i, prompt] += 1.0
                slope = reduce(moved, mask, agg) - reduce(table, mask, agg)
                assert abs(slope - token_weight(agg, lengths, T)[i]) < 1e-12


@app.function
def test_reusing_one_batch_stops_where_each_rule_says():
    # 2000 small updates on one token. One update moves p by at most step * r_max * A * p (1 - p)^2 < 0.02.
    s, d = reuse_settings(), defaults()
    end = {}
    for loss in ("is", "ppo", "cispo", "dro", "dppo"):
        low, high = d["cispo"] if loss == "cispo" else d["ppo"]
        end[loss] = reuse_one_batch(loss, s["p_old"], s["adv"], low, high, s["beta"], d["delta"], s["step"], s["updates"])
    assert end["is"] > 0.95 and end["cispo"] > 0.95
    assert 0.0 < end["ppo"] - d["ppo"][1] * s["p_old"] < 0.02
    assert 0.0 < end["dppo"] - (s["p_old"] + d["delta"]) < 0.02
    assert abs(end["dro"] - s["p_old"] * math.exp(s["adv"] / s["beta"])) < 1e-6


@app.function
def test_adam_removes_a_constant_factor_but_not_a_changing_one():
    # 200 seeded gradients. A factor of 0.1 on all of them leaves the steps. A factor that jumps does not cancel.
    g = np.random.default_rng(3).normal(0.5, 1.0, 200)
    assert np.allclose(adam_steps(0.1 * g), adam_steps(g), rtol=1e-6, atol=0.0)
    jumps = np.where(np.arange(200) % 10 == 0, 0.1, 1.0)
    assert np.max(np.abs(adam_steps(jumps * g) - adam_steps(g))) > 1e-4


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Every check is exact arithmetic, so no check can fail by chance.
    d = defaults()
    # Footing: the ratio 0.3 / 0.2 = 1.5 is the importance-sampling push for A = 1; PPO stops it above 1.2;
    # the weight p/q turns a mean under q into the mean under p, the inverse q/p does not.
    assert abs(push("is", 0.3, 0.2, 1.0, 0.8, 1.2, 0.0, 0.15) - 1.5) < 1e-12 and round(0.2 / 0.3, 2) == 0.67
    assert push("ppo", 0.3, 0.2, 1.0, 0.8, 1.2, 0.0, 0.15) == 0.0
    q, p, f = np.array([0.5, 0.5]), np.array([0.8, 0.2]), np.array([1.0, 0.0])
    assert abs(float(np.sum(q * (p / q) * f)) - float(np.sum(p * f))) < 1e-12
    assert abs(float(np.sum(q * (q / p) * f)) - float(np.sum(p * f))) > 0.1
    # Section 1: A = 0.5 and r = 1.5 give PPO 0, the CISPO cap h A = 0.60 and the plain push 0.75; at r = 1 all give A.
    assert push("ppo", 0.3, 0.2, 0.5, *d["ppo"], 0.0, d["delta"]) == 0.0
    assert abs(push("cispo", 0.3, 0.2, 0.5, *d["ppo"], 0.0, d["delta"]) - 0.60) < 1e-12
    assert abs(push("is", 0.3, 0.2, 0.5, *d["ppo"], 0.0, d["delta"]) - 0.75) < 1e-12
    for loss in ("is", "ppo", "cispo", "dro", "dppo"):
        assert abs(push(loss, 0.3, 0.3, 0.5, *d["ppo"], 0.5, d["delta"]) - 0.5) < 1e-12
    # Section 2: 0.01 -> 0.10 is stopped by the ratio rule only; the probability rule allows the ratio 4 at p_old = 0.05.
    assert push("ppo", 0.10, 0.01, 1.0, *d["ppo"], 0.0, d["delta"]) == 0.0
    assert push("dppo", 0.10, 0.01, 1.0, *d["ppo"], 0.0, d["delta"]) > 0.0
    assert abs(float(ratio_limit(0.05, d["delta"])) - 4.0) < 1e-12 and abs(1.0 / 0.05 - 20.0) < 1e-12
    # Section 3: 400 and 50 tokens; the short one decides 50 % under the sequence mean, 11 % under the token mean;
    # a doubled T halves the fixed-horizon weight.
    n = [400, 50]
    assert abs(n[1] * token_weight("SEQUENCE_MEAN", n, 1024)[1] - 0.5) < 1e-12
    assert round(100 * n[1] * token_weight("TOKEN_MEAN", n, 1024)[1]) == 11
    assert abs(token_weight("FIXED_HORIZON", n, 2048)[0] / token_weight("FIXED_HORIZON", n, 1024)[0] - 0.5) < 1e-12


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
    # A probability and a ratio are weights, the advantage is data, bounds and lengths are model.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # One ratio, six policy losses: PPO, GRPO, CISPO, DRO, DPPO and importance sampling

    A language model samples answers, and a reward gives each answer an advantage.
    Then the model trains on these answers, and with each update it moves away from the model that wrote them.
    Six loss functions handle this gap in different ways. One number per token shows how each loss handles it.

    | Where this idea lives in the repository | File |
    |---|---|
    | The six losses and the aggregation in PyTorch | [`reinforcement_learning/post_training/losses.py`](../../reinforcement_learning/post_training/losses.py) |
    | The lesson on post-training: SFT, DPO, GRPO and distillation | [`reinforcement_learning/post_training/README.md`](../../reinforcement_learning/post_training/README.md) |
    | The clipped surrogate of PPO, step by step | [`interactive_math/rl/08_ppo_clip.py`](../rl/08_ppo_clip.py) |
    | Where the advantage comes from | [`interactive_math/post_training/04_grpo_group_advantage.py`](04_grpo_group_advantage.py) |

    | Term | Meaning |
    |---|---|
    | token | A short piece of text, the unit that the model reads and writes |
    | completion | One sampled answer: a sequence of tokens |
    | generator | The copy of the model that samples the completions. It gives a sampled token the probability $p_{old}$ |
    | trainer | The copy of the model that gets the gradients. It gives the same token the probability $p$ |
    | log-probability | $\log p$, the number that every loss on this page works with |
    | ratio | $r = p / p_{old} = \exp(\log p - \log p_{old})$ |
    | advantage $A$ | Better ($A > 0$) or worse ($A < 0$) than the group mean. It is a constant in the loss |

    Sources: the pages [loss functions](https://docs.together.ai/docs/post-training/loss-functions)
    and [GRPO recipes](https://docs.together.ai/docs/post-training/grpo-recipes) of the Together documentation, and the papers named below.
    The documentation describes these losses in words. The formulas here follow that text and the papers.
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
    ## 1. The push on one token

    Six losses look different on paper. How can you compare them on one scale?
    Every loss is a sum of terms, one for each sampled token. The chain rule (T1) splits the gradient of one term:

    $$-\frac{\partial L}{\partial \theta} = c\;\nabla_\theta \log p, \qquad c = -\frac{\partial L}{\partial \log p}.$$

    The factor $\nabla_\theta \log p$ belongs to the model and is the same for all six losses. Only the push $c$ differs.
    Each push depends on the ratio $r$ (T2): the gap between trainer and generator for this token.
    A positive $c$ makes the token more likely. With $c = 0$ the token no longer trains.

    | Loss | Loss of one token | Push $c$ |
    |---|---|---|
    | importance sampling | $-r A$ | $r A$ |
    | PPO, GRPO | $-\min(r A,\ \operatorname{clip}(r, l, h)\, A)$ | $r A$, but 0 if $A > 0$ and $r > h$, or $A < 0$ and $r < l$ |
    | CISPO | $-\operatorname{sg}[\operatorname{clip}(r, l, h)]\, A \log p$ | $\operatorname{clip}(r, l, h)\, A$ |
    | DRO | $-\big(A \log p - \tfrac{\beta}{2} (\log r)^2\big)$ | $A - \beta \log r$ |
    | DPPO | $-M\, r A$ | $r A$, but 0 if $A > 0$ and $p - p_{old} > \delta$, or $A < 0$ and $p_{old} - p > \delta$ |

    Here $l$ and $h$ are the low and high bound of the ratio. The sign $\operatorname{sg}$ marks a factor without a gradient.
    Such a factor acts as a constant (T3), and so does a clipped term that no longer depends on $r$.
    $M$ is 1 for a kept token and 0 for a stopped one.
    PPO and GRPO have the same push. GRPO adds a choice of aggregation (section 3) and an optional KL penalty, which is zero here.
    The [API reference](https://docs.together.ai/reference/post-training/operations-forward-backward-create) names no default for $\beta$. Its example value is 0.05, a weak pull.
    Papers: [CISPO](https://arxiv.org/abs/2506.13585) (Eq. 4 and 5), [DRO](https://arxiv.org/abs/2405.19107) (Eq. 8) and [DPPO](https://arxiv.org/abs/2602.04879) (Eq. 12 and 13).

    Drag the numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    _d = defaults()
    push_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r &= \note{np}{\tangle{p}} \;/\; \note{no}{\tangle{po}}, \qquad A = \note{na}{\tangle{A}}, \\[6pt]"
                r"[\,l, h\,] &= [\note{nl}{\tangle{low}},\ \note{nh}{\tangle{high}}], \qquad \beta = \note{nb}{\tangle{beta}}"
                r"\end{aligned}"
            ),
            parameters={
                "p": {"value": 0.30, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "po": {"value": 0.20, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "A": {"value": 0.5, "min_value": -1, "max_value": 1, "step": 0.1, "digits": 1, "color": DATA},
                "low": {"value": _d["ppo"][0], "min_value": 0, "max_value": 1, "step": 0.01, "digits": 2, "color": MODEL},
                "high": {"value": _d["ppo"][1], "min_value": 1, "max_value": 3, "step": 0.01, "digits": 2, "color": MODEL},
                "beta": {"value": 0.5, "min_value": 0, "max_value": 1, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "np": "$p$: trainer, now",
                "no": "$p_{old}$: generator",
                "na": "advantage",
                "nl": "low bound of PPO and GRPO",
                "nh": "high bound",
                "nb": "pull of DRO towards $r = 1$",
            },
            theme="light",
        )
    )
    return (push_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, push_widget):
    _d, _v, _v0 = defaults(), push_widget.values, push_widget.committed_values
    _panels = [("importance sampling", "is"), ("PPO and GRPO", "ppo"), ("CISPO", "cispo"), ("DRO", "dro"), ("DPPO", "dppo")]
    _xmax = 5.0

    def _curve(_w, _name, _r):
        _low, _high = _d["cispo"] if _name == "cispo" else (float(_w["low"]), float(_w["high"]))
        return push(_name, _r * float(_w["po"]), float(_w["po"]), float(_w["A"]), _low, _high, float(_w["beta"]), _d["delta"])

    def _grid(_w):
        # r runs to 5, or to 1 / p_old, because p <= 1. Two points beside each bound draw the jump as a vertical line.
        _po, _top = float(_w["po"]), min(_xmax, 1.0 / float(_w["po"]))
        _edges = [float(_w["low"]), float(_w["high"]), 1.0 + _d["delta"] / _po, 1.0 - _d["delta"] / _po]
        _x = [*np.linspace(0.02, _top, 120), *[_e + _s * 1e-6 for _e in _edges for _s in (-1, 1)]]
        return np.array(sorted(_e for _e in _x if 0.02 <= _e <= _top))

    _rows, _before, _points, _titles = [], [], [], []
    _x, _x0 = _grid(_v), _grid(_v0)
    r_now = float(_v["p"]) / float(_v["po"])
    for _i, (_title, _name) in enumerate(_panels):
        _at = {"fx": _i % 3, "fy": _i // 3}
        _rows += [{**_at, "r": float(_a), "c": float(_b)} for _a, _b in zip(_x, _curve(_v, _name, _x))]
        _before += [{**_at, "r": float(_a), "c": float(_b)} for _a, _b in zip(_x0, _curve(_v0, _name, _x0))]
        _points.append({**_at, "r": min(r_now, _xmax), "c": float(_curve(_v, _name, np.array(r_now)))})
        _titles.append({**_at, "t": _title})
    _plain = [{**_t, "r": float(_a), "c": float(_a) * float(_v["A"])} for _t in _titles for _a in (0.02, _x[-1])]
    _seen = [_row["c"] for _row in _rows] + [0.0]
    _pad = 0.12 * (max(_seen) - min(_seen) + 0.2)
    push_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 26, marginBottom: 38, marginLeft: 44,
            fx: { domain: [0, 1, 2], axis: null }, fy: { domain: [0, 1], axis: null },
            x: { domain: [0, 5], label: "ratio r", ticks: 5 },
            y: { domain, grid: true, ticks: 5, label: "push c" },
            marks: [
                Plot.ruleY(titles, { fx: "fx", fy: "fy", y: 0, stroke: "#222222" }),
                Plot.ruleX(titles, { fx: "fx", fy: "fy", x: 1, stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(plain, { fx: "fx", fy: "fy", x: "r", y: "c", stroke: "#444444", strokeWidth: 1, clip: true }),
                Plot.line(before, { fx: "fx", fy: "fy", x: "r", y: "c", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { fx: "fx", fy: "fy", x: "r", y: "c", stroke: "#246bce", strokeWidth: 3, clip: true }),
                Plot.dot(points, { fx: "fx", fy: "fy", x: "r", y: "c", fill: hollow ? "white" : "#a23b78", stroke: "#a23b78", strokeWidth: 2, r: 5 }),
                Plot.text(titles, { fx: "fx", fy: "fy", text: "t", frameAnchor: "top", dy: -16, fontSize: 13, fontWeight: "bold" }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "plain": _plain, "points": _points, "titles": _titles,
                   "hollow": r_now > _xmax, "domain": [min(_seen) - _pad, max(_seen) + _pad]},
        width=740,
        height=430,
    )
    _edge = "Your ratio lies right of the axis, so a hollow dot marks its push at the edge." if r_now > _xmax else ""
    mo.vstack(
        [
            push_widget,
            push_plot,
            mo.md(
                rf"""
                Blue: the push $c$ over the ratio, for your $p_{{old}}$ and $A$. The magenta dot is your token.
                Thin dark line: the plain push $r A$. The blue curves end at $r = 1/p_{{old}}$, because $p \le 1$.
                CISPO keeps its default bounds [{_d["cispo"][0]:.0f}, {_d["cispo"][1]:.0f}], and DPPO keeps $\delta = {_d["delta"]:.2f}$. {_edge}
                While you drag, the dashed gray curves keep the pushes from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (r_now,)


@app.cell(hide_code=True)
def _(mo, push_widget, r_now):
    _d, _v = defaults(), push_widget.values
    _p, _po, _A, _low, _high, _beta = (float(_v[_k]) for _k in ("p", "po", "A", "low", "high", "beta"))
    _c = {_k: push(_k, _p, _po, _A, *(_d["cispo"] if _k == "cispo" else (_low, _high)), _beta, _d["delta"]) + 0.0
          for _k in ("is", "ppo", "cispo", "dro", "dppo")}
    _up = "up" if _A > 0 else "down"

    def _rule(_k):
        if abs(_A) < 1e-9:
            return "no advantage, no push"
        return "stopped" if _c[_k] == 0.0 else f"pushed {_up}"

    if abs(_A) < 1e-9:
        _cispo, _dro = "no advantage, no push", "only the pull towards $r = 1$" if _beta > 0 else "no push"
        _rest = ""
    else:
        _cispo = f"pushed {_up}" + (", at the cap" if r_now > _d["cispo"][1] else "")
        _turned = _c["dro"] * _A < 0
        _dro = "pulled back" if _turned else f"pushed {_up}" if abs(_c["dro"]) > 1e-12 else "at rest"
        if _beta == 0.0:
            _rest = r"With $\beta = 0$, DRO is the plain policy gradient: the push stays at $A$."
        elif _A / _beta > -math.log(_po):
            _rest = rf"DRO would come to rest at $r = e^{{A/\beta}}$, but $p = 1$ comes first at $r = {1 / _po:.2f}$."
        else:
            _rest = rf"DRO comes to rest at $r = e^{{A/\beta}} = {math.exp(_A / _beta):.3g}$."
    _widest = _d["dapo_high"]
    mo.md(rf"""
    **Analogy.** Five coaches watch one runner who already ran faster than planned. The first one cheers louder with each step.
    The second one goes silent at a line. The third one cheers on, but never above a fixed volume.
    The fourth one holds a rubber band, and the fifth one measures the distance in meters instead of percent.

    **Do.** Predict first, then drag to check:

    1. Keep $A > 0$ and drag $p$ from 0.10 to 0.60. Which panels drop to zero, and in which order?
    2. Set $A = -0.5$. On which side of $r = 1$ do PPO and DPPO stop now?
    3. Set $A = 0.5$ again and $p = 0.90$. Which loss pulls the token back down?

    **Observe.** Now $r = {_p:.2f} / {_po:.2f} = {r_now:.3f}$, and the probability moved by ${_p - _po:+.2f}$.

    | Loss | Push $c$ | Effect on this token |
    |---|---|---|
    | importance sampling | {_c["is"]:+.3f} | {_rule("is")} |
    | PPO, GRPO | {_c["ppo"]:+.3f} | {_rule("ppo")} |
    | CISPO | {_c["cispo"]:+.3f} | {_cispo} |
    | DRO | {_c["dro"]:+.3f} | {_dro} |
    | DPPO | {_c["dppo"]:+.3f} | {_rule("dppo")} |

    For $A > 0$ the plain push $r A$ feeds itself: a larger $r$ gives a larger push, and the push raises $r$.
    For $A < 0$ the push fades by itself, because $r$ falls towards 0. {_rest}

    At $r = 1$ all six losses give the same push $A$. So they differ only after the trainer has left the generator.
    In a log, `fb/loss/ratio/mean` near 1.0 is healthy, says the [monitoring page](https://docs.together.ai/docs/post-training/monitoring).
    It calls a clip share under 1 % to 2 % healthy. Above 10 %, lower the learning rate or widen the band.
    DAPO widens the upper side only, with $h = {_widest:.2f}$ ([paper](https://arxiv.org/abs/2503.14476), section 3.1 and experiments).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_push = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_push])
    return (check_push,)


@app.cell(hide_code=True)
def _(check_push, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_push.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Percent or points: which tokens each rule stops

    Section 1 shows that PPO and DPPO stop tokens at different places. Which tokens does each one stop?
    PPO and GRPO measure the move as a ratio. DPPO measures it as a difference of probabilities.
    Every probability lies between 0 and 1 (T4). So one ratio means a tiny move for a rare token and a large one for a common token.
    A token at $p_{old} = 0.01$ reaches $r = 10$ with a move of only 0.09.
    The ratio rule stops it long before. The probability rule with $\delta = 0.15$ does not even notice it.

    $$\text{ratio rule stops at } p = h\, p_{old}, \qquad \text{probability rule stops at } p = p_{old} + \delta
      \;\Rightarrow\; r_{max} = 1 + \frac{\delta}{p_{old}}.$$

    The plane below shows every token as a point $(p_{old}, p)$.
    Above the diagonal the token became more likely, and the rules for $A > 0$ apply.
    Below the diagonal it became less likely, and the rules for $A < 0$ apply. The low bound is the default, 0.8.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    _d = defaults()
    plane_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{ratio rule: } & \frac{\note{np}{\tangle{p}}}{\tangle{po}} > \note{nh}{\tangle{high}} \\[6pt]"
                r"\text{probability rule: } & \tangle{p} - \note{no}{\tangle{po}} > \note{nd}{\tangle{delta}}"
                r"\end{aligned}"
            ),
            parameters={
                "p": {"value": 0.10, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "po": {"value": 0.05, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "high": {"value": _d["ppo"][1], "min_value": 1.05, "max_value": 3, "step": 0.01, "digits": 2, "color": MODEL},
                "delta": {"value": _d["delta"], "min_value": 0.01, "max_value": 0.6, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={
                "np": "$p$: trainer, now",
                "no": "$p_{old}$: generator",
                "nh": "$h$: high bound of the ratio",
                "nd": r"$\delta$: limit of the move",
            },
            theme="light",
        )
    )
    return (plane_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, plane_widget):
    _v, _v0, _low = plane_widget.values, plane_widget.committed_values, defaults()["ppo"][0]
    _po, _p, _h, _dl = (float(_v[_k]) for _k in ("po", "p", "high", "delta"))
    _h0, _dl0 = float(_v0["high"]), float(_v0["delta"])
    _unit = lambda _y: float(min(max(_y, 0.0), 1.0))
    _x = sorted({*(_i / 100 for _i in range(101)), *(_e for _e in (
        rule_crossing(_dl, _h), rule_crossing(_dl, _low), 1 / _h, 1 - _dl, _dl) if 0 < _e < 1)})
    _kinds = ["only the ratio rule stops", "only the probability rule stops", "both stop"]
    _areas = []
    for _a in _x:
        _r_up, _q_up, _r_dn, _q_dn = _unit(_h * _a), _unit(_a + _dl), _unit(_low * _a), _unit(_a - _dl)
        for _kind, _side, _y1, _y2 in [
            (_kinds[0], "up", _r_up, max(_r_up, _q_up)), (_kinds[1], "up", _q_up, max(_r_up, _q_up)), (_kinds[2], "up", max(_r_up, _q_up), 1.0),
            (_kinds[0], "down", min(_r_dn, _q_dn), _r_dn), (_kinds[1], "down", min(_r_dn, _q_dn), _q_dn), (_kinds[2], "down", 0.0, min(_r_dn, _q_dn)),
        ]:
            _areas.append({"x": _a, "y1": _y1, "y2": _y2, "kind": _kind, "z": _kind + _side})
    _before = [{"x": _a, "y": _unit(_f(_a)), "z": _z} for _z, _f in enumerate((lambda _a: _h0 * _a, lambda _a: _a + _dl0)) for _a in _x]
    plane_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 26, marginBottom: 40, marginLeft: 44,
            color: { legend: true, domain: kinds, range: ["#d58bb5", "#a79be0", "#c9c9c9"] },
            x: { domain: [0, 1], label: "probability under the generator" },
            y: { domain: [0, 1], label: "probability under the trainer" },
            marks: [
                Plot.areaY(areas, { x: "x", y1: "y1", y2: "y2", fill: "kind", z: "z", fillOpacity: 0.75 }),
                Plot.line([[0, 0], [1, 1]], { stroke: "#222222" }),
                Plot.line(before, { x: "x", y: "y", z: "z", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.text([[0.36, 0.95]], { text: () => "more likely, A > 0", fill: "#222222" }),
                Plot.text([[0.70, 0.06]], { text: () => "less likely, A < 0", fill: "#222222" }),
                Plot.dot([point], { x: "x", y: "y", fill: "#246bce", stroke: "white", strokeWidth: 2, r: 7 }),
                Plot.frame(),
            ],
        })
        """,
        variables={"areas": _areas, "kinds": _kinds, "before": _before, "point": {"x": _po, "y": _p}},
        width=430,
        height=400,
    )
    _lx = np.logspace(-3, 0, 121)
    _names = ["probability rule", "ratio rule"]
    _limits = [{"x": float(_a), "y": float(_b), "rule": _names[0]} for _a, _b in zip(_lx, ratio_limit(_lx, _dl))]
    _limits += [{"x": float(_a), "y": min(_h, 1 / float(_a)), "rule": _names[1]} for _a in _lx]
    limit_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 26, marginBottom: 40, marginLeft: 44,
            color: { legend: true, domain: names, range: ["#6f5cbd", "#a23b78"] },
            x: { type: "log", domain: [0.001, 1], ticks: [0.001, 0.01, 0.1, 1], tickFormat: "~g", label: "probability under the generator" },
            y: { type: "log", domain: [0.8, 700], ticks: [1, 10, 100], tickFormat: "~g", grid: true, label: "largest ratio before the stop" },
            marks: [
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(limits, { x: "x", y: "y", stroke: "rule", strokeWidth: 2.5 }),
                Plot.ruleX([at], { stroke: "#246bce", strokeDasharray: "2,3" }),
                Plot.dot(point, { x: "x", y: "y", fill: "#246bce", stroke: "white", strokeWidth: 2, r: 7 }),
            ],
        })
        """,
        variables={"limits": _limits, "names": _names, "at": _po, "point": [{"x": _po, "y": _p / _po}] if _p >= _po else [],
                   "before": [{"x": float(_a), "y": float(_b)} for _a, _b in zip(_lx, ratio_limit(_lx, _dl0))]},
        width=300,
        height=400,
    )
    mo.vstack(
        [
            plane_widget,
            mo.hstack([plane_plot, limit_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the tokens that each rule stops. In the white area both rules let the token train.
                Right: the largest ratio that each rule allows for $A > 0$, on log axes.
                The blue dot is your token. The right plot shows it only if it became more likely.
                Both limits bend down on the right, because no token can exceed $p = 1$.
                While you drag, the dashed gray lines keep the limits from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, plane_widget):
    _d, _v = defaults(), plane_widget.values
    _po, _p, _h, _dl = (float(_v[_k]) for _k in ("po", "p", "high", "delta"))
    _low, _rise = _d["ppo"][0], _p >= _po
    _sign = 1.0 if _rise else -1.0
    _ratio = push("ppo", _p, _po, _sign, _low, _h, 0.0, _dl) == 0.0
    _prob = push("dppo", _p, _po, _sign, _low, _h, 0.0, _dl) == 0.0
    _verdict = {(True, True): "Both rules stop this token.", (False, False): "Both rules let this token train.",
                (True, False): "Only the ratio rule stops this token.", (False, True): "Only the probability rule stops this token."}[(_ratio, _prob)]
    _direction = "rose, so the rules for $A > 0$ apply" if _rise else "fell, so the rules for $A < 0$ apply"
    if _rise:
        _limits = (rf"At $p_{{old}} = {_po:.2f}$ the ratio rule allows $p$ up to ${min(_h * _po, 1.0):.3f}$. "
                   rf"The probability rule allows $p$ up to ${min(_po + _dl, 1.0):.2f}$, so a ratio up to ${float(ratio_limit(_po, _dl)):.2f}$.")
        _bound, _formula = _h, r"\delta/(h-1)"
    else:
        _limits = (rf"At $p_{{old}} = {_po:.2f}$ the ratio rule allows $p$ down to ${_low * _po:.3f}$. "
                   rf"The probability rule allows $p$ down to ${max(_po - _dl, 0.0):.2f}$.")
        _bound, _formula = _low, r"\delta/(1-l)"
    _cross = rule_crossing(_dl, _bound)
    _where = (rf"The two limits cross at $p_{{old}} = {_formula} = {_cross:.2f}$. Below this value the ratio rule is the stricter one, above it the probability rule."
              if _cross < 1.0 else rf"Here ${_formula} \ge 1$, so the ratio rule is the stricter one for every token.")
    mo.md(rf"""
    **Analogy.** A shop may raise each price by at most 20 %. Then chewing gum stays cheap forever, and a car can jump by thousands.
    Another shop may raise each price by at most 15 euros. Now the gum can become a luxury, and the car hardly moves.

    **Do.** Predict first, then drag to check:

    1. Set $p_{{old}} = 0.01$ and $p = 0.10$. Which rule stops this token?
    2. Set $p_{{old}} = 0.99$ and $p = 0.80$. The ratio is inside the band. Which rule reacts?
    3. Set $p_{{old}} = 0.90$ and drag $p$ up to 1.00. Can the ratio rule with $h = 1.20$ ever stop it?

    **Observe.** The probability {_direction}. The ratio is ${_p / _po:.3f}$ and the move is ${_p - _po:+.2f}$. {_verdict}
    {_limits} {_where}

    The DAPO paper gives the same example for the ratio rule with $h = 1.2$, in section 3.1.
    A token at 0.01 may rise to {0.01 * _d["ppo"][1]:.3f}. A token at 0.9 gets the limit {0.9 * _d["ppo"][1]:.2f}, which no probability can reach.
    Rare tokens can matter. The [CISPO paper](https://arxiv.org/abs/2506.13585), section 3.1, names "However" and "Wait": rare words at a fork of the reasoning.
    It reports that the clip drops them after the first update. A dropped token counts in `fb/loss/clip/high_fraction`.

    The probability rule has a reason in theory. The total variation distance measures how far two policies are apart.
    At one position it is at least $|p - p_{{old}}|$ (derivation below).
    The price: the ratio of a rare token has no fixed limit, so its push $r A$ can become large.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_rules = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_rules])
    return (check_rules,)


@app.cell(hide_code=True)
def _(check_rules, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_rules.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. From many tokens to one number

    Sections 1 and 2 look at one token. But one step trains on a whole batch, and the loss must become one number.
    A batch is a table with $B$ rows of $T$ positions. Prompt and padding positions have the mask 0.
    A sum divided by a number gives each term the weight one over that number (T5). So the divisor decides how much each token counts.
    For GRPO the [documentation](https://docs.together.ai/docs/post-training/grpo-recipes) describes three types:

    | `loss_agg_type` | What it divides by | Weight of one token of sequence $i$ |
    |---|---|---|
    | `FIXED_HORIZON` (default) | all batch tokens, with padding | $1/(B\,T)$ |
    | `TOKEN_MEAN` | the trained tokens | $1/\sum_j n_j$ |
    | `SEQUENCE_MEAN` | the tokens of each sequence, then the sequences | $1/(B\,n_i)$ |

    Here $n_i$ is the number of trained tokens of sequence $i$. The other five losses sum the tokens, so each weight is 1.
    The [GRPO paper](https://arxiv.org/abs/2402.03300) uses the sequence mean in its Eq. (3). The [DAPO paper](https://arxiv.org/abs/2503.14476) uses the token mean in its Eq. (12).

    Take a batch with two completions, $B = 2$, and drag their lengths.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    weight_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{fixed horizon: } & \frac{1}{2 \cdot \note{nT}{\tangle{T}}} \qquad"
                r"\text{token mean: } \frac{1}{\note{n1}{\tangle{n1}} + \note{n2}{\tangle{n2}}} \\[8pt]"
                r"\text{sequence mean: } & \frac{1}{2 \cdot \tangle{n1}} \ \text{ and }\ \frac{1}{2 \cdot \tangle{n2}}"
                r"\end{aligned}"
            ),
            parameters={
                "T": {"value": 1024, "min_value": 512, "max_value": 2048, "step": 16, "digits": 0, "color": MODEL},
                "n1": {"value": 400, "min_value": 10, "max_value": 500, "step": 10, "digits": 0, "color": STATE},
                "n2": {"value": 50, "min_value": 10, "max_value": 500, "step": 10, "digits": 0, "color": UNCERTAINTY},
            },
            notes={
                "nT": "$T$: padded row length",
                "n1": "$n_1$: trained tokens",
                "n2": "$n_2$: trained tokens",
            },
            theme="light",
        )
    )
    return (weight_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, weight_widget):
    _v, _v0 = weight_widget.values, weight_widget.committed_values
    _aggs = [("fixed horizon", "FIXED_HORIZON"), ("token mean", "TOKEN_MEAN"), ("sequence mean", "SEQUENCE_MEAN")]
    _who = ["sequence 1", "sequence 2"]

    def _table(_w):
        _n = [int(_w["n1"]), int(_w["n2"])]
        return [{"agg": _label, "who": _s, "total": _k * _t, "one": 1000 * _t}
                for _label, _agg in _aggs for _s, _k, _t in zip(_who, _n, token_weight(_agg, _n, int(_w["T"])))]

    _now, _old = _table(_v), _table(_v0)
    total_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 26, marginBottom: 34, marginLeft: 44,
            color: { legend: true, domain: who, range: ["#246bce", "#b45b1b"] },
            x: { domain: aggs, label: null },
            y: { domain: [0, 1.08], grid: true, label: "total weight of each sequence, n · w" },
            marks: [
                Plot.barY(rows, { x: "agg", y: "total", fill: "who", insetLeft: 12, insetRight: 12, order: who }),
                Plot.tickY(before, { x: "agg", y: "total", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _now, "who": _who, "aggs": [_a for _a, _ in _aggs],
                   "before": [{"agg": _r["agg"], "total": _r["total"]} for _r in _old if _r["who"] == _who[0]]
                   + [{"agg": _a, "total": sum(_r["total"] for _r in _old if _r["agg"] == _a)} for _a, _ in _aggs]},
        width=370,
        height=290,
    )
    one_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 26, marginBottom: 34, marginLeft: 44,
            color: { domain: who, range: ["#246bce", "#b45b1b"] },
            fx: { domain: aggs, label: null, axis: "bottom" },
            x: { domain: who, axis: null },
            y: { grid: true, label: "weight of one token, times 1000" },
            marks: [
                Plot.barY(rows, { fx: "agg", x: "who", y: "one", fill: "who" }),
                Plot.tickY(before, { fx: "agg", x: "who", y: "one", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _now, "before": _old, "who": _who, "aggs": [_a for _a, _ in _aggs]},
        width=370,
        height=290,
    )
    mo.vstack(
        [
            weight_widget,
            mo.hstack([total_plot, one_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the total weight of each sequence. The height of the bar sets the size of the step, and the colors show who decides.
                Right: the weight of one single token. While you drag, the dashed gray ticks keep the values from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, weight_widget):
    _v = weight_widget.values
    _n, _T = [int(_v["n1"]), int(_v["n2"])], int(_v["T"])
    _fixed, _token, _seq = (token_weight(_a, _n, _T) for _a in ("FIXED_HORIZON", "TOKEN_MEAN", "SEQUENCE_MEAN"))
    _long, _short = (0, 1) if _n[0] >= _n[1] else (1, 0)
    _share = 100.0 * _n[_long] / sum(_n)
    if _n[0] == _n[1]:
        _who = "Both sequences have the same length, so every type gives them the same weight."
    else:
        _who = (rf"Sequence {_long + 1} holds {_share:.0f} % of the trained tokens, so it gets {_share:.0f} % of the update "
                rf"under the fixed horizon and the token mean. "
                rf"Under the sequence mean both get 50 %, and one token of sequence {_short + 1} counts "
                rf"{_seq[_short] / _seq[_long]:.1f} times as much as one of sequence {_long + 1}.")
    mo.md(rf"""
    **Analogy.** Two classes vote on a trip. Either each child has one vote, or each class has one vote.
    With one vote for each class, a child in the small class has more power.

    **Do.** Predict first, then drag to check:

    1. Drag $n_2$ from 50 to 400. Which bars change on the left, and which ones stay at 1?
    2. Drag $T$ from 1024 to 2048. What happens to the fixed horizon, although no trained token changed?
    3. Set $n_1 = 500$ and $n_2 = 10$. Which type lets the short answer decide half of the update?

    **Observe.** {_who}

    The fixed horizon gives a total weight of ${sum(_a * _b for _a, _b in zip(_n, _fixed)):.3f}$, the other two give ${sum(_a * _b for _a, _b in zip(_n, _token)):.0f}$.
    One long prompt in the batch raises $T$ and shrinks the step for every sequence in it.
    The sum of the other losses gives the total weight {sum(_n)}: it grows with the number of trained tokens.
    So the documentation warns: aggregation changes the effective learning rate. Keep it fixed when you compare runs.

    [Adam](https://arxiv.org/abs/1412.6980) divides each gradient by its own running size, so a constant factor has no effect there.
    A factor that changes from batch to batch does not cancel. The fixed horizon and the plain sum both have such a factor.
    The gradient clip sees even a constant factor: by default the [optimizer step](https://docs.together.ai/reference/post-training/operations-optim-step-create) limits the gradient norm to 1.
    A larger loss scale reaches this limit earlier.
    The DAPO paper, section 3.3, adds a warning about the sequence mean. It punishes the tokens of long, poor answers too weakly.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_weights = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_weights])
    return (check_weights,)


@app.cell(hide_code=True)
def _(check_weights, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_weights.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s, _d = reuse_settings(), defaults()
    _rows = []
    for _label, _loss, _why in [
        ("importance sampling", "is", "nothing stops it"), ("PPO, GRPO", "ppo", r"just above $h\,p_{old}$"),
        ("CISPO", "cispo", "the push has a cap, but no stop"), ("DRO", "dro", r"$p_{old}\,e^{A/\beta}$"),
        ("DPPO", "dppo", r"just above $p_{old} + \delta$")]:
        _low, _high = _d["cispo"] if _loss == "cispo" else _d["ppo"]
        _end = reuse_one_batch(_loss, _s["p_old"], _s["adv"], _low, _high, _s["beta"], _d["delta"], _s["step"], _s["updates"])
        _rows.append(f"| {_label} | {_end:.3f} | {_end / _s['p_old']:.2f} | {_why} |")
    _body = "\n            ".join(_rows)
    mo.accordion(
        {
            "Derivation: the five pushes": mo.md(r"""
            Why differentiate by $\log p$? The chain rule (T1) puts the whole model into the factor $\nabla_\theta \log p$.
            Write $x = \log p$ and $r = e^{x - x_{old}}$ (T2). The generator's $x_{old}$ is a constant, so $\partial r/\partial x = r$.

            1. Importance sampling: $L = -rA$, so $c = rA$.
            2. PPO and GRPO: inside the band both terms of the minimum equal $rA$, so $c = rA$.
               For $A > 0$ and $r > h$ the smaller term is $hA$. It is constant, so $c = 0$ (T3).
               For $A > 0$ and $r < l$ the smaller term is $rA$, so $c = rA$: a bad move always gets its correction.
               For $A < 0$ the roles of $l$ and $h$ swap.
            3. CISPO: the clipped ratio carries no gradient (T3). The only variable is $\log p$, so $c = \operatorname{clip}(r, l, h)\,A$.
            4. DRO: $\partial (\log r)^2/\partial x = 2 \log r$, so $c = A - \beta \log r$.
            5. DPPO: the mask $M$ carries no gradient (T3). So $c = M r A$.

            The factor $\frac12$ of the DRO penalty is our reading. The documentation says only "quadratic log-ratio penalty".
            Eq. (8) of the DRO paper has the same factor, after a division by its temperature $\tau$. The authors recommend this division.
            The paper measures the ratio against a fixed reference policy. The documentation asks for the generator's log-probabilities only.

            `test_push_matches_finite_differences_of_each_loss` compares each $c$ with the numerical slope of the loss.
            `test_bounds_hold_on_the_slider_grid` checks the bounds with integers for all pairs $(p_{old}, p)$ of the sliders.
            `test_dro_rests_at_the_top_of_its_objective` finds the resting point $r = e^{A/\beta}$ by a grid search.
            """),
            "Derivation: one batch, many updates": mo.md(rf"""
            Why repeat updates on one sample? PPO reuses one batch for many epochs ([PPO](../rl/08_ppo_clip.py), section 3).
            Let one parameter set the probability of one token, $p = 1/(1 + e^{{-\theta}})$. Then $\partial \log p/\partial\theta = 1 - p$.
            Repeat the update $\theta \leftarrow \theta + \eta\, c\,(1 - p)$ on the same sample, with a fixed $p_{{old}}$ and $A$.
            Each loss goes to the point where its push vanishes.
            The table uses $p_{{old}} = {_s["p_old"]}$, $A = {_s["adv"]}$, $\beta = {_s["beta"]}$, $\eta = {_s["step"]}$ and {_s["updates"]} updates.

            | Loss | last $p$ | last $r$ | Where it goes |
            |---|---|---|---|
            {_body}

            PPO and DPPO overshoot their bound by a part of one step. The push is still full below the bound.
            So a large learning rate jumps far past the bound. Only DRO pulls the token back.
            `test_reusing_one_batch_stops_where_each_rule_says` checks the five end points.
            """),
            "Derivation: the limits in the plane": mo.md(r"""
            Why divide by $p_{old}$? The ratio rule speaks in ratios, so the probability limit must become a ratio, too.
            The probability rule stops a rise at $p = p_{old} + \delta$. Divide by $p_{old}$: $r_{max} = 1 + \delta/p_{old}$.
            The ratio rule stops it at $p = h\,p_{old}$. The two are equal at $h\,p_{old} = p_{old} + \delta$, so at $p_{old} = \delta/(h-1)$.
            With the defaults this is $0.15/0.2 = 0.75$. For a fall, the same step gives $\delta/(1-l) = 0.75$.
            A rising token with $p_{old} > 1/h$ never meets the ratio rule, because $p \le 1$ (T4).

            Why a distance between policies? It gives the probability rule a reason in theory.
            Take all sets $S$ of tokens, and compare the probability of each set under the two policies.
            The largest difference is the total variation distance:
            $\mathrm{TV} = \max_S |\pi(S) - \pi_{old}(S)| = \frac12 \sum_k |\pi_k - \pi_{old,k}|$.
            Choose the set $S$ with only the sampled token. Then $|p - p_{old}| \le \mathrm{TV}$.
            The DPPO paper calls this the binary approximation, Eq. (13). It names the KL divergence as a second choice.
            The documentation describes only thresholds in probability space.
            Tests: `test_ratio_limit_matches_a_scan`, `test_rule_crossing_matches_a_scan`,
            `test_the_probability_move_bounds_the_total_variation`.
            """),
            "Derivation: the weight of one token": mo.md(r"""
            Why a derivative by one token loss? It says how much the result moves when that one loss moves (T5).
            Let $L_{it}$ be the loss of token $t$ in sequence $i$, and $m_{it}$ its mask. All three types are linear in $L_{it}$:

            $$\frac{\sum_{it} m_{it} L_{it}}{B\,T}, \qquad \frac{\sum_{it} m_{it} L_{it}}{\sum_{it} m_{it}}, \qquad
              \frac1B \sum_i \frac{\sum_t m_{it} L_{it}}{n_i}.$$

            The weight of a token is the derivative by its $L_{it}$: $1/(BT)$, $1/\sum_j n_j$ and $1/(B n_i)$.
            The total of sequence $i$ is $n_i$ times this weight.
            For the first two types it is proportional to $n_i$. For the third it is $1/B$.
            `test_token_weight_matches_the_slope_of_an_explicit_reduction` moves one entry of a padded table and reads the change.

            Why look at the optimizer? A factor on every token weight scales the gradient, like a learning rate.
            Adam computes $m/\sqrt{v}$ from running means of $g$ and $g^2$. Replace $g$ by $s\,g$: $m$ grows by $s$, and $\sqrt v$ grows by $s$.
            The quotient stays if $s$ is constant. `test_adam_removes_a_constant_factor_but_not_a_changing_one` shows both cases.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _d = teach_back_case(), defaults()
    (_ro, _rp), (_co, _cp) = _c["rare"], _c["common"]
    _l, _h = _d["ppo"]
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A batch holds two tokens, and you use the default bounds of the documentation.
            Token 1 has $A > 0$ and went from {_ro:.2f} to {_rp:.2f}. Token 2 has $A < 0$ and went from {_co:.2f} to {_cp:.2f}.
            Which of them still trains under PPO, under CISPO and under DPPO? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    Token 1 has the ratio {_rp / _ro:.1f} and the move {_rp - _ro:+.2f}. PPO stops it, because {_rp / _ro:.1f} > {_h:.1f}.
                    CISPO pushes it with the capped weight {min(_rp / _ro, _d["cispo"][1]):.0f}. DPPO keeps it, because {_rp - _ro:.2f} < {_d["delta"]:.2f}.

                    Token 2 has the ratio {_cp / _co:.3f} and the move {_cp - _co:+.2f}. PPO keeps it, because {_cp / _co:.3f} > {_l:.1f}.
                    CISPO keeps it with the weight {_cp / _co:.3f}. DPPO stops it, because {abs(_cp - _co):.2f} > {_d["delta"]:.2f}.

                    The ratio rule protects against large relative moves of rare tokens.
                    The probability rule protects against large absolute moves of common tokens.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If a push was wrong, reread the table of section 1 and the first derivation.
            If the two rules got mixed up, reread section 2.
            For the surrogate of PPO itself, read [`08_ppo_clip.py`](../rl/08_ppo_clip.py).
            There is one more choice for GRPO: the sequence ratio of [GSPO](https://arxiv.org/abs/2507.18071).
            It gives one ratio to the whole completion and clips all of its tokens together.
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
