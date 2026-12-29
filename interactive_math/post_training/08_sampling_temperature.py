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
def softmax(logits, temperature=1.0):
    """pi_T(k) = exp(z_k / T) / sum_j exp(z_j / T). With temperature 1 this is the model itself, pi_1."""
    z = np.asarray(logits, dtype=float) / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


@app.function
def token_push(logits, temperature):
    """Mean of d log pi_1(y) / dz = e_y - pi_1 over tokens y drawn from pi_T: the vector pi_T - pi_1."""
    return softmax(logits, temperature) - softmax(logits)


@app.function
def group_push(logits, temperature, group_size, cov_reward_length):
    """(G - 1) Cov(R, L) (pi_T - pi_1): the mean of sum_i A_i sum_t d log pi_1(y_it) / dz over one group.

    Every position has the logits z, the answers are independent, and the tokens do not change the reward.
    """
    return (group_size - 1) * cov_reward_length * token_push(logits, temperature)


@app.function
def entropy(p):
    """H(p) = -sum_k p_k log p_k in nats."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


@app.function
def entropy_slope(logits, direction):
    """Rate of change of H(softmax(z)) when the logits move along `direction`: -sum_k p_k (z_k - zbar) d_k."""
    z = np.asarray(logits, dtype=float)
    p = softmax(z)
    return float(-(p * (z - p @ z)) @ np.asarray(direction, dtype=float))


@app.function
def mean_logprob(logits, temperature):
    """Expected log pi_1(y) of a token drawn from pi_T: sum_k pi_T(k) log pi_1(k) = -H(pi_T) - KL(pi_T || pi_1)."""
    return float(softmax(logits, temperature) @ np.log(softmax(logits)))


@app.function
def reward_length_cov(success, len_right, len_wrong):
    """Cov(R, L) = s (1 - s) (l_right - l_wrong) for a reward of 1 or 0; l_*: mean lengths of right and wrong answers."""
    return success * (1.0 - success) * (len_right - len_wrong)


@app.function
def toy():
    """The toy of section 2: logits of the three wrong tokens, K decisive tokens, tokens of a right answer, step size.

    310 is close to the mean length of the right answers at the start of our runs.
    """
    return {"others": [0.0, -1.0, -2.0], "decisive": 4, "len_right": 310, "steps": 50, "rate": 2.0}


@app.function
def start_logits(success, temperature, decisive, others):
    """Logits with the right token first: pi_T(right)^K = success, so z_right = T log(a / (1 - a) sum_j exp(z_j / T))."""
    a = success ** (1.0 / decisive)
    others = np.asarray(others, dtype=float)
    right = temperature * math.log(a / (1.0 - a) * float(np.exp(others / temperature).sum()))
    return np.array([right, *others])


@app.function
def expected_update(logits, temperature, group_size, decisive, len_right, len_wrong):
    """Mean of sum_i A_i sum_t (e_y - pi_1) over one group of the toy, as (learn, length, s) with s = pi_T(0)^K.

    The toy: the same logits at every position; right if the first K tokens are token 0; len_right or len_wrong tokens.
    learn = (G - 1) K s (e_0 - pi_T), what the reward teaches. length = (G - 1) Cov(R, L) (pi_T - pi_1).
    """
    p_t = softmax(logits, temperature)
    s = float(p_t[0] ** decisive)
    learn = (group_size - 1) * decisive * s * (np.eye(len(p_t))[0] - p_t)
    length = group_push(logits, temperature, group_size, reward_length_cov(s, len_right, len_wrong))
    return learn, length, s


@app.function
def feedback_loop(temperature, group_size, success, len_wrong, steps=None):
    """z <- z + rate * E[update] / (G (s l_right + (1 - s) l_wrong)): the token mean, without sampling noise.

    Returns one dict per step: success s, entropy H(pi_1), mean_logprob and Cov(R, L).
    """
    t = toy()
    steps = t["steps"] if steps is None else steps
    z = start_logits(success, temperature, t["decisive"], t["others"])
    rows = []
    for n in range(steps + 1):
        learn, length, s = expected_update(z, temperature, group_size, t["decisive"], t["len_right"], len_wrong)
        rows.append({"step": n, "success": s, "entropy": entropy(softmax(z)), "logprob": mean_logprob(z, temperature),
                     "cov": reward_length_cov(s, t["len_right"], len_wrong)})
        tokens = group_size * (s * t["len_right"] + (1.0 - s) * len_wrong)
        z = z + t["rate"] * (learn + length) / tokens
    return rows


@app.function
def importance_push(logits, temperature, cap):
    """sum_y pi_T(y) w(y) (e_y - pi_1) with w = min(pi_1 / pi_T, cap). Without the cap it is 0."""
    p_1, p_t = softmax(logits), softmax(logits, temperature)
    w = np.minimum(p_1 / p_t, cap)
    return (p_t * w) @ (np.eye(len(p_1)) - p_1)


@app.function
def chi_square(logits, temperature):
    """chi^2(pi_1 || pi_T) = sum_k pi_1(k)^2 / pi_T(k) - 1 = E_{pi_T}[w^2] - 1 for the uncapped weight w = pi_1 / pi_T."""
    p_1, p_t = softmax(logits), softmax(logits, temperature)
    return float((p_1**2 / p_t).sum() - 1.0)


@app.function
def answer_weight_variance(logits, temperature, length):
    """Variance of the product of `length` independent token weights pi_1 / pi_T: (1 + chi^2)^L - 1."""
    return (1.0 + chi_square(logits, temperature)) ** length - 1.0


@app.function
def toy_logits():
    """Start logits of the token widget in section 1, also used in section 3."""
    return [2.0, 1.0, 0.0, -1.0]


@app.function
def clip_example():
    """The default high bound of the ratio in the docs (notebook 05), and the 50 steps of our runs."""
    return {"high": 1.2, "batches": 50}


@app.function
def measured_runs():
    """GRPO on GSM8K with Qwen3.5-2B, 50 steps, 2 seeds per arm, learning rate 2e-5, groups of 8 answers.

    Source: reinforcement_learning/post_training/results/summary.json, key "temperature" (report.py, stage temperature
    of slurms/post_training.sh). Each tuple: (step, mean, smallest, largest) over the two seeds. penalty: the overlong
    penalty factor of notebook 04. logprob: the training metric mean_logprob, every 5th step. val_accuracy: greedy,
    400 validation questions. test_accuracy: greedy, 1318 GSM8K test questions, one value per seed.
    """
    steps, val_steps = (1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50), (0, 10, 20, 30, 40, 50)
    raw = {  # arm: temperature, penalty, test accuracy, then mean, smallest, largest of logprob and of val_accuracy
        "t0.7_p0.0": (0.7, 0.0, (0.639, 0.577),
                      [-0.242, -0.255, -0.339, -0.501, -0.794, -1.076, -1.852, -3.616, -4.338, -4.046, -4.136], [-0.251, -0.280, -0.352, -0.531, -0.806, -1.206, -2.015, -3.791, -4.558, -4.153, -4.156],
                      [-0.232, -0.230, -0.327, -0.472, -0.782, -0.946, -1.689, -3.441, -4.118, -3.939, -4.116],
                      [0.767, 0.784, 0.765, 0.757, 0.665, 0.623], [0.767, 0.772, 0.760, 0.755, 0.652, 0.595], [0.767, 0.795, 0.770, 0.760, 0.677, 0.650]),
        "t0.7_p1.0": (0.7, 1.0, (0.501, 0.646),
                      [-0.271, -0.263, -0.286, -0.449, -0.634, -1.119, -1.530, -3.009, -4.369, -4.295, -4.550], [-0.272, -0.276, -0.302, -0.480, -0.683, -1.142, -1.629, -3.129, -4.605, -4.589, -4.763],
                      [-0.271, -0.251, -0.271, -0.418, -0.586, -1.096, -1.432, -2.890, -4.133, -4.001, -4.336],
                      [0.765, 0.752, 0.756, 0.767, 0.661, 0.555], [0.762, 0.748, 0.748, 0.755, 0.623, 0.482], [0.767, 0.757, 0.765, 0.780, 0.700, 0.627]),
        "t1.0_p0.0": (1.0, 0.0, (0.808, 0.783),
                      [-0.429, -0.470, -0.401, -0.420, -0.421, -0.392, -0.358, -0.316, -0.330, -0.362, -0.358], [-0.436, -0.493, -0.440, -0.442, -0.428, -0.411, -0.403, -0.321, -0.357, -0.404, -0.359],
                      [-0.423, -0.447, -0.362, -0.398, -0.414, -0.373, -0.313, -0.311, -0.303, -0.320, -0.357],
                      [0.767, 0.780, 0.809, 0.824, 0.828, 0.829], [0.767, 0.775, 0.807, 0.812, 0.825, 0.825], [0.767, 0.785, 0.810, 0.835, 0.830, 0.833]),
        "t1.0_p1.0": (1.0, 1.0, (0.774, 0.764),
                      [-0.469, -0.456, -0.382, -0.357, -0.337, -0.362, -0.276, -0.330, -0.335, -0.339, -0.313], [-0.490, -0.460, -0.387, -0.385, -0.364, -0.399, -0.290, -0.378, -0.369, -0.367, -0.349],
                      [-0.449, -0.453, -0.376, -0.328, -0.309, -0.324, -0.262, -0.283, -0.302, -0.312, -0.278],
                      [0.767, 0.771, 0.772, 0.789, 0.791, 0.797], [0.767, 0.762, 0.765, 0.775, 0.782, 0.795], [0.767, 0.780, 0.780, 0.802, 0.800, 0.800]),
    }
    return {arm: {"temperature": r[0], "penalty": r[1], "test_accuracy": r[2], "logprob": list(zip(steps, *r[3:6])),
                  "val_accuracy": list(zip(val_steps, *r[6:9]))} for arm, r in raw.items()}


@app.function
def measured_logs():
    """Numbers from the training logs of the same runs, not in summary.json.

    cov: mean over the logged groups of each step of sum_i A_i L_i / (G - 1), in windows of 10 steps; L in tokens with
    the stop token, re-counted with the model's tokenizer, capped at 768. The log of a step holds the groups that trained,
    those with a signal: 16, and fewer from step 40 on at T = 0.7. The file step_0000 is step 1. Row: first step, last step,
    Cov(R, L), success rate, mean length of right and of wrong answers, each a mean over these groups.
    cov_first_window_penalty: steps 1 to 10, reward with the overlong penalty.
    ratio, clip: largest |fb/loss/ratio/mean - 1| and fb/loss/clip/high_fraction of any step of the 8 runs.
    """
    return {"cov": {0.7: [(1, 10, -17.9, 0.641, 312, 401), (11, 20, -27.1, 0.609, 265, 399), (21, 30, -34.8, 0.515, 219, 384),
                          (31, 40, -52.5, 0.356, 168, 434), (41, 50, -64.3, 0.211, 218, 583)],
                    1.0: [(1, 10, -23.2, 0.639, 303, 418), (11, 20, -24.9, 0.643, 336, 460), (21, 30, -20.6, 0.614, 359, 462),
                          (31, 40, -18.1, 0.648, 339, 435), (41, 50, -17.0, 0.629, 354, 442)]},
            "cov_first_window_penalty": {0.7: -30.2, 1.0: -47.4}, "ratio": 0.0015, "clip": 0.00093}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("The generator samples at temperature T, and the loss uses log $\\pi_{1}$. What is the mean push of one sampled token?",
         "$\\pi_{T}$ - $\\pi_{1}$, because d log $\\pi_{1}$(y)/dz = $e_{y}$ - $\\pi_{1}$ and the mean of $e_{y}$ over y ~ $\\pi_{T}$ is $\\pi_{T}$. It is 0 only for T = 1."),
        ("Why does the ratio stay at 1 when the sampling temperature is wrong for the loss?",
         "At the first update the trainer and the generator have the same weights, and both give log $\\pi_{1}$. The temperature only chooses the tokens."),
        ("Which metric shows the drift, and what is its expected value?",
         "mean_logprob, the mean log $\\pi_{1}$ of the generator's own samples: -H($\\pi_{T}$) - KL($\\pi_{T}$ || $\\pi_{1}$). It falls when the model becomes random."),
        ("What is the mean push of one group with G answers, if every position has the same logits?",
         "(G - 1) Cov(R, L) ($\\pi_{T}$ - $\\pi_{1}$). For a reward of 0 or 1: Cov(R, L) = s (1 - s) ($l_{\\mathrm{right}}$ - $l_{\\mathrm{wrong}}$)."),
        ("T is below 1, and the wrong answers are longer. Which way does the entropy go?",
         "Up. Cov(R, L) < 0 turns the push against the sharpening. Random answers fail more often and run longer: a loop."),
        ("What changes if the trainer computes the loss with log $\\pi_{T}$?",
         "The mean push is 0, and the trained policy is softmax(z/T). Greedy evaluation stays. The generator must record log $\\pi_{T}$ too."),
        ("What is the price of the importance weight $\\pi_{1}$/$\\pi_{T}$?",
         "A cap leaves part of the push, and the answers still come from $\\pi_{T}$. The weight of a whole answer has the variance (1 + chi^2)${}^{L}$ - 1."),
        ("Why does a clip on the ratio not stop the drift?",
         "Each batch starts at r = 1, so every loss gives the full push. The clip limits one batch to a factor h, and N batches to $h^{N}$."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Temperature divides the logits",
         "At temperature T, the sampler gives token k the probability exp($z_{k}$ / T) divided by the sum of all exp($z_{j}$ / T). "
         "T = 1 gives the model itself."),
        ("T2", "Mean of one-hot is the distribution",
         "For a token y drawn from a distribution p, the mean of the one-hot vector $e_{y}$ is p."),
        ("T3", "Covariance: mean product minus product",
         "The covariance of two random variables is the mean of their product minus the product of their means."),
        ("T4", "Independent means multiply",
         "The mean of a product of independent random variables is the product of their means."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Token push: sampler minus model", ["T1", "T2"]),
        ("G", "Group push: covariance sets the sign", ["P", "T3", "T4"]),
        ("C", "Cures: match or reweight the sampler", ["P", "T4"]),
        ("D", "Sample without a hidden drift", ["G", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two tokens have the logits 2 and 1. The sampler uses T = 0.5. What probability does the first token get?",
         "0.88", ["0.73", "0.62", "1.00"],
         r"The sampler divides the logits by $T$: $e^{4} / (e^{4} + e^{2}) = 0.88$. "
         "The answer 0.73 ignores the temperature, and 0.62 multiplies by T instead of dividing. "
         "A low temperature sharpens, but every token keeps a chance, so 1.00 is wrong. "
         "If this was new, read [Soft RL and entropy](../rl/09_soft_rl_entropy.py), section 1."),
        ("footing", "A model gives three tokens the probabilities 0.5, 0.3 and 0.2. The sampler draws token 1. "
         "What is the slope of its log-probability for its own logit?",
         "+0.5", ["+1.0", "+2.0", "-0.5"],
         r"The slope of $\log \pi(y)$ for the logits is $e_y - \pi$, so it is $1 - 0.5 = 0.5$ on the drawn token. "
         r"The answer 1.0 forgets the $-\pi$ part. The answer 2.0 is $1/p$, the slope for the probability, not the logit. "
         "If this was new, read [Supervised fine-tuning](01_sft_masked_cross_entropy.py), section 2."),
        ("footing", "A group of four answers gets the rewards 1, 0, 0 and 1. What is the advantage of a wrong answer?",
         "-0.5", ["0.0", "-1.0"],
         "The advantage is the reward minus the group mean: 0 - 0.5 = -0.5. "
         "The answer 0.0 takes the reward itself, so a wrong answer would teach nothing. "
         "If this was new, read [GRPO](04_grpo_group_advantage.py), section 1."),
        (1, "The sampler uses T = 0.7, and the loss uses log $\\pi_{1}$. What ratio r does the first update log?",
         "1.000", ["0.700", "1.429"],
         r"The ratio compares the trainer with the generator. At the first update both have the same weights and report $\log \pi_1$. "
         "So r = 1 for every token. The answer 1.429 = 1 / 0.7 assumes that the ratio sees the temperature."),
        (1, "The sampler uses T = 0.7, and the loss uses log $\\pi_{1}$. What does the mean push alone do to the model?",
         "It makes the model sharper", ["It makes the model more random", "It leaves the model unchanged"],
         r"The mean push $\pi_T - \pi_1$ raises the tokens that the sampler favors (T1, T2). For $T < 1$ these are the likely ones. "
         "The push is 0 only at T = 1, so the model does not stay unchanged."),
        (2, "The success rate is 0.5. Right answers have 300 tokens, and wrong ones 400. What is Cov(R, L)?",
         "-25 tokens", ["+25 tokens", "-50 tokens", "-100 tokens"],
         r"$\operatorname{Cov}(R, L) = s(1-s)(\ell_r - \ell_w) = 0.5 \cdot 0.5 \cdot (300 - 400) = -25$. "
         "The answer +25 swaps the two lengths. The answers -50 and -100 drop one or both factors of s(1 - s)."),
        (2, "T = 0.7, and the wrong answers are longer than the right ones. Which way does the length push move the entropy?",
         "Up: the model becomes more random", ["Down: the model becomes sharper", "Nowhere: the length push is 0"],
         r"Longer wrong answers make $\operatorname{Cov}(R, L) < 0$ (T3). This factor turns the sharpening push of section 1 around. "
         "The length push is 0 only at T = 1 or with equal lengths."),
        (3, "Each sampled token gets the weight $\\pi_{1}$ / $\\pi_{T}$, without a cap. What is the mean push now?",
         "0 for every token", ["The same push as without the weight", "The push with the opposite sign"],
         r"The weight turns a mean under $\pi_T$ into a mean under $\pi_1$. "
         r"Under $\pi_1$ the mean of $e_y - \pi_1$ is 0 (T2). A weight does not flip a sign: it only rescales each token."),
        (3, "A clip with h = 1.2 acts in each of 50 batches. By what factor can a token's probability grow at most?",
         "About 9,100", ["Exactly 1.2", "About 60"],
         "Each batch starts again at r = 1 with a new generator. The clip limits one batch to 1.2, and 50 batches to $1.2^{50}$. "
         "The answer 1.2 assumes that one clip holds for the whole run. The answer 60 adds where the factors multiply."),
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
def test_token_push_matches_the_mean_of_finite_differences():
    # Exact mean over the vocabulary of a central difference of log softmax(z)[y]. No randomness in the check itself.
    rng, d = np.random.default_rng(0), 1e-6
    for _ in range(200):
        V = int(rng.integers(2, 7))
        z, T = rng.normal(0.0, 2.0, V), float(rng.uniform(0.3, 2.0))
        p_t, mean = softmax(z, T), np.zeros(V)
        for y in range(V):
            mean += p_t[y] * np.array([(math.log(softmax(z + d * e)[y]) - math.log(softmax(z - d * e)[y])) / (2 * d) for e in np.eye(V)])
        assert np.max(np.abs(mean - token_push(z, T))) < 1e-7


@app.function
def test_group_push_matches_a_seeded_simulation():
    # Rewards depend on the length only; tokens are drawn from pi_T, independent of the reward.
    # 40,000 groups. Tolerance 5 standard errors: false-failure probability about 6e-7 per entry, 1e-5 in total.
    rng = np.random.default_rng(1)
    z, G, N = np.array([2.0, 1.0, 0.0, -1.0]), 8, 40_000
    lengths, chance, right = np.array([100, 300, 768]), np.array([0.4, 0.45, 0.15]), np.array([0.7, 0.6, 0.0])
    cov = float((chance * right * lengths).sum() - (chance * right).sum() * (chance * lengths).sum())  # exact, by enumeration
    for T in (0.5, 0.7, 1.3):
        L = rng.choice(lengths, size=(N, G), p=chance)
        R = (rng.random((N, G)) < right[np.searchsorted(lengths, L)]).astype(float)
        A = R - R.mean(axis=1, keepdims=True)
        counts = rng.multinomial(L.ravel(), softmax(z, T)).reshape(N, G, len(z))
        g = (A[..., None] * (counts - L[..., None] * softmax(z))).sum(axis=1)
        se = g.std(axis=0, ddof=1) / math.sqrt(N)
        assert np.all(np.abs(g.mean(axis=0) - group_push(z, T, G, cov)) < 5 * se + 1e-9), T


@app.function
def test_the_group_covariance_by_enumeration_of_all_outcomes():
    # All 2^G right/wrong patterns of a group, with their exact probabilities: E[sum_i A_i L_i] = (G - 1) Cov(R, L).
    for G in (2, 3, 5, 6):
        for s, l_r, l_w in [(0.6, 310, 420), (0.2, 100, 700), (0.9, 500, 50)]:
            total = 0.0
            for pattern in range(2**G):
                R = np.array([(pattern >> i) & 1 for i in range(G)], dtype=float)
                prob = s ** R.sum() * (1 - s) ** (G - R.sum())
                L = np.where(R > 0, l_r, l_w)
                total += prob * float(((R - R.mean()) * L).sum())
            assert abs(total - (G - 1) * reward_length_cov(s, l_r, l_w)) < 1e-9 * max(1.0, abs(total))


@app.function
def test_the_expected_update_of_the_toy_matches_a_seeded_simulation():
    # Sample whole answers of the toy: K decisive tokens decide the reward, and the length follows the reward.
    # 60,000 groups for each case. Tolerance 5 standard errors: false-failure probability about 6e-7 per entry.
    rng = np.random.default_rng(2)
    t, G, N = toy(), 6, 60_000
    for T, s0, l_w in [(0.7, 0.6, 420), (1.0, 0.5, 600), (1.3, 0.7, 150)]:
        z = start_logits(s0, T, t["decisive"], t["others"])
        V, K, p_t, p_1 = len(z), t["decisive"], softmax(z, T), softmax(z)
        first = rng.choice(V, size=(N, G, K), p=p_t)
        R = (first == 0).all(axis=2).astype(float)
        L = np.where(R > 0, t["len_right"], l_w)
        counts = np.stack([(first == k).sum(axis=2) for k in range(V)], axis=2)
        counts = counts + rng.multinomial((L - K).ravel(), p_t).reshape(N, G, V)
        A = R - R.mean(axis=1, keepdims=True)
        g = (A[..., None] * (counts - L[..., None] * p_1)).sum(axis=1)
        learn, length, s = expected_update(z, T, G, K, t["len_right"], l_w)
        assert abs(s - s0) < 1e-12
        se = g.std(axis=0, ddof=1) / math.sqrt(N)
        assert np.all(np.abs(g.mean(axis=0) - (learn + length)) < 5 * se + 1e-9), T


@app.function
def test_entropy_slope_matches_finite_differences_and_has_the_sign_of_t_minus_1():
    # The slope against a central difference of the entropy; then the sign on 20,000 seeded random cases (deterministic).
    rng = np.random.default_rng(3)
    for _ in range(100):
        z, d = rng.normal(0, 2, 5), rng.normal(0, 1, 5)
        fd = (entropy(softmax(z + 1e-6 * d)) - entropy(softmax(z - 1e-6 * d))) / 2e-6
        assert abs(fd - entropy_slope(z, d)) < 1e-6
    for _ in range(20_000):
        z, T = rng.normal(0.0, rng.uniform(0.1, 6.0), int(rng.integers(2, 9))), float(rng.uniform(0.05, 3.0))
        slope = entropy_slope(z, token_push(z, T))
        assert slope <= 1e-12 if T < 1 else slope >= -1e-12
    # Near T = 1 the slope is (T - 1) sum_k p_k^2 (z_k - zbar)^2 to first order.
    z = np.array([1.5, 0.2, -0.4, -2.0])
    first = float((softmax(z) ** 2 * (z - softmax(z) @ z) ** 2).sum())
    for T in (0.999, 1.001):
        assert abs(entropy_slope(z, token_push(z, T)) / (T - 1.0) - first) < 2e-3 * first


@app.function
def test_a_loss_at_temperature_t_has_no_mean_push_and_keeps_the_greedy_token():
    # Mean of a central difference of log softmax(z / T)[y] over y ~ pi_T.
    rng, d = np.random.default_rng(4), 1e-6
    for _ in range(100):
        V = int(rng.integers(2, 7))
        z, T = rng.normal(0.0, 2.0, V), float(rng.uniform(0.3, 2.0))
        p_t, mean = softmax(z, T), np.zeros(V)
        for y in range(V):
            mean += p_t[y] * np.array([(math.log(softmax(z + d * e, T)[y]) - math.log(softmax(z - d * e, T)[y])) / (2 * d) for e in np.eye(V)])
        assert np.max(np.abs(mean)) < 1e-7
        assert int(np.argmax(p_t)) == int(np.argmax(z))


@app.function
def test_importance_weights_by_simulation_and_by_enumeration():
    # (1) The capped weight: 400,000 seeded draws, 5 standard errors (false-failure probability about 3e-6 in total).
    # (2) E[(prod_t w_t)^2] over all V^L answers, exactly, against (1 + chi^2)^L.
    rng = np.random.default_rng(5)
    z = np.array(toy_logits())
    p_1 = softmax(z)
    for T, cap in [(0.7, 2.0), (0.5, 1.5), (0.5, 1e9), (1.3, 1.2)]:
        p_t = softmax(z, T)
        y = rng.choice(len(z), size=400_000, p=p_t)
        w = np.minimum(p_1[y] / p_t[y], cap)
        g = w[:, None] * (np.eye(len(z))[y] - p_1)
        se = g.std(axis=0, ddof=1) / math.sqrt(len(y))
        assert np.all(np.abs(g.mean(axis=0) - importance_push(z, T, cap)) < 5 * se + 1e-12)
    assert np.max(np.abs(importance_push(z, 0.5, 1e9))) < 1e-12
    for T in (0.5, 0.7, 1.4):
        w = softmax(z) / softmax(z, T)
        for L in (1, 2, 3, 4):
            grids = np.meshgrid(*[np.arange(len(z))] * L, indexing="ij")
            prob = np.prod([softmax(z, T)[g] for g in grids], axis=0)
            weight = np.prod([w[g] for g in grids], axis=0)
            assert abs((prob * weight).sum() - 1.0) < 1e-12
            assert abs((prob * weight**2).sum() - 1.0 - answer_weight_variance(z, T, L)) < 1e-10


@app.function
def test_the_toy_loop_drifts_only_when_the_temperature_is_not_1():
    # At T = 1 the length part of the update is exactly 0 for any lengths, and the loop learns.
    # At T = 0.7 with long wrong answers the success rate falls by more than half, and the entropy grows.
    t = toy()
    z = start_logits(0.6, 1.0, t["decisive"], t["others"])
    for len_wrong in (50, 310, 768):
        assert np.max(np.abs(expected_update(z, 1.0, 8, t["decisive"], t["len_right"], len_wrong)[1])) == 0.0
    warm = feedback_loop(1.0, 8, 0.6, 600)
    assert warm[-1]["success"] > warm[0]["success"] and warm[-1]["entropy"] < warm[0]["entropy"]
    cold = feedback_loop(0.7, 8, 0.6, 600)
    assert cold[-1]["success"] < 0.5 * cold[0]["success"] and cold[-1]["entropy"] > cold[0]["entropy"]


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Every check is exact arithmetic or a deterministic helper, so none fails by chance.
    # Footing: T = 0.5 gives 0.88; T ignored gives 0.73; T multiplied gives 0.62.
    assert [round(float(softmax([2.0, 1.0], t)[0]), 2) for t in (0.5, 1.0, 2.0)] == [0.88, 0.73, 0.62]
    # Footing: the slope of log pi(y) for the logits is e_y - pi; a central difference agrees. 1/p = 2.0 is the other slope.
    z, d = np.log([0.5, 0.3, 0.2]), 1e-6
    slope = (math.log(softmax(z + [d, 0, 0])[0]) - math.log(softmax(z - [d, 0, 0])[0])) / (2 * d)
    assert abs(slope - 0.5) < 1e-8 and abs((np.eye(3)[0] - softmax(z))[0] - 0.5) < 1e-12 and abs(1.0 / 0.5 - 2.0) < 1e-12
    # Footing: rewards 1, 0, 0, 1 give a wrong answer the advantage -0.5.
    rewards = np.array([1.0, 0.0, 0.0, 1.0])
    assert abs((rewards - rewards.mean())[1] + 0.5) < 1e-12
    # Section 1: the ratio of two equal log pi_1 is 1, and 1 / 0.7 rounds to 1.429; the mean push at T = 0.7 sharpens.
    logits = toy_logits()
    assert all(math.exp(math.log(p) - math.log(p)) == 1.0 for p in softmax(logits)) and round(1.0 / 0.7, 3) == 1.429
    assert entropy_slope(logits, token_push(logits, 0.7)) < 0.0
    # Section 2: Cov(R, L) = 0.5 * 0.5 * (300 - 400) = -25; the length push at T = 0.7 with longer wrong answers adds entropy.
    assert abs(reward_length_cov(0.5, 300, 400) + 25.0) < 1e-12 and abs(0.5 * (300 - 400) + 50.0) < 1e-12
    assert entropy_slope(logits, group_push(logits, 0.7, 8, reward_length_cov(0.6, 310, 420))) > 0.0
    # Section 3: the uncapped weight leaves no mean push; a clip of 1.2 over 50 batches allows 1.2^50, about 9,100.
    assert np.max(np.abs(importance_push(logits, 0.7, 1e9))) < 1e-12
    h, n = clip_example()["high"], clip_example()["batches"]
    assert round(h**n, -2) == 9100.0 and abs(h * n - 60.0) < 1e-9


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
    # Logits are the policy parameters (state), the temperature is a weight, rewards and lengths are data or model.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}

    def grouped_bars(rows, before, kinds, colors, label, domain, width):
        """One group of bars for each token, one bar for each kind. Dashed gray ticks: the values before the drag."""
        return ObservablePlot(
            """
            Plot.plot({
                width, height, marginTop: 30, marginBottom: 36, marginLeft: 52,
                color: { legend: true, domain: kinds, range: colors },
                fx: { label: null, padding: 0.15 }, x: { domain: kinds, axis: null }, y: { domain, grid: true, label },
                marks: [
                    Plot.barY(rows, { fx: "token", x: "kind", y: "v", fill: "kind" }),
                    Plot.tickY(before, { fx: "token", x: "kind", y: "v", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 2 }),
                    Plot.ruleY([0], { stroke: "#222222" }),
                ],
            })
            """,
            variables={"rows": rows, "before": before, "kinds": kinds, "colors": colors, "label": label, "domain": domain},
            width=width, height=300,
        )

    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, grouped_bars, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Sampling temperature: a push that comes from the length of the answers

    GRPO samples answers at a temperature, scores them, and trains on them.
    The default sampling temperature of the cookbook is 0.7. With it, our small model got worse, and its text became random.
    At temperature 1 the same run improved. A push in every sampled token explains this, and the length of the answers sets its sign.

    | Where this idea lives in the repository | File |
    |---|---|
    | The lesson on post-training: SFT, DPO, GRPO and distillation | [`reinforcement_learning/post_training/README.md`](../../reinforcement_learning/post_training/README.md) |
    | The loss, with the log-probabilities of the model at temperature 1 | [`reinforcement_learning/post_training/losses.py`](../../reinforcement_learning/post_training/losses.py) |
    | The generator: it samples at $T$ and records log-probabilities at temperature 1 | [`reinforcement_learning/post_training/local_session.py`](../../reinforcement_learning/post_training/local_session.py) |
    | Why this lesson samples GRPO at temperature 1 | [`reinforcement_learning/post_training/recipes.py`](../../reinforcement_learning/post_training/recipes.py) |
    | The four runs of this page (stage `temperature`) | [`slurms/post_training.sh`](../../slurms/post_training.sh) |
    | The group advantage | [`interactive_math/post_training/04_grpo_group_advantage.py`](04_grpo_group_advantage.py) |
    | The ratio and the six losses | [`interactive_math/post_training/05_policy_loss_variants.py`](05_policy_loss_variants.py) |
    | Importance weights of a whole sequence | [`interactive_math/post_training/07_multi_turn_stale_policies.py`](07_multi_turn_stale_policies.py) |

    | Term | Meaning |
    |---|---|
    | token | A short piece of text, the unit that the model reads and writes |
    | logit $z_k$ | The raw score that the model gives token $k$ before the softmax |
    | completion, answer | One sampled sequence of tokens. $L$ is its length in tokens |
    | generator | The copy of the model that samples the completions |
    | trainer | The copy of the model that gets the gradients |
    | log-probability | $\log \pi(y)$, the logarithm of the probability that the policy $\pi$ gives token $y$ |
    | temperature $T$ | The generator divides the logits by $T$ before the softmax |
    | entropy $H$ | $-\sum_k p_k \log p_k$: how random a distribution is, in nats |

    Sources: the Together documentation pages [GRPO recipes](https://docs.together.ai/docs/post-training/grpo-recipes)
    and [monitoring](https://docs.together.ai/docs/post-training/monitoring), and our own runs.
    The defaults (groups of 8, temperature 0.7) are in the cookbook file
    [`grpo/config.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/grpo/config.py).
    The derivations below give each formula, and the tests of this notebook check them.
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
    ## 1. One token: the sampler and the loss use two policies

    Our run at $T = 0.7$ got worse, but its ratio stayed near 1. Where does the temperature enter the update?
    Start with a single token. The generator draws it from the softmax of the logits at temperature $T$ (T1):

    $$\pi_T(k) = \frac{e^{z_k/T}}{\sum_j e^{z_j/T}}.$$

    For $T < 1$ the likely tokens become even more likely. For $T = 1$ this is the model itself, $\pi_1$.
    The loss sees only $\log \pi_1(y)$ of the drawn token. Its gradient for the logits follows from T1 (first derivation):

    $$\frac{\partial \log \pi_1(y)}{\partial z} = e_y - \pi_1.$$

    Here $e_y$ is 1 at token $y$ and 0 elsewhere. One token is noise, but a batch holds many.
    So the mean over the drawn tokens decides the drift. The mean of $e_y$ is $\pi_T$ (T2):

    $$\bar c = \mathbb{E}_{y \sim \pi_T}\big[e_y - \pi_1\big] = \pi_T - \pi_1.$$

    This mean push is 0 only for $T = 1$. It does not depend on the reward, and every sampled token carries it.
    The advantage of the token multiplies it. Drag the logits and the temperature.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    _z = toy_logits()
    _logit = {"min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": STATE}
    token_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"z &= (\note{n1}{\tangle{z1}},\ \note{n2}{\tangle{z2}},\ \note{n3}{\tangle{z3}},\ \note{n4}{\tangle{z4}}) \\[8pt]"
                r"\bar c &= \operatorname{softmax}(z / \note{nT}{\tangle{T}}) - \operatorname{softmax}(z)"
                r"\end{aligned}"
            ),
            parameters={
                **{f"z{_i + 1}": {"value": _z[_i], **_logit} for _i in range(4)},
                "T": {"value": 0.7, "min_value": 0.3, "max_value": 2.0, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "n1": "logit $z_1$",
                "n2": "logit $z_2$",
                "n3": "logit $z_3$",
                "n4": "logit $z_4$",
                "nT": "$T$: sampling temperature",
            },
            theme="light",
        )
    )
    return (token_widget,)


@app.cell(hide_code=True)
def _(grouped_bars, mo, token_widget):
    _logits = lambda _w: [float(_w[f"z{_i}"]) for _i in (1, 2, 3, 4)]  # noqa: E731
    _v, _v0 = token_widget.values, token_widget.committed_values
    _kinds = ["model π₁", "sampler π_T", "mean push π_T − π₁"]

    def _rows(_w):
        _z, _T = _logits(_w), float(_w["T"])
        _parts = [softmax(_z), softmax(_z, _T), token_push(_z, _T)]
        return [{"token": f"token {_k + 1}", "kind": _kind, "v": float(_part[_k])}
                for _kind, _part in zip(_kinds, _parts) for _k in range(4)]

    token_plot = grouped_bars(_rows(_v), _rows(_v0), _kinds, ["#246bce", "#a23b78", "#444444"], "probability, or push on the logit", [-0.5, 1], 740)
    mo.vstack(
        [
            token_widget,
            token_plot,
            mo.md(
                r"""
                For each token: the model $\pi_1$ (blue), the sampler $\pi_T$ (magenta) and their difference, the mean push (dark gray).
                A gray bar above 0 means that the sampled tokens raise this logit on average.
                While you drag, the dashed gray ticks keep the values from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, token_widget):
    _v = token_widget.values
    _z, _T = [float(_v[f"z{_i}"]) for _i in (1, 2, 3, 4)], float(_v["T"])
    _p1, _pT, _c = softmax(_z), softmax(_z, _T), token_push(_z, _T)
    _fmt = lambda _a: "(" + ", ".join(f"{_x:+.3f}" for _x in _a) + ")"
    _slope, _lp, _h_t = entropy_slope(_z, _c), mean_logprob(_z, _T), entropy(_pT)
    _kl = -_lp - _h_t
    _runs, _logs = measured_runs(), measured_logs()
    _cold, _warm = _runs["t0.7_p0.0"]["logprob"], _runs["t1.0_p0.0"]["logprob"]
    if abs(_T - 1.0) < 1e-9:
        _dir = "With $T = 1$ the sampler is the model. The push is 0 for every token, whatever the logits are."
    elif max(_z) - min(_z) < 1e-9:
        _dir = "All logits are equal, so every temperature gives the same uniform distribution. The push is 0."
    elif _T < 1:
        _dir = (rf"The push raises the likely tokens and lowers the rare ones. Along it, the entropy of the model changes at the rate "
                rf"${_slope:+.4f}$ nats per unit step: the model becomes sharper.")
    else:
        _dir = (rf"For $T > 1$ the push raises the rare tokens. Along it, the entropy changes at the rate "
                rf"${_slope:+.4f}$ nats per unit step: the model becomes more random.")
    mo.md(rf"""
    **Analogy.** A shop counts its sales to decide what to stock. A clerk shows the best seller first to every customer.
    The count of the best seller then rises, although no customer likes it more.

    **Do.** Predict first, then drag to check:

    1. Set $T = 1.00$. What happens to the gray bars?
    2. Drag $T$ down to 0.30. Which tokens get a positive mean push?
    3. Set all four logits to the same value. Does $T$ still matter?

    **Observe.** Now $\pi_1 = {_fmt(_p1)}$ and $\pi_T = {_fmt(_pT)}$. The mean push is $\bar c = {_fmt(_c)}$.
    Its entries sum to 0, because both distributions sum to 1. {_dir}

    The ratio of notebook 05 compares the trainer with the generator: $r = \pi_\theta(y) / \pi_{{old}}(y)$.
    At the first update both have the same weights. Our generator records $\log \pi_1$, as vLLM does by default, so $r = 1.000$.
    The temperature only chooses which tokens appear. The ratio never sees it, so `fb/loss/ratio/mean` stays at 1 and the clip share stays at 0.
    In our runs at $T = 0.7$, the ratio stayed within {_logs["ratio"]:.4f} of 1 at every step.
    The clip share stayed below {100 * _logs["clip"]:.1f} %. The log looked healthy.

    The metric that shows the problem is `mean_logprob`: the mean log-probability that the generator gives its own samples.
    Its expected value is $\sum_k \pi_T(k) \log \pi_1(k) = -H(\pi_T) - \mathrm{{KL}}(\pi_T \,\|\, \pi_1)$.
    Here it is $-{_h_t:.3f} - {_kl:.3f} = {_lp:.3f}$.
    The [monitoring page](https://docs.together.ai/docs/post-training/monitoring) says: a value that grows more negative over training can mean a temperature issue.
    In our runs it started at ${_cold[0][1]:.2f}$ at $T = 0.7$ and at ${_warm[0][1]:.2f}$ at $T = 1$.
    A low temperature makes the start look more confident, so watch the trend, not the first value.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_token = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_token])
    return (check_token,)


@app.cell(hide_code=True)
def _(check_token, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_token.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _t = toy()
    mo.md(rf"""
    ## 2. One group: the length of the answers sets the size and the sign

    Section 1 found a push in every sampled token. But GRPO does not train on bare tokens.
    It multiplies the push of every token of answer $i$ by the advantage $A_i = R_i - \bar R$ of notebook 04.
    Does the push survive this weighting, and which way does it point?
    Why split the gradient? One part depends on the drawn token, and the other part does not.
    Split each token gradient in two parts: $e_y - \pi_1 = (e_y - \pi_T) + (\pi_T - \pi_1)$.
    The first part has the mean 0 under the sampler. It carries what the reward teaches.
    The second part does not depend on the sampled token. Let every position have the same logits $z$. Then a group gives

    $$\sum_{{i=1}}^{{G}} A_i \sum_{{t=1}}^{{L_i}} (e_{{y_{{it}}}} - \pi_1) = \underbrace{{\sum_i A_i \sum_t (e_{{y_{{it}}}} - \pi_T)}}_{{\text{{what the reward teaches}}}} + \underbrace{{\Big(\sum_i A_i L_i\Big)(\pi_T - \pi_1)}}_{{\text{{length push}}}}.$$

    The answers of a group are independent (T4). So the mean of the last factor is $(G - 1)\operatorname{{Cov}}(R, L)$ (T3, second derivation). For a reward of 1 (right) or 0 (wrong) with the success rate $s$:

    $$\operatorname{{Cov}}(R, L) = s\,(1 - s)\,(\ell_r - \ell_w),$$

    where $\ell_r$ and $\ell_w$ are the mean lengths of the right and of the wrong answers.
    If the wrong answers are longer, $\operatorname{{Cov}}(R, L) < 0$. For $T < 1$ the length push then points against the sharpening.
    The entropy grows, the answers become more random, and random answers fail more often. This is a loop.

    A small model shows the loop. An answer is right if its first $K = {_t["decisive"]}$ tokens are token 1, the right token.
    Every position uses the same four logits. A right answer has $\ell_r = {_t["len_right"]}$ tokens, a wrong one $\ell_w$ tokens.
    At the start, the logit of token 1 makes the sampler right with the rate $s$.
    Each step adds the expected update of one group, divided by its tokens (the token mean of notebook 05).
    The loop uses no samples, so its curves have no noise.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    _t = toy()
    group_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\operatorname{Cov}(R, L) &= \note{ns}{\tangle{s}} \cdot (1 - \tangle{s}) \cdot (" + str(_t["len_right"])
                + r" - \note{nw}{\tangle{lw}}) \\[8pt]"
                r"\bar c_{group} &= (G - 1) \operatorname{Cov}(R, L)\, (\pi_T - \pi_1) \\[8pt]"
                r"G &= \note{nG}{\tangle{G}}, \qquad T = \note{nT}{\tangle{T}}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 0.6, "min_value": 0.05, "max_value": 0.95, "step": 0.05, "digits": 2, "color": DATA},
                "lw": {"value": 420, "min_value": 50, "max_value": 768, "step": 10, "digits": 0, "color": MODEL},
                "G": {"value": 8, "min_value": 2, "max_value": 32, "step": 1, "digits": 0, "color": MODEL},
                "T": {"value": 0.7, "min_value": 0.3, "max_value": 1.5, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "ns": "$s$: success rate at the start",
                "nw": r"$\ell_w$: length of wrong answers",
                "nG": "$G$: answers per group",
                "nT": "$T$: sampling temperature",
            },
            theme="light",
        )
    )
    return (group_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, group_widget, grouped_bars, mo):
    _t = toy()
    _v, _v0 = group_widget.values, group_widget.committed_values
    _args = lambda _w: (float(_w["T"]), int(_w["G"]), float(_w["s"]), float(_w["lw"]))  # noqa: E731
    _parts = ["what the reward teaches", "length push"]

    def _bars(_w):
        _T, _G, _s, _lw = _args(_w)
        _z = start_logits(_s, _T, _t["decisive"], _t["others"])
        _learn, _length, _ = expected_update(_z, _T, _G, _t["decisive"], _t["len_right"], _lw)
        return [{"token": "right" if _k == 0 else f"token {_k + 1}", "kind": _p, "v": float(_a[_k])}
                for _p, _a in zip(_parts, (_learn, _length)) for _k in range(4)]

    _rows, _old = _bars(_v), _bars(_v0)
    _lim = max(1.0, *(abs(_r["v"]) for _r in _rows + _old)) * 1.1
    bar_plot = grouped_bars(_rows, _old, _parts, ["#147a68", "#b45b1b"], "push of one group at the start", [-_lim, _lim], 320)
    _T, _G, _s, _lw = _args(_v)
    _names, _curves = [f"T = {_T:.2f}", "T = 1"], []
    for _name, _temp in zip(_names, (_T, 1.0)):
        _curves += [{**_r, "who": _name} for _r in feedback_loop(_temp, _G, _s, _lw)]
    _before = feedback_loop(*_args(_v0))
    _spec = """
        Plot.plot({
            width, height, marginTop: 30, marginBottom: 36, marginLeft: 48, __Y__,
            color: { legend: true, domain: names, range: ["#a23b78", "#444444"] },
            x: { domain: [0, steps], label: "step of the toy" },
            marks: [
                Plot.line(before, { x: "step", y: __KEY__, stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curves, { x: "step", y: __KEY__, stroke: "who", strokeWidth: 2.5 }),
            ],
        })
    """
    _data = {"curves": _curves, "before": _before, "names": _names, "steps": _t["steps"]}
    _low = min(-1.4, *(1.05 * _r["logprob"] for _r in _curves + _before))
    success_plot = ObservablePlot(
        _spec.replace("__Y__", 'y: { domain: [0, 1], grid: true, label: "success rate s" }').replace("__KEY__", '"success"'),
        variables=_data, width=200, height=300,
    )
    logprob_plot = ObservablePlot(
        _spec.replace("__Y__", f'y: {{ domain: [{_low:.3f}, 0], grid: true, label: "mean_logprob" }}').replace("__KEY__", '"logprob"'),
        variables=_data, width=200, height=300,
    )
    mo.vstack(
        [
            group_widget,
            mo.hstack([bar_plot, success_plot, logprob_plot], justify="start", align="end", gap=0.5),
            mo.md(
                rf"""
                Left: the two parts of the push of one group at the start of the toy, for each token.
                Middle and right: the toy loop over {_t["steps"]} steps, at your $T$ (magenta) and at $T = 1$ (dark gray).
                While you drag, the dashed gray lines and ticks keep the values from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(group_widget, mo):
    _t, _v = toy(), group_widget.values
    _T, _G, _s, _lw = float(_v["T"]), int(_v["G"]), float(_v["s"]), float(_v["lw"])
    _cov, _z = reward_length_cov(_s, _t["len_right"], _lw), start_logits(_s, _T, _t["decisive"], _t["others"])
    _learn, _length, _ = expected_update(_z, _T, _G, _t["decisive"], _t["len_right"], _lw)
    _slope, _loop = entropy_slope(_z, _length), feedback_loop(_T, _G, _s, _lw)
    _end, _ref_end = _loop[-1], feedback_loop(1.0, _G, _s, _lw)[-1]
    if abs(_T - 1.0) < 1e-9:
        _sign = "With $T = 1$ the length push is 0 for any lengths. Only what the reward teaches remains."
    elif abs(_cov) < 1e-9:
        _sign = "With equal lengths the covariance is 0, and so is the length push."
    else:
        _way = "sharper" if _slope < 0 else "more random"
        _sign = (rf"The length push changes the entropy of the model at the rate ${_slope:+.3f}$ nats per unit step: the model becomes {_way}. "
                 rf"On token 1 it is ${_length[0]:+.2f}$, against ${_learn[0]:+.2f}$ from the reward.")
    _meas = measured_logs()["cov"]
    _table = "\n    ".join(f"| {_a[0]} to {_a[1]} | {_a[2]:.1f} | {_a[3]:.2f} | {_a[5]:.0f} | {_b[2]:.1f} | {_b[3]:.2f} | {_b[5]:.0f} |"
                           for _a, _b in zip(_meas[0.7], _meas[1.0]))
    mo.md(rf"""
    **Analogy.** A teacher marks long essays more often as wrong. A student who rambles gets more red marks.
    The red marks make the student nervous, and a nervous student rambles even more.

    **Do.** Predict first, then drag to check:

    1. Set $T = 1.00$. Which bars on the left vanish?
    2. Set $T = 0.70$ and drag $\ell_w$ from 420 down to 200. When does the sign of the length push turn?
    3. Drag $G$ from 8 to 32. How does the length push grow, and what happens to the loop?

    **Observe.** Now $\operatorname{{Cov}}(R, L) = {_s:.2f} \cdot {1 - _s:.2f} \cdot ({_t["len_right"]} - {_lw:.0f}) = {_cov:.1f}$ tokens,
    and the length push of one group is ${_G - 1} \cdot ({_cov:.1f})$ times $\pi_T - \pi_1$. {_sign}

    In the toy loop at $T = {_T:.2f}$, the success rate goes from {_s:.2f} to {_end["success"]:.2f} in {_t["steps"]} steps.
    At $T = 1$ it goes to {_ref_end["success"]:.2f}. The entropy of the model goes from {_loop[0]["entropy"]:.2f} to {_end["entropy"]:.2f} nats.
    `mean_logprob` goes from {_loop[0]["logprob"]:.2f} to {_end["logprob"]:.2f}.
    The toy keeps the lengths fixed. In our runs at $T = 0.7$ the right answers became shorter and the wrong ones longer.
    By the formula, both make the covariance more negative.

    The training logs of our runs show the loop. Each row is a window of 10 steps, over the groups that trained.

    | Steps | $T = 0.7$: Cov$(R, L)$ | $s$ | $\ell_w$ | $T = 1$: Cov$(R, L)$ | $s$ | $\ell_w$ |
    |---|---|---|---|---|---|---|
    {_table}

    At $T = 0.7$ the covariance grew more negative with each window, and the success rate fell. At $T = 1$ both stayed.
    We proved the formula above only for the toy, with the same logits at every position.
    In a real answer each position has its own logits, and the formula does not apply term by term.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_group = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_group])
    return (check_group,)


@app.cell(hide_code=True)
def _(check_group, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_group.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Three cures and their price

    Sections 1 and 2 trace the drift to one mismatch: the sampler uses $\pi_T$, and the loss uses $\pi_1$.
    So a cure must remove the mismatch on one side. Three cures do, and each one has a price:

    | Cure | Mean push of a sampled token | Price |
    |---|---|---|
    | Sample at $T = 1$ | 0 | More varied answers from the first step on |
    | Compute the loss with $\log \pi_T(y)$, the logits divided by $T$ | 0 | The trained policy is $\pi_T$. The generator must record $\log \pi_T$ as well |
    | Multiply the gradient of each token by $w = \pi_1(y) / \pi_T(y)$ | 0, but a cap on $w$ leaves a rest | Variance. The answers still come from $\pi_T$ |

    The second cure changes what the model learns. The gradient $\partial \log \pi_T(y) / \partial z = (e_y - \pi_T)/T$ has the mean 0 under $\pi_T$.
    So the loss trains the logits for the policy $\pi_T = \operatorname{softmax}(z/T)$.
    Greedy evaluation picks the largest logit, so it gives the same answer for every $T$.
    Sampling at $T$ after the training reproduces the trained policy. Sampling at $T = 1$ gives a more random policy than the trained one, if $T < 1$.

    The third cure keeps the loss at temperature 1. The weight $w$ makes a token drawn from $\pi_T$ count as if $\pi_1$ had drawn it (T2).
    The weight only repairs the push of the drawn tokens. The groups and their advantages still describe the sampler.
    An exact repair of a whole answer needs the product of its token weights. Its variance grows with the length $L$ (T4).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    cure_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"w &= \min\!\big(\pi_1 / \pi_T,\ \note{nC}{\tangle{C}}\big), \qquad T = \note{nT}{\tangle{T}} \\[8pt]"
                r"\operatorname{Var}\Big[\prod_{t=1}^{L} \frac{\pi_1}{\pi_T}\Big] &= (1 + \chi^2)^{L} - 1, \qquad L = \note{nL}{\tangle{L}}"
                r"\end{aligned}"
            ),
            parameters={
                "T": {"value": 0.7, "min_value": 0.3, "max_value": 1.5, "step": 0.05, "digits": 2, "color": WEIGHT},
                "C": {"value": 2.0, "min_value": 1.0, "max_value": 10.0, "step": 0.1, "digits": 1, "color": MODEL},
                "L": {"value": 300, "min_value": 1, "max_value": 768, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={
                "nT": "$T$: sampling temperature",
                "nC": "$C$: cap of the weight",
                "nL": "$L$: tokens of one answer",
            },
            theme="light",
        )
    )
    return (cure_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, cure_widget, grouped_bars, mo):
    _z = toy_logits()
    _v, _v0 = cure_widget.values, cure_widget.committed_values
    _ways = ["loss at T = 1, no weight", "weight w, capped at C", "loss at temperature T"]

    def _rows(_w):
        _T, _C = float(_w["T"]), float(_w["C"])
        _pushes = [token_push(_z, _T), importance_push(_z, _T, _C), np.zeros(4)]
        return [{"token": f"token {_k + 1}", "kind": _n, "v": float(_p[_k])} for _n, _p in zip(_ways, _pushes) for _k in range(4)]

    _now, _old = _rows(_v), _rows(_v0)
    _lim = max(0.05, *(abs(_r["v"]) for _r in _now + _old)) * 1.15
    cure_plot = grouped_bars(_now, _old, _ways, ["#b45b1b", "#a23b78", "#246bce"], "mean push on the logit", [-_lim, _lim], 420)
    _lengths = np.unique(np.round(np.logspace(0, math.log10(768), 60)))

    _share = lambda _T, _L: max(1.0 / (1.0 + answer_weight_variance(_z, _T, _L)), 1e-12)  # noqa: E731
    _T, _T0, _L = float(_v["T"]), float(_v0["T"]), int(_v["L"])
    ess_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginBottom: 36, marginLeft: 52,
            x: { type: "log", domain: [1, 768], label: "tokens of one answer L" },
            y: { type: "log", domain: [1e-12, 1.5], grid: true, label: "share of answers that count",
                 ticks: [1, 1e-3, 1e-6, 1e-9, 1e-12], tickFormat: (d) => (d === 1 ? "1" : d.toExponential(0)) },
            marks: [
                Plot.line(before, { x: "L", y: "e", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "L", y: "e", stroke: "#b45b1b", strokeWidth: 2.5 }),
                Plot.dot([point], { x: "L", y: "e", fill: "#b45b1b", stroke: "white", strokeWidth: 2, r: 6 }),
            ],
        })
        """,
        variables={"rows": [{"L": float(_a), "e": _share(_T, _a)} for _a in _lengths],
                   "before": [{"L": float(_a), "e": _share(_T0, _a)} for _a in _lengths], "point": {"L": _L, "e": _share(_T, _L)}},
        width=310, height=300,
    )
    mo.vstack(
        [
            cure_widget,
            mo.hstack([cure_plot, ess_plot], justify="start", align="end", gap=0.5),
            mo.md(
                r"""
                Left: the mean push of a sampled token for the start logits of section 1. Orange: no cure.
                Magenta: the capped weight. Blue: the loss at temperature $T$, always 0.
                Right: the share of answers that still count if each answer carries the product of its weights.
                This share is $1/(1 + \chi^2)^L$, from Kish's effective sample size (notebook 07). The plot stops at $10^{-12}$.
                While you drag, the dashed gray lines and ticks keep the values from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(cure_widget, mo):
    _z, _v = toy_logits(), cure_widget.values
    _T, _C, _L = float(_v["T"]), float(_v["C"]), int(_v["L"])
    _plain = token_push(_z, _T)
    _n_plain, _n_cap = float(np.abs(_plain).sum()), float(np.abs(importance_push(_z, _T, _C)).sum())
    _chi, _var = chi_square(_z, _T), answer_weight_variance(_z, _T, _L)
    _w_max = float((softmax(_z) / softmax(_z, _T)).max())
    _h, _n = clip_example()["high"], clip_example()["batches"]
    if abs(_T - 1.0) < 1e-9:
        _rest = "With $T = 1$ every weight is 1, so nothing needs a repair."
    elif _n_plain < 1e-12:
        _rest = "The logits give the same distribution at every temperature, so no token needs a repair."
    elif _n_cap < 1e-9 * _n_plain:
        _rest = rf"The largest weight is {_w_max:.2f}, below the cap, so the weight removes the whole push."
    else:
        _rest = (rf"The largest weight is {_w_max:.2f}, above the cap $C = {_C:.1f}$. "
                 rf"The capped weight leaves {100 * _n_cap / _n_plain:.1f} % of the push (sum of the absolute entries).")
    _share = 1.0 / (1.0 + _var)
    if _share < 1e-12:
        _count = r"below one answer in $10^{12}$ still counts."
    else:
        _exp = math.floor(math.log10(_share))
        _count = rf"a share of ${_share / 10**_exp:.1f} \cdot 10^{{{_exp}}}$ of the answers still counts." if _exp < -2 else \
            rf"a share of {_share:.3f} of the answers still counts."
    mo.md(rf"""
    **Analogy.** A survey asks only the people at the front of a queue. A weight for each answer can repair the mean.
    But if a few weights are huge, the survey rests on a few people.

    **Do.** Predict first, then drag to check:

    1. Drag the cap $C$ from 2.0 up to 10.0. When does the magenta bar vanish?
    2. Set $T = 0.50$, then $L = 1$, then $L = 300$. How many answers still count?
    3. Set $T = 1.30$. Which token now needs a weight above 1?

    **Observe.** Without a cure the mean push is $({", ".join(f"{_a:+.3f}" for _a in _plain)})$. {_rest}
    Per token, $\chi^2 = {_chi:.4f}$. A real vocabulary has many rare tokens with a large $\pi_1/\pi_T$, so its $\chi^2$ can be much larger.
    For answers of {_L} tokens: {_count}

    A clip on the ratio does not cure the drift. Notebook 05 shows: at $r = 1$ all six losses give the same push $A$.
    Here the ratio starts at 1 in every batch, so every loss passes the full mean push on.
    The clip acts only when one batch trains several updates. It then limits one token to a factor of about $h$ per batch.
    The next batch has a new generator and starts again at $r = 1$. The drift keeps its sign from batch to batch.
    With $h = {_h}$ the limit over {_n} batches is ${_h}^{{{_n}}} \approx {_h**_n:.0f}$. The clip slows the drift, but it does not stop it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cures = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_cures])
    return (check_cures,)


@app.cell(hide_code=True)
def _(check_cures, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_cures.value)})
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _runs, _logs = measured_runs(), measured_logs()

    _label = lambda _r: f"T = {_r['temperature']:.1f}, {'with' if _r['penalty'] else 'no'} length penalty"  # noqa: E731
    _names, _lines, _acc = [_label(_r) for _r in _runs.values()], [], []
    for _r in _runs.values():
        _lines += [{"step": _s, "v": _m, "lo": _lo, "hi": _hi, "arm": _label(_r)} for _s, _m, _lo, _hi in _r["logprob"]]
        _acc += [{"step": _s, "v": _m, "lo": _lo, "hi": _hi, "arm": _label(_r)} for _s, _m, _lo, _hi in _r["val_accuracy"]]
    _style = {"names": _names, "colors": ["#b45b1b", "#b45b1b", "#147a68", "#147a68"], "dash": ["none", "6,4", "none", "6,4"]}
    _spec = """
        Plot.plot({
            width, height, marginTop: 30, marginBottom: 38, marginLeft: 52,
            color: { legend: LEGEND, domain: names, range: colors },
            x: { domain: [0, 50], label: "training step" }, __Y__,
            marks: [
                Plot.areaY(rows, { x: "step", y1: "lo", y2: "hi", fill: "arm", z: "arm", fillOpacity: 0.15 }),
                ...names.map((n, i) => Plot.line(rows.filter((d) => d.arm === n), { x: "step", y: "v", stroke: colors[i], strokeWidth: 2.5, strokeDasharray: dash[i] })),
                ...names.map((n, i) => Plot.dot(rows.filter((d) => d.arm === n), { x: "step", y: "v", fill: colors[i], r: 2.5 })),
            ],
        })
    """
    logprob_runs = ObservablePlot(
        _spec.replace("LEGEND", "true").replace("__Y__", 'y: { domain: [-5, 0], grid: true, label: "mean_logprob" }'),
        variables={"rows": _lines, **_style}, width=370, height=300,
    )
    accuracy_runs = ObservablePlot(
        _spec.replace("LEGEND", "false").replace("__Y__", 'y: { domain: [0.45, 0.9], grid: true, label: "greedy validation accuracy" }'),
        variables={"rows": _acc, **_style}, width=370, height=300,
    )
    _rows = "\n".join(f"| {_label(_r)} | {_r['test_accuracy'][0]:.3f} | {_r['test_accuracy'][1]:.3f} |" for _r in _runs.values())
    _cold, _warm = _runs["t0.7_p0.0"], _runs["t1.0_p0.0"]
    _peak = max(_cold["val_accuracy"], key=lambda _r: _r[1])
    _pen, _no_pen = _logs["cov_first_window_penalty"][0.7], _logs["cov"][0.7][0][2]
    mo.vstack(
        [
            mo.md(r"""
            ### The four measured runs

            GRPO on GSM8K with Qwen3.5-2B: 50 steps, groups of 8 answers, learning rate $2 \cdot 10^{-5}$, two seeds for each arm.
            The loss uses the log-probabilities at temperature 1. The length penalty is the overlong penalty of notebook 04, factor 1.
            Source of the numbers: `reinforcement_learning/post_training/results/summary.json`, key `temperature`.
            """),
            mo.hstack([logprob_runs, accuracy_runs], justify="start", align="end", gap=0.5),
            mo.md(
                "Lines: the mean of the two seeds. Bands: the smallest and the largest seed. Orange: $T = 0.7$. Green: $T = 1$. "
                "Dashed: with the length penalty. Left: `mean_logprob` every 5 steps. "
                "Right: the greedy accuracy on 400 validation questions every 10 steps.\n\n"
                "| Arm | Test accuracy, seed 0 | Seed 1 |\n|---|---|---|\n" + _rows + "\n\n"
                "The test set holds 1318 of the 1319 GSM8K test questions, answered greedily. Two seeds give only a rough spread."
            ),
            mo.md(rf"""
            At $T = 0.7$, `mean_logprob` fell from ${_cold["logprob"][0][1]:.2f}$ to ${_cold["logprob"][-1][1]:.2f}$.
            The greedy accuracy rose to {_peak[1]:.3f} at step {_peak[0]}, then fell to {_cold["val_accuracy"][-1][1]:.3f}.
            At $T = 1$ it rose to {_warm["val_accuracy"][-1][1]:.3f}, and `mean_logprob` stayed near ${_warm["logprob"][-1][1]:.2f}$.
            The length penalty did not help at $T = 0.7$. It makes long answers score worse, so the covariance becomes more negative.
            In steps 1 to 10 it was ${_pen:.1f}$ with the penalty, against ${_no_pen:.1f}$ without.

            These runs show what happens with a loss that uses log-probabilities at temperature 1.
            The loss code of the paid service is not public. It may treat the temperature in another way, and we did not test it.

            Others describe the same trap. By default, [vLLM](https://docs.vllm.ai/en/v0.11.1/usage/v1_guide/) returns log-probabilities from the raw output, before the temperature.
            The [GRPO trainer of TRL](https://github.com/huggingface/trl/blob/004364b442310a72c015c1ed447838b98155737b/trl/trainer/grpo_trainer.py) computes its log-probabilities at the sampling temperature: the second cure.
            It warns when a vLLM server does not report the log-probabilities after the temperature.
            A [preprint](https://arxiv.org/abs/2609.36953) samples at $T = 0.8$ and keeps the learner at temperature 1.
            It uses the third cure with a cap of 2.
            It reports that the same cooled sampler without the correction collapses after about a hundred steps.
            Its sampler is also stale, so more than one effect acts there. It reports an entropy that collapses in those runs.
            By section 2, that direction needs $\operatorname{{Cov}}(R, L) > 0$. We cannot check this for their runs.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _t = toy()
    mo.accordion(
        {
            "Derivation: the mean push of one token": mo.md(r"""
            Why differentiate $\log \pi_1$? The loss uses it, so its slope sets the push on each logit.
            Write $\log \pi_1(y) = z_y - \log \sum_j e^{z_j}$. The derivative for $z_k$ is $\mathbf 1[k = y] - \pi_1(k)$.
            So $\partial \log \pi_1(y)/\partial z = e_y - \pi_1$.

            Why a mean under $\pi_T$? The generator, not the model, chooses the tokens.
            The generator draws $y$ with the probability $\pi_T(y)$. The mean of $e_y$ is then $\sum_y \pi_T(y)\, e_y = \pi_T$.
            So the mean push is $\pi_T - \pi_1$. For $T = 1$ it is 0: this is the well-known fact $\mathbb{E}_\pi[\nabla \log \pi] = 0$.

            Why does the usual alarm stay silent? The ratio $r = \exp(\log \pi_\theta(y) - \log \pi_{old}(y))$ uses two numbers at temperature 1.
            At the first update both come from the same weights, so $r = 1$ for every token. The temperature enters neither number.

            Why watch `mean_logprob`? It is a logged number that mixes both policies. It has the mean $\sum_k \pi_T(k) \log \pi_1(k)$.
            Add and subtract $\sum_k \pi_T(k) \log \pi_T(k)$: the result is $-H(\pi_T) - \mathrm{KL}(\pi_T \,\|\, \pi_1)$.

            `test_token_push_matches_the_mean_of_finite_differences` builds the mean from numerical slopes of $\log \pi_1(y)$.
            """),
            "Derivation: the push of one group": mo.md(r"""
            Why split? The second part does not depend on the drawn token, so it adds up over a whole answer.
            Split $e_y - \pi_1 = (e_y - \pi_T) + (\pi_T - \pi_1)$. With the same logits at every position, the second part is a constant vector.
            Its sum over answer $i$ is $L_i (\pi_T - \pi_1)$. So the second sum of the group is $(\sum_i A_i L_i)(\pi_T - \pi_1)$, exactly.

            Why does a covariance appear? The answers of a group are independent and have the same distribution.
            So $\mathbb{E}[R_i L_j] = \mathbb{E}[R]\,\mathbb{E}[L]$ for $i \ne j$ (T4). With $\bar R = \frac1G \sum_j R_j$:

            $$\mathbb{E}\Big[\sum_i (R_i - \bar R) L_i\Big] = G\,\mathbb{E}[RL] - \tfrac1G\big(G\,\mathbb{E}[RL] + G(G-1)\,\mathbb{E}[R]\,\mathbb{E}[L]\big) = (G-1)\operatorname{Cov}(R, L).$$

            The last step is the covariance (T3). For $R \in \{0, 1\}$: $\mathbb{E}[RL] = s\,\ell_r$ and $\mathbb{E}[L] = s\,\ell_r + (1-s)\,\ell_w$, so $\operatorname{Cov}(R, L) = s(1-s)(\ell_r - \ell_w)$.

            The first sum: $e_y - \pi_T = T\,\partial \log \pi_T(y)/\partial z$. The sum over an answer is $T$ times the score of the whole answer under the sampler.
            Its mean is 0, also when the length depends on the tokens. Put this sum in place of $L_i$ above.
            The same steps then give $(G-1)\,T\,\nabla_z \mathbb{E}_{\pi_T}[R]$.
            Notebook 04 derives this factor $G - 1$, as $(1 - 1/G)$ for the mean over the group.

            If the tokens do not change the reward, the first sum has the mean 0. Then the formula of section 2 is the whole mean push.
            `test_group_push_matches_a_seeded_simulation` samples 40,000 groups. `test_the_group_covariance_by_enumeration_of_all_outcomes`
            sums over all $2^G$ outcomes of a group.
            """),
            "Derivation: the toy loop": mo.md(rf"""
            Why a toy? It shows the loop alone: fixed lengths, one rule for the reward, and no sampling noise.
            In the toy, an answer is right if its first $K = {_t["decisive"]}$ tokens are token 1. With $a = \pi_T(1)$, the success rate is $s = a^K$.
            The gradient of $\pi_T(1)$ for the logits is $\frac1T\, a\,(e_1 - \pi_T)$. So $T \nabla_z s = K s\,(e_1 - \pi_T)$, and the mean update of a group is

            $$\mathbb{{E}}[g] = (G - 1)\big[K s\,(e_1 - \pi_T) + s(1-s)(\ell_r - \ell_w)(\pi_T - \pi_1)\big].$$

            The loop adds ${_t["rate"]}\,\mathbb{{E}}[g] / (G\,\mathbb{{E}}[L])$ to the logits in each step. It is the mean update, so it has no sampling noise.
            The real update also has noise, and Adam rescales it. The toy shows the direction, not the speed.
            `test_the_expected_update_of_the_toy_matches_a_seeded_simulation` samples whole answers of the toy.
            `test_the_toy_loop_drifts_only_when_the_temperature_is_not_1` checks that the length part is 0 at $T = 1$, and that the loop drifts at $T = 0.7$.
            """),
            "Derivation: the push makes the model sharper or more random": mo.md(r"""
            Why the entropy? Sharper or more random is a statement about the entropy, so take its slope along the push.
            The entropy $H = -\sum_k p_k \log p_k$ with $p = \operatorname{softmax}(z)$ has the gradient $-p \odot (z - \bar z)$, where $\bar z = \sum_k p_k z_k$.
            A move of the logits along $d$ changes $H$ at the rate $-\sum_k p_k (z_k - \bar z)\, d_k$.

            Near $T = 1$: $\pi_T - \pi_1 \approx (1 - T)\, p \odot (z - \bar z)$. So the rate along the mean push is $-(1-T)\sum_k p_k^2 (z_k - \bar z)^2$.
            For $T < 1$ it is negative: the push sharpens the model. With the factor $(G-1)\operatorname{Cov}(R,L) < 0$ the sign turns, and the entropy grows.
            For $T$ far from 1 we have no proof. A seeded search over 20,000 random logit vectors found no exception to the sign rule.
            `test_entropy_slope_matches_finite_differences_and_has_the_sign_of_t_minus_1` runs this search.
            """),
            "Derivation: the three cures": mo.md(r"""
            Why does each cure work? Each one makes the policy of the loss match the policy of the sampler, on average.
            Loss at temperature $T$: $\partial \log \pi_T(y)/\partial z = (e_y - \pi_T)/T$. Its mean under $\pi_T$ is 0.
            The largest entry of $z/T$ is the largest entry of $z$, so greedy decoding does not change.
            `test_a_loss_at_temperature_t_has_no_mean_push_and_keeps_the_greedy_token` checks both with numerical slopes.

            Weight on each token: the weight turns a mean under $\pi_T$ into a mean under $\pi_1$. T2 does the rest.
            $\sum_y \pi_T(y)\,\frac{\pi_1(y)}{\pi_T(y)}\,(e_y - \pi_1) = \sum_y \pi_1(y)(e_y - \pi_1) = 0$.
            With a cap, the tokens with $\pi_1/\pi_T > C$ keep a part of their push.

            Why does the variance grow with $L$? The tokens are independent, so the mean of the squared product is a product (T4).
            A whole answer of $L$ independent tokens has the weight $W = \prod_t w_t$ with $\mathbb{E}[W] = 1$ and
            $\mathbb{E}[W^2] = (\sum_k \pi_1(k)^2/\pi_T(k))^L = (1 + \chi^2)^L$.
            Kish's effective sample size of $n$ answers then goes to $n / (1 + \chi^2)^L$.
            `test_importance_weights_by_simulation_and_by_enumeration` checks the cap by simulation and the variance over all $V^L$ answers.

            Why does the clip not stop the drift? In batch $n$ the generator has the weights that the trainer had after batch $n-1$. So $r$ starts at 1.
            Within the batch the clip stops a token with $A > 0$ once $r > h$ (notebook 05). Over $N$ batches the probability can grow by up to $h^N$.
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

            **Teach back.** A colleague trains with GRPO at $T = 0.6$ and a loss at temperature 1. In her task, long answers score better.
            Her ratio stays at 1, and her clip share stays at 0. What happens to the entropy? Which metric shows it? Name two cures.
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(r"""
                    Long answers score better, so $\operatorname{Cov}(R, L) > 0$. With $T < 1$ the push then points along the sharpening.
                    The entropy falls, and the model collapses onto its favorite tokens.
                    `mean_logprob` rises towards 0, because $H(\pi_T)$ and $\mathrm{KL}(\pi_T \| \pi_1)$ both shrink.
                    The answers of a group become alike, so more groups carry no signal (notebook 04).

                    The ratio and the clip cannot show it: both compare two numbers at temperature 1 from the same weights.
                    Cure 1: sample at $T = 1$. Cure 2: compute the log-probabilities at $T$, in the trainer and in the generator.
                    Cure 3: weight each token by $\pi_1/\pi_T$. The generator must then report its log-probabilities after the temperature.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the sign was wrong, reread the observe text of section 2 and drag $\ell_w$ below $\ell_r$.
            If the ratio still seems to see the temperature, reread section 1. For the clip, read [`05_policy_loss_variants.py`](05_policy_loss_variants.py).
            For importance weights of whole sequences, read [`07_multi_turn_stale_policies.py`](07_multi_turn_stale_policies.py).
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
