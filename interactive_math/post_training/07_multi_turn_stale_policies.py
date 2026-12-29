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
def toy_settings():
    """Fixed numbers of the three toys: they are not draggable, and the text reads them from here.

    group and batch are episodes_per_task and batch_size of the async example on the docs page multi-turn-recipes.
    low and high are the documented default clip band of the grpo loss (docs page cookbook). paper_low and paper_high
    are the GSPO clip ranges below and above 1 in section 5.1 of arXiv 2507.18071.
    """
    return {"group": 8, "batch": 4, "low": 0.8, "high": 1.2, "paper_low": 3e-4, "paper_high": 4e-4,
            "spread": 0.5, "steps": 120, "window": 480.0, "workers": 16}


@app.function
def percent_text(share):
    """A share as percent text with two digits. Tiny shares give "less than 0.01", not a power of ten."""
    return "less than 0.01" if 0.0 < share < 1e-4 else f"{100.0 * share:.2g}" if share < 0.0995 else f"{100.0 * share:.0f}"


@app.function
def tex_number(x):
    """x with three digits for a formula: 1.72, or 2.35 \\times 10^{10} for a large number."""
    mantissa, exponent = f"{x:.2e}".split("e")
    return f"{x:.3g}" if -3 <= int(exponent) < 4 or x == 0.0 else rf"{mantissa} \times 10^{{{int(exponent)}}}"


@app.function
def episode_mask(prompt, action, tool, turns):
    """Loss weight of each token of one episode: 0 for the prompt and the tool results, 1 for the actions.
    The stream ends with the last action: flatten_episode of the cookbook cuts everything after it."""
    return [0] * prompt + ([1] * action + [0] * tool) * (turns - 1) + [1] * action


@app.function
def active_fraction(mask):
    """Trained slots over all slots. N tokens give N - 1 slots: slot i predicts token i + 1, so the weights are mask[1:]."""
    return sum(mask[1:]) / (len(mask) - 1)


@app.function
def split_tokens(prompt, action, tool, turns):
    """Tokens of `turns` separate sequences: the full history before action k, plus action k. Stripped text lowers it."""
    return turns * (prompt + action) + (action + tool) * turns * (turns - 1) // 2


@app.function
def call_table(q, turns, size, seed=6, max_turns=10):
    """Seeded outcomes of the toy agent: entry (i, k) is True if call k of episode i is right (probability q)."""
    return np.random.default_rng(seed).random((size, max_turns))[:, :turns] < q


@app.function
def credit_numbers(q, turns):
    """The first call of an episode that earns 1 only if all `turns` calls are right, each with probability q.
    The baseline is the mean reward of a large group, q^turns. gap: mean reward after a right first call minus the
    mean reward after a wrong one. wrong_sign: probability that a right first call ends in a failed episode.
    """
    gap = q ** (turns - 1)
    return {"baseline": q * gap, "gap": gap, "wrong_sign": 1.0 - gap, "good": gap * (1.0 - q), "bad": -q * gap}


@app.function
def drift_sigma(age, step_drift):
    """Spread of log r_t after `age` optimizer steps, if each step adds an independent change of spread step_drift."""
    return step_drift * math.sqrt(age)


@app.function
def gspo_log_ratio_moments(T, sigma):
    """Mean and variance of log s = (1/T) sum_t log r_t for independent log r_t ~ N(-sigma^2/2, sigma^2)."""
    return -0.5 * sigma**2, sigma**2 / T


@app.function
def product_log_moments(T, sigma):
    """Mean and variance of sum_t log r_t, the log of the product of T token ratios. T = 1 gives one token ratio."""
    return -0.5 * T * sigma**2, T * sigma**2


@app.function
def lognormal_moments(mean, var):
    """Mean and variance of exp(X) for X ~ N(mean, var): exp(mean + var/2) and (exp(var) - 1) exp(2 mean + var)."""
    return math.exp(mean + 0.5 * var), math.expm1(var) * math.exp(2.0 * mean + var)


@app.function
def effective_share(log_var):
    """Limit of Kish's n_eff / n for weights whose log is normal with variance log_var: E[w]^2 / E[w^2] = exp(-log_var)."""
    return math.exp(-log_var)


@app.function
def mixed_share(ages, T, step_drift):
    """effective_share of the whole product for a batch with mixed ages: 1 / mean of E[w^2] = exp(T age step_drift^2)."""
    return float(1.0 / np.mean(np.exp(T * step_drift**2 * np.asarray(ages, dtype=float))))


@app.function
def kish_share(log_w):
    """(sum w)^2 / (n sum w^2) of a batch of log weights. Subtract the largest log first, so nothing overflows."""
    w = np.exp(log_w - np.max(log_w))
    return float(w.sum() ** 2 / (w.size * np.sum(w * w)))


@app.function
def band_shares(mean, var, low, high):
    """P(w < low) and P(w > high) for log w ~ N(mean, var). The floor of the scale covers var = 0."""
    scale = max(math.sqrt(2.0 * var), 1e-12)
    return 0.5 * math.erfc((mean - math.log(low)) / scale), 0.5 * math.erfc((math.log(high) - mean) / scale)


@app.function
def sample_log_ratios(T, sigma, n, seed=4):
    """n sequences of T seeded token log ratios, shape (n, T). A new sigma rescales the same normal draws."""
    return -0.5 * sigma**2 + sigma * np.random.default_rng(seed).standard_normal((n, T))


@app.function
def rollout_durations(mean, count, seed=0, spread=0.5):
    """Seeded rollout times, uniform between (1 - spread) mean and (1 + spread) mean."""
    return mean * (1.0 - spread + 2.0 * spread * np.random.default_rng(seed).random(count))


@app.function
def lockstep_step(train, rollout, batch, spread=0.5):
    """Mean lockstep step: the slowest of `batch` rollouts (the largest of B uniform numbers: B / (B + 1)), then the training."""
    return rollout * (1.0 - spread + 2.0 * spread * batch / (batch + 1.0)) + train


@app.function
def step_bound(train, rollout, in_flight, batch):
    """Lower limit of the mean async step time: the trainer needs `train`, the workers need batch rollout / in_flight."""
    return np.maximum(train, batch * rollout / np.asarray(in_flight, dtype=float))


@app.function
def run_queue(train, durations, in_flight, cap, batch, steps):
    """Discrete-event simulation of the async loop: workers, a bounded queue and one trainer.

    The rules of async_loop.py in the cookbook: each of `in_flight` workers samples one group, puts it in a queue with
    `in_flight` places and starts the next one. A full queue blocks the worker. A group remembers the weight version at
    the START of its rollout. Each step takes groups in order until `batch` of them have an age <= cap, and drops the
    older ones. Training takes `train`, then the version goes up by 1. Every group has a signal here.
    Returns the groups in queue order, the queue length at each step start, the clock of each step, and the ages left.
    """
    clock, version, started, times = 0.0, 0, 0, np.asarray(durations, dtype=float).tolist()
    rolling, queue, blocked, out = [], [], [], []       # rolling: (end, number, worker, begin, version), one per worker
    depth, begin_train, end_train, wait = [], [], [], []

    def begin(worker, now):
        nonlocal started
        rolling.append((now + times[started % len(times)], started, worker, now, version))
        started += 1

    def enter(group, now):
        group["put"] = now
        queue.append(group)
        begin(group["worker"], now)

    def finish():
        first = min(rolling)
        rolling.remove(first)
        group = {"end": first[0], "worker": first[2], "begin": first[3], "born": first[4]}
        if len(queue) < in_flight:
            enter(group, group["end"])
        else:
            blocked.append(group)
        return group["end"]

    for worker in range(in_flight):
        begin(worker, 0.0)
    for _ in range(steps):
        depth.append(len(queue))
        ready, kept = clock, 0
        while kept < batch:
            if not queue:
                clock = finish()
            group = queue.pop(0)
            if blocked:
                enter(blocked.pop(0), clock)
            group["age"] = version - group["born"]
            group["kept"] = group["age"] <= cap
            kept += group["kept"]
            out.append(group)
        wait.append(clock - ready)
        begin_train.append(clock)
        clock += train
        while rolling and min(rolling)[0] <= clock:
            finish()
        version += 1
        end_train.append(clock)
    rest = [version - r[4] for r in rolling] + [version - g["born"] for g in queue + blocked]
    return {"groups": out, "depth": depth + [len(queue)], "begin": begin_train, "end": end_train, "wait": wait, "rest": rest}


@app.function
def queue_summary(run):
    """Means of one simulated run. depth is the queue length at each new weight version; leave: groups taken per step."""
    steps, ages = len(run["end"]), np.array([g["age"] for g in run["groups"]])
    kept = np.array([g["kept"] for g in run["groups"]])
    return {"step": run["end"][-1] / steps, "wait": float(np.mean(run["wait"])), "depth": float(np.mean(run["depth"][1:])),
            "age": float(ages.mean()), "kept_ages": ages[kept], "kept_age": float(ages[kept].mean()), "leave": ages.size / steps,
            "dropped": float(1.0 - kept.mean()), "dropped_per_step": float((~kept).sum() / steps)}


@app.function
def sweep(train, rollout, cap):
    """run_queue for 1 to 16 groups in flight, with the same seeded rollout times."""
    s = toy_settings()
    durations = rollout_durations(rollout, 6000, spread=s["spread"])
    return [run_queue(train, durations, w, cap, s["batch"], s["steps"]) for w in range(1, s["workers"] + 1)]


@app.function
def teach_back_case():
    """The log of the teach-back question, and the same run with fewer groups in flight."""
    case = {"train": 60.0, "rollout": 10.0, "cap": 1, "batch": toy_settings()["batch"], "many": 8, "few": 2}
    runs = sweep(case["train"], case["rollout"], case["cap"])
    return {**case, "many_log": queue_summary(runs[case["many"] - 1]), "few_log": queue_summary(runs[case["few"] - 1])}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Which tokens of a multi-turn episode have loss weight 1, and which advantage do they carry?",
         "Only the action tokens. Each carries the advantage of the whole episode. The prompt and the tool results have weight 0."),
        ("An episode needs K right calls, each right with probability q. How often does a right first call get a negative advantage?",
         "With probability 1 - $q^{K-1}$, for a large group. The mean advantage of the right call is still positive."),
        ("Why is the mean of the token ratio $r_{t}$ equal to 1 at every age of the policy?",
         "Under the sampling policy, E[$r_{t}$] = sum of $\\pi_{\\mathrm{old}}$ * $\\pi_{\\mathrm{new}}$ / $\\pi_{\\mathrm{old}}$ = 1. So the mean hides the age. The spread shows it."),
        ("What is the variance of the product of T token ratios, and how many samples are left?",
         "With log $r_{t}$ ~ N(-$\\sigma^{2}$/2, $\\sigma^{2}$): $e^{T \\sigma ^2}$ - 1. Of n sequences, about n $e^{-T \\sigma ^2}$ still count."),
        ("What does the GSPO ratio of a long sequence measure?",
         "s = exp(mean log ratio) goes to exp(-KL per token). It is below 1 on average, so it is no unbiased importance weight."),
        ("Which two limits set the step time of async training?",
         "The training time, and batch size x rollout time / groups in flight. The larger one wins."),
        ("How old are the groups that leave the queue, on average?",
         "(groups in flight + queue depth) / groups that leave per step. Each optimizer step makes all waiting groups one step older."),
        ("When must an async run drop stale groups, even with fast rollouts?",
         "When groups in flight + queue depth > cap x batch size. The trained groups cannot carry all of the age away."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Independent events: probabilities multiply",
         "The probability that independent events all happen is the product of their probabilities."),
        ("T2", "Next-token probabilities add up to 1",
         "Under one policy, the probabilities of all possible next tokens add up to 1."),
        ("T3", "Independent variances add",
         "The variance of a sum of independent random variables is the sum of their variances."),
        ("T4", "One set of pairs, one count",
         "Counting the same set of pairs group by group or version by version gives the same total."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Shared reward blurs each call", ["T1"]),
        ("M", "Mean ratio hides the age", ["T2"]),
        ("V", "Product variance grows with T", ["T3", "M"]),
        ("A", "Age count forces the drops", ["T4"]),
        ("G", "Train fast on fresh samples", ["C", "V", "A"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A group of 4 episodes earns the rewards 1, 0, 0 and 1. What advantage does a failed episode get?",
         "-0.5", ["0.0", "-1.0"],
         "The advantage is the reward minus the group mean: 0 - 0.5 = -0.5. "
         "The answer -1.0 forgets the baseline. The answer 0.0 treats a failure as no signal. "
         "If this was new, read [GRPO](04_grpo_group_advantage.py), section 1."),
        ("footing", "Ten independent numbers each have the variance 0.01. What is the variance of their sum?",
         "0.1", ["0.01", "1.0"],
         "Variances of independent terms add: 10 times 0.01 = 0.1 (T3). "
         "The answer 1.0 is the variance of 10 times one number, a sum of ten equal copies. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "Importance weights have the mean 1 and the mean square 4. About which share of n samples still counts?",
         "25 %", ["100 %", "50 %"],
         r"The effective share is $\mathbb{E}[w]^2 / \mathbb{E}[w^2] = 1/4$. "
         "A mean of 1 removes the bias. It does not make every sample count fully. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 3."),
        (1, "Each call is right with probability 0.8, and an episode needs 4 right calls. "
         "How often does a right first call end in a failed episode?",
         "49 %", ["59 %", "20 %", "0 %"],
         r"After a right first call, the other 3 calls must be right (T1): $1 - 0.8^3 = 0.49$. "
         "The answer 59 % counts the first call again. The answer 20 % looks only at one later call."),
        (1, "Take q = 0.8 and K = 4. Over many groups, which sign has the mean advantage of a right first call?",
         "Positive", ["Negative", "Zero"],
         r"$\mathbb{E}[A \mid \text{right}] = q^{K-1}(1 - q) = 0.512 \cdot 0.2 = +0.10$. "
         "Single episodes give it a negative advantage in 49 % of the cases, but the mean stays positive."),
        (2, "A policy is 4 optimizer steps old. What is the mean of its token ratio over the sampled tokens?",
         "Exactly 1 at every age", ["Below 1, falling with the age", "Above 1, rising with the age"],
         r"$\mathbb{E}_{old}[r_t] = \sum_x \pi_\theta(x) = 1$ (T2). The age never enters the sum. "
         "That is why the mean of the ratio hides the age, and its spread shows it."),
        (2, "Each log ratio has the variance 0.005, and a sequence has 200 action tokens. "
         "Which share of n sequences counts with the product as weight?",
         "37 %", ["100 %", "99.5 %"],
         r"The log of the product has the variance $200 \cdot 0.005 = 1$ (T3), so the share is $e^{-1} = 0.37$. "
         "The answer 99.5 % uses one token ratio, $e^{-0.005}$. The answer 100 % trusts the mean of 1."),
        (3, "A run has 8 groups in flight, a batch of 4 and the cap m = 1. Can fast rollouts avoid all drops?",
         "No, drops are certain", ["Yes, with fast rollouts", "Yes, with a slow trainer"],
         "The ages add up to at least W = 8 per step (T4). Trained groups carry at most m B = 4 away. "
         "So dropped groups must carry the rest, at any speed of the rollouts."),
        (3, "Training takes 20 s, a rollout 60 s, the batch is 4 and 8 groups are in flight. "
         "What is the lower limit of the step time?",
         "30 s", ["20 s", "60 s", "240 s"],
         "The limit is max(20, 4 x 60 / 8) = 30 s: the workers share the 4 rollouts of a step. "
         "The answer 20 s forgets the workers. The answer 240 s runs the rollouts one after another."),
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
def test_episode_mask_matches_growing_prompts():
    # Independent build: render the full history as token ids before each action, as the sampler sees it. If the new
    # prompt extends the tokens so far, only its new part is context. If not, a new sequence starts (a strip of 2 tokens).
    for prompt, action, tool, turns in [(5, 3, 4, 1), (7, 3, 4, 4), (1, 5, 1, 3), (12, 4, 9, 6)]:
        for strip in (0, 2):
            ids, sequences, tokens, mask = iter(range(10**6)), [], [], []
            history = [next(ids) for _ in range(prompt)]
            for _ in range(turns):
                if history[: len(tokens)] != tokens:
                    sequences.append(mask)
                    tokens, mask = [], []
                sampled = [next(ids) for _ in range(action)]
                mask = mask + [0] * (len(history) - len(tokens)) + [1] * action
                tokens = history + sampled
                history = history + sampled[strip:] + [next(ids) for _ in range(tool)]
            sequences.append(mask)
            if strip == 0:
                assert sequences == [episode_mask(prompt, action, tool, turns)]
                assert abs(active_fraction(mask) - turns * action / (len(tokens) - 1)) < 1e-12
            else:
                missing = strip * turns * (turns - 1) // 2
                assert len(sequences) == turns and sum(map(sum, sequences)) == turns * action
                assert sum(map(len, sequences)) == split_tokens(prompt, action, tool, turns) - missing


@app.function
def test_episode_credit_matches_an_enumeration():
    # All 2^K outcomes of K calls with their probabilities. Index 1: the first call is right, index 0: it is wrong.
    # With q = sigmoid(theta), the sum over calls of (d log pi / d theta) (R - b), averaged over all outcomes, must equal a
    # finite difference of the success probability, for every constant b. So the shared advantage adds noise, no bias.
    def sigmoid(x):
        return 1.0 / (1.0 + math.exp(-x))

    for theta, turns, b in [(1.4, 1, 0.0), (1.4, 4, 0.7), (0.2, 6, 0.3), (2.9, 8, 1.0)]:
        q, h, chance, total, push = sigmoid(theta), 1e-5, np.zeros(2), np.zeros(2), 0.0
        for calls in np.ndindex(*[2] * turns):
            p = math.prod(q if c else 1.0 - q for c in calls)
            chance[calls[0]] += p
            total[calls[0]] += p * all(calls)
            push += p * sum(c - q for c in calls) * (float(all(calls)) - b)
        (wrong, right), mean, n = total / chance, total.sum(), credit_numbers(q, turns)
        expected = {"baseline": mean, "gap": right - wrong, "wrong_sign": 1.0 - right, "good": right - mean, "bad": wrong - mean}
        assert all(abs(n[key] - value) < 1e-12 for key, value in expected.items())
        assert abs(push - (sigmoid(theta + h) ** turns - sigmoid(theta - h) ** turns) / (2.0 * h)) < 1e-8


@app.function
def test_lognormal_moments_match_grid_integrals():
    z = np.linspace(-14.0, 14.0, 200_001)
    density = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    for T, sigma in [(1, 0.3), (50, 0.1), (200, 0.1), (400, 0.05)]:
        for mean, var in (product_log_moments(T, sigma), gspo_log_ratio_moments(T, sigma)):
            w = np.exp(mean + math.sqrt(var) * z)
            m1, m2 = float(np.trapezoid(density * w, z)), float(np.trapezoid(density * w * w, z))
            closed = lognormal_moments(mean, var)
            assert abs(closed[0] / m1 - 1.0) < 1e-9 and abs(closed[1] - (m2 - m1 * m1)) < 1e-9 * m2
            assert abs(effective_share(var) * m2 / (m1 * m1) - 1.0) < 1e-9
            shares = [float(np.trapezoid(density * side, z)) for side in (w < 0.8, w > 1.2)]
            assert np.allclose(shares, band_shares(mean, var, 0.8, 1.2), rtol=0.0, atol=1e-4)   # one grid cell at the edge


@app.function
def test_three_weights_match_monte_carlo():
    # 200,000 sequences of T = 20 tokens, sigma = 0.1, built token by token. Standard errors: 0.0011 for the mean of the
    # product, 0.0031 for its second moment, 5e-5 for the mean of s. Each tolerance is about 10 standard errors, so a
    # false failure has a probability far below 1e-6. The gap 1 - E[s] = 0.0047 is about 95 standard errors wide.
    T, sigma = 20, 0.1
    logs = sample_log_ratios(T, sigma, 200_000, seed=10)
    token, product, gspo = np.exp(logs[:, 0]), np.prod(np.exp(logs), axis=1), np.exp(logs.mean(axis=1))
    for w, (mean, var), tolerances in [(token, product_log_moments(1, sigma), (0.0025, 0.005)),
                                       (product, product_log_moments(T, sigma), (0.011, 0.031)),
                                       (gspo, gspo_log_ratio_moments(T, sigma), (5e-4, 1e-3))]:
        m, v = lognormal_moments(mean, var)
        assert abs(w.mean() - m) < tolerances[0] and abs(np.mean(w * w) - (v + m * m)) < tolerances[1]
        assert abs(w.var() / v - 1.0) < 0.1
    assert gspo.mean() < 1.0 - 0.004


@app.function
def test_kish_share_matches_monte_carlo():
    # T = 30, sigma = 0.1: the share is e^-0.3. Over seeds, the estimate with 100,000 sequences scatters by about 0.4 %.
    # The tolerance of 4 % is about 10 standard deviations. The second batch mixes the ages 0 to 3.
    logs = sample_log_ratios(30, 0.1, 100_000, seed=11)
    assert abs(kish_share(logs.sum(axis=1)) / effective_share(0.3) - 1.0) < 0.04
    ages = np.repeat([0, 1, 2, 3], 25_000)
    spread = 0.08 * np.sqrt(ages)[:, None]
    logs = -0.5 * spread**2 + spread * np.random.default_rng(12).standard_normal((ages.size, 30))
    assert abs(kish_share(logs.sum(axis=1)) / mixed_share(ages, 30, 0.08) - 1.0) < 0.04


@app.function
def test_ratio_facts_hold_without_the_normal_model():
    # Enumerate all 3^4 token sequences of two random policies that read the previous token. No draw from a policy:
    # the random tables cannot make a correct fact fail. E[r_t] = 1 and E[product] = 1; E[s] < 1 (Jensen).
    rng = np.random.default_rng(14)
    for _ in range(20):
        old, new = rng.dirichlet(np.ones(3), (4, 3)), rng.dirichlet(np.ones(3), (4, 3))
        sums = np.zeros(6)
        for tokens in np.ndindex(3, 3, 3, 3):
            steps = list(zip(range(4), (0, *tokens), tokens))          # position, token before it, token
            p, ratios = math.prod(old[i] for i in steps), [new[i] / old[i] for i in steps]
            sums += p * np.array([*ratios, math.prod(ratios), math.prod(ratios) ** 0.25])
        assert np.allclose(sums[:5], 1.0, atol=1e-12) and sums[5] < 1.0
    # Independent positions with equal tables: Var[product] = E[r^2]^T - 1. The normal model has E[r^2] = e^(sigma^2).
    p_old, p_new = np.array([0.5, 0.3, 0.2]), np.array([0.4, 0.35, 0.25])
    second = sum(math.prod(p_old[list(c)]) * math.prod((p_new / p_old)[list(c)]) ** 2 for c in np.ndindex(3, 3, 3, 3, 3))
    assert abs(second - float(np.sum(p_new**2 / p_old)) ** 5) < 1e-12
    # Long sequences: s goes to exp(-KL). 2,000 sequences of 5,000 tokens; the mean log ratio of one sequence has the
    # standard error 0.0029, so 0.03 is about 10 of them (false failure below 1e-15 for all sequences together).
    s = np.exp(rng.multinomial(5000, p_old, size=2000) @ np.log(p_new / p_old) / 5000)
    assert np.all(np.abs(s - math.exp(-float(np.sum(p_old * np.log(p_old / p_new))))) < 0.03)


@app.function
def test_event_simulation_matches_a_tick_by_tick_replay():
    # A second simulator without events: the clock moves by one tick, and each worker counts its ticks down. The rollout
    # times are whole ticks, so both must agree exactly: no tolerance and no false failure.
    rng = np.random.default_rng(17)
    for _ in range(25):
        workers, cap, batch = int(rng.integers(1, 9)), int(rng.integers(0, 5)), int(rng.integers(1, 5))
        train, ticks = int(rng.integers(2, 40)), [int(x) for x in rng.integers(3, 60, 5000)]
        run = run_queue(train, ticks, workers, cap, batch, 25)
        state = [[ticks[w], 0, w] for w in range(workers)]      # ticks to go, version at the start, group number
        queue, ages, begins, tick, version, busy, kept, fresh = [], [], [], 0, 0, 0, 0, workers

        def fill():                                             # finished groups enter the queue, if it has a place
            nonlocal fresh
            for w in sorted((w for w in range(workers) if state[w][0] <= 0), key=lambda i: (state[i][0], state[i][2])):
                if len(queue) < workers:
                    queue.append(state[w][1])
                    state[w], fresh = [ticks[fresh], version, fresh], fresh + 1

        while len(begins) < 25:
            fill()
            if busy == 0 and kept == batch:                     # the training has ended: new weights
                version, kept = version + 1, 0
            while busy == 0 and kept < batch and queue:
                ages.append(version - queue.pop(0))
                kept += ages[-1] <= cap
                fill()
                if kept == batch:
                    begins.append(tick)
                    busy = train
            tick, busy = tick + 1, max(busy - 1, 0)
            for worker_state in state:
                worker_state[0] -= 1
        assert begins == run["begin"] and ages == [g["age"] for g in run["groups"]]


@app.function
def test_ages_add_up_and_force_the_drops():
    # Count the pairs (group, new weight version during its life) in two ways. Whole numbers, so the match is exact:
    # the ages of all groups that left, plus the ages of those still under way = sum over steps of (in flight + queue).
    # Brute force over the slider ranges: if groups in flight > cap x batch, some group goes stale, at any speed.
    for train, rollout, cap, workers in np.ndindex(3, 3, 5, 16):
        times = rollout_durations((10, 60, 120)[rollout], 6000, seed=workers)
        run = run_queue((5, 20, 60)[train], times, workers + 1, cap, 4, 60)
        assert sum(g["age"] for g in run["groups"]) + sum(run["rest"]) == sum(workers + 1 + q for q in run["depth"][1:])
        assert workers + 1 <= cap * 4 or queue_summary(run)["dropped"] > 0.0


@app.function
def test_step_time_meets_its_limits():
    # Without drops and away from the balance point, the simulated step time lies within 4 % of the larger limit.
    # An always full queue gives the age 2 W / B. Seeded runs, so each result is fixed.
    for train, rollout, workers in [(20, 60, 4), (20, 60, 6), (5, 90, 8), (60, 10, 4), (60, 10, 8), (40, 60, 12)]:
        n = queue_summary(run_queue(train, rollout_durations(rollout, 6000), workers, 99, 4, 400))
        assert 0.99 < n["step"] / float(step_bound(train, rollout, workers, 4)) < 1.04
        assert rollout > 10 or abs(n["age"] - 2 * workers / 4) < 0.05
    # Lockstep: the slowest of B uniform rollouts. 100,000 steps have a standard error below 0.06 s; the tolerance is 0.6 s.
    for batch in (1, 4, 8):
        times = rollout_durations(60.0, 100_000 * batch, seed=16).reshape(-1, batch)
        assert abs(times.max(axis=1).mean() + 20.0 - lockstep_step(20.0, 60.0, batch)) < 0.6


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). The simulation runs are seeded, so every check is fixed and cannot fail by chance.
    # Footing: advantage -0.5 in the group 1, 0, 0, 1; variance 10 x 0.01 = 0.1; effective share 1/4 for E[w^2] = 4.
    rewards = np.array([1.0, 0.0, 0.0, 1.0])
    assert float((rewards - rewards.mean())[1]) == -0.5
    assert abs(product_log_moments(10, 0.1)[1] - 0.1) < 1e-12 and abs(effective_share(math.log(4.0)) - 0.25) < 1e-12
    # Section 1: q = 0.8, K = 4 gives 1 - 0.8^3 = 49 % against 1 - 0.8^4 = 59 %, and a positive mean advantage 0.10.
    n = credit_numbers(0.8, 4)
    assert round(100 * n["wrong_sign"]) == 49 and round(100 * (1.0 - 0.8**4)) == 59
    assert n["good"] > 0.0 and round(n["good"], 2) == 0.10
    # Section 2: the start values of the widget, k = 2 and sigma_1 = 0.05, give sigma^2 = 0.005; T = 200 gives the
    # log variance 1 and the share e^-1 = 37 %; one token alone keeps 99.5 %.
    sigma = drift_sigma(2, 0.05)
    assert abs(sigma**2 - 0.005) < 1e-12
    assert round(100 * effective_share(product_log_moments(200, sigma)[1])) == 37
    assert round(100 * effective_share(sigma**2), 1) == 99.5
    # Section 3: 8 groups in flight, batch 4, cap 1 drop groups at every speed; the step limit is max(20, 4 x 60 / 8) = 30 s.
    for train, rollout in [(60.0, 10.0), (20.0, 60.0), (5.0, 120.0)]:
        run = run_queue(train, rollout_durations(rollout, 6000), 8, 1, 4, 60)
        assert queue_summary(run)["dropped"] > 0.0
    assert float(step_bound(20.0, 60.0, 8, 4)) == 30.0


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

    # Role palette of AUTHORING.md. Context and trained groups are data, dropped groups are errors.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Multi-turn episodes, stale policies and the price of waiting

    An agent that calls tools gets its reward at the end of a whole episode, not after one reply. Long episodes make the training wait. Training that does not wait learns from the samples of an older policy.
    This notebook gives both prices as numbers.

    | Where this idea lives in the repository | File |
    |---|---|
    | The lesson on post-training of language models | [`reinforcement_learning/post_training/README.md`](../../reinforcement_learning/post_training/README.md) |
    | Token ratio and GSPO ratio in `importance_ratio` | [`reinforcement_learning/post_training/losses.py`](../../reinforcement_learning/post_training/losses.py) |
    | Importance weights and the effective sample size | [`interactive_math/foundations/06_sampling_monte_carlo.py`](../foundations/06_sampling_monte_carlo.py) |
    | The group mean as baseline, and groups without a signal | [`interactive_math/post_training/04_grpo_group_advantage.py`](04_grpo_group_advantage.py) |
    | The clip band of each policy loss | [`interactive_math/post_training/05_policy_loss_variants.py`](05_policy_loss_variants.py) |

    A *token* is one unit of text: a word or a part of a word. The model gives each possible next token a probability.
    The *log-probability* is the logarithm of this number. A *completion* is the run of tokens that the model samples after a prompt.
    Two copies of the model work together. The *generator* samples the completions.
    The *trainer* gets the gradients and sends its new weights to the generator. One update of the weights is one *optimizer step*.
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
    mo.md(rf"""
    ## 1. An episode is one token stream

    An agent acts in several turns, but it gets one reward at the end. Which tokens should learn from it, and how much?
    In each turn, the model samples an *action*: a reply that can hold tool calls.
    The environment runs the tools and returns their results as text. The episode ends after the last action, with one reward $R$.
    The trainer reads the episode as one flat stream. The prompt and the tool results are context with loss weight 0.
    The action tokens have loss weight 1. Every action token carries the advantage of the whole episode, $A = R - \bar R$.
    Here $\bar R$ is the mean reward of a *group*: {toy_settings()["group"]} episodes of the same task.

    The toy agent makes one call per turn, and each call is right with probability $q$. The episode earns $R = 1$ only if all $K$ calls are right.
    The calls are independent, so $\mathbb{{E}}[R] = q^K$ (T1). A real agent can also repair a wrong call.

    Sources: the docs page [Multi-turn GRPO](https://docs.together.ai/docs/post-training/multi-turn-environments) and `flatten_episode` in
    [`grpo/multi_turn.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/grpo/multi_turn.py).
    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, WEIGHT, mo):
    stream_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"N &= \note{np}{\tangle{P}} \;+\; \note{nk}{\tangle{K}} \cdot \note{na}{\tangle{a}}"
            r" \;+\; (\tangle{K} - 1) \cdot \note{nb}{\tangle{b}} \\[1.6em]"
            r"\mathbb{E}[R] &= \note{nq}{\tangle{q}}^{\,\tangle{K}}, \qquad A = R - \bar R"
            r"\end{aligned}"
        ),
        parameters={
            "P": {"value": 60, "min_value": 10, "max_value": 200, "step": 5, "digits": 0, "color": DATA},
            "K": {"value": 4, "min_value": 1, "max_value": 10, "step": 1, "digits": 0, "color": MODEL},
            "a": {"value": 30, "min_value": 5, "max_value": 100, "step": 5, "digits": 0, "color": STATE},
            "b": {"value": 40, "min_value": 5, "max_value": 200, "step": 5, "digits": 0, "color": DATA},
            "q": {"value": 0.8, "min_value": 0.3, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
        },
        notes={"np": "prompt tokens", "nk": "turns", "na": "tokens of one action", "nb": "tokens of one tool result",
               "nq": "chance that one call is right"},
        theme="light",
    ))
    return (stream_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, stream_widget):
    _v, _v0, _s = stream_widget.values, stream_widget.committed_values, toy_settings()
    _P, _K, _a, _b = (int(round(_v[_n])) for _n in ("P", "K", "a", "b"))
    _mask, _context = episode_mask(_P, _a, _b, _K), "context, weight 0"
    group_calls = call_table(_v["q"], _K, _s["group"])
    _rewards = group_calls.all(axis=1).astype(float)
    group_adv = _rewards - _rewards.mean()
    _names = [f"A = {_x:+.2f}  #{_i + 1}" for _i, _x in enumerate(group_adv)]
    _segments, _crosses = [], []
    for _row, _adv, _calls in zip(_names, group_adv, group_calls):
        _kind = "no signal" if np.all(group_adv == 0.0) else ("action, A > 0" if _adv > 0 else "action, A < 0")
        _segments.append({"row": _row, "x1": 0, "x2": _P, "kind": _context})
        for _k in range(_K):
            _x = _P + _k * (_a + _b)
            _segments.append({"row": _row, "x1": _x, "x2": _x + _a, "kind": _kind})
            if _k < _K - 1:
                _segments.append({"row": _row, "x1": _x + _a, "x2": _x + _a + _b, "kind": _context})
            if not _calls[_k]:
                _crosses.append({"row": _row, "x": _x + _a / 2})
    stream_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 106, marginBottom: 42, style: { fontSize: "12px" },
            color: { legend: true, domain: ["context, weight 0", "action, A > 0", "action, A < 0", "no signal"],
                     range: ["#b9dcd5", "#246bce", "#b45b1b", "#999999"] },
            x: { labelOffset: 38, label: "token of the stream", domain: [0, Math.max(total, before)] },
            y: { label: null, domain: rows },
            marks: [
                Plot.barX(segments, { x1: "x1", x2: "x2", y: "row", fill: "kind", insetTop: 2, insetBottom: 2 }),
                Plot.text(crosses, { x: "x", y: "row", text: () => "×", fill: "white", fontSize: 16, fontWeight: "bold" }),
                Plot.ruleX([before], { stroke: "#888888", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"segments": _segments, "crosses": _crosses, "rows": _names, "total": len(_mask),
                   "before": len(episode_mask(*(int(round(_v0[_n])) for _n in ("P", "a", "b", "K"))))},
        width=500, height=300,
    )
    _curve = lambda _q: [{"K": _k, "p": credit_numbers(_q, _k)["wrong_sign"], "now": _k == _K} for _k in range(1, 11)]
    credit_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 42, style: { fontSize: "12px" },
            x: { labelOffset: 38, label: "turns K", domain: [1, 10], ticks: 10 },
            y: { label: "right first call, but A < 0", domain: [0, 1], grid: true },
            marks: [
                Plot.line(before, { x: "K", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "K", y: "p", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(rows, { x: "K", y: "p", fill: "#b45b1b", r: d => d.now ? 6 : 2.5 }),
            ],
        })
        """,
        variables={"rows": _curve(_v["q"]), "before": _curve(_v0["q"])},
        width=290, height=300,
    )
    mo.vstack([
        stream_widget,
        mo.hstack([stream_plot, credit_plot], justify="start", align="end", gap=1),
        mo.md(rf"""
        The stream has $N = {len(_mask)}$ tokens, and the loss trains ${sum(_mask)}$ of them.
        They fill ${100 * active_fraction(_mask):.1f}$ % of the $N - 1$ prediction slots. The log shows this share as `fb/loss/aggregate/active_fraction`.
        Left: one row per episode of one seeded group. A white cross marks a wrong call.
        Right: how often a right first call gets a negative advantage, for a large group.
        While you drag, the dashed gray lines keep the stream end and the curve from before the drag.
        """),
    ], gap=0.6)
    return group_adv, group_calls


@app.cell(hide_code=True)
def _(group_adv, group_calls, mo, stream_widget):
    _v = stream_widget.values
    _P, _K, _a, _b = (int(round(_v[_n])) for _n in ("P", "K", "a", "b"))
    _n, _right, _size = credit_numbers(_v["q"], _K), group_calls.all(axis=1), len(group_adv)
    if _right.sum() in (0, _size):
        _group = (f"All {_size} episodes of this group earn the same reward, so every advantage is 0. "
                  "The group has no signal, and the cookbook skips it.")
    else:
        _group = (rf"In this group, {_right.sum()} of {_size} episodes earn the reward, so $\bar R = {_right.mean():.3f}$. "
                  rf"A failed episode gives $A = {float(group_adv.min()):+.3f}$ to all of its actions. "
                  f"Failed episodes with a right first call: {int((group_calls[:, 0] & ~_right).sum())}.")
    mo.md(rf"""
    **Analogy.** A team gets one result for a whole match. A good pass in a lost match counts as a bad pass that day.
    Over many matches, good passes still win more often.

    **Do.** Predict first, then drag to check:

    1. Raise the tool result $b$ to 200. What happens to the trained share, and what happens to the advantages?
    2. Raise $K$ to 8. How often does a right first call now get a negative advantage?
    3. Set $K = 1$. Why is the credit problem gone?

    **Observe.** {_group}
    Over many groups, a right first call ends in a failed episode with probability $1 - q^{{K-1}} = {_n["wrong_sign"]:.3f}$.
    Its mean advantage is still positive: ${_n["good"]:+.3f}$, against ${_n["bad"]:+.3f}$ for a wrong first call. The gap between the two is $q^{{K-1}} = {_n["gap"]:.3f}$. It is the signal that the first call gets, and it shrinks with each turn.
    So the credit is correct on average and noisy in each episode. Long episodes need more groups.

    Some chat templates strip the reasoning of earlier turns. Then the new prompt no longer continues the stream, and a new sequence starts.
    With a split at each turn, the trainer reads up to ${split_tokens(_P, _a, _b, _K)}$ tokens per episode instead of ${len(episode_mask(_P, _a, _b, _K))}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_credit = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_credit])
    return (check_credit,)


@app.cell(hide_code=True)
def _(check_credit, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_credit.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The ratios of a stale policy

    Long episodes make the trainer wait. A trainer that does not wait learns from samples of an older policy.
    How far off are these samples, and what does a correction cost?

    A *rollout* is the sampling of one group of episodes. The trainer can take some optimizer steps during a rollout. Then the tokens come from an old policy $\pi_{old}$, and the trainer holds a newer policy $\pi_\theta$.
    The importance ratio of one action token compares the two: $r_t = \pi_\theta(x_t \mid x_{<t}) / \pi_{old}(x_t \mid x_{<t})$.

    The model of this section: each optimizer step adds an independent normal change to $\log r_t$, with the spread $\sigma_1$.
    After $k$ steps, $\log r_t \sim \mathcal{N}(-\sigma^2/2,\ \sigma^2)$ with $\sigma^2 = k\,\sigma_1^2$: independent variances add (T3).
    The mean $-\sigma^2/2$ is no free choice. It gives $\mathbb{E}[r_t] = 1$, and every pair of policies obeys this rule (T2, second derivation).
    If all steps push the same way, $\sigma$ grows with $k$ instead of $\sqrt{k}$.

    Three weights can correct a sequence with $T$ action tokens:

    | Weight | Its logarithm | Mean | Variance | What it corrects |
    |---|---|---|---|---|
    | token ratio $r_t$ | $\mathcal{N}(-\sigma^2/2,\ \sigma^2)$ | 1 | $e^{\sigma^2} - 1$ | one token, but not the text before it |
    | product $\prod_t r_t$ | $\mathcal{N}(-T\sigma^2/2,\ T\sigma^2)$ | 1 | $e^{T\sigma^2} - 1$ | the whole sequence |
    | GSPO ratio $s = \exp\big(\frac{1}{T}\sum_t \log r_t\big)$ | $\mathcal{N}(-\sigma^2/2,\ \sigma^2/T)$ | below 1 | close to 0 | nothing in full: it measures the change |

    Weighted samples count less than fresh ones. With the product as weight, $n$ sequences count like $n\,e^{-T\sigma^2}$ fresh sequences.
    Source of $s$: Zheng et al. (2025), [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071), Eq. (7).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    ratio_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"\sigma^2 &= \note{nk}{\tangle{k}} \cdot \note{ns}{\tangle{s}}^{\,2} \\[1.4em]"
            r"\operatorname{Var}\big[\textstyle\prod_t r_t\big] &= e^{\,\tangle{T} \cdot \sigma^2} - 1 \\"
            r"\log s &\sim \mathcal{N}\big(-\sigma^2/2,\ \sigma^2 / \note{nt}{\tangle{T}}\big)"
            r"\end{aligned}"
        ),
        parameters={
            "k": {"value": 2, "min_value": 0, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
            "s": {"value": 0.05, "min_value": 0.01, "max_value": 0.2, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            "T": {"value": 200, "min_value": 1, "max_value": 600, "step": 1, "digits": 0, "color": MODEL},
        },
        notes={"nk": "age of the policy in steps", "ns": r"$\sigma_1$: drift of $\log r_t$ per step", "nt": "action tokens in the sequence"},
        theme="light",
    ))
    return (ratio_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ratio_widget):
    _v, _v0, _s, _n = ratio_widget.values, ratio_widget.committed_values, toy_settings(), 300
    _T, _sigma, _old = int(round(_v["T"])), drift_sigma(_v["k"], _v["s"]), drift_sigma(_v0["k"], _v0["s"])
    _logs = sample_log_ratios(_T, _sigma, _n)
    seeded_logs = {"one token r": _logs[:, 0], "product of all r": _logs.sum(axis=1), "GSPO ratio s": _logs.mean(axis=1)}
    _jitter = np.random.default_rng(1).uniform(-0.8, 0.8, _n)
    _dots = [{"w": min(max(math.exp(_x), 1e-4), 1e2), "y": float(_y), "row": _name}
             for _name, _log in seeded_logs.items() for _x, _y in zip(_log, _jitter)]
    weight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 108, marginRight: 16, marginBottom: 42, style: { fontSize: "12px" },
            x: { labelOffset: 38, type: "log", domain: [1e-4, 1e2], label: "weight (log scale)", tickFormat: d3.format("~g") },
            y: { axis: null, domain: [-1, 1] },
            fy: { label: null, domain: names },
            color: { domain: names, range: ["#444444", "#b45b1b", "#246bce"] },
            marks: [
                Plot.rect(band, { x1: "low", x2: "high", y1: -1, y2: 1, fill: "#6f5cbd", fillOpacity: 0.16 }),
                Plot.frame({ stroke: "#dddddd" }),
                Plot.ruleX([1], { stroke: "#444444" }),
                Plot.dot(dots, { x: "w", y: "y", fy: "row", fill: "row", r: 2, fillOpacity: 0.55 }),
            ],
        })
        """,
        variables={"dots": _dots, "names": list(seeded_logs), "band": [{"low": _s["low"], "high": _s["high"]}]},
        width=430, height=310,
    )
    _grid = [float(_t) for _t in np.unique(np.round(np.geomspace(1, 1000, 80)))]
    _share = lambda _spread: [{"T": _t, "v": float(effective_share(_t * _spread**2)), "curve": "share, product"} for _t in _grid]
    _rows = _share(_sigma) + [{"T": _t, "v": float(effective_share(_sigma**2 / _t)), "curve": "share, GSPO"} for _t in _grid]
    _rows += [{"T": _t, "v": lognormal_moments(*gspo_log_ratio_moments(_t, _sigma))[0], "curve": "mean of s"} for _t in _grid]
    share_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 42, style: { fontSize: "12px" },
            color: { legend: true, domain: ["share, product", "share, GSPO", "mean of s"], range: ["#b45b1b", "#246bce", "#a23b78"] },
            x: { labelOffset: 38, type: "log", domain: [1, 1000], label: "action tokens T", tickFormat: d3.format("~g"), ticks: [1, 10, 100, 1000] },
            y: { domain: [0, 1.02], grid: true, label: "share of n, mean of s" },
            marks: [
                Plot.ruleX(dot, { x: "T", stroke: "#6f5cbd", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "T", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "T", y: "v", stroke: "curve", strokeWidth: 2.5 }),
                Plot.dot(dot, { x: "T", y: "v", fill: "#b45b1b", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _share(_old), "dot": [{"T": _T, "v": float(effective_share(_T * _sigma**2))}]},
        width=360, height=310,
    )
    mo.vstack([
        ratio_widget,
        mo.hstack([weight_plot, share_plot], justify="start", align="end", gap=1),
        mo.md(rf"""
        Now $\sigma = {_sigma:.3f}$ and $T\sigma^2 = {_T * _sigma**2:.3f}$. Left: {_n} seeded sequences, one dot per weight.
        The purple band is the default clip band, {_s["low"]} to {_s["high"]}. A weight outside the axis sits on its edge.
        Right: the share of $n$ sequences that still counts, for the product (orange) and for $s$ (blue).
        The magenta curve is the mean of $s$. The dashed gray curve keeps the orange curve from before the drag.
        """),
    ], gap=0.6)
    return (seeded_logs,)


@app.cell(hide_code=True)
def _(mo, ratio_widget, seeded_logs):
    _v, _s = ratio_widget.values, toy_settings()
    _T, _sigma = int(round(_v["T"])), drift_sigma(_v["k"], _v["s"])
    _token, _product, _gspo = product_log_moments(1, _sigma), product_log_moments(_T, _sigma), gspo_log_ratio_moments(_T, _sigma)
    _out = [percent_text(sum(band_shares(*_m, _s["low"], _s["high"]))) for _m in (_token, _gspo)]
    _logs = seeded_logs["product of all r"]
    mo.md(rf"""
    **Analogy.** You ask for the way with a map from last month. Each street is nearly right.
    A long route multiplies the small errors, and few old routes still fit the new city.

    **Do.** Predict first, then drag to check:

    1. Raise $T$ from 200 to 400. The token ratio does not change. What happens to the orange share?
    2. Double the drift $\sigma_1$ from 0.05 to 0.10. Which age $k$ would give the same $\sigma$ at 0.05?
    3. Set $\sigma_1 = 0.20$ and $k = 8$. Which curve falls now, although the spread of $s$ stays small?

    **Observe.** One token ratio has the variance ${lognormal_moments(*_token)[1]:.4f}$. The product of $T = {_T}$ ratios has the variance ${tex_number(lognormal_moments(*_product)[1])}$.
    For a large $n$, {percent_text(float(effective_share(_product[1])))} % of the sequences still count. The {_logs.size} seeded sequences show {percent_text(kish_share(_logs))} %.
    A small batch can look better than this limit, because it misses the rare and large weights.
    The mean of the {_logs.size} token ratios is ${float(np.mean(np.exp(seeded_logs["one token r"]))):.3f}$. It stays near 1 at every age, so `fb/loss/ratio/mean` hides the age.
    The spread shows the age. The KL divergence per token is $\sigma^2/2 = {0.5 * _sigma**2:.5f}$, and {_out[0]} % of the token ratios leave the clip band.
    A mean that stays away from 1 has another cause. For example, the stored log-probabilities do not belong to the sampling policy.

    The mean of the GSPO ratio is ${lognormal_moments(*_gspo)[0]:.5f}$, and {_out[1]} % of the $s$ values leave the band.
    For a long sequence, $s$ goes to $e^{{-\mathrm{{KL}}}}$. So the band {_s["low"]} to {_s["high"]} reacts only at a KL of ${-math.log(_s["low"]):.3f}$ per token.
    The GSPO paper uses a much narrower band in section 5.1: {_s["paper_low"]:.4f} below 1 and {_s["paper_high"]:.4f} above 1.
    The [docs](https://docs.together.ai/docs/post-training/cookbook) name one default band for the `grpo` loss. Set your own band when you choose the sequence ratio.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ratios = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_ratios])
    return (check_ratios,)


@app.cell(hide_code=True)
def _(check_ratios, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_ratios.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = toy_settings()
    mo.md(rf"""
    ## 3. Waiting against staleness

    Fresh samples cost waiting time. Old samples cost variance, as section 2 shows. Which settings balance the two?
    In *lockstep*, each optimizer step first waits for its $B$ groups and then trains. The slowest group sets the wait.
    Async training does both at the same time. Each of $W$ workers samples one group, puts it in a queue and starts the next one.
    The trainer takes $B = {_s["batch"]}$ groups from the queue for each step. The *age* of a group is the number of optimizer steps since its rollout started. The log calls it staleness.
    The trainer drops a group older than the cap $m$. The config names are `batch_size` ($B$), `groups_in_flight` ($W$) and `max_steps_off_policy` ($m$).

    Two limits set the step time. The trainer needs $\tau_{{train}}$ for each step. The workers need $B\,\tau_{{roll}} / W$, because they share the collect work of $B$ rollouts.
    The age follows from a count (T4, last derivation). Each optimizer step makes $W$ groups at the workers and $Q$ groups in the queue one step older. If $n_{{out}}$ groups leave the queue per step, they carry this age away. So their mean age is $(W + Q) / n_{{out}}$.

    The simulation copies the queue rules of
    [`grpo/async_loop.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/grpo/async_loop.py).
    Three things are simpler here. A rollout takes {1 - _s["spread"]:.1f} to {1 + _s["spread"]:.1f} times the mean $\tau_{{roll}}$. More workers do not slow each other. Every group has a signal.
    Source of the settings: the docs page [multi-turn recipes](https://docs.together.ai/docs/post-training/multi-turn-recipes#async-training).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    queue_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"\tau_{step} &\ge \max\Big(\note{nt}{\tangle{train}},\ \frac{" + str(toy_settings()["batch"]) +
            r" \cdot \note{nr}{\tangle{roll}}}{\tangle{W}}\Big) \\[1.2em]"
            r"\text{mean age} &= (\note{nw}{\tangle{W}} + Q) / n_{out}, \quad \text{drop if age} > \note{nm}{\tangle{m}}"
            r"\end{aligned}"
        ),
        parameters={
            "train": {"value": 20, "min_value": 5, "max_value": 60, "step": 5, "digits": 0, "color": STATE},
            "roll": {"value": 60, "min_value": 10, "max_value": 120, "step": 5, "digits": 0, "color": DATA},
            "W": {"value": 8, "min_value": 1, "max_value": 16, "step": 1, "digits": 0, "color": MODEL},
            "m": {"value": 2, "min_value": 0, "max_value": 6, "step": 1, "digits": 0, "color": UNCERTAINTY},
        },
        notes={"nt": r"$\tau_{train}$: seconds to train one step", "nr": r"$\tau_{roll}$: seconds of one rollout",
               "nw": "groups in flight", "nm": "cap on the age, in steps"},
        theme="light",
    ))
    return (queue_widget,)


@app.cell(hide_code=True)
def _(queue_widget):
    _v, _v0 = queue_widget.values, queue_widget.committed_values
    _key = lambda _x: (float(_x["train"]), float(_x["roll"]), int(round(_x["m"])))
    queue_runs = sweep(*_key(_v))
    queue_stats = [queue_summary(_r) for _r in queue_runs]
    old_stats = queue_stats if _key(_v0) == _key(_v) else [queue_summary(_r) for _r in sweep(*_key(_v0))]
    return old_stats, queue_runs, queue_stats


@app.cell(hide_code=True)
def _(ObservablePlot, mo, old_stats, queue_runs, queue_stats, queue_widget, ratio_widget):
    _v, _v0, _s, _r = queue_widget.values, queue_widget.committed_values, toy_settings(), ratio_widget.values
    _train, _roll, _W, _m = float(_v["train"]), float(_v["roll"]), int(round(_v["W"])), int(round(_v["m"]))
    _run, _end, _B, _clock = queue_runs[_W - 1], _s["window"], _s["batch"], 0.0
    _bars, _ages = [], []

    def _bar(row, x1, x2, kind):
        if x1 < _end:
            _bars.append({"row": row, "x1": x1, "x2": min(x2, _end), "kind": kind})

    for _slow in rollout_durations(_roll, 400, spread=_s["spread"]).reshape(-1, _B).max(axis=1):
        _bar("lockstep", _clock, _clock + float(_slow), "lockstep collects")
        _bar("lockstep", _clock + float(_slow), _clock + float(_slow) + _train, "training")
        _clock += float(_slow) + _train
    for _x1, _x2 in zip(_run["begin"], _run["end"]):
        _bar("async trainer", _x1, _x2, "training")
    for _g in _run["groups"]:
        _row = f"worker {_g['worker'] + 1}"
        _bar(_row, _g["begin"], _g["end"], "rollout, trained" if _g["kept"] else "rollout, dropped")
        if _g["put"] > _g["end"]:
            _bar(_row, _g["end"], _g["put"], "waits for a place")
        if 9.0 < _g["end"] - _g["begin"] and _g["end"] < _end:
            _ages.append({"row": _row, "x": 0.5 * (_g["begin"] + _g["end"]), "age": str(_g["age"])})
    time_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 96, marginBottom: 42, style: { fontSize: "12px" },
            color: { legend: true, domain: ["training", "rollout, trained", "rollout, dropped", "waits for a place", "lockstep collects"],
                     range: ["#246bce", "#147a68", "#b45b1b", "#c9c9c9", "#e3d9b8"] },
            x: { labelOffset: 38, label: "time (s)", domain: [0, end] },
            y: { label: null, domain: rows, padding: 0.12 },
            marks: [
                Plot.barX(bars, { x1: "x1", x2: "x2", y: "row", fill: "kind", insetLeft: 0.6, insetRight: 0.6 }),
                Plot.text(ages, { x: "x", y: "row", text: "age", fill: "white", fontSize: 11 }),
            ],
        })
        """,
        variables={"bars": _bars, "ages": _ages, "end": _end, "rows": ["lockstep", "async trainer", *(f"worker {_w + 1}" for _w in range(_W))]},
        width=800, height=380,
    )
    _lock, _lock0 = (lockstep_step(_x["train"], _x["roll"], _B, _s["spread"]) for _x in (_v, _v0))
    _grid = np.arange(1, _s["workers"] + 1)
    _limit = _lock / step_bound(_train, _roll, _grid, _B)
    queue_speed = [_lock / _n["step"] for _n in queue_stats]
    queue_net = [_x * mixed_share(_n["kept_ages"], int(round(_r["T"])), _r["s"]) for _x, _n in zip(queue_speed, queue_stats)]
    _pairs = lambda _y: [{"W": int(_w), "v": float(_x), "now": int(_w) == _W} for _w, _x in zip(_grid, _y)]
    speed_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 42, style: { fontSize: "12px" },
            color: { legend: true, domain: ["limit, no drops", "simulated", "after full correction"], range: ["#444444", "#246bce", "#a23b78"] },
            x: { labelOffset: 38, label: "groups in flight W", domain: [1, 16], ticks: 8 },
            y: { label: "speed, lockstep = 1", grid: true, domain: [0, top] },
            marks: [
                Plot.ruleY([1], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.ruleX(speed.filter(d => d.now), { x: "W", stroke: "#6f5cbd", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "W", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(limit, { x: "W", y: "v", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(net, { x: "W", y: "v", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(speed, { x: "W", y: "v", fill: "#246bce", r: d => d.now ? 6 : 3 }),
            ],
        })
        """,
        variables={"limit": _pairs(_limit), "speed": _pairs(queue_speed), "net": _pairs(queue_net),
                   "before": _pairs([_lock0 / _n["step"] for _n in old_stats]), "top": 1.08 * max(1.0, float(_limit.max()))},
        width=400, height=290,
    )
    drop_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 42, style: { fontSize: "12px" },
            x: { labelOffset: 38, label: "groups in flight W", domain: [1, 16], ticks: 8 },
            y: { label: "dropped share of the groups", domain: [0, 1], grid: true },
            marks: [
                Plot.rect(sure, { x1: "lo", x2: "hi", y1: 0, y2: 1, fill: "#b45b1b", fillOpacity: 0.1 }),
                Plot.ruleX(rows.filter(d => d.now), { x: "W", stroke: "#6f5cbd", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "W", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "W", y: "v", stroke: "#b45b1b", strokeWidth: 1.5 }),
                Plot.dot(rows, { x: "W", y: "v", fill: "#b45b1b", r: d => d.now ? 6 : 3 }),
            ],
        })
        """,
        variables={"rows": _pairs([_n["dropped"] for _n in queue_stats]), "before": _pairs([_n["dropped"] for _n in old_stats]),
                   "sure": [{"lo": max(1, _m * _B), "hi": 16}] if _m * _B < 16 else []},
        width=380, height=290,
    )
    mo.vstack([
        queue_widget,
        time_plot,
        mo.hstack([speed_plot, drop_plot], justify="start", align="end", gap=1),
        mo.md(rf"""
        Top: the first {_end:.0f} seconds. The number in a rollout is its age when the trainer takes it. Bottom left: optimizer steps per second, divided by the lockstep value. The black line is the limit of the formula without drops.
        The magenta line multiplies the speed by the orange share of section 2, with $T$ and $\sigma_1$ from there.
        Bottom right: the dropped share. In the shaded range $W > m \cdot B$, drops are certain.
        The dotted purple line marks $W$. The dashed gray curves keep the simulated results from before the drag.
        """),
    ], gap=0.6)
    return queue_net, queue_speed


@app.cell(hide_code=True)
def _(mo, queue_net, queue_speed, queue_stats, queue_widget, ratio_widget):
    _v, _r, _B = queue_widget.values, ratio_widget.values, toy_settings()["batch"]
    _train, _roll, _W, _m = float(_v["train"]), float(_v["roll"]), int(round(_v["W"])), int(round(_v["m"]))
    _n, _share = queue_stats[_W - 1], rf"B\,\tau_{{roll}}/W = {_B * _roll / _W:.1f}"
    if _n["wait"] < 0.05 * _n["step"]:
        _who = "The trainer is the limit, and it almost never waits. Finished groups wait in the queue and get older there."
    elif _train >= _B * _roll / _W:
        _who = rf"The time ${_share}$ s is short enough for the trainer. But some finished groups are too old or come late, so the trainer still waits."
    else:
        _who = rf"The workers are the limit: ${_share}$ s is more than $\tau_{{train}} = {_train:.0f}$ s. More groups in flight shorten the step."
    if _W > _m * _B:
        _drops = rf"Drops are certain here, because $W = {_W}$ is larger than $m \cdot B = {_m * _B}$."
    elif _n["dropped"] > 0:
        _drops = rf"$W = {_W}$ is at most $m \cdot B = {_m * _B}$, but the queue adds age, and some groups pass the cap."
    else:
        _drops = "No group passes the cap here."
    mo.md(rf"""
    **Analogy.** A kitchen can cook each dish on order, and the guests wait. Or it can cook ahead, and the dishes get cold on the counter.
    More cooks fill the counter faster. They do not make the guests eat faster.

    **Do.** Predict first, then drag to check:

    1. Lower the cap $m$ from 2 to 1. Do the steps get shorter or longer?
    2. Set $\tau_{{roll}} = 10$ and $\tau_{{train}} = 60$. The rollouts are fast now. Do the drops go away?
    3. Keep these times and lower $W$ from 8 to 2. What happens to the speed, and what happens to the drops?

    **Observe.** {_who}
    The limit of the formula is ${float(step_bound(_train, _roll, _W, _B)):.1f}$ s. The simulation needs ${_n["step"]:.1f}$ s per step, with ${_n["wait"]:.1f}$ s of waiting.
    That is ${queue_speed[_W - 1]:.2f}$ times the speed of lockstep.
    On average, $Q = {_n["depth"]:.2f}$ groups wait when the weights change, and $n_{{out}} = {_n["leave"]:.2f}$ groups leave per step.
    The count gives the mean age $({_W} + {_n["depth"]:.2f}) / {_n["leave"]:.2f} = {(_W + _n["depth"]) / _n["leave"]:.2f}$. The simulation gives ${_n["age"]:.2f}$. A longer run closes the gap.
    Rollout time divided by step time gives only ${_roll / _n["step"]:.2f}$, because it leaves out the wait in the queue.

    {_drops} The trainer drops {percent_text(_n["dropped"]) if _n["dropped"] else 0} % of the groups, ${_n["dropped_per_step"]:.2f}$ per step. Each of them cost a full rollout.
    The trained groups have the mean age ${_n["kept_age"]:.2f}$. A full correction uses the product of section 2, with $T = {int(round(_r["T"]))}$ and $\sigma_1 = {_r["s"]:.2f}$.
    It would leave ${queue_net[_W - 1]:.2f}$ times the effective sequences per second of lockstep.
    Token ratios and the GSPO ratio do not pay this price in variance. They leave a part of the change uncorrected, so they pay in bias.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_queue = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_queue])
    return (check_queue,)


@app.cell(hide_code=True)
def _(check_queue, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_queue.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _b = toy_settings()["batch"]
    mo.accordion({
        "Derivation: the advantage of one call in an episode": mo.md(r"""
        Why condition on the first call? Its advantage depends on what the later calls do.
        All $K$ calls must be right, and the calls are independent. So $\mathbb{E}[R] = q^K$ (T1).
        After a right first call, the other $K - 1$ calls decide: $\mathbb{E}[R \mid \text{right}] = q^{K-1}$. After a wrong first call, $R = 0$.
        In a large group, $\bar R = q^K$. Subtract it:
        $$\mathbb{E}[A \mid \text{right}] = q^{K-1}(1 - q) > 0, \qquad \mathbb{E}[A \mid \text{wrong}] = -q^K.$$

        The difference is $q^{K-1}$. A right first call gets $A < 0$ when a later call fails: probability $1 - q^{K-1}$.

        Why does the noise not mislead the training? The shared advantage gives no wrong direction on average. Let $z_k$ be the gradient of $\log \pi$ of call $k$. For a constant $b$,
        $\mathbb{E}\big[\sum_k z_k (R - b)\big] = \nabla\,\mathbb{E}[R]$. This is the policy gradient of [`rl/06_policy_gradient.py`](../rl/06_policy_gradient.py).
        Tests: `test_episode_mask_matches_growing_prompts`, `test_episode_credit_matches_an_enumeration`.
        """),
        "Derivation: why the mean ratio is 1 at every age": mo.md(r"""
        Why average under $\pi_{old}$? The tokens come from $\pi_{old}$, so a batch mean estimates this average.
        Average over the next token, for a fixed text before it. The probabilities of $\pi_\theta$ add up to 1 (T2):

        $$\mathbb{E}_{old}[r_t \mid x_{<t}] = \sum_{x} \pi_{old}(x \mid x_{<t})\, \frac{\pi_\theta(x \mid x_{<t})}{\pi_{old}(x \mid x_{<t})} = \sum_x \pi_\theta(x \mid x_{<t}) = 1.$$

        This needs three things. $\pi_{old}$ gives every token a positive probability. The log holds the true sampling probabilities.
        The trainer has not yet trained on these tokens. The age of $\pi_{old}$ does not appear.
        Multiply the ratios from the last token to the first, and the same step gives $\mathbb{E}_{old}[\prod_t r_t] = 1$.
        For $\log r_t \sim \mathcal{N}(\mu, \sigma^2)$ the mean is $e^{\mu + \sigma^2/2}$. It is 1 only for $\mu = -\sigma^2/2$.
        The KL divergence per token is $\mathbb{E}_{old}[-\log r_t] = \sigma^2/2$.

        The [monitoring page](https://docs.together.ai/docs/post-training/monitoring) also names stale rollouts as a cause of a mean away from 1.
        By this sum, staleness alone cannot move the expected value. It can move the mean of a small batch with a large spread.
        Test: `test_ratio_facts_hold_without_the_normal_model` enumerates random policies that read the token before.
        """),
        "Derivation: the variance of the product and the effective sample size": mo.md(r"""
        Why take the log first? The log of a product is a sum, and independent variances add (T3).
        A sum of $T$ independent normal numbers is normal: $\log \prod_t r_t \sim \mathcal{N}(-T\sigma^2/2,\ T\sigma^2)$.
        For $X \sim \mathcal{N}(\mu, v)$, $\mathbb{E}[e^{2X}] = e^{2\mu + 2v}$. Insert $\mu = -v/2$ and $v = T\sigma^2$:

        $$\mathbb{E}\big[(\textstyle\prod_t r_t)^2\big] = e^{T\sigma^2}, \qquad \operatorname{Var}\big[\textstyle\prod_t r_t\big] = e^{T\sigma^2} - 1.$$

        Why an effective sample size? It turns a variance into a count of fresh samples.
        Kish's effective sample size is $n_{\text{eff}} = (\sum_i w_i)^2 / \sum_i w_i^2$. For a large $n$ it goes to $n\,\mathbb{E}[w]^2 / \mathbb{E}[w^2] = n\,e^{-T\sigma^2}$.
        A batch must hold many more than $e^{T\sigma^2}$ sequences before it shows this limit.
        Without the normal model, independent tokens give $\operatorname{Var}[\prod_t r_t] = \mathbb{E}[r^2]^T - 1$. The growth with $T$ is the same.
        Real token ratios are not independent, and many tokens hardly change. Read $\sigma$ as an average spread.
        For a batch with mixed ages, average $\mathbb{E}[w^2] = e^{T k \sigma_1^2}$ over the ages $k$ first.
        Tests: `test_lognormal_moments_match_grid_integrals`, `test_three_weights_match_monte_carlo`, `test_kish_share_matches_monte_carlo`.
        """),
        "Derivation: the GSPO ratio is below 1 on average": mo.md(r"""
        Why check the mean of $s$? A weight that corrects the sampling must have the mean 1, as the product has.
        The mean of $T$ independent log ratios keeps the mean $-\sigma^2/2$ and divides the variance by $T$. So

        $$\mathbb{E}[s] = \exp\Big(-\frac{\sigma^2}{2} + \frac{\sigma^2}{2T}\Big) = \exp\Big(-\frac{\sigma^2}{2}\Big(1 - \frac{1}{T}\Big)\Big).$$

        For $T = 1$ this is 1, the token ratio. For every larger $T$ it is below 1. The bias is $\mathbb{E}[s] - 1 \approx -\frac{\sigma^2}{2}(1 - \frac{1}{T})$.
        The sign does not depend on the normal model. Write $s = (\prod_t r_t)^{1/T}$. The function $x^{1/T}$ is concave, so Jensen's inequality gives
        $\mathbb{E}[s] \le (\mathbb{E}[\prod_t r_t])^{1/T} = 1$.

        For a long sequence, the mean log ratio goes to its expected value. So $s \to e^{-\mathrm{KL}}$, with the KL divergence per token.
        Then all sequences get nearly the same weight. An equal weight corrects nothing, so the average stays an average of the old policy.
        What $s$ does well is the decision of the clip: it tells how far a whole sequence moved.
        Section 4.1 of the paper gives two reasons for the root. It reduces the variance, and it keeps $s$ in one range for every length.
        Tests: `test_three_weights_match_monte_carlo`, `test_ratio_facts_hold_without_the_normal_model`.
        """),
        "Derivation: the step time of lockstep and of async training": mo.md(rf"""
        Why two limits? The trainer and the workers each need their own time, and neither waits for nothing.
        In lockstep, $B$ rollouts run in parallel and the slowest one ends the wait.
        A rollout takes $\tau_{{roll}}\,(\tfrac{{1}}{{2}} + U)$ with $U$ uniform on $[0, 1]$. The largest of $B$ such numbers has the mean $B / (B + 1)$.
        So the mean step takes $\tau_{{roll}}\big(\tfrac{{1}}{{2}} + \tfrac{{B}}{{B+1}}\big) + \tau_{{train}}$. With $B = {_b}$, the collect time is ${lockstep_step(0.0, 1.0, _b):.1f}\,\tau_{{roll}}$.

        In async training, $n$ steps need at least $n\,\tau_{{train}}$ seconds of training.
        They also need $nB$ rollouts, so about $nB\,\tau_{{roll}}$ seconds of work. $W$ workers share it: at least $nB\,\tau_{{roll}} / W$ seconds.
        Both limits hold, so $\tau_{{step}} \ge \max(\tau_{{train}},\ B\,\tau_{{roll}}/W)$. A dropped share $d$ raises the second limit to $B\,\tau_{{roll}} / \big(W(1-d)\big)$.
        The two limits are equal at $W = B\,\tau_{{roll}}/\tau_{{train}}$. Far above this value, more workers add age and almost no speed.
        Tests: `test_step_time_meets_its_limits`, `test_event_simulation_matches_a_tick_by_tick_replay`.
        """),
        "Derivation: the age count and the certain drops": mo.md(rf"""
        Why count pairs? The same pairs, counted in two orders, give the same total (T4). One order gives the ages.
        Count the pairs (group, new weight version during the life of the group). Its life starts with the rollout and ends when the trainer takes it.
        Group by group, the count is the sum of the ages. Version by version, it is the number of groups that are alive.
        Each worker always holds exactly one group, so $W + Q$ groups are alive at each new version. Over a long run, per step:

        $$\sum_{{\text{{groups that leave}}}} \text{{age}} = W + Q \quad\Rightarrow\quad \text{{mean age}} = \frac{{W + Q}}{{n_{{out}}}}.$$

        This is Little's law, with the time in optimizer steps: groups in the system = rate $\times$ time in the system.
        Source of the law: Little (1961), [A Proof for the Queuing Formula: L = λW](https://doi.org/10.1287/opre.9.3.383).
        The log shows $Q$ as `async/queue_depth`. Without drops, $n_{{out}} = B$. An empty queue gives the age $W/B$, and a full queue gives $2W/B$.
        The short form "rollout time / step time" counts the rollout only. It is good when the queue stays empty.

        Trained groups have an age of at most $m$, so they carry away at most $mB$ per step. If $W + Q > mB$, dropped groups must carry the rest.
        So a run without drops needs $m \ge (W + Q)/B$. The async example of the docs has $W = 8$, $B = {_b}$ and $m = 1$.
        If every group has a signal and no validation pause stops the workers, this setting always drops some groups.
        It can still be faster than $W = {_b}$, but it loses a part of the rollouts.
        Test: `test_ages_add_up_and_force_the_drops`.
        """),
    })
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    _many, _few = _c["many_log"], _c["few_log"]
    mo.vstack([
        mo.md(rf"""
        ## 4. Teach back

        **Teach back.** An async run has `batch_size` {_c["batch"]}, `groups_in_flight` {_c["many"]} and `max_steps_off_policy` {_c["cap"]}.
        Its log shows `async/queue_depth` {_many["depth"]:.1f}, `async/train_wait_s` {_many["wait"]:.1f} and `async/dropped_stale_groups` {_many["dropped_per_step"]:.1f} per step.
        Are the rollouts too slow? Which setting do you change? Answer aloud before you open the answer.
        """),
        mo.accordion({"Answer": mo.md(rf"""
        No. The trainer almost never waits, and the queue is full. The trainer is the limit, and the groups get old in the queue.
        The ages add up to $W + Q = {_c["many"] + _many["depth"]:.0f}$ per step. The trained groups carry away at most $m \cdot B = {_c["cap"] * _c["batch"]}$.
        So the run loses {100 * _many["dropped"]:.0f} % of its rollouts.

        Lower `groups_in_flight`. These numbers come from $\tau_{{train}} = {_c["train"]:.0f}$ s and $\tau_{{roll}} = {_c["rollout"]:.0f}$ s.
        With $W = {_c["few"]}$, a step takes ${_few["step"]:.1f}$ s. With $W = {_c["many"]}$ it took ${_many["step"]:.1f}$ s. The dropped share falls to {100 * _few["dropped"]:.0f} %.
        The docs name slow rollouts as the reason for stale groups, and fewer groups in flight as one remedy.
        Read `async/queue_depth` and `async/train_wait_s` first: they show which side is slow.
        """)}),
        mo.md(r"""
        **Gap check.** If the answer did not come, reread section 3 and the derivation of the age count.
        Then set the times of the second task in section 3 and look at the gray bars of the workers.
        If the effective sample size was not clear, open section 3 of [`foundations/06_sampling_monte_carlo.py`](../foundations/06_sampling_monte_carlo.py).
        The docs page [Monitor training runs](https://docs.together.ai/docs/post-training/monitoring#async-collection-metrics) lists all async metrics.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md("## 5. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
        mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
    ])
    return


if __name__ == "__main__":
    app.run()
