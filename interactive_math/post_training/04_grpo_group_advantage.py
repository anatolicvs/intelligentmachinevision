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
def group_advantages(rewards):
    """A_i = R_i - mean(R) for the rewards of one group. Equal rewards give zeros.

    The threshold 1e-8 on the standard deviation is the one of compute_group_advantages in the cookbook file
    grpo/samples.py. Below it the cookbook skips the group.
    """
    r = np.asarray(rewards, dtype=float)
    if r.size == 0 or float(np.std(r)) < 1e-8:
        return np.zeros_like(r)
    return r - r.mean()


@app.function
def normalized_advantages(rewards):
    """(R_i - mean) / std with the population std, as in section 4.1.2 of the GRPO paper. Equal rewards give zeros."""
    centered = group_advantages(rewards)
    spread = float(np.std(np.asarray(rewards, dtype=float))) if centered.size else 0.0
    return centered / spread if np.any(centered) else centered


@app.function
def binary_advantages(k, G):
    """k of G completions are right (reward 1), the others are wrong (reward 0), with 0 < k < G.

    Returns the advantages (right, wrong) without the division by the standard deviation, then with it.
    """
    q = k / G
    spread = math.sqrt(q * (1.0 - q))
    return (1.0 - q, -q), ((1.0 - q) / spread, -q / spread)


@app.function
def p_no_signal(p, G):
    """P(all G rewards are equal) = p^G + (1 - p)^G for binary rewards with success probability p. p can be an array."""
    p = np.asarray(p, dtype=float)
    value = p**G + (1.0 - p) ** G
    return float(value) if value.ndim == 0 else value


@app.function
def p_range_below(ratio, G):
    """The interval (lo, 1 - lo) of p with p_no_signal(p, G) < ratio, or None when no p reaches it.

    p_no_signal falls on [0, 1/2] and is symmetric around 1/2, where it has its minimum 2^(1 - G). So bisect.
    """
    if 2.0 ** (1 - G) >= ratio:
        return None
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if p_no_signal(mid, G) >= ratio else (lo, mid)
    return hi, 1.0 - hi


@app.function
def skip_limits():
    """The limits of zero_variance_skip_ratio on the docs page "monitoring": healthy below 30 %, a problem above 50 %."""
    return {"healthy": 0.30, "problem": 0.50}


@app.function
def binomial_pmf(n, s):
    """Probabilities of 0, 1, ..., n keepers among n independent groups that each have a signal with probability s."""
    return np.array([math.comb(n, k) * s**k * (1.0 - s) ** (n - k) for k in range(n + 1)])


@app.function
def at_least(n, s, b):
    """P(Binomial(n, s) >= b)."""
    if b <= 0:
        return 1.0
    return float(np.sum(binomial_pmf(n, s)[b:])) if b <= n else 0.0


@app.function
def dynamic_sampling(p, G, B, M):
    """Expected cost and yield of dynamic sampling: draw batches of B prompts until B groups have a signal, at most M draws.

    The model: every prompt has the same success probability p, and the G rewards of a group are independent.
    Draw m + 1 happens when the first m batches kept fewer than B groups, so E[draws] = sum_m P(Bin(m B, s) < B).
    """
    s = 1.0 - p_no_signal(p, G)
    draws = sum(1.0 - at_least(m * B, s, B) for m in range(M))
    pmf = binomial_pmf(M * B, s)
    kept = float(np.sum(np.minimum(np.arange(M * B + 1), B) * pmf))
    return {"s": s, "one": B * s, "draws": draws, "kept": kept, "full": at_least(M * B, s, B),
            "completions": G * B * draws}


@app.function
def gradient_gain(p, G):
    """E[estimate] / grad p for one prompt with binary rewards: (without, with) the division by the standard deviation.

    The first one is 1 - 1/G for every p. The second one is E[sqrt(q (1 - q))] / (p (1 - p)), with q = k / G.
    """
    q = np.arange(G + 1) / G
    pmf = binomial_pmf(G, p)
    scale = p * (1.0 - p)
    return float(np.sum(pmf * q * (1.0 - q))) / scale, float(np.sum(pmf * np.sqrt(q * (1.0 - q)))) / scale


@app.function
def overlong_penalty(length, max_length, buffer, factor):
    """min(-(length - (max_length - buffer)) / buffer * factor, 0): compute_overlong_penalty of the cookbook file overlong.py."""
    if buffer <= 0:
        return 0.0
    return min(-(length - (max_length - buffer)) / buffer * factor, 0.0)


@app.function
def flip_length(max_length, buffer, factor):
    """The length above which a right answer (reward 1) scores below a short wrong answer (reward 0).

    Solve 1 - (length - (max_length - buffer)) / buffer * factor = 0. For factor <= 1 no length under the limit does it.
    """
    return max_length - buffer + buffer / factor if factor > 1.0 else None


@app.function
def recipe():
    """The GSM8K recipe of the cookbook, recipes/grpo/gsm8k.py. The buffer is the default max_sample_tokens // 8."""
    return {"B": 16, "G": 8, "M": 3, "max_length": 768, "buffer": 768 // 8, "factor": 1.0}


@app.function
def other_lengths():
    """Token counts of the three completions that stay fixed in section 3."""
    return (250, 400, 610)


@app.function
def softmax(z):
    """Probabilities of a categorical policy with the logits z."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


@app.function
def mean_group_gradient(z, rewards, G, advantages):
    """Exact mean of (1/G) sum_i A_i grad_z log pi(y_i): a sum over all K^G groups of answers.

    advantages is the rule that turns the G rewards of a group into the G advantages.
    """
    pi, rewards = softmax(z), np.asarray(rewards, dtype=float)
    K = pi.size
    score = np.eye(K) - pi  # row y holds grad_z log pi(y)
    total = np.zeros(K)
    for group in np.ndindex(*([K] * G)):
        y = list(group)
        total += np.prod(pi[y]) * (advantages(rewards[y]) @ score[y]) / G
    return total


@app.function
def slope_of(f, z, d=1e-6):
    """Central finite differences of the scalar function f at the vector z."""
    z = np.asarray(z, dtype=float)
    return np.array([(f(z + d * e) - f(z - d * e)) / (2.0 * d) for e in np.eye(z.size)])


@app.function
def teach_back_case():
    """The log of the teach-back question: success rate of one completion, group size, measured skip ratio."""
    return {"p": 0.05, "G": 8, "skip": 0.20}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does GRPO compute the advantage of completion i, and what is the sum over the group?",
         "$A_{i}$ = $R_{i}$ - mean(R) over the G completions of one prompt. The sum is always 0. "
         "The GRPO paper also divides by the standard deviation of the group; the cookbook does not."),
        ("k of G completions are right, with rewards 1 and 0. What are the advantages?",
         "Right: 1 - k/G. Wrong: -k/G. After a division by the standard deviation, right: sqrt((1 - q)/q) with q = k/G. "
         "So a rare success gets a much larger advantage."),
        ("The group mean holds the sample itself. What does that do to the expected gradient?",
         "It shrinks the gradient by the factor 1 - 1/G and keeps its direction. "
         "The G - 1 other rewards are independent of $y_{i}$ and add nothing; its own reward adds -1/G."),
        ("When does a group carry no signal, and how often does it happen for binary rewards?",
         "When all rewards are equal: every advantage is 0. With success probability p the chance is $p^{G}$ + (1 - p)${}^{G}$."),
        ("Your log shows accuracy 50 % and a skip ratio of 60 %. What do the prompts look like?",
         "They are a mix of easy and hard prompts. The skip probability $p^{G}$ + (1 - p)${}^{G}$ is convex in p. "
         "So a mix skips at least as many groups as its mean p predicts."),
        ("What does dynamic sampling do, what does it cost, and does it turn the gradient?",
         "It draws new prompts until B groups have a signal or a cap is reached. Skipped groups still cost generation time. "
         "The expected direction stays; the mean over kept groups is longer by 1 / (keep probability)."),
        ("What can a length penalty teach in a group where every answer is wrong?",
         "Only to write shorter answers. The rewards differ by length alone, so the advantages rank length, not correctness."),
        ("Why is a small length penalty risky when you divide by the standard deviation?",
         "If only the penalty separates the rewards, the division removes its factor. "
         "A penalty of 0.01 then pushes as hard as a penalty of 1."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Answer probabilities sum to 1",
         "The probabilities that a policy gives to all its answers sum to 1, for every value of its weights."),
        ("T2", "Log gradient: slope over value",
         "For every positive function f, the gradient of log f is the gradient of f divided by f."),
        ("T3", "Independent chances multiply",
         "The probability that independent events all happen is the product of their probabilities."),
        ("T4", "The mean is linear",
         "The mean of a sum is the sum of the means. Scaling X by c scales its mean by c."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("A", "Advantage: reward minus group mean", ["T4"]),
        ("S", "Gradient shrinks, direction stays", ["A", "T1", "T2", "T3"]),
        ("N", "No signal when all rewards tie", ["A", "T3"]),
        ("L", "Length penalty: a second signal", ["A", "T4"]),
        ("R", "Read a GRPO training log", ["S", "N", "L"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A policy gradient subtracts the same baseline b from every return. What happens to the expected gradient?",
         "It stays the same", ["It shrinks as b grows", "It flips its sign for a large b"],
         r"The mean score is 0: $\mathbb E[\nabla \log \pi] = 0$. So the extra term $b\,\mathbb E[\nabla \log \pi]$ vanishes. "
         "The baseline changes only the spread of the estimate. "
         "If this was new, read [Policy gradient](../rl/06_policy_gradient.py), section 2."),
        ("footing", "Each of 3 completions is right with probability 0.5, independent of the others. "
         "What is the chance that all 3 are right?",
         "0.125", ["0.5", "1.5", "0.375"],
         "Independent chances multiply: 0.5 times 0.5 times 0.5 = 0.125. "
         "The answer 0.375 is the chance of exactly one right answer. "
         "The answer 1.5 adds the chances, but a probability never exceeds 1. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 2."),
        (1, "Rewards are 1, 0, 0, 0. What advantage does completion 1 get in the cookbook?",
         "+0.75", ["+1.00", "+0.25", "+1.73"],
         "The cookbook subtracts the group mean 0.25: 1 - 0.25 = 0.75. "
         "The answer +1.73 is the value of the GRPO paper, after the division by the standard deviation. "
         "The answer +1.00 forgets the mean."),
        (1, "A group of 4 uses its own mean as baseline. By what factor does the expected gradient shrink?",
         "0.75", ["1.00", "0.25"],
         "The mean holds the own reward of each completion with the weight 1/4. "
         "That part takes 1/G off the expected gradient (first derivation): 1 - 1/4 = 0.75. "
         "The answer 1.00 holds for a baseline from the other three rewards only."),
        (2, "Each completion is right with p = 0.5, and G = 8. What share of the groups has no signal?",
         "0.78 %", ["0.39 %", "50 %"],
         "All right and all wrong both have the chance 0.5 to the power 8 (T3). "
         "Together they give 2/256 = 0.78 %. The answer 0.39 % counts only one of the two cases. "
         "The answer 50 % mixes up p with the share of silent groups."),
        (2, "Half the prompts have p = 0, half have p = 1. The accuracy is 50 %. What share of the groups has no signal?",
         "All of them", ["About 1 %", "Half of them"],
         "Each prompt gives only wrong or only right answers, so every group ties. "
         "The answer about 1 % puts the mean p = 0.5 into the formula. "
         "The curve is convex, so a mix skips at least as many groups as its mean p predicts."),
        (3, "All four answers are wrong, and only completion 1 gets a length penalty. What can the group teach?",
         "To write shorter answers", ["To find the right answer", "Nothing, the cookbook skips it"],
         "The penalty separates the rewards, so the group has a signal. "
         "Correctness is equal, so its part of the advantage is 0 (T4). Only the length part remains. "
         "The cookbook skips a group only when all rewards tie."),
        (3, "One of four answers gets a penalty, and you divide by the standard deviation. "
         "You lower f from 1 to 0.05. What happens to its advantage?",
         "It stays the same", ["It shrinks by the factor 20", "It flips its sign"],
         "The factor f scales every penalty, their mean and their standard deviation alike. "
         r"The quotient keeps the value $-\sqrt 3 = -1.73$. Without the division, the advantage shrinks by the factor 20."),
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
def test_group_mean_shrinks_the_gradient_by_one_over_G():
    # Left side: a sum over all K^G groups of a softmax policy. Right side: finite differences of J(z) = sum_k pi_k R_k.
    z = np.array([0.4, -0.3, 0.9])
    for rewards in ([1.0, 0.0, 0.0], [1.0, 0.3, -0.5]):
        grad_j = slope_of(lambda v: float(softmax(v) @ np.array(rewards)), z)
        for G in (2, 3, 5):
            estimate = mean_group_gradient(z, rewards, G, group_advantages)
            assert np.allclose(estimate, (1.0 - 1.0 / G) * grad_j, rtol=0.0, atol=1e-8)
            # The mean of the G - 1 OTHER rewards as baseline gives the gradient itself.
            loo = lambda r: r - (r.sum() - r) / (r.size - 1)  # noqa: B023, E731
            assert np.allclose(mean_group_gradient(z, rewards, G, loo), grad_j, rtol=0.0, atol=1e-8)


@app.function
def test_binary_advantages_match_an_explicit_group():
    # Closed form in q = k / G against the mean and the standard deviation of a written-out reward list.
    for G in (2, 4, 8, 16):
        for k in range(1, G):
            rewards = np.array([1.0] * k + [0.0] * (G - k))
            plain, scaled = binary_advantages(k, G)
            assert np.allclose(group_advantages(rewards), [plain[0]] * k + [plain[1]] * (G - k), atol=1e-12)
            assert np.allclose(normalized_advantages(rewards), [scaled[0]] * k + [scaled[1]] * (G - k), atol=1e-12)
            assert abs(normalized_advantages(rewards).std() - 1.0) < 1e-12
    for same in ([0.0] * 4, [0.1] * 3, [1.0] * 8):
        assert not np.any(group_advantages(same)) and not np.any(normalized_advantages(same))


@app.function
def test_gradient_gain_matches_an_enumeration_of_groups():
    # Answer 0 is right. The gain is the mean estimate over all 3^G groups, divided by the finite difference of p.
    for z in (np.array([-1.5, 0.2, 0.6]), np.array([0.8, 0.0, -0.4])):
        p, grad_p = float(softmax(z)[0]), slope_of(lambda v: float(softmax(v)[0]), z)
        for G in (2, 4, 6):
            for rule, gain in zip((group_advantages, normalized_advantages), gradient_gain(p, G)):
                assert np.allclose(mean_group_gradient(z, [1.0, 0.0, 0.0], G, rule), gain * grad_p, atol=1e-8)
    # Partial credit: the group mean keeps the direction of grad J, the division turns it.
    z, rewards = np.array([0.4, -0.3, 0.9]), [1.0, 0.1, 0.0]
    grad_j = slope_of(lambda v: float(softmax(v) @ np.array(rewards)), z)
    cosine = [float(g @ grad_j / np.linalg.norm(g) / np.linalg.norm(grad_j))
              for g in (mean_group_gradient(z, rewards, 4, rule) for rule in (group_advantages, normalized_advantages))]
    assert cosine[0] > 1.0 - 1e-12 and cosine[1] < 0.9999
    # The limit of a rare success: gain with the division -> sqrt(G - 1).
    for G in (4, 8, 64):
        assert abs(gradient_gain(1e-7, G)[1] / math.sqrt(G - 1) - 1.0) < 1e-4


@app.function
def test_no_signal_probability_matches_all_outcomes():
    # Sum the probability of each of the 2^G reward lists with a zero standard deviation.
    for G in (2, 3, 8, 10):
        for p in (0.03, 0.3, 0.5, 0.92):
            total = 0.0
            for outcome in np.ndindex(*([2] * G)):
                if np.std(outcome) == 0.0:
                    total += math.prod(p if hit else 1.0 - p for hit in outcome)
            assert abs(total - p_no_signal(p, G)) < 1e-12


@app.function
def test_p_range_matches_a_scan():
    grid = np.linspace(0.0, 1.0, 200_001)
    for G in (2, 3, 4, 8, 16, 32):
        for ratio in skip_limits().values():
            inside = grid[p_no_signal(grid, G) < ratio - 1e-12]
            found = p_range_below(ratio, G)
            if found is None:
                assert inside.size == 0
            else:
                assert abs(inside.min() - found[0]) < 1e-5 and abs(inside.max() - found[1]) < 1e-5


@app.function
def test_mixed_prompts_skip_at_least_as_many_groups():
    # Jensen: p^G + (1 - p)^G is convex, so second differences are >= 0, and every mixture lies above the mean p.
    grid = np.linspace(0.0, 1.0, 1001)
    rng = np.random.default_rng(0)
    for G in (2, 3, 8, 16):
        assert np.all(np.diff(p_no_signal(grid, G), 2) > -1e-14)
        for _ in range(200):  # no chance involved: the bound holds for each mixture
            ps = rng.beta(0.5, 0.5, size=10)
            assert np.mean(p_no_signal(ps, G)) >= p_no_signal(float(ps.mean()), G) - 1e-12


@app.function
def test_dynamic_sampling_matches_a_chain_over_groups():
    # Independent computation: walk group by group through the loop of oversample_until_kept in grpo/batching.py and
    # carry the exact distribution of the number of kept groups. No binomial coefficient appears.
    for p, G, B, M in [(0.05, 8, 16, 3), (0.5, 4, 4, 2), (0.1, 8, 1, 5), (0.9, 2, 7, 4), (0.02, 8, 16, 8)]:
        s = 1.0 - p_no_signal(p, G)
        state = np.zeros(B + 1)
        state[0] = 1.0
        draws = 0.0
        after_one = None
        for m in range(M):
            draws += 1.0 - state[B]  # the loop stopped in an earlier draw with probability state[B]
            for _ in range(B):
                state = np.array([state[0] * (1 - s)] + [state[j] * (1 - s) + state[j - 1] * s for j in range(1, B)]
                                 + [state[B] + state[B - 1] * s])
            after_one = state.copy() if m == 0 else after_one
        got = dynamic_sampling(p, G, B, M)
        assert abs(got["draws"] - draws) < 1e-10 and abs(got["full"] - state[B]) < 1e-10
        assert abs(got["kept"] - float(np.arange(B + 1) @ state)) < 1e-10
        assert abs(got["completions"] - G * B * draws) < 1e-7
        for b in range(B + 1):
            assert abs(at_least(B, s, b) - after_one[b:].sum()) < 1e-10


@app.function
def test_dynamic_sampling_keeps_the_direction_of_the_gradient():
    # Two prompts, drawn with equal chance, share one softmax policy. Enumerate (prompt, group) pairs and average the
    # estimate over the kept groups only. It equals (1 - 1/G) grad J / P(kept): the same direction, a longer step.
    z, G = np.array([1.2, -0.7, 0.1]), 4
    right = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    pi, score = softmax(z), np.eye(3) - softmax(z)
    kept, total = 0.0, np.zeros(3)
    for rewards in right:
        for group in np.ndindex(*([3] * G)):
            y = list(group)
            r, chance = rewards[y], 0.5 * np.prod(pi[y])
            if r.min() != r.max():
                kept += chance
                total += chance * ((r - r.mean()) @ score[y]) / G
    grad_j = slope_of(lambda v: 0.5 * float(softmax(v)[0] + softmax(v)[1]), z)
    keep = np.mean([1.0 - p_no_signal(float(pi[0]), G), 1.0 - p_no_signal(float(pi[1]), G)])
    assert abs(kept - keep) < 1e-12
    assert np.allclose(total / kept, (1.0 - 1.0 / G) * grad_j / keep, atol=1e-8)


@app.function
def test_overlong_penalty_matches_the_paper():
    # DAPO, Eq. (13): three cases for |y| <= Lmax - Lcache, for the ramp, and -1 above Lmax. The first two are compared.
    for max_length, cache in [(768, 96), (20480, 512), (100, 100)]:
        for length in range(0, max_length + 1, max(1, max_length // 500)):
            expected = 0.0 if length <= max_length - cache else ((max_length - cache) - length) / cache
            assert abs(overlong_penalty(length, max_length, cache, 1.0) - expected) < 1e-12
            assert abs(overlong_penalty(length, max_length, cache, 0.3) - 0.3 * expected) < 1e-12
        assert abs(overlong_penalty(max_length, max_length, cache, 1.0) + 1.0) < 1e-12


@app.function
def test_the_length_signal_ignores_correctness_and_the_division_ignores_the_factor():
    lengths = (740, *other_lengths())
    # Equal correctness c in the whole group: the advantages do not depend on c, and their order is the order of length.
    for factor in (0.05, 1.0, 2.0):
        penalties = np.array([overlong_penalty(n, 768, 96, factor) for n in lengths])
        wrong, right = group_advantages(penalties), group_advantages(1.0 + penalties)
        assert np.allclose(wrong, right, atol=1e-12) and wrong[0] < 0.0 < wrong[1]
        # One penalized answer of four: after the division it gets -sqrt(3), the value of one failure among four.
        assert np.allclose(normalized_advantages(penalties), [-math.sqrt(3.0)] + [1.0 / math.sqrt(3.0)] * 3)


@app.function
def test_flip_length_matches_a_scan():
    for buffer in (32, 96, 384):
        for factor in (0.5, 1.0, 1.3, 2.0):
            below = [n for n in range(769) if 1.0 + overlong_penalty(n, 768, buffer, factor) < -1e-12]
            flip = flip_length(768, buffer, factor)
            if flip is None:
                assert not below
            else:
                assert min(below) - 1 <= flip + 1e-9 and flip < min(below)


@app.function
def test_section_2_numbers_stay_finite_on_the_slider_edges():
    for p in (0.01, 0.5, 0.99):
        for G in (2, 32):
            for B in (1, 32):
                for M in (1, 8):
                    d = dynamic_sampling(p, G, B, M)
                    assert 0.0 < d["kept"] <= B + 1e-9 and 1.0 - 1e-12 <= d["draws"] <= M
                    assert abs(binomial_pmf(M * B, d["s"]).sum() - 1.0) < 1e-9
                    assert all(math.isfinite(x) for x in gradient_gain(p, G))


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Every check is exact arithmetic or an enumeration, so no check can fail by chance.
    # Footing: a constant baseline keeps the expected gradient (sum over all answers of a softmax policy);
    # three independent draws at 0.5: all right 0.125, exactly one right 0.375.
    z, rewards = np.array([0.4, -0.3, 0.9]), np.array([1.0, 0.3, -0.5])
    pi, score = softmax(z), np.eye(3) - softmax(z)
    assert np.allclose(pi @ (rewards[:, None] * score), pi @ ((rewards - 2.0)[:, None] * score), atol=1e-12)
    assert abs(binomial_pmf(3, 0.5)[3] - 0.125) < 1e-12 and abs(binomial_pmf(3, 0.5)[1] - 0.375) < 1e-12
    # Section 1: rewards 1, 0, 0, 0 give +0.75 in the cookbook and +1.73 after the division; the factor 1 - 1/4.
    assert abs(group_advantages([1.0, 0.0, 0.0, 0.0])[0] - 0.75) < 1e-12
    assert round(float(normalized_advantages([1.0, 0.0, 0.0, 0.0])[0]), 2) == 1.73
    assert abs(gradient_gain(0.3, 4)[0] - 0.75) < 1e-12
    # Section 2: P_0 = 0.78 % at p = 0.5 and G = 8, 0.39 % for one case alone; a 50/50 mix of p = 0 and p = 1 skips all.
    assert round(100.0 * p_no_signal(0.5, 8), 2) == 0.78 and round(100.0 * 0.5**8, 2) == 0.39
    assert float(np.mean(p_no_signal(np.array([0.0, 1.0]), 8))) == 1.0
    # Section 3: wrong answers with one penalty teach length only; the division keeps -sqrt(3) for f = 1 and f = 0.05.
    lengths = (740, *other_lengths())
    pens = {f: [overlong_penalty(n, 768, 96, f) for n in lengths] for f in (1.0, 0.05)}
    assert np.any(group_advantages(pens[1.0])) and group_advantages(pens[1.0])[0] < 0.0
    assert abs(normalized_advantages(pens[1.0])[0] - normalized_advantages(pens[0.05])[0]) < 1e-12
    assert round(float(normalized_advantages(pens[0.05])[0]), 2) == -1.73
    assert abs(group_advantages(pens[1.0])[0] / group_advantages(pens[0.05])[0] - 20.0) < 1e-9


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
    # Rewards are data, a probability is a weight, counts and lengths are model. Orange marks the advantage after the
    # division by the standard deviation, and the bad zone of the skip ratio.
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # GRPO: the group mean as baseline, and groups without a signal

    A language model answers the same prompt $G$ times, and a program scores each answer.
    Group relative policy optimization (GRPO) makes the better answers of this group more likely and the worse ones less likely.
    It needs no ideal answer, and no critic: the second network that PPO trains as a baseline.
    It learns nothing from a group in which all scores are equal.

    | Where this idea lives in the repository | File |
    |---|---|
    | The lesson on post-training: SFT, DPO, GRPO and distillation | [`reinforcement_learning/post_training/README.md`](../../reinforcement_learning/post_training/README.md) |
    | The loss that turns an advantage into a gradient | [`reinforcement_learning/post_training/losses.py`](../../reinforcement_learning/post_training/losses.py) |
    | GRPO against PPO on a grid task, with the division by the standard deviation | [`reinforcement_learning/llm_agent_rl/README.md`](../../reinforcement_learning/llm_agent_rl/README.md) |
    | Policy gradient and baselines from the start | [`interactive_math/rl/06_policy_gradient.py`](../rl/06_policy_gradient.py) |
    | What the loss does with the advantage | [`interactive_math/post_training/05_policy_loss_variants.py`](05_policy_loss_variants.py) |

    | Term | Meaning |
    |---|---|
    | token | A short piece of text, the unit that the model reads and writes |
    | completion | One sampled answer $y$: a sequence of tokens |
    | log-probability | $\log \pi(y)$, the logarithm of the probability that the policy $\pi$ gives to $y$ |
    | generator | The copy of the model that samples the completions |
    | trainer | The copy of the model that gets the gradients |
    | reward $R_i$ | The score of completion $i$, often 1 for right and 0 for wrong |

    Sources: the [GRPO page](https://docs.together.ai/docs/post-training/grpo) of the Together documentation,
    the [Post-Training Cookbook](https://github.com/togethercomputer/post-training-cookbook/tree/2c14662349b2487a4f369ee4176f2729a9e989d8),
    the [GRPO paper](https://arxiv.org/abs/2402.03300) (DeepSeekMath) and the [DAPO paper](https://arxiv.org/abs/2503.14476).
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
    ## 1. The advantage: better or worse than the group

    A good baseline makes a policy gradient less noisy: it is a value to compare each reward with. PPO trains a second network for it, the critic.
    GRPO uses a cheaper source: the other answers to the same prompt.
    A reward of 1 says little on its own. If every completion gets 1, the prompt is easy, and there is nothing to learn.
    So GRPO compares each reward with the mean of its group. The mean is linear (T4), so the advantages sum to 0:

    $$A_i = R_i - \bar R, \qquad \bar R = \frac{1}{G}\sum_{j=1}^{G} R_j, \qquad \sum_i A_i = 0.$$

    The trainer then raises the log-probability of completion $i$ if $A_i > 0$, and lowers it if $A_i < 0$.
    Every token of the completion carries the same $A_i$.
    The cookbook stops here, in [`grpo/samples.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/grpo/samples.py).
    The GRPO paper also divides $A_i$ by the standard deviation of the group (section "Outcome Supervision RL with GRPO").

    Drag the four rewards sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    _reward = {"min_value": 0, "max_value": 1, "step": 0.1, "digits": 1, "color": DATA}
    reward_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\bar R &= \tfrac{1}{4}\big(\note{n1}{\tangle{r1}} + \note{n2}{\tangle{r2}}"
                r" + \note{n3}{\tangle{r3}} + \note{n4}{\tangle{r4}}\big) \\"
                r"A_1 &= \tangle{r1} - \bar R, \quad A_2 = \tangle{r2} - \bar R, \quad \dots"
                r"\end{aligned}"
            ),
            # The start values 1, 0, 1, 0 are the example of the docs page "grpo".
            parameters={f"r{_i}": {"value": float(_i % 2), **_reward} for _i in (1, 2, 3, 4)},
            notes={f"n{_i}": f"reward $R_{_i}$" for _i in (1, 2, 3, 4)},
            theme="light",
        )
    )
    return (reward_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, reward_widget):
    _names = ["r1", "r2", "r3", "r4"]
    _r = [float(reward_widget.values[_n]) for _n in _names]
    _r0 = [float(reward_widget.committed_values[_n]) for _n in _names]
    _c = ["#1", "#2", "#3", "#4"]
    _kinds = ["A = R − mean", "divided by the std"]
    _mean = sum(_r) / 4.0
    reward_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 40, marginTop: 28,
            x: { label: "completion" },
            y: { domain: [0, 1.05], grid: true, label: "reward R" },
            marks: [
                Plot.barY(rows, { x: "c", y: "v", fill: "#147a68", fillOpacity: 0.8, insetLeft: 8, insetRight: 8 }),
                Plot.tickY(before, { x: "c", y: "v", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 2 }),
                Plot.ruleY([0]),
                Plot.ruleY([mean], { stroke: "#222222", strokeWidth: 2 }),
                Plot.text([mean], { y: (d) => d, text: () => "group mean", frameAnchor: "right", dy: -8, fill: "#222222",
                                    stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={"rows": [{"c": _a, "v": _b} for _a, _b in zip(_c, _r)],
                   "before": [{"c": _a, "v": _b} for _a, _b in zip(_c, _r0)], "mean": _mean},
        width=270,
        height=270,
    )
    _bars, _ghost = [], []
    for _kind, _rule in zip(_kinds, (group_advantages, normalized_advantages)):
        _bars += [{"c": _a, "kind": _kind, "v": float(_b)} for _a, _b in zip(_c, _rule(_r))]
        _ghost += [{"c": _a, "kind": _kind, "v": float(_b)} for _a, _b in zip(_c, _rule(_r0))]
    advantage_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 40, marginTop: 10,
            color: { legend: true, domain: kinds, range: ["#246bce", "#b45b1b"] },
            fx: { label: "completion", axis: "bottom" },
            x: { domain: kinds, axis: null },
            y: { domain: [-1.8, 1.8], grid: true, label: "advantage" },
            marks: [
                Plot.barY(rows, { fx: "c", x: "kind", y: "v", fill: "kind" }),
                Plot.tickY(before, { fx: "c", x: "kind", y: "v", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _bars, "before": _ghost, "kinds": _kinds},
        width=430,
        height=270,
    )
    mo.vstack(
        [
            reward_widget,
            mo.hstack([reward_plot, advantage_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the four rewards (teal) and the group mean (dark line).
                Right: the advantage of each completion. Blue follows the cookbook, orange follows the paper.
                While you drag, the dashed gray ticks keep the values from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, reward_widget):
    _r = [float(reward_widget.values[_n]) for _n in ("r1", "r2", "r3", "r4")]
    _a, _z = group_advantages(_r), normalized_advantages(_r)
    _list = lambda _v: ",\\ ".join(f"{_x:+.2f}" for _x in _v)
    _rare, _common = binary_advantages(1, 8), binary_advantages(7, 8)
    if np.any(_a):
        _text = (rf"The mean is $\bar R = {np.mean(_r):.3f}$, and the advantages are $[{_list(_a)}]$. They add up to ${abs(_a.sum()):.1f}$. "
                 rf"The standard deviation is ${np.std(_r):.3f}$. After the division by it, the advantages are $[{_list(_z)}]$.")
    else:
        _text = (rf"All rewards equal ${np.mean(_r):.2f}$, so every advantage is 0. "
                 "This group carries no signal. The cookbook skips it, and the division by the standard deviation would be $0/0$.")
    mo.md(rf"""
    **Analogy.** A teacher grades on a curve. A score of 80 is good if the class average is 60, and poor if it is 95.
    The same score pushes a student up in one class and down in another.

    **Do.** Predict first, then drag to check:

    1. Set the rewards to 1, 0, 0, 0. Which bar grows more, blue or orange?
    2. Set all four rewards to 1. What does the model learn from this perfect group?
    3. Start from 1, 0, 1, 0 and lower both right answers to 0.5. Which of the two colors notices the new scale?

    **Observe.** {_text}

    The cookbook keeps the scale of the reward, so a reward in $[0, 1]$ gives advantages between $-1$ and $1$.
    The division removes the scale and makes rare successes loud.
    With one right answer of eight, the right answer gets ${_rare[0][0]:.3f}$ without the division and ${_rare[1][0]:.3f}$ with it.
    With seven right answers of eight, it gets ${_common[0][0]:.3f}$ and ${_common[1][0]:.3f}$.

    The mean $\bar R$ holds $R_i$ itself, so a completion competes partly against its own score.
    This shrinks the expected gradient but keeps its direction:

    $$\mathbb E\Big[\frac1G\sum_i (R_i - \bar R)\,\nabla\log\pi(y_i)\Big] = \Big(1 - \frac1G\Big)\nabla J, \qquad J = \mathbb E_{{y\sim\pi}}[R(y)].$$

    For this group of four the factor is ${1 - 1 / 4:.2f}$. The first derivation below shows why.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_advantage = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_advantage])
    return (check_advantage,)


@app.cell(hide_code=True)
def _(check_advantage, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_advantage.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Groups without a signal, and the price of more draws

    Section 1 has one weak spot. A group whose rewards all tie gets only zero advantages, and it teaches nothing.
    How often does that happen? Let each completion be right with probability $p$, independent of the others.
    All $G$ rewards are equal if every completion is right, or if every completion is wrong.
    Independent chances multiply (T3), and the two cases exclude each other:

    $$P_0 = P(\text{no signal}) = p^G + (1-p)^G.$$

    The cookbook logs the measured share of such groups as `zero_variance_skip_ratio`.
    The [monitoring page](https://docs.together.ai/docs/post-training/monitoring) calls a value under 30 % healthy.
    A value that stays above 50 % means that the task is too easy or too hard for the model.

    Dynamic sampling fights the loss: the loop draws a new batch of prompts until $B$ groups have a signal.
    A cap limits the number of draws. The idea comes from the DAPO paper, section 3.2.
    The loop is in [`grpo/batching.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/grpo/batching.py).
    The start values below are those of the [GSM8K recipe](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/recipes/grpo/gsm8k.py).
    The success probability $p$ is ours.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    _s = recipe()
    signal_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"P_0 &= \note{np}{\tangle{p}}^{\,\tangle{G}} + \big(1 - \tangle{p}\big)^{\note{nG}{\tangle{G}}} \\[6pt]"
                r"\text{draw } &\note{nB}{\tangle{B}}\ \text{ prompts, at most } \note{nM}{\tangle{M}}\ \text{ times}"
                r"\end{aligned}"
            ),
            parameters={
                "p": {"value": 0.08, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "G": {"value": _s["G"], "min_value": 2, "max_value": 32, "step": 1, "digits": 0, "color": MODEL},
                "B": {"value": _s["B"], "min_value": 1, "max_value": 32, "step": 1, "digits": 0, "color": MODEL},
                "M": {"value": _s["M"], "min_value": 1, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "np": "chance of a right completion",
                "nG": "completions in a group",
                "nB": "batch size: groups wanted",
                "nM": "cap on the draws",
            },
            theme="light",
        )
    )
    return (signal_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, signal_widget):
    _v, _v0 = signal_widget.values, signal_widget.committed_values
    _p, _G, _B, _M = float(_v["p"]), int(_v["G"]), int(_v["B"]), int(_v["M"])
    _p0, _G0, _B0, _M0 = float(_v0["p"]), int(_v0["G"]), int(_v0["B"]), int(_v0["M"])
    _grid = np.linspace(0.0, 1.0, 201)
    _lim = skip_limits()
    skip_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 26, marginBottom: 40, marginLeft: 46,
            x: { domain: [0, 1], label: "success probability p" },
            y: { domain: [0, 1], grid: true, percent: false, tickFormat: ".0%", label: "groups without a signal" },
            marks: [
                Plot.rect([{}], { x1: 0, x2: 1, y1: 0, y2: healthy, fill: "#147a68", fillOpacity: 0.10 }),
                Plot.rect([{}], { x1: 0, x2: 1, y1: problem, y2: 1, fill: "#b45b1b", fillOpacity: 0.10 }),
                Plot.text([{ x: 0.5, y: 0.93, t: "too hard (left) or too easy (right)" }], { x: "x", y: "y", text: "t", fill: "#b45b1b" }),
                Plot.text([{ x: 0.5, y: 0.25, t: "healthy" }], { x: "x", y: "y", text: "t", fill: "#147a68" }),
                Plot.line(before, { x: "p", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "p", y: "v", stroke: "#a23b78", strokeWidth: 2.5 }),
                Plot.dot(point, { x: "p", y: "v", fill: "#a23b78", r: 6 }),
            ],
        })
        """,
        variables={
            "rows": [{"p": float(_x), "v": float(_y)} for _x, _y in zip(_grid, p_no_signal(_grid, _G))],
            "before": [{"p": float(_x), "v": float(_y)} for _x, _y in zip(_grid, p_no_signal(_grid, _G0))],
            "point": [{"p": _p, "v": p_no_signal(_p, _G)}], "healthy": _lim["healthy"], "problem": _lim["problem"],
        },
        width=350,
        height=300,
    )
    _s, _s0 = 1.0 - p_no_signal(_p, _G), 1.0 - p_no_signal(_p0, _G0)
    _tail = lambda _n, _q, _top: [{"b": _b, "v": at_least(_n, _q, _b)} for _b in range(_top + 1)]
    _names = ["after one draw at most" if _M == 1 else f"after at most {_M} draws", "after one draw"]
    _rows = [{**_d, "curve": _names[0]} for _d in _tail(_M * _B, _s, _B)]
    _rows += [{**_d, "curve": _names[1]} for _d in _tail(_B, _s, _B)]
    yield_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            color: { legend: true, domain: names, range: ["#246bce", "#b45b1b"] },
            x: { domain: [0, B], label: "wanted groups b", tickFormat: "d" },
            y: { domain: [0, 1], grid: true, ticks: 5, tickFormat: ".0%", label: "chance to keep at least b groups" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "b", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows.filter(d => d.curve === names[0]), { x: "b", y: "v", stroke: "#246bce", strokeWidth: 4 }),
                Plot.line(rows.filter(d => d.curve === names[1]), { x: "b", y: "v", stroke: "#b45b1b", strokeWidth: 1.8 }),
                Plot.dot(rows, { x: "b", y: "v", fill: "curve", r: 2.5 }),
            ],
        })
        """,
        variables={"rows": _rows, "names": _names, "B": _B,
                   "before": [_d for _d in _tail(_M0 * _B0, _s0, _B0) if _d["b"] <= _B]},
        width=360,
        height=300,
    )
    mo.vstack(
        [
            signal_widget,
            mo.hstack([skip_plot, yield_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: $P_0$ over $p$ for your $G$. The dot marks your $p$.
                Right: the chance that a step trains on at least $b$ groups. Orange is one draw, blue goes up to the cap.
                While you drag, the dashed gray curves keep $P_0$ and the blue curve from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, signal_widget):
    _v, _lim = signal_widget.values, skip_limits()
    _p, _G, _B, _M = float(_v["p"]), int(_v["G"]), int(_v["B"]), int(_v["M"])
    _skip, _d, _gain = p_no_signal(_p, _G), dynamic_sampling(_p, _G, _B, _M), gradient_gain(_p, _G)
    _healthy, _under = p_range_below(_lim["healthy"], _G), p_range_below(_lim["problem"], _G)
    if _healthy is None:
        _zones = rf"With $G = {_G}$ no $p$ is healthy. Even at $p = 0.5$ the share is {100 * p_no_signal(0.5, _G):.0f} %."
    else:
        _zones = (rf"With $G = {_G}$ the share stays under {100 * _lim['healthy']:.0f} % for $p$ from {_healthy[0]:.3f} to {_healthy[1]:.3f}. "
                  rf"It exceeds {100 * _lim['problem']:.0f} % for $p$ below {_under[0]:.3f} and above {_under[1]:.3f}.")
    _state = ("This is healthy" if _skip < _lim["healthy"] else
              "This is the sign of a wrong difficulty" if _skip > _lim["problem"] else "This lies between the two limits")
    _cause = "all wrong" if _p < 0.5 else "all right"
    _part = (1.0 - _p) ** _G if _p < 0.5 else _p**_G
    mo.md(rf"""
    **Analogy.** A survey with one question teaches nothing if everybody gives the same answer.
    You can ask more people per street, or walk to more streets. Both take time, and the silent streets cost as much as the others.

    **Do.** Predict first, then drag to check:

    1. Drag $p$ to 0.5. Which share of the groups is wasted there?
    2. Set $p = 0.08$ and raise $G$ from 8 to 16. Does the share of groups without a signal halve?
    3. Set $p = 0.02$, $G = 8$ and $B = 16$. Which cap fills the batch at least half of the time?

    **Observe.** Now $P_0 = {100 * _skip:.1f}$ %, and the part "{_cause}" makes up {100 * _part / _skip:.0f} % of it. {_state}.
    {_zones}

    | Expected for one step | One draw | Up to {_M} {"draw" if _M == 1 else "draws"} |
    |---|---|---|
    | trained groups, of {_B} wanted | {_d["one"]:.2f} | {_d["kept"]:.2f} |
    | chance of a full batch | {100 * at_least(_B, _d["s"], _B):.1f} % | {100 * _d["full"]:.1f} % |
    | draws | 1 | {_d["draws"]:.2f} |
    | sampled completions | {_G * _B} | {_d["completions"]:.0f} |
    | sampled completions for each trained group | {_G / _d["s"]:.1f} | {_d["completions"] / _d["kept"]:.1f} |

    A full draw costs $G \cdot B$ completions, also when the loop needs only one more group.
    The [GRPO page](https://docs.together.ai/docs/post-training/grpo) warns that skipped groups are billed, too.

    For this prompt the mean group gradient is $1 - 1/G = {_gain[0]:.3f}$ times $\nabla p$.
    With the division by the standard deviation, it is ${_gain[1]:.2f}$ times $\nabla p$.
    The second factor changes with $p$, so the division gives some prompts more weight than others.

    A real batch mixes easy and hard prompts, and the curve bends upward everywhere.
    So a mix wastes at least as many groups as its mean $p$ predicts.
    The log separates the two causes: `identical_nonzero_reward_skip_ratio` counts only the groups with equal rewards that are not zero.
    In the grid task of [`reinforcement_learning/llm_agent_rl/README.md`](../../reinforcement_learning/llm_agent_rl/README.md), over 90 % of the late groups tie, because the policy has solved the task.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_signal = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_signal])
    return (check_signal,)


@app.cell(hide_code=True)
def _(check_signal, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_signal.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The length penalty: a second signal with its own lesson

    Sections 1 and 2 use one reward: right or wrong. But generation stops at a limit of $L_{max}$ tokens.
    A cut answer has no final result, so the model must learn to finish in time. A second term in the reward can teach that.
    The cookbook adds a penalty that grows over the last $b$ tokens before the limit, the buffer:

    $$P(\ell) = \min\Big(-\frac{\ell - (L_{max} - b)}{b}\, f,\ 0\Big), \qquad R = R_{correct} + P(\ell).$$

    The code is in [`overlong.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/overlong.py).
    For $f = 1$ and $\ell \le L_{max}$, it is the soft overlong punishment of the DAPO paper, section 3.4, Eq. (13).
    The penalty is on by default, with $b = L_{max}/8$ and $f = 1$.

    The two terms add, and the mean is linear (T4). So the advantage splits into a correctness part and a length part.
    Take one group of four completions whose correctness is equal: all wrong, or all right.
    Without the penalty this group has no signal.
    You drag the length of completion 1. The other three have 250, 400 and 610 tokens.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    _s = recipe()
    length_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"P(\ell) = \min\Big(-\frac{\note{nl}{\tangle{len}} - (" + str(_s["max_length"]) + r" - \tangle{buf})}"
                r"{\note{nb}{\tangle{buf}}} \cdot \note{nf}{\tangle{fac}},\ 0\Big)"
            ),
            parameters={
                "len": {"value": 740, "min_value": 10, "max_value": _s["max_length"], "step": 2, "digits": 0, "color": DATA},
                "buf": {"value": _s["buffer"], "min_value": 16, "max_value": 512, "step": 8, "digits": 0, "color": MODEL},
                "fac": {"value": _s["factor"], "min_value": 0, "max_value": 2, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={
                "nl": r"$\ell$: tokens of completion 1",
                "nb": "$b$: buffer before the limit",
                "nf": "$f$: strength, 0 turns it off",
            },
            theme="light",
        )
    )
    return (length_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, length_widget, mo):
    _max = recipe()["max_length"]
    _v, _v0 = length_widget.values, length_widget.committed_values
    _pen = lambda _w, _n: overlong_penalty(_n, _max, int(_w["buf"]), float(_w["fac"]))
    _lengths, _lengths0 = [int(_v["len"]), *other_lengths()], [int(_v0["len"]), *other_lengths()]
    _grid = sorted({*range(0, _max + 1, 8), _max - int(_v["buf"]), _max - int(_v0["buf"])})
    _c = ["#1", "#2", "#3", "#4"]
    ramp_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 26, marginBottom: 40, marginLeft: 46,
            x: { domain: [0, max], label: "length in tokens" },
            y: { domain: [-2.05, 0.15], grid: true, label: "penalty P" },
            marks: [
                Plot.rect([{}], { x1: max - buf, x2: max, y1: -2.05, y2: 0.15, fill: "#6f5cbd", fillOpacity: 0.12 }),
                Plot.line(before, { x: "n", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "n", y: "v", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(points, { x: "n", y: "v", fill: (d) => d.c === "#1" ? "#147a68" : "white", stroke: "#147a68", strokeWidth: 2, r: 5 }),
                Plot.text(points, { x: "n", y: "v", text: "c", dx: -14, dy: 13, fill: "#147a68" }),
            ],
        })
        """,
        variables={
            "rows": [{"n": _n, "v": _pen(_v, _n)} for _n in _grid],
            "before": [{"n": _n, "v": _pen(_v0, _n)} for _n in _grid],
            "points": [{"n": _n, "v": _pen(_v, _n), "c": _k} for _n, _k in zip(_lengths, _c)],
            "max": _max, "buf": int(_v["buf"]),
        },
        width=350,
        height=290,
    )
    _kinds = ["A = R − mean", "divided by the std"]
    _bars, _ghost = [], []
    for _kind, _rule in zip(_kinds, (group_advantages, normalized_advantages)):
        _bars += [{"c": _k, "kind": _kind, "v": float(_x)} for _k, _x in zip(_c, _rule([_pen(_v, _n) for _n in _lengths]))]
        _ghost += [{"c": _k, "kind": _kind, "v": float(_x)} for _k, _x in zip(_c, _rule([_pen(_v0, _n) for _n in _lengths0]))]
    length_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 40, marginTop: 10,
            color: { legend: true, domain: kinds, range: ["#246bce", "#b45b1b"] },
            fx: { label: "completion", axis: "bottom" },
            x: { domain: kinds, axis: null },
            y: { domain: [-1.8, 1.8], grid: true, label: "advantage" },
            marks: [
                Plot.barY(rows, { fx: "c", x: "kind", y: "v", fill: "kind" }),
                Plot.tickY(before, { fx: "c", x: "kind", y: "v", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _bars, "before": _ghost, "kinds": _kinds},
        width=360,
        height=290,
    )
    mo.vstack(
        [
            length_widget,
            mo.hstack([ramp_plot, length_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the penalty over the length (blue), the buffer (purple band) and the four completions (teal dots).
                Right: the advantages of the same group. They are equal for "all wrong" and "all right".
                While you drag, the dashed gray marks keep the values from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(length_widget, mo):
    _max, _v = recipe()["max_length"], length_widget.values
    _buf, _fac = int(_v["buf"]), float(_v["fac"])
    _lengths = [int(_v["len"]), *other_lengths()]
    _pen = [overlong_penalty(_n, _max, _buf, _fac) for _n in _lengths]
    _adv, _norm = group_advantages(_pen), normalized_advantages(_pen)
    _rows = "\n    ".join(
        f"| {_i + 1} | {_n} | {_q:+.3f} | {_q:+.3f} | {1 + _q:+.3f} | {_a + 0.0:+.3f} | {_z + 0.0:+.2f} |"
        for _i, (_n, _q, _a, _z) in enumerate(zip(_lengths, (_x + 0.0 for _x in _pen), _adv, _norm)))
    if np.any(_adv):
        _hit = sum(_q < 0.0 for _q in _pen)
        _text = (f"The penalty hits {_hit} of 4 completions, so the group now has a signal. "
                 "The advantages rank the answers by length. Not one of them says which answer is right.")
    else:
        _text = "No penalty separates the rewards, so this group has no signal and the cookbook skips it."
    _flip = flip_length(_max, _buf, _fac)
    if _flip is None:
        _order = (rf"With $f = {_fac:.2f}$ a right answer never scores below a short wrong answer. "
                  + ("At the limit the two are equal." if abs(_fac - 1.0) < 1e-9 else ""))
    else:
        _order = (rf"With $f = {_fac:.2f}$ a right answer longer than {_flip:.0f} tokens scores below a short wrong answer. "
                  "The length signal then beats correctness.")
    mo.md(rf"""
    **Analogy.** A quiz gives a minus point for each late sheet.
    If nobody knows the answer, the only thing the class can learn is to hand in earlier.

    **Do.** Predict first, then drag to check:

    1. Drag $\ell$ up from 500 tokens. At which length does the group get its first signal?
    2. Set $\ell = 740$ and $f = 0.05$. How large is the blue bar now, and how large is the orange one?
    3. Set $f = 2$. From which length on does a right answer score below a short wrong one?

    **Observe.** {_text}

    | Completion | Tokens | $P$ | $R$ if all are wrong | $R$ if all are right | $A$ | $A$ / std |
    |---|---|---|---|---|---|---|
    {_rows}

    {_order}

    Rewards add up, and so do the advantages of the cookbook: one part for correctness, one part for length.
    The factor $f$ sets the size of the length part. A division by the standard deviation cancels $f$ in a group like this one.

    In a log, read the skip ratio together with `overlong_penalized_ratio` and `mean_overlong_penalty`.
    A low skip ratio is no success if length makes the difference.
    The monitoring page adds one more sign: `reward_mean` below `accuracy` means that the penalty lowers the reward.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_length = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_length])
    return (check_length,)


@app.cell(hide_code=True)
def _(check_length, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_length.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _table = "\n            ".join(
        "| {} | {} |".format(_k, " | ".join(f"{_x:+.3f}" for _pair in binary_advantages(_k, 8) for _x in _pair)) for _k in range(1, 8))
    _gain = "\n            ".join(
        f"| {_p:.2f} | {gradient_gain(_p, 8)[0]:.3f} | {gradient_gain(_p, 8)[1]:.3f} |" for _p in (0.01, 0.05, 0.2, 0.5, 0.8, 0.95))
    mo.accordion(
        {
            "Derivation: the group mean shrinks the gradient by 1 - 1/G": mo.md(r"""
            Why look at the expected gradient? A baseline is safe only if the mean step still points uphill.
            The goal is the mean reward $J(\theta) = \sum_y \pi_\theta(y) R(y)$ of one prompt.
            The generator and the trainer hold the same weights here, so no importance ratio appears.
            Write $s_i = \nabla_\theta \log \pi_\theta(y_i)$ for the score of completion $i$. Two facts hold:

            1. $\mathbb E[s_i] = \sum_y \pi(y)\,\nabla\log\pi(y) = \nabla \sum_y \pi(y) = 0$ (T2, then T1).
            2. $\mathbb E[R_i\, s_i] = \sum_y R(y)\,\nabla \pi(y) = \nabla J$ (T2).

            Why split the group mean? Only the own reward depends on $y_i$.
            Split the group mean into the own reward and the others: $\bar R = \frac1G R_i + \frac1G \sum_{j \ne i} R_j$.
            The other completions are independent of $y_i$ (T3), so $\mathbb E[R_j s_i] = \mathbb E[R_j]\,\mathbb E[s_i] = 0$. Then

            $$\mathbb E[(R_i - \bar R)\, s_i] = \nabla J - \frac1G \nabla J = \Big(1 - \frac1G\Big)\nabla J.$$

            The average over $i$ keeps this value. The result holds for every reward, not only for 0 and 1.
            A baseline from the $G - 1$ other rewards gives $\nabla J$ itself, because
            $R_i - \frac{1}{G-1}\sum_{j\ne i} R_j = \frac{G}{G-1}(R_i - \bar R)$.
            So the shrinkage is a constant factor on the step, and the learning rate absorbs it.
            `test_group_mean_shrinks_the_gradient_by_one_over_G` lists all groups of a three-answer policy.
            It compares the mean with finite differences of $J$.
            """),
            "Derivation: what the division by the standard deviation changes": mo.md(rf"""
            Why binary rewards? Then the mean and the standard deviation of a group have closed forms.
            Let $k$ of $G$ rewards be 1 and the others 0, and write $q = k/G$.
            The mean is $q$, and the mean of the squares is also $q$. So the variance is $q - q^2 = q(1-q)$.
            Without the division, a right answer gets $1 - q$ and a wrong one $-q$.
            With it, a right answer gets $\sqrt{{(1-q)/q}}$ and a wrong one $-\sqrt{{q/(1-q)}}$. For $G = 8$:

            | $k$ | right, $1 - q$ | wrong, $-q$ | right, divided | wrong, divided |
            |---|---|---|---|---|
            {_table}

            Why look at the mean gradient again? The division changes the size of each advantage, so it can change the step.
            The effect on the mean gradient follows from two conditional means.
            The right answers have the total probability $p$, so $\mathbb E[s \mid \text{{right}}] = \nabla p / p$.
            The wrong ones have $1 - p$, so $\mathbb E[s \mid \text{{wrong}}] = -\nabla p/(1-p)$.
            Scale the centered advantages by a factor $c(q)$. A group with $k$ right answers then gives on average

            $$q(1-q)\,c\,\frac{{\nabla p}}{{p}} + (1-q)\,q\,c\,\frac{{\nabla p}}{{1-p}} = \frac{{q(1-q)\,c(q)}}{{p(1-p)}}\,\nabla p.$$

            For $c = 1$ use $\mathbb E[q(1-q)] = (1 - \frac1G)\,p(1-p)$: the factor $1 - \frac1G$ of section 1.
            For $c = 1/\sqrt{{q(1-q)}}$ the factor is $\mathbb E[\sqrt{{q(1-q)}}\,]/(p(1-p))$. For $G = 8$:

            | $p$ | factor without the division | factor with the division |
            |---|---|---|
            {_gain}

            For $p \to 0$ the second factor goes to $\sqrt{{G-1}}$. So the division favors prompts that are almost always wrong or right.
            The direction stays $\nabla p$ for one prompt with binary rewards. Across prompts, the weights change, and so does the goal.
            With partial credit, the division can also turn the mean gradient of a single prompt.
            Tests: `test_binary_advantages_match_an_explicit_group`, `test_gradient_gain_matches_an_enumeration_of_groups`.
            Source of the division: the [GRPO paper](https://arxiv.org/abs/2402.03300), page 14. Source of the choice without it: the [GRPO page](https://docs.together.ai/docs/post-training/grpo).
            """),
            "Derivation: groups without a signal": mo.md(r"""
            Why $p^G$? Independent chances multiply (T3), so all $G$ answers are right with the chance $p^G$.
            The events "all right" and "all wrong" exclude each other, so their probabilities add: $P_0 = p^G + (1-p)^G$.
            The slope $G\,[p^{G-1} - (1-p)^{G-1}]$ is zero at $p = \frac12$ and negative before it.
            So the minimum is $P_0(\tfrac12) = 2^{1-G}$: 50 % for $G = 2$, 25 % for $G = 3$.
            A limit on $P_0$ gives an interval of $p$ around $\frac12$. The code finds its edges by bisection.

            Why the second derivative? Real batches mix prompts, and the bend of $P_0$ decides how a mix behaves.
            The second derivative $G(G-1)\,[p^{G-2} + (1-p)^{G-2}]$ is positive, so $P_0$ is convex in $p$.
            Jensen's inequality then gives $\mathbb E[P_0(p)] \ge P_0(\mathbb E[p])$ for prompts of different difficulty.
            The extreme case has half of the prompts at $p = 0$ and half at $p = 1$.
            Its accuracy is 50 %, and the loop skips every group.
            Tests: `test_no_signal_probability_matches_all_outcomes`, `test_p_range_matches_a_scan`,
            `test_mixed_prompts_skip_at_least_as_many_groups`.
            """),
            "Derivation: dynamic sampling": mo.md(r"""
            Why a binomial? Each group has a signal with the same probability $s = 1 - P_0$, independent of the others.
            Among $n$ such groups, the number of keepers is binomial:

            $$P(N_n \ge b) = \sum_{k \ge b} \binom{n}{k} s^k (1-s)^{n-k}.$$

            Draw $m + 1$ happens if the first $m$ draws kept fewer than $B$ groups. With the cap $M$ this gives

            $$\mathbb E[\text{draws}] = \sum_{m=0}^{M-1} P(N_{mB} < B), \qquad \mathbb E[\text{trained}] = \mathbb E[\min(N_{MB}, B)].$$

            The generator samples a complete batch for each draw, so the cost is $G \cdot B \cdot \mathbb E[\text{draws}]$ completions.

            Why check the direction? A loop that drops groups could bias the step.
            Dynamic sampling does not turn the gradient. A skipped group has only zero advantages, so it adds nothing to the mean.
            The mean over kept groups is therefore the mean over all groups, divided by the probability $\bar s$ to keep one:

            $$\mathbb E[\hat g \mid \text{kept}] = \frac{1 - 1/G}{\bar s}\, \nabla J.$$

            The step gets longer and the direction stays, also for a mix of prompts.
            Here $J$ is the mean of the complete reward. If a length penalty is on, $J$ contains it.
            Tests: `test_dynamic_sampling_matches_a_chain_over_groups`, `test_dynamic_sampling_keeps_the_direction_of_the_gradient`.
            """),
            "Derivation: the length penalty": mo.md(r"""
            Why look at the two ends of the ramp? They show where the penalty starts and how deep it goes.
            The ramp starts at $\ell = L_{max} - b$ with $P = 0$ and reaches $P = -f$ at $\ell = L_{max}$.
            DAPO, Eq. (13), uses $f = 1$ and stays at $-1$ above $L_{max}$. The cookbook formula has no such floor.
            The sampler stops at `max_sample_tokens`, but a long prompt can leave a smaller budget.
            Then $\ell$ can exceed $L_{max}$, and $P$ falls below $-f$.
            In the [multi-turn loop](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/grpo/episode.py) only episodes that ran out of length get the penalty.

            Why split the advantage? The group mean is linear (T4), so $A_i = (R^{correct}_i - \bar R^{correct}) + (P_i - \bar P)$.
            With equal correctness the first part is zero. What remains depends on length alone.
            Multiply all $P_i$ by $f$: the numerator and the standard deviation both grow by $f$, and their quotient stays.
            For one penalized answer of four, the quotient is $-\sqrt{3}$ for every $f > 0$.

            A right answer falls to the reward 0 if $1 - f\,(\ell - L_{max} + b)/b = 0$, thus at $\ell = L_{max} - b + b/f$.
            For $f \le 1$ this length is not below the limit.
            Tests: `test_overlong_penalty_matches_the_paper`, `test_flip_length_matches_a_scan`,
            `test_the_length_signal_ignores_correctness_and_the_division_ignores_the_factor`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    _expected = p_no_signal(_c["p"], _c["G"])
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** You count all sampled completions of a run: {100 * _c["p"]:.0f} % are right. The group size is {_c["G"]}.
            The log shows a `zero_variance_skip_ratio` of {_c["skip"]:.2f}. Is this run healthy, and what does it learn?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The ratio looks healthy, but the run is not. With right and wrong alone, $P_0 = {_expected:.2f}$ at $p = {_c["p"]:.2f}$.
                    Prompts of different difficulty only raise this value, because $P_0$ is convex in $p$.
                    So correctness cannot explain {_c["skip"]:.2f}. Another part of the reward separates the answers.
                    The length penalty is the first suspect: check `overlong_penalized_ratio`.
                    In a group of wrong answers, it teaches the model to write less, and nothing about the task.
                    Use easier prompts or a stronger model, or give the answers more tokens.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the number did not come, reread section 2 and the derivation of groups without a signal.
            If the cause did not come, reread section 3.
            Then read the metric table of the [monitoring page](https://docs.together.ai/docs/post-training/monitoring).
            The next step is [`05_policy_loss_variants.py`](05_policy_loss_variants.py): what the loss does with each advantage.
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
