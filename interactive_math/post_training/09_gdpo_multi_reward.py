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
    import itertools
    import math

    import numpy as np


@app.function
def zscore(x, ddof=1):
    """(x - mean) / std along the last axis, with the sample std (ddof 1) as torch.std in the upstream code.

    A constant row gives zeros: such a group carries no signal. No epsilon, so the toy numbers of the paper come out exact.
    """
    x = np.asarray(x, dtype=float)
    centered = x - x.mean(axis=-1, keepdims=True)
    spread = x.std(axis=-1, ddof=ddof, keepdims=True)
    out = np.zeros_like(centered)
    np.divide(centered, spread, out=out, where=spread > 1e-12)
    return out


@app.function
def grpo_advantages(rewards, weights=None):
    """GRPO with several rewards, Eq. 1 and Eq. 2 of the GDPO paper: sum the weighted rewards, then one group z-score.

    rewards has the shape (..., G, n): G rollouts of one group, n rewards each. Returns (..., G).
    """
    r = np.asarray(rewards, dtype=float)
    w = np.ones(r.shape[-1]) if weights is None else np.asarray(weights, dtype=float)
    return zscore(r @ w)


@app.function
def gdpo_advantages(rewards, weights=None, batch_norm=True):
    """GDPO, Eq. 4 to Eq. 7: a group z-score for each reward, the weighted sum, then one z-score over the batch.

    rewards has the shape (G, n) for one group or (..., B, G, n) for a batch of B groups. Eq. 6 runs over the last two
    axes (all rollouts of the batch). With batch_norm=False the function stops after Eq. 7 ("GDPO w/o BN").
    """
    r = np.asarray(rewards, dtype=float)
    w = np.ones(r.shape[-1]) if weights is None else np.asarray(weights, dtype=float)
    per_reward = np.swapaxes(zscore(np.swapaxes(r, -1, -2)), -1, -2)  # z-score over G, for each reward
    total = per_reward @ w
    if not batch_norm:
        return total
    axes = (-2, -1) if total.ndim >= 2 else (-1,)
    mean = total.mean(axis=axes, keepdims=True)
    count = np.prod([total.shape[a] for a in axes])
    spread = np.sqrt(((total - mean) ** 2).sum(axis=axes, keepdims=True) / max(count - 1, 1))
    out = np.zeros_like(total)
    np.divide(total - mean, spread, out=out, where=spread > 1e-12)
    return out


@app.function
def effective_weights(rewards, weights=None):
    """The weight w_k / s_k that GDPO (before Eq. 6) gives reward k in one group: s_k is its sample std in the group.

    GDPO w/o BN equals "sum the rewards with these weights, then subtract the group mean". A constant reward gets 0.
    """
    r = np.asarray(rewards, dtype=float)
    w = np.ones(r.shape[-1]) if weights is None else np.asarray(weights, dtype=float)
    spread = r.std(axis=-2, ddof=1)
    out = np.zeros_like(spread)
    np.divide(w * np.ones_like(spread), spread, out=out, where=spread > 1e-12)
    return out


@app.function
def distinct_patterns(G, n, rule):
    """Number of distinct advantage patterns over all groups of G rollouts with n binary rewards (Figure 3 of the paper).

    A group is a multiset of reward tuples. Two groups count as one if their sorted advantages agree to 6 decimals.
    """
    tuples = list(itertools.product((0.0, 1.0), repeat=n))
    seen = set()
    for group in itertools.combinations_with_replacement(tuples, G):
        seen.add(tuple(np.round(np.sort(rule(np.array(group))), 6) + 0.0))
    return len(seen)


@app.function
def figure3_paper():
    """Counts read from Figure 3 of the paper, 2 binary rewards, G = 2 ... 8 rollouts (arXiv 2601.05242 v1)."""
    return {"G": [2, 3, 4, 5, 6, 7, 8], "grpo": [2, 4, 7, 11, 16, 22, 29], "gdpo": [3, 6, 14, 26, 38, 59, 81]}


@app.function
def speed_group():
    """The fixed group of section 2: six rollouts of a robot arm at six speeds s, and their two binary rewards.

    success: the hand reached the target in time; limit: no joint broke the speed limit (s <= 0.6).
    """
    s = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    success = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    limit = (s <= 0.6 + 1e-9).astype(float)
    return s, success, limit


@app.function
def group_rewards(scale_exp):
    """(G, 3) rewards of the section-2 group: success, limit, efficiency 10^e (1 - s^2)."""
    s, success, limit = speed_group()
    return np.stack([success, limit, 10.0**scale_exp * (1.0 - s**2)], axis=-1)


@app.function
def toy_task():
    """The task of section 3: speeds, prompt difficulties, the speed limit and the width of the success ramp."""
    return {"speeds": np.linspace(0.0, 1.0, 6), "difficulty": np.linspace(0.2, 0.8, 7), "limit": 0.6, "ramp": 0.06}


@app.function
def p_success(s, d):
    """Chance that a rollout at speed s solves a task of difficulty d: a logistic ramp around s = d."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(s, dtype=float) - d) / toy_task()["ramp"]))


@app.function
def softmax(z):
    """Probabilities of a categorical policy with the logits z, along the last axis."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


@app.function
def task_rewards(s, hit, scale_exp, threshold):
    """(..., 3) rewards: success (0 or 1), limit (0 or 1), efficiency 10^e (1 - s^2).

    Eq. 8 of the paper: with threshold 1 the efficiency reward counts only for a rollout with success >= 1, else it is 0.
    """
    task = toy_task()
    limit = (s <= task["limit"] + 1e-9).astype(float)
    eff = 10.0**scale_exp * (1.0 - s**2)
    eff = np.where(hit >= threshold, eff, 0.0)
    return np.stack([hit, limit, eff], axis=-1)


@app.function
def expected_scores(pi):
    """Exact success chance, limit share and mean speed of the policy pi (over the difficulty grid)."""
    task = toy_task()
    s = task["speeds"]
    ps = p_success(s[:, None], task["difficulty"][None, :]).mean(axis=1)
    return {"success": pi @ ps, "limit": pi @ (s <= task["limit"] + 1e-9).astype(float), "speed": pi @ s}


@app.function
def train(method, scale_exp=0.0, w3=1.0, threshold=0.0, lr=0.5, steps=200, groups=8, G=8, seeds=4, seed=0):
    """Policy gradient on the toy task with GRPO or GDPO advantages. All seeds run at once, as one array.

    Each step draws `groups` difficulties, samples G speeds per group, scores them and moves the logits by
    lr * mean(A * grad log pi). Returns the exact success curve (mean over seeds) and the final mean policy.
    """
    task = toy_task()
    K = task["speeds"].size
    rng = np.random.default_rng(seed)
    z = np.zeros((seeds, K))
    weights = np.array([1.0, 1.0, w3])
    curve = np.empty(steps + 1)
    curve[0] = float(np.mean(expected_scores(softmax(z))["success"]))
    for t in range(steps):
        pi = softmax(z)
        u = rng.random((seeds, groups, G))
        a = np.minimum((u[..., None] > np.cumsum(pi, axis=-1)[:, None, None, :]).sum(axis=-1), K - 1)
        s = task["speeds"][a]
        d = rng.choice(task["difficulty"], size=(seeds, groups, 1))
        hit = (rng.random((seeds, groups, G)) < p_success(s, d)).astype(float)
        R = task_rewards(s, hit, scale_exp, threshold)
        A = grpo_advantages(R, weights) if method == "grpo" else gdpo_advantages(R, weights)
        score = np.eye(K)[a] - pi[:, None, None, :]  # grad of log softmax at the sampled action
        z = z + lr * (A[..., None] * score).mean(axis=(1, 2))
        curve[t + 1] = float(np.mean(expected_scores(softmax(z))["success"]))
    return curve, softmax(z).mean(axis=0)


@app.function
def arm_results():
    """Success rates of the two-link arm (3 rewards, 20 seeds), from reinforcement_learning/gdpo/results/reach_experiment.json."""
    return {
        "equal weights, effort scale 0.1": (0.664, 0.001),
        "equal weights, effort scale 1": (0.001, 0.001),
        "weights (1, 0.25, 0.25), scale 1": (0.645, 0.679),
        "effort only after success (Eq. 8)": (0.702, 0.703),
    }


@app.function
def teach_back_case():
    """The group of the teach-back question: 16 answers, 8 right; only answer 1 is long (length reward 0), and it is right."""
    correct = np.array([1.0] * 8 + [0.0] * 8)
    short = np.ones(16)
    short[0] = 0.0
    return np.stack([correct, short], axis=-1)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does GRPO turn several rewards into one advantage?",
         "It adds the weighted rewards of each rollout. Then it takes one z-score of the sums inside the group."),
        ("What is the collapse that the GDPO paper describes?",
         "Different reward tuples give the same advantages under GRPO. With 2 rollouts, totals (0, 1) and (0, 2) both give -0.71 and +0.71."),
        ("How does GDPO compute the advantage?",
         "A group z-score for each reward, then the weighted sum, then one z-score over the whole batch (Eq. 6)."),
        ("Why does the scale of a reward not matter in GDPO?",
         "A z-score removes every shift and every positive scale of its input. Only the weight $w_{k}$ sets the share of reward k."),
        ("What effective weight does GDPO give reward k in a group?",
         "$w_{k}$ divided by the spread of reward k in that group. A reward with a tiny spread gets a huge weight."),
        ("Why does the batch z-score of Eq. 6 not turn the gradient?",
         "Each per-reward z-score has group mean 0, so the batch mean is 0. Eq. 6 only divides by one positive number."),
        ("A dense, easy reward wins under GDPO with equal weights. Name two fixes.",
         "A smaller weight for it, or Eq. 8: give it only when the main reward is met."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "The mean is linear",
         "The mean of a sum is the sum of the means. Scaling a list by c scales its mean by c."),
        ("T2", "Std ignores shifts",
         "For every list x and numbers a and b, the standard deviation of a x + b is the absolute value of a times that of x."),
        ("T3", "Step is linear in advantages",
         "A policy-gradient step is a sum of advantage times score. A positive factor on all advantages scales the step."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("Z", "z-score drops shift and scale", ["T1", "T2"]),
        ("A", "GRPO: sum, then one z-score", ["Z"]),
        ("C", "The sum merges reward tuples", ["A"]),
        ("D", "GDPO: one z-score per reward", ["Z"]),
        ("E", "Effective weight: w over spread", ["D", "T2"]),
        ("B", "Batch z-score only rescales", ["D", "T1", "T3"]),
        ("P", "Set weights or conditions", ["C", "E", "B"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "The rewards of a group are 2, 4, 6, 8. What is the z-score of 8 with the sample std?",
         "+1.16", ["+1.34", "+3.00", "+0.38"],
         "The mean is 5 and the sample std is the square root of 20/3, about 2.58. So (8 - 5)/2.58 = 1.16. "
         "The answer +1.34 divides by the population std, the square root of 5. The answer +3.00 forgets the division. "
         "If this was new, read [GRPO](04_grpo_group_advantage.py), section 1."),
        ("footing", "You multiply every reward of a group by 10 and add 3. What happens to the z-scores?",
         "They stay the same", ["They grow by the factor 10", "They all move up by 3"],
         "The mean moves by the same shift and scale, so the shift cancels in x minus the mean (T1). "
         "The std grows by 10 too (T2), so the scale cancels in the quotient. "
         "If this was new, read [GRPO](04_grpo_group_advantage.py), section 3."),
        (1, "Two rollouts: rollout 1 gets the rewards (0, 0), rollout 2 gets (1, 1). What GRPO advantage does rollout 2 get?",
         "+0.71", ["+1.41", "+2.00"],
         "GRPO sees only the totals 0 and 2. Any two different totals give -0.71 and +0.71 with the sample std. "
         "So (1, 1) gets the same push as (0, 1). The answer +1.41 is the GDPO value, the sum of two z-scores of 0.71."),
        (1, "Four rollouts, two binary rewards. How many distinct advantage patterns do GRPO and GDPO give?",
         "7 and 14", ["14 and 7", "7 and 7", "16 and 16"],
         "GRPO depends on the totals only, so many groups share one pattern. GDPO keeps 14 patterns apart. "
         "The paper shows the same numbers in Figure 3. The answer 14 and 7 swaps the two methods."),
        (2, "You multiply reward 3 by 100. What happens to the GDPO advantages?",
         "They stay the same", ["Reward 3 now dominates them", "They grow by the factor 100"],
         "GDPO takes a z-score of reward 3 alone, and the z-score removes the factor 100 (T2). "
         "Under GRPO reward 3 would dominate: there the factor survives the sum."),
        (2, "Reward A varies by 1 in a group, reward B by only 0.001. Both have the weight 1. How does GDPO weigh B against A?",
         "1000 times stronger", ["1000 times weaker", "The same weight"],
         "The effective weight is w divided by the spread. So B gets 1/0.001 = 1000 against 1/1 for A. "
         "The answer 1000 times weaker is what the raw sum of GRPO would do."),
        (3, "GDPO with equal weights, and the efficiency reward on every rollout. Where does the policy end?",
         "At speed 0: it stops", ["At the speed limit 0.6", "At full speed 1.0"],
         "Efficiency is dense: it ranks every pair of speeds. Its z-score has the same size as the noisy success signal. "
         "So it wins, and the robot stops. Run it with the widget: e = 0, w = 1, t = 0."),
        (3, "Which change lets GDPO keep success and still reward efficiency?",
         "Give efficiency only after a success", ["Multiply efficiency by 0.1", "Remove the batch z-score of Eq. 6"],
         "Eq. 8 removes the efficiency reward from failed rollouts, so stopping gives no reward. "
         "A factor 0.1 vanishes in the z-score (section 2). Eq. 6 only rescales every advantage (T3)."),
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
def test_toy_numbers_of_figure_2():
    # Figure 2 of the paper: 2 rollouts, 2 binary rewards. GRPO gives (0,1), (0,2) and (1,2) the same advantages.
    one, two = 1.0 / math.sqrt(2.0), math.sqrt(2.0)
    for group in ([[0, 0], [0, 1]], [[0, 0], [1, 1]], [[1, 0], [1, 1]]):
        assert np.allclose(grpo_advantages(group), [-one, one], atol=1e-12)
    assert np.allclose(gdpo_advantages([[0, 0], [0, 1]], batch_norm=False), [-one, one], atol=1e-12)
    assert np.allclose(gdpo_advantages([[0, 0], [1, 1]], batch_norm=False), [-two, two], atol=1e-12)


@app.function
def test_collapse_counts_match_figure_3():
    # Independent source: the numbers read from Figure 3 of the paper (also recounted in reinforcement_learning/gdpo).
    paper = figure3_paper()
    for k, G in enumerate(paper["G"]):
        assert distinct_patterns(G, 2, grpo_advantages) == paper["grpo"][k]
        assert distinct_patterns(G, 2, lambda r: gdpo_advantages(r, batch_norm=False)) == paper["gdpo"][k]


@app.function
def test_gdpo_ignores_shift_and_scale_of_each_reward_and_grpo_does_not():
    # Explicit mean and std per column, written out with Python sums, against the vectorized code.
    rng = np.random.default_rng(1)  # no chance of a false failure: the identities are exact for every draw
    for _ in range(50):
        r = rng.normal(size=(6, 3))
        changed = r.copy()
        changed[:, 2] = rng.uniform(0.01, 100.0) * changed[:, 2] + rng.normal(scale=10.0)
        assert np.allclose(gdpo_advantages(r), gdpo_advantages(changed), atol=1e-9)
        hand = np.zeros(6)
        for k in range(3):
            col = list(r[:, k])
            mean = sum(col) / 6.0
            std = math.sqrt(sum((x - mean) ** 2 for x in col) / 5.0)
            hand += np.array([(x - mean) / std for x in col])
        assert np.allclose(gdpo_advantages(r, batch_norm=False), hand, atol=1e-12)
    r = group_rewards(0.0)
    assert not np.allclose(grpo_advantages(r), grpo_advantages(group_rewards(1.0)), atol=1e-3)


@app.function
def test_gdpo_is_a_centered_sum_with_effective_weights():
    # GDPO before Eq. 6 = (sum_k (w_k / s_k) r_k) minus its group mean. Exact algebra, checked on random groups.
    rng = np.random.default_rng(2)
    for _ in range(50):
        r = rng.normal(size=(7, 4)) * rng.uniform(0.001, 50.0, size=4)
        w = rng.uniform(0.1, 3.0, size=4)
        combined = r @ effective_weights(r, w)
        assert np.allclose(gdpo_advantages(r, w, batch_norm=False), combined - combined.mean(), atol=1e-9)


@app.function
def test_batch_z_score_has_zero_mean_input_and_keeps_the_direction():
    # Each per-reward z-score has group mean 0, so the batch mean before Eq. 6 is 0 and Eq. 6 is one positive factor.
    rng = np.random.default_rng(3)
    for _ in range(30):
        r = rng.normal(size=(5, 8, 3))
        raw = gdpo_advantages(r, batch_norm=False)
        assert abs(raw.mean()) < 1e-12
        ratio = gdpo_advantages(r) / raw
        assert np.allclose(ratio, ratio.flat[0], atol=1e-9) and ratio.flat[0] > 0.0


@app.function
def test_constant_total_of_two_binary_rewards_gives_zero():
    # Section 3.1 of the paper claims non-zero GDPO advantages for r1 = (1, 1, 0), r2 = (0, 0, 1). The value is 0:
    # with r1 + r2 constant, z(r2) = -z(r1). Three rewards can give a non-zero value with a constant total.
    assert np.allclose(gdpo_advantages([[1, 0], [1, 0], [0, 1]], batch_norm=False), 0.0, atol=1e-12)
    for G in range(2, 9):
        for bits in itertools.product((0.0, 1.0), repeat=G):
            r = np.stack([np.array(bits), 1.0 - np.array(bits)], axis=-1)
            assert np.allclose(gdpo_advantages(r, batch_norm=False), 0.0, atol=1e-12)
    three = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], dtype=float)
    assert np.allclose(three.sum(axis=1), 1.0) and np.any(np.abs(gdpo_advantages(three, batch_norm=False)) > 0.1)


@app.function
def test_score_is_the_gradient_of_log_softmax_and_scores_are_exact():
    # Finite differences of log softmax, and the success chance against a Monte Carlo run.
    z = np.array([0.3, -1.0, 0.5, 0.0, 2.0, -0.4])
    for k in range(6):
        fd = np.array([(np.log(softmax(z + 1e-6 * e)[k]) - np.log(softmax(z - 1e-6 * e)[k])) / 2e-6 for e in np.eye(6)])
        assert np.allclose(fd, np.eye(6)[k] - softmax(z), atol=1e-7)
    rng = np.random.default_rng(4)
    pi, task = softmax(z), toy_task()
    a = rng.choice(6, size=400_000, p=pi)
    d = rng.choice(task["difficulty"], size=a.size)
    hits = rng.random(a.size) < p_success(task["speeds"][a], d)
    # Standard error below 0.001, so a gap above 0.005 has a chance below 1e-6.
    assert abs(hits.mean() - expected_scores(pi)["success"]) < 0.005


@app.function
def test_training_reproduces_the_scale_trap_and_its_fixes():
    # The toy repeats the finding of the arm experiment. The seeds are fixed, so the run is deterministic.
    _, stop = train("gdpo", 0.0, 1.0, 0.0)
    _, weighted = train("gdpo", 0.0, 0.25, 0.0)
    _, weighted_big = train("gdpo", 1.0, 0.25, 0.0)
    _, gated = train("gdpo", 0.0, 1.0, 1.0)
    assert expected_scores(stop)["speed"] < 0.05
    assert expected_scores(weighted)["success"] > 0.6 and expected_scores(gated)["success"] > 0.6
    assert np.allclose(weighted, weighted_big, atol=1e-9)  # GDPO ignores the scale 10^e
    _, small = train("grpo", -1.0, 1.0, 0.0)
    _, big = train("grpo", 1.0, 1.0, 0.0)
    assert expected_scores(small)["success"] > 0.55 and expected_scores(big)["success"] < 0.05


@app.function
def test_widget_edges_stay_finite():
    for e in (-2.0, 2.0):
        for w in (0.0, 2.0):
            for t in (0.0, 1.0):
                for lr in (0.05, 2.0):
                    curve, pi = train("gdpo", e, w, t, lr, steps=20)
                    assert np.all(np.isfinite(curve)) and abs(pi.sum() - 1.0) < 1e-9
                    assert np.all(np.isfinite(grpo_advantages(group_rewards(e), [1.0, 1.0, w])))
                    assert np.all(np.isfinite(gdpo_advantages(group_rewards(e), [1.0, 1.0, w])))


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Every check is exact arithmetic or an enumeration with fixed seeds.
    assert round(float(zscore([2, 4, 6, 8])[-1]), 2) == 1.16 and round(float(zscore([2, 4, 6, 8], ddof=0)[-1]), 2) == 1.34
    assert np.allclose(zscore(10.0 * np.array([2, 4, 6, 8]) + 3.0), zscore([2, 4, 6, 8]), atol=1e-12)
    assert round(float(grpo_advantages([[0, 0], [1, 1]])[1]), 2) == 0.71
    assert round(float(gdpo_advantages([[0, 0], [1, 1]], batch_norm=False)[1]), 2) == 1.41
    assert distinct_patterns(4, 2, grpo_advantages) == 7
    assert distinct_patterns(4, 2, lambda r: gdpo_advantages(r, batch_norm=False)) == 14
    r = group_rewards(0.0)
    big = r.copy()
    big[:, 2] *= 100.0
    assert np.allclose(gdpo_advantages(r), gdpo_advantages(big), atol=1e-9)
    ab = np.array([[0.0, 0.0], [1.0, 0.001]])
    eff = effective_weights(ab)
    assert abs(eff[1] / eff[0] - 1000.0) < 1e-6
    _, stop = train("gdpo", 0.0, 1.0, 0.0)
    assert int(np.argmax(stop)) == 0
    _, gated = train("gdpo", 0.0, 1.0, 1.0)
    _, scaled = train("gdpo", -1.0, 1.0, 0.0)
    assert expected_scores(gated)["success"] > 0.6 and expected_scores(scaled)["speed"] < 0.05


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
    # Rewards and their scale are data, weights and the learning rate are weights, the threshold of Eq. 8 is model.
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # GDPO: one normalization for each reward, and the reward scale as a hidden weight

    A robot arm gets three rewards for one try. Did it reach the target? Did it keep the speed limit? Did it save effort?
    A language model gets a reward for the right answer, one for the format and one for a short answer.
    GRPO adds such rewards and compares the sums inside a group of tries.
    GDPO (Group reward-Decoupled normalization Policy Optimization, NVIDIA 2026) compares each reward on its own first.
    This notebook shows what each choice keeps, what it loses, and how to train with it.

    | Where this idea lives in the repository | File |
    |---|---|
    | The GDPO lesson: equations, tests, arm experiment, GSM8K run on GPUs | [`reinforcement_learning/gdpo/README.md`](../../reinforcement_learning/gdpo/README.md) |
    | GRPO, GDPO and their variants in NumPy | [`reinforcement_learning/gdpo/advantages.py`](../../reinforcement_learning/gdpo/advantages.py) |
    | The same in PyTorch, for a trainer | [`reinforcement_learning/gdpo/advantages_torch.py`](../../reinforcement_learning/gdpo/advantages_torch.py) |
    | The collapse count of Figure 3 | [`reinforcement_learning/gdpo/collapse.py`](../../reinforcement_learning/gdpo/collapse.py) |
    | The arm with three rewards, 20 seeds | [`reinforcement_learning/gdpo/experiment.py`](../../reinforcement_learning/gdpo/experiment.py) |
    | GRPO with one reward, from the start | [`interactive_math/post_training/04_grpo_group_advantage.py`](04_grpo_group_advantage.py) |

    | Term | Meaning |
    |---|---|
    | rollout | One try of the policy: one answer of a model, one motion of an arm |
    | group | The $G$ rollouts from the same start: the same prompt, the same target |
    | batch | All groups of one update |
    | reward $r_{k,j}$ | Score $k$ of rollout $j$, for example success or format |
    | z-score $z(x)$ | $(x - \text{mean}) / \text{std}$ over the rollouts of one group |
    | advantage $A_j$ | The number that multiplies the log-probability gradient of rollout $j$ |

    Sources: S.-Y. Liu et al., [GDPO, arXiv 2601.05242](https://arxiv.org/abs/2601.05242) (CC BY 4.0),
    and the [NVlabs/GDPO code](https://github.com/NVlabs/GDPO/tree/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115) at commit `4ad86b4`.
    Equation numbers are those of the paper.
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
    ## 1. Many rewards, one number: the sum merges different tries

    A policy gradient needs one advantage for each rollout, but the rollout has several rewards.
    GRPO first adds them (Eq. 1). Then it takes the z-score of the sums inside the group (Eq. 2):

    $$A_j = z\Big(\sum_k w_k\, r_{k,j}\Big).$$

    A z-score drops every shift and every scale of its input (T1, T2). So GRPO sees only the order and the gaps of the totals.
    Two rollouts with the totals 0 and 1 get the same advantages as two rollouts with 0 and 2.
    The paper calls this the collapse: different reward tuples give the same training signal.
    Below, rollout $j$ has a "correct" reward and a "format" reward. Drag each 0 or 1.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    _bit = {"min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": DATA}
    # Start: rollout 1 is (1, 0), rollouts 2 and 3 are (0, 1). GRPO merges all three; GDPO keeps 1 apart.
    _start = {"a1": 1, "a2": 0, "a3": 0, "a4": 0, "b1": 0, "b2": 1, "b3": 1, "b4": 0}
    tuple_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r_{\text{correct}} &= (\note{na}{\tangle{a1}},\ \tangle{a2},\ \tangle{a3},\ \tangle{a4}) \\"
                r"r_{\text{format}} &= (\note{nb}{\tangle{b1}},\ \tangle{b2},\ \tangle{b3},\ \tangle{b4})"
                r"\end{aligned}"
            ),
            parameters={_n: {"value": _v, **_bit} for _n, _v in _start.items()},
            notes={"na": "rollouts 1 to 4", "nb": "rollouts 1 to 4"},
            theme="light",
        )
    )
    return (tuple_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tuple_widget):
    def _rewards(_v):
        return np.array([[float(_v[f"a{_j}"]), float(_v[f"b{_j}"])] for _j in (1, 2, 3, 4)])

    _r, _r0 = _rewards(tuple_widget.values), _rewards(tuple_widget.committed_values)
    _kinds = ["GRPO", "GDPO before Eq. 6"]
    _rules = (grpo_advantages, lambda _x: gdpo_advantages(_x, batch_norm=False))
    _rows, _ghost = [], []
    for _kind, _rule in zip(_kinds, _rules):
        _rows += [{"c": f"#{_j + 1}", "kind": _kind, "v": float(_a)} for _j, _a in enumerate(_rule(_r))]
        _ghost += [{"c": f"#{_j + 1}", "kind": _kind, "v": float(_a)} for _j, _a in enumerate(_rule(_r0))]
    tuple_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 40, marginTop: 28,
            color: { legend: true, domain: kinds, range: ["#246bce", "#b45b1b"] },
            fx: { label: "rollout", axis: "bottom" },
            x: { domain: kinds, axis: null },
            y: { domain: [-3, 3], grid: true, label: "advantage" },
            marks: [
                Plot.barY(rows, { fx: "c", x: "kind", y: "v", fill: "kind" }),
                Plot.tickY(before, { fx: "c", x: "kind", y: "v", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _rows, "before": _ghost, "kinds": _kinds},
        width=420,
        height=270,
    )
    _paper = figure3_paper()
    count_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 40, marginTop: 28, marginLeft: 44,
            color: { legend: true, domain: ["GRPO", "GDPO"], range: ["#246bce", "#b45b1b"] },
            x: { label: "rollouts in a group G", ticks: 7 },
            y: { grid: true, label: "distinct patterns" },
            marks: [
                Plot.line(rows, { x: "G", y: "v", stroke: "m", strokeWidth: 2.5 }),
                Plot.dot(rows, { x: "G", y: "v", fill: "m", r: 4 }),
                Plot.ruleX([4], { stroke: "#888888", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"rows": [{"G": _g, "v": _c, "m": _m} for _m, _key in (("GRPO", "grpo"), ("GDPO", "gdpo"))
                            for _g, _c in zip(_paper["G"], _paper[_key])]},
        width=300,
        height=270,
    )
    mo.vstack(
        [
            tuple_widget,
            mo.hstack([tuple_plot, count_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the advantage of each rollout. Blue is GRPO, orange is GDPO before its batch step (Eq. 6).
                While you drag, the dashed gray ticks keep the values from before the drag.
                Right: the number of distinct advantage patterns over all groups with two binary rewards (Figure 3 of the paper).
                The dashed line marks the four rollouts of the widget.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, tuple_widget):
    _v = tuple_widget.values
    _r = np.array([[float(_v[f"a{_j}"]), float(_v[f"b{_j}"])] for _j in (1, 2, 3, 4)])
    _list = lambda _x: ",\\ ".join(f"{_y + 0.0:+.2f}" for _y in _x)
    _totals = _r.sum(axis=1)
    _g, _d = grpo_advantages(_r), gdpo_advantages(_r, batch_norm=False)
    _same = [(_i + 1, _j + 1) for _i in range(4) for _j in range(_i + 1, 4)
             if abs(_g[_i] - _g[_j]) < 1e-9 and not np.array_equal(_r[_i], _r[_j])]
    _pairs = ", ".join(f"{_a} and {_b}" for _a, _b in _same)
    _merge = (f"GRPO gives the rollouts {_pairs} the same advantage, although their reward tuples differ."
              if _same else "No two rollouts with different tuples share a GRPO advantage here.")
    mo.md(rf"""
    **Analogy.** Two students both score 10 points: one has 10 in math and 0 in writing, the other 5 and 5.
    A ranking by the total cannot tell them apart.

    **Do.** Predict first, then drag to check:

    1. Rollouts 1, 2 and 3 have the same total 1. Which color gives rollout 1 its own bar height?
    2. Set rollout 1 to (1, 1) and the others to (0, 0). Then set rollout 1 to (1, 0). Which color notices the change?
    3. Set the format reward to 1 for all four rollouts. What does the format reward add to each method?

    **Observe.** The totals are $[{_list(_totals)}]$. GRPO gives $[{_list(_g)}]$. GDPO before Eq. 6 gives $[{_list(_d)}]$.
    {_merge}

    For four rollouts and two binary rewards, GRPO gives {distinct_patterns(4, 2, grpo_advantages)} distinct patterns.
    GDPO gives {distinct_patterns(4, 2, lambda _x: gdpo_advantages(_x, batch_norm=False))}.
    More patterns means a finer signal: the trainer can tell "right and well formatted" from "right only".
    A count is not a proof of better learning. Section 3 trains a policy to test that.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_collapse = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_collapse])
    return (check_collapse,)


@app.cell(hide_code=True)
def _(check_collapse, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_collapse.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. GDPO: one z-score for each reward, and the scale that stops being a weight

    Section 1 showed the loss: the sum mixes the rewards before the comparison.
    GDPO swaps the order. It takes the z-score of each reward inside the group (Eq. 4).
    Then it adds the z-scores with the weights $w_k$ (Eq. 5, Eq. 7).
    Last, it takes one z-score over all rollouts of the batch (Eq. 6):

    $$A_j = z_{\text{batch}}\Big(\sum_k w_k\, z(r_{k,j})\Big).$$

    A z-score drops the scale of its input (T2). So under GDPO the size of a reward no longer counts. Only $w_k$ counts.
    Under GRPO the size of a reward acts as a hidden weight. A reward in $[0, 10]$ drowns a reward in $[0, 1]$.

    The group below has six rollouts of a robot arm at the speeds 0, 0.2, ..., 1.
    The fast ones reach the target, the slow ones keep the speed limit of 0.6.
    A third reward pays for efficiency: $10^{e}(1 - s^2)$, large for a slow arm.
    Drag its scale $e$ and its weight $w_3$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    scale_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r_3 &= 10^{\note{ne}{\tangle{e}}}\,(1 - s^2) \\"
                r"A &= z_B\big(z(r_1) + z(r_2) + \note{nw}{\tangle{w}}\, z(r_3)\big)"
                r"\end{aligned}"
            ),
            parameters={
                "e": {"value": 0.0, "min_value": -2.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": DATA},
                "w": {"value": 1.0, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={"ne": "scale of the efficiency reward", "nw": "weight of efficiency"},
            theme="light",
        )
    )
    return (scale_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, scale_widget):
    def _both(_v):
        _r = group_rewards(float(_v["e"]))
        _w = np.array([1.0, 1.0, float(_v["w"])])
        return grpo_advantages(_r, _w), gdpo_advantages(_r, _w)

    _speeds = speed_group()[0]
    _kinds = ["GRPO", "GDPO"]
    _rows, _ghost = [], []
    for _src, _out in ((scale_widget.values, _rows), (scale_widget.committed_values, _ghost)):
        for _kind, _adv in zip(_kinds, _both(_src)):
            _out += [{"s": f"{_x:.1f}", "kind": _kind, "v": float(_a)} for _x, _a in zip(_speeds, _adv)]
    scale_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 40, marginTop: 28,
            color: { legend: true, domain: kinds, range: ["#246bce", "#b45b1b"] },
            fx: { label: "speed s of the rollout", axis: "bottom" },
            x: { domain: kinds, axis: null },
            y: { domain: [-2.2, 2.2], grid: true, label: "advantage" },
            marks: [
                Plot.barY(rows, { fx: "s", x: "kind", y: "v", fill: "kind" }),
                Plot.tickY(before, { fx: "s", x: "kind", y: "v", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _rows, "before": _ghost, "kinds": _kinds},
        width=480,
        height=280,
    )
    _r = group_rewards(float(scale_widget.values["e"]))
    _eff = effective_weights(_r, [1.0, 1.0, float(scale_widget.values["w"])])
    _names = ["success", "limit", "efficiency"]
    weight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 40, marginTop: 28, marginLeft: 44,
            x: { label: null, domain: ["success", "limit", "efficiency"] },
            y: { type: "log", grid: true, label: "weight per reward unit" },
            color: { legend: true, domain: ["GRPO", "GDPO"], range: ["#246bce", "#b45b1b"] },
            fx: { label: null },
            marks: [ Plot.dot(rows, { x: "k", y: "v", fill: "m", r: 7 }) ],
        })
        """,
        variables={"rows": [{"k": _n, "v": float(_g), "m": "GRPO"} for _n, _g in zip(_names, [1.0, 1.0, float(scale_widget.values["w"]) or 1e-3])]
                   + [{"k": _n, "v": float(_x) or 1e-3, "m": "GDPO"} for _n, _x in zip(_names, _eff)]},
        width=270,
        height=280,
    )
    mo.vstack(
        [
            scale_widget,
            mo.hstack([scale_plot, weight_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the advantage of each of the six rollouts, GRPO in blue, GDPO in orange.
                Right: the weight that each method puts on one unit of each reward, on a log axis.
                GRPO uses $w_k$ itself. GDPO uses $w_k$ divided by the spread of reward $k$ in the group.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, scale_widget):
    _e, _w = float(scale_widget.values["e"]), float(scale_widget.values["w"])
    _r = group_rewards(_e)
    _weights = np.array([1.0, 1.0, _w])
    _g, _d = grpo_advantages(_r, _weights), gdpo_advantages(_r, _weights)
    _s = speed_group()[0]
    _list = lambda _x: ",\\ ".join(f"{_y + 0.0:+.2f}" for _y in _x)
    _eff = effective_weights(_r, _weights)
    mo.md(rf"""
    **Analogy.** GRPO grades the total of three exams on one curve. GDPO grades each exam on its own curve and adds the grades.
    A big exam with large marks then cannot drown a small exam. The price: you must state how much each exam counts.

    **Do.** Predict first, then drag to check:

    1. Drag $e$ from $-2$ to $2$. Which color changes, and which stays put?
    2. Set $e = 1$. Which speed gets the best GRPO advantage? Which gets the best GDPO advantage?
    3. Keep $e$ and lower $w_3$ to $0.25$. Where does the best GDPO rollout move?

    **Observe.** GRPO gives $[{_list(_g)}]$: its best rollout runs at speed {_s[int(np.argmax(_g))]:.1f}.
    GDPO gives $[{_list(_d)}]$: its best rollout runs at speed {_s[int(np.argmax(_d))]:.1f}.
    The efficiency reward has the spread {_r[:, 2].std(ddof=1):.3f} in this group.
    So GDPO weighs one unit of it with {_eff[2]:.3g}, and one unit of success with {_eff[0]:.3g}.

    There is a second view of the same fact. GDPO before Eq. 6 is a plain centered sum with the weights $w_k / s_k$.
    Here $s_k$ is the spread of reward $k$ in the group. A reward with a tiny spread gets a huge weight.
    A reward that is constant in a group gets the weight 0. The derivations below prove both views.

    Eq. 6 subtracts the batch mean and divides by the batch spread.
    Each $z(r_k)$ already has group mean 0, so the batch mean is 0 (T1).
    What remains is one positive factor on every advantage: the step keeps its direction (T3).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gdpo = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_gdpo])
    return (check_gdpo,)


@app.cell(hide_code=True)
def _(check_gdpo, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_gdpo.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Train a policy with three rewards, and gate the easy reward

    Advantages for one group say little about a whole run. A run repeats the step many times, and the policy changes.
    So this section trains a policy, live, each time you drag a number.

    The policy picks one of six speeds $s \in \{0, 0.2, \dots, 1\}$ with a softmax over six logits.
    Each step draws 8 tasks of random difficulty $d$ and samples 8 rollouts for each task.
    A rollout succeeds with the chance $1 / (1 + e^{-(s - d)/0.06})$: fast arms reach more targets.
    It keeps the limit if $s \le 0.6$. It earns the efficiency reward $10^{e}(1 - s^2)$.
    The step moves the logits by $\eta$ times the mean of $A_j \nabla \log \pi(s_j)$.
    Four seeds run at once; the curve shows their mean.

    Eq. 8 of the paper adds a gate: reward $k$ counts only if another reward reaches the threshold $t$.
    Here $t = 1$ pays efficiency only to a rollout that succeeded. With $t = 0$ every rollout earns it.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    train_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r_3 &= 10^{\note{ne}{\tangle{e}}}(1 - s^2)\cdot \mathbf{1}[r_1 \ge \note{nt}{\tangle{t}}] \\"
                r"w_3 &= \note{nw}{\tangle{w}}, \qquad \eta = \note{nl}{\tangle{lr}}"
                r"\end{aligned}"
            ),
            parameters={
                "e": {"value": 0.0, "min_value": -2.0, "max_value": 2.0, "step": 0.5, "digits": 1, "color": DATA},
                "t": {"value": 0, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": MODEL},
                "w": {"value": 1.0, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "lr": {"value": 0.5, "min_value": 0.05, "max_value": 2.0, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={"ne": "efficiency scale", "nt": "gate: 1 = after success", "nw": "weight of efficiency",
                   "nl": "learning rate"},
            theme="light",
        )
    )
    return (train_widget,)


@app.cell(hide_code=True)
def _(train_widget):
    def _run(_v):
        _args = (float(_v["e"]), float(_v["w"]), float(_v["t"]), float(_v["lr"]))
        return {_m: train(_m, *_args) for _m in ("grpo", "gdpo")}

    runs = _run(train_widget.values)
    runs_before = _run(train_widget.committed_values) if dict(train_widget.committed_values) != dict(train_widget.values) else runs
    return runs, runs_before


@app.cell(hide_code=True)
def _(ObservablePlot, mo, runs, runs_before, train_widget):
    _names = {"grpo": "GRPO", "gdpo": "GDPO"}
    _rows = [{"t": _t, "v": float(_y), "m": _names[_m]} for _m, (_c, _) in runs.items() for _t, _y in enumerate(_c) if _t % 2 == 0]
    _ghost = [{"t": _t, "v": float(_y), "m": _names[_m]} for _m, (_c, _) in runs_before.items() for _t, _y in enumerate(_c) if _t % 2 == 0]
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 40, marginTop: 28, marginLeft: 44,
            color: { legend: true, domain: ["GRPO", "GDPO"], range: ["#246bce", "#b45b1b"] },
            x: { label: "update step" },
            y: { domain: [0, 1], grid: true, label: "success chance" },
            marks: [
                Plot.line(before, { x: "t", y: "v", z: "m", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "v", stroke: "m", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _ghost},
        width=380,
        height=280,
    )
    _speeds = toy_task()["speeds"]
    _bars = [{"s": f"{_x:.1f}", "m": _names[_m], "v": float(_p)} for _m, (_, _pi) in runs.items() for _x, _p in zip(_speeds, _pi)]
    policy_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 40, marginTop: 28,
            color: { legend: true, domain: ["GRPO", "GDPO"], range: ["#246bce", "#b45b1b"] },
            fx: { label: "speed s (limit 0.6)", axis: "bottom" },
            x: { domain: ["GRPO", "GDPO"], axis: null },
            y: { domain: [0, 1], grid: true, label: "final probability" },
            marks: [ Plot.barY(rows, { fx: "s", x: "m", y: "v", fill: "m" }), Plot.ruleY([0]) ],
        })
        """,
        variables={"rows": _bars},
        width=340,
        height=280,
    )
    mo.vstack(
        [
            train_widget,
            mo.hstack([curve_plot, policy_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the exact success chance of the policy after each update, mean of four seeds.
                The dashed gray lines keep the run from before the drag.
                Right: the final policy, the probability of each speed.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, runs, train_widget):
    _v = train_widget.values
    _score = {_m: expected_scores(_pi) for _m, (_, _pi) in runs.items()}
    _line = lambda _m: (f"success {_score[_m]['success']:.2f}, limit kept {_score[_m]['limit']:.2f}, "
                        f"mean speed {_score[_m]['speed']:.2f}")
    _arm = "\n    ".join(f"| {_k} | {_a:.3f} | {_b:.3f} |" for _k, (_a, _b) in arm_results().items())
    mo.md(rf"""
    **Analogy.** A courier earns a bonus for each delivery and a smaller bonus for saving fuel.
    If the fuel bonus is paid on every day, the cheapest plan is to stay home.
    Pay it only on days with a delivery, and it shapes how the courier drives.

    **Do.** Predict first, then drag to check:

    1. Start at $e = 0$, $t = 0$, $w_3 = 1$. Which method keeps the robot moving?
    2. Drag $e$ to $-1$ and to $1$. Which curve moves, and which stays exactly the same?
    3. Set $t = 1$. Then set $t = 0$ and $w_3 = 0.25$ instead. Which fix works for both methods?

    **Observe.** With $e = {float(_v["e"]):.1f}$, $t = {int(_v["t"])}$, $w_3 = {float(_v["w"]):.2f}$ and $\eta = {float(_v["lr"]):.2f}$:

    - GRPO ends with {_line("grpo")}.
    - GDPO ends with {_line("gdpo")}.

    The efficiency reward is dense: it separates every pair of speeds, also among failed rollouts.
    Under GDPO it gets the same unit size as success, whatever its scale. So with equal weights it wins, and the robot stops.
    Under GRPO the scale $10^e$ decides: a small scale lets success win, a large scale stops the robot.

    The same trap appears in the arm experiment of the lesson (two-link arm, 3 rewards, 20 seeds).
    Success rates from `reinforcement_learning/gdpo/results/reach_experiment.json`:

    | Setting | GRPO | GDPO |
    |---|---|---|
    {_arm}

    On GSM8K with Qwen2.5-1.5B-Instruct and three binary rewards, the test accuracy after one epoch was 0.725 (GRPO) and 0.723 (GDPO).
    The base model scored 0.567 (lesson README, section 10.2). Binary rewards of similar spread leave little room for a scale trap.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_train = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_train])
    return (check_train,)


@app.cell(hide_code=True)
def _(check_train, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_train.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _p = figure3_paper()
    _counts = "\n            ".join(f"| {_g} | {_a} | {_b} |" for _g, _a, _b in zip(_p["G"], _p["grpo"], _p["gdpo"]))
    mo.accordion(
        {
            "Derivation: why two rollouts always give plus and minus 0.71 under GRPO": mo.md(r"""
            Why two rollouts? Then the group has one gap only, and the z-score forgets its size.
            Let the totals be $x_1 < x_2$ with the gap $g = x_2 - x_1$. The mean is $x_1 + g/2$.
            The sample variance is $\frac{1}{2-1}\big((g/2)^2 + (g/2)^2\big) = g^2/2$, so the spread is $g/\sqrt 2$.
            Thus $z(x_2) = (g/2)/(g/\sqrt 2) = 1/\sqrt 2 \approx 0.71$ for every gap $g > 0$.
            Totals (0, 1), (0, 2) and (1, 2) all give $\pm 0.71$: the collapse of Figure 2.
            GDPO adds one $\pm 0.71$ for each reward that differs, so (0, 0) against (1, 1) gives $\pm 1.41$.
            Test: `test_toy_numbers_of_figure_2`.
            """),
            "Derivation: the count of distinct patterns (Figure 3)": mo.md(rf"""
            Why count? The paper wants a number for "how much GRPO merges".
            A group is a multiset of $G$ reward tuples, each from $\{{0, 1\}}^n$.
            Two groups count as one if their sorted advantages agree. For $n = 2$:

            | $G$ | GRPO | GDPO |
            |---|---|---|
            {_counts}

            The function `distinct_patterns` enumerates all groups and gets each value of the paper.
            Test: `test_collapse_counts_match_figure_3`.
            """),
            "Derivation: GDPO ignores the shift and the scale of each reward": mo.md(r"""
            Why check one reward at a time? GDPO normalizes one reward at a time.
            Replace $r_k$ by $a\,r_k + b$ with $a > 0$. The group mean becomes $a\,\bar r_k + b$ (T1).
            The spread becomes $a\,s_k$ (T2). So $z(a\,r_k + b) = a(r_k - \bar r_k)/(a\,s_k) = z(r_k)$.
            Every term of the sum stays, and so does each advantage.
            GRPO adds $a\,r_k$ to the other rewards before the z-score, so $a$ changes the mix.
            Test: `test_gdpo_ignores_shift_and_scale_of_each_reward_and_grpo_does_not`.
            """),
            "Derivation: GDPO is a centered sum with the weights w over s": mo.md(r"""
            Why rewrite it? A weight is easier to reason about than a chain of normalizations.
            Write $z(r_k) = (r_k - \bar r_k)/s_k$. Then
            $$\sum_k w_k\, z(r_{k,j}) = \sum_k \frac{w_k}{s_k}\, r_{k,j} - \sum_k \frac{w_k}{s_k}\, \bar r_k.$$
            The second sum is the group mean of the first (T1).
            So GDPO before Eq. 6 is "sum with the weights $w_k/s_k$, subtract the group mean".
            That is GRPO without the division by the std, on reweighted rewards.
            The weights change from group to group, because $s_k$ does.
            Test: `test_gdpo_is_a_centered_sum_with_effective_weights`.
            """),
            "Derivation: the batch z-score of Eq. 6 only rescales": mo.md(r"""
            Why could Eq. 6 matter? A shift of all advantages would add a push to every rollout.
            Each $z(r_k)$ has the group mean 0. A weighted sum of such terms also has the group mean 0 (T1).
            The batch mean is the mean of the group means, so it is 0 too.
            Eq. 6 then divides every advantage by one positive number. The step keeps its direction (T3).
            With Adam the factor almost vanishes, because Adam divides by the size of past gradients.
            The paper reports runs that fail without Eq. 6 (Appendix A, Figure 8). The lesson arm runs show no difference.
            Test: `test_batch_z_score_has_zero_mean_input_and_keeps_the_direction`.
            """),
            "Derivation: two binary rewards with a constant total give 0": mo.md(r"""
            Why this case? Section 3.1 of the paper claims a non-zero GDPO signal for $r_1 = (1, 1, 0)$, $r_2 = (0, 0, 1)$.
            The total is 1 for every rollout. Then $r_2 = 1 - r_1$, so $z(r_2) = -z(r_1)$ (T2 with $a = -1$ flips the sign).
            The sum $z(r_1) + z(r_2)$ is 0 for every rollout: no signal, as under GRPO.
            With three rewards and a constant total, GDPO can give a signal. Example: tuples (1,0,0), (0,1,0), (0,0,1), (0,0,1).
            Test: `test_constant_total_of_two_binary_rewards_gives_zero`.
            """),
            "Derivation: why a dense reward wins in the toy": mo.md(r"""
            Why does efficiency beat success? Compare how each reward ranks the rollouts of a group.
            Efficiency $1 - s^2$ is a fixed function of the speed: it ranks every pair of different speeds, with no noise.
            Success is a coin flip with a chance that grows with $s$. Some fast rollouts fail, some slow ones succeed.
            After the z-score both carry the same size, but efficiency points the same way in every group.
            The success signal partly cancels over groups. So the sum drifts to low speed.
            Once the policy stops, all rollouts of a group have the speed 0. Every reward ties, and the step is 0.
            The gate of Eq. 8 removes efficiency from failures. Stopping then fails and earns nothing.
            Tests: `test_training_reproduces_the_scale_trap_and_its_fixes`, `test_score_is_the_gradient_of_log_softmax_and_scores_are_exact`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _r = teach_back_case()
    _g, _d = grpo_advantages(_r), gdpo_advantages(_r, batch_norm=False)
    _eff = effective_weights(_r)
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A math model gets two rewards: "correct" and "short", both 0 or 1.
            In a group of 16 answers, 8 are right. Only answer 1 is long, and it is right.
            You train with GDPO and equal weights. What happens to answer 1, and what would you change?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The "short" reward has a tiny spread: 15 of 16 answers share it. So its effective weight is ${_eff[1]:.2f}$ against ${_eff[0]:.2f}$ for "correct".
                    Answer 1 gets ${_d[0]:+.2f}$ under GDPO before Eq. 6. A short wrong answer gets ${_d[-1]:+.2f}$.
                    So GDPO punishes the one long right answer harder than any wrong answer.
                    GRPO gives answer 1 ${_g[0]:+.2f}$, the same as a short wrong answer (${_g[-1]:+.2f}$): the collapse of section 1.
                    The fix of the paper is Eq. 8: pay "short" only to a right answer.
                    A smaller weight for "short" also helps.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the effective weight did not come, reread section 2 and its derivation "w over s".
            If the fix did not come, rerun section 3 with $t = 1$.
            Then run the lesson: `pixi run --frozen -e pora python -m pytest -q reinforcement_learning/gdpo`.
            In TRL with the upstream fork, the switch is `apply_gdpo: True` in the GRPO config (`grpo_config.py`, lines 442 to 447).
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
