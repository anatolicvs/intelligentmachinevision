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
def arm_means(gap):
    """Success probabilities of the three Bernoulli arms: (1/2 + gap, 1/2, 1/2 - gap). Arm 1 is the best arm."""
    return np.array([0.5 + gap, 0.5, 0.5 - gap])


@app.function
def arm_gaps(means):
    """The gap Delta_a = mu* - mu_a of each arm. The best arm has the gap 0."""
    means = np.asarray(means, dtype=float)
    return means.max() - means


@app.function
def mean_gap(means):
    """(1/K) sum_a Delta_a: the expected gap of an arm that is picked uniformly at random."""
    return float(arm_gaps(means).mean())


@app.function
def expected_rewards(means, actions):
    """sum_{s <= t} mu_{a_s} after each pull t: the expected reward of the pulls. actions has the shape (..., T)."""
    means = np.asarray(means, dtype=float)
    return np.cumsum(means[np.asarray(actions)], axis=-1)


@app.function
def regret_curve(means, actions):
    """regret_t = t mu* - sum_{s <= t} mu_{a_s} after each pull t (the pseudo-regret of the pulls)."""
    actions = np.asarray(actions)
    steps = np.arange(1, actions.shape[-1] + 1)
    return steps * float(np.max(means)) - expected_rewards(means, actions)


@app.function
def pull_counts(actions, n_arms):
    """N_T(a): how often each arm was pulled. The shape (..., T) gives (..., n_arms)."""
    actions = np.asarray(actions)
    return np.stack([(actions == a).sum(axis=-1) for a in range(n_arms)], axis=-1)


@app.function
def regret_by_arm(means, counts):
    """The regret grouped by arm: sum_a Delta_a N_T(a)."""
    return np.asarray(counts, dtype=float) @ arm_gaps(means)


@app.function
def eps_greedy_floor(eps, means):
    """Expected regret per pull of the random pulls alone: epsilon times the mean gap (derived in this notebook)."""
    return eps * mean_gap(means)


@app.function
def late_slope(regret):
    """Mean growth per pull of a regret curve over its second half."""
    regret = np.asarray(regret, dtype=float)
    half = len(regret) // 2
    return float((regret[-1] - regret[half - 1]) / (len(regret) - half))


@app.function
def late_slopes(regret_runs):
    """Mean late slope of many runs and two standard errors of that mean (one regret curve per row)."""
    slopes = np.array([late_slope(r) for r in np.atleast_2d(regret_runs)])
    two_se = 2.0 * slopes.std(ddof=1) / math.sqrt(len(slopes)) if len(slopes) > 1 else 0.0
    return float(slopes.mean()), float(two_se)


@app.function
def late_mean(per_pull):
    """Mean of a per-pull quantity over all runs and over the second half of the pulls: the window of late_slope."""
    per_pull = np.atleast_2d(per_pull)
    return float(per_pull[:, per_pull.shape[1] // 2:].mean())


@app.function
def stuck_runs(actions, means, window):
    """Number of runs whose most pulled arm over the last `window` pulls is not the best arm."""
    tail = np.atleast_2d(actions)[:, -window:]
    favourite = np.argmax(pull_counts(tail, len(means)), axis=1)
    return int(np.sum(favourite != int(np.argmax(means))))


@app.function
def run_eps_greedy(means, eps, horizon, runs, seed):
    """Epsilon-greedy on Bernoulli arms, `runs` seeded runs side by side.

    Q(a) is the sample mean, 0 before the first pull (Sutton and Barto, section 2.2). Ties break at random.
    Returns (actions, rewards), each of the shape (runs, horizon).
    """
    means = np.asarray(means, dtype=float)
    k = len(means)
    rng = np.random.default_rng(seed)
    counts, sums = np.zeros((runs, k)), np.zeros((runs, k))
    rows = np.arange(runs)
    actions = np.empty((runs, horizon), dtype=np.int64)
    rewards = np.empty((runs, horizon))
    for t in range(horizon):
        greedy = np.argmax(sums / np.maximum(counts, 1.0) + 1e-9 * rng.random((runs, k)), axis=1)
        a = np.where(rng.random(runs) < eps, rng.integers(0, k, runs), greedy)
        r = (rng.random(runs) < means[a]).astype(float)
        counts[rows, a] += 1.0
        sums[rows, a] += r
        actions[:, t], rewards[:, t] = a, r
    return actions, rewards


@app.function
def q_before_each_pull(actions, rewards, n_arms):
    """Q(a) before each pull: the mean reward of the earlier pulls of arm a, 0 before its first pull.

    actions and rewards have the shape (runs, T). The result has the shape (runs, T, n_arms).
    """
    actions = np.atleast_2d(actions)
    rewards = np.atleast_2d(np.asarray(rewards, dtype=float))
    hit = (actions[..., None] == np.arange(n_arms)).astype(float)
    counts = np.cumsum(hit, axis=1) - hit
    sums = np.cumsum(hit * rewards[..., None], axis=1) - hit * rewards[..., None]
    return sums / np.maximum(counts, 1.0)


@app.function
def greedy_gap_before_each_pull(means, actions, rewards):
    """Gap of the greedy arm before each pull, given the history: the mean Delta_a over the arms that tie for the largest Q(a)."""
    gaps = arm_gaps(means)
    q = q_before_each_pull(actions, rewards, len(gaps))
    top = q == q.max(axis=-1, keepdims=True)
    return (top * gaps).sum(axis=-1) / top.sum(axis=-1)


@app.function
def expected_cost_per_pull(eps, means, actions, rewards):
    """E[Delta_{a_t} | history] of epsilon-greedy: eps times the mean gap plus (1 - eps) times the gap of the greedy arm."""
    return eps_greedy_floor(eps, means) + (1.0 - eps) * greedy_gap_before_each_pull(means, actions, rewards)


@app.function
def greedy_lock_in(means):
    """Pure greedy (epsilon = 0, Q = 0 before the first pull, random ties) keeps arm a forever with probability mu_a / sum_b mu_b."""
    means = np.asarray(means, dtype=float)
    return means / means.sum()


@app.function
def greedy_lock_in_slope(means):
    """Expected regret per pull of pure greedy after its lock-in: sum_a Delta_a mu_a / sum_b mu_b."""
    return float(arm_gaps(means) @ greedy_lock_in(means))


@app.function
def ucb_index(q, n, t, c):
    """U(a) = Q(a) + c sqrt(ln t / N(a)) (Sutton and Barto, eq. 2.10). An untried arm (N = 0) gets +inf."""
    n = np.asarray(n, dtype=float)
    bonus = c * np.sqrt(math.log(t) / np.maximum(n, 1.0))
    return np.where(n > 0, np.asarray(q, dtype=float) + bonus, np.inf)


@app.function
def run_ucb(means, c, horizon, runs, seed, noise_free=False):
    """UCB on Bernoulli arms: at pull t = 1, 2, ... take the arm with the largest U(a).

    An untried arm goes first. Ties break at random, among untried arms and among equal indices.
    With noise_free=True each pull pays exactly mu_a. Returns (actions, rewards), each of the shape (runs, horizon).
    """
    means = np.asarray(means, dtype=float)
    k = len(means)
    rng = np.random.default_rng(seed)
    counts, sums = np.zeros((runs, k)), np.zeros((runs, k))
    rows = np.arange(runs)
    actions = np.empty((runs, horizon), dtype=np.int64)
    rewards = np.empty((runs, horizon))
    for t in range(1, horizon + 1):
        tie = rng.random((runs, k))
        if t <= k:
            # Pull t takes a random untried arm, so the first k pulls try every arm once, in a random order.
            a = np.argmax((counts == 0) * (1.0 + tie), axis=1)
        else:
            a = np.argmax(ucb_index(sums / np.maximum(counts, 1.0), counts, t, c) + 1e-9 * tie, axis=1)
        r = means[a] if noise_free else (rng.random(runs) < means[a]).astype(float)
        counts[rows, a] += 1.0
        sums[rows, a] += r
        actions[:, t - 1], rewards[:, t - 1] = a, r
    return actions, rewards


@app.function
def ucb_snapshot(actions, rewards, t, c, n_arms):
    """N(a), Q(a), the bonus and U(a) of one run at pull t, from the t - 1 pulls before it."""
    past_a = np.asarray(actions)[: t - 1]
    past_r = np.asarray(rewards)[: t - 1]
    n = pull_counts(past_a, n_arms).astype(float)
    sums = np.array([past_r[past_a == a].sum() for a in range(n_arms)])
    q = sums / np.maximum(n, 1.0)
    u = ucb_index(q, n, t, c)
    return {"n": n, "q": q, "bonus": u - q, "u": u}


@app.function
def hoeffding_miss_bound(c, t):
    """For N independent rewards in [0, 1]: P(mu_a > Q(a) + c sqrt(ln t / N)) <= exp(-2 c^2 ln t) = t^(-2 c^2) (Hoeffding)."""
    return float(t) ** (-2.0 * c * c)


@app.function
def noise_free_pull_bound(c, gap, horizon):
    """With exact rewards, UCB pulls an arm with the gap Delta > 0 at most c^2 ln T / Delta^2 + 1 times (derived here)."""
    return c * c * np.log(horizon) / gap**2 + 1.0


@app.function
def noise_free_regret_bound(c, means, horizon):
    """sum over the worse arms of Delta_a (c^2 ln T / Delta_a^2 + 1). The horizon T can be an array."""
    return sum(d * noise_free_pull_bound(c, d, horizon) for d in arm_gaps(means) if d > 0)


@app.function
def noisy_regret_bound(c, means, horizon):
    """For rewards in [0, 1] and c > 1: E[regret_T] <= sum_{a: Delta_a > 0} (4 c^2 ln T / Delta_a + c^2 / (c^2 - 1)).

    Bubeck and Cesa-Bianchi (2012), theorem 2.1 and eq. 2.4, with alpha = 2 c^2: their bonus sqrt(alpha ln t / (2 N(a)))
    is c sqrt(ln t / N(a)). The theorem needs alpha > 2, so the result is inf (no guarantee) for c <= 1.
    """
    if c <= 1.0:
        return math.inf
    return float(sum(4.0 * c * c * math.log(horizon) / d + c * c / (c * c - 1.0) for d in arm_gaps(means) if d > 0))


@app.function
def tex_number(x, decimals):
    """x >= 0 as LaTeX text with at least two significant digits: `decimals` decimals, or m x 10^e below 10^(1 - decimals).

    The mantissa is rounded first, so 9.98e-4 prints as 1.0 x 10^-3. Zero prints with `decimals` decimals.
    """
    if x == 0.0 or x >= 10.0 ** (1 - decimals):
        return f"{x:.{decimals}f}"
    mantissa, exponent = f"{x:.1e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does the regret of a bandit algorithm measure?",
         "The expected reward lost against an oracle that always pulls the best arm. "
         "It equals T mu* - $\\sum_{t}$ $\\mu_{a_t}$, and grouped by arm, $\\sum_{a}$ $\\Delta_{a}$ $N_{T}$(a)."),
        ("Why does epsilon-greedy with a fixed epsilon have linear regret?",
         "A share epsilon of all pulls stays random forever. Each random pull costs the mean gap on average. "
         "So the regret grows by at least epsilon times the mean gap per pull. "
         "It grows by exactly that once the greedy arm is the best arm."),
        ("Write the UCB rule and name each part.",
         "$a_{t}$ = $\\arg\\max_{a}$ (Q(a) + c sqrt(ln t / N(a))). An untried arm goes first. Q(a): sample mean. "
         "N(a): pulls of arm a. c: exploration weight. t: the current pull."),
        ("Why does the UCB bonus shrink with N(a) but grow with t?",
         "More pulls make Q(a) more certain, so the bonus falls like 1/sqrt(N(a)). "
         "For c > 0, the slow growth of ln t lifts a neglected arm until UCB checks it again."),
        ("Without reward noise, how often does UCB pull a worse arm with the gap Delta?",
         "At most $c^{2}$ ln T / $\\Delta^{2}$ + 1 times. So its regret grows like ln T, not like T."),
        ("What goes wrong when c is too small?",
         "For a fixed N(a), the bound P($\\mu_{a}$ > U(a)) <= $t^{-2 c^2}$ comes close to 1 and guarantees little. "
         "After unlucky rewards, U(a) of the best arm can stay below a worse mean for a long time. "
         "UCB then keeps the worse arm, like greedy. "
         "For c > 1, the expected regret still grows like ln T (Bubeck and Cesa-Bianchi 2012, theorem 2.1)."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Expected value: outcomes times chances",
         "The expected value of a random outcome is the sum of each outcome times its chance."),
        ("T2", "Means add up over sums",
         "The expected value of a sum of random numbers is the sum of their expected values."),
        ("T3", "Averages: spread shrinks by root N",
         r"The mean of $N$ independent samples with spread $\sigma$ has the spread $\sigma/\sqrt{N}$."),
        ("T4", "Log grows without end, but slowly",
         r"$\ln t$ grows without bound, and $\ln t / t^p$ goes to 0 for every power $p > 0$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("R", "Regret sums the gaps of pulls", ["T2"]),
        ("F", "Random pulls set a linear floor", ["R", "T1"]),
        ("B", "Bonus is a confidence width", ["T3"]),
        ("U", "Worse arms: about log T pulls", ["B", "T4"]),
        ("G", "Log regret beats the linear floor", ["F", "U"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "An arm pays 1 with chance 0.7, else 0. What does one pull pay on average?",
         "0.7", ["1", "0.5"],
         r"Weigh each outcome by its chance: $0.7 \cdot 1 + 0.3 \cdot 0 = 0.7$. "
         "The answer 1 takes the most likely outcome. The answer 0.5 gives both outcomes the same weight. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        ("footing", "One reward has the standard deviation 0.5. What is the standard deviation of the mean of 100 rewards?",
         "0.05", ["0.005", "0.5"],
         r"The spread of a mean falls like $1/\sqrt{N}$: $0.5/\sqrt{100} = 0.05$. "
         "The answer 0.005 divides by N instead of its square root. The answer 0.5 forgets that averaging cancels noise. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        ("footing", "t grows from 100 to 10,000. By which factor does ln t grow?",
         "2", ["100", "10"],
         r"$\ln 10^4 = 2 \ln 10^2$: a logarithm turns the factor 100 into a sum. "
         r"The answer 100 is the factor of t itself. The answer 10 is the factor of $\sqrt{t}$. "
         "If this was new, read [Entropy and KL divergence](../foundations/08_entropy_kl.py), section 1."),
        (1, "ε = 0.1 on arms with the mean gap 0.2. How fast does the regret grow per pull, at least, forever?",
         "0.02", ["0.00", "0.20", "0.10"],
         r"A share $\varepsilon$ of the pulls stays random, and each one costs the mean gap 0.2 on average (T1). "
         r"So the floor is $0.1 \cdot 0.2 = 0.02$. The answer 0.00 forgets that the random pulls never stop. "
         "The answer 0.20 charges the mean gap on every pull. The answer 0.10 counts only the share of random pulls."),
        (1, "Pure greedy, ε = 0, on the arms 0.7, 0.5 and 0.3. What does it do?",
         "It keeps the first arm that pays 1",
         ["It finds the best arm after a few pulls", "It switches arm after every failure"],
         "All Q(a) start at 0, and a failure keeps them at 0. The first arm that pays 1 keeps the lead forever. "
         "It is the best arm only with the chance 0.7/1.5 = 0.47. "
         "The trap assumes that greedy pulls teach it which arm is best."),
        (2, "At the same pull t, arm 2 has N = 4 pulls and arm 3 has N = 16. How do their bonuses compare?",
         "Arm 2 has twice the bonus of arm 3",
         ["Arm 2 has four times the bonus of arm 3", "Both arms have the same bonus"],
         r"The bonus is $c\sqrt{\ln t / N(a)}$, so four times the pulls halve it (T3). "
         "The answer four times forgets the square root. The same bonus would ignore N(a)."),
        (2, "No reward noise, c = 1, and an arm with the gap 0.2. At most how many pulls of 1,000 does UCB give it?",
         "About 174", ["About 36", "About 333"],
         r"A worse arm wins only while its bonus covers its gap: $c\sqrt{\ln T / N} \ge \Delta$. "
         r"So $N \le c^2 \ln T / \Delta^2 + 1 = 6.91/0.04 + 1 \approx 174$. "
         r"The answer 36 divides by $\Delta$ instead of $\Delta^2$. The answer 333 spreads the pulls evenly over the arms."),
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
def test_regret_two_ways_match_a_plain_loop():
    rng = np.random.default_rng(0)
    for _ in range(20):
        k = int(rng.integers(2, 6))
        means = rng.random(k)
        actions = rng.integers(0, k, int(rng.integers(1, 300)))
        loop = 0.0
        for a in actions:
            loop += max(means) - means[a]
        assert abs(float(regret_curve(means, actions)[-1]) - loop) < 1e-9
        assert abs(float(regret_by_arm(means, pull_counts(actions, k))) - loop) < 1e-9


@app.function
def test_eps_greedy_slope_matches_the_floor():
    # The best arm sits at index 1, so a greedy step that ignores Q(a) shows up in the slope.
    # 2,000 runs estimate the slope over pulls 1,501 to 3,000 with a standard error near 0.23 % of the floor.
    # At the gap 0.3 greedy mistakes add nothing measurable to that slope: none in 16 seeds of 2,000 runs.
    # The 3 % tolerance is about 13 standard errors: a correct simulation fails with a probability below 1e-9.
    means = arm_means(0.3)[[1, 0, 2]]
    actions, _ = run_eps_greedy(means, 0.1, 3000, 2000, seed=3)
    regret = regret_curve(means, actions).mean(axis=0)
    floor = eps_greedy_floor(0.1, means)
    assert abs(late_slope(regret) / floor - 1.0) < 0.03
    assert regret[-1] >= floor * 3000


@app.function
def test_greedy_pulls_follow_the_largest_q():
    # A plain loop recomputes Q(a) before each pull, with Q(a) = 0 before the first pull of arm a.
    # With epsilon = 0 every pull is greedy, so it must take an arm with the largest Q(a).
    means = arm_means(0.2)[[2, 0, 1]]
    for eps in (0.0, 0.2):
        actions, rewards = run_eps_greedy(means, eps, 300, 20, seed=11)
        greedy_gap = greedy_gap_before_each_pull(means, actions, rewards)
        for run in range(20):
            counts, sums = [0, 0, 0], [0.0, 0.0, 0.0]
            for t in range(300):
                q = [sums[a] / counts[a] if counts[a] else 0.0 for a in range(3)]
                top = [a for a in range(3) if q[a] == max(q)]
                assert abs(greedy_gap[run, t] - sum(max(means) - means[a] for a in top) / len(top)) < 1e-12
                a = int(actions[run, t])
                assert eps > 0.0 or a in top
                counts[a] += 1
                sums[a] += float(rewards[run, t])


@app.function
def test_greedy_locks_onto_the_first_arm_that_pays():
    # Pure greedy: all Q(a) tie at 0 until the first reward 1, and that arm keeps the lead forever.
    # 6,000 runs: each share has a standard error of at most 0.0065, and the late slope one near 0.002.
    # The tolerances 0.04 and 0.012 are about 6 standard errors. Exact binomial and multinomial tails
    # give a false-failure probability near 3e-9 for all checks together.
    means = arm_means(0.2)[[1, 2, 0]]
    runs = 6000
    actions, rewards = run_eps_greedy(means, 0.0, 60, runs, seed=4)
    assert np.all(rewards.max(axis=1) == 1.0)
    first_success = np.argmax(rewards > 0, axis=1)
    locked = actions[np.arange(runs), first_success]
    after = np.arange(60)[None, :] >= first_success[:, None]
    assert np.all((actions == locked[:, None]) | ~after)
    assert np.all(np.abs(np.bincount(locked, minlength=3) / runs - greedy_lock_in(means)) < 0.04)
    assert np.all(np.abs(np.bincount(actions[:, 0], minlength=3) / runs - 1.0 / 3.0) < 0.04)
    assert abs(late_slope(regret_curve(means, actions).mean(axis=0)) - greedy_lock_in_slope(means)) < 0.012


@app.function
def test_expected_cost_per_pull_matches_the_measured_slope():
    # Each late pull adds Delta_{a_t} minus its expected cost given the history: a martingale difference in [-0.1, 0.1].
    # 400 runs x 500 late pulls: Azuma-Hoeffding bounds P(|mean| >= 0.0015) by 2 exp(-200,000 * 0.0015^2 / 0.02) < 1e-9.
    means = arm_means(0.05)[[1, 2, 0]]
    eps = 0.05
    actions, rewards = run_eps_greedy(means, eps, 1000, 400, seed=8)
    measured = late_slope(regret_curve(means, actions).mean(axis=0))
    expected = late_mean(expected_cost_per_pull(eps, means, actions, rewards))
    assert expected >= eps_greedy_floor(eps, means)
    assert abs(measured - expected) < 0.0015


@app.function
def test_bonus_bound_against_exact_binomial_tails():
    # The event mu_a > U(a) is Q < mu_a - w. Its exact probability is a sum of binomial terms.
    for p in (0.05, 0.3, 0.5, 0.7, 0.95):
        for n in (1, 3, 10, 40, 200):
            for t in (2, 10, 100, 1000):
                for c in (0.1, 0.3, 0.5, 1.0, math.sqrt(2.0)):
                    w = c * math.sqrt(math.log(t) / n)
                    k_max = math.floor(n * (p - w) + 1e-12)
                    exact = sum(math.comb(n, k) * p**k * (1.0 - p) ** (n - k) for k in range(k_max + 1))
                    assert exact <= hoeffding_miss_bound(c, t) + 1e-12


@app.function
def test_noise_free_ucb_respects_the_pull_bound():
    for c in (0.0, 0.5, 1.0, 2.0):
        for gap in (0.05, 0.25, 0.4):
            means = arm_means(gap)
            for horizon in (50, 2000):
                actions, _ = run_ucb(means, c, horizon, 1, seed=5, noise_free=True)
                counts = pull_counts(actions[0], len(means))
                for a, d in enumerate(arm_gaps(means)):
                    if d > 0:
                        assert counts[a] <= noise_free_pull_bound(c, d, horizon) + 1e-9
                assert regret_curve(means, actions[0])[-1] <= noise_free_regret_bound(c, means, horizon) + 1e-9


@app.function
def test_noisy_ucb_stays_below_the_theorem_bound():
    # Eq. 2.4 of Bubeck and Cesa-Bianchi (2012), rewards in [0, 1]: sum_a (2 alpha ln n / Delta_a + alpha / (alpha - 2)).
    # c = sqrt 2 is alpha = 4: 8 ln n / Delta + 2. c = 2 is alpha = 8: 16 ln n / Delta + 4/3. n = 100,000 is the teach-back.
    means = arm_means(0.2)
    for c, scale, extra in ((math.sqrt(2.0), 8.0, 2.0), (2.0, 16.0, 4.0 / 3.0)):
        for n in (2000, 100_000):
            exact = sum(scale * math.log(n) / d + extra for d in (0.2, 0.4))
            assert abs(noisy_regret_bound(c, means, n) - exact) < 1e-9
    assert noisy_regret_bound(1.0, means, 2000) == math.inf
    # 200 noisy runs of 2,000 pulls. The mean regret is about 61 and 97, against the bounds 460 and 915.
    # Each pull adds a gap of at most 0.4, so a run has a regret in [0, 800]. The check at c = 2 cannot fail.
    # At c = sqrt 2, 2,000 other runs give the mean 60.3 with a standard error of 0.24. For a true mean up to 70,
    # Hoeffding bounds P(mean of 200 runs > 460) by exp(-2 * 200 * 390^2 / 800^2) < 1e-40.
    for c in (math.sqrt(2.0), 2.0):
        actions, _ = run_ucb(means, c, 2000, 200, seed=6)
        assert regret_curve(means, actions)[:, -1].mean() <= noisy_regret_bound(c, means, 2000)


@app.function
def test_ucb_pulls_an_arm_with_the_largest_index():
    means = arm_means(0.15)
    for c in (0.0, 0.7, 2.0):
        actions, rewards = run_ucb(means, c, 300, 2, seed=9)
        for run in range(2):
            counts, sums = [0, 0, 0], [0.0, 0.0, 0.0]
            for t in range(1, 301):
                index = [math.inf if counts[a] == 0 else sums[a] / counts[a] + c * math.sqrt(math.log(t) / counts[a])
                         for a in range(3)]
                a = int(actions[run, t - 1])
                assert index[a] >= max(index) - 1e-6
                snapshot = ucb_snapshot(actions[run], rewards[run], t, c, 3)
                assert snapshot["u"][a] >= np.max(snapshot["u"]) - 1e-6
                counts[a] += 1
                sums[a] += float(rewards[run, t - 1])


@app.function
def test_late_slopes_and_stuck_runs_on_built_cases():
    slopes = [0.5, 1.0, 2.0, 4.0]
    steps = np.arange(1, 101)
    mean, two_se = late_slopes(np.array([s * steps + 3.0 for s in slopes]))
    m = sum(slopes) / len(slopes)
    sd = math.sqrt(sum((s - m) ** 2 for s in slopes) / (len(slopes) - 1))
    assert abs(mean - m) < 1e-12 and abs(two_se - 2.0 * sd / math.sqrt(len(slopes))) < 1e-12
    # Run 1 ends on arm 2, run 2 ends on the best arm 1, run 3 stays on arm 3.
    actions = np.array([[0] * 50 + [1] * 50, [1] * 40 + [0] * 60, [2] * 100])
    assert stuck_runs(actions, arm_means(0.2), 50) == 2


@app.function
def test_ucb_tries_every_arm_first_in_random_order():
    # 3,000 runs: each arm comes first about 1,000 times, with a standard deviation of 26.
    # The tolerance 200 is about 7.7 standard deviations, so a correct simulation fails with a probability below 1e-13.
    for c in (0.0, 1.0):
        actions, _ = run_ucb(arm_means(0.3), c, 3, 3000, seed=1)
        assert all(sorted(run.tolist()) == [0, 1, 2] for run in actions)
        assert np.all(np.abs(np.bincount(actions[:, 0], minlength=3) - 1000) < 200)


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Footing: one pull of a 0.7 arm pays 0.7 on average; ln t grows by the factor 2.
    assert abs(float(expected_rewards([0.7, 0.3], [0])[-1]) - 0.7) < 1e-12
    ln_ratio = (noise_free_pull_bound(1.0, 1.0, 10_000) - 1.0) / (noise_free_pull_bound(1.0, 1.0, 100) - 1.0)
    assert abs(ln_ratio - 2.0) < 1e-12
    # The mean of 100 rewards with the standard deviation 0.5: 20,000 seeded means. The sample standard deviation
    # has a relative standard error of about 1 / sqrt(2 * 20,000) = 0.5 %; a 5 % tolerance fails with p < 1e-20.
    rng = np.random.default_rng(5)
    spread = float((rng.random((20_000, 100)) < 0.5).mean(axis=1).std())
    assert abs(spread / 0.05 - 1.0) < 0.05
    # Section 1: the mean gap 0.2, the floor 0.02 at epsilon 0.1, the lock-in chance 0.47 of the best arm.
    means = arm_means(0.2)
    assert abs(mean_gap(means) - 0.2) < 1e-12 and abs(eps_greedy_floor(0.1, means) - 0.02) < 1e-12
    assert abs(greedy_lock_in(means)[0] - 0.47) < 5e-3
    # Section 2: four times the pulls halve the bonus; the noise-free allowance 174 (the traps 36 and 333).
    u = ucb_index([0.0, 0.0], [4, 16], 100, 1.0)
    assert abs(u[0] / u[1] - 2.0) < 1e-12
    assert round(float(noise_free_pull_bound(1.0, 0.2, 1000))) == 174 and abs(math.log(1000) / 0.04 - 172.69) < 0.01
    assert round(math.log(1000) / 0.2 + 1.0) == 36 and round(1000 / 3) == 333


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
    _state = {"light": "#246bce", "dark": "#75a7ff"}
    _uncertainty = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    # The plots use the light colors of the same roles. Truth is black, neutral results are dark gray.
    PLOT = {
        "state": _state["light"],
        "uncertainty": _uncertainty["light"],
        "data": DATA["light"],
        "weight": WEIGHT["light"],
        "model": MODEL["light"],
        "truth": "#222222",
        "neutral": "#444444",
        "before": "#888888",
    }
    # Simulation size of the plots: 20 seeded runs of 1,000 pulls, at most 20,000 steps for each algorithm.
    HORIZON, RUNS, LAST = 1000, 20, 100
    SEED_EG, SEED_UCB = 1, 2
    return DATA, HORIZON, LAST, MODEL, ObservablePlot, PLOT, RUNS, SEED_EG, SEED_UCB, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Bandits: epsilon-greedy, UCB and regret

    A robot arm knows several ways to grasp a part, and each way succeeds with an unknown probability.
    It must find the best way while it works: each grasp with a worse way costs expected successes.
    This notebook measures that cost, the regret, for two exploration rules.

    | Where this idea lives in the repository | File |
    |---|---|
    | RL laboratory: the exercises, DQN and its exploration | [`reinforcement_learning/README.md`](../../reinforcement_learning/README.md) |
    | Epsilon-greedy action selection in `DQN.take_action` | [`reinforcement_learning/exercises/ex2_dqn.py`](../../reinforcement_learning/exercises/ex2_dqn.py) |
    | The `epsilon` value that you tune for DQN | [`reinforcement_learning/exercises/ex2_dqn_config.py`](../../reinforcement_learning/exercises/ex2_dqn_config.py) |

    Notation: arm $a$ pays the reward 1 with probability $\mu_a$, else 0.
    The arms have the means $\mu = (\tfrac12 + \Delta,\ \tfrac12,\ \tfrac12 - \Delta)$, so arm 1 is the best arm.
    $\mu^* = \max_a \mu_a$ is its mean, and $\Delta_a = \mu^* - \mu_a$ is the gap of arm $a$.
    $N(a)$ counts the pulls of arm $a$. $Q(a)$ is the mean reward of these pulls, and 0 before the first pull.

    Sources: Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, sections 2.2 and 2.7.
    Lattimore and Szepesvári (2020), *Bandit Algorithms*, chapters 4 and 7.
    Bubeck and Cesa-Bianchi (2012), *Foundations and Trends in Machine Learning* 5(1), section 2.2.
    Auer, Cesa-Bianchi and Fischer (2002), *Machine Learning* 47. Hoeffding (1963), *JASA* 58.
    This notebook derives the floor of epsilon-greedy, the lock-in of pure greedy and the noise-free UCB bound.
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
    ## 1. Regret: the price of learning

    How do you score a rule that must learn while it works? Compare it with an oracle that knows the best arm.
    The best arm pays $\mu^*$ per pull on average, so the oracle collects $T\mu^*$ in $T$ pulls.
    The robot pulls arm $a_t$ at pull $t$. The mean of a sum is the sum of the means (T2).
    So the robot collects $\sum_t \mu_{a_t}$ on average.
    The difference is the regret: $\text{regret}_T = T\mu^* - \sum_t \mu_{a_t}$.
    Each pull of arm $a$ adds its gap $\Delta_a$, so the regret also equals $\sum_a \Delta_a N_T(a)$.
    Which rule keeps this sum small? Epsilon-greedy pulls a random arm with probability $\varepsilon$, else the arm with the largest $Q(a)$.
    Why random pulls? Without them, greedy can lock onto a worse arm. All $Q(a)$ start at 0, so the first arm that pays 1 keeps the lead.
    The random pulls break such a lock, but they never stop. Each one costs the mean gap $\bar\Delta$ on average (T1).
    So the regret grows by at least $\varepsilon\bar\Delta$ per pull, without end.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, HORIZON, MODEL, TangleLatex, WEIGHT, mo):
    regret_box = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{regret}_T &= \note{hz}{\tangle{T}} \cdot \mu^* - \sum_{t=1}^{T} \mu_{a_t} \\"
                r"\Delta &= \note{gp}{\tangle{gap}}, \qquad \varepsilon = \note{ex}{\tangle{eps}}"
                r"\end{aligned}"
            ),
            parameters={
                "T": {"value": HORIZON, "min_value": 100, "max_value": HORIZON, "step": 50, "digits": 0, "color": MODEL},
                "gap": {"value": 0.2, "min_value": 0.05, "max_value": 0.45, "step": 0.01, "digits": 2, "color": DATA},
                "eps": {"value": 0.1, "min_value": 0.0, "max_value": 0.5, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={
                "hz": "horizon: number of pulls",
                "gp": "step between neighbouring mean rewards",
                "ex": "chance of a uniformly random pull",
            },
            theme="light",
        )
    )
    return (regret_box,)


@app.cell(hide_code=True)
def _(HORIZON, ObservablePlot, PLOT, RUNS, SEED_EG, mo, regret_box):
    _v, _v0 = regret_box.values, regret_box.committed_values
    _T, _T0 = int(round(_v["T"])), int(round(_v0["T"]))
    means1 = arm_means(_v["gap"])
    eg_actions, eg_rewards = run_eps_greedy(means1, _v["eps"], HORIZON, RUNS, SEED_EG)
    eg_regret = regret_curve(means1, eg_actions)
    eg_mean = eg_regret.mean(axis=0)
    if (_v0["gap"], _v0["eps"]) == (_v["gap"], _v["eps"]):
        _mean0 = eg_mean
    else:
        _m0 = arm_means(_v0["gap"])
        _mean0 = regret_curve(_m0, run_eps_greedy(_m0, _v0["eps"], HORIZON, RUNS, SEED_EG)[0]).mean(axis=0)
    floor_rate = eps_greedy_floor(_v["eps"], means1)
    _ts = np.unique(np.linspace(1, _T, 150).astype(int))
    _ts0 = np.unique(np.linspace(1, _T0, 150).astype(int))
    _runs = [{"t": int(t), "regret": float(eg_regret[r, t - 1]), "run": r} for r in range(RUNS) for t in _ts]
    _mean = [{"t": int(t), "regret": float(eg_mean[t - 1])} for t in _ts]
    _before = [{"t": int(t), "regret": float(_mean0[t - 1])} for t in _ts0]
    _floor = [{"t": 0, "regret": 0.0}, {"t": _T, "regret": floor_rate * _T}]
    _ymax = 1.05 * max(float(eg_regret[:, :_T].max()), floor_rate * _T, 1.0)
    regret_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "pull t", domain: [0, T] },
            y: { label: "regret", grid: true, domain: [0, ymax] },
            marks: [
                Plot.ruleY([0]),
                Plot.line(runs, { x: "t", y: "regret", z: "run", stroke: colors.weight, strokeOpacity: 0.25 }),
                Plot.line(floor, { x: "t", y: "regret", stroke: colors.neutral, strokeWidth: 1.5 }),
                Plot.line(before, { x: "t", y: "regret", stroke: colors.before, strokeDasharray: "4,4", strokeWidth: 1.5, clip: true }),
                Plot.line(mean, { x: "t", y: "regret", stroke: colors.weight, strokeWidth: 3 }),
            ],
        })
        """,
        variables={"runs": _runs, "mean": _mean, "before": _before, "floor": _floor, "T": _T, "ymax": _ymax, "colors": PLOT},
        width=460,
        height=230,
    )
    _counts = pull_counts(eg_actions[:, :_T], len(means1)).mean(axis=0)
    _gaps = arm_gaps(means1)
    _bars = [{"arm": f"arm {a + 1}", "n": float(_counts[a]), "label": f"Δ{'₁₂₃'[a]} = {_gaps[a]:.2f}"}
             for a in range(len(means1))]
    pulls_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: null, domain: bars.map(d => d.arm), padding: 0.3 },
            y: { label: "mean pulls N(a)", grid: true, domain: [0, 1.2 * d3.max(bars, d => d.n)] },
            marks: [
                Plot.barY(bars, { x: "arm", y: "n", fill: colors.data }),
                Plot.text(bars, { x: "arm", y: "n", text: "label", dy: -8 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars, "colors": PLOT},
        width=250,
        height=230,
    )
    # The mean of 20 integer counts is a multiple of 0.05, so two decimals show N_T(a) exactly.
    # The shown regret follows from the shown reward. It rounds the exact regret, and both lines add up on screen.
    _best = float(means1.max())
    _collected = round(float(expected_rewards(means1, eg_actions[:, :_T])[:, -1].mean()), 1)
    _shown = round(_T * _best - _collected, 1)
    _terms = " + ".join(f"{_gaps[a]:.2f} \\cdot {_counts[a]:.2f}" for a in range(len(means1)) if _gaps[a] > 0)
    mo.vstack(
        [
            regret_box,
            mo.hstack([regret_plot, pulls_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Mean of {RUNS} seeded runs after $T = {_T}$ pulls:
                $T\mu^* - \sum_t \mu_{{a_t}} = {_T} \cdot {_best:.2f} - {_collected:.1f} = {_shown:.1f}$.
                Grouped by arm: $\sum_a \Delta_a N_T(a) = {_terms} = {_shown:.1f}$.
                The random pulls alone cost $\varepsilon\bar\Delta T = {floor_rate:.4f} \cdot {_T} = {floor_rate * _T:.1f}$: the dark gray line.
                Magenta: the regret of each run, thick for the mean. Teal bars: the mean pulls $N_T(a)$ of each arm, with its gap.
                While you drag, the dashed gray curve keeps the mean from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return eg_actions, eg_mean, eg_regret, eg_rewards, floor_rate, means1


@app.cell(hide_code=True)
def _(LAST, RUNS, eg_actions, eg_regret, eg_rewards, floor_rate, means1, mo, regret_box):
    _T = int(round(regret_box.values["T"]))
    _eps = regret_box.values["eps"]
    _window = min(LAST, _T)
    _stuck = stuck_runs(eg_actions[:, :_T], means1, _window)
    _slope, _two_se = late_slopes(eg_regret[:, :_T])
    # The split of expected_cost_per_pull: the floor plus (1 - eps) times the gap of the greedy arm (0 or more).
    _greedy_gap = late_mean(greedy_gap_before_each_pull(means1, eg_actions[:, :_T], eg_rewards[:, :_T]))
    _greedy = (1.0 - _eps) * _greedy_gap
    _expected = floor_rate + _greedy
    _price = ": the price of too little exploration" if _stuck else ""
    mo.md(rf"""
    **Analogy.** In a new town, each coffee at a worse café costs you some pleasure.
    The regret counts that loss against a friend who knew the best café from day one.

    **Do.** Predict first, then drag to check:

    1. Set $\varepsilon$ to 0. Does the regret stop growing?
    2. Set $\varepsilon$ to 0.3. How steep does the thick magenta line become?
    3. Look for an $\varepsilon$ that makes the thick line flat. Does such an $\varepsilon$ exist?

    **Observe.** Over the second half of the $T$ pulls, the regret grows by ${_slope:.4f} \pm {_two_se:.4f}$ per pull (two standard errors).
    The random pulls add the floor $\varepsilon\bar\Delta = {floor_rate:.4f}$, with the mean gap $\bar\Delta = {mean_gap(means1):.2f}$.
    The greedy pulls add $(1 - \varepsilon)\,\bar g = {tex_number(_greedy, 4)}$, where $\bar g = {tex_number(_greedy_gap, 4)}$ is the mean gap of the greedy arm.
    So the expected slope, given the history of each run, is ${_expected:.4f}$, never below the floor.
    The measured slope differs from it only by the luck of the random choices.
    Pure greedy, with $\varepsilon = 0$, keeps the first arm that pays 1. Its expected late slope is ${greedy_lock_in_slope(means1):.4f}$.
    In the last {_window} pulls, {_stuck} of {RUNS} runs pulled a worse arm most often{_price}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_regret = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_regret])
    return (check_regret,)


@app.cell(hide_code=True)
def _(check_regret, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_regret.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. UCB: optimism with a shrinking bonus

    Section 1 leaves a dilemma. Random pulls cost a fixed share forever, and no random pulls risk a lock-in.
    Can exploration fade out by itself, where it is no longer needed?
    UCB explores on purpose. It adds a bonus to each sample mean and pulls the arm with the largest sum $U(a)$:
    $a_t = \arg\max_a \big(Q(a) + c\sqrt{\ln t / N(a)}\big)$. An untried arm goes first.
    Why this bonus? The spread of a sample mean shrinks like $1/\sqrt{N(a)}$ (T3), and so does the bonus.
    Each pull of an arm shrinks its bonus. For $c > 0$, the slow growth of $\ln t$ lifts the bonus of a neglected arm again (T4).
    So UCB checks every arm forever, but ever more rarely.
    Without reward noise, a worse arm stays attractive only while its bonus exceeds its gap.
    That allows at most $c^2 \ln T / \Delta_a^2 + 1$ pulls of arm $a$, so the regret grows like $\ln T$, not like $T$.
    With noise, unlucky early rewards can push $Q$ of the best arm below a worse mean.
    A small $c$ then rarely corrects this, so the cap fails.
    For every $c > 1$, the expected regret still grows like $\ln T$ (Bubeck and Cesa-Bianchi 2012, theorem 2.1).
    """)
    return


@app.cell(hide_code=True)
def _(HORIZON, MODEL, TangleLatex, WEIGHT, mo):
    ucb_box = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"a_t = \arg\max_a \left( Q(a) + \note{cw}{\tangle{c}} \sqrt{\frac{\ln \note{tt}{\tangle{t}}}{N(a)}} \right)"
            ),
            parameters={
                "c": {"value": 0.75, "min_value": 0.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "t": {"value": 100, "min_value": 5, "max_value": HORIZON, "step": 5, "digits": 0, "pixels_per_step": 2,
                      "color": MODEL},
            },
            notes={
                "cw": "exploration weight: scales every bonus",
                "tt": "current pull; ln t lifts every bonus",
            },
            theme="light",
        )
    )
    return (ucb_box,)


@app.cell(hide_code=True)
def _(HORIZON, ObservablePlot, PLOT, RUNS, SEED_UCB, eg_mean, means1, mo, ucb_box):
    _c, _c0 = ucb_box.values["c"], ucb_box.committed_values["c"]
    ucb_t = int(round(ucb_box.values["t"]))
    ucb_actions, _rewards = run_ucb(means1, _c, HORIZON, RUNS, SEED_UCB)
    ucb_regret = regret_curve(means1, ucb_actions)
    ucb_mean = ucb_regret.mean(axis=0)
    if _c0 == _c:
        _mean0 = ucb_mean
    else:
        _mean0 = regret_curve(means1, run_ucb(means1, _c0, HORIZON, RUNS, SEED_UCB)[0]).mean(axis=0)
    snap = ucb_snapshot(ucb_actions[0], _rewards[0], ucb_t, _c, len(means1))
    _next = int(ucb_actions[0, ucb_t - 1])
    # Each bar reaches U(a). Only an untried arm (U = inf) gets a bar cut at the top of the plot.
    _finite = snap["u"][np.isfinite(snap["u"])]
    _cap = 1.1 * max(1.0, float(_finite.max()) if _finite.size else 1.0)
    _arms = [
        {"i": a + 1, "mu": float(means1[a]), "q": float(snap["q"][a]), "top": float(min(snap["u"][a], _cap)),
         "label": f"U = {snap['u'][a]:.2f}" if np.isfinite(snap["u"][a]) else "U = ∞", "next": a == _next}
        for a in range(len(means1))
    ]
    snap_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: null, domain: [0.5, 3.5], ticks: [1, 2, 3], tickFormat: d => "arm " + d },
            y: { label: "mean reward", grid: true, domain: [0, ymax] },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX(arms, { x: "i", y1: "q", y2: "top", stroke: colors.uncertainty, strokeWidth: 12, strokeOpacity: 0.6 }),
                Plot.link(arms, { x1: d => d.i - 0.3, x2: d => d.i + 0.3, y1: "mu", y2: "mu", stroke: colors.truth, strokeWidth: 2.5 }),
                Plot.dot(arms, { x: "i", y: "q", fill: colors.state, r: 6 }),
                Plot.text(arms, { x: "i", y: "top", text: "label", dy: -10 }),
                Plot.text(arms.filter(d => d.next), { x: "i", y: "top", text: d => "next pull", dy: -24, fontWeight: "bold" }),
            ],
        })
        """,
        variables={"arms": _arms, "ymax": _cap * 1.2, "colors": PLOT},
        width=280,
        height=240,
    )
    _ts = np.unique(np.linspace(1, HORIZON, 150).astype(int))
    _bound_curve = noise_free_regret_bound(_c, means1, _ts)
    _data_max = max(float(ucb_regret.max()), float(eg_mean.max()), 1.0)
    _ymax = 1.05 * max(_data_max, min(float(_bound_curve[-1]), 2.0 * _data_max))
    # The label of the dotted line goes on the side away from the bound line, so it cannot name the bound.
    # It is the last mark and has a white halo, so the lines that cross it cannot hide its letters.
    _label_dy = 14 if float(_bound_curve[-1]) > float(eg_mean[-1]) else -8
    ucb_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "pull t", domain: [0, H] },
            y: { label: "regret", grid: true, domain: [0, ymax] },
            marks: [
                Plot.ruleY([0]),
                Plot.line(runs, { x: "t", y: "regret", z: "run", stroke: colors.weight, strokeOpacity: 0.25 }),
                Plot.line(bound, { x: "t", y: "regret", stroke: colors.neutral, strokeWidth: 1.5, clip: true }),
                Plot.line(eg, { x: "t", y: "regret", stroke: colors.neutral, strokeWidth: 2, strokeDasharray: "1,3" }),
                Plot.line(before, { x: "t", y: "regret", stroke: colors.before, strokeDasharray: "4,4", strokeWidth: 1.5, clip: true }),
                Plot.line(mean, { x: "t", y: "regret", stroke: colors.weight, strokeWidth: 3 }),
                Plot.ruleX([t], { stroke: colors.model, strokeWidth: 1.5 }),
                Plot.text(eg.slice(-1), { x: "t", y: "regret", text: d => "ε-greedy, section 1", textAnchor: "end", dy: label_dy,
                                          fill: colors.neutral, stroke: "white", strokeWidth: 8, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={
            "runs": [{"t": int(t), "regret": float(ucb_regret[r, t - 1]), "run": r} for r in range(RUNS) for t in _ts],
            "mean": [{"t": int(t), "regret": float(ucb_mean[t - 1])} for t in _ts],
            "before": [{"t": int(t), "regret": float(_mean0[t - 1])} for t in _ts],
            "eg": [{"t": int(t), "regret": float(eg_mean[t - 1])} for t in _ts],
            "bound": [{"t": int(t), "regret": float(b)} for t, b in zip(_ts, _bound_curve)],
            "t": ucb_t,
            "H": HORIZON,
            "ymax": _ymax,
            "label_dy": _label_dy,
            "colors": PLOT,
        },
        width=440,
        height=240,
    )
    _table = "\n".join(
        ["| arm | $\\mu_a$ | $N(a)$ | $Q(a)$ | bonus $c\\sqrt{\\ln t / N(a)}$ | $U(a)$ |", "|---|---|---|---|---|---|"]
        + [f"| {a + 1} | {means1[a]:.2f} | {snap['n'][a]:.0f} | {snap['q'][a]:.3f} | {snap['bonus'][a]:.3f} | {snap['u'][a]:.3f} |"
           for a in range(len(means1))]
    )
    mo.vstack(
        [
            ucb_box,
            mo.hstack([snap_plot, ucb_plot], justify="start", gap=1),
            mo.md(_table),
            mo.md(
                rf"""
                The table shows run 1 before pull $t = {ucb_t}$, from its {ucb_t - 1} earlier pulls. UCB then pulls arm {_next + 1}: its $U(a)$ is the largest.
                Left: blue dots $Q(a)$, orange bars the bonus from $Q(a)$ up to $U(a)$, black lines the true means $\mu_a$.
                Right: the regret of {RUNS} UCB runs on the arms of section 1 in magenta, thick for the mean.
                Dotted dark gray: the mean regret of epsilon-greedy from section 1. Purple: pull $t$.
                Solid dark gray: the noise-free bound $c^2 \ln t \sum_{{a:\,\Delta_a>0}} 1/\Delta_a + \sum_a \Delta_a$.
                While you drag, the dashed gray curve keeps the UCB mean from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return snap, ucb_actions, ucb_mean, ucb_regret, ucb_t


@app.cell(hide_code=True)
def _(HORIZON, LAST, RUNS, eg_mean, means1, mo, snap, ucb_actions, ucb_box, ucb_mean, ucb_regret, ucb_t):
    _c = ucb_box.values["c"]
    _gaps = arm_gaps(means1)
    _worse = [a for a in range(len(means1)) if _gaps[a] > 0]
    _allowed = [float(noise_free_pull_bound(_c, _gaps[a], ucb_t)) for a in _worse]
    _over = any(snap["n"][a] > b for a, b in zip(_worse, _allowed))
    _pulls = " and ".join(f"{snap['n'][a]:.0f}" for a in _worse)
    _mean_pulls = pull_counts(ucb_actions, len(means1)).mean(axis=0)
    _above = int(np.sum(ucb_regret[:, -1] > noise_free_regret_bound(_c, means1, HORIZON)))
    _noise = "Reward noise pushed run 1 above this allowance." if _over else "Run 1 stays within this allowance."
    mo.md(rf"""
    **Analogy.** An optimist rates each café by the best average it could still have, given the visits so far.
    A worse café gets ever rarer visits, but never none.

    **Do.** Predict first, then drag to check:

    1. Drag $t$ down to 10. Which arm has the longest orange bar?
    2. Drag $t$ up to {HORIZON}. Note the pulls of the worse arms. Then raise $c$ to 2. Do they get more pulls or fewer?
    3. Set $c$ to 0. Does UCB still find the best arm in every run?

    **Observe.** In run 1, before pull $t = {ucb_t}$, the worse arms have {_pulls} pulls.
    Without noise, UCB allows at most {" and ".join(f"{b:.1f}" for b in _allowed)}. {_noise}
    After all {HORIZON} pulls, the worse arms have {" and ".join(f"{_mean_pulls[a]:.1f}" for a in _worse)} pulls on average over the {RUNS} runs.
    The final regret of {_above} of these runs lies above the noise-free bound, the solid dark gray line.
    The mean regret is {ucb_mean[-1]:.1f} for UCB and {eg_mean[-1]:.1f} for epsilon-greedy.
    In the last {LAST} pulls, {stuck_runs(ucb_actions, means1, LAST)} of {RUNS} UCB runs pulled a worse arm most often.
    For a fixed $N(a)$, $P\big(\mu_a > U(a)\big) \le t^{{-2c^2}} = {tex_number(hoeffding_miss_bound(_c, ucb_t), 3)}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ucb = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_ucb])
    return (check_ucb,)


@app.cell(hide_code=True)
def _(check_ucb, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_ucb.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the regret grouped by arm": mo.md(r"""
            Why group by arm? A pull costs only through the arm it picks, so all pulls of one arm cost the same gap.
            Write the regret as a sum over the pulls. Then group the pulls by arm:

            $$\text{regret}_T = T\mu^* - \sum_{t=1}^{T}\mu_{a_t} = \sum_{t=1}^{T}\big(\mu^* - \mu_{a_t}\big)
              = \sum_{t=1}^{T}\Delta_{a_t} = \sum_a \Delta_a\,N_T(a).$$

            The last step adds the gap of arm $a$ once for each of its $N_T(a)$ pulls.
            The best arm has the gap 0, so its pulls add nothing.
            Lattimore and Szepesvári (2020), section 4.5, call this the regret decomposition.
            The test `test_regret_two_ways_match_a_plain_loop` checks both forms against a loop over random pulls.
            """),
            "Derivation: the floor of epsilon-greedy": mo.md(r"""
            Why split each pull in two? Epsilon-greedy picks by one of two rules, and an expected cost weighs each rule by its chance (T1).
            At each pull, epsilon-greedy takes a uniformly random arm with probability $\varepsilon$.
            That arm has the expected gap $\bar\Delta = \tfrac1K \sum_a \Delta_a$.
            Otherwise it takes the greedy arm. Let $\bar g_t$ be the gap of the greedy arm before pull $t$, averaged over ties.
            Given the history, pull $t$ then costs

            $$\mathbb{E}[\Delta_{a_t} \mid \text{history}] = \varepsilon\,\bar\Delta + (1-\varepsilon)\,\bar g_t \;\ge\; \varepsilon\,\bar\Delta
              \qquad\Rightarrow\qquad \mathbb{E}[\text{regret}_T] \ge \varepsilon\,\bar\Delta\,T.$$

            Why may the bounds of single pulls add up? The mean of a sum is the sum of the means (T2).

            When the greedy arm is the best arm, $\bar g_t = 0$, and each pull costs exactly $\varepsilon\bar\Delta$ on average.
            For the arms of this notebook, $\bar\Delta = (0 + \Delta + 2\Delta)/3 = \Delta$. This notebook derives the floor.
            The test `test_eps_greedy_slope_matches_the_floor` measures the slope by Monte Carlo.
            The test `test_expected_cost_per_pull_matches_the_measured_slope` checks the split into random and greedy pulls.
            """),
            "Derivation: pure greedy locks onto the first arm that pays": mo.md(r"""
            Why does greedy stop exploring? Take $\varepsilon = 0$. All $Q(a)$ start at 0, and a failure keeps $Q(a)$ at 0.
            So all arms tie until the first reward 1, and each of these pulls takes a uniformly random arm.
            After that reward, the $Q$ of its arm stays above 0, and each other $Q$ stays at 0.
            So greedy keeps this arm forever. Arm $a$ pays first with a probability in proportion to $\mu_a / K$:

            $$P(\text{lock on } a) = \frac{\mu_a}{\sum_b \mu_b}, \qquad
              \mathbb{E}[\text{late slope}] = \frac{\sum_a \Delta_a\,\mu_a}{\sum_b \mu_b}.$$

            This notebook derives the lock-in. The test `test_greedy_locks_onto_the_first_arm_that_pays` checks it by Monte Carlo.
            The test `test_greedy_pulls_follow_the_largest_q` recomputes $Q(a)$ in a plain loop at each pull.
            """),
            "Derivation: the bonus is a confidence bound": mo.md(r"""
            Why a bonus of this size? It must cover the likely error of a sample mean, and that error shrinks like $1/\sqrt{N}$ (T3).
            Take $N$ independent rewards in $[0, 1]$ with the mean $\mu_a$ and the sample mean $Q$.
            Hoeffding's inequality (1963) bounds a sample mean that is too low:

            $$P\big(\mu_a - Q \ge w\big) \le e^{-2Nw^2}.$$

            Insert the bonus $w = c\sqrt{\ln t / N}$. Then $2Nw^2 = 2c^2 \ln t$, and

            $$P\big(\mu_a > U(a)\big) \le e^{-2c^2 \ln t} = t^{-2c^2}.$$

            A larger $c$ makes a miss rarer, and so does a later pull $t$.
            The test `test_bonus_bound_against_exact_binomial_tails` compares the bound with exact binomial sums.
            """),
            "Derivation: UCB pulls a worse arm about ln T times": mo.md(r"""
            Why start without noise? Then $Q(a) = \mu_a$ after the first pull of arm $a$, and only the bonus can make a worse arm win.
            UCB pulls a worse, tried arm $a$ at pull $t$ only if its index beats the best arm's index:

            $$\mu_a + c\sqrt{\ln t / N(a)} \;\ge\; \mu^* + c\sqrt{\ln t / N(a^*)} \;\ge\; \mu^*.$$

            So $c\sqrt{\ln t / N(a)} \ge \Delta_a$, which gives $N(a) \le c^2 \ln t / \Delta_a^2$ before the pull.
            The count grows only at a pull, and $\ln t \le \ln T$. So $N_T(a) \le c^2 \ln T / \Delta_a^2 + 1$.
            This count grows like $\ln T$, slower than any power of $T$ (T4).
            Insert this into the regret decomposition:

            $$\text{regret}_T \le \sum_{a:\,\Delta_a > 0} \Big(\frac{c^2 \ln T}{\Delta_a} + \Delta_a\Big).$$

            This notebook derives this noise-free bound.
            The test `test_noise_free_ucb_respects_the_pull_bound` runs UCB without noise and checks both bounds.
            The test `test_ucb_pulls_an_arm_with_the_largest_index` recomputes $U(a)$ in a plain loop at each pull.
            With noisy rewards in $[0, 1]$ and $c > 1$, Bubeck and Cesa-Bianchi (2012) prove a bound of the same $\ln T$ form.
            Their theorem 2.1 with $\alpha = 2c^2$ gives

            $$\mathbb{E}[\text{regret}_T] \le \sum_{a:\,\Delta_a > 0} \Big(\frac{4c^2 \ln T}{\Delta_a} + \frac{c^2}{c^2 - 1}\Big).$$

            Auer, Cesa-Bianchi and Fischer (2002, theorem 1) prove a similar bound for UCB1, which uses $c = \sqrt2$.
            The test `test_noisy_ucb_stays_below_the_theorem_bound` compares the bound with noisy runs.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _eps, _gap, _c, _T = 0.05, 0.2, math.sqrt(2.0), 100_000
    _means = arm_means(_gap)
    _rate = eps_greedy_floor(_eps, _means)
    _pulls = " and ".join(f"{noise_free_pull_bound(_c, d, _T):.0f}" for d in arm_gaps(_means) if d > 0)
    mo.vstack(
        [
            mo.md(rf"""
            ## 3. Teach back

            **Teach back.** A colleague runs epsilon-greedy with $\varepsilon = {_eps}$ on the arms of this notebook, with $\Delta = {_gap}$.
            The robot grasps {_T:,} times, and each grasp succeeds or fails at random.
            Explain to the colleague why the regret never stops growing.
            Then explain what UCB with $c = \sqrt2$ changes. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The random pulls cost $\varepsilon\bar\Delta = {_rate:.3f}$ per grasp on average.
            After {_T:,} grasps they cost {_rate * _T:.0f} on average, so the regret is at least {_rate * _T:.0f}.
            This cost grows in proportion to $T$.
            UCB with $c = \sqrt2$ has no fixed share of random pulls.
            Even with noisy grasps, its expected regret stays below {noisy_regret_bound(_c, _means, _T):.0f}.
            Bubeck and Cesa-Bianchi (2012, theorem 2.1) prove this bound, and it grows like $\ln T$.
            Without noise, UCB pulls the two worse arms at most {_pulls} times, so its regret stays below {noise_free_regret_bound(_c, _means, _T):.0f}.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation of the floor.
            For the UCB part, reread section 2 and the derivation of the $\ln T$ bound.
            Then read Sutton and Barto (2018), sections 2.2 and 2.7, or Lattimore and Szepesvári (2020), chapter 7.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 4. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
