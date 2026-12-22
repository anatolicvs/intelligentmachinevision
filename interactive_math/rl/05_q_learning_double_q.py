# SPDX-License-Identifier: Apache-2.0
# Part of a non-profit, open-source test bed for the latest robot-learning methods.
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
def demo_settings():
    """Fixed numbers of the demos. Section 1: updates and reward noise. Section 3: the trap of Sutton and Barto."""
    return {
        "updates": 30,  # updates drawn in section 1
        "observe_k": 10,  # the remaining gap is reported after this many updates
        "reward_noise": 1.0,  # standard deviation of the reward of the pale curve in section 1
        "max_actions": 20,  # largest M of the bias plot in section 2
        "mc_draws": 20_000,  # Monte Carlo draws of the live check in section 2
        "alpha": 0.1,  # trap: learning rate (Sutton and Barto 2018, Example 6.7)
        "eps": 0.1,  # trap: exploration rate of the epsilon-greedy policy
        "gamma": 1.0,  # trap: discount
        "runs": 100,  # trap: independent runs behind each curve
        "episodes": 200,  # trap: episodes of each run
        "window": 50,  # trap: episodes in the first and in the last window of the summary
    }


@app.function
def q_update(q, alpha, r, gamma, next_max):
    """One Q-learning update (Watkins and Dayan 1992). Returns (new Q, TD error delta, target y).

    y = r + gamma * max_a' Q(s', a'), delta = y - Q(s, a), Q(s, a) <- Q(s, a) + alpha * delta.
    """
    y = r + gamma * next_max
    delta = y - q
    return q + alpha * delta, delta, y


@app.function
def remaining_gap(alpha, k):
    """Share of the gap Q - y that is left after k updates towards a fixed target: (1 - alpha)^k."""
    return (1.0 - alpha) ** k


@app.function
def repeated_updates(q0, alpha, y, n):
    """Q after k = 0 ... n updates towards the same target y: Q_k = y + (1 - alpha)^k (Q_0 - y)."""
    return y + remaining_gap(alpha, np.arange(n + 1)) * (q0 - y)


@app.function
def noisy_updates(q0, alpha, y_mean, noise, n, seed):
    """Q after k = 0 ... n updates whose targets scatter around y_mean with standard deviation noise. Seeded."""
    rng = np.random.default_rng(seed)
    qs = [float(q0)]
    for y in y_mean + noise * rng.standard_normal(n):
        qs.append(qs[-1] + alpha * (y - qs[-1]))
    return np.array(qs)


@app.function
def stationary_spread(alpha, noise):
    """Standard deviation that Q keeps under a constant alpha and target noise: noise * sqrt(alpha / (2 - alpha))."""
    return noise * math.sqrt(alpha / (2.0 - alpha))


@app.function
def spread_after(alpha, noise, k):
    """Standard deviation of Q after k updates from a fixed Q_0, with target noise of standard deviation noise.

    Var Q_k = alpha^2 noise^2 sum_(i < k) (1 - alpha)^(2 i) = alpha noise^2 (1 - (1 - alpha)^(2 k)) / (2 - alpha).
    """
    return noise * math.sqrt(alpha / (2.0 - alpha) * (1.0 - (1.0 - alpha) ** (2 * k)))


@app.function
def tidy(v, digits=3):
    """v rounded to `digits` decimals, with a negative zero turned into 0.0, so that -0.000 never shows."""
    return round(float(v), digits) + 0.0


@app.function
def trapezoid(y, x):
    """Trapezoid rule along the last axis (np.trapezoid is missing in numpy 1.x)."""
    y = np.asarray(y, dtype=float)
    return np.sum((y[..., 1:] + y[..., :-1]) * np.diff(x), axis=-1) / 2.0


@app.function
def normal_cdf(z):
    """Standard normal CDF, elementwise: Phi(z) = (1 + erf(z / sqrt(2))) / 2."""
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf, otypes=[float])(z / math.sqrt(2.0)))


@app.function
def normal_pdf(z):
    """Standard normal density, elementwise."""
    z = np.asarray(z, dtype=float)
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


@app.function
def one_best(gap, m):
    """True values of m actions: action 1 leads by gap, the other m - 1 actions have value 0."""
    return np.array([float(gap)] + [0.0] * (int(m) - 1))


@app.function
def max_grid(means, sigma, n=2001):
    """Grid for the max of the estimates: 9 sigma beyond the smallest and the largest true value."""
    means = np.asarray(means, dtype=float)
    return np.linspace(means.min() - 9.0 * sigma, means.max() + 9.0 * sigma, n)


@app.function
def max_cdf(x, means, sigma):
    """P(max_a Qhat(a) <= x) = prod_a Phi((x - Q(a)) / sigma) for independent Qhat(a) ~ N(Q(a), sigma^2)."""
    x = np.asarray(x, dtype=float)
    values, counts = np.unique(np.asarray(means, dtype=float), return_counts=True)
    out = np.ones_like(x)
    for v, c in zip(values, counts):
        out = out * normal_cdf((x - v) / sigma) ** c
    return out


@app.function
def winner_densities(x, means, sigma):
    """Split the density of the max by the winner. Equal true values form one group.

    Returns (values, counts, rows): rows[i](x) = density that an action with true value values[i] is the max,
    at the value x. Term i of the derivative of max_cdf: c_i phi_i Phi_i^(c_i - 1) prod_(j != i) Phi_j^c_j.
    """
    x = np.asarray(x, dtype=float)
    values, counts = np.unique(np.asarray(means, dtype=float), return_counts=True)
    cdfs = [normal_cdf((x - v) / sigma) for v in values]
    rows = []
    for i, (v, c) in enumerate(zip(values, counts)):
        row = c * normal_pdf((x - v) / sigma) / sigma * cdfs[i] ** (c - 1)
        for j, cj in enumerate(counts):
            if j != i:
                row = row * cdfs[j] ** cj
        rows.append(row)
    return values, counts, np.array(rows)


@app.function
def max_pdf(x, means, sigma):
    """Density of max_a Qhat(a): the sum of the winner densities."""
    return winner_densities(x, means, sigma)[2].sum(axis=0)


@app.function
def expected_max(means, sigma):
    """E[max_a Qhat(a)]: the grid integral of x times the density of the max."""
    x = max_grid(means, sigma)
    return float(trapezoid(x * max_pdf(x, means, sigma), x))


@app.function
def pick_probabilities(means, sigma):
    """P(argmax_a Qhat(a) = b) for each action b. Tied actions share the probability of their group."""
    means = np.asarray(means, dtype=float)
    x = max_grid(means, sigma)
    values, counts, rows = winner_densities(x, means, sigma)
    group = trapezoid(rows, x)
    index = np.searchsorted(values, means)
    return group[index] / counts[index]


@app.function
def double_estimate(means, sigma):
    """E[Qhat_B(argmax_a Qhat_A(a))] with independent tables A and B: sum_b P(argmax = b) Q(b) (van Hasselt 2010)."""
    return float(np.dot(pick_probabilities(means, sigma), np.asarray(means, dtype=float)))


@app.function
def bias_curves(gap, sigma, m_max):
    """Bias of the single and of the double estimator for M = 1 ... m_max actions, action 1 ahead by gap >= 0.

    Single: E[max] - gap with the tail formula E[max] = x_0 + int (1 - F_M(x)) dx, F_M = Phi_gap Phi_0^(M - 1).
    Double: table A picks action 1 with p_M = int phi_gap(x) Phi_0(x)^(M - 1) dx, so the bias is (p_M - 1) gap.
    """
    x = np.linspace(-9.0 * sigma, gap + 9.0 * sigma, 2001)
    cdf_gap, cdf_0 = normal_cdf((x - gap) / sigma), normal_cdf(x / sigma)
    pdf_gap = normal_pdf((x - gap) / sigma) / sigma
    ms = np.arange(1, m_max + 1)
    others = cdf_0[None, :] ** (ms[:, None] - 1)
    single = x[0] + trapezoid(1.0 - cdf_gap[None, :] * others, x) - gap
    double = (trapezoid(pdf_gap[None, :] * others, x) - 1.0) * gap
    return ms, single, double


@app.function
def monte_carlo_max(means, sigma, n, seed):
    """Seeded Monte Carlo of both estimators: mean of max_a Qhat_A(a) and of Qhat_B(argmax_a Qhat_A(a))."""
    rng = np.random.default_rng(seed)
    means = np.asarray(means, dtype=float)
    qa = means + sigma * rng.standard_normal((n, means.size))
    qb = means + sigma * rng.standard_normal((n, means.size))
    return {"max": float(qa.max(axis=1).mean()), "double": float(qb[np.arange(n), qa.argmax(axis=1)].mean())}


@app.function
def greedy(q, tie):
    """Index of the largest entry in each row of q. Among tied entries the largest uniform draw in tie wins,
    so each tied entry has the same chance."""
    return np.argmax((q >= q.max(axis=1, keepdims=True) - 1e-12) * tie, axis=1)


@app.function
def epsilon_greedy(q, tie, explore, random_action):
    """The greedy index of each row, or random_action where explore is True. explore holds with probability eps."""
    return np.where(explore, random_action, greedy(q, tie))


@app.function
def optimal_left_share(eps):
    """Share of episodes in which the best epsilon-greedy policy goes left in the trap: it goes right
    greedily, and an exploring step picks left with probability 1/2. So the share is eps / 2."""
    return eps / 2.0


@app.function
def trap_true_values(mu_b, gamma):
    """True action values of the trap: Q*(B, b) = mu_B, Q*(A, left) = gamma * max_b Q*(B, b), Q*(A, right) = 0."""
    return {"q_b": mu_b, "q_left": gamma * mu_b, "q_right": 0.0}


@app.function
def trap_runs(n_b, mu_b, sd_b, double, alpha, eps, gamma, n_episodes, n_runs, seed, window=50):
    """The maximization-bias trap of Sutton and Barto (2018), Example 6.7, for n_runs runs at once. Seeded.

    State A: action 0 (left) leads to B with reward 0; action 1 (right) ends the episode with reward 0.
    State B: n_b actions; each ends the episode with a reward from N(mu_b, sd_b^2).
    double=False: Q-learning. double=True: double Q-learning; a coin picks the table that learns.
    Returns the share of runs that go left in each episode and the mean estimate of Q(A, left).
    """
    rng = np.random.default_rng(seed)
    runs = np.arange(n_runs)
    tables = 2 if double else 1
    # All random numbers in a few calls: one row for each episode, one column for each run.
    shape = (n_episodes, n_runs)
    explore_a, explore_b = rng.random(shape) < eps, rng.random(shape) < eps
    random_a, random_b = rng.integers(0, 2, shape), rng.integers(0, n_b, shape)
    tie_a, tie_b = rng.random(shape + (2,)), rng.random(shape + (n_b,))
    tie_judge = rng.random(shape + (n_b,)) if double else None
    rewards = mu_b + sd_b * rng.standard_normal(shape)
    coin_a, coin_b = rng.integers(0, tables, shape), rng.integers(0, tables, shape)  # the table that learns
    qa = np.zeros((tables, n_runs, 2))
    qb = np.zeros((tables, n_runs, n_b))
    left_share, q_left = np.empty(n_episodes), np.empty(n_episodes)
    for t in range(n_episodes):
        a = epsilon_greedy(qa.sum(axis=0), tie_a[t], explore_a[t], random_a[t])
        b = epsilon_greedy(qb.sum(axis=0), tie_b[t], explore_b[t], random_b[t])
        u, v = coin_a[t], coin_b[t]
        left = a == 0
        if double:
            judge = qb[1 - u, runs, greedy(qb[u, runs], tie_judge[t])]  # the other table judges this table's choice
        else:
            judge = qb[0].max(axis=1)
        target = np.where(left, gamma * judge, 0.0)
        qa[u, runs, a] += alpha * (target - qa[u, runs, a])
        went = runs[left]
        qb[v[went], went, b[went]] += alpha * (rewards[t, went] - qb[v[went], went, b[went]])
        left_share[t] = left.mean()
        q_left[t] = qa[:, :, 0].mean()
    return {
        "left": left_share,
        "q_left": q_left,
        "first_left": float(left_share[:window].mean()),
        "last_left": float(left_share[-window:].mean()),
        "peak_q_left": float(q_left.max()),
        "peak_episode": int(q_left.argmax()) + 1,
    }


@app.function
def teach_back_case():
    """The gripper question: m equally good grasps, each estimate with noise sigma.

    The reward is r = 0 and gamma = 1, so each target uses only the m grasp estimates.
    """
    m, value, sigma, r, gamma = 8, 0.5, 0.2, 0.0, 1.0
    means = np.full(m, value)
    single = r + gamma * expected_max(means, sigma)
    return {"m": m, "value": value, "sigma": sigma, "r": r, "gamma": gamma, "e_m": expected_max(np.zeros(m), 1.0),
            "single": single, "bias": single - (r + gamma * value), "double": r + gamma * double_estimate(means, sigma)}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the Q-learning update and name its parts.",
         "Q(s,a) <- Q(s,a) + alpha (r + gamma $\\max_{a}$' Q(s',a') - Q(s,a)). The bracket is the TD error. "
         "alpha is the share of it that one update takes."),
        ("Why is Q-learning off-policy?",
         "Its target uses $\\max_{a}$' Q(s',a'): the greedy action at s', not the action that the behavior policy takes next."),
        ("Each estimate Qhat(a) is unbiased. Why does $\\max_{a}$ Qhat(a) lie too high on average?",
         "The max prefers the estimate with the largest positive error. For every b, $\\max_{a}$ Qhat(a) >= Qhat(b), "
         "so E[max Qhat] >= max E[Qhat]."),
        ("M actions tie, and each estimate has noise sigma. How large is the bias of the max?",
         "sigma $e_{M}$, with $e_{M}$ the mean of the max of M standard normals: $e_{2}$ = 1/sqrt(pi) = 0.564, $e_{10}$ = 1.539. "
         "$e_{M}$ stays below sqrt(2 ln M), so the bias grows much slower than M."),
        ("How does double Q-learning remove the overestimation?",
         "Table A picks $a_{\\mathrm{star}}$ = argmax $Q_{A}$(s', .), table B judges it: y = r + gamma $Q_{B}$(s', $a_{\\mathrm{star}}$). "
         "If the errors of A and B are independent, E[$Q_{B}$($a_{\\mathrm{star}}$)] = $\\sum_{a}$ P($a_{\\mathrm{star}}$ = a) Q(a) <= max Q. "
         "So it can underestimate instead."),
        ("Where do the exercises of this repository meet the max target and its repair?",
         "ex2_dqn.py: the DQN target r + gamma (1 - done) max $Q_{\\mathrm{target}}$(s', a'). "
         "Double DQN lets $q_{\\mathrm{net}}$ choose $a_{\\mathrm{star}}$ and target_q_net judge it. "
         "ex4_sac.py: the min of two critics, the clipped double-Q target of TD3."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Action value: return after the action",
         r"The value $Q(s,a)$ is the expected return after action $a$ in state $s$, with the best actions after it."),
        ("T2", "Step size: share of the gap",
         r"The update $Q \leftarrow Q + \alpha\,(y - Q)$ moves $Q$ the share $\alpha$ of the way to the target $y$."),
        ("T3", "The max beats every entry",
         "The max of a list is at least as large as each entry of the list."),
        ("T4", "Weighted mean never exceeds the max",
         "A mean with weights that are not negative and sum to 1 never exceeds the largest value."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("U", "Q-learning steps towards the max target", ["T1", "T2"]),
        ("B", "The max of noisy guesses overshoots", ["U", "T3"]),
        ("D", "One table chooses, the other judges", ["B", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A guess is 2, its target is 4, and the step size is 0.5. Where does the guess land after one step?",
         "3", ["4", "1"],
         r"The step moves the guess half of the gap: $2 + 0.5 \cdot (4 - 2) = 3$. "
         r"The answer 4 copies the target, as if the step size were 1. The answer 1 is the step $\alpha\,(y - Q)$ alone. "
         "If this was new, read [TD learning](04_td_learning.py), section 1."),
        ("footing", "A step pays r = 1, γ = 0.9, and the best next action is worth 4. What is the target?",
         "4.6", ["5", "3.6"],
         r"The target is the reward plus the discounted best next value: $1 + 0.9 \cdot 4 = 4.6$. "
         "The answer 5 forgets the discount. The answer 3.6 forgets the reward of this step. "
         "If this was new, read [Markov decision processes](01_mdp_bellman.py), section 1."),
        ("footing", "An ε-greedy policy with ε = 0.1 has two actions. How often does it take the action that is not greedy?",
         "5 %", ["10 %", "0 %"],
         r"With the chance $\varepsilon$ it picks a random action, and half of those picks hit the greedy one anyway. "
         r"So it leaves the greedy action in $\varepsilon/2 = 5$ % of the steps. The answer 10 % forgets these lucky hits. "
         "If this was new, read [Bandits](03_bandits_exploration.py), section 1."),
        (1, "Q = 2, α = 0.5, r = 1, γ = 0.9 and the best next value is 4. Where does Q land after one update?",
         "3.3", ["4.6", "3.5", "1.3"],
         r"The target is $1 + 0.9 \cdot 4 = 4.6$, so $\delta = 2.6$ and $Q = 2 + 0.5 \cdot 2.6 = 3.3$ (T2). "
         r"The answer 4.6 copies the target, as if $\alpha = 1$. The answer 3.5 forgets $\gamma$. "
         r"The answer 1.3 is the step $\alpha\,\delta$ alone."),
        (1, "α = 0.5 stays fixed, and the targets scatter with $\\sigma_{r}$ = 1. What spread does Q keep in the long run?",
         "0.58", ["0", "1", "0.50"],
         r"The spread settles at $\sigma_r \sqrt{\alpha/(2-\alpha)} = \sqrt{0.5/1.5} = 0.58$ (first derivation). "
         "The answer 0 expects Q to settle, but each update still jumps by α times a noisy error. "
         "The answer 1 forgets that each update averages old targets in."),
        (2, "Two actions tie at the true value 0, and each estimate has noise σ = 1. What is the mean of the larger estimate?",
         "0.56", ["0.00", "1.00"],
         r"The max picks the luckier error: its mean is $1/\sqrt{\pi} = 0.56$. "
         r"The answer 0.00 assumes that a max of fair estimates is fair too. But the max is at least each estimate (T3). "
         "The answer 1.00 adds a full σ."),
        (2, "For 2 tied actions the bias of the max is 0.56 σ. About how large is it for 20 tied actions?",
         "About 1.9 σ", ["About 5.6 σ", "About 0.56 σ"],
         r"The bias is $\sigma\,e_{20} = 1.87\,\sigma$. It stays below $\sigma\sqrt{2 \ln M}$, so it grows much slower than $M$. "
         "The answer 5.6 σ lets the bias grow like M. The answer 0.56 σ forgets that more actions give the max more chances."),
        (3, "Action 1 leads by 0.5, four other actions are worth 0, and σ = 1. Where does the double estimate lie on average?",
         "Below 0.5", ["Above 0.5", "At 0.5"],
         "Table A picks a worse action in 67 % of the draws. Table B judges each pick fairly. "
         "So the mean is a weighted mean of the true values, 0.17 here, below the max (T4). "
         "The answer 'above' carries the upward push of the single max over to the double estimate."),
        (3, "The trap has 10 actions in B. Which method goes left more often in its first 50 episodes?",
         "Q-learning", ["Double Q-learning", "Both about equally"],
         "The target of left takes the max of 10 noisy estimates in B. The max finds a lucky error (section 2). "
         "So left looks better than right. In the demo, Q-learning goes left in 83 % of the first 50 episodes. "
         "Double Q-learning goes left in 28 %."),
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
def test_repeated_updates_match_a_loop_of_single_updates():
    q0, alpha, y = 2.0, 0.3, 4.6
    looped = [q0]
    for _ in range(25):
        looped.append(q_update(looped[-1], alpha, y, 0.0, 0.0)[0])  # gamma = 0: the target is the reward y
    assert np.allclose(repeated_updates(q0, alpha, y, 25), looped, rtol=0.0, atol=1e-12)
    assert abs((looped[10] - y) / (q0 - y) - remaining_gap(alpha, 10)) < 1e-12
    assert abs(q_update(1.0, 1.0, 0.5, 0.9, 3.0)[0] - (0.5 + 0.9 * 3.0)) < 1e-12  # alpha = 1 jumps onto the target


@app.function
def test_constant_alpha_keeps_a_spread():
    # One seeded run of 100,000 updates. Neighbors correlate with 0.7, so about 34,000 values act as independent.
    # The variance then has a standard error near 0.8 %. A 5 % tolerance fails a correct formula with probability < 1e-9.
    alpha, noise = 0.3, 1.5
    q = noisy_updates(0.0, alpha, 2.0, noise, 100_000, seed=4)[1000:]
    assert abs(q.mean() - 2.0) < 0.05
    assert abs(q.var() / stationary_spread(alpha, noise) ** 2 - 1.0) < 0.05


@app.function
def test_spread_after_k_updates_matches_parallel_runs():
    # 200,000 seeded runs side by side, 30 updates each. The variance then has a relative standard error of 0.32 %.
    # The tolerance 2 % is over 6 standard errors: a false failure has probability below 1e-9 for each of the 3 cases.
    for alpha, noise in [(0.01, 1.0), (0.05, 1.5), (0.5, 1.0)]:
        rng = np.random.default_rng(6)
        q = np.full(200_000, 2.0)
        for _ in range(30):
            q = q + alpha * (4.6 + noise * rng.standard_normal(q.size) - q)
        assert abs(q.var() / spread_after(alpha, noise, 30) ** 2 - 1.0) < 0.02
    assert abs(spread_after(0.3, 1.5, 10_000) - stationary_spread(0.3, 1.5)) < 1e-12  # many updates: the stationary spread


@app.function
def test_q_learning_reaches_value_iteration():
    # A corridor of 5 states. Action 0 steps left (a wall at state 0), action 1 steps right.
    # Right from the last state ends the episode with reward 1. All other rewards are 0.
    n, gamma = 5, 0.9

    def step(s, a):
        if a == 1 and s == n - 1:
            return 1.0, None
        return 0.0, (max(s - 1, 0) if a == 0 else s + 1)

    q_star = np.zeros((n, 2))
    for _ in range(300):  # value iteration: the brute-force reference
        new = np.zeros((n, 2))
        for s in range(n):
            for a in range(2):
                r, s2 = step(s, a)
                new[s, a] = r + (0.0 if s2 is None else gamma * q_star[s2].max())
        q_star = new
    rng = np.random.default_rng(0)
    q = np.zeros((n, 2))
    for _ in range(20_000):  # uniform random pairs (s, a): every pair learns often
        s, a = int(rng.integers(n)), int(rng.integers(2))
        r, s2 = step(s, a)
        q[s, a] = q_update(q[s, a], 0.5, r, gamma, 0.0 if s2 is None else q[s2].max())[0]
    assert np.max(np.abs(q - q_star)) < 1e-9
    assert abs(q_star[0, 1] - gamma ** (n - 1)) < 1e-12


@app.function
def test_normal_cdf_matches_a_grid_integral_of_the_density():
    for z in [-1.5, 0.0, 0.7, 2.5]:
        x = np.linspace(-12.0, z, 200_001)
        assert abs(trapezoid(normal_pdf(x), x) - normal_cdf(z)) < 1e-9


@app.function
def test_max_pdf_is_the_derivative_of_max_cdf():
    means, sigma, h = np.array([0.4, 0.0, 0.0, -0.3]), 0.8, 1e-5
    x = np.linspace(-3.0, 4.0, 15)
    finite_difference = (max_cdf(x + h, means, sigma) - max_cdf(x - h, means, sigma)) / (2.0 * h)
    assert np.allclose(max_pdf(x, means, sigma), finite_difference, rtol=0.0, atol=1e-8)
    grid = max_grid(means, sigma)
    assert abs(trapezoid(max_pdf(grid, means, sigma), grid) - 1.0) < 1e-9


@app.function
def test_expected_max_matches_textbook_values():
    # e_M = E[max of M standard normals]: e_2 = 1/sqrt(pi), e_3 = 3/(2 sqrt(pi)), e_10 = 1.53875 (Harter 1961, table).
    assert abs(expected_max(np.zeros(2), 1.0) - 1.0 / math.sqrt(math.pi)) < 1e-9
    assert abs(expected_max(np.zeros(3), 1.0) - 1.5 / math.sqrt(math.pi)) < 1e-9
    assert abs(expected_max(np.zeros(10), 1.0) - 1.53875) < 1e-5
    assert abs(expected_max(np.full(4, 2.0), 0.5) - (2.0 + 0.5 * expected_max(np.zeros(4), 1.0))) < 1e-9


@app.function
def test_expected_max_of_two_matches_clark():
    # Clark (1961): two independent normals with variance sigma^2 each, theta = sqrt(2) sigma, d = (m1 - m2) / theta.
    # E[max] = m1 Phi(d) + m2 Phi(-d) + theta phi(d).
    for m1, m2, sigma in [(0.7, 0.0, 1.3), (2.0, -1.0, 0.4), (0.0, 0.0, 2.0)]:
        theta = math.sqrt(2.0) * sigma
        d = (m1 - m2) / theta
        cdf = 0.5 * (1.0 + math.erf(d / math.sqrt(2.0)))
        clark = m1 * cdf + m2 * (1.0 - cdf) + theta * math.exp(-0.5 * d * d) / math.sqrt(2.0 * math.pi)
        assert abs(expected_max([m1, m2], sigma) - clark) < 1e-9


@app.function
def test_expected_max_stays_below_the_maximal_inequality():
    # Maximal inequality: e_M <= sqrt(2 ln M) (Boucheron, Lugosi and Massart 2013, section 2.5).
    # For M = 2 ... 20 the ratio e_M / sqrt(2 ln M) stays below 1 and rises with M: the bound is loose for small M.
    e = np.array([expected_max(np.zeros(m), 1.0) for m in range(1, 21)])
    ratios = e[1:] / np.sqrt(2.0 * np.log(np.arange(2, 21)))
    assert np.all(ratios < 1.0) and np.all(np.diff(ratios) > 0.0)
    # A lead of action 1 can only lower the bias: E[max] - max Q <= sigma e_M for every lead.
    for gap in [0.0, 0.5, 3.0]:
        assert np.all(bias_curves(gap, 0.7, 20)[1] <= 0.7 * e + 1e-9)


@app.function
def test_bias_curves_match_expected_max_and_monte_carlo():
    # 200,000 draws: the standard error of the mean max is below 0.0023.
    # The tolerance 0.015 is over 6 standard errors: a false failure has probability below 1e-9.
    gap, sigma = 0.5, 1.0
    _, single, double = bias_curves(gap, sigma, 8)
    for m in [1, 3, 8]:
        means = one_best(gap, m)
        assert abs(single[m - 1] - (expected_max(means, sigma) - gap)) < 1e-9
        assert abs(double[m - 1] - (double_estimate(means, sigma) - gap)) < 1e-9
        assert abs(monte_carlo_max(means, sigma, 200_000, seed=m)["max"] - expected_max(means, sigma)) < 0.015


@app.function
def test_double_estimator_matches_monte_carlo():
    # 200,000 draws: the standard error is below 0.0023; the tolerance 0.015 is over 6 standard errors.
    for means, sigma in [(one_best(0.5, 5), 1.0), (np.array([1.0, 0.2, -0.4]), 0.6)]:
        mc = monte_carlo_max(means, sigma, 200_000, seed=11)
        assert abs(mc["double"] - double_estimate(means, sigma)) < 0.015
    assert abs(pick_probabilities(one_best(0.5, 5), 1.0).sum() - 1.0) < 1e-9


@app.function
def test_pick_probabilities_match_monte_carlo():
    # 400,000 draws for each case: each share has a standard error below 0.0008.
    # The tolerance 0.005 is over 6 standard errors: with 8 shares, a false failure has probability below 1e-8.
    rng = np.random.default_rng(13)
    for means, sigma in [(np.array([1.0, 0.2, -0.4, 0.2]), 0.6), (one_best(0.5, 4), 1.0)]:
        draws = means + sigma * rng.standard_normal((400_000, means.size))
        shares = np.bincount(draws.argmax(axis=1), minlength=means.size) / 400_000
        assert np.max(np.abs(shares - pick_probabilities(means, sigma))) < 0.005


@app.function
def test_double_estimator_never_overestimates():
    rng = np.random.default_rng(2)
    for _ in range(20):
        means, sigma = rng.normal(0.0, 1.0, int(rng.integers(2, 7))), float(rng.uniform(0.2, 2.0))
        p = pick_probabilities(means, sigma)
        # Equal noise: a larger true value wins more often, so the pick probabilities follow the true order.
        assert np.all(np.diff(p[np.argsort(means)]) > -1e-12) and abs(p.sum() - 1.0) < 1e-9
        assert means.min() - 1e-9 <= double_estimate(means, sigma) <= means.max() + 1e-9
        assert expected_max(means, sigma) > means.max()
    assert abs(double_estimate(np.full(6, -0.1), 0.7) - (-0.1)) < 1e-9  # ties: no bias at all


@app.function
def test_epsilon_greedy_goes_left_at_rate_eps_over_two():
    # 200,000 rows: the left share has a standard error of 0.0005, each tie share 0.001.
    # The tolerances 0.003 and 0.006 are 6 standard errors: a false failure has probability below 1e-8.
    rng = np.random.default_rng(5)
    n = 200_000
    q = np.tile([0.0, 1.0], (n, 1))  # right (index 1) is the greedy action
    a = epsilon_greedy(q, rng.random((n, 2)), rng.random(n) < 0.1, rng.integers(0, 2, n))
    assert abs(float(np.mean(a == 0)) - optimal_left_share(0.1)) < 0.003
    ties = greedy(np.zeros((n, 4)), rng.random((n, 4)))  # four tied entries: each wins a quarter of the rows
    assert np.max(np.abs(np.bincount(ties, minlength=4) / n - 0.25)) < 0.006


@app.function
def test_trap_true_values_match_value_iteration():
    # Bellman backups on the model of the trap: (state, action) -> (mean reward, next state; None ends the episode).
    mu_b, gamma, n_b = -0.1, 0.9, 4
    model = {("A", 0): (0.0, "B"), ("A", 1): (0.0, None)}
    model.update({("B", b): (mu_b, None) for b in range(n_b)})
    q = {key: 0.0 for key in model}
    for _ in range(10):
        q = {(s, a): r + (0.0 if s2 is None else gamma * max(v for (t, _), v in q.items() if t == s2))
             for (s, a), (r, s2) in model.items()}
    truth = trap_true_values(mu_b, gamma)
    assert abs(q[("A", 0)] - truth["q_left"]) < 1e-12 and abs(q[("A", 1)] - truth["q_right"]) < 1e-12
    assert all(abs(q[("B", b)] - truth["q_b"]) < 1e-12 for b in range(n_b))


@app.function
def test_q_learning_goes_left_more_than_double_q():
    # 1,000 runs: each mean share has a standard error below 0.016, each mean estimate below 0.005.
    # Both margins exceed 10 standard errors: another seed fails with probability below 1e-9.
    args = {"n_b": 10, "mu_b": -0.1, "sd_b": 1.0, "alpha": 0.1, "eps": 0.1, "gamma": 1.0,
            "n_episodes": 100, "n_runs": 1000, "seed": 1}
    q, d = trap_runs(double=False, **args), trap_runs(double=True, **args)
    assert q["left"].mean() > d["left"].mean() + 0.25
    assert q["peak_q_left"] > d["peak_q_left"] + 0.05 > trap_true_values(-0.1, 1.0)["q_left"]


@app.function
def test_one_action_rise_needs_the_greedy_choice():
    # One action in B: the target has no max. 20,000 runs of 40 episodes; B has one action, so eps changes only A.
    # Epsilon-greedy in A: the mean of Q(A, left) peaks near 0.007, over 13 standard errors above 0.003.
    # A fair coin in A (eps = 1): the mean starts at 0 and then stays below 0; its closest approach,
    # in episode 2, lies 6.8 standard errors below 0. A false failure has probability below 1e-11.
    args = {"n_b": 1, "mu_b": -0.1, "sd_b": 1.0, "double": False, "alpha": 0.1, "gamma": 1.0,
            "n_episodes": 40, "n_runs": 20_000, "seed": 12, "window": 40}
    assert trap_runs(eps=0.1, **args)["peak_q_left"] > 0.003
    coin = trap_runs(eps=1.0, **args)
    assert coin["peak_episode"] == 1 and abs(coin["peak_q_left"]) < 1e-12


@app.function
def test_trap_runs_match_a_plain_loop():
    # The reference: a plain loop over runs and episodes, with its own generator (Mersenne Twister, RandomState).
    # 2,000 runs on each side. se is the standard error of the difference, from the spread across the loop runs.
    # The tolerance 6 se: with 8 comparisons, a false failure has probability below 2e-8.
    n_b, mu_b, sd_b, alpha, eps, gamma, n_ep, n_runs = 10, -0.1, 1.0, 0.1, 0.1, 1.0, 50, 2000
    rs = np.random.RandomState(8)

    def pick(values):  # greedy, with uniform tie breaking
        best = max(values)
        tied = [i for i, v in enumerate(values) if v == best]
        return tied[rs.randint(len(tied))]

    def act(values):  # epsilon-greedy
        return int(rs.randint(len(values))) if rs.random_sample() < eps else pick(values)

    for double in (False, True):
        k = 2 if double else 1
        lefts, finals = [], []
        for _ in range(n_runs):
            qa = [[0.0, 0.0] for _ in range(k)]
            qb = [[0.0] * n_b for _ in range(k)]
            row = []
            for _ in range(n_ep):
                a = act([sum(t[i] for t in qa) for i in range(2)])
                u = int(rs.randint(k))  # the table that learns
                row.append(a == 0)
                if a == 1:  # right: the episode ends with reward 0
                    qa[u][1] += alpha * (0.0 - qa[u][1])
                    continue
                judge = qb[1 - u][pick(qb[u])] if double else max(qb[0])
                qa[u][0] += alpha * (gamma * judge - qa[u][0])
                b = act([sum(t[i] for t in qb) for i in range(n_b)])
                v = int(rs.randint(k))
                qb[v][b] += alpha * (mu_b + sd_b * rs.standard_normal() - qb[v][b])
            lefts.append(row)
            finals.append(sum(t[0] for t in qa) / k)
        lefts = np.array(lefts, dtype=float)
        fast = trap_runs(n_b, mu_b, sd_b, double, alpha, eps, gamma, n_ep, n_runs, seed=9, window=n_ep)
        pairs = [(lefts[:, lo:hi].mean(axis=1), fast["left"][lo:hi].mean()) for lo, hi in [(0, 10), (10, 25), (25, 50)]]
        for ref, value in pairs + [(np.array(finals), fast["q_left"][-1])]:
            se = float(ref.std()) * math.sqrt(2.0 / n_runs)
            assert abs(float(ref.mean()) - value) < 6.0 * se


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Footing: the step lands at 3 (traps: the target 4, the step 1), the target 4.6
    # (traps 5 and 3.6), and epsilon-greedy leaves the greedy action in 5 % of the steps.
    new, delta, _ = q_update(2.0, 0.5, 4.0, 0.0, 0.0)
    assert abs(new - 3.0) < 1e-12 and abs(q_update(2.0, 1.0, 4.0, 0.0, 0.0)[0] - 4.0) < 1e-12 and abs(0.5 * delta - 1.0) < 1e-12
    assert abs(q_update(0.0, 1.0, 1.0, 0.9, 4.0)[2] - 4.6) < 1e-12
    assert abs(q_update(0.0, 1.0, 1.0, 1.0, 4.0)[2] - 5.0) < 1e-12 and abs(q_update(0.0, 1.0, 0.0, 0.9, 4.0)[2] - 3.6) < 1e-12
    assert abs(optimal_left_share(0.1) - 0.05) < 1e-15
    # Section 1: one update lands at 3.3 (traps 4.6, 3.5 without gamma, the step 1.3); the long-run spread 0.58.
    new, delta, target = q_update(2.0, 0.5, 1.0, 0.9, 4.0)
    assert abs(new - 3.3) < 1e-12 and abs(target - 4.6) < 1e-12 and abs(0.5 * delta - 1.3) < 1e-12
    assert abs(q_update(2.0, 0.5, 1.0, 1.0, 4.0)[0] - 3.5) < 1e-12
    assert round(stationary_spread(0.5, 1.0), 2) == 0.58
    # Section 2: two tied actions give a mean max of 1/sqrt(pi) = 0.56; twenty give 1.87, below sqrt(2 ln 20).
    assert abs(expected_max(np.zeros(2), 1.0) - 1.0 / math.sqrt(math.pi)) < 1e-9 and round(1.0 / math.sqrt(math.pi), 2) == 0.56
    e20 = expected_max(np.zeros(20), 1.0)
    assert round(e20, 1) == 1.9 and e20 < math.sqrt(2.0 * math.log(20.0))
    # Section 3: with a lead of 0.5 and four actions at 0, table A picks a worse action in 67 % of the draws,
    # and the double estimate is 0.17 on average: below 0.5, while the single max lies above it.
    means = one_best(0.5, 5)
    assert round(1.0 - float(pick_probabilities(means, 1.0)[0]), 2) == 0.67
    assert round(double_estimate(means, 1.0), 2) == 0.17 and expected_max(means, 1.0) > 0.5
    # The trap with the demo settings of section 3 (seeded, so exact): Q-learning 83 % left, double Q-learning 28 %.
    s = demo_settings()
    args = {"n_b": 10, "mu_b": -0.1, "sd_b": 1.0, "alpha": s["alpha"], "eps": s["eps"], "gamma": s["gamma"],
            "n_episodes": s["episodes"], "n_runs": s["runs"], "seed": 3, "window": s["window"]}
    assert round(100 * trap_runs(double=False, **args)["first_left"]) == 83
    assert round(100 * trap_runs(double=True, **args)["first_left"]) == 28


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
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Q-learning and the maximization bias

    A robot learns by trial and error which action pays off in each state.
    Q-learning stores one number for each state and action, and improves it after every step.
    Its target takes the max over noisy guesses, and that max lies too high on average.

    | Where this idea lives in the repository | File |
    |---|---|
    | Exercises of the RL lessons | [`reinforcement_learning/exercises/`](../../reinforcement_learning/exercises/) |
    | DQN target with the max, in `DQN.update` | [`reinforcement_learning/exercises/ex2_dqn.py`](../../reinforcement_learning/exercises/ex2_dqn.py) |
    | SAC target with the min of two critics | [`reinforcement_learning/exercises/ex4_sac.py`](../../reinforcement_learning/exercises/ex4_sac.py) |
    | Exercise 2, teach-back question 3 on Double DQN | [`reinforcement_learning/README.md`](../../reinforcement_learning/README.md#exercise-2-dqn-on-cartpole) |
    | Q-learning target without a target network, `QLearning.compute_target` | [`pora_solutions/ch18/exercises/q_learning.py`](../../pora_solutions/ch18/exercises/q_learning.py) |

    Notation: $s$ is the state, $a$ the action, $r$ the reward, $\gamma$ the discount and $\alpha$ the learning rate.
    In sections 1 and 3, $Q$ is the table that the robot learns.
    In section 2, $Q(a)$ is the true value of action $a$, and $\hat Q(a)$ is a noisy estimate of it.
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
    ## 1. The update: a step towards a target

    To act on state values, the robot must know where each action leads. Without a model it does not.
    So Q-learning keeps a table of numbers $Q(s,a)$: the value of action $a$ in state $s$ (T1).
    After one step the robot knows the reward $r$ and the next state $s'$.
    After $a$, the best actions follow (T1). So the target is the reward plus the best guess at $s'$.
    One target is noisy. So the robot moves $Q(s,a)$ only the share $\alpha$ of the way to it (T2):

    $$Q(s,a) \leftarrow Q(s,a) + \alpha\,\big(r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big).$$

    The bracket is the TD error $\delta$. The target uses the greedy action at $s'$, whatever the robot does next.
    That makes Q-learning off-policy. `DQN.update` in `ex2_dqn.py` computes the same target with a network.
    Sources: Watkins and Dayan (1992); Sutton and Barto (2018), section 6.5.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, WEIGHT, mo):
    update_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"Q(s,a) \leftarrow \note{nq}{\tangle{q}} + \note{na}{\tangle{alpha}} \cdot "
                r"\bigl(\note{nr}{\tangle{r}} + \note{ng}{\tangle{gamma}} \cdot \note{nm}{\tangle{m}} - \tangle{q}\bigr)"
            ),
            parameters={
                "q": {"value": 2.0, "min_value": -5, "max_value": 10, "step": 0.1, "digits": 1, "color": STATE},
                "alpha": {"value": 0.5, "min_value": 0.01, "max_value": 1, "step": 0.01, "digits": 2, "color": WEIGHT},
                "r": {"value": 1.0, "min_value": -5, "max_value": 5, "step": 0.1, "digits": 1, "color": DATA},
                "gamma": {"value": 0.9, "min_value": 0, "max_value": 0.99, "step": 0.01, "digits": 2, "color": MODEL},
                "m": {"value": 4.0, "min_value": -5, "max_value": 10, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={
                "nq": "old guess of the value",
                "na": "learning rate: share of the gap",
                "nr": "reward of this step",
                "ng": "discount: weight of the future",
                "nm": r"best next value $\max_{a'} Q(s',a')$",
            },
            theme="light",
        )
    )
    return (update_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, update_widget):
    _v, _v0, _s = update_widget.values, update_widget.committed_values, demo_settings()
    q_new, td_error, td_target = q_update(_v["q"], _v["alpha"], _v["r"], _v["gamma"], _v["m"])
    _target0 = q_update(_v0["q"], _v0["alpha"], _v0["r"], _v0["gamma"], _v0["m"])[2]
    _exact = repeated_updates(_v["q"], _v["alpha"], td_target, _s["updates"])
    _noisy = noisy_updates(_v["q"], _v["alpha"], td_target, _s["reward_noise"], _s["updates"], seed=5)
    _before = repeated_updates(_v0["q"], _v0["alpha"], _target0, _s["updates"])
    _rows = []
    for _name, _curve in [("Q, noisy reward", _noisy), ("target y", np.full(_exact.size, td_target)),
                          ("Q, fixed reward", _exact)]:
        _rows += [{"k": _k, "q": float(_q), "curve": _name} for _k, _q in enumerate(_curve)]
    update_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["Q, fixed reward", "Q, noisy reward", "target y"],
                     range: ["#246bce", "#9dbbe8", "#147a68"] },
            x: { label: "update k" },
            y: { grid: true, label: "Q(s, a)" },
            marks: [
                Plot.line(before, { x: "k", y: "q", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "k", y: "q", stroke: "curve", strokeWidth: 2 }),
                Plot.dot(rows.filter(d => d.curve === "Q, fixed reward"), { x: "k", y: "q", fill: "#246bce", r: 2.5 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": [{"k": _k, "q": float(_q)} for _k, _q in enumerate(_before)]},
        width=700,
        height=280,
    )
    mo.vstack(
        [
            update_widget,
            update_plot,
            mo.md(
                rf"""
                Target $y = r + \gamma \max_{{a'}} Q(s',a') = {_v["r"]:.1f} + {_v["gamma"]:.2f} \cdot {_v["m"]:.1f} = {td_target:.2f}$,
                and TD error $\delta = y - Q = {td_error:.2f}$. One update gives $Q = {_v["q"]:.1f} + {_v["alpha"]:.2f} \cdot {td_error:.2f} = {q_new:.2f}$.
                Blue: $Q$ when the reward is always $r$. Pale blue: $Q$ when the reward scatters with $\sigma_r = {_s["reward_noise"]:.1f}$.
                Teal: the target $y$. While you drag, a dashed gray curve shows the blue curve before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return q_new, td_error, td_target


@app.cell(hide_code=True)
def _(mo, q_new, td_error, td_target, update_widget):
    _v, _s = update_widget.values, demo_settings()
    _k, _n = _s["observe_k"], _s["updates"]
    mo.md(rf"""
    **Analogy.** You keep a rating for a café. After each visit you move the rating a share $\alpha$ towards today's impression.

    **Do.** Predict first, then drag to check:

    1. Set $\alpha$ to 1. Where does $Q$ land after one update?
    2. Set $\gamma$ to 0. Which number in the formula stops mattering?
    3. Halve $\alpha$. How does the wiggle of the pale curve change, and how fast does the blue curve arrive?

    **Observe.** Now $\delta = {td_error:.2f}$, and the new value ${q_new:.2f}$ lies a share $\alpha = {_v["alpha"]:.2f}$ of the way to $y = {td_target:.2f}$.
    After {_k} updates the gap shrinks to $(1-\alpha)^{{{_k}}} = {remaining_gap(_v["alpha"], _k):.3f}$ of its start.
    With a constant $\alpha$ and a noisy reward, $Q$ never settles.
    In the long run its spread is $\sigma_r \sqrt{{\alpha/(2-\alpha)}} = {stationary_spread(_v["alpha"], _s["reward_noise"]):.3f}$: a small $\alpha$ averages more targets.
    After the {_n} updates of the plot, the spread has reached ${spread_after(_v["alpha"], _s["reward_noise"], _n):.3f}$.
    A step size that decays, with $\sum_k \alpha_k = \infty$ and $\sum_k \alpha_k^2 < \infty$, lets $Q$ converge.
    Sources: Sutton and Barto (2018), section 2.5; Watkins and Dayan (1992).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_update = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_update])
    return (check_update,)


@app.cell(hide_code=True)
def _(check_update, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_update.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The max of noisy guesses lies too high

    Section 1 showed that $Q$ never settles under a constant $\alpha$: every entry keeps some noise.
    The target then takes the max over such noisy entries. Does that max stay fair?
    Each table entry is only an estimate $\hat Q(a)$ of the true value $Q(a)$: $\hat Q(a) = Q(a) + \sigma\,z_a$.
    The noise terms $z_a$ are independent standard normals, so each estimate alone is fair: $\mathbb{E}[\hat Q(a)] = Q(a)$.
    The target of section 1 does not use one estimate. It uses the largest one.
    The max is at least each entry (T3). It prefers estimates with a lucky positive error, so on average it lies too high:

    $$\mathbb{E}\big[\max_a \hat Q(a)\big] \;\ge\; \max_a \mathbb{E}\big[\hat Q(a)\big].$$

    Sources: Thrun and Schwartz (1993); Smith and Winkler (2006) call this effect the optimizer's curse.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    bias_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\hat Q(a) &= Q(a) + \note{ns}{\tangle{sigma}} \cdot z_a, \quad a = 1, \dots, \note{nm}{\tangle{M}} \\"
                r"Q(1) &= \note{ng}{\tangle{gap}}, \quad Q(2) = \dots = Q(M) = 0"
                r"\end{aligned}"
            ),
            parameters={
                "sigma": {"value": 1.0, "min_value": 0.05, "max_value": 3, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "M": {"value": 5, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": MODEL},
                "gap": {"value": 0.5, "min_value": 0, "max_value": 3, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={
                "ns": "noise of each estimate",
                "nm": "number of actions to compare",
                "ng": "true lead of action 1",
            },
            theme="light",
        )
    )
    return (bias_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, bias_widget, mo):
    _v, _v0, _s = bias_widget.values, bias_widget.committed_values, demo_settings()
    _sigma, _m, _gap = _v["sigma"], int(round(_v["M"])), _v["gap"]
    _means = one_best(_gap, _m)
    e_max = expected_max(_means, _sigma)
    e_double = double_estimate(_means, _sigma)
    p_wrong = 1.0 - float(pick_probabilities(_means, _sigma)[0])
    mc_check = monte_carlo_max(_means, _sigma, _s["mc_draws"], seed=7)
    _ms, bias_single, _double = bias_curves(_gap, _sigma, _s["max_actions"])
    _x = np.linspace(min(-4.0 * _sigma, -4.0 * _v0["sigma"]), max(_gap + 5.0 * _sigma, _v0["gap"] + 5.0 * _v0["sigma"]), 301)
    _rows = [{"x": float(_a), "y": float(_b), "curve": "one estimate of action 1"}
             for _a, _b in zip(_x, normal_pdf((_x - _gap) / _sigma) / _sigma)]
    _rows += [{"x": float(_a), "y": float(_b), "curve": "max of all estimates"} for _a, _b in zip(_x, max_pdf(_x, _means, _sigma))]
    _before = [{"x": float(_a), "y": float(_b)}
               for _a, _b in zip(_x, max_pdf(_x, one_best(_v0["gap"], int(round(_v0["M"]))), _v0["sigma"]))]
    density_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["one estimate of action 1", "max of all estimates"],
                     range: ["#246bce", "#b45b1b"] },
            x: { label: "estimate" },
            y: { grid: true, label: "density" },
            marks: [
                Plot.rect([band], { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#b45b1b", fillOpacity: 0.12 }),
                Plot.ruleX([truth], { stroke: "#444444", strokeWidth: 1.5 }),
                Plot.ruleX([emax], { stroke: "#b45b1b", strokeWidth: 1.5 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "x", y: "y", stroke: "curve", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "truth": _gap, "emax": e_max,
                   "band": {"x1": _gap, "x2": e_max, "y1": 0.0, "y2": max(_r["y"] for _r in _rows)}},
        width=480,
        height=280,
    )
    _bias_rows = [{"m": int(_a), "bias": float(_b), "curve": "single estimator (max)"} for _a, _b in zip(_ms, bias_single)]
    _bias_rows += [{"m": int(_a), "bias": float(_b), "curve": "double estimator"} for _a, _b in zip(_ms, _double)]
    bias_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["single estimator (max)", "double estimator"], range: ["#b45b1b", "#246bce"] },
            x: { label: "number of actions M" },
            y: { grid: true, label: "bias: mean estimate - max Q" },
            marks: [
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(rows, { x: "m", y: "bias", stroke: "curve", strokeWidth: 2 }),
                Plot.dot(rows, { x: "m", y: "bias", fill: "curve", r: 2.5 }),
                Plot.dot(now, { x: "m", y: "bias", stroke: "#444444", strokeWidth: 1.5, r: 6 }),
            ],
        })
        """,
        variables={"rows": _bias_rows, "now": [_r for _r in _bias_rows if _r["m"] == _m]},
        width=480,
        height=280,
    )
    if _m == 1:
        _left = "With one action, the max (orange) is that one estimate: the two curves coincide."
    elif tidy(e_max - _gap) == 0.0:
        _left = f"The max of all {_m} estimates (orange) lies almost on top of it."
    else:
        _left = (f"The max of all {_m} estimates (orange) sits higher. "
                 "The orange rule marks its mean, and the shaded band is the bias.")
    mo.vstack(
        [
            bias_widget,
            mo.hstack([density_plot, bias_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: one estimate of action 1 (blue) centers on its true value (dark gray rule).
                {_left}
                While you drag, a dashed gray curve shows the orange density before the drag.
                Right: the bias for 1 to {_s["max_actions"]} actions, for the single estimator (orange) and a double estimator (blue).
                The rings mark your $M$. In sections 2 and 3, orange marks the max and Q-learning.
                Blue marks one estimate, the double estimator and double Q-learning.
                """
            ),
        ],
        gap=0.6,
    )
    return bias_single, e_double, e_max, mc_check, p_wrong


@app.cell(hide_code=True)
def _(bias_single, bias_widget, e_double, e_max, mc_check, mo, p_wrong):
    _v, _s = bias_widget.values, demo_settings()
    _m, _sigma, _gap = int(round(_v["M"])), _v["sigma"], _v["gap"]
    _mc = rf"A Monte Carlo run with {_s['mc_draws']:,} draws gives ${mc_check['max']:.3f}$."
    if _m == 1:
        _now = (rf"Now $\mathbb{{E}}[\max_a \hat Q] = {e_max:.3f} = Q(1)$: with one action, the max is that one estimate. "
                rf"{_mc} The double estimator gives the same value, so neither estimator has a bias.")
    else:
        _single, _dbl = tidy(e_max - _gap), tidy(e_double - _gap)
        if _gap > 0:
            _pick = f"With probability {p_wrong:.0%}, the max picks an action that is worse than action 1."
        else:
            _pick = f"All actions tie, so no pick is worse: each action wins with probability 1/M, here {1.0 / _m:.0%}."
        if abs(_dbl) > _single:
            _off = "Here the double estimator is further off than the max."
        elif _single > abs(_dbl):
            _off = "Here the max is further off than the double estimator."
        else:
            _off = ""
        _now = (
            rf"Now $\mathbb{{E}}[\max_a \hat Q] = {e_max:.3f} \ge \max_a Q(a) = {_gap:.2f}$, so the max lies ${_single:.3f}$ too high. "
            rf"{_mc} {_pick} Let $e_M$ be the mean of the max of $M$ standard normals. "
            rf"For any lead, the bias is at most $\sigma\,e_M = {_sigma * expected_max(np.zeros(_m), 1.0):.3f}$, the bias of tied actions. "
            rf"And $\sigma\,e_M \le \sigma\sqrt{{2 \ln M}} = {_sigma * math.sqrt(2.0 * math.log(_m)):.3f}$: the bias grows much slower than $M$. "
            rf"A double estimator gives ${e_double:.3f}$, a bias of ${_dbl:+.3f}$: never above the truth. {_off}"
        )
    mo.md(rf"""
    **Analogy.** Ten equally strong students write a noisy exam. The top score overstates the skill of its owner: the top score selects luck.

    **Do.** Predict first, then drag to check:

    1. Set $M$ to 1. How large is the bias?
    2. Drag $M$ from 2 to 20. Does the bias grow like $M$, or much slower?
    3. Drag the lead to three times $\sigma$. What happens to the orange bias, and to the blue curve on the right?

    **Observe.** {_now}
    The bias of the max is ${bias_single[1]:.3f}$ for two actions and ${bias_single[-1]:.3f}$ for {_s["max_actions"]} actions.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_max = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_max])
    return (check_max,)


@app.cell(hide_code=True)
def _(check_max, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_max.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = demo_settings()
    mo.md(rf"""
    ## 3. Double Q-learning: one table chooses, the other judges

    The bias of section 2 comes from one table that both chooses and judges. The same lucky error does both jobs.
    So split the jobs. If the judge has its own noise, its score of the chosen action is fair.
    Then the mean target is a weighted mean of true values, and that never exceeds the max (T4).
    Double Q-learning keeps two tables, $Q_A$ and $Q_B$. A coin picks the table that learns at each step.
    That table chooses the best next action, and the other table judges it:

    $$Q_A(s,a) \leftarrow Q_A(s,a) + \alpha\,\big(r + \gamma\, Q_B\big(s', \arg\max_{{a'}} Q_A(s',a')\big) - Q_A(s,a)\big).$$

    The two tables learn from different samples, so the judge mostly does not share the lucky errors of the chooser.
    That removes most of the upward push of the max.
    Double DQN would change `DQN.update` of `ex2_dqn.py`: `q_net` chooses the next action, and `target_q_net` judges it.
    With $d = 1$ at the end of an episode, its target is

    $$y = r + \gamma\,(1 - d)\, Q_{{\text{{target}}}}\big(s', \arg\max_{{a'}} Q(s',a')\big).$$

    `ex4_sac.py` uses a related repair: its target takes the min of two critics.
    Sources: van Hasselt (2010); van Hasselt, Guez and Silver (2016); Sutton and Barto (2018), section 6.7.

    The trap below is Example 6.7 of Sutton and Barto. In state $A$ the action right ends the episode with reward 0.
    The action left leads to state $B$. There, every action ends the episode with a reward of negative mean.
    So left is a mistake. Both methods use $\alpha = {_s["alpha"]}$, $\varepsilon = {_s["eps"]}$ and $\gamma = {_s["gamma"]}$.
    Q-learning acts $\varepsilon$-greedily on its table, double Q-learning on $Q_A + Q_B$.
    The test `test_trap_runs_match_a_plain_loop` checks the simulation against a plain loop.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    trap_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{in } A\!: &\ \text{right ends with } r = 0, \text{ left goes to } B \\"
                r"\text{in } B\!: &\ \note{nb}{\tangle{nB}} \text{ actions},\ \ "
                r"r \sim \mathcal{N}\bigl(-\note{mu}{\tangle{lossB}},\ \note{sd}{\tangle{sdB}}^{2}\bigr)"
                r"\end{aligned}"
            ),
            parameters={
                "nB": {"value": 10, "min_value": 1, "max_value": 30, "step": 1, "digits": 0, "color": MODEL},
                "lossB": {"value": 0.1, "min_value": 0.01, "max_value": 1, "step": 0.01, "digits": 2, "color": DATA},
                "sdB": {"value": 1.0, "min_value": 0, "max_value": 3, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "nb": "number of actions in B",
                "mu": "average loss of each B action",
                "sd": "noise of each reward in B",
            },
            theme="light",
        )
    )
    return (trap_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, trap_widget):
    _v, _s = trap_widget.values, demo_settings()
    _args = {"n_b": int(round(_v["nB"])), "mu_b": -_v["lossB"], "sd_b": _v["sdB"], "alpha": _s["alpha"], "eps": _s["eps"],
             "gamma": _s["gamma"], "n_episodes": _s["episodes"], "n_runs": _s["runs"], "seed": 3, "window": _s["window"]}
    q_trap = trap_runs(double=False, **_args)
    d_trap = trap_runs(double=True, **_args)
    trap_truth = trap_true_values(-_v["lossB"], _s["gamma"])
    _share_rows, _value_rows = [], []
    for _name, _run in [("Q-learning", q_trap), ("double Q-learning", d_trap)]:
        _share_rows += [{"t": _t + 1, "share": float(_x), "method": _name} for _t, _x in enumerate(_run["left"])]
        _value_rows += [{"t": _t + 1, "q": float(_x), "method": _name} for _t, _x in enumerate(_run["q_left"])]
    _lo = min([trap_truth["q_left"]] + [_r["q"] for _r in _value_rows])
    _hi = max([trap_truth["q_right"]] + [_r["q"] for _r in _value_rows])
    share_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["Q-learning", "double Q-learning"], range: ["#b45b1b", "#246bce"] },
            x: { label: "episode" },
            y: { domain: [0, 1], grid: true, label: "share of runs that go left" },
            marks: [
                Plot.ruleY([best], { stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "t", y: "share", stroke: "method", strokeWidth: 1.8 }),
            ],
        })
        """,
        variables={"rows": _share_rows, "best": optimal_left_share(_s["eps"])},
        width=480,
        height=280,
    )
    value_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["Q-learning", "double Q-learning"], range: ["#b45b1b", "#246bce"] },
            x: { label: "episode" },
            y: { domain: [lo, hi], grid: true, label: "mean estimate of Q(A, left)" },
            marks: [
                Plot.ruleY([right], { stroke: "#888888", strokeWidth: 1.5 }),
                Plot.ruleY([truth], { stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "t", y: "q", stroke: "method", strokeWidth: 1.8 }),
            ],
        })
        """,
        variables={"rows": _value_rows, "truth": trap_truth["q_left"], "right": trap_truth["q_right"],
                   "lo": _lo - 0.08 * (_hi - _lo), "hi": _hi + 0.08 * (_hi - _lo)},
        width=480,
        height=280,
    )
    _lowest = min(float(q_trap["q_left"].min()), float(d_trap["q_left"].min()))
    _reach = (f"So neither curve reaches the true value in {_s['episodes']} episodes."
              if _lowest > trap_truth["q_left"] + 0.0005 else "")
    mo.vstack(
        [
            trap_widget,
            mo.hstack([share_plot, value_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the share of runs that go left in each episode, over {_s["runs"]} seeded runs.
                Dark gray: the best policy, which goes left only when it explores.
                Right: the mean estimate of $Q(A, \text{{left}})$.
                Dark gray: its true value, $\gamma$ times the mean reward in $B$: ${trap_truth["q_left"]:.2f}$.
                Gray: $Q(A, \text{{right}}) = {trap_truth["q_right"]:.0f}$, which both methods learn exactly.
                Where a curve lies above the gray line, left looks better than right on average.
                All estimates start at 0. Unvisited actions in $B$ keep that value, and the max picks it too.
                Once right looks better, left is rare, so $Q(A, \text{{left}})$ learns slowly. {_reach}
                Orange: Q-learning. Blue: double Q-learning.
                """
            ),
        ],
        gap=0.6,
    )
    return d_trap, q_trap, trap_truth


@app.cell(hide_code=True)
def _(d_trap, mo, q_trap, trap_truth, trap_widget):
    _v, _s = trap_widget.values, demo_settings()
    _n_b, _right, _truth = int(round(_v["nB"])), trap_truth["q_right"], trap_truth["q_left"]
    if q_trap["peak_q_left"] > _right + 0.0005:
        _peak = rf"That is above $Q(A, \text{{right}}) = {_right:.0f}$, although the true value is ${_truth:.2f}$."
        if _n_b == 1:
            _peak += (r" With one action in $B$, the target has no max:"
                      r" this rise comes from the $\varepsilon$-greedy choice in $A$."
                      " Runs with a lucky estimate of left go left more often, so at first their estimate climbs further."
                      " Runs with an unlucky estimate mostly go right, so their estimate almost stops falling."
                      " The test `test_one_action_rise_needs_the_greedy_choice` replaces this choice with a fair coin,"
                      " and the rise vanishes.")
    else:
        _peak = rf"It never rises visibly above $Q(A, \text{{right}}) = {_right:.0f}$."
        if _n_b == 1:
            _peak += r" With one action in $B$, the target has no max to pick a lucky error."
        elif round(_v["sdB"], 2) == 0.0:
            _peak += r" Without reward noise, the estimates in $B$ have no lucky errors for the max to pick."
        else:
            _spread = stationary_spread(_s["alpha"], _v["sdB"])
            _peak += (r" As in section 1, each estimate in $B$ has the long-run spread"
                      rf" ${_v['sdB']:.2f} \cdot \sqrt{{\alpha/(2-\alpha)}} = {_spread:.3f}$."
                      rf" So the lucky errors that the max finds stay small against the loss ${_v['lossB']:.2f}$.")
        if _n_b > 1:
            _peak += r" At first, left still ties with right: unvisited actions in $B$ keep the start value 0."
    _one = ""
    if _n_b == 1:
        _one = ("Double Q-learning repairs only the max in the target, so here it has nothing to repair. "
                "It still splits its samples between two tables, so each table learns more slowly.")
    _q_end, _d_end = tidy(q_trap["q_left"][-1] - _truth), tidy(d_trap["q_left"][-1] - _truth)
    mo.md(rf"""
    **Analogy.** One judge picks the best of ten wines after a quick taste.
    A second judge scores that wine with a fresh taste, so the score carries no luck of the first taste.

    **Do.** Predict first, then drag to check:

    1. Set the reward noise in $B$ to 0. What happens to the orange curves?
    2. Raise the number of actions in $B$ to 20. Which method moves more?
    3. Set the number of actions in $B$ to 1. Which method learns faster now?

    **Observe.** In the first {_s["window"]} episodes, Q-learning goes left in {q_trap["first_left"]:.0%} of the episodes, averaged over the runs.
    Double Q-learning goes left in {d_trap["first_left"]:.0%}.
    The best policy goes left only when it explores, in $\varepsilon/2$ of the episodes: {optimal_left_share(_s["eps"]):.0%}.
    In the last {_s["window"]} episodes the shares are {q_trap["last_left"]:.0%} and {d_trap["last_left"]:.0%}.
    For Q-learning, the mean estimate of $Q(A, \text{{left}})$ peaks at ${q_trap["peak_q_left"]:.3f}$ in episode {q_trap["peak_episode"]}.
    {_peak}
    Double Q-learning peaks at ${d_trap["peak_q_left"]:.3f}$.
    After {_s["episodes"]} episodes, the estimate minus the true value is ${_q_end:+.3f}$ for Q-learning and ${_d_end:+.3f}$ for double Q-learning.
    {_one}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_double = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_double])
    return (check_double,)


@app.cell(hide_code=True)
def _(check_double, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_double.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the update is a running average": mo.md(r"""
            Why rewrite the update? As a blend of the old value and the target (T2), it unrolls into a sum.
            Write the update as $Q_{k+1} = (1-\alpha)\,Q_k + \alpha\,y_k$. Unroll it $k$ times:

            $$Q_k = (1-\alpha)^k Q_0 + \sum_{i=0}^{k-1} \alpha\,(1-\alpha)^{k-1-i}\, y_i.$$

            Old targets get smaller weights.
            Sutton and Barto (2018), section 2.5, equation 2.6, call this an exponential recency-weighted average.
            With one fixed target $y$: $Q_k - y = (1-\alpha)^k\,(Q_0 - y)$.
            The test `test_repeated_updates_match_a_loop_of_single_updates` compares this with a loop of single updates.

            Why look at the variance? Real targets are noisy, and the noise decides how much $Q$ still wiggles.
            Now let the targets scatter with variance $\sigma_r^2$, independent of each other and of $Q_k$.
            Then $\operatorname{Var} Q_{k+1} = (1-\alpha)^2 \operatorname{Var} Q_k + \alpha^2 \sigma_r^2$.
            From a fixed $Q_0$, a geometric sum gives $\operatorname{Var} Q_k = \alpha\,\sigma_r^2\,\big(1 - (1-\alpha)^{2k}\big)/(2 - \alpha)$.
            At the fixed point $V = (1-\alpha)^2 V + \alpha^2 \sigma_r^2$, so $V = \alpha\,\sigma_r^2 / (2 - \alpha)$.
            This is the stationary variance of an AR(1) process with coefficient $1 - \alpha$ (Hamilton 1994, chapter 3).
            The test `test_spread_after_k_updates_matches_parallel_runs` checks the first formula on many parallel runs.
            The test `test_constant_alpha_keeps_a_spread` checks the second on one long seeded run.
            The test `test_q_learning_reaches_value_iteration` runs the update on a corridor and reaches the $Q^*$ of value iteration.
            """),
            "Derivation: the max lies too high": mo.md(r"""
            Why start with one action $b$? The max is at least each entry (T3), and that holds in every draw.
            For every action $b$, the max is at least the estimate of $b$: $\max_a \hat Q(a) \ge \hat Q(b)$.
            Take the expectation of both sides: $\mathbb{E}[\max_a \hat Q(a)] \ge \mathbb{E}[\hat Q(b)] = Q(b)$.
            This holds for every $b$, so it also holds for the best one:

            $$\mathbb{E}\big[\max_a \hat Q(a)\big] \;\ge\; \max_b Q(b).$$

            Equality needs the best action to win in every draw. With Gaussian noise and two or more actions, the inequality is strict.

            Why the distribution of the max? The inequality gives only a direction, not the size of the bias.
            Let $\Phi$ be the standard normal CDF. The distribution of the max gives the exact size:
            $P(\max_a \hat Q(a) \le x) = \prod_a \Phi\big((x - Q(a))/\sigma\big)$.
            Differentiate it for the density, then integrate $x$ times the density on a grid.
            Let $e_M$ be the mean of the max of $M$ standard normals.
            For $M$ tied actions the bias is $\sigma\,e_M$, with $e_2 = 1/\sqrt{\pi}$ and $e_3 = 3/(2\sqrt{\pi})$.
            Any lead keeps the bias at or below $\sigma\,e_M$: $Q(a) \le \max Q$ gives $\max_a \hat Q(a) - \max Q \le \sigma \max_a z_a$.
            Tests: `test_expected_max_matches_textbook_values` (Harter 1961), `test_expected_max_of_two_matches_clark` (Clark 1961),
            `test_max_pdf_is_the_derivative_of_max_cdf` and `test_bias_curves_match_expected_max_and_monte_carlo`.

            Why a bound? The grid integral gives numbers, but not how $e_M$ grows with $M$. Fix $\lambda > 0$.
            Use Jensen's inequality, bound the max by the sum, and use $\mathbb{E}[e^{\lambda z}] = e^{\lambda^2/2}$ for a standard normal $z$:

            $$e^{\lambda e_M} \le \mathbb{E}\big[e^{\lambda \max_a z_a}\big] \le \sum_a \mathbb{E}\big[e^{\lambda z_a}\big] = M\,e^{\lambda^2/2}.$$

            Take the log and divide by $\lambda$: $e_M \le \ln M / \lambda + \lambda / 2$.
            For $M \ge 2$, the choice $\lambda = \sqrt{2 \ln M}$ gives $e_M \le \sqrt{2 \ln M}$.
            Source: Boucheron, Lugosi and Massart (2013), section 2.5.
            The test `test_expected_max_stays_below_the_maximal_inequality` checks the bound for $M = 2$ to $20$.
            """),
            "Derivation: the double estimator does not overestimate": mo.md(r"""
            Take the setting of section 2 with two tables of estimates, $\hat Q_A(a)$ and $\hat Q_B(a)$.
            Why two tables? The bias came from one lucky error that both chooses and judges.
            Table $A$ picks $\hat a = \arg\max_a \hat Q_A(a)$. This choice depends only on the noise of table $A$.
            Assume that table $B$ has its own noise, independent of table $A$.
            Then for each fixed choice, $\mathbb{E}[\hat Q_B(\hat a) \mid \hat a] = Q(\hat a)$. Average over the choices:

            $$\mathbb{E}\big[\hat Q_B(\hat a)\big] = \sum_a P(\hat a = a)\, Q(a) \;\le\; \max_a Q(a).$$

            A weighted mean never exceeds the largest value (T4). It equals the max when all actions tie.
            Each pick of a worse action pulls the mean of the double estimate down.
            Its mean never drops below the smallest true value.
            In double Q-learning the independence holds only roughly.
            Both tables learn along the same episodes, and the robot acts on $Q_A + Q_B$.
            Tests: `test_double_estimator_matches_monte_carlo`, `test_pick_probabilities_match_monte_carlo`
            and `test_double_estimator_never_overestimates`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A gripper can choose one of {_c["m"]} grasps for a cup. All grasps are equally good, with true value {_c["value"]:.2f}.
            Each value estimate carries noise $\sigma = {_c["sigma"]:.2f}$.
            The mean of the max of {_c["m"]} standard normals is $e_{{{_c["m"]}}} = {_c["e_m"]:.3f}$.
            With $r = {_c["r"]:.0f}$ and $\gamma = {_c["gamma"]:.0f}$, each target uses only the {_c["m"]} grasp estimates.
            Explain why, on average, the Q-learning target lies higher than the double Q-learning target, and by how much.
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    Q-learning takes the max of the {_c["m"]} estimates, and the max picks the luckiest error.
                    On average its target is $r + \gamma\,(Q + \sigma\,e_{{{_c["m"]}}}) = {_c["r"]:.0f} + {_c["gamma"]:.0f} \cdot ({_c["value"]:.2f} + {_c["sigma"]:.2f} \cdot {_c["e_m"]:.3f}) = {_c["single"]:.3f}$.
                    So it lies $\sigma\,e_{{{_c["m"]}}} = {_c["bias"]:.3f}$ too high.
                    Double Q-learning lets table $A$ choose a grasp and table $B$ judge it.
                    Table $B$ has its own noise, so its estimate of the chosen grasp is fair.
                    All grasps have the true value {_c["value"]:.2f}, so the double target is {_c["double"]:.3f} on average: the true value.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 2 and 3, and the second and third derivations.
            Then read Sutton and Barto (2018), section 6.7, and van Hasselt (2010).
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
