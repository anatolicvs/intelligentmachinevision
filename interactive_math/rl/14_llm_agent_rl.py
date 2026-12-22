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
def lesson_settings():
    """Settings of the lesson: agent_rl.py, the README and "config" in results/summary.json.

    tokens: the move word and the end-of-turn token of one reply. starts: starts in each batch. eval_starts: fixed starts
    of each evaluation, every eval_every updates.
    """
    return {"slack": 2, "lam_token": 0.95, "tokens": 2, "G": 8, "batch": 256, "starts": 32, "eval_starts": 200, "eval_every": 10,
            "model": "Qwen2.5-0.5B-Instruct"}


@app.function
def turn_lambda():
    """The GAE factor between two turns: the factor of the lesson counts tokens, and a reply has two of them."""
    k = lesson_settings()
    return k["lam_token"] ** k["tokens"]


@app.function
def walk_values(D, q):
    """V[r, u]: chance of success after r right moves and u slips, if each later move is right with probability q.

    The goal is D right moves away, and the budget is D + 2 turns. A slip leads one cell away, so it costs two turns.
    So one slip is allowed and the second one is fatal. Closed form with m = D - r cells left at the start of the count.
    """
    m = D - np.arange(D + 1, dtype=float)
    V = np.zeros((D + 2, D + 3))
    V[: D + 1, 0] = q**m + m * q ** (m + 1.0) * (1.0 - q)
    V[: D + 1, 1] = q ** (m + 1.0)
    V[D, 0] = 1.0
    V[D + 1, 1] = 1.0
    return V


@app.function
def finished(r, u, D):
    """None while the episode runs, else its reward: 1 at the goal, 0 when no turn is left."""
    if r - u == D:
        return 1.0
    return 0.0 if r + u == D + lesson_settings()["slack"] else None


@app.function
def play_moves(slips, D):
    """The episode in which the robot slips at the given turns and moves right at all others. Returns the moves and the reward."""
    r, u, moves = 0, 0, []
    while finished(r, u, D) is None:
        right = (len(moves) + 1) not in slips
        moves.append(int(right))
        r, u = r + right, u + (not right)
    return moves, finished(r, u, D)


@app.function
def credits(moves, D, q):
    """Chance of success before each turn and at the end, the credit of a group method and the credit of an exact critic."""
    V, r, u, chance = walk_values(D, q), 0, 0, []
    for move in moves:
        chance.append(float(V[r, u]))
        r, u = r + move, u + 1 - move
    chance.append(finished(r, u, D))
    return np.array(chance), np.full(len(moves), chance[-1] - chance[0]), np.diff(chance)


@app.function
def gradient_stats(D, q, lam, kappa):
    """Exact mean and noise of the policy gradient of one episode, with one logit for each state (r, u).

    The critic is kappa V + (1 - kappa) V(start), and the advantage is GAE with the factor lam between turns and gamma = 1.
    lam = 1 and kappa = 0 give the group method with an exact baseline. All numbers are relative to |grad J|:
    noise = trace of the covariance / |grad J|^2, bias = |mean - grad J| / |grad J|. by_turn splits the mean square by turn.
    """
    V, q2 = walk_values(D, q), q * (1.0 - q)
    guess = kappa * V + (1.0 - kappa) * V[0, 0]
    last = D + lesson_settings()["slack"]
    reach = np.zeros((D + 3, D + 4))
    reach[0, 0] = 1.0
    for turn in range(last):
        for u in range(turn + 1):
            r = turn - u
            if reach[r, u] > 0.0 and finished(r, u, D) is None:
                reach[r + 1, u] += q * reach[r, u]
                reach[r, u + 1] += (1.0 - q) * reach[r, u]
    first, second = np.zeros((D + 3, D + 4)), np.zeros((D + 3, D + 4))
    true2 = mean2 = gap2 = square = turns = 0.0
    by_turn, spread = np.zeros(last), np.zeros(4)
    for turn in range(last - 1, -1, -1):
        for u in range(turn + 1):
            r = turn - u
            if reach[r, u] == 0.0 or finished(r, u, D) is not None:
                continue
            one, two, value = [], [], []
            for a, b in ((r + 1, u), (r, u + 1)):
                end = finished(a, b, D)
                delta = (guess[a, b] if end is None else end) - guess[r, u]
                value.append(V[a, b] if end is None else end)
                one.append(delta + lam * first[a, b])
                two.append(delta**2 + 2.0 * lam * delta * first[a, b] + lam**2 * second[a, b])
            first[r, u] = q * one[0] + (1.0 - q) * one[1]
            second[r, u] = q * two[0] + (1.0 - q) * two[1]
            p = reach[r, u]
            true, mean = p * q2 * (value[0] - value[1]), p * q2 * (one[0] - one[1])
            true2, mean2, gap2 = true2 + true**2, mean2 + mean**2, gap2 + (mean - true) ** 2
            part = p * q2 * ((1.0 - q) * two[0] + q * two[1])
            square, turns = square + part, turns + p
            by_turn[turn] += part
            spread += p * np.array([V[r, u], V[r, u] ** 2, V[r, u] - guess[r, u], V[r, u] * (1.0 - 2.0 * guess[r, u]) + guess[r, u] ** 2])
    s = spread / turns
    explained = 1.0 - (s[3] - s[2] ** 2) / (s[0] - s[0] ** 2)
    return {"noise": (square - mean2) / true2, "bias": math.sqrt(gap2 / true2), "by_turn": by_turn / true2, "turns": turns,
            "explained": explained, "grad2": true2, "start": float(V[0, 0])}


@app.function
def group_noise(D, q, G):
    """Noise of one episode for a group method with G episodes, with the unbiased baseline: the mean of the G - 1 others.

    The first part is the noise with the exact baseline V(start). The second part is the price of the estimated baseline.
    """
    s = gradient_stats(D, q, 1.0, 0.0)
    score2 = q * (1.0 - q) * s["turns"]  # mean squared length of the score vector of one episode
    return s["noise"] + (s["start"] * (1.0 - s["start"]) * score2 / s["grad2"] + 1.0) / (G - 1)


@app.function
def batch_error(noise, bias, episodes):
    """Relative error of the mean gradient of a batch: sqrt(bias^2 + noise / episodes)."""
    return math.sqrt(bias**2 + noise / episodes)


@app.function
def grid_distances(size):
    """Share of each start distance (2, 3, ...) for the sampling rule of grid_task.py: all ordered pairs of cells, distance >= 2."""
    cells = [(a, b) for a in range(size) for b in range(size)]
    d = np.array([abs(x[0] - y[0]) + abs(x[1] - y[1]) for x in cells for y in cells])
    count = np.bincount(d[d >= 2])
    return count / count.sum()


@app.function
def break_even(D, q, G, cost, lam):
    """The smallest share kappa of the truth at which the critic gives the smaller error for the same compute, or None."""
    group = batch_error(group_noise(D, q, G), 0.0, lesson_settings()["batch"])
    for kappa in np.linspace(0.0, 1.0, 21):
        s = gradient_stats(D, q, lam, float(kappa))
        if batch_error(cost * s["noise"], s["bias"], lesson_settings()["batch"]) <= group:
            return float(kappa)
    return None


@app.function
def measured_curves():
    """Greedy success after every 10 updates of 256 episodes, in percent: (mean, low, high) with the 95 % interval over seeds.

    Source: "curve" in reinforcement_learning/llm_agent_rl/results/summary.json (5 x 5, 12 seeds) and results/grid7/ (4 seeds).
    """
    return {
        "5 x 5": {
            "PPO": [(6.5, 6.5, 6.5), (31.1, 27.7, 34.7), (66.5, 54.7, 78.6), (85.0, 74.6, 94.1), (93.8, 85.6, 98.7), (94.9, 87.4, 99.0),
                    (92.8, 84.3, 98.3), (93.8, 84.8, 99.1), (95.9, 87.9, 100.0), (90.2, 78.6, 99.8), (96.4, 89.5, 100.0)],
            "GRPO": [(6.5, 6.5, 6.5), (31.3, 27.1, 35.4), (58.2, 46.0, 71.2), (87.9, 77.1, 97.8), (95.2, 89.9, 98.8), (95.3, 88.2, 99.4),
                     (98.0, 95.7, 99.8), (96.0, 91.0, 99.4), (99.8, 99.5, 100.0), (99.3, 98.7, 99.8), (99.2, 98.0, 100.0)]},
        "7 x 7": {
            "PPO": [(6.5, 6.5, 6.5), (28.2, 25.6, 30.9), (50.9, 35.0, 67.9), (77.6, 44.1, 96.8), (79.0, 46.2, 99.8), (88.5, 65.5, 100.0),
                    (87.2, 65.6, 99.1), (98.5, 95.9, 100.0), (98.6, 97.0, 100.0), (100.0, 100.0, 100.0), (97.9, 94.0, 100.0),
                    (95.5, 86.9, 100.0), (97.6, 93.6, 100.0), (97.8, 93.2, 100.0), (99.2, 98.5, 100.0), (100.0, 100.0, 100.0)],
            "GRPO": [(6.5, 6.5, 6.5), (30.9, 25.0, 36.8), (49.5, 34.0, 66.6), (62.9, 51.1, 84.0), (74.1, 48.2, 100.0), (96.4, 90.1, 99.8),
                     (99.0, 97.6, 99.9), (94.8, 87.0, 99.2), (98.0, 94.8, 100.0), (92.5, 77.9, 100.0), (99.5, 98.5, 100.0),
                     (100.0, 100.0, 100.0), (99.5, 98.5, 100.0), (99.5, 98.5, 100.0), (100.0, 100.0, 100.0), (100.0, 100.0, 100.0)]},
    }


@app.function
def measured_costs():
    """The dedicated 5 x 5 runs: seconds of one update, GPU memory in GiB, mean success over all checkpoints in percent, and
    the difference PPO minus GRPO of that mean with its 95 % interval, in points. 7 x 7: the same difference.

    Source: "throughput", "auc_mean_success" and "ppo_minus_grpo" of the two summary.json files.
    """
    return {"PPO": {"seconds": 13.93, "memory": 38.71, "area": 76.98}, "GRPO": {"seconds": 11.07, "memory": 31.42, "area": 78.8},
            "difference": {"5 x 5": (-1.8, -6.0, 2.4), "7 x 7": (0.0, -8.4, 6.3)}}


@app.function
def measured_signals():
    """5 x 5 runs by phase: (updates, explained variance of the PPO critic, share of GRPO groups with equal rewards).

    Source: the table "Training signals" in reinforcement_learning/llm_agent_rl/README.md.
    """
    return [("1 to 10", 0.013, 0.603), ("11 to 30", 0.547, 0.671), ("31 to 60", 0.017, 0.890), ("61 to 100", -0.055, 0.932)]


@app.function
def cost_ratio():
    """Seconds of one PPO update over seconds of one GRPO update, measured on the 5 x 5 grid with the same 256 episodes."""
    k = measured_costs()
    return k["PPO"]["seconds"] / k["GRPO"]["seconds"]


@app.function
def teach_back_case():
    """The teach-back question: a long walk and a critic that has learned little."""
    return {"D": 8, "q": 0.6, "low": 0.0, "high": 0.75}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does a group method such as GRPO use as the advantage of one turn?",
         "The reward of the whole episode minus the mean of its group. Every turn of the episode gets the same number."),
        ("What does an exact critic give as the advantage of one turn, and what is the sum over the episode?",
         "The change of the chance of success, V($s_{k+1}$) - V($s_{k}$). The sum is R - V($s_{0}$), the credit that a group method gives to every turn."),
        ("A failed episode holds five right moves and two slips. Who blames the right moves?",
         "The group method: all turns get a negative advantage. An exact critic gives right moves a credit of zero or more."),
        ("Both methods have the same mean gradient. What is the difference?",
         "The noise. The group method counts the luck of all other turns in every turn. An exact critic removes this luck."),
        ("What does the factor lambda of GAE trade?",
         "With lambda = 1, the advantage uses the real outcome: no critic bias, but the luck of all later turns. "
         "With lambda = 0, it trusts the critic for the rest: little noise, but the full bias of a wrong critic."),
        ("When is the group mean a good baseline?",
         "When the starts differ in difficulty, the episodes are short and the group is not tiny. "
         "The estimate of the baseline adds noise in proportion to 1 / (G - 1)."),
        ("What does a critic cost, beside time and memory?",
         "It must learn first. A critic that knows only the mean gives a biased gradient for lambda < 1."),
        ("PPO takes 26 % more time per update. When does the critic still pay?",
         "When it lowers the error of the gradient for the same compute: $\\mathrm{bias}^{2}$ + 1.26 $n_{\\mathrm{critic}}$ / M below $n_{\\mathrm{group}}$ / M."),
        ("The explained variance of the critic falls to zero late in training. Is the critic broken?",
         "Not necessarily. If almost every episode succeeds, the reward hardly varies, so there is nothing left to explain."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Value: chance of success",
         "V(s) is the chance that an episode in state s still succeeds. At the end of an episode, V is the reward R."),
        ("T2", "Differences telescope to last minus first",
         "In a sum of differences x(k+1) - x(k), every inner term cancels. The sum is the last x minus the first x."),
        ("T3", "Score of a move averages zero",
         "The score of a move, 1[right] - q, has the mean 0 under the policy: q (1 - q) + (1 - q) (0 - q) = 0."),
        ("T4", "Bias stays, noise falls with M",
         "The mean of M independent copies of an estimate has the mean squared error $\\mathrm{bias}^{2}$ + variance / M."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("K", "Critic credit: change of V", ["T1", "T2"]),
        ("U", "Same mean gradient at lambda one", ["K", "T3"]),
        ("N", "Lambda trades noise against bias", ["U", "T4"]),
        ("S", "Small groups add baseline noise", ["T3", "T4"]),
        ("G", "When the critic pays off", ["N", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A group of 4 episodes from one start earns the rewards 1, 0, 0, 1. What is the advantage of the first one?",
         "0.5", ["1", "-0.5"],
         "The group method subtracts the group mean 0.5 from the reward 1. The answer 1 forgets the baseline. "
         "If this was new, read [GRPO: the group advantage](../post_training/04_grpo_group_advantage.py), section 1."),
        ("footing", "What does GAE with λ = 1 give as the advantage of step t?",
         "The return minus V(sₜ)", ["The TD error of step t alone", "The return alone"],
         r"With $\lambda = 1$ the critic guesses in the middle cancel: $\hat A_t = G_t - V(s_t)$. "
         r"The TD error alone is the case $\lambda = 0$. "
         "If this was new, read [Generalized advantage estimation](07_gae.py), section 2."),
        ("footing", "REINFORCE subtracts a constant b from every return. What happens to the mean of the gradient?",
         "It stays the same", ["It shrinks as b grows", "It grows as b grows"],
         r"The score $\nabla_\theta \log \pi_\theta(a)$ has the mean 0, so b times the score has the mean 0. "
         "The baseline changes only the spread of the estimate. "
         "If this was new, read [Policy gradient](06_policy_gradient.py), section 2."),
        (1, "Start values: q = 0.8, D = 4, slips in turns 2 and 4, so R = 0. Which credit does the group method give turn 1?",
         "-0.67", ["+0.09", "0"],
         r"The group method gives every turn $R - V(s_0) = 0 - 0.67$. "
         r"The answer +0.09 is the credit of the exact critic: turn 1 raised the chance of success. "
         "The answer 0 assumes that a right move is never blamed."),
        (1, "What do the credits of the exact critic add up to over one episode?",
         "R - V(s₀)", ["0 in every episode", "R, the full reward"],
         r"The credits $V(s_{k+1}) - V(s_k)$ telescope (T2), and the last value is the reward (T1). "
         "The answer 0 mixes this up with the mean credit of one state, which is 0. "
         "The answer R forgets the chance of success at the start."),
        (2, "The critic knows only V($s_{0}$), so κ = 0. You lower λ from 1 to 0 (D = 4, q = 0.6). What does the bias do?",
         "It grows", ["It stays at 0", "It falls"],
         r"For $\lambda < 1$ the advantage uses $\hat V(s_{k+1})$, and this value depends on the move. "
         "A wrong critic then moves the mean: the bias grows from 0 to 0.90. "
         "The answer 0 assumes that a critic can only remove noise."),
        (2, "The critic is exact, so κ = 1 (D = 4, q = 0.6). Which explained variance does its log show?",
         "About 0.24", ["Exactly 1", "Exactly 0"],
         r"Even $\hat V = V$ leaves the variance $V(1 - V)$ of the next moves in each state. "
         "Nobody predicts that luck. The answer 1 assumes that a perfect critic predicts every reward."),
        (3, "You shrink the group from G = 8 to G = 2 (D = 4, q = 0.6). What happens to the noise of one episode?",
         "It about doubles", ["It stays the same", "It grows seven times"],
         r"The noise is $n_\infty + \text{const}/(G - 1)$: 11.9 at $G = 8$, 24.8 at $G = 2$. "
         "Only the baseline part grows seven times. The luck of the turns stays. "
         "The answer 'the same' assumes that an unbiased baseline adds no noise."),
        (3, "Start values of section 3: G = 8, κ = 0.5, c = 1.26, q = 0.6. D grows from 4 to 10. Which method loses more?",
         "The group method", ["The critic", "Both lose the same share"],
         "The group error grows from 0.22 to 0.72, the critic error from 0.19 to 0.50. "
         "Each group advantage carries the luck of all other turns, and a long walk has more of them. "
         "The tempting answer 'the critic' counts its price, but the price is a fixed factor c."),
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
def all_episodes(D, q):
    """Every possible episode: (probability, moves, states before each move, reward)."""
    done, open_ones = [], [(1.0, [], [(0, 0)])]
    while open_ones:
        p, moves, states = open_ones.pop()
        reward = finished(*states[-1], D)
        if reward is not None:
            done.append((p, moves, states[:-1], reward))
            continue
        r, u = states[-1]
        open_ones.append((p * q, moves + [1], states + [(r + 1, u)]))
        open_ones.append((p * (1.0 - q), moves + [0], states + [(r, u + 1)]))
    return done


@app.function
def gae_of(states, reward, guess, lam):
    """GAE by its definition, for one episode: the factor lam^l times the TD error l turns later, gamma = 1."""
    v = [guess(s) for s in states] + [reward]
    delta = [v[k + 1] - v[k] for k in range(len(states))]
    return [sum(lam**l * delta[k + l] for l in range(len(states) - k)) for k in range(len(states))]


@app.function
def test_the_chance_of_success_matches_all_episodes():
    for D in (1, 2, 4, 6):
        for q in (0.3, 0.6, 0.95):
            V, episodes = walk_values(D, q), all_episodes(D, q)
            assert abs(sum(e[0] for e in episodes) - 1.0) < 1e-12
            hit, seen = {}, {}
            for p, _, states, reward in episodes:
                for s in states:
                    seen[s], hit[s] = seen.get(s, 0.0) + p, hit.get(s, 0.0) + p * reward
            assert all(abs(hit[s] / seen[s] - V[s]) < 1e-12 for s in seen)


@app.function
def test_the_credits_of_all_turns_add_up():
    # Along each episode the critic credits sum to R - V(start). Over all episodes, each state has the mean credit 0.
    D, q = 4, 0.7
    total = {}
    for p, moves, states, reward in all_episodes(D, q):
        chance, group, critic = credits(moves, D, q)
        assert abs(critic.sum() - (reward - walk_values(D, q)[0, 0])) < 1e-12 and np.allclose(group, critic.sum())
        assert all(c >= -1e-12 for c, m in zip(critic, moves) if m) and all(c <= 1e-12 for c, m in zip(critic, moves) if not m)
        for s, c in zip(states, critic):
            total[s] = total.get(s, 0.0) + p * c
    assert max(abs(x) for x in total.values()) < 1e-12
    assert play_moves({2, 4}, 4) == ([1, 0, 1, 0, 1, 1], 0.0) and play_moves({2}, 4) == ([1, 0, 1, 1, 1, 1], 1.0)


@app.function
def test_the_mean_gradient_is_the_slope_of_the_success():
    # Give each state its own logit and differentiate the success probability with central differences.
    D, q = 3, 0.65
    states = sorted({s for _, _, visited, _ in all_episodes(D, q) for s in visited})
    start = math.log(q / (1.0 - q))

    def success(logits, r=0, u=0):
        end = finished(r, u, D)
        if end is not None:
            return end
        chance = 1.0 / (1.0 + math.exp(-logits[(r, u)]))
        return chance * success(logits, r + 1, u) + (1.0 - chance) * success(logits, r, u + 1)

    slope2 = 0.0
    for s in states:
        up, down = ({t: start + (d if t == s else 0.0) for t in states} for d in (1e-5, -1e-5))
        slope2 += ((success(up) - success(down)) / 2e-5) ** 2
    for lam, kappa in [(1.0, 0.0), (1.0, 0.4), (1.0, 1.0), (0.6, 1.0), (0.0, 1.0)]:  # each of these is unbiased
        s = gradient_stats(D, q, lam, kappa)
        assert abs(s["grad2"] - slope2) < 1e-8 and s["bias"] < 1e-12
    assert gradient_stats(D, q, 0.6, 0.4)["bias"] > 0.05


@app.function
def test_noise_bias_and_explained_variance_match_all_episodes():
    for D, q, lam, kappa in [(2, 0.5, 1.0, 0.0), (4, 0.6, 0.9, 0.5), (4, 0.85, 0.0, 1.0), (5, 0.4, 0.5, 0.2)]:
        V = walk_values(D, q)
        guess = lambda s: kappa * V[s] + (1.0 - kappa) * V[0, 0]  # noqa: B023
        mean, true, square, tokens = {}, {}, 0.0, []
        for p, moves, states, reward in all_episodes(D, q):
            for s, m, a in zip(states, moves, gae_of(states, reward, guess, lam)):
                mean[s] = mean.get(s, 0.0) + p * (m - q) * a
                true[s] = true.get(s, 0.0) + p * (m - q) * reward  # REINFORCE without a baseline
                square += p * ((m - q) * a) ** 2
                tokens.append((p, reward, reward - guess(s)))
        size = sum(x**2 for x in true.values())
        s = gradient_stats(D, q, lam, kappa)
        assert abs(s["noise"] - (square - sum(x**2 for x in mean.values())) / size) < 1e-8
        assert abs(s["bias"] - math.sqrt(sum((mean[t] - true[t]) ** 2 for t in true) / size)) < 1e-8
        w, reward, miss = np.array(tokens).T
        var = lambda x: float(w @ x**2 / w.sum() - (w @ x / w.sum()) ** 2)  # noqa: B023
        assert abs(s["explained"] - (1.0 - var(miss) / var(reward))) < 1e-8
        assert abs(s["turns"] - w.sum()) < 1e-10 and abs(s["by_turn"].sum() * size - square) < 1e-10


@app.function
def test_the_price_of_a_small_group_matches_all_groups():
    # List every group of G episodes of a short walk, with the mean of the G - 1 other rewards as the baseline.
    for D, q, G in [(1, 0.6, 2), (1, 0.8, 3), (2, 0.5, 2)]:
        episodes = all_episodes(D, q)
        states = sorted({s for e in episodes for s in e[2]})
        score = np.zeros((len(episodes), len(states)))
        for i, (_, moves, visited, _) in enumerate(episodes):
            for s, m in zip(visited, moves):
                score[i, states.index(s)] = m - q
        p, R = np.array([e[0] for e in episodes]), np.array([e[3] for e in episodes])
        mean, square = np.zeros(len(states)), 0.0
        for group in np.ndindex(*([len(episodes)] * G)):
            g, chance = list(group), float(np.prod(p[list(group)]))
            others = (R[g].sum() - R[g]) / (G - 1)
            estimate = (R[g] - others) @ score[g] / G
            assert np.allclose(estimate, G / (G - 1) * ((R[g] - R[g].mean()) @ score[g] / G))  # the group mean, rescaled
            mean, square = mean + chance * estimate, square + chance * float(estimate @ estimate)
        size = float(mean @ mean)
        assert abs(G * (square - size) / size - group_noise(D, q, G)) < 1e-8


@app.function
def test_the_batch_error_matches_simulated_batches():
    # 400 seeded batches of 256 episodes. The relative standard error of the mean squared error is at most sqrt(2 / 400) = 7 %.
    # The tolerance of 15 % on its root is 28 % or more on the square, so 4 standard errors: a false failure is rarer than 1e-4.
    D, q, lam, kappa, batches, M = 4, 0.6, 0.9, 0.5, 400, 256
    V, rng, n = walk_values(D, q), np.random.default_rng(0), 400 * 256
    guess = np.pad(kappa * V + (1.0 - kappa) * V[0, 0], 2)[2:, 2:]
    r, u, alive, log = np.zeros(n, int), np.zeros(n, int), np.ones(n, bool), []
    for _ in range(D + 2):
        move = rng.random(n) < q
        a, b = r + (move & alive), u + (~move & alive)
        goal, over = a - b == D, a + b == D + 2
        nxt = np.where(goal, 1.0, np.where(over, 0.0, guess[a, b]))
        log.append((r, u, move, alive, np.where(alive, nxt - guess[r, u], 0.0)))
        r, u, alive = a, b, alive & ~goal & ~over
    adv, grad, true = np.zeros(n), np.zeros((batches, D + 2, D + 3)), np.zeros((D + 2, D + 3))
    for r, u, move, alive, delta in reversed(log):
        adv = delta + lam * adv
        np.add.at(grad, (np.repeat(np.arange(batches), M)[alive], r[alive], u[alive]), ((move - q) * adv)[alive] / M)
    for p, moves, states, reward in all_episodes(D, q):
        for s, m in zip(states, moves):
            true[s] += p * (m - q) * reward
    error = math.sqrt(float(np.mean(np.sum((grad - true) ** 2, axis=(1, 2)))) / float(np.sum(true**2)))
    s = gradient_stats(D, q, lam, kappa)
    assert abs(error / batch_error(s["noise"], s["bias"], M) - 1.0) < 0.15


@app.function
def test_grid_distances_match_sampled_starts():
    # 200,000 seeded pairs of cells, without the pairs closer than 2. The standard error of the mean is below 0.005.
    rng = np.random.default_rng(1)
    for size in (5, 7):
        a, b = rng.integers(0, size, size=(2, 200_000, 2))
        d = np.abs(a - b).sum(axis=1)
        share = grid_distances(size)
        assert abs(d[d >= 2].mean() - float(np.arange(share.size) @ share)) < 0.04


@app.function
def test_quiz_answers():
    # Footing: the group advantage of rewards 1, 0, 0, 1; GAE with lambda = 1 is the return minus the value and with
    # lambda = 0 one TD error; any baseline R - V_hat(s) keeps the mean gradient (no bias, the same |grad J|).
    rewards = np.array([1.0, 0.0, 0.0, 1.0])
    assert abs(rewards[0] - rewards.mean() - 0.5) < 1e-12
    V = walk_values(4, 0.6)
    guess = lambda s: float(V[s])  # noqa: E731
    for _, _, states, reward in all_episodes(4, 0.6):
        after = [guess(s) for s in states[1:]] + [reward]
        assert np.allclose(gae_of(states, reward, guess, 1.0), [reward - guess(s) for s in states], atol=1e-12)
        assert np.allclose(gae_of(states, reward, guess, 0.0), np.subtract(after, [guess(s) for s in states]), atol=1e-12)
    base = gradient_stats(4, 0.6, 1.0, 0.0)
    for kappa in (0.5, 1.0):
        s = gradient_stats(4, 0.6, 1.0, kappa)
        assert s["bias"] < 1e-12 and abs(s["grad2"] - base["grad2"]) < 1e-12
    assert abs(0.6 * (1.0 - 0.6) + (1.0 - 0.6) * (0.0 - 0.6)) < 1e-12
    # Section 1: start values q = 0.8, D = 4, slips in turns 2 and 4. The episode fails; the group credit of every turn
    # is -0.67, the critic credit of turn 1 is +0.09, and the critic credits add up to R - V(s_0).
    moves, reward = play_moves({2, 4}, 4)
    chance, group, critic = credits(moves, 4, 0.8)
    assert reward == 0.0 and f"{group[0]:.2f}" == "-0.67" and f"{critic[0]:+.2f}" == "+0.09"
    assert abs(critic.sum() - (reward - chance[0])) < 1e-12 and np.allclose(group, critic.sum())
    # Section 2: D = 4, q = 0.6. With kappa = 0 the bias grows from 0 at lambda = 1 to 0.90 at lambda = 0.
    # An exact critic shows the explained variance 0.24, not 1.
    assert gradient_stats(4, 0.6, 1.0, 0.0)["bias"] < 1e-12 and f"{gradient_stats(4, 0.6, 0.0, 0.0)['bias']:.2f}" == "0.90"
    assert f"{gradient_stats(4, 0.6, 1.0, 1.0)['explained']:.2f}" == "0.24"
    # Section 3: G = 8 to G = 2 at D = 4, q = 0.6: the noise goes from 11.9 to 24.8, about twice; the baseline part
    # grows by (8 - 1) / (2 - 1) = 7. At the start values the group error grows from 0.22 to 0.72 as D goes from 4 to 10,
    # the critic error from 0.19 to 0.50.
    n8, n2, exact = group_noise(4, 0.6, 8), group_noise(4, 0.6, 2), gradient_stats(4, 0.6, 1.0, 0.0)["noise"]
    assert f"{n8:.1f}" == "11.9" and f"{n2:.1f}" == "24.8" and 1.9 < n2 / n8 < 2.2
    assert abs((n2 - exact) / (n8 - exact) - 7.0) < 1e-9
    M, c = lesson_settings()["batch"], cost_ratio()
    assert f"{c:.2f}" == "1.26" and lesson_settings()["G"] == 8
    errors = {}
    for D in (4, 10):
        s = gradient_stats(D, 0.6, turn_lambda(), 0.5)
        errors[D] = (batch_error(group_noise(D, 0.6, 8), 0.0, M), batch_error(c * s["noise"], s["bias"], M))
    assert [f"{x:.2f}" for x in (*errors[4], *errors[10])] == ["0.22", "0.19", "0.72", "0.50"]
    assert errors[10][0] / errors[4][0] > errors[10][1] / errors[4][1]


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
    # Plots: the critic method is blue, the group method is orange, a chance of success or a truth is dark gray.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Language-model agents: a critic for each turn, or one score for the episode

    A language model walks a robot over a grid. In each turn it reads the position and answers with one word.
    The reward comes only at the end: 1 at the goal, else 0. Which of the turns earned it?
    PPO trains a *critic*, a second network that predicts the reward from the middle of an episode.
    GRPO has no critic. It compares whole episodes from the same start.
    This notebook shows what the critic adds, what it costs, and when the simple comparison is enough.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The lesson: PPO and GRPO on two grids | [`reinforcement_learning/llm_agent_rl/README.md`](../../reinforcement_learning/llm_agent_rl/README.md) |
    | `group_advantages`, `Critic` and the training loop | [`agent_rl.py`](../../reinforcement_learning/llm_agent_rl/agent_rl.py) |
    | The task: moves, budget and reward | [`grid_task.py`](../../reinforcement_learning/llm_agent_rl/grid_task.py) |
    | GAE for a robot that gets a reward in every step | [`interactive_math/rl/07_gae.py`](07_gae.py) |
    | The group mean, and groups without a signal | [`interactive_math/post_training/04_grpo_group_advantage.py`](../post_training/04_grpo_group_advantage.py) |
    | Token masks, and samples of an old policy | [`interactive_math/post_training/07_multi_turn_stale_policies.py`](../post_training/07_multi_turn_stale_policies.py) |

    | Term | Meaning |
    |:---|:---|
    | turn | One reply of the model and the answer of the environment |
    | start | A pair of a start cell and a goal cell |
    | group | $G$ episodes from the same start |
    | advantage | The number that says how strongly training raises or lowers the probability of a reply |
    | $V(s)$ | The chance that an episode in state $s$ still succeeds |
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
    ## 1. Credit: one number for all turns, or one for each

    The reward arrives only at the end, but training changes the probability of every turn. Which turns earned it?
    A turn helps if it raises the chance of success $V(s)$ (T1). So first we need that chance in the middle of an episode.
    The goal is $D$ moves away, and the robot has $D + {lesson_settings()["slack"]}$ turns, as in the lesson.
    A right move brings it one cell closer. A slip leads one cell away, so it costs two turns. One slip is allowed, the second one is fatal.
    Let each move be right with probability $q$. Then the chance of success at the start is $V(s_0) = q^D + D\,q^{{D+1}}(1-q)$.

    A group method compares the reward $R$ with the mean of the group. For a large group, this mean is $V(s_0)$:

    $$A_k^{{\text{{group}}}} = R - V(s_0) \quad \text{{for every turn }} k.$$

    An exact critic knows the chance of success after every turn. Its credit is the change of this chance.
    The credits are differences, so their sum keeps only the two ends (T2):

    $$A_k^{{\text{{critic}}}} = V(s_{{k+1}}) - V(s_k), \qquad \sum_k A_k^{{\text{{critic}}}} = R - V(s_0).$$

    Sources: [Shao et al. (2024)](https://arxiv.org/abs/2402.03300), section 4.1.1, for the group, and
    [Schulman et al. (2016)](https://arxiv.org/abs/1506.02438) for the critic. The toy leaves out the borders of the grid and the division by the standard deviation.
    You write the episode yourself: choose the two turns with a slip.
    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    credit_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"V(s_0) &= \note{nq}{\tangle{q}}^{\,\tangle{D}} + \note{nd}{\tangle{D}} \cdot \tangle{q}^{\,\tangle{D} + 1} \cdot (1 - \tangle{q}) \\[6pt]"
            r"\text{slips} &\text{ in turn } \note{ni}{\tangle{i}} \text{ and in turn } \note{nj}{\tangle{j}}"
            r"\end{aligned}"
        ),
        parameters={
            "q": {"value": 0.8, "min_value": 0.3, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
            "D": {"value": 4, "min_value": 2, "max_value": 10, "step": 1, "digits": 0, "color": MODEL},
            "i": {"value": 2, "min_value": 1, "max_value": 12, "step": 1, "digits": 0, "color": UNCERTAINTY},
            "j": {"value": 4, "min_value": 1, "max_value": 12, "step": 1, "digits": 0, "color": UNCERTAINTY},
        },
        notes={"nq": "chance of a right move", "nd": "distance to the goal", "ni": "first slip", "nj": "second slip"},
        theme="light",
    ))
    return (credit_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, credit_widget, mo):
    _read = lambda _w: (float(_w["q"]), *(int(round(_w[_n])) for _n in ("D", "i", "j")))
    (_q, _D, _i, _j), (_q0, _D0, _i0, _j0) = _read(credit_widget.values), _read(credit_widget.committed_values)
    episode = play_moves({_i, _j}, _D)
    _chance, _group, _critic = credits(episode[0], _D, _q)
    _chance0 = credits(play_moves({_i0, _j0}, _D0)[0], _D0, _q0)[0]
    _slips = [{"k": _k + 0.5, "y": float((_chance[_k] + _chance[_k + 1]) / 2)} for _k, _m in enumerate(episode[0]) if not _m]
    chance_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            x: { domain: [0, last], label: "turns played", ticks: last, tickFormat: "d" },
            y: { domain: [0, 1.04], grid: true, tickFormat: ".0%", label: "chance of success V" },
            marks: [
                Plot.line(before, { x: "k", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "k", y: "v", stroke: "#222222", strokeWidth: 2.8 }), Plot.dot(rows, { x: "k", y: "v", fill: "#222222", r: 4 }),
                Plot.text(slips, { x: "k", y: "y", text: () => "slip", fill: "#b45b1b", dx: 16, fontWeight: "bold" }), Plot.ruleY([0]),
            ],
        })""",
        variables={"rows": [{"k": _k, "v": float(_c)} for _k, _c in enumerate(_chance)], "slips": _slips, "last": max(len(_chance), len(_chance0)) - 1,
                   "before": [{"k": _k, "v": float(_c)} for _k, _c in enumerate(_chance0)]},
        width=440, height=310,
    )
    _names = ["group: R − V(start)", "exact critic: change of V"]
    _turns = [f"{_k + 1} {'right' if _m else 'slip'}" for _k, _m in enumerate(episode[0])]
    _bars = [{"turn": _t, "kind": _n, "v": float(_x)} for _n, _xs in zip(_names, (_group, _critic)) for _t, _x in zip(_turns, _xs)]
    credit_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            color: { legend: true, domain: names, range: ["#b45b1b", "#246bce"] },
            fx: { label: "turn", axis: "bottom", domain: turns, padding: 0.15 },
            x: { domain: names, axis: null },
            y: { domain: [-1, 1], grid: true, label: "advantage of the turn" },
            marks: [Plot.barY(bars, { fx: "turn", x: "kind", y: "v", fill: "kind" }), Plot.ruleY([0])],
        })""",
        variables={"bars": _bars, "names": _names, "turns": _turns},
        width=600, height=310,
    )
    mo.vstack([
        credit_widget,
        mo.hstack([chance_plot, credit_plot], justify="start", align="end", gap=1),
        mo.md(r"""
        Left: the chance of success along your episode. Right: the advantage of each turn from both methods.
        While you drag, the dashed gray curve keeps the chance from before the drag.
        """),
    ], gap=0.6)
    return (episode,)


@app.cell(hide_code=True)
def _(credit_widget, episode, mo):
    _v = credit_widget.values
    _q, _D = float(_v["q"]), int(round(_v["D"]))
    _moves, _reward = episode
    _chance, _group, _critic = credits(_moves, _D, _q)
    _right, _slips = [_k for _k, _m in enumerate(_moves) if _m], [_k for _k, _m in enumerate(_moves) if not _m]
    _planned = sorted({int(round(_v["i"])), int(round(_v["j"]))})
    _late = [_t for _t in _planned if _t > len(_moves)]
    _note = f" The slip planned for turn {_late[0]} never happens, because the episode ends before." if _late else ""
    _worst = int(np.argmin(_critic))
    _start = f"At the start, the chance was $V(s_0) = {_chance[0]:.3f}$."
    _blame = (rf"The group method gives ${_group[0]:+.2f}$ to all {len(_moves)} turns, so it {'punishes' if _group[0] < 0 else 'rewards'} {len(_right)} right "
              rf"{'move' if len(_right) == 1 else 'moves'} and {len(_slips)} {'slip' if len(_slips) == 1 else 'slips'} alike.")
    _who = (f"The critic puts the largest blame on turn {_worst + 1}: ${_critic[_worst]:+.2f}$." if _critic[_worst] < -1e-9
            else "The critic blames no turn.")
    mo.md(rf"""
    **Analogy.** A chess player loses a game of 40 moves. "All 40 moves were bad" is one way to learn from it.
    A coach who rates each position finds the one move that threw the game away.

    **Do.** Predict first, then drag to check:

    1. Move both slips to turn 2. The episode now succeeds. What does each method say about the slip?
    2. Put the slips back to turns 2 and 4. Which turns after the fatal slip still get a credit?
    3. Raise $q$ to 0.95. Which of the two slips becomes more expensive for the critic?

    **Observe.** The episode has {len(_moves)} turns and ends with $R = {_reward:.0f}$. {_start}{_note} {_blame} {_who}

    The credits of the critic add up to ${_critic.sum():+.2f}$. The group method gives this number to every single turn.

    Both methods are right on average. Over many episodes, a slip lowers the success rate, so the group method punishes it, too.
    The group method needs more episodes to find out, because each advantage also carries the luck of all other turns.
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
    mo.md(rf"""
    ## 2. Noise against bias: how far to trust the critic

    Section 1 ends with a puzzle: both methods are right on average (T3). So what does the critic buy?
    Training averages the policy gradient over a batch. Two errors can spoil this average.
    *Noise* falls with more episodes. *Bias* stays (T4). A critic can lower the first and add the second.

    The critic is a network in training. The toy gives it a share $\kappa$ of the truth. With $\kappa = 0$ it knows only $V(s_0)$, like a group mean.
    Generalized advantage estimation (GAE) mixes the real outcome and the critic with a factor $\lambda$:

    - $\lambda = 1$ waits for the real reward. No critic can bias it, but the luck of all later turns stays in it.
    - $\lambda = 0$ takes the next value of the critic for the truth. This removes the luck, and it copies every error of the critic.

    The lesson uses $\lambda = {lesson_settings()["lam_token"]}$ for each token. A reply has {lesson_settings()["tokens"]} tokens, so one turn counts ${turn_lambda():.2f}$.
    The toy gives each state its own probability, at one common value $q$. It computes noise and bias exactly, for one start.
    All errors are relative to the length of the true gradient. The batch has {lesson_settings()["batch"]} episodes, as in the lesson.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    trust_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"\hat A_k &= \textstyle\sum_{l \ge 0} \note{nl}{\tangle{lam}}^{\,l} \,\big[\hat V(s_{k+l+1}) - \hat V(s_{k+l})\big], \quad D = \note{nd}{\tangle{D}} \\[4pt]"
            r"\hat V(s) &= \note{nk}{\tangle{kappa}} \cdot V(s) + (1 - \tangle{kappa}) \cdot V(s_0), \quad q = \note{nq}{\tangle{q}}"
            r"\end{aligned}"
        ),
        parameters={
            "lam": {"value": 0.9, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": MODEL},
            "D": {"value": 4, "min_value": 1, "max_value": 10, "step": 1, "digits": 0, "color": MODEL},
            "kappa": {"value": 0.5, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
            "q": {"value": 0.6, "min_value": 0.3, "max_value": 0.95, "step": 0.01, "digits": 2, "color": WEIGHT},
        },
        notes={"nl": {"text": r"$\lambda$ between two turns", "side": "top"}, "nd": {"text": "distance to the goal", "side": "top"},
               "nk": {"text": "what the critic knows", "side": "bottom"}, "nq": {"text": "chance of a right move", "side": "bottom"}},
        theme="light",
    ))
    return (trust_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, trust_widget):
    _read = lambda _w: (float(_w["q"]), int(round(_w["D"])), float(_w["lam"]), float(_w["kappa"]))
    (_q, _D, _lam, _kappa), (_q0, _D0, _, _kappa0) = _read(trust_widget.values), _read(trust_widget.committed_values)
    _M, _grid = lesson_settings()["batch"], np.linspace(0.0, 1.0, 21)
    _sweep = lambda _dd, _qq, _kk: [gradient_stats(_dd, _qq, float(_l), _kk) for _l in _grid]
    _stats, _names = _sweep(_D, _q, _kappa), ["critic: total error", "noise part", "bias part"]
    _rows = []
    for _l, _s in zip(_grid, _stats):
        for _n, _y in zip(_names, (batch_error(_s["noise"], _s["bias"], _M), batch_error(_s["noise"], 0.0, _M), _s["bias"])):
            _rows.append({"lam": float(_l), "y": float(_y), "part": _n})
    trust_stats = {"now": gradient_stats(_D, _q, _lam, _kappa), "group": group_noise(_D, _q, lesson_settings()["G"]),
                   "best": float(_grid[int(np.argmin([batch_error(_s["noise"], _s["bias"], _M) for _s in _stats]))])}
    _level = batch_error(trust_stats["group"], 0.0, _M)
    _before = [{"lam": float(_l), "y": float(batch_error(_s["noise"], _s["bias"], _M))} for _l, _s in zip(_grid, _sweep(_D0, _q0, _kappa0))]
    error_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            color: { legend: true, domain: names, range: ["#246bce", "#a23b78", "#222222"] },
            x: { domain: [0, 1], label: "λ between two turns" },
            y: { domain: [0, top], grid: true, label: "relative error of the gradient" },
            marks: [
                Plot.ruleY([level], { stroke: "#b45b1b", strokeWidth: 2, strokeDasharray: "7,4" }),
                Plot.text([level], { y: d => d, text: () => "group method, G = 8", frameAnchor: "left", dx: 6, dy: -8, fill: "#b45b1b" }),
                Plot.ruleX([now], { stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(before, { x: "lam", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "lam", y: "y", z: "part", stroke: "part", strokeWidth: d => d.part === names[0] ? 3.2 : 1.8, clip: true }),
                Plot.dot([point], { x: "lam", y: "y", fill: "#246bce", stroke: "white", r: 6.5 }), Plot.ruleY([0]),
            ],
        })""",
        variables={"rows": _rows, "names": _names, "level": _level, "now": _lam, "before": _before, "top": float(1.12 * max(_level, *(_r["y"] for _r in _rows))),
                   "point": {"lam": _lam, "y": batch_error(trust_stats["now"]["noise"], trust_stats["now"]["bias"], _M)}},
        width=540, height=310,
    )
    _kinds = ["group", "critic"]
    _parts = list(zip(_kinds, (gradient_stats(_D, _q, 1.0, 0.0)["by_turn"], trust_stats["now"]["by_turn"])))
    turn_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            color: { legend: true, domain: names, range: ["#b45b1b", "#246bce"] },
            fx: { label: "turn", axis: "bottom", padding: 0.15, tickFormat: "d" },
            x: { domain: names, axis: null },
            y: { domain: [0, top], grid: true, label: "mean square of the turn's part" },
            marks: [Plot.barY(bars, { fx: "turn", x: "kind", y: "v", fill: "kind" }), Plot.ruleY([0])],
        })""",
        variables={"names": _kinds, "top": 1.08 * float(max(_xs.max() for _, _xs in _parts)),
                   "bars": [{"turn": _k + 1, "kind": _n, "v": float(_x)} for _n, _xs in _parts for _k, _x in enumerate(_xs)]},
        width=480, height=310,
    )
    mo.vstack([
        trust_widget,
        mo.hstack([error_plot, turn_plot], justify="start", align="end", gap=1),
        mo.md(r"""
        Left: the error of the gradient for every $\lambda$, split into noise and bias. The orange line is the group method with the same episodes.
        Right: where the noise comes from. Each bar is the mean square that one turn adds, in units of the squared true gradient.
        While you drag, the dashed gray curve keeps the total error from before the drag.
        """),
    ], gap=0.6)
    return (trust_stats,)


@app.cell(hide_code=True)
def _(mo, trust_stats, trust_widget):
    _v, _M, _G = trust_widget.values, lesson_settings()["batch"], lesson_settings()["G"]
    _now, _group = trust_stats["now"], trust_stats["group"]
    _mine, _other = batch_error(_now["noise"], _now["bias"], _M), batch_error(_group, 0.0, _M)
    _verdict = ("The two methods are about equally good here." if abs(_mine / _other - 1.0) < 0.05
                else "The critic gives the better gradient here." if _mine < _other else "The group method gives the better gradient here.")
    mo.md(rf"""
    **Analogy.** You plan a trip and ask a local after every stage how long the rest will take.
    A good local saves you the wait for the end. A local who always gives the same answer adds nothing. If you still trust him, you plan badly.

    **Do.** Predict first, then drag to check:

    1. Set $\kappa = 1$ and lower $\lambda$ to 0. What happens to the bias, and what to the noise?
    2. Set $\kappa = 0$ and do the same. Why is the critic now worse than no critic?
    3. Set $\kappa = 0.5$ and $\lambda = 0.9$, then raise $D$ from 1 to 10. Does the critic gain or lose against the group?

    **Observe.** With $\lambda = {float(_v["lam"]):.2f}$ and $\kappa = {float(_v["kappa"]):.2f}$, one episode has the noise ${_now["noise"]:.1f}$. The group method has ${_group:.1f}$ with $G = {_G}$.
    This number counts episodes. With so many of them, the noise of the mean is as long as the true gradient.
    For {_M} episodes, the critic gives the relative error $\sqrt{{{_now["bias"]:.3f}^2 + {_now["noise"]:.1f}/{_M}}} = {_mine:.3f}$ and the group ${_other:.3f}$.
    {_verdict} The best $\lambda$ for your critic is near ${trust_stats["best"]:.2f}$.

    The log of PPO shows the *explained variance*: the part of the reward differences that the critic predicts.
    Your critic would show ${_now["explained"]:.2f}$. A perfect critic would show only ${gradient_stats(int(round(_v["D"])), float(_v["q"]), 1.0, 1.0)["explained"]:.2f}$, because nobody can predict the luck of the next moves.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_trust = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_trust])
    return (check_trust,)


@app.cell(hide_code=True)
def _(check_trust, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_trust.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = measured_costs()
    mo.md(rf"""
    ## 3. The price: a small group, or a second network

    Section 2 compared the methods for the same number of episodes. But the two methods pay in different places.
    A fair comparison puts both on the same compute.

    The group method estimates $V(s_0)$ from the other $G - 1$ episodes. A mean of $G - 1$ rewards keeps some noise (T4).
    This estimate adds noise in proportion to $1/(G-1)$.
    It also spends $G$ episodes on one start. But it needs no training of its own.

    PPO needs a second network. In the lesson, one update takes {_c["PPO"]["seconds"]:.2f} s with the critic and {_c["GRPO"]["seconds"]:.2f} s without it.
    So $M$ episodes for GRPO cost as much as $M/c$ episodes for PPO, with $c = {cost_ratio():.2f}$.
    The lower line of the formula puts both methods on the same compute. $n$ is the noise of one episode, and $b$ is the bias.

    The critic keeps the $\lambda$ of the lesson, {turn_lambda():.2f} for each turn. The chance of a right move $q$ comes from section 2.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    price_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"e_{\text{group}}^2 &= \frac{1}{256}\Big(n_\infty + \text{const} \,/\, (\note{ng}{\tangle{G}} - 1)\Big), \quad D = \note{nd}{\tangle{D}} \\[6pt]"
            r"e_{\text{critic}}^2 &= b_\kappa^2 + \note{nc}{\tangle{c}} \cdot \frac{n_\kappa}{256}, \quad \kappa = \note{nk}{\tangle{kappa}}"
            r"\end{aligned}"
        ),
        parameters={
            "G": {"value": lesson_settings()["G"], "min_value": 2, "max_value": 32, "step": 1, "digits": 0, "color": DATA},
            "D": {"value": 4, "min_value": 1, "max_value": 10, "step": 1, "digits": 0, "color": MODEL},
            "c": {"value": round(cost_ratio(), 2), "min_value": 1.0, "max_value": 3.0, "step": 0.02, "digits": 2, "color": WEIGHT},
            "kappa": {"value": 0.5, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
        },
        notes={"ng": {"text": "episodes in a group", "side": "top"}, "nd": {"text": "distance to the goal", "side": "top"},
               "nc": {"text": "compute of PPO over GRPO", "side": "bottom"}, "nk": {"text": "what the critic knows", "side": "bottom"}},
        theme="light",
    ))
    return (price_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, price_widget, trust_widget):
    _read = lambda _w: (int(round(_w["G"])), int(round(_w["D"])), float(_w["c"]), float(_w["kappa"]))
    (_G, _D, _c, _kappa), (_G0, _, _c0, _kappa0) = _read(price_widget.values), _read(price_widget.committed_values)
    _q, _M, _ds = float(trust_widget.values["q"]), lesson_settings()["batch"], range(1, 11)

    def _critic(_dd, _cc, _kk):
        _s = gradient_stats(_dd, _q, turn_lambda(), _kk)
        return float(batch_error(_cc * _s["noise"], _s["bias"], _M))

    _group = lambda _dd, _gg: float(batch_error(group_noise(_dd, _q, _gg), 0.0, _M))
    _names = ["group method", "critic"]
    _rows = [{"D": _d, "y": _group(_d, _G), "kind": _names[0]} for _d in _ds] + [{"D": _d, "y": _critic(_d, _c, _kappa), "kind": _names[1]} for _d in _ds]
    _old = [{"D": _d, "y": _group(_d, _G0), "kind": _names[0]} for _d in _ds] + [{"D": _d, "y": _critic(_d, _c0, _kappa0), "kind": _names[1]} for _d in _ds]
    price_now = {"group": _group(_D, _G), "critic": _critic(_D, _c, _kappa), "even": break_even(_D, _q, _G, _c, turn_lambda())}
    distance_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 50,
            color: { legend: true, domain: names, range: ["#b45b1b", "#246bce"] },
            x: { domain: [1, 10], label: "distance to the goal D", ticks: 10 },
            y: { type: "log", grid: true, ticks: 5, tickFormat: "~g", label: "relative error for the same compute" },
            marks: [
                Plot.ruleX([now], { stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(before, { x: "D", y: "y", z: "kind", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "D", y: "y", z: "kind", stroke: "kind", strokeWidth: 3 }),
                Plot.dot(rows.filter(d => d.D === now), { x: "D", y: "y", fill: "kind", stroke: "white", r: 6.5 }),
            ],
        })""",
        variables={"rows": _rows, "before": _old, "names": _names, "now": _D},
        width=520, height=310,
    )
    _limit = float(gradient_stats(_D, _q, 1.0, 0.0)["noise"])
    _sizes = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 28, 32]
    size_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            x: { domain: [2, 32], label: "episodes in a group G", ticks: [2, 4, 8, 16, 24, 32] },
            y: { domain: [0, top], grid: true, label: "noise of one episode, group method" },
            marks: [
                Plot.ruleY([limit], { stroke: "#222222", strokeDasharray: "6,4", strokeWidth: 2 }),
                Plot.text([limit], { y: d => d, text: () => "exact baseline V(start)", frameAnchor: "right", dx: -4, dy: 14, fill: "#222222" }),
                Plot.line(rows, { x: "G", y: "y", stroke: "#b45b1b", strokeWidth: 3 }),
                Plot.dot([now], { x: "G", y: "y", fill: "#b45b1b", stroke: "white", r: 6.5 }), Plot.ruleY([0]),
            ],
        })""",
        variables={"rows": [{"G": _g, "y": float(group_noise(_D, _q, _g))} for _g in _sizes], "limit": _limit,
                   "now": {"G": _G, "y": float(group_noise(_D, _q, _G))}, "top": float(1.1 * group_noise(_D, _q, 2))},
        width=480, height=310,
    )
    mo.vstack([
        price_widget,
        mo.hstack([distance_plot, size_plot], justify="start", align="end", gap=1),
        mo.md(rf"""
        Left: the error of the gradient for the compute of {_M} GRPO episodes, over the distance $D$. The vertical scale is logarithmic.
        Right: the noise of the group method over the group size, for your $D$.
        While you drag, the dashed gray curves keep the errors from before the drag.
        """),
    ], gap=0.6)
    return (price_now,)


@app.cell(hide_code=True)
def _(mo, price_now, price_widget, trust_widget):
    _v, _q = price_widget.values, float(trust_widget.values["q"])
    _G, _D, _c = int(round(_v["G"])), int(round(_v["D"])), float(_v["c"])
    _limit, _noise = gradient_stats(_D, _q, 1.0, 0.0)["noise"], group_noise(_D, _q, _G)
    _even = (rf"Here the critic pays if it knows at least the share $\kappa \approx {price_now['even']:.2f}$ of the truth." if price_now["even"] is not None
             else "Here even a perfect critic does not pay.")
    _size = {_n: float(np.arange(grid_distances(_n).size) @ grid_distances(_n)) for _n in (5, 7)}
    mo.md(rf"""
    **Analogy.** A class can compare its marks with each other, or it can hire a teacher.
    The comparison is free, but a class of two says little. The teacher costs money and helps only after some years of study.

    **Do.** Predict first, then drag to check:

    1. Drag $G$ down to 2. How much of the noise now comes from the baseline?
    2. Set $\kappa = 0$. At which distances is the critic worse than the group, although it costs more?
    3. Set $\kappa = 1$ and raise $c$. Which price can a perfect critic ask for at $D = 4$?

    **Observe.** With $G = {_G}$, the noise of one episode is ${_noise:.1f}$. An exact baseline would give ${_limit:.1f}$. So the small group adds {100 * (_noise / _limit - 1):.0f} %.
    At $D = {_D}$ and for the same compute, the error is ${price_now["group"]:.3f}$ with the group and ${price_now["critic"]:.3f}$ with the critic.
    {_even}

    The distance matters most. Both errors grow with $D$, but the group method collects the luck of more and more turns.
    The lesson stays at the short end. On the 5 x 5 grid, the mean shortest way has {_size[5]:.1f} moves. On the 7 x 7 grid, it has {_size[7]:.1f}.

    Three things make the group mean a good choice:

    - The starts differ in difficulty. The group removes this difference, and a mean over the complete batch would not.
    - The episodes are short, so little luck hides in the other turns.
    - The success rate is far from 0 and 1. Else most groups tie and carry no signal, as [notebook 04](../post_training/04_grpo_group_advantage.py) shows.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_price = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_price])
    return (check_price,)


@app.cell(hide_code=True)
def _(check_price, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_price.value)})
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _curves, _c, _set = measured_curves(), measured_costs(), lesson_settings()
    _names, _plots = ["GRPO", "PPO"], []
    for _grid, _seeds in (("5 x 5", 12), ("7 x 7", 4)):
        _rows = [{"x": _set["eval_every"] * _k * _set["batch"] / 1000, "y": _m, "lo": _lo, "hi": _hi, "kind": _n} for _n in _names for _k, (_m, _lo, _hi) in enumerate(_curves[_grid][_n])]
        _plots.append(ObservablePlot("""
            Plot.plot({
                width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
                color: { legend: true, domain: names, range: ["#b45b1b", "#246bce"] },
                x: { label: "training episodes in thousands" },
                y: { domain: [0, 100], grid: true, label: title },
                marks: [
                    Plot.areaY(rows, { x: "x", y1: "lo", y2: "hi", z: "kind", fill: "kind", fillOpacity: 0.16 }),
                    Plot.line(rows, { x: "x", y: "y", z: "kind", stroke: "kind", strokeWidth: 2.6 }),
                    Plot.dot(rows, { x: "x", y: "y", fill: "kind", r: 3 }), Plot.ruleY([0]),
                ],
            })""",
            variables={"rows": _rows, "names": _names, "title": f"success in %, {_grid} grid, {_seeds} seeds"},
            width=510, height=300,
        ))
    _signals = "\n    ".join(f"| {_u} | {_e:.3f} | {100 * _t:.0f} % |" for _u, _e, _t in measured_signals())
    _first, _second = _curves["5 x 5"]["PPO"], _curves["5 x 5"]["GRPO"]
    _d = lambda _g: "{:+.1f} points [{:+.1f}, {:+.1f}]".format(*_c["difference"][_g])
    mo.vstack([
        mo.md(rf"""
        ## 4. What the lesson measured, and what the toy does not show

        The lesson trains the same small language model, {_set["model"]}, with both methods on two grids.
        Every {_set["eval_every"]} updates, it plays {_set["eval_starts"]} fixed starts. The bands are 95 % intervals over the training seeds.
        """),
        mo.hstack(_plots, justify="start", align="end", gap=1),
        mo.md(rf"""
    | 5 x 5 grid | PPO with a critic | GRPO |
    |:---|---:|---:|
    | Mean success over all checkpoints | {_c["PPO"]["area"]:.1f} % | {_c["GRPO"]["area"]:.1f} % |
    | Time of one update | {_c["PPO"]["seconds"]:.2f} s | {_c["GRPO"]["seconds"]:.2f} s |
    | Peak GPU memory of one run | {_c["PPO"]["memory"]:.1f} GiB | {_c["GRPO"]["memory"]:.1f} GiB |

    In the mean success, PPO minus GRPO is {_d("5 x 5")} on the 5 x 5 grid. On the 7 x 7 grid it is {_d("7 x 7")}.
    Both intervals contain 0. So the critic gave no measurable gain, and it cost {100 * (cost_ratio() - 1):.0f} % more time for each update.

    | Updates | PPO: explained variance of the critic | GRPO: groups with equal rewards |
    |:---|---:|---:|
    {_signals}

    The critic knew almost nothing in the first 10 updates. In the same 10 updates, the success rose from {_first[0][0]:.1f} % to {_first[1][0]:.1f} % with PPO and to {_second[1][0]:.1f} % with GRPO.
    Later almost every episode succeeds. Then the critic has nothing left to explain, and most groups tie.
    Sources: [`results/summary.json`](../../reinforcement_learning/llm_agent_rl/results/summary.json),
    [`results/grid7/summary.json`](../../reinforcement_learning/llm_agent_rl/results/grid7/summary.json) and the table "Training signals" of the lesson.

    The toy has limits:

    - It looks at one gradient for one start. Training takes many steps with a changing policy, a clip range, a KL penalty and {_set["starts"]} starts in each batch.
    - The lesson divides the group advantages by their standard deviation, and PPO normalizes over the batch. The toy does neither.
    - A critic network does not err as a fixed share $\kappa$. The explained variance of the lesson also counts the differences between starts, so do not read $\kappa$ from it.
    - All states share the weights of one network. In the toy, each state learns alone.
    - The toy expects a small gain from a half-trained critic on these short walks. The measurement fits this, but the lesson did not measure the noise of its gradients. So the cause stays open.
        """),
    ], gap=0.6)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Derivation: the chance of success, and why the credits add up": mo.md(r"""
        Why count slips? The credit of a turn needs the chance of success after every turn (T1).
        A slip costs two turns: the turn itself and one more to undo it. With a budget of $D + 2$, one slip is allowed.
        Without any slip, the robot needs $D$ right moves: $q^D$.
        With exactly one slip, it needs $D + 1$ right moves. The slip can happen in any of the first $D$ turns, because after $D$ right moves the episode is over.
        So $V(s_0) = q^D + D\,q^{D+1}(1-q)$. With $m$ cells left and no slip so far, put $m$ for $D$. After one slip, only right moves help: $q^{m+1}$.

        Why do the credits add up to the same number on every path? They form a telescope sum (T2).
        Each value appears once with a plus and once with a minus:

        $$\sum_{k=0}^{K-1} \big[V(s_{k+1}) - V(s_k)\big] = V(s_K) - V(s_0) = R - V(s_0).$$

        At the end, $V(s_K)$ is the reward itself. With $\gamma = 1$ and no reward before the end, $V(s_{k+1}) - V(s_k)$ is the TD error of
        the [GAE notebook](07_gae.py). Its mean over the next move is 0, because $V(s_k)$ is the mean of $V(s_{k+1})$.
        Tests: `test_the_chance_of_success_matches_all_episodes`, `test_the_credits_of_all_turns_add_up`.
        """),
        "Derivation: which advantages are unbiased": mo.md(r"""
        Why care about the mean? More episodes shrink the noise, but a wrong mean stays (T4).
        Each state $s$ has its own logit $\theta_s$, and $\pi(\text{right}) = q$ is the sigmoid of $\theta_s$. The score of a move is $\psi = \mathbf 1[\text{right}] - q$.
        Its mean is 0 (T3). The slope of the success with respect to $\theta_s$ is

        $$\frac{\partial J}{\partial \theta_s} = P(s)\, q(1-q)\,\big[V(s, \text{right}) - V(s, \text{slip})\big].$$

        $P(s)$ is the chance to visit $s$. Any number that does not depend on the move can be subtracted from the advantage, because $\mathbb E[\psi] = 0$.
        So $R$, $R - V(s_0)$ and $R - \hat V(s)$ give the same mean for every $\hat V$. This is the case $\lambda = 1$.

        For $\lambda < 1$, the advantage contains $\hat V(s_{k+1})$ with the weight $1 - \lambda$. This value depends on the move.
        If it is wrong, the mean gradient is wrong. The GAE paper calls an estimator without this error $\gamma$-just (Definition 1).
        With $\hat V = V$, every $\lambda$ is unbiased.
        Test: `test_the_mean_gradient_is_the_slope_of_the_success`.
        """),
        "Derivation: exact noise without a simulation": mo.md(r"""
        Why compute the noise exactly? A simulation would add its own sampling noise to the comparison of section 2.
        The gradient of one episode has one entry for each visited state: $g_s = \psi_s \hat A_s$. A walk never returns to the same state, because the number of turns grows.
        The total variance is the sum over the states:

        $$\operatorname{tr}\operatorname{Cov}(g) = \sum_s P(s)\, \mathbb E[\psi^2 \hat A^2 \mid s] - \sum_s \mathbb E[g_s]^2.$$

        GAE obeys $\hat A_k = \delta_k + \lambda \hat A_{k+1}$. So its first two moments follow from the last turn backward:

        $$\mathbb E[\hat A_k^2 \mid s, a] = \delta^2 + 2\lambda\delta\, \mathbb E[\hat A_{k+1} \mid s'] + \lambda^2\, \mathbb E[\hat A_{k+1}^2 \mid s'].$$

        The noise number is $n = \operatorname{tr}\operatorname{Cov}(g) / \lVert \nabla J \rVert^2$. The mean of $M$ episodes has the squared relative error $b^2 + n/M$.
        Where does the luck enter? For the group method, $\hat A = R - V(s_0)$ contains the turns before $k$ and the turns after $k$.
        The critic with $\lambda = 1$ removes the turns before $k$, because $V(s_k)$ already contains them. A smaller $\lambda$ also removes the turns after $k$.
        Tests: `test_noise_bias_and_explained_variance_match_all_episodes`, `test_the_batch_error_matches_simulated_batches`.
        """),
        "Derivation: the price of a small group": mo.md(r"""
        Why does a small group cost noise? Its baseline is a mean of only $G - 1$ rewards (T4).
        Write $\rho_i = R_i - V(s_0)$, and let $S_i$ be the vector of all scores of episode $i$. Both have the mean 0.
        With the mean of the other episodes as baseline, the estimate of one group is

        $$\hat g = \frac1G \sum_i \rho_i S_i - \frac{1}{G(G-1)} \sum_{i \ne j} \rho_j S_i.$$

        The first sum is the estimate with the exact baseline. The second sum has the mean 0, and it is uncorrelated with the first.
        In its square, only two kinds of pairs survive: a pair $(i, j)$ with itself, and with $(j, i)$. They give

        $$\frac{\mathbb E[\rho^2]\, \mathbb E\lVert S \rVert^2 + \lVert \nabla J \rVert^2}{G(G-1)}.$$

        Here $\mathbb E[\rho^2] = V(s_0)(1 - V(s_0))$, and $\mathbb E\lVert S\rVert^2 = q(1-q)$ times the mean number of turns.
        Divide by $\lVert\nabla J\rVert^2$ and multiply by $G$: the noise of one episode grows by a constant over $G - 1$.

        The group mean with the own reward gives the same estimate times $(G-1)/G$. [Notebook 04](../post_training/04_grpo_group_advantage.py) derives this factor.
        Test: `test_the_price_of_a_small_group_matches_all_groups` lists every possible group.
        """),
        "Derivation: the explained variance": mo.md(r"""
        Why look at this number? The log of PPO reports it while the critic trains.
        The explained variance is $1 - \operatorname{Var}(R - \hat V)/\operatorname{Var}(R)$ over all turns. It is 1 if the critic predicts every reward, and 0 for a constant.
        Rewards are 0 or 1 here, so $\mathbb E[R \mid s] = \mathbb E[R^2 \mid s] = V(s)$. This gives $\mathbb E[(R - \hat V)^2 \mid s] = V(1 - 2\hat V) + \hat V^2$.
        Even $\hat V = V$ leaves the variance $V(1-V)$ in each state. So a perfect critic stays below 1.

        A value below 0 is possible: the critic then predicts worse than a constant.
        If almost all episodes succeed, $\operatorname{Var}(R)$ is tiny, and a small error of the critic gives a large negative number.
        Test: `test_noise_bias_and_explained_variance_match_all_episodes`.
        """),
    })
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _M, _G = teach_back_case(), lesson_settings()["batch"], lesson_settings()["G"]
    _group = batch_error(group_noise(_c["D"], _c["q"], _G), 0.0, _M)
    _stats = {_k: gradient_stats(_c["D"], _c["q"], turn_lambda(), _k) for _k in (_c["low"], _c["high"])}
    _err = {_k: batch_error(cost_ratio() * _s["noise"], _s["bias"], _M) for _k, _s in _stats.items()}
    _zero = gradient_stats(_c["D"], _c["q"], 0.0, _c["low"])
    mo.vstack([
        mo.md(rf"""
        ## 5. Teach back

        **Teach back.** Your agent needs {_c["D"]} right moves, and each move is right with probability {_c["q"]}. GRPO learns slowly.
        A colleague adds a critic and sets $\lambda = 0$ from the first update, "because a critic removes the luck".
        What happens in the first updates? Which $\lambda$ would you choose, and when does the critic pay? Answer aloud before you open the answer.
        """),
        mo.accordion({"Answer": mo.md(rf"""
            At first the critic knows nothing, so $\kappa = {_c["low"]:.0f}$. With $\lambda = 0$, only the last turn of an episode gets a credit.
            The gradient then has the relative bias {_zero["bias"]:.2f}, and no number of episodes removes it.
            Start with $\lambda$ close to 1. The real reward then carries the signal while the critic learns.
            Take $\lambda = {turn_lambda():.2f}$ for each turn and the compute of {_M} GRPO episodes. The untrained critic gives the error {_err[_c["low"]]:.2f}, the group {_group:.2f}.
            With $\kappa = {_c["high"]}$ the critic reaches {_err[_c["high"]]:.2f}. On this long walk it pays after it has learned.
            Watch the explained variance, and compare the success for the same compute, not for the same number of updates.
            """)}),
        mo.md(r"""
        **Gap check.** If you expected a gain from $\lambda = 0$, set $\kappa = 0$ in section 2 and look at the bias.
        If the role of the distance was not clear, drag $D$ in section 3.
        Then read `save_examples` and the two branches of `train` in [`agent_rl.py`](../../reinforcement_learning/llm_agent_rl/agent_rl.py).
        """),
    ])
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
