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
def path_probabilities(eps, u, T):
    """P(off the expert's path after step t) for t = 0 ... T, in the path model.

    On the path the learner slips with probability eps per step. Off the path it gets back with
    probability q = 1/u per step, so one detour lasts u steps on average. u = inf is behavior
    cloning: it never gets back. The recursion p_t = eps + (1 - q - eps) p_{t-1}, p_0 = 0, has the
    closed form p_t = p_inf (1 - rho^t) with p_inf = eps / (q + eps) and rho = 1 - q - eps.
    """
    T = int(T)
    q = 0.0 if math.isinf(u) else 1.0 / u
    if eps + q == 0.0:
        return np.zeros(T + 1)
    rho = 1.0 - q - eps
    return eps / (q + eps) * (1.0 - rho ** np.arange(T + 1))


@app.function
def expected_cost(eps, u, T):
    """J(learner) - J(expert) in the path model: the expected number of steps off the path in T steps.

    Closed form of p_1 + ... + p_T: p_inf (T - rho (1 - rho^T) / (1 - rho)).
    Behavior cloning (u = inf) gives T - (1 - eps)(1 - (1 - eps)^T) / eps.
    """
    T = int(T)
    q = 0.0 if math.isinf(u) else 1.0 / u
    if eps + q == 0.0:
        return 0.0
    rho = 1.0 - q - eps
    return eps / (q + eps) * (T - rho * (1.0 - rho**T) / (q + eps))


@app.function
def first_slip_bound(eps, T):
    """Union bound on P(first slip by step t): t eps, for t = 0 ... T."""
    return eps * np.arange(int(T) + 1, dtype=float)


@app.function
def bc_triangle(eps, T):
    """Area under the staircase t eps for t = 1 ... T: eps T (T + 1) / 2. It bounds the BC cost."""
    return eps * T * (T + 1) / 2.0


@app.function
def bc_bound(eps, T):
    """Ross and Bagnell (2010), Theorem 2.1: J(learner) <= J(expert) + eps T^2 for step costs in [0, 1]."""
    return eps * T * T


@app.function
def dagger_bound(eps, u, T):
    """Ross, Gordon and Bagnell (2011), Theorem 2.2: J(learner) <= J(expert) + u eps T.

    eps is the 0-1 error of the learner on its own states. u bounds Q*_{T-t+1}(s, a) - V*_{T-t+1}(s): the
    extra cost of one wrong action a when the expert acts afterwards. Their Theorem 3.2 covers DAgger: if
    N = O~(uT), some learner among pi_hat_1 ... pi_hat_N has J <= J* + u T eps_N + O(1). There eps_N is the
    loss of the best policy in hindsight on the states of all N rounds.
    """
    return u * eps * T


@app.function
def stationary_off(eps, u):
    """Long-run share of steps off the path: p_inf = eps / (1/u + eps) = u eps / (1 + u eps)."""
    q = 0.0 if math.isinf(u) else 1.0 / u
    return eps / (q + eps) if eps + q > 0.0 else 0.0


@app.function
def doubling_factor(eps, u, T):
    """J(2T) / J(T): near 4 for a cost that grows like T^2, near 2 for a cost that grows like T."""
    return expected_cost(eps, u, 2 * int(T)) / expected_cost(eps, u, T)


@app.function
def ratio_estimate(u, T):
    """Rough cost ratio BC / DAgger: (eps T^2 / 2) / (u eps T) = T / (2u).

    It needs a small eps T (BC cost near eps T^2 / 2) and T >> u (DAgger cost near u eps T).
    test_ratio_estimate_holds_only_in_its_range checks it inside and outside that range.
    """
    return T / (2.0 * u)


@app.function
def sample_episodes(eps, u, T, n, seed):
    """n seeded episodes of the path model: a boolean array (n, T), True = off the path after step t.

    One uniform draw per episode and step decides both cases. On the path, a draw below eps is a slip.
    Off the path, a draw below 1/u is the way back. So the same seed and eps give the same first
    slips, whatever u is.
    """
    T = int(T)
    q = 0.0 if math.isinf(u) else 1.0 / u
    rng = np.random.default_rng(seed)
    off = np.zeros(n, dtype=bool)
    out = np.zeros((n, T), dtype=bool)
    for t in range(T):
        draw = rng.random(n)
        off = np.where(off, draw >= q, draw < eps)
        out[:, t] = off
    return out


@app.function
def off_path_runs(off):
    """Runs of consecutive steps off the path as dicts {episode, x1, x2}: the run covers steps x1 + 1 ... x2."""
    runs = []
    for i, row in enumerate(off):
        edges = np.diff(np.concatenate([[0], row.astype(int), [0]]))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            runs.append({"episode": i, "x1": int(start), "x2": int(stop)})
    return runs


@app.function
def lane_task():
    """The fixed lane task of section 3: slip rate, horizon, half width of the lane, seed, spread of the expert's starts.

    With seed 0, one episode per round (R = 1) finds exactly one side of the lane in round 1 (Do task 2).
    """
    return {"eps": 0.05, "T": 50, "W": 50, "seed": 0, "spread": 2}


@app.function
def spread_starts(rollouts, spread):
    """Start positions of R expert episodes, evenly from -spread to spread, rounded to whole positions."""
    return [int(round(x)) for x in np.linspace(-spread, spread, int(rollouts))]


@app.function
def spread_demos(eps, T, rollouts, spread, W=50):
    """Behavior cloning on R expert episodes that start evenly spread from -spread to spread, on the lane of section 3.

    The expert steers each episode back to the middle, so its labels cover the positions from each start to 0.
    The learner is the lookup table of dagger_rounds: in a state without a label it takes its most common label.
    Spread 0 is plain BC. Returns the exact cost, the error on the learner's own states and the labeled positions.
    """
    T = int(T)
    xs = np.arange(2 * W + 1) - W
    counts = np.zeros(2 * W + 1)
    for x in spread_starts(rollouts, spread):
        for _ in range(T):
            counts[x + W] += 1
            x -= int(np.sign(x))
    known = counts > 0
    votes = [counts[xs > 0].sum(), counts[xs == 0].sum(), counts[xs < 0].sum()]  # labels -1, 0, +1
    default = int(np.argmax(votes)) - 1
    return {"cost": lane_cost(known, default, eps, T, W), "own_error": lane_own_error(known, default, eps, T, W),
            "known": [int(x) for x in xs[known]], "default": default}


@app.function
def lane_transition(known, default, eps, W):
    """Transition matrix of a lookup-table learner on the lane x = -W ... W (row and column x + W).

    In a state with a label it takes the expert action -sign(x), or with probability eps one of the
    two other actions (eps/2 each). In a state without a label it takes the default action.
    Moves stop at the lane edge. This is the learner of compounding_error_lab.py.
    """
    n = 2 * W + 1
    xs = np.arange(n) - W
    expert = -np.sign(xs).astype(int)
    P = np.zeros((n, n))
    for a in (-1, 0, 1):
        prob = np.where(known, np.where(expert == a, 1.0 - eps, eps / 2.0), float(a == default))
        np.add.at(P, (np.arange(n), np.clip(xs + a, -W, W) + W), prob)
    return P


@app.function
def lane_cost(known, default, eps, T, W):
    """Exact expected cost on the lane: the sum over t = 1 ... T of P(x_t != 0), with x_0 = 0."""
    P = lane_transition(known, default, eps, W)
    d = np.zeros(2 * W + 1)
    d[W] = 1.0
    cost = 0.0
    for _ in range(int(T)):
        d = d @ P
        cost += 1.0 - d[W]
    return float(cost)


@app.function
def lane_own_error(known, default, eps, T, W):
    """Error on the learner's own states: the mean over t = 0 ... T-1 of P(action != expert action)."""
    P = lane_transition(known, default, eps, W)
    xs = np.arange(2 * W + 1) - W
    wrong = np.where(known, eps, (default != -np.sign(xs)).astype(float))
    d = np.zeros(2 * W + 1)
    d[W] = 1.0
    total = 0.0
    for _ in range(int(T)):
        total += d @ wrong
        d = d @ P
    return float(total / T)


@app.function
def lane_expert_values(T, W):
    """Backward induction for the expert on the lane.

    V[k, i] is the expert's cost to go with k steps left from x = i - W.
    Q[k, i, j] is the same after one first action (-1, 0, +1)[j].
    """
    n = 2 * W + 1
    xs = np.arange(n) - W
    expert = -np.sign(xs).astype(int)
    V = np.zeros((T + 1, n))
    Q = np.zeros((T + 1, n, 3))
    for k in range(1, T + 1):
        for j, a in enumerate((-1, 0, 1)):
            nxt = np.clip(xs + a, -W, W)
            Q[k, :, j] = (nxt != 0) + V[k - 1, nxt + W]
        V[k] = Q[k, np.arange(n), expert + 1]
    return V, Q


@app.function
def lane_recovery_cost(T, W):
    """u of the lane: the largest extra cost of one wrong action, max over k, x, a of Q*_k(x, a) - V*_k(x)."""
    V, Q = lane_expert_values(int(T), W)
    return float((Q - V[:, :, None])[1:].max())


@app.function
def lane_middle_slip_cost(T, W):
    """Extra cost of one slip in the middle of the lane, Q*_T(0, +1) - V*_T(0), when the expert acts afterwards."""
    V, Q = lane_expert_values(int(T), W)
    return float(Q[int(T), W, 2] - V[int(T), W])


@app.function
def lane_rollouts(known, default, eps, T, n, rng):
    """n episodes of the lookup-table learner on the lane, all from x = 0, with the random generator rng.

    Returns (states, cost). states[k, t] is the position before move t. cost[k] counts the steps that
    end with x != 0, as in compounding_error_lab.py.
    """
    W = (len(known) - 1) // 2
    T = int(T)
    x = np.zeros(n, dtype=int)
    states = np.zeros((n, T), dtype=int)
    cost = np.zeros(n)
    for t in range(T):
        states[:, t] = x
        expert = -np.sign(x)
        slip = rng.random(n) < eps
        first = rng.random(n) < 0.5
        # The two actions that differ from the expert action, in the order -1, 0, +1.
        low = np.where(expert == -1, 0, -1)
        high = np.where(expert == 1, 0, 1)
        action = np.where(known[x + W], np.where(slip, np.where(first, low, high), expert), default)
        x = np.clip(x + action, -W, W)
        cost += x != 0
    return states, cost


@app.function
def dagger_rounds(eps, T, rounds, rollouts, seed, W=50):
    """DAgger on the lane (slide S32; train_dagger in compounding_error_lab.py), seeded.

    This is Algorithm 3.1 of Ross, Gordon and Bagnell (2011) with beta_i = I(i = 1), without its last step:
    the choice of the best learner on validation episodes.
    Round 0 is BC: the learner fits the states of `rollouts` expert episodes, all at x = 0.
    Round m lets the learner of round m - 1 drive `rollouts` episodes, labels each visited state with
    the expert action, adds the labels to all earlier data and refits. In a state without a label the
    learner takes the most common label of its data. Returns one dict per round.
    """
    T, rounds, rollouts = int(T), int(rounds), int(rollouts)
    rng = np.random.default_rng(seed)
    xs = np.arange(2 * W + 1) - W
    counts = np.zeros(2 * W + 1)
    counts[W] = rollouts * T
    history = []
    for m in range(rounds + 1):
        known = counts > 0
        votes = [counts[xs > 0].sum(), counts[xs == 0].sum(), counts[xs < 0].sum()]  # labels -1, 0, +1
        default = int(np.argmax(votes)) - 1
        history.append({
            "round": m,
            "cost": lane_cost(known, default, eps, T, W),
            "own_error": lane_own_error(known, default, eps, T, W),
            "known": [int(x) for x in xs[known]],
            "labels": int(counts.sum()),
            "default": default,
        })
        if m < rounds:
            states, _ = lane_rollouts(known, default, eps, T, rollouts, rng)
            np.add.at(counts, states.ravel() + W, 1)
    return history


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why does the cost of behavior cloning grow like T² while ε T is small?",
         "A slip at step t costs every remaining step, because BC never saw the way back. "
         "The chance of a first slip by step t is about t ε. The sum over t is about ε T²/2. "
         "Once ε T is large, most episodes slip early, and the cost grows like T."),
        ("State the behavior cloning bound. On which states does it measure ε?",
         "J(learner) ≤ J(expert) + ε T² (Ross and Bagnell 2010, Theorem 2.1). "
         "Here ε is the slip rate on the expert's states."),
        ("What does DAgger do in each round?",
         "The current learner drives. The expert labels every state that the learner visits. "
         "The learner then trains on all labels so far: data aggregation."),
        ("Why is the DAgger bound linear in T? What is u?",
         "DAgger's ε counts slips on the learner's own states. Each slip costs at most u extra steps, so J ≤ J* + u ε T. "
         "Ross, Gordon and Bagnell (2011) prove this as Theorem 2.2. "
         "Here u is the largest extra cost of one wrong action when the expert acts afterwards."),
        ("When does the bound ε T² say nothing new?",
         "When ε T > 1. Then ε T² > T, and no learner pays more than T steps."),
        ("Why does more expert data not remove the T² growth in the path model?",
         "More data lowers ε, but the factor T² stays. In this model the expert never leaves its path. "
         "So no demonstration shows the way back. Only states that the learner reaches, with expert labels, teach the way back."),
        ("How can demonstrations show the way back without DAgger, and what is the catch?",
         "Start the expert's episodes at varied places, or in varied copies of the world. The labels then cover states "
         "off the usual path before any training. The catch: the variation must cover the states that the learner "
         "will reach. DAgger finds these states by itself."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Expected count: add the chances",
         "The expected number of steps off the path is the sum of the chances to be off the path, one for each step."),
        ("T2", "Union bound",
         "The chance that at least one of several events happens is at most the sum of their chances."),
        ("T3", "BC learns on expert states",
         "Behavior cloning trains only on the states of the expert's demonstrations, labeled with the expert's actions."),
        ("T4", "DAgger labels learner states",
         "DAgger labels each state that the learner visits with the expert's action and trains on all labels so far."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "A BC slip costs the rest", ["T3"]),
        ("B", "BC cost below eps T squared", ["S", "T1", "T2"]),
        ("D", "DAgger learns the way back", ["T4"]),
        ("U", "DAgger cost below u eps T", ["D", "T1"]),
        ("G", "Long episodes need the way back", ["B", "U"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A robot slips with chance 0.1 in each step, independently. What is the chance of no slip in 3 steps?",
         "0.729", ["0.7", "0.9", "0.271"],
         r"Independent chances multiply: $0.9 \cdot 0.9 \cdot 0.9 = 0.729$. The answer 0.7 subtracts $3 \cdot 0.1$. "
         "That is the union bound (T2): an upper bound on the chance of a slip. "
         "0.271 is the chance of at least one slip. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 2."),
        ("footing", "A robot is off the path after step 1 with chance 0.2 and after step 2 with chance 0.3. "
                    "How many steps off the path do you expect in these two steps?",
         "0.5", ["0.44", "0.06", "0.25"],
         "An expected count adds the chances, one for each step (T1): 0.2 + 0.3 = 0.5. This needs no independence. "
         "0.44 is the chance of at least one step off the path for independent steps, not a count. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        ("footing", "The expert's cost to go is V(s). Q(s, a) is the cost to go after a first action a, "
                    "with the expert acting afterwards. What is Q(s, a) - V(s) for the expert's own action a?",
         "0", ["1", "V(s)", "Q(s, a)"],
         "With the expert's own action, both sides describe the same run, so the gap is 0. "
         "The answer 1 charges every action one step, also the right one. "
         "V(s) and Q(s, a) give a cost to go, not the gap between two of them. "
         "If this was new, read [MDP and Bellman](../rl/01_mdp_bellman.py), section 1."),
        (1, "εT stays small and you double T. How does the BC cost change?",
         "It grows about four times",
         ["It grows about two times", "It stays about the same", "It grows about eight times"],
         r"While $\varepsilon T$ is small, the cost is close to the triangle area $\varepsilon T^2/2$. "
         r"Doubling $T$ multiplies $T^2$ by 4. "
         "The answer 'two times' forgets that one slip costs all the remaining steps."),
        (1, "ε = 0.05 and T = 300. The bound εT² is 4500 steps. What is the most that any learner can pay?",
         "300 steps", ["4500 steps", "2250 steps", "15 steps"],
         r"A step costs at most 1, so no episode costs more than $T = 300$. "
         r"Here $\varepsilon T = 15 > 1$, and the bound $\varepsilon T^2$ says nothing new. "
         "The answer 4500 reads the bound as a cost."),
        (2, "u = 5, ε = 0.01 and T = 50. What extra cost does the DAgger bound u ε T allow?",
         "2.5 steps", ["25 steps", "0.5 steps", "0.05 steps"],
         r"$u\,\varepsilon\,T = 5 \cdot 0.01 \cdot 50 = 2.5$ steps. "
         r"25 steps is the BC bound $\varepsilon T^2$ with the same numbers: it charges each slip the rest of the episode. "
         "0.5 forgets that one slip costs up to u steps."),
        (2, "A BC learner slips on 1 % of the expert's states. Theorem 2.2 needs an error rate ε. "
            "On which states?",
         "The states the learner visits", ["The states the expert visits", "All states, weighted evenly"],
         "Theorem 2.2 adds the learner's errors along its own states (second derivation). "
         "BC is good on the expert's states and poor on its own states. "
         "So its 1 % on the expert's states promises nothing for the bound."),
        (3, "In round 1 the BC learner drives. After a slip it never comes back. "
            "How many sides of the lane can one of its episodes label?",
         "At most one side", ["Both sides", "Exactly one side, always", "No side at all"],
         "After a slip, BC goes on straight and stays on that side. "
         "An episode without a slip labels no new position. "
         "'Exactly one side, always' forgets these episodes."),
        (3, "Round 0 (BC) on the lane slips on 5 % of the expert's states, with T = 50. "
            "On about what share of its own states does it err?",
         "About 65 %", ["About 5 %", "About 50 %", "About 95 %"],
         "Off the middle, BC never gets back, and each step there is an error. "
         "That gives about 65 % (the Observe text of section 3 prints it). "
         "'About 5 %' measures the error on the expert's states: the trap of section 2."),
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
def test_bc_closed_form_matches_the_first_slip_sum():
    # Brute force: a first slip at step t has probability eps (1 - eps)^(t - 1) and costs T - t + 1 steps.
    for eps, T in [(0.01, 100), (0.05, 30), (0.2, 7), (0.001, 300)]:
        brute = sum(eps * (1.0 - eps) ** (t - 1) * (T - t + 1) for t in range(1, T + 1))
        assert abs(expected_cost(eps, math.inf, T) - brute) < 1e-9 * max(1.0, brute)


@app.function
def test_path_closed_form_matches_matrix_powers():
    # Independent: powers of the 2 x 2 transition matrix of the path model (state 0 = on, 1 = off).
    for eps, u, T in [(0.01, 5.0, 100), (0.05, 1.0, 40), (0.03, math.inf, 60), (0.2, 2.5, 25)]:
        q = 0.0 if math.isinf(u) else 1.0 / u
        M = np.array([[1.0 - eps, eps], [q, 1.0 - q]])
        exact = np.array([np.linalg.matrix_power(M, t)[0, 1] for t in range(T + 1)])
        assert np.allclose(path_probabilities(eps, u, T), exact, rtol=0.0, atol=1e-12)
        assert abs(expected_cost(eps, u, T) - exact[1:].sum()) < 1e-9


@app.function
def test_monte_carlo_matches_the_closed_form():
    # 20,000 seeded episodes per case, tolerance 5 standard errors. A correct sampler fails with a
    # probability below 1e-6 per case (normal tail beyond 5 sigma).
    for eps, u, T, seed in [(0.01, math.inf, 100, 11), (0.01, 5.0, 100, 12), (0.04, 2.0, 50, 13)]:
        off = sample_episodes(eps, u, T, 20_000, seed)
        steps = off.sum(axis=1)
        standard_error = steps.std() / math.sqrt(len(steps))
        assert abs(steps.mean() - expected_cost(eps, u, T)) < 5.0 * standard_error
        assert sum(r["x2"] - r["x1"] for r in off_path_runs(off[:300])) == off[:300].sum()


@app.function
def test_bounds_hold_on_a_grid():
    # Brute force over a grid of slip rates, horizons and detour lengths.
    for eps in (0.001, 0.01, 0.05, 0.2):
        for T in (1, 5, 30, 100, 300):
            bc = expected_cost(eps, math.inf, T)
            assert abs(bc_triangle(eps, T) - first_slip_bound(eps, T).sum()) < 1e-9
            assert bc <= bc_triangle(eps, T) + 1e-12 <= bc_bound(eps, T) + 1e-12
            assert bc <= T + 1e-12
            assert np.all(path_probabilities(eps, math.inf, T) <= first_slip_bound(eps, T) + 1e-15)
            for u in (1.0, 2.5, 5.0, 20.0):
                dagger = expected_cost(eps, u, T)
                assert dagger <= dagger_bound(eps, u, T) + 1e-12
                assert dagger <= bc + 1e-12
                # Every p_t stays at or below max(p_inf, eps) <= u eps, also for rho < 0 (u = 1), where p_t swings.
                p = path_probabilities(eps, u, T)
                assert np.all(p <= max(stationary_off(eps, u), eps) + 1e-15)
                assert np.all(p <= u * eps + 1e-15)


@app.function
def test_doubling_factors_approach_four_and_two():
    # Textbook limits: a cost ~ T^2 grows 4 times when T doubles, a cost ~ T grows 2 times.
    assert abs(doubling_factor(1e-7, math.inf, 1000) - 4.0) < 0.01
    assert abs(doubling_factor(0.01, 5.0, 10_000) - 2.0) < 0.01
    ratio = expected_cost(1e-7, math.inf, 400) / expected_cost(1e-7, 2.0, 400)
    assert abs(ratio / ratio_estimate(2.0, 400) - 1.0) < 0.02
    # Large eps T: almost every episode slips early. The BC cost nears T - (1 - eps) / eps and grows like T.
    assert abs(expected_cost(0.05, math.inf, 300) - (300 - 0.95 / 0.05)) < 1e-5
    assert doubling_factor(0.05, math.inf, 300) < 2.1


@app.function
def test_ratio_estimate_holds_only_in_its_range():
    # Exact cost ratios BC / DAgger from the closed form, against the estimate T / (2u) that section 2 prints.
    # At the defaults and at the values of Do task 3 the estimate is within 5 %. At eps T = 15 it is far off.
    for eps, u, T in [(0.01, 5.0, 50), (0.001, 5.0, 100)]:
        exact = expected_cost(eps, math.inf, T) / expected_cost(eps, u, T)
        assert abs(ratio_estimate(u, T) / exact - 1.0) < 0.05
    exact = expected_cost(0.05, math.inf, 300) / expected_cost(0.05, 1.0, 300)
    assert ratio_estimate(1.0, 300) / exact > 5.0


@app.function
def test_stationary_share_is_the_eigenvector():
    # Independent: the left eigenvector of the 2 x 2 transition matrix for the eigenvalue 1.
    for eps, u in [(0.01, 5.0), (0.05, 1.5), (0.2, 10.0)]:
        M = np.array([[1.0 - eps, eps], [1.0 / u, 1.0 - 1.0 / u]])
        values, vectors = np.linalg.eig(M.T)
        v = np.real(vectors[:, np.argmin(np.abs(values - 1.0))])
        assert abs(v[1] / v.sum() - stationary_off(eps, u)) < 1e-12
        assert abs(path_probabilities(eps, u, 5000)[-1] - stationary_off(eps, u)) < 1e-12


@app.function
def test_lane_bc_equals_the_path_model():
    # The learner of compounding_error_lab.py with labels only at x = 0 is the path model with u = inf.
    # Its error on its own states adds up to its cost: each wrong action ends a step off the middle.
    W = 50
    known = np.zeros(2 * W + 1, dtype=bool)
    known[W] = True
    for eps, T in [(0.01, 160), (0.05, 50)]:
        bc = expected_cost(eps, math.inf, T)
        assert abs(lane_cost(known, 0, eps, T, W) - bc) < 1e-9
        assert abs(lane_own_error(known, 0, eps, T, W) * T - bc) < 1e-9
        assert abs(lane_own_error(np.ones(2 * W + 1, dtype=bool), 0, eps, T, W) - eps) < 1e-12


@app.function
def test_lane_recovery_cost_by_brute_force():
    # Brute force: take one action a, let the expert drive for the other steps, compare with the expert alone.
    T, W = 12, 6
    worst, middle = 0, set()
    for x0 in range(-W, W + 1):
        for k in range(1, T + 1):
            for a in (-1, 0, 1):
                costs = []
                for first in (a, -int(np.sign(x0))):
                    x, c = x0, 0
                    for step in range(k):
                        x = min(max(x + (first if step == 0 else -int(np.sign(x))), -W), W)
                        c += x != 0
                    costs.append(c)
                worst = max(worst, costs[0] - costs[1])
                if x0 == 0 and k == T and a != 0:
                    middle.add(costs[0] - costs[1])
    assert worst == 2 and lane_recovery_cost(T, W) == worst
    assert middle == {1} and lane_middle_slip_cost(T, W) == 1.0


@app.function
def test_performance_difference_lemma_on_the_lane():
    # The forward cost equals the sum of expert advantages along the learner's own states
    # (performance difference lemma), and it stays below u * (error on own states) * T.
    T, W, eps = 40, 50, 0.05
    xs = np.arange(2 * W + 1) - W
    V, Q = lane_expert_values(T, W)
    u = lane_recovery_cost(T, W)
    expert = -np.sign(xs).astype(int)
    assert V[T, W] == 0.0  # the expert never leaves the middle: J(expert) = 0
    for labeled in ([0], [-1, 0, 1], list(range(-W, W + 1))):
        known = np.isin(xs, labeled)
        policy = np.stack([np.where(known, np.where(expert == a, 1.0 - eps, eps / 2.0), float(a == 0))
                           for a in (-1, 0, 1)], axis=1)
        P = lane_transition(known, 0, eps, W)
        d = np.zeros(2 * W + 1)
        d[W] = 1.0
        gap = 0.0
        for t in range(T):
            gap += d @ (policy * (Q[T - t] - V[T - t][:, None])).sum(axis=1)
            d = d @ P
        cost = lane_cost(known, 0, eps, T, W)
        assert abs(cost - gap) < 1e-9
        assert cost <= u * lane_own_error(known, 0, eps, T, W) * T + 1e-9


@app.function
def test_lane_rollouts_match_the_exact_cost():
    # Monte Carlo of the rollouts against the exact chain: 20,000 episodes, 5 standard errors.
    # A correct sampler fails with a probability below 1e-6 per case.
    W, eps, T = 50, 0.05, 50
    xs = np.arange(2 * W + 1) - W
    for labeled in ([0], [-1, 0, 1], list(range(-W, W + 1))):
        known = np.isin(xs, labeled)
        _, cost = lane_rollouts(known, 0, eps, T, 20_000, np.random.default_rng(21))
        standard_error = cost.std() / math.sqrt(len(cost))
        assert abs(cost.mean() - lane_cost(known, 0, eps, T, W)) < 5.0 * standard_error


@app.function
def test_dagger_rounds_start_at_bc_and_improve():
    # Round 0 is BC (the closed form). The labeled positions only grow. Round 1 removes most of the cost.
    # The seed makes the run fixed. lane_rollouts records the state before each move, so only the first
    # T - 1 = 49 moves can label a side. Over random seeds, round 1 misses one side of the lane with probability
    # 2 * ((1 + 0.95^49) / 2)^10 - 0.95^490, about 0.4 %; then the cost check below fails.
    task = lane_task()
    history = dagger_rounds(task["eps"], task["T"], 6, 10, task["seed"], task["W"])
    assert abs(history[0]["cost"] - expected_cost(task["eps"], math.inf, task["T"])) < 1e-9
    assert history[0]["known"] == [0]
    for before, after in zip(history, history[1:]):
        assert set(before["known"]) <= set(after["known"])
    assert history[1]["cost"] < 0.2 * history[0]["cost"]
    assert all(h["default"] == 0 for h in history)  # the most common label is "keep straight"
    # Section 3, Do task 2: with this seed one episode per round (R = 1) finds exactly one side in round 1.
    single = dagger_rounds(task["eps"], task["T"], 2, 1, task["seed"], task["W"])
    assert single[1]["known"] in ([-1, 0], [0, 1])


@app.function
def test_spread_starts_label_the_way_back():
    # Spread 0 is plain BC, the closed form of section 1. Ten episodes with a spread s >= 1 label every position
    # from -s to s. The exact cost then equals that of a learner with exactly these labels (lane_cost).
    # A wider spread never costs more. One episode labels only one side. No randomness.
    task = lane_task()
    eps, T, W = task["eps"], task["T"], task["W"]
    xs = np.arange(2 * W + 1) - W
    assert abs(spread_demos(eps, T, 10, 0, W)["cost"] - expected_cost(eps, math.inf, T)) < 1e-9
    costs = []
    for s in (1, 2, 3, 5):
        out = spread_demos(eps, T, 10, s, W)
        assert out["known"] == list(range(-s, s + 1)) and out["default"] == 0
        assert abs(out["cost"] - lane_cost(np.abs(xs) <= s, 0, eps, T, W)) < 1e-12
        costs.append(out["cost"])
    assert all(b <= a + 1e-12 for a, b in zip(costs, costs[1:]))
    assert spread_demos(eps, T, 1, 2, W)["known"] == [-2, -1, 0]


@app.function
def test_quiz_answers():
    # Footing 1: no slip in 3 steps, the union bound 3 eps, at least one slip.
    assert abs(1.0 - path_probabilities(0.1, math.inf, 3)[-1] - 0.729) < 1e-12
    assert abs(1.0 - first_slip_bound(0.1, 3)[-1] - 0.7) < 1e-12
    assert abs(path_probabilities(0.1, math.inf, 3)[-1] - 0.271) < 1e-12
    # Footing 2: an expected count adds the chances, with or without independence. 400,000 seeded draws;
    # the count has a standard deviation below 1, so the standard error is below 0.0016.
    # A 0.01 tolerance (over 6 standard errors) fails a correct claim with p < 1e-8.
    rng = np.random.default_rng(5)
    u1, u2 = rng.random(400_000), rng.random(400_000)
    for second in (u1 < 0.3, u2 < 0.3):
        assert abs(float(np.mean((u1 < 0.2).astype(float) + second)) - 0.5) < 0.01
    assert abs(1.0 - 0.8 * 0.7 - 0.44) < 1e-12 and abs(0.2 * 0.3 - 0.06) < 1e-12
    # Footing 3: Q - V is 0 for the expert's own action, in every state and with any steps left.
    T, W = 20, 10
    V, Q = lane_expert_values(T, W)
    expert = -np.sign(np.arange(2 * W + 1) - W).astype(int)
    assert np.abs(Q[1:, np.arange(2 * W + 1), expert + 1] - V[1:]).max() == 0.0
    # Section 1: doubling T with a small eps T multiplies the cost by about 4.
    assert 3.8 < doubling_factor(0.001, math.inf, 50) < 4.0
    # Section 1: eps = 0.05, T = 300: the bound 4500, half of it 2250, eps T = 15, and the cost stays below T.
    assert bc_bound(0.05, 300) == 4500.0 and abs(bc_bound(0.05, 300) / 2 - 2250.0) < 1e-9
    assert abs(0.05 * 300 - 15.0) < 1e-9 and expected_cost(0.05, math.inf, 300) <= 300.0
    # Section 2: u eps T = 2.5, eps T^2 = 25, eps T = 0.5, u eps = 0.05.
    assert abs(dagger_bound(0.01, 5.0, 50) - 2.5) < 1e-12 and abs(bc_bound(0.01, 50) - 25.0) < 1e-12
    assert abs(0.01 * 50 - 0.5) < 1e-12 and abs(5.0 * 0.01 - 0.05) < 1e-12
    # Section 3: a BC episode never labels both sides; some label one side, some none. No false failure:
    # the first property holds for every seed, and with 2,000 episodes both kinds occur (P(no slip) = 0.95^49).
    known = np.zeros(2 * 50 + 1, dtype=bool)
    known[50] = True
    states, _ = lane_rollouts(known, 0, 0.05, 50, 2000, np.random.default_rng(5))
    left, right = (states < 0).any(axis=1), (states > 0).any(axis=1)
    assert not (left & right).any() and (left ^ right).any() and (~(left | right)).any()
    # Section 3: round 0 errs on about 65 % of its own states.
    assert abs(dagger_rounds(0.05, 50, 0, 10, 0)[0]["own_error"] - 0.65) < 0.01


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

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Imitation learning: compounding error of behavior cloning and DAgger

    A robot learns a task from an expert's demonstrations. Behavior cloning copies the expert's actions like a classifier.
    One slip takes the robot to a state that no demonstration shows, and the errors pile up.
    DAgger asks the expert for the right action in the states that the robot itself reaches.

    | Where this idea lives in the repository | File |
    |---|---|
    | Lesson on the ICML 2018 imitation learning tutorial | [`imitation_learning/tutorials/icml2018_il/README.md`](../../imitation_learning/tutorials/icml2018_il/README.md) |
    | BC against DAgger on a lane: the experiment | [`imitation_learning/tutorials/icml2018_il/compounding_error_lab.py`](../../imitation_learning/tutorials/icml2018_il/compounding_error_lab.py) |
    | Tests of the experiment | [`imitation_learning/tutorials/icml2018_il/test_compounding_error.py`](../../imitation_learning/tutorials/icml2018_il/test_compounding_error.py) |
    | Tutorial slides: S28 (BC bound), S32 (DAgger loop) | [`imitation_learning/tutorials/icml2018_il/icml2018_imitation_learning_tutorial.pdf`](../../imitation_learning/tutorials/icml2018_il/icml2018_imitation_learning_tutorial.pdf) |
    | DAgger variant with human takeover, simulated SO-101 arm. You take the controls, and the script records only your steps. | [`imitation_learning/scripts/dagger_eval.py`](../../imitation_learning/scripts/dagger_eval.py) |
    | Real2Worlds2Real lesson, Task 5: demonstrations from a task program in a simulated twin, shared out over more and more worlds | [`integrations/real2worlds2real/README.md`](../../integrations/real2worlds2real/README.md) |

    Each path in the table starts at the repository root.

    Notation: $\pi^*$ is the expert and $\hat\pi$ the learner. An episode has $T$ steps.
    $J(\pi)$ is the expected cost of one episode. Here it counts the steps off the expert's path.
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
    ## 1. Behavior cloning: one slip costs the rest of the episode

    A copied policy slips now and then. How much can a small slip rate cost over a long episode?
    Take the simplest task: follow the expert's path for $T$ steps.
    A step off the path costs one, a step on the path costs nothing. The expert never leaves the path.
    Behavior cloning (BC) trains only on the expert's states (T3). On the path, it slips with probability $\varepsilon$ per step.
    Off the path, it has no data and never finds the way back. So a slip at step $t$ costs all remaining steps.

    How large does the chance to be off the path get? After step $t$ it is $1-(1-\varepsilon)^t$.
    The union bound (T2) caps it at $t\,\varepsilon$, so it grows by about $\varepsilon$ per step.
    The expected cost adds these chances over the episode (T1). So it is at most $\varepsilon\,(1 + 2 + \dots + T) = \varepsilon T(T+1)/2$.
    That is about the area $\varepsilon T^2/2$ of a triangle with base $T$ and height $\varepsilon T$.
    The cost stays close to it while $\varepsilon T$ is small.
    Ross and Bagnell (2010, Theorem 2.1) prove $J(\hat\pi) \le J(\pi^*) + \varepsilon T^2$ for any task with step costs in $[0, 1]$.
    Slide S28 of the ICML 2018 tutorial states it as $O(T^2\varepsilon)$.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    bc_formula = mo.ui.anywidget(
        TangleLatex(
            latex=r"J(\hat\pi) \le J(\pi^*) + \note{e}{\tangle{eps}} \cdot \note{h}{\tangle{T}}^2",
            parameters={
                "eps": {"value": 0.01, "min_value": 0.001, "max_value": 0.05, "step": 0.001, "digits": 3, "color": UNCERTAINTY},
                "T": {"value": 50, "min_value": 10, "max_value": 300, "step": 5, "digits": 0, "color": MODEL},
            },
            notes={
                "e": "slip rate on the expert's states",
                "h": "horizon: steps in one episode",
            },
            theme="light",
        )
    )
    return (bc_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, bc_formula, mo):
    _v, _v0 = bc_formula.values, bc_formula.committed_values
    _eps, _T = _v["eps"], int(round(_v["T"]))
    _p = path_probabilities(_eps, math.inf, _T)
    _p0 = path_probabilities(_v0["eps"], math.inf, int(round(_v0["T"])))
    _line = first_slip_bound(_eps, _T)
    _off = sample_episodes(_eps, math.inf, _T, 30, seed=1)
    _top = 1.0 if _eps * _T > 0.9 else 1.1 * _eps * _T
    _raster = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, T], label: "step t" },
            y: { domain: episodes, label: "episodes", tickFormat: () => "", tickSize: 0 },
            marks: [
                Plot.barX(episodes, { x1: 0, x2: T, y: (d) => d, fill: "#eeeeee" }),
                Plot.barX(runs, { x1: "x1", x2: "x2", y: "episode", fill: "#b45b1b" }),
            ],
        })
        """,
        variables={"episodes": list(range(_off.shape[0])), "runs": off_path_runs(_off), "T": _T},
        width=400,
        height=280,
    )
    _step_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, T], label: "step t" },
            y: { domain: [0, top], grid: true, label: "P(off the path after step t)" },
            marks: [
                Plot.areaY(rows, { x: "t", y: "p", curve: "step-before", fill: "#b45b1b", fillOpacity: 0.18 }),
                Plot.line(before, { x: "t", y: "p", curve: "step-before", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "t", y: "bound", curve: "step-before", stroke: "#b45b1b", strokeDasharray: "7,4", clip: true }),
                Plot.line(rows, { x: "t", y: "p", curve: "step-before", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "rows": [{"t": t, "p": float(a), "bound": float(b)} for t, (a, b) in enumerate(zip(_p, _line))],
            "before": [{"t": t, "p": float(a)} for t, a in enumerate(_p0)],
            "T": _T,
            "top": _top,
        },
        width=440,
        height=280,
    )
    mo.vstack(
        [
            bc_formula,
            mo.hstack([_raster, _step_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: {_off.shape[0]} sampled episodes, one row each. Orange marks the steps off the path.
                Right: the chance to be off the path after step $t$. The shaded area is the expected cost,
                $J(\hat\pi) - J(\pi^*) = \sum_{{t=1}}^{{T}} \big(1-(1-\varepsilon)^t\big) = {expected_cost(_eps, math.inf, _T):.2f}$ steps.
                The dashed orange staircase $t\,\varepsilon$ lies on or above the curve.
                The area under it, ${{\varepsilon T(T+1)/2 = {bc_triangle(_eps, _T):.2f}}}$, stays below the bound ${{\varepsilon T^2 = {bc_bound(_eps, _T):.2f}}}$.
                The sampled episodes average {_off.sum(axis=1).mean():.2f} steps off the path.
                While you drag, the dashed gray curve keeps the chance from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(bc_formula, mo):
    _eps, _T = bc_formula.values["eps"], int(round(bc_formula.values["T"]))
    _cost, _bound = expected_cost(_eps, math.inf, _T), bc_bound(_eps, _T)
    if abs(_bound - _T) < 1e-9 * _T:
        _versus = "equals"
    else:
        _versus = "exceeds" if _bound > _T else "stays below"
    mo.md(rf"""
    **Analogy.** A learner driver watched an instructor drive only in the middle of the lane.
    The instructor never drove near the edge, so the learner never saw how to steer back.
    After one drift, the car goes on straight, off the lane, until the trip ends.

    **Do.** Predict first, then drag to check:

    1. Halve $\varepsilon$. Does the cost halve, or does it fall to a quarter?
    2. Double $T$. Does the cost double, or does it grow four times?
    3. Drag $T$ up until $\varepsilon T > 1$. Which is smaller now: $\varepsilon T^2$ or $T$?

    **Observe.** At least one slip happens in {path_probabilities(_eps, math.inf, _T)[-1] * 100:.0f} % of the episodes.
    The exact cost {_cost:.2f} is {_cost / _bound * 100:.0f} % of the bound $\varepsilon T^2$.
    Doubling $T$ multiplies the cost by {doubling_factor(_eps, math.inf, _T):.2f}. A cost that grows like $T^2$ grows 4 times.
    But the chance to be off the path cannot pass 1. So the factor drops toward 2 as $\varepsilon T$ grows.
    Once most episodes slip early, the cost nears $T - (1-\varepsilon)/\varepsilon$ and grows like $T$.
    Here $\varepsilon T = {_eps * _T:.2f}$, and $\varepsilon T^2 = {_bound:.1f}$ {_versus} $T = {_T}$.
    No learner pays more than $T$ steps, so the bound says nothing new once $\varepsilon T > 1$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bc = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_bc])
    return (check_bc,)


@app.cell(hide_code=True)
def _(check_bc, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_bc.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. DAgger: learn the way back, pay each slip once

    Section 1 found the cause of the $T^2$: BC never sees the way back. So the learner needs labels off the path.
    Which states need them? The states that the learner itself reaches. DAgger collects exactly these (T4).
    DAgger lets the learner drive. The expert labels each state that the learner reaches with the right action.
    The learner trains on all these labels. Now its data hold states off the path, so it learns the way back.
    In this section the learner gets back to the path with probability $1/u$ per step.
    A slip now costs a detour of $u$ steps on average, not the rest of the episode.
    The expected number of slips is at most $\varepsilon T$ (T1). Each slip costs at most $u$ steps on average.
    So $J(\hat\pi) - J(\pi^*) \le u\,\varepsilon\,T$.

    Ross, Gordon and Bagnell (2011, Theorem 2.2) prove this bound for any learner. The bound holds in any task with step costs in $[0, 1]$.
    Two details matter. First, $\varepsilon$ is the error on the states that the learner itself visits.
    Second, $u$ bounds the extra cost of one wrong action when the expert acts afterwards.
    In the path model even the expert needs $u$ steps on average to get back.
    So the mean detour $u$ also bounds the extra cost of one slip, as the theorem asks.

    Their Theorem 3.2 applies this bound to the DAgger loop of section 3.
    After $N = \tilde O(uT)$ rounds, one of the learners $\hat\pi_1, \dots, \hat\pi_N$ has $J(\hat\pi) \le J(\pi^*) + u\,T\,\varepsilon_N + O(1)$.
    Here $\varepsilon_N$ is the training loss of the best policy in hindsight, on the states of all rounds.
    The theorem needs this loss to be at least the error.

    The plots give BC and DAgger the same chance $\varepsilon$ to slip in each step on the path.
    Off the path, every action of BC is wrong, because BC never gets back.
    So the error of BC on its own states is far above $\varepsilon$.
    DAgger gets back as the expert does, so its only errors are the slips on the path.
    Its error on its own states stays at or below $\varepsilon$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    dagger_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"J(\hat\pi_{\text{DAgger}}) \le J(\pi^*) + \note{uu}{\tangle{u}} \cdot \note{e}{\tangle{eps}}"
                r" \cdot \note{h}{\tangle{T}}"
            ),
            parameters={
                "u": {"value": 5.0, "min_value": 1.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": MODEL},
                "eps": {"value": 0.01, "min_value": 0.001, "max_value": 0.05, "step": 0.001, "digits": 3, "color": UNCERTAINTY},
                "T": {"value": 50, "min_value": 10, "max_value": 300, "step": 5, "digits": 0, "color": MODEL},
            },
            notes={
                "uu": "extra cost of one slip, in steps",
                "e": "slip rate on the learner's own states",
                "h": "horizon: steps in one episode",
            },
            theme="light",
        )
    )
    return (dagger_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, dagger_formula, mo):
    _v, _v0 = dagger_formula.values, dagger_formula.committed_values
    _u, _eps, _T = _v["u"], _v["eps"], int(round(_v["T"]))
    _ts = np.arange(_T + 1)
    _bc = np.cumsum(path_probabilities(_eps, math.inf, _T))
    _dg = np.cumsum(path_probabilities(_eps, _u, _T))
    _dg0 = np.cumsum(path_probabilities(_v0["eps"], _v0["u"], int(round(_v0["T"]))))
    _bc_line, _dg_line = bc_bound(_eps, _ts), dagger_bound(_eps, _u, _ts)
    _off = sample_episodes(_eps, _u, _T, 30, seed=1)
    _raster = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, T], label: "step t" },
            y: { domain: episodes, label: "episodes", tickFormat: () => "", tickSize: 0 },
            marks: [
                Plot.barX(episodes, { x1: 0, x2: T, y: (d) => d, fill: "#eeeeee" }),
                Plot.barX(runs, { x1: "x1", x2: "x2", y: "episode", fill: "#b45b1b" }),
            ],
        })
        """,
        variables={"episodes": list(range(_off.shape[0])), "runs": off_path_runs(_off), "T": _T},
        width=400,
        height=280,
    )
    _rows = [{"t": int(t), "cost": float(c), "learner": "behavior cloning"} for t, c in zip(_ts, _bc)]
    _rows += [{"t": int(t), "cost": float(c), "learner": "DAgger"} for t, c in zip(_ts, _dg)]
    _cost_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, T], label: "step t" },
            y: { domain: [0, top], grid: true, label: "expected cost up to step t" },
            color: { legend: true, domain: ["behavior cloning", "DAgger"], range: ["#444444", "#b45b1b"] },
            marks: [
                Plot.line(bounds, { x: "t", y: "bc", stroke: "#444444", strokeDasharray: "7,4", clip: true }),
                Plot.line(bounds, { x: "t", y: "dagger", stroke: "#b45b1b", strokeDasharray: "7,4", clip: true }),
                Plot.line(before, { x: "t", y: "cost", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "t", y: "cost", stroke: "learner", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "rows": _rows,
            "bounds": [{"t": int(t), "bc": float(a), "dagger": float(b)} for t, a, b in zip(_ts, _bc_line, _dg_line)],
            "before": [{"t": t, "cost": float(c)} for t, c in enumerate(_dg0)],
            "T": _T,
            "top": 1.15 * max(float(_bc[-1]), dagger_bound(_eps, _u, _T)),
        },
        width=440,
        height=280,
    )
    mo.vstack(
        [
            dagger_formula,
            mo.hstack([_raster, _cost_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: {_off.shape[0]} sampled DAgger episodes. Orange marks the steps off the path: short detours.
                They use the seed of section 1. With equal $\varepsilon$ and $T$, the first slips fall on the same steps.
                Right: the expected cost up to step $t$ for BC (dark gray) and DAgger (orange).
                The dashed lines are the bounds $\varepsilon t^2$ (dark gray) and $u\,\varepsilon\,t$ (orange).
                DAgger pays {expected_cost(_eps, _u, _T):.2f} steps, below $u\,\varepsilon\,T = {dagger_bound(_eps, _u, _T):.2f}$.
                BC pays {expected_cost(_eps, math.inf, _T):.2f} steps.
                While you drag, a light gray dashed curve keeps the DAgger cost from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(dagger_formula, mo):
    _u, _eps, _T = dagger_formula.values["u"], dagger_formula.values["eps"], int(round(dagger_formula.values["T"]))
    _bc, _dg = expected_cost(_eps, math.inf, _T), expected_cost(_eps, _u, _T)
    mo.md(rf"""
    **Analogy.** Two hikers lose the trail. The first hiker only ever walked the marked trail.
    Off it, this hiker has no idea where to go and stays lost until night.
    The second hiker learned the way back. Each wrong turn costs this hiker only a short detour.

    **Do.** Predict first, then drag to check:

    1. Double $T$ while $\varepsilon T$ is small. Which cost grows about four times, and which about two times?
    2. Drag $u$ up to 20. Does DAgger still pay less than BC?
    3. Set $u$ to 5 and $\varepsilon$ to 0.001. Use $T/(2u)$ to guess a $T$ where BC pays ten times as much as DAgger.

    **Observe.** Doubling $T$ multiplies the BC cost by {doubling_factor(_eps, math.inf, _T):.2f} and the DAgger cost by {doubling_factor(_eps, _u, _T):.2f}.
    BC pays {_bc / _dg:.1f} times as much as DAgger. The estimate $T/(2u)$ gives {ratio_estimate(_u, _T):.1f}.
    The estimate needs a small $\varepsilon T$ and a $T$ much larger than $u$.
    Here $\varepsilon T = {_eps * _T:.2f}$ and $T/u = {_T / _u:.1f}$.
    In the long run, DAgger is off the path in a share $u\varepsilon/(1+u\varepsilon) = {stationary_off(_eps, _u):.3f}$ of the steps.
    The chance to be off the path stays at or below $u\varepsilon = {_u * _eps:.3f}$ at every step.
    So the cost stays below $u\,\varepsilon\,T$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_dagger = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_dagger])
    return (check_dagger,)


@app.cell(hide_code=True)
def _(check_dagger, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_dagger.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _task = lane_task()
    mo.md(rf"""
    ## 3. The DAgger loop: ask the expert where the learner goes

    Section 2 assumed expert labels in every state. Where do they come from? No one knows in advance which states the learner reaches.
    So DAgger collects the labels in rounds, each round from the latest learner (slide S32, T4).
    Round 0 is BC on $R$ expert episodes. In round $m$, the learner $\hat\pi_{{m-1}}$ drives $R$ episodes.
    The expert labels every visited state. The learner then trains on all labels so far.

    This section runs the lane of `compounding_error_lab.py` with the exact cost of each learner.
    The positions go from $-{_task["W"]}$ to ${_task["W"]}$, and the car starts in the middle. The expert steers back to the middle.
    The learner is a lookup table. In a state with a label, it slips with probability $\varepsilon = {_task["eps"]}$.
    In a state without a label, it takes its most common label: keep straight. Episodes have $T = {_task["T"]}$ steps.

    Labels off the path can also come before any training. Start the expert's episodes at varied places, or in varied copies of the world.
    The demonstrations then show the way back from those places.
    With a fixed number of episodes, the spread decides which states get labels.
    It helps only where it covers the states that the learner will reach. DAgger needs no such guess.
    Both methods need an expert that can act in any state. A program that plans in a simulated copy of the world is such an expert.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    loop_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\mathcal{D}_m &= \pi^* \text{ labels on } \note{rr}{\tangle{R}} \text{ episodes of } \hat\pi_{m-1} \\"
                r"\hat\pi_m &= \text{fit}\big(\mathcal{D}_0 \cup \dots \cup \mathcal{D}_m\big), \quad m = 1, \dots, \note{nn}{\tangle{N}}"
                r"\end{aligned}"
            ),
            parameters={
                "R": {"value": 10, "min_value": 1, "max_value": 30, "step": 1, "digits": 0, "color": DATA},
                "N": {"value": 3, "min_value": 0, "max_value": 12, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "rr": "episodes the learner drives per round",
                "nn": "number of DAgger rounds",
            },
            theme="light",
        )
    )
    return (loop_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, loop_formula, mo):
    _task = lane_task()
    _eps, _T, _W, _seed = _task["eps"], _task["T"], _task["W"], _task["seed"]
    _R, _N = int(round(loop_formula.values["R"])), int(round(loop_formula.values["N"]))
    _R0, _N0 = int(round(loop_formula.committed_values["R"])), int(round(loop_formula.committed_values["N"]))
    loop_history = dagger_rounds(_eps, _T, _N, _R, _seed, _W)
    _hist = loop_history
    _hist0 = _hist if (_R0, _N0) == (_R, _N) else dagger_rounds(_eps, _T, _N0, _R0, _seed, _W)
    _u = lane_recovery_cost(_T, _W)
    _mid = lane_middle_slip_cost(_T, _W)
    _full = lane_cost(np.ones(2 * _W + 1, dtype=bool), 0, _eps, _T, _W)
    # Theorem 2.2 for the learner of each round: u times its error on its own states times T.
    _rows = [{"round": h["round"], "cost": h["cost"], "bound": dagger_bound(h["own_error"], _u, _T)} for h in _hist]
    _costs = [h["cost"] for h in _hist] + [h["cost"] for h in _hist0 if h["round"] <= _N]
    _rounds = list(range(_N + 1))
    _round_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "point", domain: rounds, label: "round m", inset: 20 },
            y: { type: "log", domain: [lo, hi], grid: true, label: "expected cost (log scale)" },
            marks: [
                Plot.ruleY([full], { stroke: "#222222", strokeDasharray: "2,3" }),
                Plot.text([full], { y: (d) => d, frameAnchor: "right", dy: 9, text: () => "labels in every state", fill: "#222222" }),
                Plot.line(before, { x: "round", y: "cost", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "round", y: "bound", stroke: "#b45b1b", strokeDasharray: "7,4" }),
                Plot.dot(rows, { x: "round", y: "bound", stroke: "#b45b1b", fill: "#ffffff", r: 4 }),
                Plot.line(rows, { x: "round", y: "cost", stroke: "#b45b1b", strokeWidth: 1.5 }),
                Plot.dot(rows.filter((d) => d.round > 0), { x: "round", y: "cost", fill: "#b45b1b", r: 4 }),
                Plot.dot(rows.filter((d) => d.round === 0), { x: "round", y: "cost", fill: "#444444", r: 5 }),
            ],
        })
        """,
        variables={
            "rows": _rows,
            "before": [{"round": h["round"], "cost": h["cost"]} for h in _hist0 if h["round"] <= _N],
            "rounds": _rounds,
            "full": _full,
            "lo": 0.8 * min(_costs + [_full]),
            "hi": 1.25 * max(_costs + [r["bound"] for r in _rows]),
        },
        width=400,
        height=280,
    )
    _positions = list(range(-6, 7))
    _cells = [{"x": x, "round": h["round"], "known": x in h["known"]} for h in _hist for x in _positions]
    _cover_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "band", domain: positions, label: "lane position x" },
            y: { type: "band", domain: rounds, label: "round m" },
            marks: [
                Plot.cell(cells, { x: "x", y: "round", fill: "#eeeeee", inset: 1 }),
                Plot.cell(cells.filter((d) => d.known), { x: "x", y: "round", fill: "#147a68", inset: 1 }),
            ],
        })
        """,
        variables={"cells": _cells, "positions": _positions, "rounds": _rounds},
        width=440,
        height=280,
    )
    mo.vstack(
        [
            loop_formula,
            mo.hstack([_round_plot, _cover_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the exact expected cost of the learner of each round, on a log scale.
                Dark gray: round 0, which is BC. Orange: the DAgger rounds.
                Hollow circles: the bound $u\,\varepsilon_m\,T$ of Theorem 2.2 for the learner of round $m$.
                Here $\varepsilon_m$ is the error of that learner on its own states, and $u = {_u:.0f}$ for this lane.
                This $u$ is the largest extra cost of one wrong move. A slip in the middle costs only {_mid:.0f} extra step.
                Early learners err often on their own states, so their bounds are high.
                Once $\varepsilon_m$ reaches $\varepsilon = {_eps}$, the bound is $u\,\varepsilon\,T = {dagger_bound(_eps, _u, _T):.2f}$.
                Dotted: {_full:.2f}, the cost with labels in every state.
                While you drag, the dashed gray line keeps the costs from before the drag.
                Right: teal cells are the positions with expert labels after each round.
                """
            ),
        ],
        gap=0.6,
    )
    return (loop_history,)


@app.cell(hide_code=True)
def _(loop_formula, loop_history, mo):
    _task = lane_task()
    _first, _last = loop_history[0], loop_history[-1]
    _R = int(round(loop_formula.values["R"]))
    _spread = spread_demos(_task["eps"], _task["T"], _R, _task["spread"], _task["W"])
    _N = _last["round"]
    if _N >= 1:
        _round1 = f"After round 1, the labels cover positions ${min(loop_history[1]['known'])}$ to ${max(loop_history[1]['known'])}$."
    else:
        _round1 = "Drag the number of rounds $N$ to 1 to see the labels of round 1."
    mo.md(rf"""
    **Analogy.** A driving instructor sits next to a learner driver. The learner drives.
    Wherever the car ends up, the instructor names the right move. After each lesson, the learner studies all notes so far.

    **Do.** Predict first, then drag to check:

    1. Drag the number of rounds $N$ from 0 to 1. How far does the cost fall after one round?
    2. Set $R$ to 1. Does one round still find both sides of the lane?
    3. Which positions get labels first? Predict, then check the teal cells.
    4. Set $R$ to 1. The one spread episode starts at $-{_task["spread"]}$. Which side of the lane stays without labels?

    **Observe.** Round 0 errs on {_first["own_error"] * 100:.0f} % of its own states and pays {_first["cost"]:.2f} steps.
    After round {_N}, the learner errs on {_last["own_error"] * 100:.1f} % of its own states and pays {_last["cost"]:.2f} steps.
    Its labels cover positions ${min(_last["known"])}$ to ${max(_last["known"])}$. The expert labeled {_last["labels"]} states in total.
    DAgger pushes the error on the learner's own states toward $\varepsilon = {_task["eps"]}$.
    Theorem 2.2 measures its $\varepsilon$ on such states, so the bound of each round falls toward $u\,\varepsilon\,T$.
    In round 1 the BC learner drives. After a slip it never comes back.
    So each episode of round 1 finds at most one side. An episode without a slip finds no new position.
    {_round1}

    Now spread the same {_R} expert episodes evenly from $-{_task["spread"]}$ to ${_task["spread"]}$, with no DAgger round.
    Their labels cover positions ${min(_spread["known"])}$ to ${max(_spread["known"])}$, and BC then pays {_spread["cost"]:.2f} steps.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_loop = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_loop])
    return (check_loop,)


@app.cell(hide_code=True)
def _(check_loop, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_loop.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the behavior cloning bound": mo.md(r"""
            Why compare the two runs step by step? Until the first slip they agree, so only the steps after it cost extra.
            Let the expert act without mistakes. Let $\varepsilon_t$ be the learner's slip rate at the expert's state of step $t$.
            Run the learner and the expert from the same start. Until the first slip, both visit the same states.
            Let $F$ be the step of the first slip. A first slip at step $i$ needs a slip at the expert's state, so $P(F = i) \le \varepsilon_i$.
            At step $t$ the two step costs differ only if $F \le t$, and then by at most 1.
            Why add chances? The expected gap is the sum of these chances (T1), and the union bound (T2) caps each one:

            $$J(\hat\pi) - J(\pi^*) \le \sum_{t=1}^{T} P(F \le t) \le \sum_{t=1}^{T} \sum_{i=1}^{t} \varepsilon_i \le T \sum_{i=1}^{T} \varepsilon_i = \varepsilon T^2.$$

            Here $\varepsilon = \frac{1}{T}\sum_i \varepsilon_i$ is the slip rate on the expert's states.
            In the path model every $\varepsilon_t = \varepsilon$, so the double sum is $\varepsilon T(T+1)/2$.
            That is the area under the staircase $t\,\varepsilon$ of section 1.
            The exact cost uses $P(F \le t) = 1-(1-\varepsilon)^t$.
            The tests `test_bc_closed_form_matches_the_first_slip_sum` and `test_bounds_hold_on_a_grid` check these steps.
            The BC learner of `compounding_error_lab.py` has exactly this cost: `test_lane_bc_equals_the_path_model`.
            """),
            "Derivation: the bound u ε T (Theorem 2.2)": mo.md(r"""
            Ross, Gordon and Bagnell (2011) prove their Theorem 2.2 with the steps below.
            Why swap one step at a time? One swap changes a single action, and $u$ caps the price of one action.
            Let $V^*_k(s)$ be the expert's cost to go with $k$ steps left. Let $Q^*_k(s, a)$ be the same after a first action $a$.
            The theorem assumes $Q^*_{T-t+1}(s, a) - V^*_{T-t+1}(s) \le u$ for every action $a$, step $t$ and state $s$ that the learner reaches.
            Let run $t$ use the learner in steps 1 to $t$ and the expert afterwards. Run $T$ is the learner, and run 0 is the expert.
            Runs $t-1$ and $t$ reach the same states at step $t$ and differ only in the action there.
            Add the gaps of consecutive runs. This telescoping sum is the performance difference lemma (Kakade and Langford 2002) for a finite horizon:

            $$J(\hat\pi) - J(\pi^*) = \sum_{t=1}^{T} \mathbb{E}_{s \sim d_t^{\hat\pi}} \big[ Q^*_{T-t+1}(s, \hat\pi(s)) - V^*_{T-t+1}(s) \big].$$

            The bracket is zero when the learner takes the expert's action. Otherwise it is at most $u$.
            So each term is at most $u$ times the learner's error at step $t$, on its own states $d_t^{\hat\pi}$.
            The sum gives $J(\hat\pi) - J(\pi^*) \le u\,\varepsilon\,T$, with $\varepsilon$ averaged over the learner's own states.
            BC has a small error on the expert's states but a large error on its own states. DAgger trains on its own states.
            The test `test_performance_difference_lemma_on_the_lane` checks the identity and the bound on the lane of section 3.
            """),
            "Derivation: the closed form of the path model": mo.md(r"""
            Why a recursion? The chance to be off the path at step $t$ depends only on the chance at step $t - 1$.
            Let $q = 1/u$ be the chance per step to get back to the path. The chance $p_t$ to be off the path after step $t$ obeys

            $$p_t = \varepsilon\,(1 - p_{t-1}) + (1 - q)\,p_{t-1} = \varepsilon + \rho\,p_{t-1}, \qquad \rho = 1 - q - \varepsilon, \qquad p_0 = 0.$$

            The fixed point is $p_\infty = \varepsilon/(q+\varepsilon) = u\varepsilon/(1+u\varepsilon)$, below $u\varepsilon$.
            The gap to it shrinks by the factor $|\rho|$ per step, so $p_t = p_\infty(1-\rho^t)$.
            If $\rho < 0$, which happens only for $u$ close to 1, $p_t$ swings around $p_\infty$ but never passes $\varepsilon$.
            So every $p_t$ stays at or below $u\varepsilon$.
            A geometric sum gives $\sum_{t=1}^{T} p_t = p_\infty \big(T - \rho\,(1-\rho^T)/(1-\rho)\big)$.
            Behavior cloning has $q = 0$. Then $p_\infty = 1$ and $p_t = 1-(1-\varepsilon)^t$.
            The tests `test_path_closed_form_matches_matrix_powers`, `test_stationary_share_is_the_eigenvector` and `test_bounds_hold_on_a_grid` check these lines.
            """),
            "The DAgger algorithm, step by step (slide S32, Algorithm 3.1)": mo.md(r"""
            Why rounds? Each new learner reaches new states, and only the expert can label them (T4).

            1. Train $\hat\pi_0$ on the expert's demonstrations. This step is BC.
            2. Let $\hat\pi_{m-1}$ drive $R$ episodes. Record the visited states.
            3. Ask the expert for the right action in each recorded state.
            4. Add these labels to all earlier data.
            5. Train $\hat\pi_m$ on all data. Do steps 2 to 5 for $m = 1, \dots, N$.
            6. Keep the learner of the round that does best on validation episodes.

            Slide S32 shows steps 2 to 5 as a loop. Step 6 comes from Algorithm 3.1 of Ross, Gordon and Bagnell (2011).
            Algorithm 3.1 also lets the expert choose the action with probability $\beta_i$ in round $i$.
            Section 3 uses the parameter-free case $\beta_i = I(i = 1)$ of the paper: the expert drives only in round 0.
            Theorem 3.2 needs $N = \tilde O(uT)$ rounds, many episodes per round and a strongly convex training loss.
            It covers the best of the learners $\hat\pi_1, \dots, \hat\pi_N$.
            On average, it also covers a learner picked from them at random.
            It does not cover every learner, for example the last one.
            The lane of section 3 shows that one round can remove most of the cost.
            The test `test_dagger_rounds_start_at_bc_and_improve` checks this for the lane.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _eps, _T, _u = 0.002, 200, 3.0
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A BC policy of a robot arm slips on {_eps * 100:.1f} % of the expert's states. Episodes last {_T} steps.
            Explain to a friend why the arm spends so many steps off the path.
            What can DAgger with $u = {_u:.0f}$ promise, and on which states must its learner be good?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            At least one slip happens in {path_probabilities(_eps, math.inf, _T)[-1] * 100:.0f} % of the episodes.
            Each slip costs all remaining steps, because BC never saw the way back.
            The exact cost is {expected_cost(_eps, math.inf, _T):.1f} steps, below the bound $\varepsilon T^2 = {bc_bound(_eps, _T):.0f}$.
            DAgger learns the way back from its own states.
            Suppose its learner also slips on only {_eps * 100:.1f} % of the states that it visits itself.
            Then Theorem 2.2 gives at most $u\,\varepsilon\,T = {dagger_bound(_eps, _u, _T):.1f}$ extra steps.
            Theorem 3.2 adds a constant: after $\tilde O(uT)$ rounds, the best learner pays at most $u\,T\,\varepsilon_N + O(1)$.
            The {_eps * 100:.1f} % on the expert's states does not bound the error on the learner's own states.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and the first two derivations.
            Then read slides S28 (BC bound) and S32 (DAgger loop) of the tutorial PDF in the repository.
            Ross and Bagnell (2010) prove the BC bound in Theorem 2.1.
            Ross, Gordon and Bagnell (2011) prove $u\,\varepsilon\,T$ in Theorem 2.2 and analyze DAgger in Section 4.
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
