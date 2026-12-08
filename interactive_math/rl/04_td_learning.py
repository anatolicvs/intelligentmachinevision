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
def td_update(v, alpha, r, gamma, v_next):
    """One TD(0) step (Sutton and Barto 2018, eq. 6.2). Returns (new V(s), TD target, TD error delta)."""
    target = r + gamma * v_next
    delta = target - v
    return v + alpha * delta, target, delta


@app.function
def mc_update(v, alpha, g):
    """One constant-alpha Monte Carlo step (Sutton and Barto 2018, eq. 6.1): move V(s) towards the return g."""
    return v + alpha * (g - v)


@app.function
def repeated_updates(v0, alpha, target, m):
    """V_0, V_1, ..., V_m: the same step towards a fixed target, repeated m times by the loop."""
    values = [float(v0)]
    for _ in range(m):
        values.append(values[-1] + alpha * (target - values[-1]))
    return np.array(values)


@app.function
def gap_after(alpha, m):
    """Share of the first gap V_0 - target that is left after m steps towards a fixed target: (1 - alpha)^m."""
    return (1.0 - alpha) ** m


@app.function
def corridor_matrix(n_states=5):
    """One step of the walk among the cells A, B, ...: left or right with probability 1/2 each.

    A step out of the corridor ends the episode, so the first and the last row sum to 1/2.
    """
    q = np.zeros((n_states, n_states))
    for i in range(n_states - 1):
        q[i, i + 1] = 0.5
        q[i + 1, i] = 0.5
    return q


@app.function
def corridor_values(gamma, n_states=5):
    """True values v_pi(A), v_pi(B), ...: the solution of the Bellman equation v = R + gamma Q v.

    Only the last cell can step into the dock: its expected reward is 1/2. Sutton and Barto (2018), Example 6.2.
    """
    reward = np.zeros(n_states)
    reward[-1] = 0.5
    return np.linalg.solve(np.eye(n_states) - gamma * corridor_matrix(n_states), reward)


@app.function
def corridor_walks(n_runs, n_episodes, seed, n_states=5, start=None):
    """Seeded random walks: runs[run][episode] is the list of visited cells.

    Cells 1 ... n_states are A, B, ...; cell 0 is the stairwell and cell n_states + 1 is the dock.
    The walk starts in the middle cell, or in `start`.
    """
    rng = np.random.default_rng(seed)
    first = (n_states + 1) // 2 if start is None else start
    runs = []
    for _ in range(n_runs):
        episodes = []
        for _ in range(n_episodes):
            cell, path = first, [first]
            while 0 < cell <= n_states:
                cell += 1 if rng.random() < 0.5 else -1
                path.append(cell)
            episodes.append(path)
        runs.append(episodes)
    return runs


@app.function
def step_rewards(path, n_states=5):
    """r_0, r_1, ...: the reward of each step of a walk. Only the step into the dock pays 1."""
    return [1.0 if cell == n_states + 1 else 0.0 for cell in path[1:]]


@app.function
def episode_returns(rewards, gamma):
    """G_t = r_t + gamma r_{t+1} + gamma^2 r_{t+2} + ... for every step t of one episode, computed backwards."""
    g, out = 0.0, []
    for r in reversed(rewards):
        g = r + gamma * g
        out.append(g)
    return out[::-1]


@app.function
def td_errors(rewards, states, v, gamma):
    """delta_t = r_t + gamma V(s_{t+1}) - V(s_t) for every step of one episode (Sutton and Barto 2018, eq. 6.5)."""
    return [td_update(v[s], 1.0, r, gamma, v[s_next])[2] for s, s_next, r in zip(states[:-1], states[1:], rewards)]


@app.function
def td0_estimates(episodes, alpha, v0, gamma=1.0, n_states=5):
    """TD(0) along the episodes: one td_update after every step. Row e holds V(A), V(B), ... after e episodes."""
    v = [0.0] + [float(v0)] * n_states + [0.0]  # the two end cells keep V = 0
    rows = [v[1:-1]]
    for path in episodes:
        for s, s_next, r in zip(path[:-1], path[1:], step_rewards(path, n_states)):
            v[s] = td_update(v[s], alpha, r, gamma, v[s_next])[0]
        rows.append(v[1:-1])
    return np.array(rows)


@app.function
def mc_estimates(episodes, alpha, v0, gamma=1.0, n_states=5):
    """Constant-alpha Monte Carlo: after each episode, one mc_update for every visit, towards its return G_t."""
    v = [0.0] + [float(v0)] * n_states + [0.0]
    rows = [v[1:-1]]
    for path in episodes:
        for s, g in zip(path[:-1], episode_returns(step_rewards(path, n_states), gamma)):
            v[s] = mc_update(v[s], alpha, g)
        rows.append(v[1:-1])
    return np.array(rows)


@app.function
def rms_error(estimates, truth):
    """sqrt(mean over the cells of (V(s) - v_pi(s))^2), one value for each row of estimates."""
    return np.sqrt(np.mean((np.asarray(estimates) - truth) ** 2, axis=1))


@app.function
def learning_curves(walks, alpha_td, alpha_mc, v0, gamma=1.0, n_states=5):
    """TD(0) and constant-alpha MC learn from the same walks.

    Returns the RMS error after each episode, averaged over the runs, and the estimates after the last
    episode of the first run.
    """
    truth = corridor_values(gamma, n_states)
    td = [td0_estimates(w, alpha_td, v0, gamma, n_states) for w in walks]
    mc = [mc_estimates(w, alpha_mc, v0, gamma, n_states) for w in walks]
    return {
        "td": np.mean([rms_error(e, truth) for e in td], axis=0),
        "mc": np.mean([rms_error(e, truth) for e in mc], axis=0),
        "td_run": td[0][-1],
        "mc_run": mc[0][-1],
        "truth": truth,
    }


@app.function
def mc_error_scan(walks, alphas, v0, n_states=5):
    """RMS error of constant-alpha Monte Carlo after each episode, for many step sizes at once, with gamma = 1.

    With gamma = 1 every visit of one episode has the same return G: 1 at the dock, 0 in the stairwell.
    So k visits of a cell in one episode give V <- G + (1 - alpha)^k (V - G), in any order.
    Returns an array [step size, episode], averaged over the runs, like learning_curves(...)["mc"].
    """
    counts = np.array([[np.bincount(np.asarray(p[:-1]) - 1, minlength=n_states) for p in run] for run in walks])
    returns = np.array([[1.0 if p[-1] == n_states + 1 else 0.0 for p in run] for run in walks])
    keep = 1.0 - np.asarray(alphas, dtype=float)[None, :, None]
    truth = corridor_values(1.0, n_states)
    v = np.full((len(walks), keep.shape[1], n_states), float(v0))
    errors = [np.sqrt(np.mean((v - truth) ** 2, axis=2))]
    for e in range(counts.shape[1]):
        g = returns[:, e, None, None]
        v = g + keep ** counts[:, e, None, :] * (v - g)
        errors.append(np.sqrt(np.mean((v - truth) ** 2, axis=2)))
    return np.mean(errors, axis=1).T


@app.function
def n_step_return(rewards, states, v, gamma, n, t=0):
    """G_t^(n) = sum_{k<n} gamma^k r_{t+k} + gamma^n V(s_{t+n}) (Sutton and Barto 2018, eq. 7.1).

    rewards[k] is r_k, the reward of the step from states[k] to states[k + 1]; v[s] is the guess for state s.
    If the episode ends before step t + n, the sum stops at the end and the guess term drops out.
    """
    end = len(rewards)
    g = sum(gamma**k * rewards[t + k] for k in range(min(n, end - t)))
    if t + n < end:
        g += gamma**n * v[states[t + n]]
    return g


@app.function
def alive_probability(start, n, n_states=5):
    """P(the walk from cell `start` still runs after n steps): the row sum of Q^n."""
    return float(np.linalg.matrix_power(corridor_matrix(n_states), n)[start - 1].sum())


@app.function
def n_step_law(start, n, gamma, guess, n_states=5):
    """Exact law of the n-step target G_t^(n) from cell `start` (1 = A, 2 = B, ...), by path enumeration.

    guess[i] is V of cell i + 1. The walk docks at step tau (target gamma^(tau - 1)), falls into the stairwell
    (target 0), or still runs after n steps in cell j (target gamma^n V(j)). Returns (values, probabilities).
    """
    alive = np.zeros(n_states + 2)
    alive[start] = 1.0
    outcome = {}
    for tau in range(1, n + 1):
        moved = np.zeros(n_states + 2)
        moved[:-2] += 0.5 * alive[1:-1]
        moved[2:] += 0.5 * alive[1:-1]
        for value, p in ((gamma ** (tau - 1), moved[-1]), (0.0, moved[0])):
            if p > 0.0:
                key = round(value, 12)
                outcome[key] = outcome.get(key, 0.0) + p
        moved[0] = moved[-1] = 0.0
        alive = moved
    for cell in range(1, n_states + 1):
        if alive[cell] > 0.0:
            key = round(gamma**n * guess[cell - 1], 12)
            outcome[key] = outcome.get(key, 0.0) + alive[cell]
    values = np.array(sorted(outcome))
    return values, np.array([outcome[x] for x in values])


@app.function
def n_step_moments(start, n, gamma, eps, n_states=5):
    """Bias, variance and mean squared error of G_t^(n) as an estimate of v_pi(start), when V = v_pi + eps.

    Also returns the error reduction bound gamma^n |eps| (Sutton and Barto 2018, eq. 7.3).
    """
    truth = corridor_values(gamma, n_states)
    values, probs = n_step_law(start, n, gamma, truth + eps, n_states)
    mean = float(probs @ values)
    var = float(probs @ (values - mean) ** 2)
    bias = mean - float(truth[start - 1])
    return {"truth": float(truth[start - 1]), "mean": mean, "bias": bias, "var": var,
            "mse": bias * bias + var, "bound": gamma**n * abs(eps)}


@app.function
def n_step_curves(start, gamma, eps, n_max, n_states=5):
    """Squared bias, variance and mean squared error of G_t^(n) for n = 1, 2, ..., n_max."""
    rows = [n_step_moments(start, n, gamma, eps, n_states) for n in range(1, n_max + 1)]
    return {
        "bias2": np.array([r["bias"] ** 2 for r in rows]),
        "var": np.array([r["var"] for r in rows]),
        "mse": np.array([r["mse"] for r in rows]),
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the TD(0) update. Which part is the TD target, and which part is the TD error?",
         "V(s) <- V(s) + alpha (r + gamma V(s') - V(s)). Target: r + gamma V(s'). TD error: delta = r + gamma V(s') - V(s)."),
        ("Why can TD update before the episode ends, while Monte Carlo cannot?",
         "The TD target needs only the next reward and the guess V(s'). The return G_t needs every reward until the end."),
        ("Compare the TD target and the Monte Carlo target: bias and variance.",
         "TD: biased while V is wrong. Its variance comes from one random step, so it is usually small. "
         "With V = v_pi it is never larger than Var(G_t). "
         "Monte Carlo: unbiased. Its variance comes from the whole random episode."),
        ("Write the n-step return. Which n gives the TD target, and which n gives the Monte Carlo return?",
         "G_t^(n) = sum_{k<n} gamma^k r_{t+k} + gamma^n V(s_{t+n}). n = 1 gives the TD target. An n past the end of the episode gives G_t."),
        ("How large can the bias of the n-step target be?",
         "At most gamma^n max_s |V(s) - v_pi(s)|: the error reduction property, eq. 7.3 of Sutton and Barto (2018)."),
        ("In this notebook, r_t is the reward of which step? How do Sutton and Barto write it?",
         "The step from s_t to s_{t+1}. Sutton and Barto call the same reward R_{t+1}."),
    ]


@app.function
def test_corridor_values_match_the_textbook():
    # Sutton and Barto (2018), Example 6.2: the true values of A ... E are 1/6, 2/6, 3/6, 4/6 and 5/6.
    assert np.allclose(corridor_values(1.0), np.arange(1, 6) / 6.0, rtol=0.0, atol=1e-12)


@app.function
def test_discounted_values_match_monte_carlo():
    # 4,000 seeded walks from each cell. The tolerance is 6 standard errors of the sample mean,
    # so a correct value fails with a probability near 2e-9 for each cell.
    gamma = 0.9
    truth = corridor_values(gamma)
    for cell in range(1, 6):
        walks = corridor_walks(1, 4000, seed=20 + cell, start=cell)[0]
        returns = np.array([episode_returns(step_rewards(path), gamma)[0] for path in walks])
        assert abs(returns.mean() - truth[cell - 1]) < 6.0 * returns.std() / math.sqrt(len(returns))


@app.function
def test_repeated_updates_close_the_gap_geometrically():
    for v0, alpha, target in [(0.2, 0.3, 0.72), (1.0, 0.05, -0.4), (-2.0, 0.9, 5.0), (0.5, 1.0, 0.1)]:
        values = repeated_updates(v0, alpha, target, 40)
        closed = target + gap_after(alpha, np.arange(41)) * (v0 - target)
        assert np.allclose(values, closed, rtol=0.0, atol=1e-12)


@app.function
def test_mc_error_is_the_sum_of_td_errors():
    # Sutton and Barto (2018), eq. 6.6, with V fixed during the episode and V = 0 at both ends.
    rng = np.random.default_rng(4)
    for path in corridor_walks(1, 50, seed=5)[0]:
        v = np.concatenate([[0.0], rng.uniform(-1.0, 1.0, 5), [0.0]])
        gamma = rng.uniform(0.5, 1.0)
        rewards = step_rewards(path)
        returns = episode_returns(rewards, gamma)
        deltas = td_errors(rewards, path, v, gamma)
        for t in range(len(rewards)):
            summed = sum(gamma**k * deltas[t + k] for k in range(len(rewards) - t))
            assert abs((returns[t] - v[path[t]]) - summed) < 1e-12


@app.function
def test_n_step_return_spans_td_and_mc():
    rng = np.random.default_rng(6)
    gamma = 0.8
    for path in corridor_walks(1, 30, seed=7)[0]:
        v = np.concatenate([[0.0], rng.uniform(0.0, 1.0, 5), [0.0]])
        rewards = step_rewards(path)
        returns = episode_returns(rewards, gamma)
        for t in range(len(rewards)):
            td_target = td_update(v[path[t]], 1.0, rewards[t], gamma, v[path[t + 1]])[1]
            assert abs(n_step_return(rewards, path, v, gamma, 1, t) - td_target) < 1e-12
            brute = sum(gamma**k * rewards[t + k] for k in range(len(rewards) - t))
            assert abs(n_step_return(rewards, path, v, gamma, len(rewards) + 5, t) - brute) < 1e-12
            assert abs(returns[t] - brute) < 1e-12


@app.function
def test_n_step_law_matches_monte_carlo():
    # 20,000 seeded walks from C. The tolerances are 6 standard errors of the sample mean and of the
    # sample variance, both from the exact law: a correct law fails with a probability near 4e-9.
    gamma, eps, n = 0.9, 0.3, 4
    truth = corridor_values(gamma)
    guess = np.concatenate([[0.0], truth + eps, [0.0]])
    walks = corridor_walks(1, 20_000, seed=8)[0]
    samples = np.array([n_step_return(step_rewards(p), p, guess, gamma, n) for p in walks])
    values, probs = n_step_law(3, n, gamma, truth + eps)
    mean = probs @ values
    var = probs @ (values - mean) ** 2
    m4 = probs @ (values - mean) ** 4
    count = len(samples)
    assert abs(probs.sum() - 1.0) < 1e-12
    assert abs(samples.mean() - mean) < 6.0 * math.sqrt(var / count)
    assert abs(samples.var() - var) < 6.0 * math.sqrt((m4 - var**2) / count)


@app.function
def test_n_step_bias_obeys_the_error_reduction_bound():
    # The bias from path enumeration must equal gamma^n (Q^n e)(s), a matrix power, and obey eq. 7.3.
    rng = np.random.default_rng(9)
    q = corridor_matrix(5)
    for _ in range(30):
        gamma = rng.uniform(0.5, 1.0)
        n = int(rng.integers(1, 15))
        error = rng.uniform(-0.5, 0.5, 5)
        truth = corridor_values(gamma)
        exact = gamma**n * np.linalg.matrix_power(q, n) @ error
        for start in range(1, 6):
            values, probs = n_step_law(start, n, gamma, truth + error)
            bias = probs @ values - truth[start - 1]
            assert abs(bias - exact[start - 1]) < 1e-12
            assert abs(bias) <= gamma**n * np.abs(error).max() + 1e-12
    moments = n_step_moments(3, 6, 0.9, 0.3)
    assert abs(moments["bias"] - 0.3 * 0.9**6 * alive_probability(3, 6)) < 1e-12


@app.function
def test_td_target_has_the_smallest_variance():
    # From C the TD target is gamma V(B) or gamma V(D), each with probability 1/2, so its variance is
    # (gamma (V(D) - V(B)) / 2)^2. From C, every longer target must have a larger variance. A sweep over all
    # slider values from C (gamma in steps of 0.01, eps in steps of 0.05, n up to 30) gave the same result.
    # From the other cells this can fail when eps is not 0: see the next test.
    for gamma in np.linspace(0.5, 1.0, 6):
        for eps in np.linspace(-0.5, 0.5, 11):
            truth = corridor_values(gamma)
            td_var = (gamma * (truth[3] - truth[1]) / 2.0) ** 2
            assert abs(n_step_moments(3, 1, gamma, eps)["var"] - td_var) < 1e-12
            assert np.all(n_step_curves(3, gamma, eps, 30)["var"][1:] > td_var)


@app.function
def test_with_the_true_values_the_variance_never_falls():
    # With V = v_pi the n-step target is the mean of the (n+1)-step target, given the walk up to step t + n.
    # The law of total variance then gives Var G^(n) <= Var G^(n+1), from every cell, and Var(TD) <= Var(G_t).
    for start in range(1, 6):
        for gamma in np.linspace(0.5, 1.0, 11):
            var = n_step_curves(start, gamma, 0.0, 30)["var"]
            assert np.all(np.diff(var) >= -1e-12)
            assert var[0] <= n_step_moments(start, 400, gamma, 0.0)["var"] + 1e-12
    # A wrong guess breaks both results. From E with gamma = 0.5 and eps = -0.5 the TD target has the
    # variance 0.347. A 16-step target and the full return G_t both have 0.221.
    td_var = n_step_moments(5, 1, 0.5, -0.5)["var"]
    assert td_var > n_step_moments(5, 16, 0.5, -0.5)["var"] + 0.1
    assert td_var > n_step_moments(5, 400, 0.5, -0.5)["var"] + 0.1


@app.function
def test_td_and_mc_learning_reach_the_textbook_values():
    # 4 seeded runs of 2,000 episodes with alpha = 0.02. A constant alpha leaves noise and a small bias of
    # order alpha, so the test averages the estimates after each of the last 1,000 episodes (rows 1001 to 2000).
    # Over 100 other seeds (100 to 199) the per-cell error of this average had a mean of at most 0.006 and a
    # standard deviation of at most 0.011, so the tolerance 0.07 is at least 5.8 standard deviations away.
    # A Gaussian estimate gives a false-failure probability below 3e-9 for each of the 10 comparisons,
    # and below 3e-8 for all of them.
    truth = corridor_values(1.0)
    walks = corridor_walks(4, 2000, seed=12)
    td = np.mean([td0_estimates(w, 0.02, 0.5)[1001:].mean(axis=0) for w in walks], axis=0)
    mc = np.mean([mc_estimates(w, 0.02, 0.5)[1001:].mean(axis=0) for w in walks], axis=0)
    assert np.abs(td - truth).max() < 0.07
    assert np.abs(mc - truth).max() < 0.07


@app.function
def test_learning_curves_start_at_the_error_of_the_first_guess():
    # Before any episode both methods hold V_0 in every cell. Brute force: sqrt(mean of (V_0 - k/6)^2).
    walks = corridor_walks(3, 30, seed=13)
    for v0 in (0.0, 0.5, 1.0):
        curves = learning_curves(walks, 0.1, 0.05, v0)
        start = math.sqrt(sum((v0 - k / 6.0) ** 2 for k in range(1, 6)) / 5.0)
        assert abs(curves["td"][0] - start) < 1e-12 and abs(curves["mc"][0] - start) < 1e-12
        assert len(curves["td"]) == len(curves["mc"]) == 31


@app.function
def test_learning_curves_match_two_episodes_computed_by_hand():
    # One run of two episodes, C D E dock and C D E D E dock (cells 3 4 5 6), alpha = 0.5, V_0 = 0.5, gamma = 1.
    # TD, step by step. Episode 1: only the step into the dock changes a value, V(E) = 0.5 + 0.5 (1 - 0.5) = 0.75.
    # Episode 2: V(C) stays 0.5, then V(D) = 0.625, V(E) = 0.6875, V(D) = 0.65625 and V(E) = 0.84375.
    # Monte Carlo: every return is 1, so a cell after k visits holds 1 - 0.5 * 0.5^k.
    walks = [[[3, 4, 5, 6], [3, 4, 5, 4, 5, 6]]]
    curves = learning_curves(walks, 0.5, 0.5, 0.5)
    td = np.array([0.5, 0.5, 0.5, 0.65625, 0.84375])
    mc = np.array([0.5, 0.5, 0.875, 0.9375, 0.9375])
    truth = np.arange(1, 6) / 6.0
    assert np.allclose(curves["td_run"], td, rtol=0.0, atol=1e-12)
    assert np.allclose(curves["mc_run"], mc, rtol=0.0, atol=1e-12)
    assert abs(curves["td"][2] - math.sqrt(np.mean((td - truth) ** 2))) < 1e-12
    assert abs(curves["mc"][2] - math.sqrt(np.mean((mc - truth) ** 2))) < 1e-12


@app.function
def test_mc_error_scan_matches_the_episode_loop():
    # The scan applies the closed form for k visits in one episode. mc_estimates applies the visits one by one.
    walks = corridor_walks(3, 40, seed=14)
    alphas = [0.03, 0.2, 0.5]
    for v0 in (0.0, 0.7):
        scan = mc_error_scan(walks, alphas, v0)
        for row, alpha in zip(scan, alphas):
            assert np.allclose(row, learning_curves(walks, 0.1, alpha, v0)["mc"], rtol=0.0, atol=1e-12)


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Temporal-difference learning against Monte Carlo

    A robot must learn the value $V(s)$ of each place from its own experience, without a model of its world.
    Monte Carlo learns from the full return at the end of an episode. Temporal-difference (TD) learning updates after every step.

    | Where this idea lives in the repository | File |
    |---|---|
    | Exercise 1: policy evaluation with a known model, the counterpart of TD | [`reinforcement_learning/exercises/ex1_mdp.py`](../../reinforcement_learning/exercises/ex1_mdp.py) |
    | Exercise 2: DQN learns $Q(s, a)$ from a TD target with the best next action | [`reinforcement_learning/exercises/ex2_dqn.py`](../../reinforcement_learning/exercises/ex2_dqn.py) |
    | Exercise 3: PPO takes the parameter `gae_lambda` | [`reinforcement_learning/exercises/ex3_ppo.py`](../../reinforcement_learning/exercises/ex3_ppo.py) |
    | The rollout buffer of exercise 3: the TD error $\delta_t$, and `gae_lambda` mixes the n-step returns | [`reinforcement_learning/rl/buffers.py`](../../reinforcement_learning/rl/buffers.py) |
    | Exercise 4: the SAC critic learns from a TD target | [`reinforcement_learning/exercises/ex4_sac.py`](../../reinforcement_learning/exercises/ex4_sac.py) |

    Notation: $s$ is the state, $s'$ the next state and $r$ the reward of that step. $\gamma$ is the discount and $\alpha$ the step size.
    The reward $r_t$ belongs to the step from $s_t$ to $s_{t+1}$. Sutton and Barto (2018) call it $R_{t+1}$.
    The return $G_t$ is the discounted sum of the rewards from step $t$ to the end of the episode.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One TD step: a guess learns from the next guess

    The robot stands in state $s$. It takes one step, gets the reward $r$ and lands in state $s'$.
    TD does not wait for the end of the episode. Its target is the reward plus the discounted guess for $s'$.
    Then TD moves $V(s)$ a share $\alpha$ of the way towards this target:

    $$V(s) \leftarrow V(s) + \alpha\,\big(r + \gamma V(s') - V(s)\big)$$

    The bracket is the TD error $\delta$. Sources: Sutton and Barto (2018), Section 6.1, eq. 6.2; Sutton (1988).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, WEIGHT, mo):
    step = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"V(s) \leftarrow \note{nv}{\tangle{v}} + \note{na}{\tangle{a}} \cdot "
                r"\big(\note{nr}{\tangle{r}} + \note{ng}{\tangle{g}} \cdot \note{nvn}{\tangle{vn}} - \tangle{v}\big)"
            ),
            parameters={
                "v": {"value": 0.20, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
                "a": {"value": 0.30, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "r": {"value": 0.0, "min_value": -1.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": DATA},
                "g": {"value": 0.90, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": MODEL},
                "vn": {"value": 0.80, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
            },
            notes={
                "nv": {"text": "current guess $V(s)$", "side": "bottom"},
                "na": {"text": "step size $\\alpha$: share of the gap", "side": "top"},
                "nr": {"text": "reward $r$ of this step", "side": "bottom"},
                "ng": {"text": "discount $\\gamma$ on the next guess", "side": "top"},
                "nvn": {"text": "guess $V(s')$ for the next state", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (step,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, step):
    _v, _v0 = step.values, step.committed_values
    _m = 20
    new_v, target, delta = td_update(_v["v"], _v["a"], _v["r"], _v["g"], _v["vn"])
    _new0, _target0, _ = td_update(_v0["v"], _v0["a"], _v0["r"], _v0["g"], _v0["vn"])
    # On the slider grid the target and delta have at most 4 decimals, so 4 shown decimals are exact.
    # The shown new guess is the shown V(s) plus the shown step, so the shown sum always adds up.
    _t4, _d4 = round(target, 4) + 0.0, round(delta, 4) + 0.0
    _move = round(_v["a"] * delta, 3) + 0.0
    _shown_new = _v["v"] + _move
    _lo = min(0.0, _v["v"], target, _new0) - 0.1
    _hi = max(1.0, _v["v"], target, _new0) + 0.1
    _rows = [
        {"what": "V(s) before", "x": _v["v"], "label": f"{_v['v']:.2f}"},
        {"what": "TD target", "x": target, "label": f"{_t4:.4f}"},
        {"what": "V(s) after", "x": new_v, "label": f"{_shown_new:.3f}"},
    ]
    one_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 90,
            x: { domain: [lo, hi], grid: true, label: "value" },
            y: { domain: ["V(s) before", "TD target", "V(s) after"], label: null },
            color: { domain: ["V(s) before", "TD target", "V(s) after"], range: ["#9dbbe8", "#147a68", "#246bce"] },
            marks: [
                Plot.ruleX([before], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.link([gap], { x1: "x1", x2: "x2", y1: "y", y2: "y", stroke: "#cccccc", strokeWidth: 8 }),
                Plot.dot(rows, { x: "x", y: "what", fill: "what", r: 7 }),
                Plot.text(rows, { x: "x", y: "what", text: "label", dy: -15 }),
            ],
        })
        """,
        variables={"rows": _rows, "lo": _lo, "hi": _hi, "before": _new0,
                   "gap": {"x1": _v["v"], "x2": target, "y": "V(s) after"}},
        width=440,
        height=220,
    )
    _seq = repeated_updates(_v["v"], _v["a"], target, _m)
    _seq0 = repeated_updates(_v0["v"], _v0["a"], _target0, _m)
    _ylo = min(_seq.min(), _seq0.min(), target) - 0.05
    _yhi = max(_seq.max(), _seq0.max(), target) + 0.05
    if _yhi - _ylo < 0.3:
        _ylo, _yhi = (_ylo + _yhi) / 2 - 0.15, (_ylo + _yhi) / 2 + 0.15
    repeat_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "number of steps m" },
            y: { domain: [ylo, yhi], grid: true, label: "V(s)" },
            marks: [
                Plot.ruleY([target], { stroke: "#147a68", strokeDasharray: "4,4", strokeWidth: 1.5 }),
                Plot.line(before, { x: "m", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(seq, { x: "m", y: "v", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(seq, { x: "m", y: "v", fill: "#246bce", r: 2.5 }),
            ],
        })
        """,
        variables={"seq": [{"m": i, "v": float(x)} for i, x in enumerate(_seq)],
                   "before": [{"m": i, "v": float(x)} for i, x in enumerate(_seq0)],
                   "target": target, "ylo": _ylo, "yhi": _yhi},
        width=440,
        height=260,
    )
    mo.vstack(
        [
            step,
            mo.hstack([one_plot, repeat_plot], justify="start", gap=1),
            mo.md(
                rf"""
                TD target $r + \gamma V(s') = {_v["r"]:.2f} + {_v["g"]:.2f} \cdot {_v["vn"]:.2f} = {_t4:.4f}$.
                TD error $\delta = {_t4:.4f} - {_v["v"]:.2f} = {_d4:.4f}$.
                The guess moves by $\alpha\,\delta = {_move:.3f}$, to $V(s) = {_shown_new:.3f}$.
                Left: the guess before (light blue), the target (teal) and the guess after (blue).
                The gray bar is the gap from $V(s)$ to the target. The new guess sits the share $\alpha$ along it.
                Right: the same step repeated {_m} times, with the target fixed (teal, dashed).
                Dashed gray: the result before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return delta, new_v, target


@app.cell(hide_code=True)
def _(delta, mo, step):
    _a = step.values["a"]
    _m = 10
    mo.md(rf"""
    **Analogy.** You drive home and guess the travel time. At the highway you meet a traffic jam and raise your guess.
    TD corrects the first guess at once, towards the new guess. It does not wait until you park.
    The story follows Example 6.1 of Sutton and Barto (2018).

    **Do.** Predict first, then drag to check:

    1. Drag $\alpha$ to 1. Where does the new guess land?
    2. Set $r$ to 0.50, then drag $\gamma$ to 0. What remains of the target?
    3. Make $V(s')$ equal to $V(s)$, with $r = 0$ and $\gamma = 1$. Does the guess move?

    **Observe.** Now $\delta = {round(delta, 4) + 0.0:.4f}$. A positive $\delta$ says: this step went better than the guess, so raise the guess.
    Each step closes the share $\alpha = {_a:.2f}$ of the gap.
    At $m = {_m}$ on the right plot, only $(1-\alpha)^{{{_m}}} = {gap_after(_a, _m):.4f}$ of the first gap remains.
    """)
    return


@app.cell(hide_code=True)
def _():
    walks = corridor_walks(n_runs=20, n_episodes=100, seed=1)
    return (walks,)


@app.cell(hide_code=True)
def _(mo, walks):
    _truth = corridor_values(1.0)
    mo.md(rf"""
    ## 2. TD against Monte Carlo in a corridor

    A robot drives in a corridor with the cells A to E and starts at C. Its wheels slip.
    Each step goes left or right with equal chance. Both ends stop the episode.
    The right end is the charging dock: reward 1. The left end is a stairwell: reward 0.
    Both methods use $\gamma = 1$. Then the value of a cell is its chance to reach the dock.
    It grows from {_truth[0]:.3f} at A to {_truth[-1]:.3f} at E.

    Monte Carlo waits for the end of an episode.
    The return $G_t = r_t + \gamma r_{{t+1}} + \gamma^2 r_{{t+2}} + \dots$ sums the rewards until the episode ends.
    Here $G_t$ is 1 if the episode ends at the dock and 0 if it ends in the stairwell.
    Monte Carlo moves each visited $V(s)$ towards its return $G_t$:

    $$V(s) \leftarrow V(s) + \alpha\,\big(G_t - V(s)\big)$$

    TD updates after every step, with the rule of section 1. Both methods learn from the same {len(walks)} seeded runs of {len(walks[0])} episodes.
    Sources: Sutton and Barto (2018), eq. 6.1 and Example 6.2 (right graph).
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    race = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{MC:}\ \ V(s) &\leftarrow V(s) + \note{nam}{\tangle{am}} \cdot \big(G_t - V(s)\big),"
                r"\quad V_0 = \note{nv0}{\tangle{v0}} \\"
                r"\text{TD:}\ \ V(s) &\leftarrow V(s) + \note{nat}{\tangle{at}} \cdot \big(r + \gamma V(s') - V(s)\big),"
                r"\quad \gamma = 1"
                r"\end{aligned}"
            ),
            parameters={
                "am": {"value": 0.02, "min_value": 0.01, "max_value": 0.5, "step": 0.01, "digits": 2, "color": WEIGHT},
                "v0": {"value": 0.50, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": STATE},
                "at": {"value": 0.10, "min_value": 0.01, "max_value": 0.5, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={
                "nam": {"text": "Monte Carlo step size", "side": "top"},
                "nv0": {"text": "first guess in every cell, both methods", "side": "top"},
                "nat": {"text": "TD step size", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (race,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, race, walks):
    _v, _v0 = race.values, race.committed_values
    curves = learning_curves(walks, _v["at"], _v["am"], _v["v0"])
    _old = curves if _v0 == _v else learning_curves(walks, _v0["at"], _v0["am"], _v0["v0"])
    _cells = ["A", "B", "C", "D", "E"]
    _last = []
    for _name, _key in [("true value", "truth"), ("TD", "td_run"), ("Monte Carlo", "mc_run")]:
        _last += [{"cell": c, "v": float(x), "method": _name} for c, x in zip(_cells, curves[_key])]
    values_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: cells, label: "cell" },
            y: { domain: [0, 1], grid: true, label: "value after the last episode" },
            color: { legend: true, domain: ["true value", "TD", "Monte Carlo"], range: ["#222222", "#246bce", "#9dbbe8"] },
            marks: [
                Plot.line(rows, { x: "cell", y: "v", stroke: "method", strokeWidth: 2 }),
                Plot.dot(rows, { x: "cell", y: "v", fill: "method", r: 3.5 }),
            ],
        })
        """,
        variables={"rows": _last, "cells": _cells},
        width=380,
        height=300,
    )
    _rows, _before = [], []
    for _name, _key in [("TD", "td"), ("Monte Carlo", "mc")]:
        _rows += [{"episode": i, "rms": float(x), "method": _name} for i, x in enumerate(curves[_key])]
        _before += [{"episode": i, "rms": float(x), "method": _name} for i, x in enumerate(_old[_key])]
    _top = 1.05 * max(curves["td"].max(), curves["mc"].max(), _old["td"].max(), _old["mc"].max())
    error_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "episodes" },
            y: { domain: [0, top], grid: true, label: "RMS error over the five cells" },
            color: { legend: true, domain: ["TD", "Monte Carlo"], range: ["#246bce", "#9dbbe8"] },
            marks: [
                Plot.line(before, { x: "episode", y: "rms", z: "method", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "episode", y: "rms", stroke: "method", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "top": _top},
        width=520,
        height=300,
    )
    mo.vstack(
        [
            race,
            mo.hstack([values_plot, error_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the values after the last episode of the first run. Black: the true values.
                Blue: TD. Light blue: Monte Carlo. One run shows the noise that the right plot measures.
                Right: the RMS error $\sqrt{{\tfrac{{1}}{{5}} \sum_s \big(V(s) - v_\pi(s)\big)^2}}$ after each episode, averaged over the {len(walks)} runs.
                Dashed gray: the curves before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (curves,)


@app.cell(hide_code=True)
def _(curves, mo, race, walks):
    _td, _mc = curves["td"], curves["mc"]
    _last = len(_td) - 1
    _lead = "TD" if _td[-1] < _mc[-1] else "Monte Carlo"
    _steps = np.arange(1, 51) / 100  # every Monte Carlo step size on the slider
    _scan = mc_error_scan(walks, _steps, race.values["v0"])[:, -1]
    _best = int(np.argmin(_scan))
    _verdict = ("So no Monte Carlo step size on the slider catches TD here." if _scan[_best] > _td[-1]
                else "So a Monte Carlo step size on the slider beats TD here.")
    mo.md(rf"""
    **Analogy.** A chess player can judge a position by her judgement of the next position.
    That judgement is itself a guess. That is TD.
    She can also wait for the end of the game and judge every position by the result. That is Monte Carlo.

    **Do.** Predict first, then drag to check:

    1. Is there a Monte Carlo step size that beats TD after {_last} episodes? Drag it from 0.01 to 0.50.
    2. Drag the TD step size to 0.40. Does the final TD error end higher or lower than now, and why?
    3. Set the step sizes back to 0.02 for Monte Carlo and 0.10 for TD. Then drag $V_0$ to 0. Does TD keep its early lead?

    **Observe.** After 10 episodes the error is {_td[10]:.3f} for TD and {_mc[10]:.3f} for Monte Carlo.
    After {_last} episodes it is {_td[-1]:.3f} and {_mc[-1]:.3f}, so {_lead} ends lower.
    The best Monte Carlo step size on the slider is {_steps[_best]:.2f}. After {_last} episodes it reaches {_scan[_best]:.3f}.
    {_verdict}
    TD reached its lowest error, {_td.min():.3f}, at episode {int(_td.argmin())}.
    With a constant $\alpha$ the error does not reach 0. Every update still jumps by $\alpha$ times a noisy error.
    Both methods start at {_td[0]:.3f}, the error of the first guess $V_0$.
    The TD target uses the guess $V(s')$. So TD must first correct a bad first guess, cell by cell from the ends of the corridor.
    The Monte Carlo target $G_t$ never uses the guess.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. n-step returns: the road from TD to Monte Carlo

    TD trusts its guess after one step. Monte Carlo never trusts a guess.
    The n-step return uses $n$ real rewards and then trusts the guess:

    $$G_t^{(n)} = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n V(s_{t+n})$$

    With $n = 1$ it is the TD target. If the episode ends before step $n$, the guess term drops out and $G_t^{(n)} = G_t$.
    Each real step brings in the randomness of the walk. The guess adds its own error, shrunk by $\gamma^n$.
    Here the guess has the same error $\varepsilon$ in every cell. Both plots start in cell C.
    The left plot shows every possible target and its probability.
    From C, $n = 1$ gives the smallest variance for every $\gamma$ and $\varepsilon$ on the sliders.
    With a correct guess, the variance never falls as $n$ grows, from any cell.
    With a wrong guess, it can fall. From other cells, a longer target can then have less variance than $n = 1$.
    Sources: Sutton and Barto (2018), Section 7.1, eq. 7.1, and the error reduction property, eq. 7.3.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    nstep = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"G_t^{(\tangle{n})} &= \sum_{k=0}^{\tangle{n}-1} \note{ngam}{\tangle{g}}^{k}\, r_{t+k}"
                r" + \tangle{g}^{\tangle{n}}\, V(s_{t+\tangle{n}}) \\"
                r"V(s) &= v_\pi(s) + \note{neps}{\tangle{e}},\qquad n = \note{nn}{\tangle{n}}"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 2, "min_value": 1, "max_value": 30, "step": 1, "digits": 0, "color": MODEL},
                "g": {"value": 0.90, "min_value": 0.5, "max_value": 1.0, "step": 0.01, "digits": 2, "color": MODEL},
                "e": {"value": 0.40, "min_value": -0.5, "max_value": 0.5, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "nn": {"text": "$n$: real rewards before the guess", "side": "bottom"},
                "ngam": {"text": "discount $\\gamma$ per step", "side": "top"},
                "neps": {"text": "error $\\varepsilon$ of the guess in every cell", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (nstep,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, nstep):
    _v, _v0 = nstep.values, nstep.committed_values
    _n, _g, _e = int(round(_v["n"])), _v["g"], _v["e"]
    _n_max = 30
    _truth = corridor_values(_g)
    _values, _probs = n_step_law(3, _n, _g, _truth + _e)
    moments = n_step_moments(3, _n, _g, _e)
    parts = n_step_curves(3, _g, _e, _n_max)
    _old = parts if _v0 == _v else n_step_curves(3, _v0["g"], _v0["e"], _n_max)
    _law = [{"value": float(x), "p": float(p)} for x, p in zip(_values, _probs)]
    law_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-0.5, 1.5], grid: true, label: "target value" },
            y: { domain: [0, ptop], grid: true, label: "probability" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX(law, { x: "value", y1: 0, y2: "p", stroke: "#147a68", strokeWidth: 3 }),
                Plot.dot(law, { x: "value", y: "p", fill: "#147a68", r: 3.5 }),
                Plot.ruleX([truth], { stroke: "#222222", strokeWidth: 2 }),
                Plot.ruleX([mean], { stroke: "#147a68", strokeDasharray: "4,4", strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={"law": _law, "truth": moments["truth"], "mean": moments["mean"],
                   "ptop": max(0.3, 1.15 * float(_probs.max()))},
        width=440,
        height=300,
    )
    _ns = list(range(1, _n_max + 1))
    _rows = []
    for _name, _key in [("bias²", "bias2"), ("variance", "var"), ("bias² + variance", "mse")]:
        _rows += [{"n": k, "y": float(x), "part": _name} for k, x in zip(_ns, parts[_key])]
    _best = int(np.argmin(parts["mse"])) + 1
    _top = 1.08 * max(parts["mse"].max(), parts["bias2"].max(), _old["mse"].max())
    mse_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [1, nmax], label: "n" },
            y: { domain: [0, top], grid: true, label: "squared error of the target" },
            color: { legend: true, domain: ["bias²", "variance", "bias² + variance"], range: ["#ffad66", "#b45b1b", "#222222"] },
            marks: [
                Plot.ruleX([n], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.line(before, { x: "n", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "n", y: "y", stroke: "part", strokeWidth: 2 }),
                Plot.dot([best], { x: "n", y: "y", stroke: "#222222", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "n": _n, "nmax": _n_max, "top": _top,
                   "before": [{"n": k, "y": float(x)} for k, x in zip(_ns, _old["mse"])],
                   "best": {"n": _best, "y": float(parts["mse"][_best - 1])}},
        width=520,
        height=300,
    )
    mo.vstack(
        [
            nstep,
            mo.hstack([law_plot, mse_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the possible targets from C and their probabilities (teal). Black: the true value $v_\pi(C) = {moments["truth"]:.3f}$.
                Dashed teal: the mean target, {moments["mean"]:.3f}.
                Right: bias² (light orange), variance (orange) and their sum, the mean squared error (black). The circle marks its lowest point.
                The purple line marks your $n$. Dashed gray: the sum before your last drag.
                The curves move in steps, because a walk from C can end only after an odd number of steps.
                """
            ),
        ],
        gap=0.6,
    )
    return moments, parts


@app.cell(hide_code=True)
def _(mo, moments, nstep, parts):
    _n, _g, _e = int(round(nstep.values["n"])), nstep.values["g"], nstep.values["e"]
    _mc = n_step_moments(3, 400, _g, _e)
    _alive = alive_probability(3, _n)
    _td1, _mc1 = n_step_moments(3, 1, 1.0, _e), n_step_moments(3, 400, 1.0, _e)
    mo.md(rf"""
    **Analogy.** A hiker walks $n$ trail sections, then reads the rest of the way off a map.
    A wrong map hurts less when she reads it later. With a correct map, each extra section only adds surprises.
    With a wrong map, the spread can also shrink, because the map's error counts less.

    **Do.** Predict first, then drag to check:

    1. Set $\varepsilon$ to 0. Which $n$ gives the smallest error now?
    2. Drag $\varepsilon$ to 0.50. Does the best $n$ grow or shrink?
    3. Drag $n$ to 30 and $\gamma$ to 1. Which two targets carry almost all of the probability, and why?

    **Observe.** At $n = {_n}$ the bias is ${moments["bias"]:.3f}$. The bound $\gamma^n |\varepsilon|$ caps its size at {moments["bound"]:.3f}.
    Now {_alive * 100:.1f} % of the walks from C still run after $n$ steps. Only their targets use the guess.
    So the bias is $\varepsilon\,\gamma^n$ times this share.
    The variance is {moments["var"]:.3f}, so the mean squared error is {moments["mse"]:.3f}.
    TD ($n = 1$) has {parts["mse"][0]:.3f}, and Monte Carlo has {_mc["mse"]:.3f}.
    The lowest error on the plot sits at $n = {int(np.argmin(parts["mse"])) + 1}$.
    At $\gamma = 1$, as in section 2, TD has {_td1["mse"]:.3f} and Monte Carlo has {_mc1["mse"]:.3f}.
    There a Monte Carlo return is 0 or 1, so its variance is {_mc1["var"]:.3f}.
    While TD learns, its guess error shrinks. That helps only TD, because the Monte Carlo target never uses the guess.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why the TD target aims at the truth": mo.md(r"""
            The value is the expected return: $v_\pi(s) = \mathbb{E}[G_t \mid s_t = s]$. Split off the first reward: $G_t = r_t + \gamma G_{t+1}$.
            The expected rest is the value of the next state. This gives the Bellman equation:

            $$v_\pi(s) = \mathbb{E}\big[r_t + \gamma\, v_\pi(s_{t+1}) \mid s_t = s\big].$$

            So with $V = v_\pi$ the TD target has the mean $v_\pi(s)$.
            Let $e = V - v_\pi$ be the error of the guess, with $e = 0$ in the stairwell and the dock.
            Then the mean of the TD target is off by $\gamma\,\mathbb{E}[e(s_{t+1}) \mid s_t = s]$.
            `test_corridor_values_match_the_textbook` checks the corridor values against Sutton and Barto (2018), Example 6.2.
            `test_discounted_values_match_monte_carlo` checks the values for $\gamma < 1$ against simulated returns.
            """),
            "Derivation: a fixed target closes the gap by the factor 1 − α": mo.md(r"""
            Write $y$ for the fixed target. One step gives $V_{m+1} - y = V_m + \alpha\,(y - V_m) - y = (1-\alpha)\,(V_m - y)$.
            Repeat the step $m$ times:

            $$V_m - y = (1-\alpha)^m\,(V_0 - y).$$

            With $\alpha = 1$ the guess copies the target. A small $\alpha$ moves slowly, but it averages out noisy targets.
            `test_repeated_updates_close_the_gap_geometrically` checks the closed form against the loop.
            """),
            "Derivation: the Monte Carlo error is a sum of TD errors": mo.md(r"""
            The episode ends at step $T$, in the stairwell or the dock. Keep $V$ fixed during the episode, with $V = 0$ at both ends. Then
            $G_t - V(s_t) = r_t + \gamma G_{t+1} - V(s_t) = \delta_t + \gamma\,\big(G_{t+1} - V(s_{t+1})\big)$. Unroll this up to $G_T = 0$:

            $$G_t - V(s_t) = \sum_{k=0}^{T-t-1} \gamma^k\, \delta_{t+k}.$$

            TD applies each $\delta$ at once. Monte Carlo applies their discounted sum at the end. Source: Sutton and Barto (2018), eq. 6.6.
            `test_mc_error_is_the_sum_of_td_errors` checks the identity on random walks with random guesses.
            """),
            "Derivation: bias and variance of the n-step target": mo.md(r"""
            Split the target into a return with the true values and the error of the guess:

            $$G_t^{(n)} = \Big(\sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n v_\pi(s_{t+n})\Big) + \gamma^n\, e(s_{t+n}).$$

            The bracket has the mean $v_\pi(s_t)$: apply the Bellman equation $n$ times. After the end of the episode, $e = 0$.
            So the bias is $\gamma^n\,\mathbb{E}[e(s_{t+n}) \mid s_t]$, and $|\text{bias}| \le \gamma^n \max_s |e(s)|$: eq. 7.3 of Sutton and Barto (2018).
            With the same error $\varepsilon$ in every cell, the bias is $\varepsilon\,\gamma^n\,P(\text{the walk still runs after } n \text{ steps})$.
            `test_n_step_bias_obeys_the_error_reduction_bound` checks both results with a matrix power.
            `test_n_step_law_matches_monte_carlo` checks the exact law against sampled targets.
            `test_n_step_return_spans_td_and_mc` checks that $n = 1$ gives the TD target and a long $n$ gives $G_t$.

            Now the variance. With $V = v_\pi$, the n-step target is the mean of the (n+1)-step target, given the walk up to step $t + n$.
            The law of total variance then gives $\operatorname{Var} G_t^{(n)} \le \operatorname{Var} G_t^{(n+1)}$, from every cell.
            A wrong guess can break this order. `test_with_the_true_values_the_variance_never_falls` checks both facts.
            `test_td_target_has_the_smallest_variance` checks the variance claim of section 3 from C.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _v, _vn, _r, _g, _a = 0.50, 0.60, 0.0, 1.0, 0.10
    _new, _target, _delta = td_update(_v, _a, _r, _g, _vn)
    _td_var = n_step_moments(3, 1, _g, 0.0)["var"]
    _mc_var = n_step_moments(3, 400, _g, 0.0)["var"]
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** The robot stands in C with $V(C) = {_v:.2f}$. It steps to D with $V(D) = {_vn:.2f}$ and gets no reward.
            Take $\gamma = {_g:.0f}$ and $\alpha = {_a:.2f}$. What does TD do now, and what does Monte Carlo do now?
            Why does TD learn faster in the corridor, although its target is biased?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            TD moves $V(C)$ to {_new:.3f} at once. The TD error is {_delta:.2f}, and $\alpha$ takes {_a * 100:.0f} % of it.
            Monte Carlo changes nothing yet. Its target $G_t$ needs every reward until the episode ends.
            TD learns faster because its target depends on one random step only.
            From C with the true values, the TD target has the variance {_td_var:.3f}, and $G_t$ has {_mc_var:.3f}.
            The bias of TD comes from its guesses. It shrinks while the guesses improve.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 for the TD step.
            Reread section 2 and the third derivation for Monte Carlo.
            Reread section 3 and the last derivation for the bias and the variance of the targets.
            Then read Sutton and Barto (2018), Sections 6.1 to 6.3 and Section 7.1.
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
