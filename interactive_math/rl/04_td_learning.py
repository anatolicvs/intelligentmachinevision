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
def repeated_updates(v0, alpha, target, k):
    """V_0, V_1, ..., V_k: the same step towards a fixed target, repeated k times by the loop."""
    values = [float(v0)]
    for _ in range(k):
        values.append(values[-1] + alpha * (target - values[-1]))
    return np.array(values)


@app.function
def gap_after(alpha, k):
    """Share of the first gap V_0 - target that is left after k steps towards a fixed target: (1 - alpha)^k."""
    return (1.0 - alpha) ** k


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

    Returns the RMS error after each episode and the estimates after the last episode, both averaged over the runs.
    """
    truth = corridor_values(gamma, n_states)
    td = [td0_estimates(w, alpha_td, v0, gamma, n_states) for w in walks]
    mc = [mc_estimates(w, alpha_mc, v0, gamma, n_states) for w in walks]
    return {
        "td": np.mean([rms_error(e, truth) for e in td], axis=0),
        "mc": np.mean([rms_error(e, truth) for e in mc], axis=0),
        "td_last": np.mean([e[-1] for e in td], axis=0),
        "mc_last": np.mean([e[-1] for e in mc], axis=0),
        "truth": truth,
    }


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
         "TD: biased while V is wrong, small variance (one random step). Monte Carlo: unbiased, large variance (a whole random episode)."),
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
    for v0, alpha, target in [(0.3, 0.3, 0.72), (1.0, 0.05, -0.4), (-2.0, 0.9, 5.0), (0.5, 1.0, 0.1)]:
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
    # (gamma (V(D) - V(B)) / 2)^2. Every longer target must have a larger variance. A sweep over all
    # widget values (gamma in steps of 0.01, eps in steps of 0.05, n up to 30) gave the same result.
    for gamma in np.linspace(0.5, 1.0, 6):
        for eps in np.linspace(-0.5, 0.5, 11):
            truth = corridor_values(gamma)
            td_var = (gamma * (truth[3] - truth[1]) / 2.0) ** 2
            assert abs(n_step_moments(3, 1, gamma, eps)["var"] - td_var) < 1e-12
            assert np.all(n_step_curves(3, gamma, eps, 30)["var"][1:] > td_var)


@app.function
def test_td_and_mc_learning_reach_the_textbook_values():
    # 4 seeded runs of 2,000 episodes with alpha = 0.02. A constant alpha leaves noise and a small bias of
    # order alpha, so the test averages the estimates of the last 1,000 episodes. Over 100 other seeds the
    # per-cell error of this average had a mean of at most 0.006 and a standard deviation of at most 0.012.
    # With the tolerance 0.07, a Gaussian estimate gives a false-failure probability near 2e-9.
    truth = corridor_values(1.0)
    walks = corridor_walks(4, 2000, seed=12)
    td = np.mean([td0_estimates(w, 0.02, 0.5)[1000:].mean(axis=0) for w in walks], axis=0)
    mc = np.mean([mc_estimates(w, 0.02, 0.5)[1000:].mean(axis=0) for w in walks], axis=0)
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
        last_td = np.mean([td0_estimates(w, 0.1, v0)[-1] for w in walks], axis=0)
        assert np.allclose(curves["td_last"], last_td, rtol=0.0, atol=1e-12)
        assert len(curves["td"]) == len(curves["mc"]) == 31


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
    | Exercise 3: PPO, where `gae_lambda` mixes the n-step returns | [`reinforcement_learning/exercises/ex3_ppo.py`](../../reinforcement_learning/exercises/ex3_ppo.py) |
    | The TD error $\delta_t$ in the rollout buffer of exercise 3 | [`reinforcement_learning/rl/buffers.py`](../../reinforcement_learning/rl/buffers.py) |
    | Exercise 4: the SAC critic learns from a TD target | [`reinforcement_learning/exercises/ex4_sac.py`](../../reinforcement_learning/exercises/ex4_sac.py) |

    Notation: $s$ is the state, $s'$ the next state and $r$ the reward of that step. $\gamma$ is the discount and $\alpha$ the step size.
    The reward $r_t$ belongs to the step from $s_t$ to $s_{t+1}$. Sutton and Barto (2018) call it $R_{t+1}$.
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
                "v": {"value": 0.30, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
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
    _k = 20
    new_v, target, delta = td_update(_v["v"], _v["a"], _v["r"], _v["g"], _v["vn"])
    _new0, _target0, _ = td_update(_v0["v"], _v0["a"], _v0["r"], _v0["g"], _v0["vn"])
    _lo = min(0.0, _v["v"], target, _new0) - 0.1
    _hi = max(1.0, _v["v"], target, _new0) + 0.1
    _rows = [
        {"what": "V(s) before", "x": _v["v"], "label": f"{_v['v']:.2f}"},
        {"what": "TD target", "x": target, "label": f"{target:.3f}"},
        {"what": "V(s) after", "x": new_v, "label": f"{new_v:.3f}"},
    ]
    one_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 90,
            x: { domain: [lo, hi], grid: true, label: "value" },
            y: { domain: ["V(s) before", "TD target", "V(s) after"], label: null },
            color: { domain: ["V(s) before", "TD target", "V(s) after"], range: ["#246bce", "#147a68", "#222222"] },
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
    _seq = repeated_updates(_v["v"], _v["a"], target, _k)
    _seq0 = repeated_updates(_v0["v"], _v0["a"], _target0, _k)
    _ylo = min(_seq.min(), _seq0.min(), target) - 0.05
    _yhi = max(_seq.max(), _seq0.max(), target) + 0.05
    if _yhi - _ylo < 0.3:
        _ylo, _yhi = (_ylo + _yhi) / 2 - 0.15, (_ylo + _yhi) / 2 + 0.15
    repeat_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "number of steps k" },
            y: { domain: [ylo, yhi], grid: true, label: "V(s)" },
            marks: [
                Plot.ruleY([target], { stroke: "#147a68", strokeDasharray: "4,4", strokeWidth: 1.5 }),
                Plot.line(before, { x: "k", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(seq, { x: "k", y: "v", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(seq, { x: "k", y: "v", fill: "#246bce", r: 2.5 }),
            ],
        })
        """,
        variables={"seq": [{"k": i, "v": float(x)} for i, x in enumerate(_seq)],
                   "before": [{"k": i, "v": float(x)} for i, x in enumerate(_seq0)],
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
                TD target $r + \gamma V(s') = {_v["r"]:.2f} + {_v["g"]:.2f} \cdot {_v["vn"]:.2f} = {target:.3f}$.
                TD error $\delta = {target:.3f} - {_v["v"]:.2f} = {delta:.3f}$.
                The guess moves by $\alpha\,\delta = {_v["a"] * delta:.3f}$, to $V(s) = {new_v:.3f}$.
                Left: the guess before (blue), the target (teal) and the guess after (black).
                Right: the same step repeated {_k} times, with the target fixed (teal, dashed).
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
    _k = 10
    mo.md(rf"""
    **Analogy.** You drive home and guess the travel time. At the highway you meet a traffic jam and raise your guess.
    TD corrects the first guess at once, towards the new guess. It does not wait until you park.

    **Do.** Predict first, then drag to check:

    1. Drag $\alpha$ to 1. Where does the new guess land?
    2. Drag $\gamma$ to 0. What remains of the target?
    3. Make $V(s')$ equal to $V(s)$, with $r = 0$ and $\gamma = 1$. Does the guess move?

    **Observe.** Now $\delta = {delta:.3f}$. A positive $\delta$ says: this step went better than the guess, so raise the guess.
    Each step closes the share $\alpha = {_a:.2f}$ of the gap.
    After {_k} steps towards a fixed target, only $(1-\alpha)^{{{_k}}} = {gap_after(_a, _k):.4f}$ of the first gap remains.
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
    With $\gamma = 1$, the value of a cell is its chance to reach the dock.
    It grows from {_truth[0]:.3f} at A to {_truth[-1]:.3f} at E.

    Monte Carlo waits for the end of an episode. Then it moves each visited $V(s)$ towards the return $G_t$:

    $$V(s) \leftarrow V(s) + \alpha\,\big(G_t - V(s)\big)$$

    TD updates after every step, with the rule of section 1. Both methods learn from the same {len(walks)} seeded runs of {len(walks[0])} episodes.
    Sources: Sutton and Barto (2018), eq. 6.1, Example 6.2 and Figure 6.2.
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
                r"\text{TD:}\ \ V(s) &\leftarrow V(s) + \note{nat}{\tangle{at}} \cdot \big(r + \gamma V(s') - V(s)\big)"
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
    for _name, _key in [("true value", "truth"), ("TD", "td_last"), ("Monte Carlo", "mc_last")]:
        _last += [{"cell": c, "v": float(x), "method": _name} for c, x in zip(_cells, curves[_key])]
    values_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: cells, label: "cell" },
            y: { domain: [0, 1], grid: true, label: "value after the last episode" },
            color: { legend: true, domain: ["true value", "TD", "Monte Carlo"], range: ["#222222", "#246bce", "#147a68"] },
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
            color: { legend: true, domain: ["TD", "Monte Carlo"], range: ["#246bce", "#147a68"] },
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
                Left: the values after the last episode, averaged over {len(walks)} runs. Black: the true values.
                Blue: TD. Teal: Monte Carlo.
                Right: the RMS error $\sqrt{{\tfrac{{1}}{{5}} \sum_s \big(V(s) - v_\pi(s)\big)^2}}$ after each episode, averaged over the runs.
                Dashed gray: the curves before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (curves,)


@app.cell(hide_code=True)
def _(curves, mo):
    _td, _mc = curves["td"], curves["mc"]
    _lead = "TD" if _td[-1] < _mc[-1] else "Monte Carlo"
    mo.md(rf"""
    **Analogy.** A chess player can judge a move by the position that it leads to. That is TD.
    She can also wait for the end of the game and judge every move by the result. That is Monte Carlo.

    **Do.** Predict first, then drag to check:

    1. Which method has the lower error after 10 episodes? Then search for a step size that helps Monte Carlo.
    2. Drag the TD step size to 0.40. Does TD end higher or lower than now, and why?
    3. Drag the first guess $V_0$ to 0. Does TD keep its early lead? Why?

    **Observe.** After 10 episodes the error is {_td[10]:.3f} for TD and {_mc[10]:.3f} for Monte Carlo.
    After {len(_td) - 1} episodes it is {_td[-1]:.3f} and {_mc[-1]:.3f}, so {_lead} ends lower.
    TD reached its lowest error, {_td.min():.3f}, at episode {int(_td.argmin())}.
    With a constant $\alpha$ the error does not reach 0. Every update still jumps by $\alpha$ times a noisy error.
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
    Each real reward brings in the randomness of the walk. In this corridor, $n = 1$ always gives the smallest variance.
    The guess adds its own error, shrunk by $\gamma^n$.
    Here the guess has the same error $\varepsilon$ in every cell. The plots show the exact law of the target from cell C.
    Sources: Sutton and Barto (2018), Section 7.1, eq. 7.1, and the error reduction property, eq. 7.3.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    nstep = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"G_t^{(\note{nn}{\tangle{n}})} &= \sum_{k=0}^{\tangle{n}-1} \note{ngam}{\tangle{g}}^{k}\, r_{t+k}"
                r" + \tangle{g}^{\tangle{n}}\, V(s_{t+\tangle{n}}) \\"
                r"V(s) &= v_\pi(s) + \note{neps}{\tangle{e}}"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 2, "min_value": 1, "max_value": 30, "step": 1, "digits": 0, "color": MODEL},
                "g": {"value": 0.90, "min_value": 0.5, "max_value": 1.0, "step": 0.01, "digits": 2, "color": MODEL},
                "e": {"value": 0.40, "min_value": -0.5, "max_value": 0.5, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "nn": {"text": "$n$: real rewards before the guess", "side": "top"},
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
            color: { legend: true, domain: ["bias²", "variance", "bias² + variance"], range: ["#b45b1b", "#147a68", "#222222"] },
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
                Right: bias² (orange), variance (teal) and their sum, the mean squared error (black). The circle marks its lowest point.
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
    mo.md(rf"""
    **Analogy.** A hiker walks $n$ trail sections, then reads the rest of the way off a map.
    A wrong map hurts less when she reads it later. Each extra section of trail brings its own surprises.

    **Do.** Predict first, then drag to check:

    1. Set $\varepsilon$ to 0. Which $n$ gives the smallest error now?
    2. Drag $\varepsilon$ to 0.50. Does the best $n$ grow or shrink?
    3. Drag $n$ to 30 and $\gamma$ to 1. Which two targets remain, and why?

    **Observe.** At $n = {_n}$ the bias is ${moments["bias"]:.3f}$. The bound $\gamma^n |\varepsilon|$ caps its size at {moments["bound"]:.3f}.
    The variance is {moments["var"]:.3f}, so the mean squared error is {moments["mse"]:.3f}.
    TD ($n = 1$) has {parts["mse"][0]:.3f}, and Monte Carlo has {_mc["mse"]:.3f}.
    The lowest error on the plot sits at $n = {int(np.argmin(parts["mse"])) + 1}$.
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

            So with $V = v_\pi$ the TD target has the mean $v_\pi(s)$. With an error $e = V - v_\pi$, the mean is off by $\gamma\,\mathbb{E}[e(s_{t+1})]$.
            `test_corridor_values_match_the_textbook` checks the corridor values against Sutton and Barto (2018), Example 6.2.
            `test_discounted_values_match_monte_carlo` checks the values for $\gamma < 1$ against simulated returns.
            """),
            "Derivation: a fixed target closes the gap by the factor 1 − α": mo.md(r"""
            Write $T$ for the target. One step gives $V_{k+1} - T = V_k + \alpha\,(T - V_k) - T = (1-\alpha)\,(V_k - T)$.
            Repeat the step $k$ times:

            $$V_k - T = (1-\alpha)^k\,(V_0 - T).$$

            With $\alpha = 1$ the guess copies the target. A small $\alpha$ moves slowly, but it averages out noisy targets.
            `test_repeated_updates_close_the_gap_geometrically` checks the closed form against the loop.
            """),
            "Derivation: the Monte Carlo error is a sum of TD errors": mo.md(r"""
            Keep $V$ fixed during one episode, with $V = 0$ at both ends. Then
            $G_t - V(s_t) = r_t + \gamma G_{t+1} - V(s_t) = \delta_t + \gamma\,\big(G_{t+1} - V(s_{t+1})\big)$. Unroll this:

            $$G_t - V(s_t) = \sum_{k=0}^{T-t-1} \gamma^k\, \delta_{t+k}.$$

            TD applies each $\delta$ at once. Monte Carlo applies their discounted sum at the end. Source: Sutton and Barto (2018), eq. 6.6.
            `test_mc_error_is_the_sum_of_td_errors` checks the identity on random walks with random guesses.
            """),
            "Derivation: the bias of the n-step target shrinks with γⁿ": mo.md(r"""
            Split the target into a return with the true values and the error of the guess:

            $$G_t^{(n)} = \Big(\sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n v_\pi(s_{t+n})\Big) + \gamma^n\, e(s_{t+n}).$$

            The bracket has the mean $v_\pi(s_t)$: apply the Bellman equation $n$ times. After the end of the episode, $e = 0$.
            So the bias is $\gamma^n\,\mathbb{E}[e(s_{t+n})]$, and $|\text{bias}| \le \gamma^n \max_s |e(s)|$: eq. 7.3 of Sutton and Barto (2018).
            With the same error $\varepsilon$ in every cell, the bias is $\varepsilon\,\gamma^n\,P(\text{the walk still runs after } n \text{ steps})$.
            `test_n_step_bias_obeys_the_error_reduction_bound` checks both results with a matrix power.
            `test_n_step_law_matches_monte_carlo` checks the exact law against sampled targets.
            `test_n_step_return_spans_td_and_mc` checks that $n = 1$ gives the TD target and a long $n$ gives $G_t$.
            `test_td_target_has_the_smallest_variance` checks the variance claim of section 3.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _v, _vn, _r, _g, _a = 0.50, 0.60, 0.0, 1.0, 0.10
    _new, _target, _delta = td_update(_v, _a, _r, _g, _vn)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** The robot stands in C with $V(C) = {_v:.2f}$. It steps to D with $V(D) = {_vn:.2f}$ and gets no reward.
            Take $\gamma = {_g:.0f}$ and $\alpha = {_a:.2f}$. What does TD do now, and what does Monte Carlo do now?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            TD moves $V(C)$ to {_new:.3f} at once. The TD error is {_delta:.2f}, and $\alpha$ takes {_a * 100:.0f} % of it.
            Monte Carlo changes nothing yet. Its target $G_t$ needs every reward until the episode ends.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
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
