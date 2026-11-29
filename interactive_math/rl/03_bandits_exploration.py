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
    """Expected regret per pull of the random pulls alone: epsilon times the mean gap."""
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
def ucb_index(q, n, t, c):
    """U(a) = Q(a) + c sqrt(ln t / N(a)) (Sutton and Barto, eq. 2.10). An untried arm (N = 0) gets +inf."""
    n = np.asarray(n, dtype=float)
    bonus = c * np.sqrt(math.log(t) / np.maximum(n, 1.0))
    return np.where(n > 0, np.asarray(q, dtype=float) + bonus, np.inf)


@app.function
def run_ucb(means, c, horizon, runs, seed, noise_free=False):
    """UCB on Bernoulli arms: at pull t = 1, 2, ... take the arm with the largest U(a). Ties break at random.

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
        index = ucb_index(sums / np.maximum(counts, 1.0), counts, t, c)
        a = np.argmax(index + 1e-9 * rng.random((runs, k)), axis=1)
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
    """For N rewards in [0, 1]: P(mu_a > Q(a) + c sqrt(ln t / N)) <= exp(-2 c^2 ln t) = t^(-2 c^2) (Hoeffding)."""
    return float(t) ** (-2.0 * c * c)


@app.function
def noise_free_pull_bound(c, gap, horizon):
    """With exact rewards, UCB pulls an arm with the gap Delta > 0 at most c^2 ln T / Delta^2 + 1 times."""
    return c * c * np.log(horizon) / gap**2 + 1.0


@app.function
def noise_free_regret_bound(c, means, horizon):
    """sum over the worse arms of Delta_a (c^2 ln T / Delta_a^2 + 1). The horizon T can be an array."""
    return sum(d * noise_free_pull_bound(c, d, horizon) for d in arm_gaps(means) if d > 0)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does the regret of a bandit algorithm measure?",
         "The expected reward lost against an oracle that always pulls the best arm: "
         "regret_T = T mu* - sum_t mu(a_t) = sum_a Delta_a N_T(a)."),
        ("Why does epsilon-greedy with a fixed epsilon have linear regret?",
         "A share epsilon of all pulls stays random forever. Each random pull costs the mean gap, "
         "so the regret grows by epsilon times the mean gap per pull."),
        ("Write the UCB rule and name each part.",
         "a_t = argmax_a (Q(a) + c sqrt(ln t / N(a))). Q(a): sample mean. N(a): pulls of arm a. "
         "c: exploration weight. t: the current pull."),
        ("Why does the UCB bonus shrink with N(a) but grow with t?",
         "More pulls make Q(a) more certain, so the bonus falls like 1/sqrt(N(a)). "
         "The slow growth of ln t lifts a neglected arm until UCB checks it again."),
        ("Without reward noise, how often does UCB pull a worse arm with the gap Delta?",
         "At most c^2 ln T / Delta^2 + 1 times. So its regret grows like ln T, not like T."),
        ("What goes wrong when c is too small?",
         "The guarantee P(mu_a > U(a)) <= t^(-2 c^2) comes close to 1. After unlucky rewards, U(a) of the best arm "
         "can stay below the mean of a worse arm for a long time. UCB then keeps the worse arm, like greedy."),
    ]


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
    # 2,000 runs estimate the slope over pulls 1,501 to 3,000 with a standard error near 0.23 % of the floor.
    # The 3 % tolerance is about 13 standard errors: a correct simulation fails with a probability below 1e-9.
    means = arm_means(0.2)
    actions, _ = run_eps_greedy(means, 0.1, 3000, 2000, seed=3)
    regret = regret_curve(means, actions).mean(axis=0)
    floor = eps_greedy_floor(0.1, means)
    assert abs(late_slope(regret) / floor - 1.0) < 0.03
    assert regret[-1] >= floor * 3000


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
def test_ucb_tries_every_arm_before_it_repeats_one():
    for c in (0.0, 1.0):
        actions, _ = run_ucb(arm_means(0.3), c, 3, 5, seed=1)
        for run in actions:
            assert sorted(run.tolist()) == [0, 1, 2]


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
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

    A robot arm knows several ways to grasp a part. Each way succeeds with a probability that the robot does not know.
    The robot must find the best way while it keeps working. Each grasp with a worse way costs expected successes.
    This notebook measures that cost, the regret, for two exploration rules.

    | Where this idea lives in the repository | File |
    |---|---|
    | RL laboratory: the exercises, DQN and its exploration | [`reinforcement_learning/README.md`](../../reinforcement_learning/README.md) |
    | Epsilon-greedy action selection in `DQN.take_action` | [`reinforcement_learning/exercises/ex2_dqn.py`](../../reinforcement_learning/exercises/ex2_dqn.py) |
    | The `epsilon` value that you tune for DQN | [`reinforcement_learning/exercises/ex2_dqn_config.py`](../../reinforcement_learning/exercises/ex2_dqn_config.py) |

    Notation: arm $a$ pays the reward 1 with probability $\mu_a$, else 0.
    The arms have the means $\mu = (\tfrac12 + \Delta,\ \tfrac12,\ \tfrac12 - \Delta)$, so arm 1 is the best arm.
    $\mu^* = \max_a \mu_a$ is its mean, and $\Delta_a = \mu^* - \mu_a$ is the gap of arm $a$.
    $N(a)$ counts the pulls of arm $a$. $Q(a)$ is the mean reward of these pulls.

    Sources: Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, sections 2.2 and 2.7.
    Lattimore and Szepesvári (2020), *Bandit Algorithms*, chapters 4 and 7.
    Auer, Cesa-Bianchi and Fischer (2002), *Machine Learning* 47. Hoeffding (1963), *JASA* 58.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Regret: the price of learning

    The best arm pays $\mu^*$ per pull on average. An oracle that knows this arm collects $T\mu^*$ in $T$ pulls.
    The robot pulls arm $a_t$ at pull $t$ and collects $\sum_t \mu_{a_t}$ on average.
    The difference is the regret: $\text{regret}_T = T\mu^* - \sum_t \mu_{a_t}$.
    Each pull of arm $a$ adds its gap $\Delta_a$, so the regret also equals $\sum_a \Delta_a N_T(a)$.

    Epsilon-greedy pulls a random arm with probability $\varepsilon$. Otherwise it pulls the arm with the largest $Q(a)$.
    The random pulls never stop. Each one costs the mean gap $\bar\Delta$ on average.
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
    eg_actions, _ = run_eps_greedy(means1, _v["eps"], HORIZON, RUNS, SEED_EG)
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
    _bars = [{"arm": f"arm {a + 1}", "n": float(_counts[a]), "label": f"Δ = {_gaps[a]:.2f}"} for a in range(len(means1))]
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
    _collected = float(expected_rewards(means1, eg_actions[:, :_T])[:, -1].mean())
    _terms = " + ".join(f"{_gaps[a]:.2f} \\cdot {_counts[a]:.1f}" for a in range(len(means1)) if _gaps[a] > 0)
    mo.vstack(
        [
            regret_box,
            mo.hstack([regret_plot, pulls_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Mean of {RUNS} seeded runs after $T = {_T}$ pulls:
                $T\mu^* - \sum_t \mu_{{a_t}} = {_T} \cdot {means1.max():.2f} - {_collected:.1f} = {eg_mean[_T - 1]:.1f}$.
                Grouped by arm: $\sum_a \Delta_a N_T(a) = {_terms} = {float(regret_by_arm(means1, _counts)):.1f}$.
                The random pulls alone cost $\varepsilon\bar\Delta T = {floor_rate:.3f} \cdot {_T} = {floor_rate * _T:.1f}$: the dark gray line.
                Magenta: the regret of each run, thick for the mean. Teal bars: the mean pulls of each arm.
                The dashed gray curve is the mean regret before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return eg_actions, eg_mean, eg_regret, floor_rate, means1


@app.cell(hide_code=True)
def _(LAST, RUNS, eg_actions, eg_regret, floor_rate, means1, mo, regret_box):
    _T = int(round(regret_box.values["T"]))
    _window = min(LAST, _T)
    _stuck = stuck_runs(eg_actions[:, :_T], means1, _window)
    _slope, _two_se = late_slopes(eg_regret[:, :_T])
    mo.md(rf"""
    **Analogy.** You move to a new town with several cafés. Each coffee at a worse café costs you some pleasure.
    The regret counts that lost pleasure against a friend who knew the best café from day one.

    **Do.** Predict first, then drag to check:

    1. Set $\varepsilon$ to 0. Does the regret stop growing?
    2. Set $\varepsilon$ to 0.3. How steep does the thick magenta line become?
    3. Look for an $\varepsilon$ that makes the thick line flat. Does such an $\varepsilon$ exist?

    **Observe.** Over the second half of the $T$ pulls, the regret grows by ${_slope:.4f} \pm {_two_se:.4f}$ per pull (two standard errors).
    The floor is $\varepsilon\bar\Delta = {floor_rate:.4f}$, with the mean gap $\bar\Delta = {mean_gap(means1):.2f}$.
    In the last {_window} pulls, {_stuck} of {RUNS} runs pulled a worse arm most often.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. UCB: optimism with a shrinking bonus

    UCB explores on purpose. It adds a bonus to each sample mean and pulls the arm with the largest sum $U(a)$:
    $a_t = \arg\max_a \big(Q(a) + c\sqrt{\ln t / N(a)}\big)$.
    The bonus is large for an arm with few pulls. Each pull of that arm shrinks its bonus.
    The slow growth of $\ln t$ lifts the bonus of a neglected arm again. So UCB checks every arm forever, but ever more rarely.

    For a fixed $N(a)$ and rewards in $[0, 1]$, $\mu_a$ lies above $U(a)$ with a probability of at most $t^{-2c^2}$.
    Without reward noise, a worse arm stays attractive only while its bonus exceeds its gap.
    That allows at most $c^2 \ln T / \Delta_a^2 + 1$ pulls of arm $a$.
    So with a large enough $c$, the regret of UCB grows like $\ln T$, not like $T$. The arms are the arms of section 1.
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
                "tt": "pull of run 1 in the plots",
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
    _regret = regret_curve(means1, ucb_actions)
    ucb_mean = _regret.mean(axis=0)
    if _c0 == _c:
        _mean0 = ucb_mean
    else:
        _mean0 = regret_curve(means1, run_ucb(means1, _c0, HORIZON, RUNS, SEED_UCB)[0]).mean(axis=0)
    snap = ucb_snapshot(ucb_actions[0], _rewards[0], ucb_t, _c, len(means1))
    _next = int(ucb_actions[0, ucb_t - 1])
    _cap = min(max(1.05, 1.1 * float(np.max(snap["u"]))), 3.0)
    _arms = [
        {"i": a + 1, "mu": float(means1[a]), "q": float(snap["q"][a]), "top": float(min(snap["u"][a], _cap)),
         "label": f"U = {snap['u'][a]:.2f}", "next": a == _next}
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
    _data_max = max(float(_regret.max()), float(eg_mean.max()), 1.0)
    _ymax = 1.05 * max(_data_max, min(float(_bound_curve[-1]), 2.0 * _data_max))
    ucb_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "pull t", domain: [0, H] },
            y: { label: "regret", grid: true, domain: [0, ymax] },
            marks: [
                Plot.ruleY([0]),
                Plot.line(runs, { x: "t", y: "regret", z: "run", stroke: colors.uncertainty, strokeOpacity: 0.25 }),
                Plot.line(bound, { x: "t", y: "regret", stroke: colors.neutral, strokeWidth: 1.5, clip: true }),
                Plot.line(eg, { x: "t", y: "regret", stroke: colors.weight, strokeWidth: 2 }),
                Plot.line(before, { x: "t", y: "regret", stroke: colors.before, strokeDasharray: "4,4", strokeWidth: 1.5, clip: true }),
                Plot.line(mean, { x: "t", y: "regret", stroke: colors.uncertainty, strokeWidth: 3 }),
                Plot.ruleX([t], { stroke: colors.model, strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={
            "runs": [{"t": int(t), "regret": float(_regret[r, t - 1]), "run": r} for r in range(RUNS) for t in _ts],
            "mean": [{"t": int(t), "regret": float(ucb_mean[t - 1])} for t in _ts],
            "before": [{"t": int(t), "regret": float(_mean0[t - 1])} for t in _ts],
            "eg": [{"t": int(t), "regret": float(eg_mean[t - 1])} for t in _ts],
            "bound": [{"t": int(t), "regret": float(b)} for t, b in zip(_ts, _bound_curve)],
            "t": ucb_t,
            "H": HORIZON,
            "ymax": _ymax,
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
                Left: blue dots $Q(a)$, orange bars the bonus up to $U(a)$, black lines the true means $\mu_a$.
                Right: the regret of {RUNS} UCB runs in orange, thick for the mean. Magenta: epsilon-greedy of section 1.
                Dark gray: the noise-free bound $c^2 \ln t \sum_a 1/\Delta_a + \sum_a \Delta_a$. Purple: pull $t$. Dashed gray: the UCB mean before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return snap, ucb_actions, ucb_mean, ucb_t


@app.cell(hide_code=True)
def _(HORIZON, LAST, RUNS, eg_mean, means1, mo, snap, ucb_actions, ucb_box, ucb_mean, ucb_t):
    def _sci(x):
        if x >= 1e-3:
            return f"{x:.3f}"
        _e = math.floor(math.log10(x))
        return rf"{x / 10**_e:.1f} \times 10^{{{_e}}}"

    _c = ucb_box.values["c"]
    _gaps = arm_gaps(means1)
    _worse = [a for a in range(len(means1)) if _gaps[a] > 0]
    _pulls = " and ".join(f"{snap['n'][a]:.0f}" for a in _worse)
    _allowed = " and ".join(f"{noise_free_pull_bound(_c, _gaps[a], ucb_t):.1f}" for a in _worse)
    mo.md(rf"""
    **Analogy.** An optimist rates each café by the best coffee it could plausibly serve.
    A café that you tried only once might still be great, so you go back.
    Each visit narrows the doubt. A worse café soon drops out of the race.

    **Do.** Predict first, then drag to check:

    1. Drag $t$ down to 10. Which arm has the longest orange bar?
    2. Set $c$ to 0. Does UCB still find the best arm in every run?
    3. Raise $c$ to 2. Do the worse arms get more pulls or fewer?

    **Observe.** At pull $t = {ucb_t}$ the worse arms have {_pulls} pulls. Without noise, UCB allows at most {_allowed}.
    After {HORIZON} pulls, the mean regret is {ucb_mean[-1]:.1f} for UCB and {eg_mean[-1]:.1f} for epsilon-greedy.
    In the last {LAST} pulls, {stuck_runs(ucb_actions, means1, LAST)} of {RUNS} UCB runs pulled a worse arm most often.
    For a fixed $N(a)$, $P\big(\mu_a > U(a)\big) \le t^{{-2c^2}} = {_sci(hoeffding_miss_bound(_c, ucb_t))}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the regret grouped by arm": mo.md(r"""
            Write the regret as a sum over the pulls. Then group the pulls by arm:

            $$\text{regret}_T = T\mu^* - \sum_{t=1}^{T}\mu_{a_t} = \sum_{t=1}^{T}\big(\mu^* - \mu_{a_t}\big)
              = \sum_{t=1}^{T}\Delta_{a_t} = \sum_a \Delta_a\,N_T(a).$$

            The last step adds the gap of arm $a$ once for each of its $N_T(a)$ pulls.
            The best arm has the gap 0, so its pulls add nothing.
            Lattimore and Szepesvári (2020), section 4.5, call this the regret decomposition.
            The test `test_regret_two_ways_match_a_plain_loop` checks both forms against a loop over random pulls.
            """),
            "Derivation: the floor of epsilon-greedy": mo.md(r"""
            At each pull, epsilon-greedy takes a uniformly random arm with probability $\varepsilon$.
            That arm has the expected gap $\bar\Delta = \tfrac1K \sum_a \Delta_a$. The greedy arm has a gap of 0 or more. So

            $$\mathbb{E}[\Delta_{a_t}] \ge \varepsilon\,\bar\Delta \qquad\Rightarrow\qquad
              \mathbb{E}[\text{regret}_T] \ge \varepsilon\,\bar\Delta\,T.$$

            When the greedy arm is the best arm, each pull costs exactly $\varepsilon\bar\Delta$ on average.
            For the arms of this notebook, $\bar\Delta = (0 + \Delta + 2\Delta)/3 = \Delta$.
            The test `test_eps_greedy_slope_matches_the_floor` measures the slope by Monte Carlo.
            """),
            "Derivation: the bonus is a confidence bound": mo.md(r"""
            Take $N$ rewards in $[0, 1]$ with the mean $\mu_a$ and the sample mean $Q$.
            Hoeffding's inequality (1963) bounds a sample mean that is too low:

            $$P\big(\mu_a - Q \ge w\big) \le e^{-2Nw^2}.$$

            Insert the bonus $w = c\sqrt{\ln t / N}$. Then $2Nw^2 = 2c^2 \ln t$, and

            $$P\big(\mu_a > U(a)\big) \le e^{-2c^2 \ln t} = t^{-2c^2}.$$

            A larger $c$ makes a miss rarer, and so does a later pull $t$.
            The test `test_bonus_bound_against_exact_binomial_tails` compares the bound with exact binomial sums.
            """),
            "Derivation: UCB pulls a worse arm about ln T times": mo.md(r"""
            Take exact rewards, so $Q(a) = \mu_a$ after the first pull of arm $a$.
            UCB pulls a worse, tried arm $a$ at pull $t$ only if its index beats the index of the best arm:

            $$\mu_a + c\sqrt{\ln t / N(a)} \;\ge\; \mu^* + c\sqrt{\ln t / N(a^*)} \;\ge\; \mu^*.$$

            So $c\sqrt{\ln t / N(a)} \ge \Delta_a$, which gives $N(a) \le c^2 \ln t / \Delta_a^2$ before the pull.
            The count grows only at a pull, and $\ln t \le \ln T$. So $N_T(a) \le c^2 \ln T / \Delta_a^2 + 1$.
            Insert this into the regret decomposition:

            $$\text{regret}_T \le \sum_{a:\,\Delta_a > 0} \Big(\frac{c^2 \ln T}{\Delta_a} + \Delta_a\Big).$$

            The test `test_noise_free_ucb_respects_the_pull_bound` runs UCB without noise and checks both bounds.
            The test `test_ucb_pulls_an_arm_with_the_largest_index` recomputes $U(a)$ in a plain loop at each pull.
            With noisy rewards, Auer, Cesa-Bianchi and Fischer (2002, theorem 1) prove a bound of the same $\ln T$ form for $c = \sqrt2$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _eps, _gap, _c, _T = 0.05, 0.2, 1.0, 100_000
    _means = arm_means(_gap)
    _rate = eps_greedy_floor(_eps, _means)
    _pulls = " and ".join(f"{noise_free_pull_bound(_c, d, _T):.0f}" for d in arm_gaps(_means) if d > 0)
    mo.vstack(
        [
            mo.md(rf"""
            ## 3. Teach back

            **Teach back.** A colleague runs epsilon-greedy with $\varepsilon = {_eps}$ on the arms of this notebook, with $\Delta = {_gap}$.
            The robot grasps {_T:,} times. Explain to the colleague why the regret never stops growing.
            Then explain what UCB with $c = {_c:g}$ changes. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The random pulls cost $\varepsilon\bar\Delta = {_rate:.3f}$ per grasp on average.
            After {_T:,} grasps that is at least {_rate * _T:.0f}, and this part grows in proportion to $T$.
            Without noise, UCB pulls the two worse arms at most {_pulls} times.
            So its regret without noise stays below {noise_free_regret_bound(_c, _means, _T):.0f}, and this bound grows like $\ln T$.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation of the floor.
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
