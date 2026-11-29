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
def td_target(r, gamma, v_next):
    """The one-step target r + gamma V(s'): one real reward, then the critic's guess."""
    return r + gamma * v_next


@app.function
def td_error(r, gamma, v_next, v):
    """The TD error delta = r + gamma V(s') - V(s) (Sutton and Barto, Sec. 6.1; GAE paper, Sec. 3)."""
    return td_target(r, gamma, v_next) - v


@app.function
def td_waterfall(r, gamma, v_next, v):
    """The TD error as a waterfall: start at 0, add r, add gamma V(s'), take away V(s). Rows (name, start, end)."""
    target = td_target(r, gamma, v_next)
    delta = td_error(r, gamma, v_next, v)
    return [("reward r", 0.0, r), ("+ γ·V(next)", r, target), ("− V(now)", target, delta), ("= δ", 0.0, delta)]


@app.function
def td_errors(rewards, values, last_value, gamma, dones=None):
    """TD errors of one rollout, time on the last axis. values[t] = V(s_t), last_value = V(s_T).

    dones[t] = True ends the episode after step t: then V(s_{t+1}) counts as 0, as in rl/buffers.py.
    """
    r = np.asarray(rewards, dtype=float)
    v = np.asarray(values, dtype=float)
    last = np.asarray(last_value, dtype=float)[..., None]
    v_next = np.concatenate([v[..., 1:], np.broadcast_to(last, v.shape[:-1] + (1,))], axis=-1)
    if dones is not None:
        v_next = v_next * (1.0 - np.asarray(dones, dtype=float))
    return td_error(r, gamma, v_next, v)


@app.function
def gae_weights(gamma, lam, n):
    """The weights (gamma lam)^l, l = 0 ... n-1, of the TD errors in A_t."""
    return (gamma * lam) ** np.arange(n, dtype=float)


@app.function
def weight_sum(gamma, lam):
    """Sum of all GAE weights: sum_l (gamma lam)^l = 1 / (1 - gamma lam), the look-ahead in steps."""
    return 1.0 / (1.0 - gamma * lam)


@app.function
def half_life(gamma, lam):
    """Steps after which the weight (gamma lam)^l falls to one half. 0 if gamma lam = 0."""
    x = gamma * lam
    return 0.0 if x <= 0.0 else math.log(0.5) / math.log(x)


@app.function
def gae_sum(deltas, gamma, lam):
    """A_t = sum_{l >= 0} (gamma lam)^l delta_{t+l} inside one rollout, as the explicit sum.

    GAE paper (Schulman et al. 2016), Sec. 3; PPO paper, Eq. 11. Time runs along the last axis.
    """
    d = np.asarray(deltas, dtype=float)
    n = d.shape[-1]
    w = gae_weights(gamma, lam, n)
    out = np.empty_like(d)
    for t in range(n):
        out[..., t] = d[..., t:] @ w[: n - t]
    return out


@app.function
def gae_backward(deltas, gamma, lam, dones=None):
    """The backward loop A_t = delta_t + gamma lam (1 - done_t) A_{t+1}, with A = 0 after the last step.

    RolloutBuffer.compute_returns in reinforcement_learning/rl/buffers.py runs this recursion.
    Time runs along the last axis, so one call handles many rollouts.
    """
    d = np.asarray(deltas, dtype=float)
    alive = np.ones_like(d) if dones is None else 1.0 - np.asarray(dones, dtype=float)
    out = np.empty_like(d)
    running = np.zeros(d.shape[:-1])
    for t in range(d.shape[-1] - 1, -1, -1):
        running = d[..., t] + gamma * lam * alive[..., t] * running
        out[..., t] = running
    return out


@app.function
def discounted_returns(rewards, last_value, gamma):
    """G_t = r_t + gamma r_{t+1} + ... + gamma^(T-t) V(s_T). Use last_value = 0 if the episode ended at step T-1."""
    r = np.asarray(rewards, dtype=float)
    g = np.empty_like(r)
    running = float(last_value)
    for t in range(len(r) - 1, -1, -1):
        running = r[t] + gamma * running
        g[t] = running
    return g


@app.function
def nstep_advantage(rewards, values, last_value, gamma, t, n):
    """A_t^(n) = r_t + ... + gamma^(n-1) r_{t+n-1} + gamma^n V(s_{t+n}) - V(s_t) (GAE paper, Sec. 3).

    If t + n passes the end of the rollout, the sum stops there and bootstraps with last_value.
    """
    r = np.asarray(rewards, dtype=float)
    v = np.append(np.asarray(values, dtype=float), float(last_value))
    n = min(n, len(r) - t)
    return float(sum(gamma**k * r[t + k] for k in range(n)) + gamma**n * v[t + n] - v[t])


@app.function
def demo_rollout(gamma, n=30, seed=3, target_reward=1.0, critic_share=0.5, noise=0.05):
    """A seeded toy rollout of n steps. Small noisy rewards, and target_reward at the last step.

    The episode ends after the last step. The critic knows that the small rewards have mean 0,
    but it expects only critic_share of the target reward: V(s_t) = critic_share * target_reward * gamma^(n-1-t).
    """
    rng = np.random.default_rng(seed)
    rewards = noise * rng.standard_normal(n)
    rewards[-1] += target_reward
    values = critic_share * target_reward * gamma ** np.arange(n - 1, -1, -1, dtype=float)
    dones = np.zeros(n, dtype=bool)
    dones[-1] = True
    return {"rewards": rewards, "values": values, "dones": dones, "last_value": 0.0,
            "target_reward": target_reward, "critic_share": critic_share}


@app.function
def error_parts(lam, gamma, sigma, eps):
    """Mean squared error of A_t in the two-error model, as (noise part, critic part).

    noise part  = sigma^2 / (1 - gamma^2 lam^2): TD-error noise, summed with the weights (gamma lam)^l.
    critic part = gamma^2 (1 - lam)^2 eps^2 / (1 - gamma^2 lam^2): critic errors at later states that leak in.
    """
    lam = np.asarray(lam, dtype=float)
    den = 1.0 - gamma**2 * lam**2
    noise, critic = sigma**2 / den, gamma**2 * (1.0 - lam) ** 2 * eps**2 / den
    if noise.ndim == 0:
        return float(noise), float(critic)
    return noise, critic


@app.function
def mse(lam, gamma, sigma, eps):
    """MSE(lam) = (sigma^2 + gamma^2 (1 - lam)^2 eps^2) / (1 - gamma^2 lam^2): noise part + critic part."""
    noise, critic = error_parts(lam, gamma, sigma, eps)
    return noise + critic


@app.function
def noise_ratio(sigma, eps):
    """rho = sigma^2 / eps^2: TD-error noise against critic error."""
    return sigma**2 / eps**2


@app.function
def best_lambda(gamma, sigma, eps):
    """The lambda that minimizes mse(): the root in [0, 1] of (1 - lam)(1 - gamma^2 lam) = rho lam.

    Written as 2 / (b + sqrt(b^2 - 4 gamma^2)) with b = 1 + gamma^2 + rho. This form has no cancellation.
    """
    b = 1.0 + gamma**2 + noise_ratio(sigma, eps)
    return 2.0 / (b + math.sqrt(b * b - 4.0 * gamma**2))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does the TD error δ_t measure, and what is its average?",
         "δ_t = r_t + γ V(s_{t+1}) − V(s_t): the reward plus the new guess, minus the old guess. "
         "With the true value function, its average is the advantage A(s_t, a_t)."),
        ("Write GAE as a sum and as a backward loop.",
         "Sum: A_t = Σ_l (γλ)^l δ_{t+l}. Loop: A_t = δ_t + γλ A_{t+1}, from the last step back, with A = 0 after the end."),
        ("What does GAE give for λ = 0 and for λ = 1?",
         "λ = 0: A_t = δ_t, one TD error. λ = 1: A_t = G_t − V(s_t), because the sum of discounted TD errors telescopes."),
        ("Why not always λ = 1?",
         "λ = 1 sums the noise of every later reward. A smaller λ cuts this noise, but critic errors leak in. "
         "λ trades variance against bias."),
        ("How far does GAE look ahead with the course values γ = 0.99 and λ = 0.95?",
         f"The weights (γλ)^l sum to 1/(1 − γλ) = {weight_sum(0.99, 0.95):.1f} steps. "
         f"They halve every {half_life(0.99, 0.95):.1f} steps."),
        ("What does rl/buffers.py do at an episode end?",
         "The done flag sets γ V(s_{t+1}) and γλ A_{t+1} to 0. So no credit flows across the end of an episode."),
    ]


@app.function
def test_td_error_averages_to_the_advantage():
    # A random MDP, solved exactly: V from its Bellman equation, Q from its own Bellman equation.
    rng = np.random.default_rng(11)
    n_s, n_a, gamma = 5, 3, 0.9
    p = rng.dirichlet(np.ones(n_s), size=(n_s, n_a))          # p[s, a, s']
    reward = rng.normal(size=(n_s, n_a))                        # expected reward r(s, a)
    pi = rng.dirichlet(np.ones(n_a), size=n_s)                  # pi[s, a]
    p_pi = np.einsum("sa,sat->st", pi, p)
    v = np.linalg.solve(np.eye(n_s) - gamma * p_pi, (pi * reward).sum(axis=1))
    big = np.einsum("sat,tb->satb", p, pi).reshape(n_s * n_a, n_s * n_a)
    q = np.linalg.solve(np.eye(n_s * n_a) - gamma * big, reward.reshape(-1)).reshape(n_s, n_a)
    mean_delta = td_error(reward, gamma, p @ v, v[:, None])     # delta is linear in r and V(s'): average them
    assert np.allclose(mean_delta, q - v[:, None], atol=1e-10)
    assert np.allclose((pi * mean_delta).sum(axis=1), 0.0, atol=1e-10)    # the advantage averages to 0 under pi


@app.function
def test_backward_loop_equals_the_explicit_sum():
    deltas = np.random.default_rng(1).normal(size=(3, 40))     # three rollouts at once
    for gamma, lam in [(0.99, 0.95), (0.9, 0.0), (0.8, 1.0)]:
        assert np.allclose(gae_backward(deltas, gamma, lam), gae_sum(deltas, gamma, lam), atol=1e-12)


@app.function
def test_lambda_one_gives_return_minus_value():
    rng = np.random.default_rng(3)
    r, v, last, gamma = rng.normal(size=15), rng.normal(size=15), 0.4, 0.97
    d = td_errors(r, v, last, gamma)
    brute = np.array([sum(gamma ** (k - t) * r[k] for k in range(t, 15)) + gamma ** (15 - t) * last for t in range(15)])
    assert np.allclose(discounted_returns(r, last, gamma), brute, atol=1e-12)
    assert np.allclose(gae_sum(d, gamma, 1.0), brute - v, atol=1e-12)
    assert np.allclose(gae_sum(d, gamma, 0.0), d, atol=1e-15)


@app.function
def test_gae_mixes_the_n_step_advantages():
    # GAE paper, Sec. 3: A_t = (1 - lam) sum_n lam^(n-1) A_t^(n). Here A_t^(n) comes straight from the rewards.
    rng = np.random.default_rng(4)
    steps, gamma, lam = 12, 0.95, 0.8
    r, v, last = rng.normal(size=steps), rng.normal(size=steps), -0.3
    gae = gae_sum(td_errors(r, v, last, gamma), gamma, lam)
    for t in range(steps):
        left = steps - t            # every n >= left reaches the end of the rollout and gives the same estimate
        mix = sum((1 - lam) * lam ** (n - 1) * nstep_advantage(r, v, last, gamma, t, n) for n in range(1, left))
        mix += lam ** (left - 1) * nstep_advantage(r, v, last, gamma, t, left)
        assert abs(mix - gae[t]) < 1e-12


@app.function
def test_episode_end_stops_the_credit():
    rng = np.random.default_rng(5)
    r, v, last, gamma, lam = rng.normal(size=12), rng.normal(size=12), 0.7, 0.97, 0.9
    dones = np.zeros(12, dtype=bool)
    dones[4] = True                 # the first episode ends after step 4
    joint = gae_backward(td_errors(r, v, last, gamma, dones), gamma, lam, dones)
    first = gae_sum(td_errors(r[:5], v[:5], 0.0, gamma), gamma, lam)       # after the end, V counts as 0
    second = gae_sum(td_errors(r[5:], v[5:], last, gamma), gamma, lam)
    assert np.allclose(joint, np.concatenate([first, second]), atol=1e-12)


@app.function
def test_demo_critic_misses_only_the_target_reward():
    run = demo_rollout(0.97)
    d = td_errors(run["rewards"], run["values"], run["last_value"], 0.97, run["dones"])
    assert np.allclose(d[:-1], run["rewards"][:-1], atol=1e-12)      # before the end: only the reward noise
    expected = run["critic_share"] * run["target_reward"]
    assert abs(d[-1] - (run["rewards"][-1] - expected)) < 1e-12


@app.function
def test_weights_sum_to_the_look_ahead_and_halve():
    for gamma, lam in [(0.99, 0.95), (0.9, 0.5), (0.999, 1.0)]:
        long_sum = gae_weights(gamma, lam, 200_000).sum()          # a long finite sum, term by term
        assert abs(long_sum / weight_sum(gamma, lam) - 1.0) < 1e-9
        assert abs((gamma * lam) ** half_life(gamma, lam) - 0.5) < 1e-12


@app.function
def test_error_model_matches_monte_carlo():
    # Model: the true value is 0, so the rewards are the true TD errors (noise sigma). The critic is V = e,
    # e ~ N(0, eps^2) at each state. The miss D = A_0 + e_0 leaves out the baseline term -e_0.
    # D is Gaussian, so the mean of D^2 over 20,000 runs has a relative standard error of sqrt(2 / 20000) = 1 %.
    # The 5 % tolerance is 5 standard errors: for 4 values of lambda, a random seed fails a correct formula
    # with a probability below 3e-6. After 150 steps the left-out tail is below 1e-6 of the MSE.
    rng = np.random.default_rng(2)
    runs, steps, gamma, sigma, eps = 20_000, 150, 0.95, 0.3, 0.8
    rewards = sigma * rng.standard_normal((runs, steps))
    critic = eps * rng.standard_normal((runs, steps + 1))
    deltas = td_errors(rewards, critic[:, :-1], critic[:, -1], gamma)
    for lam in (0.0, 0.5, 0.9, 1.0):
        miss = gae_backward(deltas, gamma, lam)[:, 0] + critic[:, 0]
        assert abs(np.mean(miss**2) / mse(lam, gamma, sigma, eps) - 1.0) < 0.05


@app.function
def test_error_model_matches_the_coefficient_sums():
    # No series algebra: read the coefficient of each error straight off the GAE sum.
    # A_t = sum_l w_l (delta_pi_{t+l} + gamma e_{t+l+1} - e_{t+l}), w_l = (gamma lam)^l.
    # So e_{t+m}, m >= 1, has the coefficient gamma w_{m-1} - w_m. Square and add with the variances.
    for gamma, lam, sigma, eps in [(0.99, 0.95, 0.1, 1.0), (0.9, 0.3, 0.5, 0.2), (0.97, 0.0, 0.3, 0.8), (0.95, 1.0, 0.3, 0.8)]:
        w = gae_weights(gamma, lam, 20_000)
        coef = gamma * w[:-1] - w[1:]
        explicit = sigma**2 * np.sum(w**2) + eps**2 * np.sum(coef**2)
        assert abs(explicit / mse(lam, gamma, sigma, eps) - 1.0) < 1e-9


@app.function
def test_best_lambda_beats_a_fine_grid():
    grid = np.linspace(0.0, 1.0, 200_001)
    for gamma, sigma, eps in [(0.99, 0.1, 1.0), (0.9, 0.5, 0.5), (0.999, 0.02, 1.5), (0.95, 1.0, 0.05)]:
        total = mse(grid, gamma, sigma, eps)
        star = best_lambda(gamma, sigma, eps)
        assert abs(grid[np.argmin(total)] - star) < 1e-4
        assert mse(star, gamma, sigma, eps) <= total.min() + 1e-12
        assert abs(best_lambda(gamma, 2 * sigma, 2 * eps) - star) < 1e-12    # only sigma^2 / eps^2 counts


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
    # Generalized advantage estimation

    In exercise 3, PPO trains the SO-100 arm to move its gripper to a target.
    After each rollout, PPO must judge every action: better or worse than usual?
    The advantage $\hat A_t$ answers this question. Generalized advantage estimation (GAE) builds it from rewards and critic guesses.
    One number, $\lambda$, sets how much GAE trusts the critic.

    | Where this idea lives in the repository | File |
    |---|---|
    | PPO agent of the course: it trains on $\hat A_t$ | [`reinforcement_learning/exercises/ex3_ppo.py`](../../reinforcement_learning/exercises/ex3_ppo.py) |
    | The backward GAE loop `compute_returns` | [`reinforcement_learning/rl/buffers.py`](../../reinforcement_learning/rl/buffers.py) |
    | PPO paper Eqs. 10 to 12 as reference code | [`reinforcement_learning/rl/ppo_reference.py`](../../reinforcement_learning/rl/ppo_reference.py) |
    | Test: the course GAE equals Eqs. 11 and 12 | [`reinforcement_learning/tests/test_ppo_paper.py`](../../reinforcement_learning/tests/test_ppo_paper.py) |
    | The course values of $\gamma$ and $\lambda$ | [`reinforcement_learning/exercises/ex3_ppo_config.py`](../../reinforcement_learning/exercises/ex3_ppo_config.py) |
    | PPO digest with the GAE equations | [`third_party/_digests/ppo.md`](../../third_party/_digests/ppo.md) |

    Notation: $r_t$ is the reward of step $t$, $V$ is the critic, $\gamma$ is the discount and $\lambda$ is the GAE weight.
    Sources: Schulman et al., the GAE paper (ICLR 2016, arXiv 1506.02438), Section 3. The PPO paper (arXiv 1707.06347), Eqs. 11 and 12.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The TD error: the surprise of one step

    Before a step, the critic guesses the value $V(s_t)$: the discounted sum of rewards still to come.
    The step pays the reward $r_t$ and ends in the state $s_{t+1}$. There the critic guesses $V(s_{t+1})$.
    The TD error compares the two views of the same future (Sutton and Barto, Section 6.1):
    $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$.
    A positive $\delta_t$ means that the step went better than the critic expected.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    step = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\delta_t = \note{rr}{\tangle{r}} + \note{gg}{\tangle{g}} \cdot \note{vn}{\tangle{vn}}"
                r" - \note{vv}{\tangle{v}}"
            ),
            parameters={
                "r": {"value": 0.2, "min_value": -2, "max_value": 2, "step": 0.05, "digits": 2, "color": DATA},
                "g": {"value": 0.99, "min_value": 0, "max_value": 1, "step": 0.01, "digits": 2, "color": MODEL},
                "vn": {"value": 1.6, "min_value": -3, "max_value": 3, "step": 0.05, "digits": 2, "color": STATE},
                "v": {"value": 1.5, "min_value": -3, "max_value": 3, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={
                "rr": {"text": r"$r_t$: reward of this step", "side": "top"},
                "gg": {"text": r"$\gamma$: discount", "side": "bottom"},
                "vn": {"text": r"$V(s_{t+1})$: new critic guess", "side": "top"},
                "vv": {"text": r"$V(s_t)$: old critic guess", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (step,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, step):
    _v, _v0 = step.values, step.committed_values
    delta_now = td_error(_v["r"], _v["g"], _v["vn"], _v["v"])
    _rows = [
        {"term": _name, "start": float(_a), "end": float(_b), "top": float(max(_a, _b)),
         "label": f"{_b:.2f}" if _name == "= δ" else f"{_b - _a:+.2f}", "op": 0.45 if _name == "− V(now)" else 0.9}
        for _name, _a, _b in td_waterfall(_v["r"], _v["g"], _v["vn"], _v["v"])
    ]
    _before = [{"term": _name, "start": float(_a), "end": float(_b)}
               for _name, _a, _b in td_waterfall(_v0["r"], _v0["g"], _v0["vn"], _v0["v"]) if _name == "= δ"]
    _ends = [0.0, _before[0]["end"]] + [_x for _row in _rows for _x in (_row["start"], _row["end"])]
    _span = max(max(_ends) - min(_ends), 0.5)
    td_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            style: { fontSize: "12px" },
            x: { domain: terms, label: null },
            y: { grid: true, label: "value", domain: [lo, hi] },
            color: { domain: terms, range: ["#147a68", "#246bce", "#246bce", "#b45b1b"] },
            marks: [
                Plot.ruleY([0]),
                Plot.barY(rows, { x: "term", y1: "start", y2: "end", fill: "term", fillOpacity: d => d.op }),
                Plot.barY(before, { x: "term", y1: "start", y2: "end", fill: "none", stroke: "#888888",
                                    strokeDasharray: "4,4", strokeWidth: 1.5 }),
                Plot.text(rows, { x: "term", y: "top", text: "label", dy: -9, fontSize: 12 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "terms": [_row["term"] for _row in _rows],
                   "lo": min(_ends) - 0.1 * _span, "hi": max(_ends) + 0.2 * _span},
        width=520,
        height=280,
    )
    mo.vstack(
        [
            step,
            td_plot,
            mo.md(
                rf"""
                $\delta_t = r_t + \gamma V(s_{{t+1}}) - V(s_t) = {delta_now:.3f}$.
                Teal: the reward. Blue: the new guess (dark) and the old guess (light). Orange: the TD error $\delta_t$.
                The dashed gray box is $\delta_t$ before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (delta_now,)


@app.cell(hide_code=True)
def _(delta_now, mo, step):
    _v = step.values
    _zero_at = td_target(_v["r"], _v["g"], _v["vn"])
    _slope = td_error(_v["r"], _v["g"], _v["vn"] + 1.0, _v["v"]) - delta_now
    # Below half of the last shown digit, the step counts as expected (float sums leave about 1e-16).
    _verdict = "exactly as" if abs(delta_now) < 5e-4 else ("better than" if delta_now > 0 else "worse than")
    mo.md(rf"""
    **Analogy.** Before a drive, the navigation app predicts the total travel time.
    After the first stretch, add the minutes you drove to the new remaining time.
    Compare that sum with the first prediction. The difference is the surprise of that stretch.

    **Do.** Predict first, then drag to check:

    1. Set $\gamma$ to 0. Which bar disappears, and what does $\delta_t$ compare then?
    2. Find the $V(s_t)$ that makes $\delta_t = 0$. Predict it first.
    3. Raise $V(s_{{t+1}})$ by 1. By how much does $\delta_t$ grow?

    **Observe.** Now $\delta_t = {delta_now:.3f}$: the step went {_verdict} the critic expected.
    $\delta_t = 0$ needs $V(s_t) = r_t + \gamma V(s_{{t+1}}) = {_zero_at:.3f}$.
    One more unit of $V(s_{{t+1}})$ adds ${_slope:.2f}$ to $\delta_t$: exactly $\gamma$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _run = demo_rollout(0.99)
    mo.md(rf"""
    ## 2. GAE: a discounted sum of surprises

    One TD error trusts the critic after a single real reward. GAE also adds the later TD errors, with fading weights:
    $\hat A_t = \sum_{{l \ge 0}} (\gamma\lambda)^l\, \delta_{{t+l}}$ (GAE paper, Section 3; PPO paper, Eq. 11).
    For $\lambda = 0$ only $\delta_t$ is left. For $\lambda = 1$ the critic guesses in the middle cancel: $\hat A_t = G_t - V(s_t)$.
    Here $G_t = r_t + \gamma r_{{t+1}} + \gamma^2 r_{{t+2}} + \dots$ is the return.

    The toy rollout below has {len(_run["rewards"])} steps. At the last step the gripper reaches the target.
    This step pays the reward {_run["target_reward"]:.0f}, and the episode ends.
    The critic expects only {_run["critic_share"]:.0%} of this reward. Small noisy rewards come at every step.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    blend = mo.ui.anywidget(
        TangleLatex(
            latex=r"\hat A_t = \sum_{l \ge 0} \big(\note{gg}{\tangle{g}} \cdot \note{ll}{\tangle{lam}}\big)^l \, \delta_{t+l}",
            parameters={
                "g": {"value": 0.99, "min_value": 0.5, "max_value": 0.999, "step": 0.001, "digits": 3,
                      "pixels_per_step": 2, "color": MODEL},
                "lam": {"value": 0.95, "min_value": 0, "max_value": 1, "step": 0.01, "digits": 2,
                        "pixels_per_step": 4, "color": WEIGHT},
            },
            notes={
                "gg": {"text": r"$\gamma$: discount of future rewards", "side": "top"},
                "ll": {"text": r"$\lambda$: mixes TD error and return", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (blend,)


@app.cell(hide_code=True)
def _(ObservablePlot, blend, mo):
    _g, _lam = blend.values["g"], blend.values["lam"]
    _g0, _lam0 = blend.committed_values["g"], blend.committed_values["lam"]
    rollout = demo_rollout(_g)
    _n = len(rollout["rewards"])
    deltas_now = td_errors(rollout["rewards"], rollout["values"], rollout["last_value"], _g, rollout["dones"])
    adv_now = gae_sum(deltas_now, _g, _lam)
    adv_mc = discounted_returns(rollout["rewards"], rollout["last_value"], _g) - rollout["values"]
    _run0 = demo_rollout(_g0)
    _adv0 = gae_sum(td_errors(_run0["rewards"], _run0["values"], _run0["last_value"], _g0, _run0["dones"]), _g0, _lam0)

    _weights = [{"l": _l, "w": float(_x)} for _l, _x in enumerate(gae_weights(_g, _lam, _n))]
    _weights0 = [{"l": _l, "w": float(_x)} for _l, _x in enumerate(gae_weights(_g0, _lam0, _n))]
    _discount = [{"l": _l, "w": float(_x)} for _l, _x in enumerate(gae_weights(_g, 1.0, _n))]
    weight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 42,
            style: { fontSize: "12px" },
            x: { label: "l: steps ahead", labelAnchor: "center" },
            y: { domain: [0, 1], grid: true, label: "weight of the TD error" },
            marks: [
                Plot.line(discount, { x: "l", y: "w", stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(before, { x: "l", y: "w", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "l", y: "w", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(rows, { x: "l", y: "w", fill: "#a23b78", r: 2.5 }),
            ],
        })
        """,
        variables={"rows": _weights, "before": _weights0, "discount": _discount},
        width=340,
        height=280,
    )

    _names = ["λ = 0: one TD error", f"your λ = {_lam:.2f}", "λ = 1: return − value"]
    _curves = []
    for _name, _a in zip(_names, [deltas_now, adv_now, adv_mc]):
        _curves += [{"t": _t, "a": float(_x), "curve": _name} for _t, _x in enumerate(_a)]
    adv_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 42,
            style: { fontSize: "12px" },
            color: { legend: true, domain: names, range: ["#b45b1b", "#a23b78", "#147a68"] },
            x: { label: "step t", labelAnchor: "center" },
            y: { grid: true, label: "advantage estimate" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "t", y: "a", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curves.filter(d => d.curve !== names[1]), { x: "t", y: "a", stroke: "curve", strokeWidth: 1.5 }),
                Plot.line(curves.filter(d => d.curve === names[1]), { x: "t", y: "a", stroke: "curve", strokeWidth: 2.5 }),
                Plot.dot(curves.filter(d => d.curve === names[1]), { x: "t", y: "a", fill: "curve", r: 2.5 }),
            ],
        })
        """,
        variables={"curves": _curves, "names": _names,
                   "before": [{"t": _t, "a": float(_x)} for _t, _x in enumerate(_adv0)]},
        width=420,
        height=280,
    )
    _half = half_life(_g, _lam)
    _fade = f"halve every ${_half:.1f}$ steps" if _half > 0 else "drop to 0 after the first one"
    mo.vstack(
        [
            blend,
            mo.hstack([weight_plot, adv_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the weight $(\gamma\lambda)^l$ of the TD error $l$ steps ahead (magenta), and $\gamma^l$ for $\lambda = 1$ (violet).
                The weights sum to $1/(1-\gamma\lambda) = {weight_sum(_g, _lam):.1f}$ and {_fade}.
                Right: $\hat A_t$ along the rollout for $\lambda = 0$ (orange), your $\lambda$ (magenta) and $\lambda = 1$ (teal).
                Dashed gray: the magenta curves before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return adv_mc, adv_now, deltas_now, rollout


@app.cell(hide_code=True)
def _(adv_mc, adv_now, blend, deltas_now, mo, rollout):
    _g, _lam = blend.values["g"], blend.values["lam"]
    _n = len(rollout["rewards"])
    _reach = gae_weights(_g, _lam, _n)[-1]
    _loop = gae_backward(deltas_now, _g, _lam, rollout["dones"])
    mo.md(rf"""
    **Analogy.** A football team scores a goal. The last pass gets the most credit, and earlier passes get less.
    $\lambda$ sets how fast the credit fades as you look back in time.

    **Do.** Predict first, then drag to check:

    1. Set $\lambda$ to 0. Which curve does the magenta curve cover now?
    2. Set $\lambda$ to 1. Which curve does it cover now?
    3. Keep $\lambda = 1$ and lower $\gamma$. Does step 0 still get credit for the target?

    **Observe.** The surprise at the last step reaches step 0 with the weight $(\gamma\lambda)^{{{_n - 1}}} = {_reach:.4f}$.
    At step 0: $\hat A_0 = {adv_now[0]:.3f}$, $\delta_0 = {deltas_now[0]:.3f}$ and $G_0 - V(s_0) = {adv_mc[0]:.3f}$.
    The backward loop, as in `rl/buffers.py`, gives the same $\hat A_0$ in one pass: ${_loop[0]:.3f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Why not always λ = 1: noise against critic error

    Two errors pull $\lambda$ in opposite directions. Each later TD error adds the noise of one more reward.
    So a large $\lambda$ sums much noise. A small $\lambda$ leans on the critic, so critic errors leak in.
    A simple model of our own puts both parts in one formula. The TD errors of the true value function carry noise with variance $\sigma^2$.
    The critic misses each new state by an independent error with variance $\varepsilon^2$.
    Then the mean squared error (MSE) of $\hat A_t$ is the formula below. The derivation is at the end.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    tradeoff = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\text{MSE}(\note{ll}{\tangle{lam}}) = \frac{\note{ss}{\tangle{sig}}^2"
                r" + \tangle{g}^2 \cdot (1 - \tangle{lam})^2 \cdot \note{ee}{\tangle{eps}}^2}"
                r"{1 - \note{gg}{\tangle{g}}^2 \cdot \tangle{lam}^2}"
            ),
            parameters={
                "lam": {"value": 0.95, "min_value": 0, "max_value": 1, "step": 0.01, "digits": 2,
                        "pixels_per_step": 4, "color": WEIGHT},
                "sig": {"value": 0.1, "min_value": 0.01, "max_value": 2, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "g": {"value": 0.99, "min_value": 0.5, "max_value": 0.999, "step": 0.001, "digits": 3,
                      "pixels_per_step": 2, "color": MODEL},
                "eps": {"value": 1.0, "min_value": 0.01, "max_value": 2, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "ll": {"text": r"$\lambda$: your GAE weight", "side": "bottom"},
                "ss": {"text": r"$\sigma$: noise of one TD error", "side": "top"},
                "gg": {"text": r"$\gamma$: discount", "side": "bottom"},
                "ee": {"text": r"$\varepsilon$: critic error at a new state", "side": "top"},
            },
            theme="light",
        )
    )
    return (tradeoff,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tradeoff):
    _v, _v0 = tradeoff.values, tradeoff.committed_values
    _grid = np.linspace(0.0, 1.0, 201)
    _noise, _critic = error_parts(_grid, _v["g"], _v["sig"], _v["eps"])
    _total = mse(_grid, _v["g"], _v["sig"], _v["eps"])
    _total0 = mse(_grid, _v0["g"], _v0["sig"], _v0["eps"])
    lam_star = best_lambda(_v["g"], _v["sig"], _v["eps"])
    mse_star = mse(lam_star, _v["g"], _v["sig"], _v["eps"])
    noise_now, critic_now = error_parts(_v["lam"], _v["g"], _v["sig"], _v["eps"])
    mse_now = mse(_v["lam"], _v["g"], _v["sig"], _v["eps"])
    _rows = [{"lam": float(_l), "noise": float(_a), "critic": float(_b), "total": float(_c)}
             for _l, _a, _b, _c in zip(_grid, _noise, _critic, _total)]
    _before = [{"lam": float(_l), "total": float(_c)} for _l, _c in zip(_grid, _total0)]
    tradeoff_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 42,
            style: { fontSize: "12px" },
            x: { domain: [0, 1], label: "λ", labelAnchor: "center" },
            y: { type: "log", domain: [lo, hi], grid: true, ticks: 5, tickFormat: "~g",
                 label: "mean squared error of Â (log scale)" },
            marks: [
                Plot.line(rows, { x: "lam", y: "noise", stroke: "#b45b1b", strokeWidth: 2, clip: true }),
                Plot.line(rows.filter(d => d.critic > 0), { x: "lam", y: "critic", stroke: "#b45b1b", strokeWidth: 2,
                                                            strokeDasharray: "1,4", strokeLinecap: "round", clip: true }),
                Plot.line(before, { x: "lam", y: "total", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "lam", y: "total", stroke: "#222222", strokeWidth: 2.5, clip: true }),
                Plot.ruleX([now.lam], { stroke: "#a23b78", strokeWidth: 1.5 }),
                Plot.dot([now], { x: "lam", y: "y", fill: "#a23b78", r: 5 }),
                Plot.dot([star], { x: "lam", y: "y", fill: "#222222", r: 5 }),
                Plot.text([star], { x: "lam", y: "y", text: d => "λ*", dy: -13, fontSize: 13 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before,
                   "now": {"lam": float(_v["lam"]), "y": float(mse_now)},
                   "star": {"lam": float(lam_star), "y": float(mse_star)},
                   "lo": float(_total.min()) / 10.0, "hi": float(_total.max()) * 1.5},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            tradeoff,
            tradeoff_plot,
            mo.md(
                rf"""
                Best weight: $\lambda^* = {lam_star:.3f}$, with $\text{{MSE}} = {mse_star:.4f}$.
                Your $\lambda = {_v["lam"]:.2f}$ gives $\text{{MSE}} = {mse_now:.4f}$:
                the noise part is ${noise_now:.4f}$ and the critic part is ${critic_now:.4f}$.
                Orange solid: the noise part. Orange dotted: the critic part. Black: their sum, the MSE.
                Magenta: your $\lambda$. Black dot: $\lambda^*$. Dashed gray: the MSE before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return lam_star, mse_now, mse_star


@app.cell(hide_code=True)
def _(lam_star, mo, mse_now, mse_star, tradeoff):
    _v = tradeoff.values
    _mse0 = mse(0.0, _v["g"], _v["sig"], _v["eps"])
    _mse1 = mse(1.0, _v["g"], _v["sig"], _v["eps"])
    mo.md(rf"""
    **Analogy.** To judge a chess move, you can ask a coach, or you can play the game to the end.
    The coach answers at once but can be wrong. The end result depends on every later move, so it scatters.
    $\lambda$ sets how far you play before you trust the coach.

    **Do.** Predict first, then drag to check:

    1. Drag $\varepsilon$ down to 0.01, an almost perfect critic. Where does $\lambda^*$ go?
    2. Drag $\sigma$ down to 0.01, rewards almost without noise. Where does $\lambda^*$ go now?
    3. Double $\sigma$ and double $\varepsilon$. Does $\lambda^*$ move?

    **Observe.** $\lambda^* = {lam_star:.3f}$ depends only on $\gamma$ and the ratio $\sigma^2/\varepsilon^2$, now ${noise_ratio(_v["sig"], _v["eps"]):.4f}$.
    Your $\lambda$ costs ${mse_now / mse_star:.2f}$ times the best MSE.
    At $\lambda = 0$ the MSE is ${_mse0:.4f}$. At $\lambda = 1$ it is ${_mse1:.4f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the TD error averages to the advantage": mo.md(r"""
            Fix $s_t$ and $a_t$, and take the true value function $V^\pi$. Average over the reward and the next state:

            $$\mathbb{E}[\delta_t \mid s_t, a_t] = \mathbb{E}[r_t + \gamma V^\pi(s_{t+1}) \mid s_t, a_t] - V^\pi(s_t)
              = Q^\pi(s_t, a_t) - V^\pi(s_t) = A^\pi(s_t, a_t).$$

            The middle step is the Bellman equation of $Q^\pi$. So one TD error estimates the advantage, if the critic is right.
            A critic error $e = V - V^\pi$ shifts this average by $\gamma\,\mathbb{E}[e(s_{t+1}) \mid s_t, a_t] - e(s_t)$.
            The test `test_td_error_averages_to_the_advantage` solves a random MDP exactly and checks the identity.
            """),
            "Derivation: the sum telescopes": mo.md(r"""
            Add the first $n$ TD errors with the weights $\gamma^l$.
            Each inner guess $V(s_{t+l})$ with $0 < l < n$ appears twice, with opposite signs:

            $$\sum_{l=0}^{n-1} \gamma^l \delta_{t+l} = r_t + \gamma r_{t+1} + \dots + \gamma^{n-1} r_{t+n-1} + \gamma^n V(s_{t+n}) - V(s_t)
              = \hat A_t^{(n)}.$$

            $\hat A_t^{(n)}$ is the $n$-step advantage: $n$ real rewards, then the critic. For large $n$ it becomes $G_t - V(s_t)$.
            GAE averages all $n$-step advantages with the weights $(1-\lambda)\lambda^{n-1}$, which sum to 1:

            $$(1-\lambda) \sum_{n \ge 1} \lambda^{n-1} \hat A_t^{(n)} = \sum_{l \ge 0} (\gamma\lambda)^l \delta_{t+l}.$$

            Swap the two sums. $\delta_{t+l}$ sits in every $\hat A_t^{(n)}$ with $n > l$, each time with the weight $\gamma^l$.
            So its total weight is $\gamma^l (1-\lambda) \sum_{n > l} \lambda^{n-1} = (\gamma\lambda)^l$.
            Tests: `test_lambda_one_gives_return_minus_value` and `test_gae_mixes_the_n_step_advantages`.
            """),
            "Derivation: the backward loop and episode ends": mo.md(r"""
            Split the first term off the sum:
            $\hat A_t = \delta_t + \gamma\lambda \sum_{l \ge 0} (\gamma\lambda)^l \delta_{t+1+l} = \delta_t + \gamma\lambda\, \hat A_{t+1}$.
            One pass from the last step back to the first gives all advantages in $O(T)$ time.
            `RolloutBuffer.compute_returns` in `rl/buffers.py` runs this loop.
            At an episode end it multiplies $\gamma V(s_{t+1})$ and $\gamma\lambda \hat A_{t+1}$ by $1 - \text{done}_t = 0$.
            So no credit flows from one episode into the episode before it.
            The loop also stores $\hat A_t + V(s_t)$, the $\lambda$-return, as the target of the critic.
            Tests: `test_backward_loop_equals_the_explicit_sum` and `test_episode_end_stops_the_credit`.
            """),
            "Derivation: noise part, critic part and the best λ": mo.md(r"""
            Write the critic as $V = V^\pi + e$ with $e_k = e(s_k)$. Then $\delta_k = \delta^\pi_k + \gamma e_{k+1} - e_k$.
            Regroup the sum by the critic errors:

            $$\hat A_t = \sum_{l \ge 0} (\gamma\lambda)^l \delta^\pi_{t+l} \;-\; e_t \;+\; (1-\lambda) \sum_{m \ge 1} \gamma^m \lambda^{m-1} e_{t+m}.$$

            The term $-e_t$ does not depend on the action. It acts as a baseline and adds no bias to the policy gradient.
            So the miss that counts is $D_t = \hat A_t - A^\pi(s_t, a_t) + e_t$, and $\text{MSE} = \mathbb{E}[D_t^2]$.
            Given the past, each later true TD error has mean 0. So $\delta^\pi_t - A^\pi$ and all later ones are uncorrelated.
            The model adds two assumptions. Each true TD error has the noise variance $\sigma^2$.
            The critic errors $e_{t+m}$ have mean 0 and variance $\varepsilon^2$. They are independent of each other and of the rewards.
            Two geometric series then give

            $$\text{MSE}(\lambda) = \sigma^2 \sum_{l \ge 0} (\gamma\lambda)^{2l} + \varepsilon^2 (1-\lambda)^2 \sum_{m \ge 1} \gamma^{2m} \lambda^{2m-2}
              = \frac{\sigma^2 + \gamma^2 (1-\lambda)^2 \varepsilon^2}{1 - \gamma^2 \lambda^2}.$$

            Set the derivative to zero. With $\rho = \sigma^2/\varepsilon^2$ the condition is $(1-\lambda)(1-\gamma^2\lambda) = \rho\,\lambda$.
            Its root in $[0, 1]$ is

            $$\lambda^* = \frac{2}{b + \sqrt{b^2 - 4\gamma^2}}, \qquad b = 1 + \gamma^2 + \rho.$$

            For one fixed critic, the critic part acts as a bias. The GAE paper says it this way: $\lambda < 1$ adds bias when $V$ is wrong.
            Tests: `test_error_model_matches_monte_carlo`, `test_error_model_matches_the_coefficient_sums`
            and `test_best_lambda_beats_a_fine_grid`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** Explain to a friend why GAE with $\lambda = 1$ stays unbiased with a wrong critic, but $\lambda = 0$ does not.
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            With $\lambda = 1$ the sum telescopes to $\hat A_t = G_t - V(s_t)$.
            The critic enters only as $V(s_t)$, and $V(s_t)$ does not depend on the action.
            So a wrong critic shifts all actions in $s_t$ alike. The policy gradient gets no bias.
            With $\lambda = 0$, $\hat A_t = \delta_t$ contains $\gamma V(s_{t+1})$, and the next state depends on the action.
            So a critic error at $s_{t+1}$ favors some actions over others.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation "the sum telescopes".
            Then read Section 3 of the GAE paper, or Sutton and Barto, Section 12.1 on the $\lambda$-return.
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
