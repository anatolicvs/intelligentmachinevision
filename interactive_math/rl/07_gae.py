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
def course_values():
    """gamma and lambda of exercise 3: reinforcement_learning/exercises/ex3_ppo_config.py, lines 8 and 9."""
    return 0.99, 0.95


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
def weight_sum(gamma, lam, n=None):
    """Sum of the GAE weights (gamma lam)^l, for gamma lam < 1.

    n=None: all l >= 0, so 1 / (1 - gamma lam), the look-ahead in steps.
    n given: only l = 0 ... n-1, so (1 - (gamma lam)^n) / (1 - gamma lam). A_0 of a rollout of n steps uses only these.
    """
    x = gamma * lam
    return 1.0 / (1.0 - x) if n is None else (1.0 - x**n) / (1.0 - x)


@app.function
def half_life(gamma, lam):
    """Steps after which the weight (gamma lam)^l falls to one half. 0 if gamma lam = 0."""
    x = gamma * lam
    return 0.0 if x <= 0.0 else math.log(0.5) / math.log(x)


@app.function
def gae_sum(deltas, gamma, lam):
    """A_t = sum_{l >= 0} (gamma lam)^l delta_{t+l} inside one rollout, as the explicit sum.

    GAE paper (Schulman et al. 2016), Sec. 3, Eq. 16; PPO paper, Eq. 11. Time runs along the last axis.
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
    """A_t^(n) = r_t + ... + gamma^(n-1) r_{t+n-1} + gamma^n V(s_{t+n}) - V(s_t) (GAE paper, Eq. 14).

    If t + n passes the end of the rollout, the sum stops there and bootstraps with last_value.
    """
    r = np.asarray(rewards, dtype=float)
    v = np.append(np.asarray(values, dtype=float), float(last_value))
    n = min(n, len(r) - t)
    return float(sum(gamma**k * r[t + k] for k in range(n)) + gamma**n * v[t + n] - v[t])


@app.function
def demo_rollout(gamma, n=30, seed=3, target_reward=1.0, critic_share=0.5, noise=0.05):
    """A seeded toy rollout of n steps with a sparse reward: small noisy rewards, and target_reward at the last step.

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
    """Mean squared error of A_t + e(s_t) in the two-error model, as (noise part, critic part).

    A_t + e(s_t) is A_t without its baseline term -e(s_t), which does not depend on the action.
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
    """MSE(lam) of A_t + e(s_t) = (sigma^2 + gamma^2 (1 - lam)^2 eps^2) / (1 - gamma^2 lam^2): noise part + critic part."""
    noise, critic = error_parts(lam, gamma, sigma, eps)
    return noise + critic


@app.function
def full_mse(lam, gamma, sigma, eps):
    """MSE of A_t itself, with its baseline term -e(s_t): mse() + eps^2. The extra eps^2 is the same for every lambda."""
    return mse(lam, gamma, sigma, eps) + eps**2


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
def tex_fixed(x, digits=3, sign=False):
    """x with a fixed number of decimals, as text. A tiny negative x shows as 0.000, never as -0.000."""
    return f"{round(float(x), digits) + 0.0:{'+' if sign else ''}.{digits}f}"


@app.function
def tex_number(x, sig=3):
    """x with sig significant digits, as LaTeX text: 0.0952, 1.11 or 2.50 \\times 10^{-5}. Never -0."""
    text = f"{float(x) + 0.0:#.{sig}g}"
    mantissa, _, exponent = text.partition("e")
    mantissa = mantissa.rstrip(".")
    return mantissa + (rf" \times 10^{{{int(exponent)}}}" if exponent else "")


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    gamma, lam = course_values()
    return [
        ("What does the TD error $\\delta_{t}$ measure, and what is its average?",
         "$\\delta_{t}$ = $r_{t}$ + γ V($s_{t+1}$) − V($s_{t}$): the reward plus the discounted new guess, minus the old guess. "
         "With the true value function, its average is the advantage A($s_{t}$, $a_{t}$)."),
        ("Write GAE as a sum and as a backward loop.",
         "Sum: $A_{t}$ = $\\Sigma_{l}$ (γλ)${}^{l}$ $\\delta_{t+l}$. Loop: $A_{t}$ = $\\delta_{t}$ + γλ $A_{t+1}$, from the last step back, with A = 0 after the end."),
        ("What does GAE give for λ = 0 and for λ = 1?",
         "λ = 0: $A_{t}$ = $\\delta_{t}$, one TD error. λ = 1: $A_{t}$ = $G_{t}$ − V($s_{t}$), because the sum of discounted TD errors telescopes."),
        ("Why not always λ = 1?",
         "λ = 1 sums the noise of every later TD error. A smaller λ cuts this noise, but critic errors leak in. "
         "λ trades variance against bias."),
        (f"How far does GAE look ahead with the course values γ = {gamma} and λ = {lam}?",
         f"The weights (γλ)^l sum to 1/(1 − γλ) = {weight_sum(gamma, lam):.1f} steps. "
         f"They halve every {half_life(gamma, lam):.1f} steps."),
        ("What does rl/buffers.py do at an episode end, and what happens at a time limit?",
         "The done flag sets γ V($s_{t+1}$) and γλ $A_{t+1}$ to 0. So no credit flows across the end of an episode. "
         "A time limit is not a true end: scripts/train_ppo.py first adds γ V($s_{t+1}$) to the reward."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Value: expected discounted future reward",
         r"The value $V(s)$ of a policy is the expected discounted sum of rewards from state $s$ on."),
        ("T2", "Advantage: Q minus V",
         r"The advantage of action $a$ in state $s$ is $A(s, a) = Q(s, a) - V(s)$: action value minus state value."),
        ("T3", "Geometric series has a finite sum",
         r"For $0 \le x < 1$, the sum $1 + x + x^2 + \dots$ equals $1/(1-x)$."),
        ("T4", "Independent variances add, weights squared",
         "The variance of a weighted sum of independent random variables is the sum of their variances times the squared weights."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("D", "TD error estimates the advantage", ["T1", "T2"]),
        ("G", "GAE: fading sum of TD errors", ["D", "T3"]),
        ("E", "Sum telescopes at lambda one", ["G"]),
        ("M", "Noise part against critic part", ["G", "T3", "T4"]),
        ("L", "Best lambda balances both errors", ["E", "M"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "The rewards 1, 0 and 2 follow, then the episode ends. With γ = 0.5, what is the return from the first step?",
         "1.5", ["3.0", "2.0"],
         r"$G = 1 + 0.5 \cdot 0 + 0.5^2 \cdot 2 = 1.5$. The answer 3.0 ignores the discount. "
         "The answer 2.0 discounts the last reward only once. "
         "If this was new, read [MDPs and the Bellman equation](01_mdp_bellman.py), section 2."),
        ("footing", "TD(0) moves the guess V(s) toward a target after each step. Which target?",
         "r + γ V(s')", ["The full return G", "V(s') alone"],
         "TD(0) uses one real reward, then the next guess. The full return is the Monte Carlo target. "
         "V(s') alone forgets the reward of the step. "
         "If this was new, read [TD learning](04_td_learning.py), section 1."),
        ("footing", "A policy-gradient estimate uses G - b(s), with a baseline b(s) that ignores the action. "
                    "What does b(s) do to its mean?",
         "It leaves the mean unchanged", ["It lowers the mean by b(s)", "It adds a bias that grows with b(s)"],
         "The score of the policy has the mean zero, so b(s) times the score adds nothing on average. "
         "The baseline changes only the spread. "
         "If this was new, read [Policy gradient](06_policy_gradient.py), section 2."),
        (1, "r = 0.2, γ = 0.99, V(next) = 1.6 and V(now) = 1.5. What is the TD error?",
         "0.284", ["0.300", "1.784"],
         r"$\delta_t = 0.2 + 0.99 \cdot 1.6 - 1.5 = 0.284$. The answer 0.300 drops the discount of the new guess. "
         "The answer 1.784 forgets to subtract the old guess."),
        (1, "The critic is exact. What is the mean of the TD error, given the state and the action?",
         "The advantage of the action", ["Zero for every action", "The value of the state"],
         r"Given $s_t$ and $a_t$, the mean of $r_t + \gamma V(s_{t+1})$ is $Q(s_t, a_t)$ (T1). "
         r"Subtract $V(s_t)$: the mean is the advantage (T2). "
         "'Zero for every action' holds only for the average over the actions of the policy."),
        (2, "γ = 0.99 and λ = 0.95, the course values. What do all GAE weights sum to?",
         "16.8", ["100.0", "20.0"],
         r"The weights $(\gamma\lambda)^l$ form a geometric series (T3): $1/(1 - 0.99 \cdot 0.95) = 16.8$ steps. "
         r"The answer 100 is $1/(1-\gamma)$: it forgets the fade of $\lambda$. The answer 20 is $1/(1-\lambda)$: it forgets $\gamma$."),
        (2, "You set λ = 1. What does the GAE estimate become?",
         "The return minus the value guess", ["The TD error of step t alone", "The return alone, with no value guess"],
         r"At $\lambda = 1$ the weights are $\gamma^l$, and every inner guess $V(s_{t+l})$ cancels. What stays is $G_t - V(s_t)$. "
         r"The first guess $V(s_t)$ has no partner, so it stays. The TD error alone is the case $\lambda = 0$."),
        (3, "σ = 0.1 and γ = 0.99. The critic error ε drops from 1.0 to 0.01. Where does the best λ go?",
         "Down to about 0.01", ["Up to about 1.00", "It stays at 0.91"],
         r"$\lambda^*$ depends only on $\gamma$ and $\rho = \sigma^2/\varepsilon^2$. Here $\rho$ grows from 0.01 to 100, "
         r"and $\lambda^*$ falls from 0.91 to 0.01. An almost exact critic leaks almost no error, so trusting it early is cheap. "
         r"'Up to 1' takes $\lambda = 1$ as the safe choice in every case."),
        (3, "You double both σ and ε. What happens to the best λ?",
         "It stays at 0.91", ["It moves toward 1", "It moves toward 0"],
         r"Only $\gamma$ and the ratio $\sigma^2/\varepsilon^2$ enter $\lambda^*$. Doubling both keeps the ratio. "
         "More noise pushes toward 0, a worse critic pushes toward 1, and here the two pushes cancel."),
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
    # GAE paper, Eq. 16: A_t = (1 - lam) sum_n lam^(n-1) A_t^(n). Here A_t^(n) comes straight from the rewards.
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
def test_time_out_bootstrap_equals_a_cut_rollout():
    # scripts/train_ppo.py, lines 124 to 128: at a time-out, reward += gamma V(s_{t+1}) and done = True.
    # The GAE of that episode must equal the GAE of a rollout that stops there and bootstraps with V(s_{t+1}).
    rng = np.random.default_rng(6)
    r, v, gamma, lam = rng.normal(size=10), rng.normal(size=10), 0.97, 0.9
    v_after, last = 0.8, -0.2       # critic guess after the time-out; V(s_T) at the end of the buffer
    dones = np.zeros(10, dtype=bool)
    dones[3] = True                 # time-out after step 3; a new episode starts at step 4
    r_buffer = r.copy()
    r_buffer[3] += gamma * v_after
    joint = gae_backward(td_errors(r_buffer, v, last, gamma, dones), gamma, lam, dones)
    cut = gae_sum(td_errors(r[:4], v[:4], v_after, gamma), gamma, lam)
    assert np.allclose(joint[:4], cut, atol=1e-12)


@app.function
def test_lambda_one_is_unbiased_only_to_the_episode_end():
    # One decision at s_0: action 1 with probability p, else action 0. Each action starts its own chain of states.
    # The rewards are fixed, so the average over the two actions is exact: this test has no random failure.
    # The score of the logit is 1 - p for action 1 and -p for action 0. So an estimate A gives the policy gradient
    # p (1 - p) (A(1) - A(0)), and the true policy gradient is p (1 - p) (Q_1 - Q_0).
    rng = np.random.default_rng(8)
    gamma, p, steps = 0.9, 0.3, 6
    for end in (True, False):       # the rollout reaches the episode end, or it stops (is cut) after `steps`
        rewards = rng.normal(size=(2, steps))
        tail = np.zeros(2) if end else rng.normal(size=2)              # true value at the cut, 0 after the end
        err = rng.normal(size=(2, steps + 1))                          # critic error at each state of each chain
        true_v = np.array([discounted_returns(rewards[a], tail[a], gamma) for a in (0, 1)])
        q = true_v[:, 0]                                               # Q(s_0, a): the true return of chain a
        v0 = p * q[1] + (1 - p) * q[0] + err[0, 0]                     # one critic guess V(s_0) for both actions
        dones = np.zeros(steps, dtype=bool)
        dones[-1] = end
        for lam in (0.0, 1.0):
            adv = [gae_sum(td_errors(rewards[a], np.append(v0, true_v[a, 1:] + err[a, 1:steps]),
                                     tail[a] + err[a, steps], gamma, dones), gamma, lam)[0] for a in (0, 1)]
            bias = p * (1 - p) * ((adv[1] - adv[0]) - (q[1] - q[0]))
            if lam == 0.0:
                expected = p * (1 - p) * gamma * (err[1, 1] - err[0, 1])     # the critic error at s_1 leaks in
            else:
                expected = 0.0 if end else p * (1 - p) * gamma**steps * (err[1, steps] - err[0, steps])
            assert abs(bias - expected) < 1e-12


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
        short_sum = gae_weights(gamma, lam, 30).sum()               # the 30 weights of one rollout, term by term
        assert abs(short_sum / weight_sum(gamma, lam, 30) - 1.0) < 1e-12
        assert abs((gamma * lam) ** half_life(gamma, lam) - 0.5) < 1e-12


@app.function
def test_error_model_matches_monte_carlo():
    # Model: the true value is 0, so the rewards are the true TD errors (noise sigma). The critic is V = e,
    # e ~ N(0, eps^2) at each state. The miss D = A_0 + e_0 leaves out the baseline term -e_0. A_0 itself keeps it.
    # D and A_0 are Gaussian, so the mean of a square over 20,000 runs has a relative standard error of
    # sqrt(2 / 20000) = 1 %. The 5 % tolerance is 5 standard errors: the exact chi-square tail is 6.1e-7 per check.
    # So for 8 checks, a random seed fails a correct formula with a probability below 5e-6.
    # After 150 steps the left-out tail is below 1e-6 of the MSE.
    rng = np.random.default_rng(2)
    runs, steps, gamma, sigma, eps = 20_000, 150, 0.95, 0.3, 0.8
    rewards = sigma * rng.standard_normal((runs, steps))
    critic = eps * rng.standard_normal((runs, steps + 1))
    deltas = td_errors(rewards, critic[:, :-1], critic[:, -1], gamma)
    for lam in (0.0, 0.5, 0.9, 1.0):
        adv = gae_backward(deltas, gamma, lam)[:, 0]
        assert abs(np.mean((adv + critic[:, 0]) ** 2) / mse(lam, gamma, sigma, eps) - 1.0) < 0.05
        assert abs(np.mean(adv**2) / full_mse(lam, gamma, sigma, eps) - 1.0) < 0.05     # with -e_0: eps^2 more


@app.function
def test_error_model_matches_the_coefficient_sums():
    # No series algebra: read the coefficient of each error straight off the GAE sum.
    # A_t = sum_l w_l (delta_pi_{t+l} + gamma e_{t+l+1} - e_{t+l}), w_l = (gamma lam)^l.
    # So e_{t+m}, m >= 1, has the coefficient gamma w_{m-1} - w_m. Square and add with the variances.
    for gamma, lam, sigma, eps in [(0.99, 0.95, 0.1, 1.0), (0.9, 0.3, 0.5, 0.2), (0.97, 0.0, 0.3, 0.8), (0.95, 1.0, 0.3, 0.8)]:
        w = gae_weights(gamma, lam, 20_000)
        coef = gamma * w[:-1] - w[1:]
        noise, critic = error_parts(lam, gamma, sigma, eps)
        assert abs(sigma**2 * np.sum(w**2) / noise - 1.0) < 1e-9                    # the noise part alone
        assert abs(eps**2 * np.sum(coef**2) - critic) < 1e-9 * (noise + critic)    # the critic part alone, 0 at lam = 1


@app.function
def test_best_lambda_beats_a_fine_grid():
    grid = np.linspace(0.0, 1.0, 200_001)
    for gamma, sigma, eps in [(0.99, 0.1, 1.0), (0.9, 0.5, 0.5), (0.999, 0.02, 1.5), (0.95, 1.0, 0.05)]:
        total = mse(grid, gamma, sigma, eps)
        star = best_lambda(gamma, sigma, eps)
        assert abs(grid[np.argmin(total)] - star) < 1e-4
        assert mse(star, gamma, sigma, eps) <= total.min() + 1e-12
        assert abs(best_lambda(gamma, 2 * sigma, 2 * eps) - star) < 1e-12    # only sigma^2 / eps^2 counts


@app.function
def test_quiz_answers():
    # Footing: the return 1.5 of the rewards 1, 0, 2 with gamma = 0.5; the traps 3.0 (no discount) and 2.0 (one discount).
    assert abs(discounted_returns([1.0, 0.0, 2.0], 0.0, 0.5)[0] - 1.5) < 1e-12
    assert abs(discounted_returns([1.0, 0.0, 2.0], 0.0, 1.0)[0] - 3.0) < 1e-12
    assert abs(1.0 + 0.5 * (0.0 + 2.0) - 2.0) < 1e-12
    # Section 1: the TD error 0.284 at the start values of the widget; the traps 0.300 (no gamma) and 1.784 (the target).
    assert abs(td_error(0.2, 0.99, 1.6, 1.5) - 0.284) < 1e-12 and abs(td_error(0.2, 1.0, 1.6, 1.5) - 0.3) < 1e-12
    assert abs(td_target(0.2, 0.99, 1.6) - 1.784) < 1e-12 and course_values()[0] == 0.99
    # Section 1: with exact values, the mean TD error of each action is its advantage, not 0. One decision state,
    # two actions with sure outcomes: reward 1 then a state worth 2, or reward 0 then a state worth 5; pi = (1/2, 1/2).
    gamma = 0.9
    q = np.array([1.0 + gamma * 2.0, 0.0 + gamma * 5.0])
    v = 0.5 * q.sum()
    deltas = np.array([td_error(1.0, gamma, 2.0, v), td_error(0.0, gamma, 5.0, v)])
    assert np.allclose(deltas, q - v, atol=1e-12) and np.all(np.abs(deltas) > 0.1) and abs(deltas.mean()) < 1e-12
    # Section 2: the weights sum to 16.8 at the course values; the traps 1 / (1 - gamma) = 100 and 1 / (1 - lam) = 20.
    g, lam = course_values()
    assert round(weight_sum(g, lam), 1) == 16.8
    assert abs(weight_sum(g, 1.0) - 100.0) < 1e-9 and abs(weight_sum(1.0, lam) - 20.0) < 1e-9
    # Section 2: lambda = 1 gives return minus value, lambda = 0 the TD errors alone (the demo rollout).
    run = demo_rollout(g)
    d = td_errors(run["rewards"], run["values"], run["last_value"], g, run["dones"])
    returns = discounted_returns(run["rewards"], run["last_value"], g)
    assert np.allclose(gae_sum(d, g, 1.0), returns - run["values"], atol=1e-12)
    assert np.allclose(gae_sum(d, g, 0.0), d, atol=1e-15)
    # Section 3: the best lambda 0.91 at sigma = 0.1, eps = 1.0; 0.01 at eps = 0.01; the ratio 0.01 against 100.
    assert round(best_lambda(0.99, 0.1, 1.0), 2) == 0.91 and round(best_lambda(0.99, 0.1, 0.01), 2) == 0.01
    assert abs(noise_ratio(0.1, 1.0) - 0.01) < 1e-12 and abs(noise_ratio(0.1, 0.01) - 100.0) < 1e-9
    assert abs(best_lambda(0.99, 0.2, 2.0) - best_lambda(0.99, 0.1, 1.0)) < 1e-12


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
    # Generalized advantage estimation

    In exercise 3, PPO trains the SO-100 arm to move its gripper to a target.
    After each rollout, PPO rates every action by its advantage $\hat A_t$: better or worse than usual?
    Generalized advantage estimation (GAE) builds $\hat A_t$ from rewards and critic guesses, and $\lambda$ sets its trust in the critic.

    | Where this idea lives in the repository | File |
    |---|---|
    | PPO agent of the course: it trains on $\hat A_t$, normalized over the rollout | [`reinforcement_learning/exercises/ex3_ppo.py`](../../reinforcement_learning/exercises/ex3_ppo.py) |
    | The backward GAE loop `compute_returns` and the normalization of $\hat A_t$ | [`reinforcement_learning/rl/buffers.py`](../../reinforcement_learning/rl/buffers.py) |
    | Rollout loop: a time limit adds $\gamma V(s_{t+1})$ to the reward | [`reinforcement_learning/scripts/train_ppo.py`](../../reinforcement_learning/scripts/train_ppo.py) |
    | PPO paper Eqs. 10 to 12 as reference code | [`reinforcement_learning/rl/ppo_reference.py`](../../reinforcement_learning/rl/ppo_reference.py) |
    | Test: the course GAE equals Eqs. 11 and 12 | [`reinforcement_learning/tests/test_ppo_paper.py`](../../reinforcement_learning/tests/test_ppo_paper.py) |
    | The course values of $\gamma$ and $\lambda$ | [`reinforcement_learning/exercises/ex3_ppo_config.py`](../../reinforcement_learning/exercises/ex3_ppo_config.py) |

    Notation: $r_t$ is the reward of step $t$, and $V$ is the critic. $\gamma$ is the discount, and $\lambda$ is the GAE weight.
    Sources: Schulman et al., the GAE paper (ICLR 2016, arXiv 1506.02438), Section 3, Eqs. 10 to 18.
    The PPO paper (arXiv 1707.06347), Eqs. 10 to 12.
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
    ## 1. The TD error: the surprise of one step

    PPO must rate each action: better or worse than usual? That rating is the advantage $Q - V$ (T2).
    But the robot never sees $Q$ of its action. It sees one reward and the next state.
    Can one step already rate the action?
    Before a step, the critic guesses the value $V(s_t)$ (T1): the discounted sum of rewards still to come.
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
                "g": {"value": course_values()[0], "min_value": 0, "max_value": 1, "step": 0.01, "digits": 2,
                      "color": MODEL},
                # The critic guesses stay >= 0, so the formula never shows "\cdot -1.60" or "- -1.50".
                "vn": {"value": 1.6, "min_value": 0, "max_value": 3, "step": 0.05, "digits": 2, "color": STATE},
                "v": {"value": 1.5, "min_value": 0, "max_value": 3, "step": 0.05, "digits": 2, "color": STATE},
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
         "label": tex_fixed(_b, 2) if _name == "= δ" else tex_fixed(_b - _a, 2, sign=True),
         "op": 0.45 if _name == "− V(now)" else 0.9}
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
                $\delta_t = r_t + \gamma V(s_{{t+1}}) - V(s_t) = {tex_fixed(delta_now)}$.
                Teal: the reward. Blue: $\gamma$ times the new guess (dark) and the old guess (light). Orange: the TD error $\delta_t$.
                While you drag, the dashed gray box shows $\delta_t$ at the start of the drag.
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
    _range = step.parameters["v"]
    _out = "" if _range["min_value"] <= _zero_at <= _range["max_value"] else " The slider of $V(s_t)$ cannot reach this value."
    # Below half of the last shown digit, the step counts as expected (float sums leave about 1e-16).
    _verdict = "exactly as" if abs(delta_now) < 5e-4 else ("better than" if delta_now > 0 else "worse than")
    mo.md(rf"""
    **Analogy.** Before a game, you forecast the total points of your team.
    At half-time, the points so far plus the new forecast for the rest, minus the first forecast, is the surprise.

    **Do.** Predict first, then drag to check:

    1. Set $\gamma$ to 0. Which bar disappears, and what does $\delta_t$ compare then?
    2. Press Reset. Then drag $V(s_t)$ until the orange bar flips its sign. Where does it flip?
    3. Raise $V(s_{{t+1}})$ by 1. By how much does $\delta_t$ grow?

    **Observe.** Now $\delta_t = {tex_fixed(delta_now)}$: the step went {_verdict} the critic expected.
    The sign of $\delta_t$ flips at $V(s_t) = r_t + \gamma V(s_{{t+1}}) = {tex_fixed(_zero_at)}$.{_out}
    One more unit of $V(s_{{t+1}})$ adds ${tex_fixed(_slope, 2)}$ to $\delta_t$: exactly $\gamma$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_td = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_td])
    return (check_td,)


@app.cell(hide_code=True)
def _(check_td, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_td.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _run = demo_rollout(course_values()[0])
    mo.md(rf"""
    ## 2. GAE: a discounted sum of surprises

    One TD error trusts the critic after a single real reward. A wrong critic makes $\delta_t$ wrong too (section 1).
    The later TD errors hold more real rewards. Why not add them as well?
    GAE adds the later TD errors, with fading weights:
    $\hat A_t = \sum_{{l \ge 0}} (\gamma\lambda)^l\, \delta_{{t+l}}$ (GAE paper, Eq. 16; PPO paper, Eq. 11).
    The weights form a geometric series, so their sum stays finite (T3).
    For $\lambda = 0$ only $\delta_t$ remains. For $\lambda = 1$ the critic guesses in the middle cancel: $\hat A_t = G_t - V(s_t)$.
    Here $G_t = r_t + \gamma r_{{t+1}} + \gamma^2 r_{{t+2}} + \dots$ is the return.
    If the rollout stops before the episode ends, $G_t$ ends with the critic guess $\gamma^{{T-t}} V(s_T)$ (PPO paper, Eq. 10).

    The toy rollout below has a sparse reward, unlike the dense reward of the SO-100 task.
    It has {len(_run["rewards"])} steps, and the episode ends after the last step.
    The last step pays the reward {_run["target_reward"]:.0f}, but the critic expects only {_run["critic_share"]:.0%} of it.
    Small noisy rewards come at every step.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    _gamma, _lam = course_values()
    blend = mo.ui.anywidget(
        TangleLatex(
            latex=r"\hat A_t = \sum_{l \ge 0} \big(\note{gg}{\tangle{g}} \cdot \note{ll}{\tangle{lam}}\big)^l \, \delta_{t+l}",
            parameters={
                "g": {"value": _gamma, "min_value": 0.5, "max_value": 0.999, "step": 0.001, "digits": 3,
                      "pixels_per_step": 2, "color": MODEL},
                "lam": {"value": _lam, "min_value": 0, "max_value": 1, "step": 0.01, "digits": 2,
                        "pixels_per_step": 4, "color": WEIGHT},
            },
            notes={
                "gg": {"text": r"$\gamma$: discount of future rewards", "side": "top"},
                "ll": {"text": r"$\lambda$: extra fade of later TD errors", "side": "bottom"},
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
                Plot.line(discount, { x: "l", y: "w", stroke: "#147a68", strokeWidth: 1.5 }),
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
                Left: the weight $(\gamma\lambda)^l$ of the TD error $l$ steps ahead (magenta), and $\gamma^l$ for $\lambda = 1$ (teal).
                The weights {_fade}. The infinite series of weights sums to $1/(1-\gamma\lambda) = {weight_sum(_g, _lam):.1f}$.
                In this rollout, $\hat A_t$ uses only the first $n - t$ weights, with $n = {_n}$.
                For $\hat A_0$ they sum to $(1-(\gamma\lambda)^{{n}})/(1-\gamma\lambda) = {weight_sum(_g, _lam, _n):.1f}$.
                Right: $\hat A_t$ along the rollout for $\lambda = 0$ (orange), your $\lambda$ (magenta) and $\lambda = 1$ (teal).
                While you drag, dashed gray shows the magenta curves at the start of the drag.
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
    **Analogy.** A football team scores a goal: the last pass gets the most credit, and earlier passes get less.
    $\gamma\lambda$ sets how fast the credit fades per step, and $\lambda < 1$ adds fade on top of $\gamma$.

    **Do.** Predict first, then drag to check:

    1. Set $\lambda$ to 0. Which curve does the magenta curve cover now?
    2. Set $\lambda$ to 1. Which curve does it cover now?
    3. Keep $\lambda = 1$ and lower $\gamma$. Does step 0 still get credit for the target?

    **Observe.** The surprise at the last step reaches step 0 with the weight $(\gamma\lambda)^{{{_n - 1}}} = {tex_number(_reach)}$.
    At step 0: $\hat A_0 = {tex_fixed(adv_now[0])}$, $\delta_0 = {tex_fixed(deltas_now[0])}$ and $G_0 - V(s_0) = {tex_fixed(adv_mc[0])}$.
    $\hat A_0$ need not lie between $\delta_0$ and $G_0 - V(s_0)$.
    GAE averages all $n$-step advantages (derivation "the sum telescopes"), and each one has its own noise.
    The backward loop of `rl/buffers.py` gives the same $\hat A_0$ in one pass: ${tex_fixed(_loop[0])}$.
    Then `buffers.py` normalizes the $\hat A_t$ of the whole rollout before PPO uses them.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gae = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_gae])
    return (check_gae,)


@app.cell(hide_code=True)
def _(check_gae, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_gae.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Why not always λ = 1: noise against critic error

    Section 2 allows every $\lambda$ from 0 to 1. Which one should PPO use?
    Two errors pull $\lambda$ in opposite directions. Each later TD error adds the noise of one more step.
    So a large $\lambda$ sums much noise. A small $\lambda$ leans on the critic, so critic errors leak in.
    A simple model of our own puts both parts in one formula. The TD errors of the true value function carry noise with variance $\sigma^2$.
    The critic misses each state $s$ by an independent error $e(s)$ with variance $\varepsilon^2$.
    The formula below is the mean squared error (MSE) of $\hat A_t$ without its term $-e(s_t)$.
    That term does not depend on the action, so it adds no bias to the policy gradient.
    With it, the MSE is $\varepsilon^2$ larger for every $\lambda$, so the best $\lambda$ stays the same.
    Independent variances add with squared weights (T4), and the weights form geometric series (T3).
    The derivation at the end uses both facts.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    _gamma, _lam = course_values()
    tradeoff = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\text{MSE}(\note{ll}{\tangle{lam}}) = \frac{\note{ss}{\tangle{sig}}^2"
                r" + \tangle{g}^2 \cdot (1 - \tangle{lam})^2 \cdot \note{ee}{\tangle{eps}}^2}"
                r"{1 - \note{gg}{\tangle{g}}^2 \cdot \tangle{lam}^2}"
            ),
            parameters={
                "lam": {"value": _lam, "min_value": 0, "max_value": 1, "step": 0.01, "digits": 2,
                        "pixels_per_step": 4, "color": WEIGHT},
                "sig": {"value": 0.1, "min_value": 0.01, "max_value": 2, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "g": {"value": _gamma, "min_value": 0.5, "max_value": 0.999, "step": 0.001, "digits": 3,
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
            width, height, marginBottom: 42, marginLeft: 64,
            style: { fontSize: "12px" },
            x: { domain: [0, 1], label: "λ", labelAnchor: "center" },
            y: { type: "log", domain: [lo, hi], grid: true, ticks: 5, tickFormat: "~g",
                 label: "MSE of Â without the term −e(s) (log scale)" },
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
                Best weight: $\lambda^* = {tex_number(lam_star)}$, with $\text{{MSE}} = {tex_number(mse_star)}$.
                Your $\lambda = {_v["lam"]:.2f}$ gives $\text{{MSE}} = {tex_number(mse_now)}$:
                the noise part is ${tex_number(noise_now)}$ and the critic part is ${tex_number(critic_now)}$.
                Orange solid: the noise part. Orange dotted: the critic part. Black: their sum, the MSE.
                Magenta: your $\lambda$. Black dot: $\lambda^*$. While you drag, dashed gray shows the MSE at the start of the drag.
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
    _full = full_mse(_v["lam"], _v["g"], _v["sig"], _v["eps"])
    mo.md(rf"""
    **Analogy.** A chess coach judges a move at once but can be wrong, and playouts to the end scatter.
    $\lambda$ sets how much weight the longer playouts get before the coach takes over.

    **Do.** Predict first, then drag to check:

    1. Drag $\varepsilon$ down to 0.01, an almost perfect critic. Where does $\lambda^*$ go?
    2. Press Reset. Then drag $\sigma$ down to 0.01: TD errors almost without noise. Where does $\lambda^*$ go now?
    3. Double $\sigma$ and double $\varepsilon$. Does $\lambda^*$ move?

    **Observe.** $\lambda^* = {tex_number(lam_star)}$ depends only on $\gamma$ and the ratio $\sigma^2/\varepsilon^2$, now ${tex_number(noise_ratio(_v["sig"], _v["eps"]))}$.
    Your $\lambda$ costs ${tex_number(mse_now / mse_star)}$ times the best MSE.
    At $\lambda = 0$ the MSE is ${tex_number(_mse0)}$. At $\lambda = 1$ it is ${tex_number(_mse1)}$.
    With the term $-e(s_t)$, your $\hat A_t$ has the MSE ${tex_number(_full)}$: $\varepsilon^2 = {tex_number(_v["eps"] ** 2)}$ more.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_lambda = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_lambda])
    return (check_lambda,)


@app.cell(hide_code=True)
def _(check_lambda, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_lambda.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the TD error averages to the advantage": mo.md(r"""
            Why average? One $\delta_t$ is random, and the advantage is a difference of two means (T2).
            Fix $s_t$ and $a_t$, and take the true value function $V^\pi$. Average over the reward and the next state:

            $$\mathbb{E}[\delta_t \mid s_t, a_t] = \mathbb{E}[r_t + \gamma V^\pi(s_{t+1}) \mid s_t, a_t] - V^\pi(s_t)
              = Q^\pi(s_t, a_t) - V^\pi(s_t) = A^\pi(s_t, a_t).$$

            The middle step is the Bellman equation of $Q^\pi$ (GAE paper, Eq. 10).
            So one TD error estimates the advantage, if the critic is right.
            A critic error $e = V - V^\pi$ shifts this average by $\gamma\,\mathbb{E}[e(s_{t+1}) \mid s_t, a_t] - e(s_t)$.
            The test `test_td_error_averages_to_the_advantage` solves a random MDP exactly and checks the identity.
            """),
            "Derivation: the sum telescopes": mo.md(r"""
            Why add TD errors? Each one holds one real reward, so a sum of them holds many.
            Add the first $n$ TD errors with the weights $\gamma^l$.
            Why do the guesses vanish? Each inner guess $V(s_{t+l})$ with $0 < l < n$ appears twice, with opposite signs:

            $$\sum_{l=0}^{n-1} \gamma^l \delta_{t+l} = r_t + \gamma r_{t+1} + \dots + \gamma^{n-1} r_{t+n-1} + \gamma^n V(s_{t+n}) - V(s_t)
              = \hat A_t^{(n)}.$$

            $\hat A_t^{(n)}$ is the $n$-step advantage: $n$ real rewards, then the critic (GAE paper, Eqs. 11 to 14).
            For large $n$ it becomes $G_t - V(s_t)$ (Eq. 15).
            Why mix them? A short $n$ leans on the critic, and a long $n$ sums much noise (section 3).
            GAE averages all $n$-step advantages with the weights $(1-\lambda)\lambda^{n-1}$ (Eq. 16).
            For $\lambda < 1$ these weights sum to 1 (T3):

            $$(1-\lambda) \sum_{n \ge 1} \lambda^{n-1} \hat A_t^{(n)} = \sum_{l \ge 0} (\gamma\lambda)^l \delta_{t+l}.$$

            Swap the two sums. $\delta_{t+l}$ sits in every $\hat A_t^{(n)}$ with $n > l$, each time with the weight $\gamma^l$.
            So its total weight is $\gamma^l (1-\lambda) \sum_{n > l} \lambda^{n-1} = (\gamma\lambda)^l$.
            At $\lambda = 1$ all weights $(1-\lambda)\lambda^{n-1}$ are 0, so only the right side counts: it is the limit for $\lambda \to 1$.
            Tests: `test_lambda_one_gives_return_minus_value` and `test_gae_mixes_the_n_step_advantages`.
            """),
            "Derivation: the backward loop and episode ends": mo.md(r"""
            Why a loop? $\hat A_t$ and $\hat A_{t+1}$ share all terms but the first one.
            Split the first term off the sum:
            $\hat A_t = \delta_t + \gamma\lambda \sum_{l \ge 0} (\gamma\lambda)^l \delta_{t+1+l} = \delta_t + \gamma\lambda\, \hat A_{t+1}$.
            One pass from the last step back to the first gives all advantages in $O(T)$ time.
            `RolloutBuffer.compute_returns` in `rl/buffers.py` runs this loop.
            At an episode end it multiplies $\gamma V(s_{t+1})$ and $\gamma\lambda \hat A_{t+1}$ by $1 - \text{done}_t = 0$.
            So no credit flows from one episode into the episode before it.
            A time limit is not a true end, because the task goes on.
            So at a time-out, `scripts/train_ppo.py` first adds $\gamma V(s_{t+1})$ to the reward (lines 126 to 128).
            Then the done flag only stops the sum.
            At the cut after the last step of a rollout, the loop starts from $V(s_T)$ (lines 143 and 144).
            The loop also stores $\hat A_t + V(s_t)$, the $\lambda$-return, as the target of the critic.
            Tests: `test_backward_loop_equals_the_explicit_sum`, `test_episode_end_stops_the_credit`
            and `test_time_out_bootstrap_equals_a_cut_rollout`.
            """),
            r"Derivation: noise part, critic part and the best $\lambda$": mo.md(r"""
            Why split the critic? Its errors and the reward noise behave differently, so each needs its own term.
            Write the critic as $V = V^\pi + e$ with $e_k = e(s_k)$. Then $\delta_k = \delta^\pi_k + \gamma e_{k+1} - e_k$.
            Regroup the sum by the critic errors:

            $$\hat A_t = \sum_{l \ge 0} (\gamma\lambda)^l \delta^\pi_{t+l} \;-\; e_t \;+\; (1-\lambda) \sum_{m \ge 1} \gamma^m \lambda^{m-1} e_{t+m}.$$

            The term $-e_t$ does not depend on the action. It acts as a baseline and adds no bias to the policy gradient.
            So the miss that counts is $D_t = \hat A_t - A^\pi(s_t, a_t) + e_t$, and $\text{MSE} = \mathbb{E}[D_t^2]$.
            Given the past, each later true TD error has mean 0. So $\delta^\pi_t - A^\pi$ and the later true TD errors do not correlate.
            The model adds two assumptions. Each true TD error has the noise variance $\sigma^2$.
            The critic errors $e_k$ have mean 0 and variance $\varepsilon^2$.
            They are independent of each other and of the true TD errors and advantages.
            Why square the weights? Independent variances add with squared weights (T4).
            Two geometric series (T3) then give

            $$\text{MSE}(\lambda) = \sigma^2 \sum_{l \ge 0} (\gamma\lambda)^{2l} + \varepsilon^2 (1-\lambda)^2 \sum_{m \ge 1} \gamma^{2m} \lambda^{2m-2}
              = \frac{\sigma^2 + \gamma^2 (1-\lambda)^2 \varepsilon^2}{1 - \gamma^2 \lambda^2}.$$

            The full MSE of $\hat A_t$ also counts $-e_t$: $\mathbb{E}[(D_t - e_t)^2] = \text{MSE}(\lambda) + \varepsilon^2$.
            This extra $\varepsilon^2$ is the same for every $\lambda$, so it does not move the best $\lambda$.
            Why set the derivative to zero? The best $\lambda$ sits where the MSE stops falling.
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

            **Teach back.** Each rollout runs to the end of its episode, and the critic is wrong.
            Explain to a friend why the policy gradient has no bias with $\lambda = 1$, but can get one with $\lambda = 0$.
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            With $\lambda = 1$ the sum telescopes to $\hat A_t = G_t - V(s_t)$.
            The rollout reaches the episode end, so $G_t$ holds only real rewards.
            The critic enters only as $V(s_t)$, and $V(s_t)$ does not depend on the action.
            So a wrong critic shifts all actions in $s_t$ alike. The policy gradient gets no bias.
            With $\lambda = 0$, $\hat A_t = \delta_t$ contains $\gamma V(s_{t+1})$, and the next state depends on the action.
            So a critic error at $s_{t+1}$ favors some actions over others.
            A rollout that stops before the episode end keeps one more guess: $\gamma^{T-t} V(s_T)$ (PPO paper, Eq. 10).
            Then a critic error at $s_T$ can add a bias even with $\lambda = 1$. Its weight $\gamma^{T-t}$ is small for steps far before the cut.
            The test `test_lambda_one_is_unbiased_only_to_the_episode_end` computes both cases exactly.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread these parts:

            - the derivation "the TD error averages to the advantage";
            - the derivation "noise part, critic part and the best λ";
            - section 2 of [`06_policy_gradient.py`](06_policy_gradient.py): why a baseline adds no bias;
            - Section 3 of the GAE paper, Eqs. 17 and 18.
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
