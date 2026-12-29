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
def grasp_names():
    """Names of the three grasps, in the order of the actions a = 1, 2, 3."""
    return ("top", "side", "pinch")


@app.function
def task():
    """Mean returns mu_a of the three grasps and the noise sigma of one return: G ~ N(mu_a + c, sigma^2)."""
    return np.array([1.0, 1.5, 2.0]), 0.5


@app.function
def softmax(theta):
    """pi_theta(a) = exp(theta_a) / sum_a' exp(theta_a'), along the last axis.

    Subtracting the largest preference first avoids an overflow. It changes nothing: only differences count.
    Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., equations 2.11 and 13.2.
    """
    z = np.asarray(theta, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


@app.function
def score(theta, a):
    """The score grad_theta log pi_theta(a) = e_a - pi_theta of the softmax policy. The index a counts from 0."""
    g = -softmax(theta)
    g[a] += 1.0
    return g


@app.function
def score_step_size():
    """Step size of the demonstration step theta + step * score in section 1."""
    return 0.5


@app.function
def expected_return(theta, mu, c=0.0):
    """J(theta) = sum_a pi_theta(a) (mu_a + c): the mean return of one episode."""
    return float(softmax(theta) @ (np.asarray(mu, dtype=float) + c))


@app.function
def policy_gradient(theta, mu):
    """The exact gradient of J for the softmax policy: dJ/dtheta_k = pi_k (mu_k - J). A common reward c cancels."""
    pi, m = softmax(theta), np.asarray(mu, dtype=float)
    return pi * (m - pi @ m)


@app.function
def score_lengths(pi):
    """s_a = ||e_a - pi||^2 = 1 - 2 pi_a + sum_k pi_k^2: the squared length of the score of each action."""
    pi = np.asarray(pi, dtype=float)
    return 1.0 - 2.0 * pi + pi @ pi


@app.function
def estimator_variance(theta, mu, sigma, b, c=0.0):
    """Variance E||g - grad J||^2 of one episode's estimate g = (e_a - pi)(G - b), summed over the components.

    a ~ pi_theta and G ~ N(mu_a + c, sigma^2), so E||g||^2 = sum_a pi_a s_a ((mu_a + c - b)^2 + sigma^2).
    b can be one number or an array of baselines.
    """
    pi = softmax(theta)
    m = np.asarray(mu, dtype=float) + c
    b = np.asarray(b, dtype=float)
    second = np.sum(pi * score_lengths(pi) * ((m - b[..., None]) ** 2 + sigma ** 2), axis=-1)
    grad = policy_gradient(theta, mu)
    v = second - grad @ grad
    return float(v) if np.ndim(v) == 0 else v


@app.function
def best_baseline(theta, mu, c=0.0):
    """The constant b with the least variance: b* = sum_a w_a (mu_a + c) / sum_a w_a, with w_a = pi_a s_a.

    It does not depend on sigma. The derivation is in the notebook.
    Peters and Schaal (2008) give the version for each component of theta.
    """
    pi = softmax(theta)
    w = pi * score_lengths(pi)
    return float(w @ (np.asarray(mu, dtype=float) + c) / w.sum())


@app.function
def episode_draws(n, seed=6, n_max=400):
    """The first n of max(n, n_max) seeded pairs: u ~ U(0, 1) picks the grasp, eps ~ N(0, 1) is the return noise.

    For n <= n_max the first n pairs stay the same when n changes, so a drag of N only adds or removes episodes.
    """
    rng = np.random.default_rng(seed)
    m = max(n, n_max)
    u, eps = rng.random(m), rng.standard_normal(m)
    return u[:n], eps[:n]


@app.function
def sample_episodes(theta, mu, sigma, n, c=0.0, seed=6):
    """n one-step episodes: grasp a with probability pi_theta(a), and the return G = mu_a + c + sigma eps."""
    u, eps = episode_draws(n, seed)
    pi = softmax(theta)
    actions = np.minimum(np.searchsorted(np.cumsum(pi), u, side="right"), len(pi) - 1)
    return actions, np.asarray(mu, dtype=float)[actions] + c + sigma * eps


@app.function
def reinforce_estimates(theta, actions, returns, b):
    """One gradient estimate per episode, g_i = (e_{a_i} - pi_theta)(G_i - b). Shape (episodes, grasps)."""
    pi = softmax(theta)
    return (np.eye(len(pi))[actions] - pi) * (np.asarray(returns, dtype=float) - b)[:, None]


@app.function
def reinforce_run(mu, sigma, c, alpha, steps, runs, seed, baseline):
    """REINFORCE for many robots at once: one episode per update, theta <- theta + alpha (G - b)(e_a - pi_theta).

    All robots start at theta = 0. baseline=True: b is the average of all earlier returns, and b starts at the
    first return (Sutton and Barto, section 2.8). baseline=False: b = 0.
    Returns the probability of the best grasp after each update (steps + 1 by runs), the last theta and the last b.
    """
    mu = np.asarray(mu, dtype=float)
    k = len(mu)
    rng = np.random.default_rng(seed)
    theta, b = np.zeros((runs, k)), np.zeros(runs)
    eye, best = np.eye(k), int(np.argmax(mu))
    p_best = np.empty((steps + 1, runs))
    p_best[0] = softmax(theta)[:, best]
    for t in range(steps):
        pi = softmax(theta)
        u, eps = rng.random(runs), rng.standard_normal(runs)
        actions = np.minimum((u[:, None] >= np.cumsum(pi, axis=1)).sum(axis=1), k - 1)
        returns = mu[actions] + c + sigma * eps
        if baseline and t == 0:
            b = returns.copy()
        push = returns - b if baseline else returns
        theta = theta + alpha * push[:, None] * (eye[actions] - pi)
        if baseline:
            b = b + (returns - b) / (t + 1)
        p_best[t + 1] = softmax(theta)[:, best]
    return {"p_best": p_best, "theta": theta, "b": b}


@app.function
def learning_setup():
    """Episodes per robot, robots per group and the seed of section 3: 2 groups x 25 robots x 200 episodes."""
    return {"steps": 200, "runs": 25, "seed": 11}


@app.function
def learner_start():
    """Start values of the section 3 formula: the learning rate alpha and the common reward c."""
    return {"alpha": 0.1, "c": 4.0}


@app.function
def wrong_favorites(theta, best):
    """Robots whose favorite grasp is not the best grasp, from the last theta of each robot (runs by grasps).

    Returns their number, the median probability of their favorite grasp and the median length of its score.
    Both medians are nan if no robot favors a wrong grasp.
    """
    pi = softmax(theta)
    favorite = np.argmax(theta, axis=1)
    wrong = np.flatnonzero(favorite != best)
    if wrong.size == 0:
        return 0, math.nan, math.nan
    lengths = [float(np.linalg.norm(score(theta[i], favorite[i]))) for i in wrong]
    return int(wrong.size), float(np.median(pi[wrong, favorite[wrong]])), float(np.median(lengths))


@app.function
def learning_curves(mu, sigma, c, alpha):
    """Both groups of section 3, with the same random numbers.

    For each group: the best grasp's probability for each robot after each episode (steps + 1 by runs), its mean
    over the robots, the robots whose favorite grasp is wrong at the end (see wrong_favorites), and the means of
    the last b and the last J.
    """
    setup = learning_setup()
    mu = np.asarray(mu, dtype=float)
    best = int(np.argmax(mu))
    out = {}
    for name, flag in (("with", True), ("without", False)):
        run = reinforce_run(mu, sigma, c, alpha, setup["steps"], setup["runs"], setup["seed"], flag)
        p = run["p_best"]
        wrong, favorite_p, favorite_length = wrong_favorites(run["theta"], best)
        out[name] = {
            "paths": p,
            "mean": p.mean(axis=1),
            "wrong": wrong,
            "favorite_p": favorite_p,
            "favorite_length": favorite_length,
            "b": float(run["b"].mean()),
            "J": float(np.mean(softmax(run["theta"]) @ (mu + c))),
        }
    return out


@app.function
def two_step_task():
    """A two-step episode for the derivation.

    Step 0: an approach a0 in the state s0. It leads to s1 = 0 (cup upright) or s1 = 1 (cup tipped)
    with the probability transition[a0, s1]. Step 1: a grasp a1. Rewards: r0[a0], then r1[s1, a1].
    """
    transition = np.array([[0.8, 0.2], [0.3, 0.7]])
    r0 = np.array([-0.2, -0.5])
    r1 = np.array([[1.0, 0.2], [0.0, 2.0]])
    return transition, r0, r1


@app.function
def episode_return(theta0, theta1):
    """J = E[r0 + r1] of the two-step task, summed over every episode (a0, s1, a1) with its probability.

    theta0: the 2 approach preferences in s0. theta1: the 2 grasp preferences in each state s1 (2 x 2).
    """
    transition, r0, r1 = two_step_task()
    pi0, pi1 = softmax(theta0), softmax(theta1)
    total = 0.0
    for a0 in range(2):
        for s1 in range(2):
            for a1 in range(2):
                total += pi0[a0] * transition[a0, s1] * pi1[s1, a1] * (r0[a0] + r1[s1, a1])
    return float(total)


@app.function
def episode_policy_gradient(theta0, theta1, b0=0.0, b1=(0.0, 0.0), reward_to_go=True):
    """E[sum_t grad log pi(a_t | s_t) (G_t - b(s_t))] of the two-step task, summed over every episode.

    G_0 = r0 + r1. G_1 = r1 with reward_to_go, else the whole return r0 + r1. The transition probabilities weight
    the episodes; no derivative of them appears. Returns the gradients for theta0 (2) and theta1 (2 x 2).
    """
    transition, r0, r1 = two_step_task()
    pi0, pi1 = softmax(theta0), softmax(theta1)
    g0, g1 = np.zeros(2), np.zeros((2, 2))
    for a0 in range(2):
        for s1 in range(2):
            for a1 in range(2):
                p = pi0[a0] * transition[a0, s1] * pi1[s1, a1]
                whole = r0[a0] + r1[s1, a1]
                later = r1[s1, a1] if reward_to_go else whole
                g0 += p * score(theta0, a0) * (whole - b0)
                g1[s1] += p * score(theta1[s1], a1) * (later - b1[s1])
    return g0, g1


@app.function
def ppo_ratio(theta, theta_old, a):
    """r(theta) = pi_theta(a) / pi_theta_old(a), the probability ratio of PPO.

    It is `ratio` in reinforcement_learning/rl/ppo_reference.py.
    """
    return float(softmax(theta)[a] / softmax(theta_old)[a])


@app.function
def ppo_clip_objective(theta, theta_old, a, adv, eps=0.2):
    """min(r A, clip(r, 1 - eps, 1 + eps) A) for one sample: the clipped objective of PPO.

    Schulman et al. (2017), equation 7; `l_clip` in reinforcement_learning/rl/ppo_reference.py.
    """
    r = ppo_ratio(theta, theta_old, a)
    return min(r * adv, min(max(r, 1.0 - eps), 1.0 + eps) * adv)


@app.function
def teach_back_case():
    """Numbers of the teach-back question: theta = 0, the task of this notebook, a bonus c = 10 and b = J.

    It also runs the two groups of section 3 at this c and at the start value of alpha.
    """
    mu, sigma = task()
    theta, c = np.zeros(3), 10.0
    j = expected_return(theta, mu, c)
    ratio = estimator_variance(theta, mu, sigma, 0.0, c) / estimator_variance(theta, mu, sigma, j, c)
    alpha = learner_start()["alpha"]
    curves = learning_curves(mu, sigma, c, alpha)
    return {"c": c, "J": j, "ratio": ratio, "alpha": alpha, "runs": learning_setup()["runs"],
            "wrong_plain": curves["without"]["wrong"], "wrong_base": curves["with"]["wrong"]}


@app.function
def push_task():
    """The continuous task at the end of section 2: a push a slides a cup by x = k a, and G = -(x - x_star)^2 + noise.

    The best push is a* = x_star / k. theta is the mean push where the plot compares the spreads.
    sigma is the return noise of task().
    """
    return {"k": 1.0, "x_star": 1.0, "theta": 0.5, "sigma": task()[1]}


@app.function
def push_settings():
    """Steps, learning rate, start push and seed of the two learning runs at the end of section 2."""
    return {"steps": 60, "alpha": 0.05, "theta0": 0.0, "seed": 8}


@app.function
def push_mean_return(theta, s, k, x_star):
    """J(theta) = E[-(k a - x_star)^2] for a = theta + s eps: -k^2 ((theta - x_star / k)^2 + s^2)."""
    return -k * k * ((theta - x_star / k) ** 2 + s * s)


@app.function
def push_gradient(theta, k, x_star):
    """The exact gradient dJ/dtheta = -2 k^2 (theta - x_star / k). The spread s of the policy does not enter."""
    return -2.0 * k * k * (theta - x_star / k)


@app.function
def pathwise_samples(theta, s, eps, k_model, x_star):
    """One pathwise estimate for each draw eps: dG/da through a model with the gain k_model, at a = theta + s eps.

    The model return is -(k_model a - x_star)^2, so dG/da = -2 k_model (k_model a - x_star), and da/dtheta = 1.
    The return noise has no slope in a, so it drops out.
    """
    a = theta + s * np.asarray(eps, dtype=float)
    return -2.0 * k_model * (k_model * a - x_star)


@app.function
def score_function_samples(theta, s, eps, eta, k, x_star, sigma, b):
    """One score-function estimate for each draw: (eps / s) (G - b), with G = -(k a - x_star)^2 + sigma eta.

    The score of N(theta, s^2) at a = theta + s eps is (a - theta) / s^2 = eps / s.
    """
    eps = np.asarray(eps, dtype=float)
    a = theta + s * eps
    g = -(k * a - x_star) ** 2 + sigma * np.asarray(eta, dtype=float)
    return eps / s * (g - b)


@app.function
def pathwise_variance(s, k):
    """Variance of one pathwise estimate with the true gain: 4 k^4 s^2. The return noise sigma drops out."""
    return 4.0 * k**4 * np.asarray(s, dtype=float) ** 2


@app.function
def score_function_variance(theta, s, k, x_star, sigma, b):
    """Variance of one score-function estimate: (A^2 + 2 B^2 + 15 C^2 + 6 A C + sigma^2) / s^2.

    A = -k^2 d^2 - b, B = -2 k^2 d s, C = -k^2 s^2 and d = theta - x_star / k.
    The Gaussian moments E eps^4 = 3 and E eps^6 = 15 give the factors. s and b can be arrays.
    """
    s, b = np.asarray(s, dtype=float), np.asarray(b, dtype=float)
    d = theta - x_star / k
    big_a, big_b, big_c = -k * k * d * d - b, -2.0 * k * k * d * s, -k * k * s * s
    return (big_a**2 + 2.0 * big_b**2 + 15.0 * big_c**2 + 6.0 * big_a * big_c + sigma**2) / (s * s)


@app.function
def push_best_baseline(theta, s, k, x_star):
    """The constant b with the least score-function variance: b* = -k^2 (d^2 + 3 s^2), below J = -k^2 (d^2 + s^2)."""
    d = theta - x_star / k
    return -k * k * (d * d + 3.0 * np.asarray(s, dtype=float) ** 2)


@app.function
def push_ascent(s, delta, n, steps, alpha, theta0, seed, k, x_star, sigma):
    """Two gradient ascents on J from theta0. Each step averages n episodes; both runs use the same draws.

    score: score-function estimates with the best baseline b* of the current theta and the true return.
    pathwise: pathwise estimates through a model with the gain k (1 + delta).
    Returns the mean push theta after each step (steps + 1 values) for both runs.
    """
    rng = np.random.default_rng(seed)
    k_model = k * (1.0 + delta)
    th_s = th_p = float(theta0)
    path_s, path_p = [th_s], [th_p]
    for _ in range(steps):
        eps, eta = rng.standard_normal(n), rng.standard_normal(n)
        b = float(push_best_baseline(th_s, s, k, x_star))
        th_s += alpha * float(np.mean(score_function_samples(th_s, s, eps, eta, k, x_star, sigma, b)))
        th_p += alpha * float(np.mean(pathwise_samples(th_p, s, eps, k_model, x_star)))
        path_s.append(th_s)
        path_p.append(th_p)
    return {"score": np.array(path_s), "pathwise": np.array(path_p)}


@app.function
def before_last_change(history, values, committed):
    """The values that the dashed gray marks show: the newest committed values that differ from the current values.

    TangleLatex copies values into committed_values when a drag or a typed edit ends. So committed_values alone
    shows the old state only while a number is held. history keeps the last two different committed states,
    the older one first. Returns the new history and the values for the dashed marks.
    """
    history = list(history)
    if not history or history[-1] != committed:
        history = (history + [dict(committed)])[-2:]
    older = [old for old in history if old != values]
    return history, (older[-1] if older else dict(values))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the score of a softmax policy, and why do its parts sum to zero?",
         "grad log $\\pi_{\\theta}$(a) = $e_{a}$ - $\\pi_{\\theta}$: 1 - $\\pi_{a}$ on its own preference, -$\\pi_{k}$ on each other one. "
         "The probabilities sum to 1, so a gain for one action is a loss for the others."),
        ("Write the policy gradient with a baseline b. How does REINFORCE estimate it?",
         "grad J = E[grad log $\\pi_{\\theta}$(a|s) (G - b)]. Each episode gives one sample: the score of the tried action "
         "times G - b. REINFORCE averages the samples. "
         "The first PPO step uses the same gradient, with the advantage as G - b."),
        ("Why does a constant baseline add no bias?",
         "E[grad log pi] = $\\sum_{a}$ $\\pi_{a}$ grad log $\\pi_{a}$ = $\\sum_{a}$ grad $\\pi_{a}$ = grad 1 = 0. "
         "So b times the score has the mean zero. A baseline b(s) of the state works the same way."),
        ("Which constant baseline gives the least variance?",
         "b* = $\\sum_{a}$ $w_{a}$ $\\mu_{a}$ / $\\sum_{a}$ $w_{a}$ with $w_{a}$ = $\\pi_{a}$ ||$e_{a}$ - pi||${}^{2}$: a weighted mean return. "
         "It equals J when all probabilities are equal. For a nearly certain policy, it moves toward the returns "
         "of the rare grasps, because their scores are long. No baseline removes the noise $\\sigma^{2}$ of the return."),
        ("A bonus c is added to every reward. What happens to REINFORCE with and without a baseline?",
         "The gradient stays the same. With b = 0, each tried action gets a push of about (c + $\\mu_{a}$) times its "
         "score: much more noise, and robots can lock onto a wrong action. "
         "The average of earlier returns contains c, so G - b removes it exactly."),
        ("Why do the dynamics drop out of the policy gradient of an episode?",
         "log p(tau) = log p(s0) + $\\sum_{t}$ log pi($a_{t}$|$s_{t}$) + $\\sum_{t}$ log p($s_{t}$+1|$s_{t}$, $a_{t}$). "
         "Only the policy terms depend on theta. Rewards before step t do not depend on $a_{t}$: use the reward-to-go."),
        ("A Gaussian policy a = theta + s eps explores less and less. Which gradient estimate suffers, and why?",
         "The score-function estimate (eps / s)(G - b): the score eps / s grows as s shrinks, so its variance grows "
         "about as 1/$s^{2}$. The pathwise estimate dG/da varies only through a, so its variance falls as $s^{2}$. "
         "It needs a differentiable model of the return, and a wrong model gives it a bias that more episodes keep."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Softmax: exponentiate, then normalize",
         r"The softmax policy gives action $a$ the probability $e^{\theta_a}$ divided by the sum of $e^{\theta_{a'}}$ over all actions."),
        ("T2", "Probabilities sum to one",
         r"The probabilities of all actions of a policy sum to 1, for every $\theta$."),
        ("T3", "Log rule: slope over value",
         r"For a positive function $f$, the derivative of $\log f$ is $f'/f$."),
        ("T4", "Expected value: outcomes times chances",
         "The expected value of a random outcome is the sum of each outcome times its chance."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Score: tried action minus policy", ["T1", "T3"]),
        ("G", "Gradient: mean of score times return", ["S", "T3", "T4"]),
        ("B", "Baseline keeps the mean", ["G", "T2"]),
        ("V", "Good baseline shrinks the spread", ["B"]),
        ("R", "REINFORCE learns despite a common reward", ["V"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "At θ = 0 the mean return J has the gradient (-0.17, 0, +0.17). Which small step raises J?",
         "Raise θ₃ and lower θ₁", ["Lower θ₃ and raise θ₁", "Raise all three preferences"],
         "Gradient ascent steps along the gradient. Gradient descent steps against it, and it lowers J. "
         "Raising all three preferences by the same amount changes no probability, so J stays. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 3."),
        ("footing", "Grasp 1 pays 1 on average and has the chance 0.25. Grasp 2 pays 2 and has the chance 0.75. "
                    "What is the mean return?",
         "1.75", ["1.50", "2.00"],
         r"Weigh each mean return by its chance: $0.25 \cdot 1 + 0.75 \cdot 2 = 1.75$. "
         "The answer 1.50 ignores the chances. The answer 2.00 keeps only the likely grasp. "
         "If this was new, read [MDPs and the Bellman equation](01_mdp_bellman.py), section 1."),
        (1, "θ = (0.8, 0.2, -0.5). You add 1 to every preference. What happens to the probabilities?",
         "They stay the same", ["The largest one grows", "Every one of them grows"],
         r"Adding 1 multiplies every $e^{\theta_a}$ by $e$. The division by the sum cancels that factor (T1). "
         "'Every one grows' forgets that the probabilities still sum to 1 (T2). Only differences of preferences count."),
        (1, "The robot tries a grasp with π(a) = 0.99 and steps 0.5 along its score. What happens to π(a)?",
         "It rises by a tiny amount", ["It rises by a large amount", "It rises as much as at π(a) = 1/3"],
         r"The score $e_a - \pi_\theta$ has the length 0.012 here. The step raises $\pi_\theta(a)$ by about $7 \times 10^{-5}$. "
         r"At $\pi_\theta(a) = 1/3$ the same step gives 0.119. The step size alone does not set the change: "
         "the score of a nearly sure grasp is short."),
        (2, "You drag the baseline b from 0 to the mean return J. What happens to the mean of the estimate?",
         "It stays at the true gradient", ["It shrinks toward zero", "It moves away from the true gradient"],
         r"The score has the mean zero, because the probabilities sum to 1 (T2). So $b$ times the score adds nothing on average. "
         "The baseline changes only the spread. 'It shrinks' reads G - b as a smaller signal, but the mean of the signal stays."),
        (2, "The exploration noise s of the push drops from 0.30 to 0.05. What happens to the two spreads?",
         "Score-function spread grows, pathwise spread shrinks",
         ["Score-function spread shrinks, pathwise spread grows", "Both spreads shrink by the same factor"],
         r"At $\theta = 0.5$ the score-function spread grows from 2.31 to 10.10, even with its best baseline. "
         r"The pathwise spread falls from 0.60 to 0.10. The score $\varepsilon / s$ grows as $s$ shrinks. "
         "Less exploration means less noise only for the pathwise estimate."),
        (3, "With the average baseline, the common reward c rises from 4 to 10. What happens to the blue curve?",
         "It stays the same", ["It rises faster", "It falls behind"],
         r"The average of earlier returns contains $c$, so $G - b$ does not. The blue curve does not change at all. "
         "'It rises faster' assumes that a larger reward always teaches faster. Only differences of returns teach."),
        (3, "With b = 0, the common reward c rises from 4 to 10. What happens to the gray robots?",
         "More of them end on a wrong grasp", ["They learn faster than before", "They learn exactly as before"],
         r"The gradient stays the same. But at $\theta = 0$, the variance with $b = 0$ grows from 92 to 398 times the variance with $b = J$. "
         "At the end, 18 of 25 gray robots favor a wrong grasp, against 12 at c = 4. "
         "'Exactly as before' looks only at the mean of the estimate."),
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
def test_softmax_is_a_distribution_and_ignores_shifts():
    # Textbook facts (Sutton and Barto, equation 2.11): positive, sum 1, equal preferences give equal
    # probabilities, a common shift changes nothing, and the odds are exp(theta_i - theta_j).
    # The facts hold for every theta, so the random theta cannot make a correct softmax fail: probability 0.
    rng = np.random.default_rng(0)
    for _ in range(100):
        theta = rng.normal(0.0, 3.0, 3)
        pi = softmax(theta)
        assert np.all(pi > 0.0) and abs(pi.sum() - 1.0) < 1e-12
        assert np.max(np.abs(softmax(theta + 7.3) - pi)) < 1e-12
        odds = math.exp(theta[2] - theta[0])
        assert abs(pi[2] / pi[0] - odds) < 1e-9 * odds
    assert np.max(np.abs(softmax(np.full(3, 0.4)) - 1.0 / 3.0)) < 1e-15
    assert np.max(np.abs(softmax(np.array([1000.0, 1000.0, 0.0])) - np.array([0.5, 0.5, 0.0]))) < 1e-15


@app.function
def test_score_matches_finite_differences():
    # Central differences of log pi_theta(a) with the step h have an error of order h^2, about 1e-10 here.
    rng = np.random.default_rng(1)
    h = 1e-5
    for _ in range(20):
        theta = rng.normal(0.0, 1.5, 3)
        for a in range(3):
            fd = np.array([(math.log(softmax(theta + h * e)[a]) - math.log(softmax(theta - h * e)[a])) / (2 * h)
                           for e in np.eye(3)])
            assert np.max(np.abs(fd - score(theta, a))) < 1e-8


@app.function
def test_policy_gradient_matches_finite_differences():
    # Central differences of J(theta) = sum_a pi_a (mu_a + c) against pi_k (mu_k - J). The bonus c must cancel.
    mu, _ = task()
    rng = np.random.default_rng(2)
    h = 1e-5
    for c in (0.0, 4.0):
        for _ in range(20):
            theta = rng.normal(0.0, 1.5, 3)
            fd = np.array([(expected_return(theta + h * e, mu, c) - expected_return(theta - h * e, mu, c)) / (2 * h)
                           for e in np.eye(3)])
            assert np.max(np.abs(fd - policy_gradient(theta, mu))) < 1e-8


@app.function
def test_score_has_zero_mean():
    # E[score] = sum_a pi_a (e_a - pi) = 0 for every theta: the reason why a baseline adds no bias.
    # The closed form s_a = 1 - 2 pi_a + sum_k pi_k^2 must equal the squared norm of each score vector.
    rng = np.random.default_rng(3)
    for _ in range(100):
        theta = rng.normal(0.0, 2.0, 3)
        pi = softmax(theta)
        mean_score = sum(pi[a] * score(theta, a) for a in range(3))
        assert np.max(np.abs(mean_score)) < 1e-12
        norms = np.array([float(np.sum(score(theta, a) ** 2)) for a in range(3)])
        assert np.max(np.abs(score_lengths(pi) - norms)) < 1e-12


@app.function
def test_reinforce_is_unbiased_for_any_baseline():
    # 400,000 episodes from sample_episodes. The action counts, the mean return and each component of the mean
    # estimate must lie within 5 standard errors of pi, of J and of the exact gradient. A correct estimator fails
    # one of the 13 checks with a probability below 1e-5 (normal tails).
    mu, sigma = task()
    theta = np.array([0.5, 0.0, -0.5])
    n = 400_000
    actions, returns = sample_episodes(theta, mu, sigma, n, seed=4)
    pi = softmax(theta)
    counts = np.bincount(actions, minlength=3) / n
    assert np.all(np.abs(counts - pi) < 5.0 * np.sqrt(pi * (1.0 - pi) / n))
    assert abs(returns.mean() - expected_return(theta, mu)) < 5.0 * returns.std() / math.sqrt(n)
    exact = policy_gradient(theta, mu)
    for b in (0.0, 1.5, -3.0):
        g = reinforce_estimates(theta, actions, returns, b)
        se = g.std(axis=0) / math.sqrt(n)
        assert np.all(np.abs(g.mean(axis=0) - exact) < 5.0 * se)


@app.function
def test_variance_formula_matches_monte_carlo():
    # The mean of ||g - grad J||^2 over n episodes estimates the variance without bias. A bound of 5 standard
    # errors fails a correct formula with a probability below 1e-6 for each case.
    mu, sigma = task()
    n = 400_000
    cases = [(np.array([0.5, 0.0, -0.5]), 0.0, 0.0), (np.array([0.5, 0.0, -0.5]), 1.4, 0.0),
             (np.array([-1.0, 2.0, 0.3]), 3.0, 0.0), (np.array([0.0, 0.0, 0.0]), 0.0, 4.0)]
    for i, (theta, b, c) in enumerate(cases):
        actions, returns = sample_episodes(theta, mu, sigma, n, c=c, seed=50 + i)
        d = reinforce_estimates(theta, actions, returns, b) - policy_gradient(theta, mu)
        sq = np.sum(d ** 2, axis=1)
        assert abs(sq.mean() - estimator_variance(theta, mu, sigma, b, c)) < 5.0 * sq.std() / math.sqrt(n)


@app.function
def test_best_baseline_is_the_grid_minimum():
    # Brute force: the variance on a grid of b with the step 0.001 has its minimum at best_baseline.
    # With equal probabilities, all scores have the same length, so b* is the plain mean return J.
    # A nearly certain policy gives the rare grasps the long scores, so b* moves far from J, toward their returns.
    mu, sigma = task()
    grid = np.arange(-3.0, 6.0, 0.001)
    for theta in (np.array([0.5, 0.0, -0.5]), np.array([-1.0, 2.0, 0.3]), np.array([2.0, -2.0, 0.0]),
                  np.array([-3.0, -3.0, 3.0])):
        v = estimator_variance(theta, mu, sigma, grid)
        assert abs(grid[np.argmin(v)] - best_baseline(theta, mu)) <= 0.001
        assert estimator_variance(theta, mu, sigma, best_baseline(theta, mu)) <= v.min() + 1e-12
    for c in (0.0, 4.0):
        assert abs(best_baseline(np.zeros(3), mu, c) - expected_return(np.zeros(3), mu, c)) < 1e-12
    sure = np.array([-3.0, -3.0, 3.0])
    assert best_baseline(sure, mu) < expected_return(sure, mu) - 0.5
    assert best_baseline(sure, mu) < 0.5 * (mu[0] + mu[1]) + 0.01


@app.function
def test_first_update_follows_the_gradient_on_average():
    # 200,000 robots make one update from theta = 0 with b = 0. The mean step divided by alpha must match the
    # exact gradient within 5 standard errors, also with the bonus c = 4. False failure: below 1e-5 for 6 checks.
    mu, sigma = task()
    alpha, n = 0.1, 200_000
    for c in (0.0, 4.0):
        step = reinforce_run(mu, sigma, c, alpha, 1, n, 13, False)["theta"] / alpha
        se = step.std(axis=0) / math.sqrt(n)
        assert np.all(np.abs(step.mean(axis=0) - policy_gradient(np.zeros(3), mu)) < 5.0 * se)


@app.function
def test_average_baseline_cancels_the_common_reward():
    # The average of earlier returns contains c, so G - b does not. With the same random numbers, the runs with
    # c = 0 and c = 7 agree up to rounding. A rounding error flips a sampled grasp only if u lies within about
    # 1e-13 of a boundary: probability below 1e-8. Without the baseline, the two runs differ.
    mu, sigma = task()
    same = [reinforce_run(mu, sigma, c, 0.2, 200, 25, 9, True)["p_best"] for c in (0.0, 7.0)]
    assert np.max(np.abs(same[0] - same[1])) < 1e-9
    plain = [reinforce_run(mu, sigma, c, 0.2, 200, 25, 9, False)["p_best"] for c in (0.0, 7.0)]
    assert np.max(np.abs(plain[0] - plain[1])) > 0.1


@app.function
def test_vectorized_run_matches_a_plain_loop():
    # The same algorithm as a plain loop for one robot, with the same random numbers in the same order.
    mu, sigma = task()
    c, alpha, steps, seed = 4.0, 0.3, 60, 21
    for baseline in (True, False):
        fast = reinforce_run(mu, sigma, c, alpha, steps, 1, seed, baseline)
        rng = np.random.default_rng(seed)
        theta, b = [0.0, 0.0, 0.0], 0.0
        for t in range(steps):
            weights = [math.exp(x) for x in theta]
            pi = [w / sum(weights) for w in weights]
            u, eps = rng.random(1)[0], rng.standard_normal(1)[0]
            a = 0 if u < pi[0] else (1 if u < pi[0] + pi[1] else 2)
            g_return = mu[a] + c + sigma * eps
            if baseline and t == 0:
                b = g_return
            push = g_return - b if baseline else g_return
            theta = [theta[k] + alpha * push * ((1.0 if k == a else 0.0) - pi[k]) for k in range(3)]
            if baseline:
                b += (g_return - b) / (t + 1)
        assert np.max(np.abs(fast["theta"][0] - np.array(theta))) < 1e-9


@app.function
def test_episode_gradient_matches_finite_differences():
    # Two-step task: central differences of J against the score formula. Reward-to-go, the whole return and
    # baselines of the state all give the same gradient. The transition probabilities never get differentiated.
    rng = np.random.default_rng(14)
    h = 1e-6
    for _ in range(5):
        theta0, theta1 = rng.normal(0.0, 1.0, 2), rng.normal(0.0, 1.0, (2, 2))
        fd0 = np.array([(episode_return(theta0 + h * e, theta1) - episode_return(theta0 - h * e, theta1)) / (2 * h)
                        for e in np.eye(2)])
        fd1 = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                d = np.zeros((2, 2))
                d[i, j] = h
                fd1[i, j] = (episode_return(theta0, theta1 + d) - episode_return(theta0, theta1 - d)) / (2 * h)
        for reward_to_go, b0, b1 in [(True, 0.0, (0.0, 0.0)), (False, 0.0, (0.0, 0.0)), (True, 0.7, (-0.3, 1.2))]:
            g0, g1 = episode_policy_gradient(theta0, theta1, b0, b1, reward_to_go)
            assert np.max(np.abs(g0 - fd0)) < 1e-7 and np.max(np.abs(g1 - fd1)) < 1e-7


@app.function
def test_ppo_ratio_gradient_is_the_score_at_the_old_policy():
    # At theta = theta_old, the gradient of PPO's ratio r(theta) A is score * A (central differences).
    # The clipped objective has the same gradient there: r = 1 lies inside the clip range [1 - eps, 1 + eps].
    rng = np.random.default_rng(15)
    h = 1e-6
    for _ in range(20):
        theta_old, a, adv = rng.normal(0.0, 1.5, 3), int(rng.integers(3)), float(rng.normal())
        fd = np.array([(ppo_ratio(theta_old + h * e, theta_old, a) - ppo_ratio(theta_old - h * e, theta_old, a))
                       / (2 * h) for e in np.eye(3)])
        assert np.max(np.abs(fd * adv - score(theta_old, a) * adv)) < 1e-8
        fd_clip = np.array([(ppo_clip_objective(theta_old + h * e, theta_old, a, adv)
                             - ppo_clip_objective(theta_old - h * e, theta_old, a, adv)) / (2 * h)
                            for e in np.eye(3)])
        assert np.max(np.abs(fd_clip - score(theta_old, a) * adv)) < 1e-8


@app.function
def test_push_gradient_matches_finite_differences():
    # Central differences of the closed form J(theta) = -k^2 ((theta - a*)^2 + s^2); J is quadratic, so the
    # difference is exact up to rounding.
    h = 1e-5
    for k, x_star in [(1.0, 1.0), (2.0, -0.5), (0.5, 3.0)]:
        for theta in (-1.0, 0.0, 0.7, 2.5):
            for s in (0.05, 0.3, 1.0):
                fd = (push_mean_return(theta + h, s, k, x_star) - push_mean_return(theta - h, s, k, x_star)) / (2 * h)
                assert abs(fd - push_gradient(theta, k, x_star)) < 1e-6


@app.function
def test_both_push_estimates_are_unbiased_and_match_their_variances():
    # 400,000 seeded draws per case. The mean of each estimate lies within 5 standard errors of the exact gradient,
    # and the mean squared deviation within 5 standard errors of the closed-form variance. For 4 cases and 4 checks,
    # a correct formula fails with a probability below 1e-5 (normal tails of means of 400,000 draws).
    task_ = push_task()
    k, x_star, sigma = task_["k"], task_["x_star"], task_["sigma"]
    n = 400_000
    rng = np.random.default_rng(31)
    for theta, s, b in [(0.5, 0.3, 0.0), (0.5, 0.1, None), (1.2, 0.6, -1.0), (0.0, 1.0, None)]:
        b = float(push_best_baseline(theta, s, k, x_star)) if b is None else b
        eps, eta = rng.standard_normal(n), rng.standard_normal(n)
        exact = push_gradient(theta, k, x_star)
        for g, var in [(score_function_samples(theta, s, eps, eta, k, x_star, sigma, b),
                        score_function_variance(theta, s, k, x_star, sigma, b)),
                       (pathwise_samples(theta, s, eps, k, x_star), pathwise_variance(s, k))]:
            assert abs(g.mean() - exact) < 5.0 * g.std() / math.sqrt(n)
            sq = (g - exact) ** 2
            assert abs(sq.mean() - float(var)) < 5.0 * sq.std() / math.sqrt(n)


@app.function
def test_push_best_baseline_is_the_grid_minimum():
    # Brute force on a grid of b with the step 0.001, and the 1/s^2 growth: below s = 0.1 the score-function
    # variance at its best b more than doubles when s halves, while the pathwise variance falls by 4.
    task_ = push_task()
    k, x_star, sigma = task_["k"], task_["x_star"], task_["sigma"]
    grid = np.arange(-8.0, 2.0, 0.001)
    for theta, s in [(0.5, 0.3), (0.0, 0.8), (1.4, 0.1)]:
        v = score_function_variance(theta, s, k, x_star, sigma, grid)
        assert abs(grid[np.argmin(v)] - float(push_best_baseline(theta, s, k, x_star))) <= 0.001
    for s in (0.02, 0.05, 0.1):
        best = [float(score_function_variance(0.5, x, k, x_star, sigma, push_best_baseline(0.5, x, k, x_star)))
                for x in (s, s / 2)]
        assert best[1] > 2.0 * best[0]
        assert abs(float(pathwise_variance(s, k)) / float(pathwise_variance(s / 2, k)) - 4.0) < 1e-12


@app.function
def test_a_wrong_model_gain_moves_the_end_of_the_pathwise_run():
    # The mean pathwise estimate through the gain k (1 + delta) is -2 k' (k' theta - x_star): zero at x_star / k',
    # not at a* = x_star / k. The seeded runs are deterministic. With delta = 0.25 the pathwise run settles at 0.8;
    # its last 30 steps scatter by about 0.02, so the tolerance 0.03 on their mean is loose. The true best push is 1.
    task_, run = push_task(), push_settings()
    k, x_star, sigma = task_["k"], task_["x_star"], task_["sigma"]
    for delta in (-0.2, 0.0, 0.25):
        k_model = k * (1.0 + delta)
        eps = np.random.default_rng(5).standard_normal(400_000)
        g = pathwise_samples(x_star / k_model, 0.3, eps, k_model, x_star)
        assert abs(g.mean()) < 5.0 * g.std() / math.sqrt(eps.size)
    out = push_ascent(0.3, 0.25, 16, run["steps"], run["alpha"], run["theta0"], run["seed"], k, x_star, sigma)
    assert abs(out["pathwise"][-30:].mean() - x_star / (1.25 * k)) < 0.03
    assert abs(out["score"][-30:].mean() - x_star / k) < 0.1
    again = push_ascent(0.3, 0.25, 16, run["steps"], run["alpha"], run["theta0"], run["seed"], k, x_star, sigma)
    assert np.array_equal(out["score"], again["score"]) and np.array_equal(out["pathwise"], again["pathwise"])


@app.function
def test_dashed_marks_keep_the_state_before_the_last_change():
    # A scripted session with the documented TangleLatex behavior: committed_values keeps the old values
    # only while a number is held, and equals values after the release or after a typed value.
    start, held, released, typed = {"x": 0.0}, {"x": 0.5}, {"x": 1.0}, {"x": -2.0}
    history, dashed = before_last_change([], start, start)
    assert dashed == start
    history, dashed = before_last_change(history, held, start)
    assert dashed == start
    history, dashed = before_last_change(history, released, released)
    assert dashed == start and history == [start, released]
    history, dashed = before_last_change(history, typed, typed)
    assert dashed == released and history == [released, typed]


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Footing: the gradient (-0.17, 0, +0.17) at theta = 0 and the three steps.
    mu, sigma = task()
    zero = np.zeros(3)
    grad = policy_gradient(zero, mu)
    assert np.allclose(np.round(grad, 2), [-0.17, 0.0, 0.17])
    j0 = expected_return(zero, mu)
    assert expected_return(np.array([-0.01, 0.0, 0.01]), mu) > j0 > expected_return(np.array([0.01, 0.0, -0.01]), mu)
    assert abs(expected_return(np.full(3, 0.01), mu) - j0) < 1e-12
    # Footing: the mean return 1.75 of the chances (0.25, 0.75); the traps 1.5 (equal chances) and 2.
    two = np.array([0.0, math.log(3.0)])
    assert np.allclose(softmax(two), [0.25, 0.75]) and abs(expected_return(two, [1.0, 2.0]) - 1.75) < 1e-12
    assert abs(expected_return(np.zeros(2), [1.0, 2.0]) - 1.5) < 1e-12
    # Section 1: a shift keeps pi; a step of 0.5 along the score of a grasp with pi = 0.99 and with pi = 1/3.
    theta = np.array([0.8, 0.2, -0.5])
    assert np.max(np.abs(softmax(theta + 1.0) - softmax(theta))) < 1e-12
    sure = np.array([0.0, 0.0, math.log(198.0)])
    assert abs(softmax(sure)[2] - 0.99) < 1e-12
    assert abs(np.linalg.norm(score(sure, 2)) - 0.012) < 5e-4
    step = score_step_size()
    gain_sure = softmax(sure + step * score(sure, 2))[2] - 0.99
    assert step == 0.5 and 6.5e-5 < gain_sure < 7.5e-5
    assert abs(softmax(zero + step * score(zero, 2))[2] - 1.0 / 3.0 - 0.119) < 5e-4
    # Section 2: b = 0 and b = J give the same exact mean estimate, the gradient.
    pi = softmax(theta)
    for b in (0.0, expected_return(theta, mu)):
        mean = sum(pi[a] * score(theta, a) * (mu[a] - b) for a in range(3))
        assert np.max(np.abs(mean - policy_gradient(theta, mu))) < 1e-12
    # Section 2: the spreads of one push estimate at theta = 0.5 for s = 0.30 and s = 0.05.
    p = push_task()
    k, x_star, sig, th = p["k"], p["x_star"], p["sigma"], p["theta"]
    sf = [math.sqrt(float(score_function_variance(th, s, k, x_star, sig, push_best_baseline(th, s, k, x_star))))
          for s in (0.3, 0.05)]
    pw = [math.sqrt(float(pathwise_variance(s, k))) for s in (0.3, 0.05)]
    assert th == 0.5 and [round(x, 2) for x in sf] == [2.31, 10.10] and [round(x, 2) for x in pw] == [0.6, 0.1]
    # Section 3: the seeded runs at c = 4 and c = 10. The blue mean curve agrees up to rounding; a rounding error flips
    # a sampled grasp only if u lies within about 1e-13 of a boundary: probability below 1e-8.
    alpha = learner_start()["alpha"]
    low, high = learning_curves(mu, sigma, 4.0, alpha), learning_curves(mu, sigma, 10.0, alpha)
    assert np.max(np.abs(low["with"]["mean"] - high["with"]["mean"])) < 1e-9
    assert (low["without"]["wrong"], high["without"]["wrong"], learning_setup()["runs"]) == (12, 18, 25)
    ratio = [estimator_variance(zero, mu, sigma, 0.0, c) / estimator_variance(zero, mu, sigma, expected_return(zero, mu, c), c)
             for c in (4.0, 10.0)]
    assert [round(x) for x in ratio] == [92, 398]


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
    _mu, _sigma = task()
    _names = grasp_names()
    mo.md(rf"""
    # Policy gradient, REINFORCE and the baseline

    A robot can learn a skill by trial. It tries an action, receives a reward, and makes good actions more likely.
    The policy gradient tells the robot how to change its policy. REINFORCE estimates that gradient from episodes.
    A good baseline makes the estimate much less noisy and keeps its mean.

    | Where this idea lives in the repository | File |
    |---|---|
    | RL lesson: the PPO exercise and its teach-back questions | [`reinforcement_learning/README.md`](../../reinforcement_learning/README.md) |
    | PPO exercise: `compute_surrogate_loss` weights each action by its advantage | [`reinforcement_learning/exercises/ex3_ppo.py`](../../reinforcement_learning/exercises/ex3_ppo.py) |
    | The PPO paper as code: `ratio` and `l_cpi` | [`reinforcement_learning/rl/ppo_reference.py`](../../reinforcement_learning/rl/ppo_reference.py) |
    | The advantages of PPO: `compute_returns` | [`reinforcement_learning/rl/buffers.py`](../../reinforcement_learning/rl/buffers.py) |
    | PoRA REINFORCE exercise: full return, reward-to-go, baseline | [`third_party/pora-exercises/ch18/exercises/reinforce.py`](https://github.com/StanfordASL/pora-exercises/blob/main/ch18/exercises/reinforce.py) |
    | PoRA cart-pole notebook: it trains the REINFORCE agent | [`third_party/pora-exercises/ch18/exercises/cartpole_balance.ipynb`](https://github.com/StanfordASL/pora-exercises/blob/main/ch18/exercises/cartpole_balance.ipynb) |
    | Gradient through a learned world model against REINFORCE, measured on a cart: Stages 1 and 2 | [`integrations/xsoma/README.md`](../../integrations/xsoma/README.md) |
    | `pathwise_gradient` and `score_function_gradient` of that cart | [`integrations/xsoma/imagination.py`](../../integrations/xsoma/imagination.py) |

    Notation: a gripper picks one of three grasps $a$: {_names[0]} (1), {_names[1]} (2) or {_names[2]} (3).
    One try is one episode with one step, and its return $G$ is the reward of that step.
    Grasp $a$ gives the mean return $\mu_a$, with $\mu = ({_mu[0]:.1f},\ {_mu[1]:.1f},\ {_mu[2]:.1f})$.
    Each return has Gaussian noise with the standard deviation $\sigma = {_sigma:.1f}$.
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
    ## 1. Softmax: preferences become probabilities

    The robot will learn by small steps of gradient ascent on free numbers.
    But probabilities must stay positive and sum to 1. How can free numbers give valid probabilities?
    Give each grasp a preference $\theta_a$. The softmax turns the preferences into probabilities (T1):

    $$\pi_\theta(a) = \frac{e^{\theta_a}}{\sum_{a'} e^{\theta_{a'}}}.$$

    For every real $\theta$, each probability is positive, and the three sum to 1 (T2). So gradient ascent can move $\theta$ freely.
    Only differences of preferences count: a shift of all $\theta_a$ by the same amount changes nothing.
    Which direction in $\theta$ makes a tried grasp more likely? The log rule (T3) gives it.
    The gradient of $\log \pi_\theta(a)$ is the score, $\nabla_\theta \log \pi_\theta(a) = e_a - \pi_\theta$.
    The vector $e_a$ has a 1 at position $a$ and 0 elsewhere. A small step along the score makes grasp $a$ more likely.

    Sources: Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd ed., section 2.8 and equation 13.2.
    Sutton and Barto write $b$ for the index $a'$. Here, $b$ names the baseline of section 2.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    _preference = {"min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": STATE}
    policy = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"\pi_\theta(a) = \frac{e^{\theta_a}}{\sum_{a'} e^{\theta_{a'}}}, \qquad "
                r"\theta = \big(\note{n1}{\tangle{t1}},\ \note{n2}{\tangle{t2}},\ \note{n3}{\tangle{t3}}\big) \\"
                r"\nabla_\theta \log \pi_\theta(\note{na}{\tangle{a}}) = e_a - \pi_\theta"
                r"\end{gathered}"
            ),
            parameters={
                "t1": {**_preference, "value": 0.8},
                "t2": {**_preference, "value": 0.2},
                "t3": {**_preference, "value": -0.5},
                "a": {"value": 3, "min_value": 1, "max_value": 3, "step": 1, "digits": 0, "pixels_per_step": 14,
                      "color": DATA},
            },
            notes={
                "n1": "preference: top grasp",
                "n2": "preference: side grasp",
                "n3": "preference: pinch grasp",
                "na": "the grasp the robot tried",
            },
            theme="light",
        )
    )
    # The dashed marks need the values before the last change: committed_values keeps them only during a drag.
    get_policy_history, set_policy_history = mo.state([])
    return get_policy_history, policy, set_policy_history


@app.cell(hide_code=True)
def _(ObservablePlot, get_policy_history, mo, policy, set_policy_history):
    _v = policy.values
    _history, _v0 = before_last_change(get_policy_history(), _v, policy.committed_values)
    if _history != get_policy_history():
        set_policy_history(_history)
    _names = list(grasp_names())
    theta_now = np.array([_v["t1"], _v["t2"], _v["t3"]])
    tried = int(round(_v["a"])) - 1
    _theta0 = np.array([_v0["t1"], _v0["t2"], _v0["t3"]])
    _tried0 = int(round(_v0["a"])) - 1
    pi_now, score_now = softmax(theta_now), score(theta_now, tried)
    _parts = [f"θ{_i} {_n}" for _i, _n in zip("₁₂₃", _names)]
    _bars = [{"name": _n, "p": float(_p), "tried": _i == tried} for _i, (_n, _p) in enumerate(zip(_names, pi_now))]
    _bars0 = [{"name": _n, "p": float(_p)} for _n, _p in zip(_names, softmax(_theta0))]
    _rows = [{"name": _n, "g": float(_g)} for _n, _g in zip(_parts, score_now)]
    _rows0 = [{"name": _n, "g": float(_g)} for _n, _g in zip(_parts, score(_theta0, _tried0))]
    probability_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 48, marginBottom: 42, style: { fontSize: "12px" },
            x: { domain: names, label: "grasp a →", labelOffset: 36, padding: 0.35 },
            y: { domain: [0, 1], grid: true, label: "↑ probability π(a)" },
            marks: [
                Plot.barY(bars, { x: "name", y: "p", fill: "#a23b78", fillOpacity: 0.75 }),
                Plot.barY(bars.filter((d) => d.tried), { x: "name", y: "p", fill: "none", stroke: "#147a68",
                                                         strokeWidth: 3 }),
                Plot.barY(before, { x: "name", y: "p", fill: "none", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.text(bars, { x: "name", y: "p", text: (d) => d.p.toFixed(3), dy: -9, fill: "#a23b78",
                                  fontSize: 12 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars, "before": _bars0, "names": _names},
        width=440,
        height=280,
    )
    score_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 48, marginBottom: 42, style: { fontSize: "12px" },
            x: { domain: parts, label: "preference θₖ →", labelOffset: 36, padding: 0.35 },
            y: { domain: [-1, 1], grid: true, label: "↑ score: ∂ log π(a) / ∂θₖ" },
            marks: [
                Plot.barY(rows, { x: "name", y: "g", fill: "#246bce", fillOpacity: 0.75 }),
                Plot.barY(before, { x: "name", y: "g", fill: "none", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleY([0], { stroke: "#222222" }),
                Plot.text(rows.filter((d) => d.g >= 0), { x: "name", y: "g", text: (d) => "+" + d.g.toFixed(3),
                                                          dy: -9, fill: "#246bce", fontSize: 12 }),
                Plot.text(rows.filter((d) => d.g < 0), { x: "name", y: "g", text: (d) => d.g.toFixed(3),
                                                         dy: 11, fill: "#246bce", fontSize: 12 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _rows0, "parts": _parts},
        width=440,
        height=280,
    )
    mo.vstack(
        [
            policy,
            mo.hstack([probability_plot, score_plot], justify="start", align="end", gap=1, wrap=True),
            mo.md(
                rf"""
                $\pi_\theta = ({pi_now[0]:.3f},\ {pi_now[1]:.3f},\ {pi_now[2]:.3f})$, and the score of grasp {tried + 1} is
                $({score_now[0]:+.3f},\ {score_now[1]:+.3f},\ {score_now[2]:+.3f})$.
                Left: the magenta bars are the probabilities, and a teal outline marks the tried grasp $a$.
                Right: the blue bars are the score, the direction in $\theta$ that makes grasp $a$ more likely.
                Dashed gray outlines show both plots before your last change of a number.
                """
            ),
        ],
        gap=0.6,
    )
    return pi_now, score_now, theta_now, tried


@app.cell(hide_code=True)
def _(mo, pi_now, score_now, theta_now, tried):
    _step = score_step_size()
    _after = softmax(theta_now + _step * score_now)[tried]
    # The gain is always positive. Near pi = 1 it is tiny, so small gains get a power of ten.
    _gain = _after - pi_now[tried]
    _power = math.floor(math.log10(max(_gain, 1e-300)))
    _gain_text = f"{_gain:.3f}" if _power >= -2 else rf"{_gain / 10 ** _power:.1f} \times 10^{{{_power}}}"
    mo.md(rf"""
    **Analogy.** Each grasp buys $e^{{\theta_a}}$ lottery tickets, and the draw picks one ticket.
    The chance of a grasp is its share of all tickets. If every grasp doubles its tickets, no chance changes.
    One more ticket for grasp $a$ raises its chance and lowers the chance of each other grasp.

    **Do.** Predict first, then drag to check:

    1. Write down $\pi_\theta$. Add 1 to each preference. Is the new $\pi_\theta$ the same as your note?
    2. Raise $\theta_3$ by 1. By what factor do the odds $\pi_\theta(3)/\pi_\theta(1)$ grow?
    3. Set $a = 3$ and drag $\theta_3$ to 3. How long are the blue bars now?

    **Observe.** The odds are $\pi_\theta(3)/\pi_\theta(1) = e^{{\theta_3 - \theta_1}} = {pi_now[2] / pi_now[0]:.3f}$.
    The parts of the score sum to ${abs(score_now.sum()):.3f}$: a gain for one grasp is a loss for the others.
    A step of {_step} along the score raises $\pi_\theta({tried + 1})$ by ${_gain_text}$, to {_after:.3f}.
    The score has the length {np.linalg.norm(score_now):.3f} now.
    A grasp with a probability near 1 has a short score, so the robot learns little from it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_softmax = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_softmax])
    return (check_softmax,)


@app.cell(hide_code=True)
def _(check_softmax, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_softmax.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The policy gradient and the baseline

    Section 1 tells how to make one grasp more likely. But which grasps should become more likely?
    The robot wants a large mean return $J(\theta) = \mathbb{E}[G]$, a sum over grasps (T4).
    It cannot compute $J$: it sees only the returns of the grasps it tries.
    The log rule (T3) turns the gradient of $J$ into a mean over episodes, so samples can estimate it:

    $$\nabla_\theta J = \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a \mid s)\,(G - b)\big].$$

    The task has one state $s$, so $\pi_\theta(a \mid s) = \pi_\theta(a)$.
    One episode gives one sample $g = \nabla_\theta \log \pi_\theta(a)\,(G - b)$. REINFORCE averages $N$ samples to the estimate $\hat g$.
    Each sample pushes $\theta$ along the score of the tried grasp. The factor $G - b$ sets the size and the sign of the push.
    The probabilities sum to 1 (T2), so $\mathbb{E}[\nabla_\theta \log \pi_\theta(a)] = 0$.
    So the baseline $b$ does not change the mean of $g$.
    It changes the spread: the root mean square distance of $\hat g$ from $\nabla_\theta J$.

    The policy $\pi_\theta$ comes from section 1.
    Sources: Williams (1992), *Machine Learning* 8; Sutton and Barto, sections 13.2 to 13.4.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    estimator = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"\nabla_\theta J = \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a \mid s)\,"
                r"(G - \note{nb}{\tangle{b}})\big] \\"
                r"\hat g = \frac{1}{N} \sum_{i=1}^{N} \nabla_\theta \log \pi_\theta(a_i)\,(G_i - b), \qquad "
                r"N = \note{nn}{\tangle{n}}"
                r"\end{gathered}"
            ),
            parameters={
                "b": {"value": 0.0, "min_value": -2, "max_value": 4, "step": 0.1, "digits": 1, "color": STATE},
                "n": {"value": 40, "min_value": 1, "max_value": 400, "step": 1, "digits": 0, "pixels_per_step": 4,
                      "color": DATA},
            },
            notes={"nb": "baseline: a guess of the mean return", "nn": "episodes in one estimate"},
            theme="light",
        )
    )
    # The dashed marks need the values before the last change: committed_values keeps them only during a drag.
    get_estimator_history, set_estimator_history = mo.state([])
    return estimator, get_estimator_history, set_estimator_history


@app.cell(hide_code=True)
def _(ObservablePlot, estimator, get_estimator_history, mo, set_estimator_history, theta_now):
    _mu, _sigma = task()
    _v = estimator.values
    _history, _v0 = before_last_change(get_estimator_history(), _v, estimator.committed_values)
    if _history != get_estimator_history():
        set_estimator_history(_history)
    b_now, n_now = _v["b"], int(round(_v["n"]))
    _b0, _n0 = _v0["b"], int(round(_v0["n"]))
    grad_true = policy_gradient(theta_now, _mu)
    _actions, _returns = sample_episodes(theta_now, _mu, _sigma, n_now)
    _g = reinforce_estimates(theta_now, _actions, _returns, b_now)
    g_hat = _g.mean(axis=0)
    _a0, _r0 = sample_episodes(theta_now, _mu, _sigma, _n0)
    _g_hat0 = reinforce_estimates(theta_now, _a0, _r0, _b0).mean(axis=0)
    j_now, b_star = expected_return(theta_now, _mu), best_baseline(theta_now, _mu)
    spread_one = math.sqrt(estimator_variance(theta_now, _mu, _sigma, b_now))
    # Each episode's estimate lies on the line of its grasp's score: the gray lines.
    _half = 2.0
    _spokes, _labels = [], []
    for _k, _name in enumerate(grasp_names()):
        _d = score(theta_now, _k)[[0, 2]]
        _d = _d / max(abs(_d[0]), abs(_d[1]))
        _spokes += [{"name": _name, "x": float(-0.95 * _half * _d[0]), "y": float(-0.95 * _half * _d[1])},
                    {"name": _name, "x": float(0.95 * _half * _d[0]), "y": float(0.95 * _half * _d[1])}]
        _labels.append({"name": _name, "x": float(0.8 * _half * _d[0]), "y": float(0.8 * _half * _d[1])})
    _samples = [{"x": float(_p[0]), "y": float(_p[2])} for _p in _g]
    # The plot clips dots outside its box. The caption counts them, so the cloud does not look smaller than it is.
    _outside = int(np.sum((np.abs(_g[:, 0]) > _half) | (np.abs(_g[:, 2]) > _half)))
    _verb = "lies" if _outside == 1 else "lie"
    _outside_text = f"{_outside} of the {n_now} teal dots {_verb} outside the plot." if _outside else ""
    cloud_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 48, marginRight: 20, marginBottom: 42,
            style: { fontSize: "12px" },
            x: { domain: [-half, half], grid: true, label: "push on θ₁ (top) →", labelOffset: 36 },
            y: { domain: [-half, half], grid: true, label: "↑ push on θ₃ (pinch)" },
            marks: [
                Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.line(spokes, { x: "x", y: "y", z: "name", stroke: "#999999", strokeDasharray: "2,3" }),
                Plot.text(labels, { x: "x", y: "y", text: "name", fill: "#777777", fontSize: 11, dy: -9,
                                    stroke: "white", strokeWidth: 3, paintOrder: "stroke" }),
                Plot.dot(samples, { x: "x", y: "y", r: 3, fill: "#147a68", fillOpacity: 0.55, clip: true }),
                Plot.dot([before], { x: "x", y: "y", r: 8, stroke: "#888888", strokeDasharray: "3,2",
                                     strokeWidth: 1.5 }),
                Plot.dot([truth], { x: "x", y: "y", r: 4, fill: "#222222" }),
                Plot.dot([mean], { x: "x", y: "y", r: 8, stroke: "#246bce", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={
            "samples": _samples,
            "spokes": _spokes,
            "labels": _labels,
            "half": _half,
            "truth": {"x": float(grad_true[0]), "y": float(grad_true[2])},
            "mean": {"x": float(g_hat[0]), "y": float(g_hat[2])},
            "before": {"x": float(_g_hat0[0]), "y": float(_g_hat0[2])},
        },
        width=420,
        height=424,
    )
    _bs = np.linspace(-2.0, 4.0, 121)
    _var = estimator_variance(theta_now, _mu, _sigma, _bs)
    _curve = [{"b": float(_b), "s": float(math.sqrt(_x / n_now))} for _b, _x in zip(_bs, _var)]
    _curve0 = [{"b": float(_b), "s": float(math.sqrt(_x / _n0))} for _b, _x in zip(_bs, _var)]
    _top = 1.08 * max(_row["s"] for _row in _curve + _curve0)
    spread_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 52, marginBottom: 42, style: { fontSize: "12px" },
            x: { domain: [-2, 4], label: "baseline b →", labelOffset: 36 },
            y: { domain: [0, top], grid: true, label: "↑ spread of ĝ" },
            marks: [
                Plot.ruleX([J], { stroke: "#222222", strokeWidth: 1.5 }),
                Plot.text([J], { x: (d) => d, y: top, text: () => "mean return J", dx: 5, dy: 8,
                                 textAnchor: "start", fill: "#222222", fontSize: 12 }),
                Plot.line(before, { x: "b", y: "s", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "b", y: "s", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot([best], { x: "b", y: "s", r: 6, stroke: "#222222", strokeWidth: 2, fill: "white" }),
                Plot.text([best], { x: "b", y: "s", text: () => "b*", dy: 16, fill: "#222222", fontSize: 12 }),
                Plot.dot([then], { x: "b", y: "s", r: 6, stroke: "#888888", strokeDasharray: "2,2" }),
                Plot.dot([now], { x: "b", y: "s", r: 6, fill: "#246bce" }),
            ],
        })
        """,
        variables={
            "curve": _curve,
            "before": _curve0,
            "top": _top,
            "J": j_now,
            "best": {"b": b_star, "s": math.sqrt(estimator_variance(theta_now, _mu, _sigma, b_star) / n_now)},
            "now": {"b": b_now, "s": spread_one / math.sqrt(n_now)},
            "then": {"b": _b0, "s": math.sqrt(estimator_variance(theta_now, _mu, _sigma, _b0) / _n0)},
        },
        width=520,
        height=424,
    )
    mo.vstack(
        [
            estimator,
            mo.hstack([cloud_plot, spread_plot], justify="start", align="end", gap=1, wrap=True),
            mo.md(
                rf"""
                $\nabla_\theta J = ({grad_true[0]:+.3f},\ {grad_true[1]:+.3f},\ {grad_true[2]:+.3f})$.
                The average of the {n_now} episodes is $\hat g = ({g_hat[0]:+.3f},\ {g_hat[1]:+.3f},\ {g_hat[2]:+.3f})$.
                One episode has the spread {spread_one:.3f}, and $\hat g$ has the spread {spread_one:.3f}$/\sqrt{{N}}$ = {spread_one / math.sqrt(n_now):.3f}.
                Left: each teal dot shows one episode by its push on $\theta_1$ and $\theta_3$. The push on $\theta_2$ is minus their sum.
                The blue ring is $\hat g$, and the black dot is $\nabla_\theta J$.
                The dotted gray lines are the score directions of the three grasps. {_outside_text}
                Right: the orange curve is the spread of $\hat g$ for each $b$, at this $N$. The blue dot is your $b$.
                The black line marks the mean return $J$, and the black ring marks the best constant baseline $b^*$.
                Dashed gray marks show both plots before your last change of $b$ or $N$.
                """
            ),
        ],
        gap=0.6,
    )
    return b_now, b_star, g_hat, grad_true, j_now, n_now


@app.cell(hide_code=True)
def _(b_now, b_star, g_hat, grad_true, j_now, mo, n_now, theta_now):
    _mu, _sigma = task()
    _var_zero = estimator_variance(theta_now, _mu, _sigma, 0.0)
    _var_mean = estimator_variance(theta_now, _mu, _sigma, j_now)
    _var_best = estimator_variance(theta_now, _mu, _sigma, b_star)
    mo.md(rf"""
    **Analogy.** A coach judges each throw against the player's usual result.
    A better throw earns praise, and a worse throw earns blame.
    A second coach praises every throw, and a better throw a little more.
    On average, both coaches teach the same lesson. But the big praise for every throw buries the small differences in noise.

    **Do.** First press Reset under the formula of section 1. Predict, then drag to check:

    1. At $b = 0$, do the teal dots sit near the black dot, or far out on the gray lines? Drag $b$ to 2 and back.
    2. Drag $b$ to the mean return $J$. Does the black dot move? Does the cloud shrink?
    3. Make $N$ four times larger. By what factor does the spread of $\hat g$ fall?

    **Observe.** The mean return is $J = {j_now:.3f}$, and the best constant baseline is $b^* = {b_star:.3f}$.
    At $b = J$, one episode has {100 * _var_mean / _var_zero:.0f} % of the variance at $b = 0$, and at $b^*$ it has {100 * _var_best / _var_zero:.0f} %.
    So $b = 0$ needs {_var_zero / _var_best:.1f} times as many episodes as $b^*$ for the same spread.
    The true gradient has the length {np.linalg.norm(grad_true):.3f}.
    With $b = {b_now:.1f}$ and $N = {n_now}$, the estimate $\hat g$ misses it by {np.linalg.norm(g_hat - grad_true):.3f}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _p = push_task()
    mo.md(rf"""
    The estimate $\hat g$ needs only returns. It never asks how the return changes when the action changes.
    A robot with a smooth model of its task can ask that question.
    Take a continuous action: the robot pushes a cup with the force $a$, and the cup slides $x = k\,a$.
    The return is $G = -(k a - x^\star)^2 + \sigma\eta$, with $k = {_p["k"]:.1f}$ and $x^\star = {_p["x_star"]:.1f}$.
    The noise $\sigma = {_p["sigma"]:.1f}$ is the noise of the grasps.
    A Gaussian policy pushes with $a = \theta + s\,\varepsilon$. Both $\varepsilon$ and $\eta$ are standard normal.
    The score of this policy is $\varepsilon / s$, so REINFORCE uses $g_{{\text{{SF}}}} = (\varepsilon / s)\,(G - b)$.
    A second estimate follows the chain rule through a model of the push: $g_{{\text{{PW}}}} = d\hat G / da$.
    Its name is the pathwise gradient. With the true gain, $\hat k = k$, both estimates have the mean $\nabla_\theta J$.
    Their spreads differ. The score $\varepsilon / s$ grows when $s$ shrinks, and $g_{{\text{{PW}}}}$ changes only through $a$.
    A wrong gain $\hat k$ moves the mean of $g_{{\text{{PW}}}}$. More episodes do not remove that bias.
    Sources: Mohamed et al. (2020), *JMLR* 21(132), sections 3 to 5. The last derivation below gives both variances.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    push = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"a &= \theta + \note{ps}{\tangle{s}} \cdot \varepsilon, \qquad g_{\text{SF}} = "
                r"\tfrac{\varepsilon}{s}\,(G - b^\star) \\"
                r"g_{\text{PW}} &= \tfrac{d}{da}\big[-(\hat k a - x^\star)^2\big] \\"
                r"\hat k &= k \cdot (1 + \note{pd}{\tangle{delta}}\,\%), \qquad N = \note{pn}{\tangle{n}}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 0.3, "min_value": 0.05, "max_value": 1.0, "step": 0.01, "digits": 2,
                      "color": UNCERTAINTY},
                "delta": {"value": 20, "min_value": -40, "max_value": 40, "step": 1, "digits": 0, "color": MODEL},
                "n": {"value": 16, "min_value": 1, "max_value": 64, "step": 1, "digits": 0, "color": DATA},
            },
            notes={
                "ps": "exploration noise of the push",
                "pd": "error of the model gain",
                "pn": "episodes in each step",
            },
            theme="light",
        )
    )
    return (push,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, push):
    _p, _run = push_task(), push_settings()
    _k, _xs, _sig, _th = _p["k"], _p["x_star"], _p["sigma"], _p["theta"]
    _v, _v0 = push.values, push.committed_values
    _s, _n = _v["s"], int(round(_v["n"]))
    _grid = np.geomspace(0.03, 1.5, 90)
    _sf = np.sqrt(score_function_variance(_th, _grid, _k, _xs, _sig, push_best_baseline(_th, _grid, _k, _xs)))
    _sf0 = np.sqrt(score_function_variance(_th, _grid, _k, _xs, _sig, 0.0))
    _pw = np.sqrt(pathwise_variance(_grid, _k))
    _names = ["score function, best b*", "score function, b = 0", "pathwise, true model"]
    _rows = []
    for _name, _curve in zip(_names, (_sf, _sf0, _pw)):
        _rows += [{"s": float(_x), "spread": float(_y), "estimate": _name} for _x, _y in zip(_grid, _curve)]
    push_now = {
        "sf": math.sqrt(float(score_function_variance(_th, _s, _k, _xs, _sig, push_best_baseline(_th, _s, _k, _xs)))),
        "pw": math.sqrt(float(pathwise_variance(_s, _k))),
    }
    _spread_push = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 52, marginBottom: 42, style: { fontSize: "12px" },
            color: { legend: true, domain: names, range: ["#b45b1b", "#d9a27a", "#6f5cbd"] },
            x: { type: "log", domain: [0.03, 1.5], tickFormat: "~g", label: "exploration noise s →", labelOffset: 36 },
            y: { type: "log", tickFormat: "~g", grid: true, label: "↑ spread of one estimate" },
            marks: [
                Plot.ruleX([s], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "s", y: "spread", stroke: "estimate", strokeWidth: 2 }),
                Plot.dot(now, { x: "s", y: "spread", fill: "estimate", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "names": _names, "s": _s,
                   "now": [{"s": _s, "spread": push_now["sf"], "estimate": _names[0]},
                           {"s": _s, "spread": push_now["pw"], "estimate": _names[2]}]},
        width=440,
        height=300,
    )
    push_runs = push_ascent(_s, _v["delta"] / 100.0, _n, _run["steps"], _run["alpha"], _run["theta0"], _run["seed"],
                            _k, _xs, _sig)
    _before = push_ascent(_v0["s"], _v0["delta"] / 100.0, int(round(_v0["n"])), _run["steps"], _run["alpha"],
                          _run["theta0"], _run["seed"], _k, _xs, _sig)
    _paths = [{"t": _t, "theta": float(_x), "run": "score function"} for _t, _x in enumerate(push_runs["score"])]
    _paths += [{"t": _t, "theta": float(_x), "run": "pathwise, model k̂"} for _t, _x in enumerate(push_runs["pathwise"])]
    _gone = [{"t": _t, "theta": float(_x)} for _t, _x in enumerate(_before["pathwise"])]
    _path_push = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 52, marginBottom: 42, style: { fontSize: "12px" },
            color: { legend: true, domain: ["score function", "pathwise, model k̂"], range: ["#b45b1b", "#6f5cbd"] },
            x: { domain: [0, steps], label: "update step →", labelOffset: 36 },
            y: { domain: [-0.5, 2], grid: true, label: "↑ mean push θ" },
            marks: [
                Plot.ruleY([best], { stroke: "#222222", strokeDasharray: "6,4" }),
                Plot.ruleY([model], { stroke: "#6f5cbd", strokeDasharray: "2,3" }),
                Plot.line(gone, { x: "t", y: "theta", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(paths, { x: "t", y: "theta", stroke: "run", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={"paths": _paths, "gone": _gone, "steps": _run["steps"], "best": _xs / _k,
                   "model": _xs / (_k * (1.0 + _v["delta"] / 100.0))},
        width=440,
        height=300,
    )
    mo.vstack(
        [
            push,
            mo.hstack([_spread_push, _path_push], justify="start", align="end", gap=1, wrap=True),
            mo.md(
                rf"""
                Left: the spread of one estimate at $\theta = {_th:.1f}$ against $s$, on log axes. The dashed rule marks your $s$.
                Dark orange: REINFORCE with its best constant baseline. Light orange: with $b = 0$. Purple: the pathwise estimate.
                Right: two learners start at $\theta = {_run["theta0"]:.0f}$ and take {_run["steps"]} steps of size {_run["alpha"]}, with the same draws.
                The black dashes mark the true best push $a^\star = x^\star / k$. The dotted purple line marks the best push of the model, $x^\star / \hat k$.
                The dashed gray line is the pathwise run before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return push_now, push_runs


@app.cell(hide_code=True)
def _(mo, push, push_now, push_runs):
    _p = push_task()
    _k, _xs = _p["k"], _p["x_star"]
    _v = push.values
    _k_hat = _k * (1.0 + _v["delta"] / 100.0)
    _end_s, _end_p = float(push_runs["score"][-20:].mean()), float(push_runs["pathwise"][-20:].mean())
    _miss = abs(_k * _xs / _k_hat - _xs)
    mo.md(rf"""
    **Analogy.** A blindfolded archer hears only the score of each arrow. He must vary his aim and compare the scores.
    An archer who sees each arrow land knows at once which way to turn. A bent sight still gives a steady aim, at the wrong spot.

    **Do.** Predict first, then drag to check:

    1. Drag $s$ from 0.30 down to 0.05. Which spread grows, and which one shrinks?
    2. Set the model error to 0. Do the two runs end at the same push?
    3. Set the model error back to 20 % and raise $N$ to 64. Does the purple run reach the black dashes now?

    **Observe.** At $s = {_v["s"]:.2f}$, one score-function estimate has the spread {push_now["sf"]:.3f}, even with $b^\star$.
    One pathwise estimate has the spread {push_now["pw"]:.3f}.
    So REINFORCE needs {(push_now["sf"] / push_now["pw"]) ** 2:.0f} times as many episodes for the same spread.
    Over the last 20 steps, the score-function run sits at $\theta = {_end_s:.3f}$ on average, and the pathwise run at ${_end_p:.3f}$.
    The model has its best push at $x^\star/\hat k = {_xs / _k_hat:.3f}$, the world at $a^\star = {_xs / _k:.3f}$.
    There the real cup misses its target by {_miss:.3f}, whatever $N$ is.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_baseline = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_baseline])
    return (check_baseline,)


@app.cell(hide_code=True)
def _(check_baseline, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_baseline.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _setup = learning_setup()
    mo.md(rf"""
    ## 3. REINFORCE learns, with and without the baseline

    Section 2 judged one estimate at one $\theta$. Does a robot that follows such noisy estimates find the best grasp?
    And how much does the baseline matter over many updates?
    REINFORCE repeats three steps: run one episode, compute $g$, and step $\theta \leftarrow \theta + \alpha\, g$.
    Here two groups of {_setup["runs"]} robots learn side by side. Each robot starts at $\theta = 0$ and learns from {_setup["steps"]} episodes.
    The blue robots use the average of all their earlier returns as $b$. The gray robots use $b = 0$.
    Both groups draw the same random numbers.
    A common reward $c$ adds the same amount to every return, for example a bonus for a safe approach.
    It changes no gradient: $\partial J / \partial \theta_k = \pi_\theta(k)\,(\mu_k + c - J)$, and $J$ grows by $c$ too.
    Without a baseline, it still adds noise.

    Sources: Sutton and Barto, section 2.8 and figure 2.5.
    The PoRA REINFORCE exercise subtracts the mean reward-to-go of each episode instead, and divides by its standard deviation.
    With the one-step episodes of this notebook, that mean equals $G$, and every push would be zero.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    _start = learner_start()
    learner = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"\theta \leftarrow \theta + \note{nalpha}{\tangle{alpha}} \cdot (G - b)\,"
                r"\nabla_\theta \log \pi_\theta(a) \\"
                r"G = \mu_a + \note{nc}{\tangle{c}} + \sigma\,\varepsilon"
                r"\end{gathered}"
            ),
            parameters={
                "alpha": {"value": _start["alpha"], "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2,
                          "color": WEIGHT},
                "c": {"value": _start["c"], "min_value": -10, "max_value": 10, "step": 0.5, "digits": 1,
                      "color": DATA},
            },
            notes={"nalpha": "learning rate: step size per episode", "nc": "common reward of every grasp"},
            theme="light",
        )
    )
    # The dashed marks need the values before the last change: committed_values keeps them only during a drag.
    get_learner_history, set_learner_history = mo.state([])
    return get_learner_history, learner, set_learner_history


@app.cell(hide_code=True)
def _(ObservablePlot, get_learner_history, learner, mo, set_learner_history):
    _mu, _sigma = task()
    _setup = learning_setup()
    _v = learner.values
    _history, _v0 = before_last_change(get_learner_history(), _v, learner.committed_values)
    if _history != get_learner_history():
        set_learner_history(_history)
    curves = learning_curves(_mu, _sigma, _v["c"], _v["alpha"])
    _same = _v0["c"] == _v["c"] and _v0["alpha"] == _v["alpha"]
    _before = curves if _same else learning_curves(_mu, _sigma, _v0["c"], _v0["alpha"])
    _start = float(softmax(np.zeros(3))[int(np.argmax(_mu))])
    _every = 2  # one point of each thin line for every second episode keeps the plot data small
    _panels = []
    for _key, _color, _title in (("with", "#246bce", "with the average baseline"), ("without", "#444444", "with b = 0")):
        _p = curves[_key]["paths"][::_every]
        _paths = [{"t": _i * _every, "p": float(_p[_i, _r]), "robot": _r}
                  for _r in range(_p.shape[1]) for _i in range(_p.shape[0])]
        _mean = [{"t": _t, "p": float(_m)} for _t, _m in enumerate(curves[_key]["mean"])]
        _mean0 = [{"t": _t, "p": float(_m)} for _t, _m in enumerate(_before[_key]["mean"])]
        _panels.append(
            ObservablePlot(
                """
                Plot.plot({
                    width, height, marginTop: 30, marginLeft: 48, marginBottom: 42, style: { fontSize: "12px" },
                    x: { domain: [0, steps], label: "episode t →", labelOffset: 36 },
                    y: { domain: [0, 1], grid: true, label: "↑ probability of the best grasp, pinch" },
                    marks: [
                        Plot.ruleY([start], { stroke: "#999999", strokeDasharray: "2,3" }),
                        Plot.line(paths, { x: "t", y: "p", z: "robot", stroke: color, strokeOpacity: 0.25,
                                           strokeWidth: 1 }),
                        Plot.line(before, { x: "t", y: "p", stroke: "#888888", strokeDasharray: "5,4",
                                            strokeWidth: 2 }),
                        Plot.line(mean, { x: "t", y: "p", stroke: color, strokeWidth: 2.5 }),
                        Plot.text([title], { frameAnchor: "top-left", dx: 8, dy: 6, text: (d) => d, fill: color,
                                             fontSize: 13, fontWeight: 600, stroke: "white", strokeWidth: 4,
                                             paintOrder: "stroke" }),
                    ],
                })
                """,
                variables={"paths": _paths, "mean": _mean, "before": _mean0, "start": _start,
                           "steps": _setup["steps"], "color": _color, "title": _title},
                width=470,
                height=300,
            )
        )
    mo.vstack(
        [
            learner,
            mo.hstack(_panels, justify="start", align="end", gap=1, wrap=True),
            mo.md(
                rf"""
                Left: the blue robots, with the average baseline. Right: the gray robots, with $b = 0$.
                Each thin line is one robot, and the thick line is the mean over the {_setup["runs"]} robots of the group.
                Dashed gray lines show the means before your last change of $\alpha$ or $c$.
                The dotted line marks the start, $\pi_\theta(3) = {_start:.3f}$.
                """
            ),
        ],
        gap=0.6,
    )
    return (curves,)


@app.cell(hide_code=True)
def _(curves, learner, mo):
    _mu, _sigma = task()
    _setup, _first = learning_setup(), learner_start()
    _c, _zero = learner.values["c"], np.zeros(3)
    _j_start = expected_return(_zero, _mu, _c)
    _spread_plain = math.sqrt(estimator_variance(_zero, _mu, _sigma, 0.0, _c))
    _spread_base = math.sqrt(estimator_variance(_zero, _mu, _sigma, _j_start, _c))
    # The last sentence follows the live run of the gray robots: whether they lock in depends on c and alpha.
    _gray = curves["without"]
    _one = _gray["wrong"] == 1
    _who = "The gray robot on a wrong grasp holds" if _one else "The gray robots on a wrong grasp hold"
    _median = "" if _one else "median "
    if _gray["wrong"] == 0:
        _lock = (r"No gray robot favors a wrong grasp. "
                 rf"Here the spread with $b = 0$ is {_spread_plain / _spread_base:.1f} times the spread with $b = J$.")
    elif _gray["favorite_p"] >= 0.9:
        _lock = (rf"{_who} it with the {_median}probability {_gray['favorite_p']:.3f}. "
                 rf"There the score is short, with the {_median}length {_gray['favorite_length']:.3f}. "
                 r"Such a robot rarely tries another grasp and can hardly unlearn the wrong one.")
    else:
        _lock = (rf"{_who} it with the {_median}probability {_gray['favorite_p']:.2f}. "
                 rf"The score of that grasp has the {_median}length {_gray['favorite_length']:.2f}. "
                 r"A robot locks in only when this probability comes near 1 and the score gets short.")
    mo.md(rf"""
    **Analogy.** A dog trainer gives a treat after every trick, and a bigger treat after a better trick.
    Over many dogs, this teaches the right lesson on average, as in section 2. But each dog repeats whatever it did first.
    A trainer who rewards better-than-usual tricks and says no to worse ones teaches each dog fast.

    **Do.** Predict first, then drag to check:

    1. Drag $c$ from {_first["c"]:g} to 10. Does the blue curve move?
    2. Find the $c$ at which the gray robots learn as fast as the blue ones. Predict the value first.
    3. Set $c$ back to {_first["c"]:g}, then raise $\alpha$ to 0.4. Which group gains, and which group loses?

    **Observe.** After {_setup["steps"]} episodes, the best grasp has a mean probability of {curves["with"]["mean"][-1]:.2f} with the baseline.
    Without it, the mean probability is {curves["without"]["mean"][-1]:.2f}.
    At the end, {curves["with"]["wrong"]} of {_setup["runs"]} blue robots and {curves["without"]["wrong"]} of {_setup["runs"]} gray robots favor a wrong grasp.
    The blue robots end with $b = {curves["with"]["b"]:.2f}$, near their mean return $J = {curves["with"]["J"]:.2f}$.
    The blue curve does not depend on $c$ at all. The average of earlier returns contains $c$, so $G - b$ does not.
    At $\theta = 0$, one episode has the spread {_spread_plain:.2f} with $b = 0$ and {_spread_base:.2f} with $b = J = {_j_start:.2f}$.
    The $c$ parts of the gray pushes cancel on average, because the score has the mean zero.
    {_lock}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_reinforce = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_reinforce])
    return (check_reinforce,)


@app.cell(hide_code=True)
def _(check_reinforce, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_reinforce.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the score of the softmax": mo.md(r"""
            Why take the log? The log of a quotient splits into two terms, and the first one is $\theta_a$ (T1).
            Take the log of the softmax: $\log \pi_\theta(a) = \theta_a - \log \sum_{a'} e^{\theta_{a'}}$.
            Differentiate by $\theta_k$. The first term gives $[k = a]$: 1 if $k = a$, and 0 else.
            Why does the second term give a probability? The log rule (T3) divides the slope $e^{\theta_k}$ by the sum.
            The second term gives $e^{\theta_k} / \sum_{a'} e^{\theta_{a'}} = \pi_\theta(k)$. Together:

            $$\frac{\partial \log \pi_\theta(a)}{\partial \theta_k} = [k = a] - \pi_\theta(k), \qquad \nabla_\theta \log \pi_\theta(a) = e_a - \pi_\theta.$$

            The parts sum to $1 - 1 = 0$. The test `test_score_matches_finite_differences` checks the score with central differences.
            """),
            "Derivation: the policy gradient, with the log-derivative trick": mo.md(r"""
            Why write $J$ as a sum? $J$ is an expected value: each mean return times its chance (T4).
            Let $m_a = \mathbb{E}[G \mid a] = \mu_a + c$ be the mean return of grasp $a$. Then $J(\theta) = \sum_a \pi_\theta(a)\, m_a$.
            Only $\pi_\theta$ depends on $\theta$.
            Why bring in the log? The log rule (T3) puts the factor $\pi_\theta(a)$ back, so the sum is a mean again.
            Use $\nabla_\theta \pi_\theta(a) = \pi_\theta(a)\, \nabla_\theta \log \pi_\theta(a)$:

            $$\nabla_\theta J = \sum_a \pi_\theta(a)\, \nabla_\theta \log \pi_\theta(a)\, m_a = \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a)\, G\big].$$

            The last step replaces $m_a$ with $G$, because the noise of $G$ has the mean zero.
            Now insert the score of the softmax:

            $$\frac{\partial J}{\partial \theta_k} = \sum_a \pi_\theta(a)\,\big([k = a] - \pi_\theta(k)\big)\, m_a = \pi_\theta(k)\,(m_k - J).$$

            The common reward $c$ cancels in $m_k - J$.
            Tests: `test_policy_gradient_matches_finite_differences` and `test_reinforce_is_unbiased_for_any_baseline`.
            """),
            "Derivation: the baseline adds no bias": mo.md(r"""
            Why can a baseline be free? A constant $b$ adds the term $-b\,\mathbb{E}[\nabla_\theta \log \pi_\theta(a)]$ to the gradient.
            The probabilities sum to 1 for every $\theta$ (T2), so that mean is zero:

            $$\mathbb{E}\big[\nabla_\theta \log \pi_\theta(a)\big] = \sum_a \nabla_\theta \pi_\theta(a) = \nabla_\theta \sum_a \pi_\theta(a) = \nabla_\theta 1 = 0.$$

            The same holds for a baseline $b(s)$ that depends on the state, but not on the action.
            Tests: `test_score_has_zero_mean` and `test_reinforce_is_unbiased_for_any_baseline`.
            """),
            "Derivation: the best constant baseline": mo.md(r"""
            Why search for a best $b$? Every constant $b$ keeps the mean (previous derivation), so pick the one with the least variance.
            Write $s_a = \lVert e_a - \pi_\theta \rVert^2 = 1 - 2\pi_\theta(a) + \sum_k \pi_\theta(k)^2$ for the squared length of a score.
            The variance of one sample $g$ is its mean squared length minus the squared length of its mean:

            $$V(b) = \sum_a \pi_\theta(a)\, s_a \big((m_a - b)^2 + \sigma^2\big) - \lVert \nabla_\theta J \rVert^2.$$

            $V$ is a parabola in $b$. Set $dV/db = -2 \sum_a \pi_\theta(a)\, s_a\, (m_a - b)$ to zero:

            $$b^* = \frac{\sum_a \pi_\theta(a)\, s_a\, m_a}{\sum_a \pi_\theta(a)\, s_a}.$$

            So $b^*$ is a weighted mean return. Grasps with a long score get more weight.
            With equal probabilities, all $s_a$ are equal, and $b^* = J$.
            A nearly certain policy gives the rare grasps the long scores. Then $b^*$ moves away from $J$, toward their returns.
            The term $\sigma^2$ stays for every $b$: no baseline removes the noise of the return itself.
            The calculation is short. Peters and Schaal (2008), *Neural Networks* 21(4), give the version for each component of $\theta$.
            Tests: `test_variance_formula_matches_monte_carlo` and `test_best_baseline_is_the_grid_minimum`.
            """),
            "Derivation: from one step to a whole episode": mo.md(r"""
            Why go beyond one step? A real skill takes many steps, and each step has its own action.
            An episode $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots)$ has the probability

            $$p_\theta(\tau) = p(s_0) \prod_t \pi_\theta(a_t \mid s_t)\, p(s_{t+1} \mid s_t, a_t).$$

            Why take the log? The log turns the product into a sum. Only the policy terms depend on $\theta$, so the dynamics drop out:

            $$\nabla_\theta \log p_\theta(\tau) = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t).$$

            Why drop the early rewards? An action cannot change earlier rewards.
            So the return from step $t$ on, $G_t = \sum_{t' \ge t} r_{t'}$, can replace the whole return:

            $$\nabla_\theta J = \mathbb{E}\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\big(G_t - b(s_t)\big)\Big].$$

            This derivation uses no discount: $\gamma = 1$.
            Sources: Williams (1992); Sutton and Barto, section 13.3, for the return $G_t$.
            The test `test_episode_gradient_matches_finite_differences` checks this on a two-step task with every possible episode.
            """),
            "Derivation: PPO uses the same gradient": mo.md(r"""
            Why look at PPO? The PPO exercise of this repository trains with a probability ratio, not with the score.
            PPO uses the ratio $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{old}}(a_t \mid s_t)$ and a clip range $\epsilon$.
            It maximizes the mean of the clipped objective (Schulman et al. 2017, equation 7):

            $$L^{CLIP}(\theta) = \mathbb{E}_t\big[\min\big(r_t(\theta)\,\hat A_t,\ \operatorname{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon)\,\hat A_t\big)\big].$$

            At $\theta = \theta_{old}$, the ratio is 1. That lies inside the clip range, so near $\theta_{old}$ the clip changes nothing.
            There $L^{CLIP}$ has the gradient of the plain mean of $r_t(\theta)\,\hat A_t$ (equation 6), and

            $$\nabla_\theta r_t(\theta) = r_t(\theta)\, \nabla_\theta \log \pi_\theta(a_t \mid s_t) = \nabla_\theta \log \pi_\theta(a_t \mid s_t).$$

            So the first PPO step follows the policy gradient. The advantage $\hat A_t$ takes the place of $G - b$.
            See `l_clip` and `l_cpi` in [`reinforcement_learning/rl/ppo_reference.py`](../../reinforcement_learning/rl/ppo_reference.py).
            See `compute_surrogate_loss` in [`reinforcement_learning/exercises/ex3_ppo.py`](../../reinforcement_learning/exercises/ex3_ppo.py).
            The notebook [`08_ppo_clip.py`](08_ppo_clip.py) shows what the clip does away from $\theta_{old}$.
            The test `test_ppo_ratio_gradient_is_the_score_at_the_old_policy` checks the identity for $r_t$ and for $L^{CLIP}$.
            """),
            "Derivation: the pathwise and the score-function estimate of a push": mo.md(r"""
            Why a second estimate? The score function never uses the slope of the return, and a model can give that slope.
            Write the push as $a = \theta + s\varepsilon$ with $\varepsilon \sim \mathcal{N}(0, 1)$.
            Then $J(\theta) = \mathbb{E}[R(\theta + s\varepsilon)]$, and the draw of $\varepsilon$ does not depend on $\theta$.
            So the derivative can move inside the mean: $\nabla_\theta J = \mathbb{E}[R'(\theta + s\varepsilon)]$.
            This is the pathwise estimate. It needs the slope $R'$, so it needs a differentiable model.
            The log-derivative trick of this notebook gives the second estimate without a slope.
            The Gaussian has the score $\partial_\theta \log \mathcal{N}(a;\, \theta, s^2) = (a - \theta)/s^2 = \varepsilon/s$, so $\nabla_\theta J = \mathbb{E}[(\varepsilon/s)(G - b)]$.

            For the push, $R(a) = -k^2 (a - a^\star)^2$ with $a^\star = x^\star/k$. Write $d = \theta - a^\star$. Then

            $$g_{\text{PW}} = -2k^2 (d + s\varepsilon), \qquad \operatorname{Var} g_{\text{PW}} = 4k^4 s^2.$$

            The noise $\sigma\eta$ has no slope in $a$, so it drops out. For the score function, expand the return:
            $G - b = A + B\varepsilon + C\varepsilon^2 + \sigma\eta$, with $A = -k^2 d^2 - b$, $B = -2k^2 d s$ and $C = -k^2 s^2$.
            The Gaussian moments $\mathbb{E}[\varepsilon^4] = 3$ and $\mathbb{E}[\varepsilon^6] = 15$ give

            $$\operatorname{Var} g_{\text{SF}} = \frac{A^2 + 2B^2 + 15C^2 + 6AC + \sigma^2}{s^2}.$$

            The variance is least at $A = -3C$. So $b^\star = -k^2 (d^2 + 3s^2)$, and then $\operatorname{Var} g_{\text{SF}} = 8k^4 d^2 + 6k^4 s^2 + \sigma^2/s^2$.
            When $s$ shrinks, the score-function variance grows as $1/s^2$. The pathwise variance falls as $s^2$.

            A model with the gain $\hat k$ moves the mean of $g_{\text{PW}}$ to $-2\hat k\,(\hat k\theta - x^\star)$. It is zero at $x^\star/\hat k$, not at $a^\star$.
            Over $H$ steps of a model, the slope is a product of $H$ step slopes. A factor $1 + \delta$ in each step gives $(1 + \delta)^H$.
            So a small error of each model step can grow along a long imagined rollout.
            Sources: Williams (1992) for the score function. Mohamed et al. (2020), *JMLR* 21(132), sections 3 to 5, compare the two estimates.
            Bohlinger and Peters (2026), arXiv 2611.20452, equation 1, take the pathwise gradient through a learned world model.
            Tests: `test_push_gradient_matches_finite_differences`, `test_both_push_estimates_are_unbiased_and_match_their_variances`,
            `test_push_best_baseline_is_the_grid_minimum` and `test_a_wrong_model_gain_moves_the_end_of_the_pathwise_run`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _case = teach_back_case()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** Each grasp of a robot earns a bonus $c = {_case["c"]:.0f}$ for a safe approach, plus its own reward.
            In section 3, at this $c$ and $\alpha = {_case["alpha"]:g}$, {_case["wrong_plain"]} of {_case["runs"]} robots with $b = 0$ end on a wrong grasp.
            With the average baseline, {_case["wrong_base"]} of {_case["runs"]} robots do.
            Explain to a friend why $b = 0$ fails here.
            What does the baseline $b = J = {_case["J"]:.1f}$ change, and what does it keep? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    Each episode pushes $\theta$ along the score of the tried grasp, scaled by $G - b$.
                    With $b = 0$, every return is near $c + \mu_a > 0$, so every push makes the tried grasp more likely.
                    The size of the push is about $(c + \mu_a)$ times the length of the score.
                    The $c$ parts of the pushes cancel on average, because $\mathbb{{E}}[\nabla_\theta \log \pi_\theta(a)] = 0$.
                    So the mean of the estimate is right. But at $\theta = 0$, its variance is {_case["ratio"]:.0f} times the variance with $b = J$.
                    Each robot follows only its own noisy path, and early luck grows.
                    Once one grasp has a probability near 1, its score is short, and the robot rarely tries another grasp.
                    So the robot can hardly unlearn a wrong grasp.
                    With $b = J$, an episode pushes its grasp up only when its return beats the average.
                    The baseline keeps the mean of the estimate and removes most of the noise.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3.
            Then reread the derivations "the baseline adds no bias" and "the best constant baseline".
            Then read Sutton and Barto, sections 13.3 and 13.4.
            For the gradient through a model, read Stages 1 and 2 of [`integrations/xsoma/README.md`](../../integrations/xsoma/README.md).
            There a learned world model of a cart replaces the push model, over many imagined steps.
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
